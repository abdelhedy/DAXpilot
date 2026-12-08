"""The full DAXpilot pipeline, one question at a time:

  question -> NLP layer (question frame + schema linking) -> prompt -> LLM (JSON answer)
           -> run the DAX on the open Power BI model -> on error, self-correction round -> score

Open your .pbix in Power BI Desktop first, then:
python -m src.pipeline                                  # every question, default experiments
python -m src.pipeline --configs nlp nlp_retry q05 q19  # some experiments, some questions
python -m src.pipeline --rrf-mode adaptive_2b           # use Track 2B MLP router for hybrid RRF
python -m src.pipeline --no-exec                        # generate only (no Power BI, no retry, no scoring)

Experiments are defined in config/settings.yaml (section `experiments`).
Outputs, per LLM model (results/<model>/):
  generated/<config>/<id>.dax     final query          generated/<config>/<id>.json   full trace
  actual/<config>/<id>.csv        what the query returned
  evaluation.csv                  one row per question and experiment (rows of a re-run are replaced)
"""
import argparse
import json
import sys

import pandas as pd

from src.config import load_questions, load_settings, load_yaml, path
from src.extract_model import card_to_text
from src.llm import chat
from src.prompts import RETRY_EMPTY, RETRY_ERROR, build_messages, parse_answer
from src.scoring import compare

COLUMNS = ["question_id", "level", "config", "expected", "output_type", "attempts", "runs", "correct",
           "notes", "prompt_tokens", "completion_tokens", "latency_s", "cached"]


RRF_MODES = ("static", "static_equal", "adaptive_2b")


def prepare(
    q: dict,
    exp: dict,
    card: dict,
    library: list[dict],
    frame: dict | None,
    rrf_mode: str | None = None,
) -> tuple[list[dict], dict]:
    """Prompt messages for one question and one experiment, plus what the NLP layer selected."""
    info = {}
    keep, fact, lib = None, None, (library if exp["library"] else None)
    if exp["schema"] == "linked":
        from src.nlp.schema_linking import default_index

        active_mode = rrf_mode or exp.get("rrf_mode") or load_settings()["nlp"].get("rrf_mode", "static")
        linked = default_index().link(q["question"], frame, rrf_mode=active_mode)
        keep, fact = linked["columns"], linked.get("main_fact")
        info["linked_columns"] = keep
        info["rrf_mode"] = linked["rrf_mode"]
        info["rrf_weights"] = linked["rrf_weights"]
        if lib:
            lib = [m for m in lib if m["name"] in linked["measures"]] or None
            info["linked_measures"] = [m["name"] for m in lib or []]
    frame_text = ""
    if exp["entities"] and frame is not None:
        from src.nlp.entities import frame_to_text

        frame_text = frame_to_text(frame, card, keep, fact)
        info["frame"] = frame_text
    return build_messages(card_to_text(card, keep), q["question"], lib, frame_text), info


def solve(messages: list[dict], retries: int, conn) -> dict:
    """LLM call, then up to `retries` self-correction rounds driven by Power BI's answer."""
    from src.pbi import run_query

    out = {"attempts": 0, "prompt_tokens": 0, "completion_tokens": 0, "latency_s": 0.0, "cached": True,
           "actual": None, "error": None, "trace": []}
    for attempt in range(retries + 1):
        res = chat(messages)
        out["attempts"] += 1
        out["prompt_tokens"] += res["prompt_tokens"] or 0
        out["completion_tokens"] += res["completion_tokens"] or 0
        out["latency_s"] += res["latency_s"]
        out["cached"] &= res["cached"]
        output_type, content, plan = parse_answer(res["text"])
        if res.get("finish_reason") == "length":  # cut off by max_tokens before the answer was complete
            output_type = "truncated"
        out.update(output_type=output_type, content=content, plan=plan, actual=None, error=None)
        step = {"attempt": attempt + 1, "output_type": output_type, "plan": plan, "content": content}
        out["trace"].append(step)
        if output_type != "dax" or conn is None:
            break

        feedback = None
        try:
            actual = run_query(conn, content)
            out["actual"] = actual
            if actual.empty:
                feedback = RETRY_EMPTY.format(what="no rows")
            elif actual.isna().all().all():
                feedback = RETRY_EMPTY.format(what="only blank values")
        except Exception as e:  # DAX syntax or semantic error
            out["error"] = str(e).splitlines()[0][:300]
            feedback = RETRY_ERROR.format(error=out["error"])
        step["power_bi"] = out["error"] or (feedback and "empty result") or f"{len(out['actual'])} row(s)"
        if feedback is None or attempt == retries:
            break
        messages = messages + [{"role": "assistant", "content": res["text"]},
                               {"role": "user", "content": feedback}]
    return out


def score(q: dict, out: dict, cfg: dict) -> tuple[str, str, str]:
    """(runs, correct, notes) for the evaluation sheet."""
    expected, kind = q["expected"], out["output_type"]
    if kind == "truncated":
        return "no", "no", "answer cut off by max_tokens"
    if kind == "cannot_answer":
        return "n/a", "yes" if expected == "cannot_answer" else "no", f"refused: {out['content'][:150]}"
    if out["error"]:
        return "no", "no", f"error: {out['error'][:200]}"
    if out["actual"] is None:  # --no-exec
        return "", ("no" if expected == "cannot_answer" else ""), ("should have refused" if expected == "cannot_answer" else "")
    if expected == "cannot_answer":
        return "yes", "no", "should have refused"
    gold = pd.read_csv(path("gold_dir") / f"{q['id']}.csv")
    ok, note = compare(out["actual"], gold, cfg)
    return "yes", "yes" if ok else "no", note


def save_rows(rows: list[dict]):
    """Write the evaluation sheet; rows of this run replace older rows for the same question/experiment."""
    eval_path = path("evaluation")
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows, columns=COLUMNS)
    if eval_path.exists():
        old = pd.read_csv(eval_path, dtype=str, keep_default_na=False)
        if "attempts" not in old.columns:  # sheet from the older two-step workflow: keep it aside
            eval_path.rename(eval_path.with_name("evaluation_before_pipeline.csv"))
            old = old.iloc[0:0]
        keys = set(zip(new["question_id"], new["config"]))
        old = old[[(a, b) not in keys for a, b in zip(old["question_id"], old["config"])]]
        new = pd.concat([old, new.astype(str)], ignore_index=True)
    new.sort_values(["question_id", "config"]).to_csv(eval_path, index=False)


def parse_cli_args(args: list[str], experiments: dict, default_rrf_mode: str = "static") -> tuple[bool, list[str], list[str], str]:
    """Parse pipeline CLI flags while supporting `--configs nlp nlp_retry q05 q19` mixed tokens."""
    parser = argparse.ArgumentParser(
        prog="python -m src.pipeline",
        description="Run the DAXpilot NL-to-DAX generation, execution, self-correction, and scoring pipeline.",
    )
    parser.add_argument(
        "items",
        nargs="*",
        help="Optional question IDs (e.g., q05 q19) to evaluate; defaults to all questions.",
    )
    parser.add_argument(
        "--configs",
        nargs="*",
        default=None,
        help=f"Experiments to run (available: {', '.join(experiments)}). Trailing question IDs are also accepted.",
    )
    parser.add_argument(
        "--rrf-mode",
        choices=RRF_MODES,
        default=default_rrf_mode,
        help="Hybrid RRF mode for schema linking: 'static' (0.25/0.75 dense-prior), 'static_equal' (0.50/0.50), or 'adaptive_2b' (MLP router).",
    )
    parser.add_argument(
        "--no-exec",
        action="store_true",
        help="Generate DAX only without connecting to Power BI, running retries, or scoring.",
    )
    ns = parser.parse_args(args)
    execute = not ns.no_exec
    configs, ids = [], []
    if ns.configs is not None:
        configs = [a for a in ns.configs if a in experiments]
        ids = [a for a in list(ns.items) + list(ns.configs) if a not in experiments]
    else:
        ids = list(ns.items)
    return execute, configs, ids, ns.rrf_mode


def main(args: list[str]):
    settings = load_settings()
    experiments = settings["experiments"]
    default_rrf = settings.get("nlp", {}).get("rrf_mode", "static")
    execute, configs, ids, rrf_mode = parse_cli_args(args, experiments, default_rrf_mode=default_rrf)
    configs = configs or settings.get("default_experiments") or list(experiments)

    card = json.loads(path("model_card_json").read_text(encoding="utf-8"))
    library = load_yaml("library")
    questions = [q for q in load_questions() if not ids or q["id"] in ids]
    need_frame = any(experiments[c]["entities"] or experiments[c]["schema"] == "linked" for c in configs)

    conn = None
    if execute:
        from src.pbi import connect

        conn = connect()
    try:
        for q in questions:
            frame = None
            if need_frame:
                from src.nlp.entities import extract

                frame = extract(q["question"], card)
            rows = []
            for name in configs:
                exp = experiments[name]
                messages, info = prepare(q, exp, card, library, frame, rrf_mode=rrf_mode)
                out = solve(messages, exp.get("retries", 0) if execute else 0, conn)
                runs, correct, notes = score(q, out, settings["dax"])
                if out["attempts"] > 1:
                    notes = f"{out['attempts']} attempts; " + notes

                gen_dir = path("generated_dir") / name
                gen_dir.mkdir(parents=True, exist_ok=True)
                (gen_dir / f"{q['id']}.dax").write_text(out["content"], encoding="utf-8")
                trace = {"question": q["question"], "config": name, "nlp": info, "steps": out["trace"],
                         "messages": messages}
                (gen_dir / f"{q['id']}.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
                if out["actual"] is not None:
                    act_dir = path("actual_dir") / name
                    act_dir.mkdir(parents=True, exist_ok=True)
                    out["actual"].to_csv(act_dir / f"{q['id']}.csv", index=False)

                rows.append({"question_id": q["id"], "level": q["level"], "config": name,
                             "expected": q["expected"], "output_type": out["output_type"],
                             "attempts": out["attempts"], "runs": runs, "correct": correct, "notes": notes,
                             "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
                             "latency_s": round(out["latency_s"], 2), "cached": out["cached"]})
                verdict = {"yes": "CORRECT", "no": "WRONG"}.get(correct, "generated")
                print(f"{q['id']} [{name}] -> {out['output_type']}, {verdict}  {notes[:100]}")
            save_rows(rows)  # after each question, so a quota stop loses nothing
    finally:
        if conn is not None:
            conn.Close()
    print(f"\nEvaluation sheet: {path('evaluation')}\nNext: python -m src.evaluate")


if __name__ == "__main__":
    main(sys.argv[1:])
