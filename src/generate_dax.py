"""Generate a DAX query for each question, without and with the measures library.

python -m src.generate_dax              # all questions
python -m src.generate_dax q01 q05      # only some questions
Outputs:
  results/generated/<config>/<id>.dax   the queries to run in DAX Studio / Power BI
  results/generation_log.csv            tokens, latency, output type
  results/evaluation.csv                the sheet you fill in after running the queries
"""
import sys

import pandas as pd

from src.config import load_yaml, path
from src.llm import chat
from src.prompts import build_messages, parse_answer

CONFIGS = {"no_library": False, "library": True}


def main(only_ids: list[str]):
    card = path("model_card_txt").read_text(encoding="utf-8")
    library = load_yaml("library")
    questions = [q for q in load_yaml("questions") if not only_ids or q["id"] in only_ids]

    log = []
    for q in questions:
        for config, use_library in CONFIGS.items():
            messages = build_messages(card, q["question"], library if use_library else None)
            res = chat(messages)
            output_type, content = parse_answer(res["text"])
            if res.get("finish_reason") == "length":  # cut off by max_tokens before the answer was complete
                output_type = "truncated"

            out_dir = path("generated_dir") / config
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{q['id']}.dax").write_text(content, encoding="utf-8")

            log.append({
                "question_id": q["id"], "level": q["level"], "config": config,
                "expected": q["expected"], "output_type": output_type,
                "prompt_tokens": res["prompt_tokens"], "completion_tokens": res["completion_tokens"],
                "latency_s": res["latency_s"], "model": res["model"], "cached": res["cached"],
            })
            print(f"{q['id']} [{config}] -> {output_type} ({res['latency_s']}s{', cached' if res['cached'] else ''})")

    log_df = pd.DataFrame(log)
    log_df.to_csv(path("generation_log"), index=False)
    update_evaluation_sheet(log_df)


def update_evaluation_sheet(log_df: pd.DataFrame):
    """Create or extend results/evaluation.csv without erasing what you already filled in."""
    eval_path = path("evaluation")
    rows = log_df[["question_id", "level", "config", "expected", "output_type"]].copy()
    rows["runs"] = ""
    rows["correct"] = ""
    rows["notes"] = ""
    # Refusals can be scored automatically
    refused = rows["output_type"] == "cannot_answer"
    rows.loc[refused, "runs"] = "n/a"
    rows.loc[refused, "correct"] = (rows.loc[refused, "expected"] == "cannot_answer").map({True: "yes", False: "no"})
    # Generating DAX for a question that should have been refused is wrong
    should_refuse = (rows["expected"] == "cannot_answer") & ~refused
    truncated = rows["output_type"] == "truncated"
    rows.loc[truncated, ["runs", "correct", "notes"]] = ["no", "no", "answer cut off by max_tokens"]
    should_refuse &= ~truncated
    rows.loc[should_refuse, "correct"] = "no"
    rows.loc[should_refuse, "notes"] = "should have refused"

    if eval_path.exists():
        old = pd.read_csv(eval_path, dtype=str).fillna("")
        keys = set(zip(old["question_id"], old["config"]))
        new = rows[[(a, b) not in keys for a, b in zip(rows["question_id"], rows["config"])]]
        rows = pd.concat([old, new], ignore_index=True)
    rows.sort_values(["question_id", "config"]).to_csv(eval_path, index=False)
    print(f"\nEvaluation sheet: {eval_path}  (fill in 'runs' and 'correct' with yes/no)")


if __name__ == "__main__":
    main(sys.argv[1:])
