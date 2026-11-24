"""Run the generated DAX queries on the open Power BI model and score them against the gold results.

Open your .pbix in Power BI Desktop first, then:
python -m src.run_dax                # all generated queries
python -m src.run_dax q01 q05        # only some questions
Outputs:
  results/actual/<config>/<id>.csv     what each DAX query returned
  results/evaluation.csv               'runs', 'correct' and 'notes' filled in automatically
"""
import sys

import pandas as pd

from src.config import load_settings, path
from src.pbi import connect, run_query


def normalize(value, decimals: int) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value == "":
        return ""
    try:
        return f"{round(float(value), decimals):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value).strip()


def compare(actual: pd.DataFrame, gold: pd.DataFrame, cfg: dict) -> tuple[bool, str]:
    """Same values, whatever the column names, column order and row order."""
    decimals = cfg.get("decimals", 2)
    notes = []
    if actual.shape[1] != gold.shape[1]:
        return False, f"{actual.shape[1]} column(s) instead of {gold.shape[1]}"

    def rows(df):
        return [tuple(sorted(normalize(v, decimals) for v in r)) for r in df.itertuples(index=False)]

    actual_rows, gold_rows = rows(actual), rows(gold)
    if cfg.get("ignore_blank_rows", True):
        kept = [r for r in actual_rows if "" not in r]
        if len(kept) < len(actual_rows):
            notes.append(f"{len(actual_rows) - len(kept)} blank row(s) ignored")
        actual_rows = kept

    missing = set(gold_rows) - set(actual_rows)
    extra = set(actual_rows) - set(gold_rows)
    if sorted(actual_rows) == sorted(gold_rows):
        return True, "; ".join(notes)
    if len(actual_rows) != len(gold_rows):
        notes.append(f"{len(actual_rows)} row(s) instead of {len(gold_rows)}")
    if missing:
        notes.append(f"{len(missing)} expected row(s) missing, e.g. {sorted(missing)[0]}")
    if extra:
        notes.append(f"{len(extra)} unexpected row(s), e.g. {sorted(extra)[0]}")
    return False, "; ".join(notes)


def main(only_ids: list[str]):
    cfg = load_settings()["dax"]
    eval_path = path("evaluation")
    ev = pd.read_csv(eval_path, dtype=str).fillna("")
    conn = connect()

    try:
        for i, row in ev.iterrows():
            qid, config = row["question_id"], row["config"]
            if row["output_type"] != "dax" or (only_ids and qid not in only_ids):
                continue
            dax = (path("generated_dir") / config / f"{qid}.dax").read_text(encoding="utf-8")
            try:
                actual = run_query(conn, dax)
            except Exception as e:  # DAX syntax or semantic error
                message = str(e).splitlines()[0][:200]
                ev.loc[i, ["runs", "correct", "notes"]] = ["no", "no", f"error: {message}"]
                print(f"{qid} [{config}] -> ERROR  {message}")
                continue

            out_dir = path("actual_dir") / config
            out_dir.mkdir(parents=True, exist_ok=True)
            actual.to_csv(out_dir / f"{qid}.csv", index=False)

            if row["expected"] == "cannot_answer":
                ev.loc[i, ["runs", "correct", "notes"]] = ["yes", "no", "should have refused"]
                ok, note = False, "should have refused"
            else:
                gold = pd.read_csv(path("gold_dir") / f"{qid}.csv")
                ok, note = compare(actual, gold, cfg)
                ev.loc[i, ["runs", "correct", "notes"]] = ["yes", "yes" if ok else "no", note]
            print(f"{qid} [{config}] -> {'CORRECT' if ok else 'WRONG'}  {note}")
    finally:
        conn.Close()

    ev.to_csv(eval_path, index=False)
    print(f"\nEvaluation sheet updated: {eval_path}\nNext: python -m src.evaluate")


if __name__ == "__main__":
    main(sys.argv[1:])
