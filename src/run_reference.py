"""Run the reference SQL of each question and save the correct results.

python -m src.run_reference
Output: data/gold/<question_id>.csv
"""
from src.config import load_questions, load_yaml, path
from src.db import query


def main():
    gold_dir = path("gold_dir")
    gold_dir.mkdir(parents=True, exist_ok=True)
    for q in load_questions():
        if q["expected"] != "answer":
            print(f"{q['id']}: expected to be refused, no reference result")
            continue
        df = query(q["reference_sql"])
        df.to_csv(gold_dir / f"{q['id']}.csv", index=False)
        print(f"{q['id']}: {len(df)} row(s)\n{df.head(5).to_string(index=False)}\n")


if __name__ == "__main__":
    main()
