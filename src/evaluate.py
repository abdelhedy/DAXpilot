"""Compute the results table from the evaluation sheet you filled in.

python -m src.evaluate
Output: results/summary.md
"""
import pandas as pd

from src.config import path


def pct(part: int, total: int) -> str:
    return f"{100 * part / total:.0f}% ({part}/{total})" if total else "-"


def main():
    ev = pd.read_csv(path("evaluation"), dtype=str).fillna("")
    log = pd.read_csv(path("generation_log"))

    missing = ev[ev["correct"] == ""]
    if len(missing):
        print(f"Warning: {len(missing)} row(s) not scored yet, they are ignored.")
    ev = ev[ev["correct"] != ""]

    rows = []
    for config, g in ev.groupby("config"):
        answerable = g[g["expected"] == "answer"]
        refusals = g[g["expected"] == "cannot_answer"]
        lg = log[log["config"] == config]
        rows.append({
            "Configuration": config,
            "Overall correct": pct((g["correct"] == "yes").sum(), len(g)),
            "DAX runs": pct((answerable["runs"] == "yes").sum(), len(answerable)),
            "DAX correct": pct((answerable["correct"] == "yes").sum(), len(answerable)),
            "Correct refusals": pct((refusals["correct"] == "yes").sum(), len(refusals)),
            "Avg prompt tokens": round(lg["prompt_tokens"].mean()),
            "Avg latency (s)": round(lg["latency_s"].mean(), 2),
        })
    summary = pd.DataFrame(rows)

    by_level = (ev.assign(ok=ev["correct"] == "yes")
                  .pivot_table(index="level", columns="config", values="ok", aggfunc="mean")
                  .map(lambda x: f"{100 * x:.0f}%"))

    text = "## Results\n\n" + summary.to_markdown(index=False)
    text += "\n\n## Correct by level\n\n" + by_level.to_markdown()
    path("summary").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
