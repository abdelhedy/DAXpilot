"""Results tables from the evaluation sheet written by the pipeline.

python -m src.evaluate
Output: results/<model>/summary.md
"""
import pandas as pd

from src.config import load_settings, path


def pct(part: int, total: int) -> str:
    return f"{100 * part / total:.0f}% ({part}/{total})" if total else "-"


def summarize(ev: pd.DataFrame) -> pd.DataFrame:
    order = list(load_settings()["experiments"])
    rows = []
    for config in sorted(ev["config"].unique(), key=lambda c: order.index(c) if c in order else len(order)):
        g = ev[ev["config"] == config]
        answerable = g[g["expected"] == "answer"]
        refusals = g[g["expected"] == "cannot_answer"]
        num = lambda col: pd.to_numeric(g[col], errors="coerce")
        fixed = g[(pd.to_numeric(g["attempts"], errors="coerce") > 1) & (g["correct"] == "yes")]
        rows.append({
            "Configuration": config,
            "Overall correct": pct((g["correct"] == "yes").sum(), len(g)),
            "DAX runs": pct((answerable["runs"] == "yes").sum(), len(answerable)),
            "DAX correct": pct((answerable["correct"] == "yes").sum(), len(answerable)),
            "Correct refusals": pct((refusals["correct"] == "yes").sum(), len(refusals)),
            "Fixed by retry": len(fixed),
            "Avg prompt tokens": round(num("prompt_tokens").mean()),
            "Avg latency (s)": round(num("latency_s").mean(), 2),
        })
    return pd.DataFrame(rows)


def main():
    ev = pd.read_csv(path("evaluation"), dtype=str, keep_default_na=False)
    missing = ev[ev["correct"] == ""]
    if len(missing):
        print(f"Warning: {len(missing)} row(s) not scored (generated with --no-exec), they are ignored.")
    ev = ev[ev["correct"] != ""]

    by_level = (ev.assign(ok=ev["correct"] == "yes")
                  .pivot_table(index="level", columns="config", values="ok", aggfunc="mean")
                  .map(lambda x: f"{100 * x:.0f}%"))
    by_question = ev.pivot_table(index="question_id", columns="config", values="correct", aggfunc="first")

    text = "## Results\n\n" + summarize(ev).to_markdown(index=False)
    text += "\n\n## Correct by level\n\n" + by_level.to_markdown()
    text += "\n\n## Correct by question\n\n" + by_question.to_markdown()
    path("summary").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
