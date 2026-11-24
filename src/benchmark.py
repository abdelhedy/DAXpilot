"""Run the whole test (generate -> run on Power BI -> score) for several LLMs and compare them.

Open your .pbix in Power BI Desktop first, then:
python -m src.benchmark openai/gpt-oss-120b openai/gpt-oss-20b allam-2-7b
Outputs:
  results/<model>/...        the usual outputs, one folder per model
  results/comparison.md      one table with every model and configuration
"""
import os
import sys

import pandas as pd

from src import evaluate, generate_dax, run_dax
from src.config import path


def score(model: str) -> list[dict]:
    ev = pd.read_csv(path("evaluation"), dtype=str).fillna("")
    log = pd.read_csv(path("generation_log"))
    rows = []
    for config, g in ev.groupby("config"):
        answerable = g[g["expected"] == "answer"]
        lg = log[log["config"] == config]
        rows.append({
            "Model": model,
            "Configuration": config,
            "Overall correct": evaluate.pct((g["correct"] == "yes").sum(), len(g)),
            "DAX runs": evaluate.pct((answerable["runs"] == "yes").sum(), len(answerable)),
            "DAX correct": evaluate.pct((answerable["correct"] == "yes").sum(), len(answerable)),
            "Avg prompt tokens": round(lg["prompt_tokens"].mean()),
            "Avg latency (s)": round(lg["latency_s"].mean(), 2),
        })
    return rows


def main(models: list[str]):
    if not models:
        sys.exit("Usage: python -m src.benchmark <model> [<model> ...]")
    rows = []
    for model in models:
        print(f"\n{'=' * 20} {model} {'=' * 20}")
        os.environ["NL2DAX_MODEL"] = model
        generate_dax.main([])
        run_dax.main([])
        evaluate.main()
        rows += score(model)

    text = "## Model comparison\n\n" + pd.DataFrame(rows).to_markdown(index=False)
    path("comparison").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main(sys.argv[1:])
