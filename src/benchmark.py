"""Run the whole pipeline for several LLMs and compare them.

Open your .pbix in Power BI Desktop first, then:
python -m src.benchmark openai/gpt-oss-120b openai/gpt-oss-20b
python -m src.benchmark openai/gpt-oss-20b --configs baseline nlp_retry
Outputs:
  results/<model>/...        the usual outputs, one folder per model
  results/comparison.md      one table with every model and experiment
"""
import os
import sys

import pandas as pd

from src import evaluate, pipeline
from src.config import path


def main(args: list[str]):
    models = [a for a in args if "/" in a or not a.startswith("-")]
    rest = args[args.index("--configs"):] if "--configs" in args else []
    models = [m for m in models if m not in rest]
    if not models:
        sys.exit("Usage: python -m src.benchmark <model> [<model> ...] [--configs <experiment> ...]")
    tables = []
    for model in models:
        print(f"\n{'=' * 20} {model} {'=' * 20}")
        os.environ["NL2DAX_MODEL"] = model
        pipeline.main(rest)
        evaluate.main()
        ev = pd.read_csv(path("evaluation"), dtype=str, keep_default_na=False)
        table = evaluate.summarize(ev[ev["correct"] != ""])
        table.insert(0, "Model", model)
        tables.append(table)

    text = "## Model comparison\n\n" + pd.concat(tables).to_markdown(index=False)
    path("comparison").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main(sys.argv[1:])
