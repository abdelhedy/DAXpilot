"""Answer ONE question interactively (used by the web interface app.py, reusable elsewhere).

Same steps as src/pipeline.py, without the scoring against the gold results:
  question -> (translation to English) -> NLP layer -> prompt -> LLM -> DAX -> Power BI -> self-correction

Test from the command line:  python -m src.assistant "What was the total revenue in 2012?" [--no-exec]
"""
import json
import sys
from functools import lru_cache

from src.config import load_settings, load_yaml, path
from src.llm import chat
from src.pipeline import prepare, solve

TRANSLATE_PROMPT = """Translate this business question into English, for a Power BI data model.
Keep proper names, product names, country names and numbers unchanged.
Answer with the English question only, nothing else.

Question: {question}"""


@lru_cache(maxsize=1)
def resources() -> tuple[dict, list[dict]]:
    """Model card and measures library (read once)."""
    card = json.loads(path("model_card_json").read_text(encoding="utf-8"))
    return card, load_yaml("library")


def example_questions() -> list[str]:
    return [q["question"] for q in load_yaml("questions")]


def to_english(question: str) -> str:
    """Translate a (French...) question with the LLM: the NLP layer works in English."""
    res = chat([{"role": "user", "content": TRANSLATE_PROMPT.format(question=question)}], json_mode=False)
    return res["text"].strip().strip('"').splitlines()[0].strip() or question


def nlp_available() -> str | None:
    """None if the NLP layer can run, else the reason why not."""
    try:
        import rank_bm25, rapidfuzz, sentence_transformers  # noqa: F401
        from src.nlp.text import nlp

        nlp()
    except BaseException as e:  # ImportError, or SystemExit/OSError when the spaCy model is missing
        return f"{type(e).__name__}: {e}"
    return None


def ask(question: str, experiment: str = "nlp_retry", conn=None) -> dict:
    """Generate (and run, when `conn` is a Power BI connection) the DAX query answering `question`.

    Returns the dict of src.pipeline.solve (output_type, content, plan, actual, error, attempts,
    tokens, latency, trace) plus "nlp" (what the NLP layer selected) and "experiment".
    """
    settings = load_settings()
    exp = settings["experiments"][experiment]
    card, library = resources()
    frame = None
    if exp["entities"] or exp["schema"] == "linked":
        from src.nlp.entities import extract

        frame = extract(question, card)
    messages, info = prepare({"question": question}, exp, card, library, frame)
    out = solve(messages, exp.get("retries", 0) if conn is not None else 0, conn)
    return {**out, "nlp": info, "experiment": experiment}


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit('Usage: python -m src.assistant "your question" [--no-exec]')
    conn = None
    if "--no-exec" not in sys.argv:
        from src.pbi import connect

        conn = connect()
    res = ask(args[0], conn=conn)
    print("Plan:", res["plan"])
    print(res["output_type"].upper(), ":\n", res["content"])
    if res["actual"] is not None:
        print(res["actual"])
    if res["error"]:
        print("Power BI error:", res["error"])
