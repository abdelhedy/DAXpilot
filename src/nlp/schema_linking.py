"""Schema linking: find the columns and measures a question needs, before calling the LLM.

This is retrieval over the data model (RAG on the schema instead of on documents):
- every column and every library measure becomes a short "document"
  (identifier split into words + table name + sample values + synonyms),
- sparse retrieval: BM25 on spaCy lemmas (NLP ch. II, TF-IDF family),
- dense retrieval: sentence embeddings from a BERT-family bi-encoder (NLP ch. V),
- the two rankings are fused with Reciprocal Rank Fusion (GenAI ch. III),
- the question frame (entities.py) forces the columns of linked values and date parts.

The prompt then only lists the top columns and measures: fewer tokens, less noise.

Try it:  python -m src.nlp.schema_linking "How many units of red products were sold in total?"
"""
import json
import re
import sys
from functools import lru_cache

import numpy as np

from src.config import load_settings, load_yaml, path
from src.nlp.text import lemmas, split_identifier


class SchemaIndex:
    def __init__(self, card: dict, library: list[dict] | None):
        self.cfg = load_settings()["nlp"]
        self.card = card
        excluded = tuple(self.cfg.get("exclude_column_suffixes", []))
        self.items = []  # dicts: kind, ref, text
        for t in card["tables"]:
            for c in t["columns"]:
                if excluded and c["name"].endswith(excluded):
                    continue
                text = f"{split_identifier(c['name'])} ({split_identifier(t['name'])})"
                if c.get("sample_values"):
                    text += ". Values: " + ", ".join(c["sample_values"])
                self.items.append({"kind": "column", "ref": f"{t['name']}[{c['name']}]", "table": t["name"],
                                   "column": c["name"], "text": text})
        for m in library or []:
            text = f"{m['name']}: {m['definition']} Synonyms: {', '.join(m.get('synonyms', []))}"
            self.items.append({"kind": "measure", "ref": m["name"], "text": text, "dax": m["dax"]})

        from rank_bm25 import BM25Okapi

        self.bm25 = BM25Okapi([lemmas(it["text"]) or ["_"] for it in self.items])
        self.doc_vectors = _encoder().encode([it["text"] for it in self.items], normalize_embeddings=True)

    # --- the three rankings -------------------------------------------------------------
    def rank_bm25(self, question: str) -> list[int]:
        scores = self.bm25.get_scores(lemmas(question) or ["_"])
        return list(np.argsort(-scores, kind="stable"))

    def rank_dense(self, question: str) -> list[int]:
        q = _encoder().encode([self.cfg.get("query_prefix", "") + question], normalize_embeddings=True)[0]
        return list(np.argsort(-(self.doc_vectors @ q), kind="stable"))

    def rank_hybrid(self, question: str) -> list[int]:
        k = self.cfg.get("rrf_k", 60)
        score = np.zeros(len(self.items))
        for ranking in (self.rank_bm25(question), self.rank_dense(question)):
            for rank, i in enumerate(ranking, start=1):
                score[i] += 1 / (k + rank)
        return list(np.argsort(-score, kind="stable"))

    # --- columns forced by the question frame -------------------------------------------
    def forced(self, frame: dict | None) -> list[int]:
        if not frame:
            return []
        refs = [c for v in frame["values"] for c in v["columns"]]
        date = self.card.get("date_table") or {}
        words = []
        if frame["years"]:
            words.append("year")
        if frame["quarters"]:
            words.append("quarter")
        if frame["months"]:
            words.append("month")
        if frame["dates"] and date:
            refs.append(f"{date['table']}[{date['date_column']}]")
        for it in self.items:
            if it["kind"] != "column" or it.get("table") != date.get("table"):
                continue
            name = split_identifier(it["column"]).split()
            if any(w in name for w in words) and (("fiscal" in name) == frame["fiscal"]):
                refs.append(it["ref"])
        by_ref = {it["ref"]: i for i, it in enumerate(self.items)}
        return list(dict.fromkeys(by_ref[r] for r in refs if r in by_ref))

    # --- glossary expansion ---------------------------------------------------------------
    def expanded(self, ranking: list[int]) -> list[int]:
        """Columns used by the DAX of the top retrieved library measures.

        The library is the business glossary: "revenue" retrieves the Revenue measure through its
        synonyms, and its expression SUM(FactInternetSales[SalesAmount]) points to the column that
        the word "revenue" alone never matches.
        """
        by_ref = {it["ref"]: i for i, it in enumerate(self.items)}
        measures = [i for i in ranking if self.items[i]["kind"] == "measure"][: self.cfg["top_k_measures"]]
        refs = [f"{t}[{c}]" for i in measures for t, c in re.findall(r"(\w+)\[([^\]]+)\]", self.items[i]["dax"])]
        return list(dict.fromkeys(by_ref[r] for r in refs if r in by_ref))

    # --- final selection ----------------------------------------------------------------
    def link(self, question: str, frame: dict | None = None, method: str = "hybrid") -> dict:
        ranking = {"bm25": self.rank_bm25, "dense": self.rank_dense, "hybrid": self.rank_hybrid}[method](question)
        boost = self.forced(frame) + self.expanded(ranking) if frame is not None else []
        order = list(dict.fromkeys(boost + ranking))
        columns = [self.items[i]["ref"] for i in order if self.items[i]["kind"] == "column"]
        measures = [self.items[i]["ref"] for i in order if self.items[i]["kind"] == "measure"]
        return {"columns": columns[: self.cfg["top_k_columns"]],
                "measures": measures[: self.cfg["top_k_measures"]],
                "column_ranking": columns}


@lru_cache(maxsize=1)
def _encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(load_settings()["nlp"]["embedding_model"])


@lru_cache(maxsize=1)
def default_index() -> SchemaIndex:
    card = json.loads(path("model_card_json").read_text(encoding="utf-8"))
    return SchemaIndex(card, load_yaml("library"))


if __name__ == "__main__":
    from src.nlp.entities import extract

    idx = default_index()
    q = " ".join(sys.argv[1:]) or "How many units of red products were sold in total?"
    frame = extract(q, idx.card)
    for method in ("bm25", "dense", "hybrid"):
        res = idx.link(q, None, method)
        print(f"{method:7s} columns: {res['columns'][:6]}")
    res = idx.link(q, frame)
    print(f"\nhybrid + question frame\n  columns:  {res['columns']}\n  measures: {res['measures']}")
