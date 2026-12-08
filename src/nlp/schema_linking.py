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
import argparse
import json
import re
import sys
from functools import lru_cache

import numpy as np

from src.config import load_settings, load_yaml, path
from src.nlp.text import lemmas, split_identifier

VALID_RRF_MODES = ("static", "static_equal", "adaptive_2b")
DEFAULT_DENSE_PRIOR_WEIGHTS = (0.25, 0.75)
EQUAL_RRF_WEIGHTS = (0.50, 0.50)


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
    def encode_query(self, question: str) -> np.ndarray:
        return _encoder().encode([self.cfg.get("query_prefix", "") + question], normalize_embeddings=True)[0]

    def rank_bm25(self, question: str) -> list[int]:
        scores = self.bm25.get_scores(lemmas(question) or ["_"])
        return list(np.argsort(-scores, kind="stable"))

    def rank_dense(self, question: str, q_vec: np.ndarray | None = None) -> list[int]:
        q = self.encode_query(question) if q_vec is None else q_vec
        return list(np.argsort(-(self.doc_vectors @ q), kind="stable"))

    def resolve_rrf_weights(
        self,
        question: str,
        rrf_mode: str | None = None,
        weights: tuple[float, float] | None = None,
        router_path: str | None = None,
        q_vec: np.ndarray | None = None,
    ) -> tuple[str, tuple[float, float], np.ndarray]:
        """Resolve active RRF mode, (w_sparse, w_dense) weights, and query embedding vector."""
        mode = rrf_mode if rrf_mode is not None else self.cfg.get("rrf_mode", "static")
        if weights is None and mode not in VALID_RRF_MODES:
            raise ValueError(f"Unsupported rrf_mode '{mode}'. Expected one of {VALID_RRF_MODES}.")

        q = self.encode_query(question) if q_vec is None else q_vec

        if weights is not None:
            w_sparse, w_dense = float(weights[0]), float(weights[1])
        elif mode == "static":
            cfg_w = self.cfg.get("rrf_weights")
            if cfg_w and len(cfg_w) == 2 and rrf_mode is None:
                w_sparse, w_dense = float(cfg_w[0]), float(cfg_w[1])
            else:
                w_sparse, w_dense = DEFAULT_DENSE_PRIOR_WEIGHTS
        elif mode == "static_equal":
            w_sparse, w_dense = EQUAL_RRF_WEIGHTS
        else:  # adaptive_2b — lazy import so default startup incurs zero router/PyTorch overhead
            from src.nlp.adaptive_router import DEFAULT_ROUTER_PATH, load_cached_router

            ckpt = router_path or self.cfg.get("router_checkpoint") or str(DEFAULT_ROUTER_PATH)
            router = load_cached_router(str(ckpt))
            w_sparse, w_dense = router.predict_weights(q, question, idf_map=self.bm25.idf)

        return mode, (w_sparse, w_dense), q

    def rank_hybrid(
        self,
        question: str,
        weights: tuple[float, float] | None = None,
        rrf_mode: str | None = None,
        router_path: str | None = None,
        q_vec: np.ndarray | None = None,
    ) -> list[int]:
        k = self.cfg.get("rrf_k", 60)
        bm25_ranking = self.rank_bm25(question)
        _mode, (w_sparse, w_dense), q = self.resolve_rrf_weights(
            question, rrf_mode=rrf_mode, weights=weights, router_path=router_path, q_vec=q_vec
        )
        dense_ranking = self.rank_dense(question, q_vec=q)

        score = np.zeros(len(self.items))
        for weight, ranking in ((w_sparse, bm25_ranking), (w_dense, dense_ranking)):
            for rank, i in enumerate(ranking, start=1):
                score[i] += weight / (k + rank)
        return list(np.argsort(-score, kind="stable"))

    # --- columns forced by the question frame -------------------------------------------
    def forced(self, frame: dict | None, question: str = "", fact: str | None = None) -> list[int]:
        if not frame:
            return []
        refs = [c for v in frame["values"] for c in v["columns"]]
        refs += [c for concept in frame.get("concepts", []) for c in concept["columns"]]
        from src.nlp.entities import parent_child   # hierarchy keys used by the hint of the frame
        for c in list(refs):
            pc = parent_child(self.card, c.split("[")[0])
            if pc:
                refs += [f"{c.split('[')[0]}[{k}]" for k in pc]
        # "per product category", "by customer country": the best text column for each grouping phrase
        for phrase in frame.get("group_by", []):
            best = next((self.items[i]["ref"] for i in self.rank_dense(phrase)
                         if self.items[i]["kind"] == "column" and self.items[i]["table"].startswith("Dim")
                         and not self.items[i]["column"].endswith("Key")), None)
            if best:
                refs.append(best)
        # "how many resellers / distinct customers": the key of that dimension in the main fact
        if fact and ("count" in " ".join(frame["cues"]) or "how many" in question.lower()):
            q_lemmas = set(lemmas(question))
            for r in self.card["relationships"]:
                dim = r["to"].split("[")[0]
                if r["from"].startswith(fact + "[") and r["active"] and                         set(lemmas(split_identifier(dim.removeprefix("Dim")))) <= q_lemmas:
                    refs.append(r["from"])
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

    # --- main fact table ---------------------------------------------------------------------
    def main_fact(self, question: str, frame: dict | None, ranking: list[int]) -> str | None:
        """With several fact tables, the one the question is about. Three votes:
        1. the question names it: every word that only this fact's name has ("reseller", "quota",
           "call center", "inventory") -> strongest vote;
        2. a linked value that only this fact reaches ('Budget' is a DimScenario value, and only
           FactFinance uses DimScenario);
        3. retrieval: each of the top 15 retrieved items votes for its fact table with weight 1 / rank;
           a column for its own table, a library measure for the table its DAX uses ("revenue" ->
           Revenue -> FactInternetSales: the glossary sets the default meaning of business words)."""
        from src.extract_model import relationships_between

        facts = [t["name"] for t in self.card["tables"] if t["role"] == "fact"]
        if len(facts) < 2:
            return facts[0] if facts else None
        score = dict.fromkeys(facts, 0.0)
        q_lemmas = set(lemmas(question))
        words = {f: set(lemmas(split_identifier(f.removeprefix("Fact")))) for f in facts}
        for f in facts:
            own = words[f] - set().union(*(words[g] for g in facts if g != f))
            if own and own <= q_lemmas:
                score[f] += 10
        for v in (frame or {}).get("values", []):
            tables = {c.split("[")[0] for c in v["columns"]}
            reach = [f for f in facts if any(t == f or relationships_between(self.card, {f, t}) for t in tables)]
            for f in reach:
                score[f] += 2 / len(reach)
        for rank, i in enumerate(ranking[: self.cfg["top_k_columns"]], 1):
            it = self.items[i]
            tables = {it["table"]} if it["kind"] == "column" else                 {t for t, _ in re.findall(r"(\w+)\[([^\]]+)\]", it["dax"])}
            for t in tables & set(facts):
                score[t] += 1 / rank / len(tables & set(facts))
        # The library (business glossary) is written on one fact table: it is the default meaning of
        # "sales", "orders", "revenue". It gets a small prior, and wins against a "sibling" fact with
        # the same columns (FactResellerSales has Freight, TaxAmt... too) unless the question names it.
        default = self.default_fact()
        if default in score:
            score[default] += 0.5
        best = max(score, key=score.get)
        if default and best != default and score[best] < 10 and self.siblings(best, default):
            best = default
        return best

    def default_fact(self) -> str | None:
        facts = {t["name"] for t in self.card["tables"] if t["role"] == "fact"}
        used = [t for it in self.items if it["kind"] == "measure"
                for t in set(re.findall(r"(\w+)\[", it["dax"])) & facts]
        return max(set(used), key=used.count) if used else None

    def siblings(self, a: str, b: str) -> bool:
        """Two fact tables that share most of their column names (Internet and Reseller sales)."""
        cols = {t["name"]: {c["name"] for c in t["columns"]} for t in self.card["tables"]}
        return len(cols[a] & cols[b]) >= 0.5 * min(len(cols[a]), len(cols[b]))

    # --- glossary expansion ---------------------------------------------------------------
    def expanded(self, ranking: list[int], fact: str | None = None) -> list[int]:
        """Columns used by the DAX of the top retrieved library measures.

        The library is the business glossary: "revenue" retrieves the Revenue measure through its
        synonyms, and its expression SUM(FactInternetSales[SalesAmount]) points to the column that
        the word "revenue" alone never matches. The library is written on FactInternetSales; when the
        question is about another fact table, its columns are mapped to that table by name
        (FactResellerSales[SalesAmount]) or dropped if it has no such column.
        """
        by_ref = {it["ref"]: i for i, it in enumerate(self.items)}
        facts = {t["name"] for t in self.card["tables"] if t["role"] == "fact"}
        refs = []
        for i in self.measures(ranking, fact):
            for t, c in re.findall(r"(\w+)\[([^\]]+)\]", self.items[i]["dax"]):
                refs.append(f"{fact}[{c}]" if fact and t in facts and t != fact else f"{t}[{c}]")
        return list(dict.fromkeys(by_ref[r] for r in refs if r in by_ref))

    def measures(self, ranking: list[int], fact: str | None = None) -> list[int]:
        """Top library measures. They still serve as definitions for another fact table
        (profit = revenue - cost, mapped by `expanded`)."""
        return [i for i in ranking if self.items[i]["kind"] == "measure"][: self.cfg["top_k_measures"]]

    def measure_fits(self, i: int, fact: str | None) -> bool:
        """A ready-made measure is shown in the prompt only if it is written on the main fact table:
        Revenue = SUM(FactInternetSales[SalesAmount]) would answer a reseller question wrongly."""
        facts = {t["name"] for t in self.card["tables"] if t["role"] == "fact"}
        used = {t for t, _ in re.findall(r"(\w+)\[([^\]]+)\]", self.items[i]["dax"])} & facts
        return not fact or not used or used == {fact}

    # --- final selection ----------------------------------------------------------------
    def link(
        self,
        question: str,
        frame: dict | None = None,
        method: str = "hybrid",
        rrf_mode: str | None = None,
        weights: tuple[float, float] | None = None,
        router_path: str | None = None,
        q_vec: np.ndarray | None = None,
    ) -> dict:
        active_mode = rrf_mode if rrf_mode is not None else self.cfg.get("rrf_mode", "static")
        applied_weights: tuple[float, float] | None = None
        if method == "bm25":
            ranking = self.rank_bm25(question)
            applied_weights = (1.0, 0.0)
        elif method == "dense":
            ranking = self.rank_dense(question, q_vec=q_vec)
            applied_weights = (0.0, 1.0)
        elif method == "hybrid":
            active_mode, applied_weights, q = self.resolve_rrf_weights(
                question, rrf_mode=rrf_mode, weights=weights, router_path=router_path, q_vec=q_vec
            )
            ranking = self.rank_hybrid(
                question, weights=applied_weights, rrf_mode=active_mode, router_path=router_path, q_vec=q
            )
        else:
            raise ValueError(f"Unknown retrieval method: {method}")
        fact = self.main_fact(question, frame, ranking) if frame is not None else None
        boost = self.forced(frame, question, fact) + self.expanded(ranking, fact) if frame is not None else []
        order = list(dict.fromkeys(boost + ranking))
        columns = [self.items[i]["ref"] for i in order if self.items[i]["kind"] == "column"]
        if fact:
            # the main fact needs at least one value column ("budget" -> FactFinance[Amount])
            def is_value(ref):
                return ref.startswith(fact + "[") and not ref.endswith("Key]")
            if not any(is_value(c) for c in columns[: self.cfg["top_k_columns"]]):
                best = next((c for c in columns if is_value(c)), None)
                if best:
                    columns.remove(best)
                    columns.insert(0, best)
        measures = [self.items[i]["ref"] for i in order
                    if self.items[i]["kind"] == "measure" and self.measure_fits(i, fact)]
        return {
            "columns": columns[: self.cfg["top_k_columns"]],
            "measures": measures[: self.cfg["top_k_measures"]],
            "column_ranking": columns,
            "main_fact": fact,
            "rrf_mode": active_mode if method == "hybrid" else method,
            "rrf_weights": [round(applied_weights[0], 6), round(applied_weights[1], 6)],
        }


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

    parser = argparse.ArgumentParser(description="Run hybrid schema linking on a natural-language BI question.")
    parser.add_argument("question", nargs="*", help="Natural-language question to link against the schema.")
    parser.add_argument(
        "--rrf-mode",
        choices=VALID_RRF_MODES,
        default=None,
        help="Hybrid RRF fusion mode (default: nlp.rrf_mode in settings): 'static_equal' (0.50/0.50), "
             "'static' (nlp.rrf_weights) or 'adaptive_2b'.",
    )
    cli_args = parser.parse_args()

    idx = default_index()
    q = " ".join(cli_args.question) or "How many units of red products were sold in total?"
    frame = extract(q, idx.card)
    for method in ("bm25", "dense", "hybrid"):
        res = idx.link(q, None, method, rrf_mode=cli_args.rrf_mode)
        print(f"{method:7s} {res['rrf_weights']} columns: {res['columns'][:6]}")
    res = idx.link(q, frame, rrf_mode=cli_args.rrf_mode)
    print(
        f"\nhybrid ({res['rrf_mode']}, weights={res['rrf_weights']}) + question frame\n"
        f"  columns:  {res['columns']}\n  measures: {res['measures']}"
    )
