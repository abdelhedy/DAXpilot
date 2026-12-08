"""Stateless 6-D lexical feature extraction f_lex(q) for Track 2B Query-Adaptive Weighted RRF.

Features (all normalized to [0, 1], computed in ~0.01 ms on CPU without invoking spaCy):
  0. log_token_len       : log(1 + N_tokens) / log(1 + 64)
  1. digit_ratio         : count(digits) / max(1, len(chars))
  2. uppercase_acronyms  : count(ALL_CAPS_tokens) / max(1, N_tokens)
  3. symbol_hyphen_ratio : count(-, _, /, .) / max(1, len(chars))
  4. has_quotes          : 1.0 if quote characters present else 0.0
  5. max_idf_norm        : max normalized corpus IDF of query tokens against SchemaIndex terms
"""
from __future__ import annotations

import math
import re
from typing import Mapping

import numpy as np

FEATURE_NAMES = (
    "log_token_len",
    "digit_ratio",
    "uppercase_acronyms",
    "symbol_hyphen_ratio",
    "has_quotes",
    "max_idf_norm",
)
LEXICAL_DIM = len(FEATURE_NAMES)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
_LOG_DENOM = math.log1p(64.0)
_SYMBOL_CHARS = frozenset({"-", "_", "/", "."})
_QUOTE_CHARS = frozenset({'"', "'", "\u201c", "\u201d", "\u2018", "\u2019", "`"})


def _token_lemma_candidates(token: str) -> tuple[str, ...]:
    """Lightweight morphology fallback so fast regex tokens hit lemmatized BM25 IDF keys."""
    low = token.lower()
    if len(low) <= 3:
        return (low,)
    cands = [low]
    if low.endswith("ies") and len(low) > 4:
        cands.append(low[:-3] + "y")
    elif low.endswith("es") and len(low) > 4:
        cands.append(low[:-2])
        cands.append(low[:-1])
    elif low.endswith("s") and not low.endswith("ss"):
        cands.append(low[:-1])
    elif low.endswith("ed") and len(low) > 4:
        cands.append(low[:-2])
        cands.append(low[:-1])
        if len(low) > 5 and low[-3] == low[-4]:
            cands.append(low[:-3])
    elif low.endswith("ing") and len(low) > 5:
        cands.append(low[:-3])
        cands.append(low[:-3] + "e")
        if len(low) > 6 and low[-4] == low[-5]:
            cands.append(low[:-4])
    return tuple(cands)


def max_positive_idf(idf_map: Mapping[str, float] | None) -> float:
    """Maximum positive IDF across the indexed schema corpus."""
    if not idf_map:
        return 0.0
    m = max(idf_map.values(), default=0.0)
    return float(m) if m > 0.0 else 0.0


def extract_lexical_features(
    query: str,
    idf_map: Mapping[str, float] | None = None,
    max_corpus_idf: float | None = None,
) -> np.ndarray:
    """Compute the 6-D normalized float32 lexical feature vector f_lex(q)."""
    text = query or ""
    n_chars = len(text)
    tokens = _TOKEN_RE.findall(text)
    n_tokens = len(tokens)

    # 0. log_token_len
    log_token_len = min(1.0, math.log1p(n_tokens) / _LOG_DENOM) if n_tokens else 0.0

    # 1. digit_ratio
    digit_count = sum(1 for ch in text if ch.isdigit())
    digit_ratio = digit_count / max(1, n_chars)

    # 2. uppercase_acronyms (ALL_CAPS alphabetic tokens of length >= 2, e.g. YTD, AOV, AU, XL, CM)
    all_caps_count = sum(1 for tok in tokens if len(tok) >= 2 and tok.isalpha() and tok.isupper())
    uppercase_acronyms = all_caps_count / max(1, n_tokens)

    # 3. symbol_hyphen_ratio
    sym_count = sum(1 for ch in text if ch in _SYMBOL_CHARS)
    symbol_hyphen_ratio = sym_count / max(1, n_chars)

    # 4. has_quotes
    has_quotes = 1.0 if any(ch in _QUOTE_CHARS for ch in text) else 0.0

    # 5. max_idf_norm
    max_idf_norm = 0.0
    if idf_map and tokens:
        denom = max_corpus_idf if (max_corpus_idf is not None and max_corpus_idf > 0.0) else max_positive_idf(idf_map)
        if denom > 0.0:
            best_idf = 0.0
            for tok in tokens:
                for cand in _token_lemma_candidates(tok):
                    val = idf_map.get(cand, 0.0)
                    if val > best_idf:
                        best_idf = val
            if best_idf > 0.0:
                max_idf_norm = min(1.0, float(best_idf) / denom)

    return np.array(
        [
            log_token_len,
            digit_ratio,
            uppercase_acronyms,
            symbol_hyphen_ratio,
            has_quotes,
            max_idf_norm,
        ],
        dtype=np.float32,
    )


if __name__ == "__main__":
    import argparse
    import json

    from src.nlp.schema_linking import default_index

    parser = argparse.ArgumentParser(
        prog="python -m src.nlp.lexical_features",
        description="Extract the 6-D normalized lexical feature vector f_lex(q) for a BI query.",
    )
    parser.add_argument(
        "query",
        nargs="*",
        help="Query string to inspect (defaults to a sample BI query).",
    )
    ns = parser.parse_args()
    q_str = " ".join(ns.query) or "What was the revenue of 'Red' products in 2013?"
    idx = default_index()
    vec = extract_lexical_features(q_str, idf_map=idx.bm25.idf)
    print(json.dumps({"query": q_str, "features": dict(zip(FEATURE_NAMES, [round(float(v), 6) for v in vec]))}, indent=2))
