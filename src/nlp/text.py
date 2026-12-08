"""Shared text processing: spaCy pipeline, identifier splitting, lemmatized tokens.

NLP course ch. II: tokenization, normalisation (lowercasing), lemmatization, stop words.
"""
import re
from functools import lru_cache

from src.config import load_settings


@lru_cache(maxsize=1)
def nlp():
    import spacy

    name = load_settings()["nlp"]["spacy_model"]
    try:
        return spacy.load(name)
    except OSError as e:
        raise SystemExit(f"spaCy model '{name}' is missing. Install it with: python -m spacy download {name}") from e


def split_identifier(name: str) -> str:
    """'EnglishProductCategoryName' -> 'english product category name', 'TaxAmt' -> 'tax amt'."""
    words = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    words = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", words)
    return re.sub(r"[_\W]+", " ", words).strip().lower()


def lemmas(text: str, drop_stop_words: bool = True) -> list[str]:
    """Lowercased lemmas of the content words (stop words and punctuation removed).

    Stop words are dropped here because these tokens feed BM25 retrieval, where "the", "of", "was"
    only add noise. Negation is irrelevant for schema retrieval, so the usual warning does not apply.
    """
    doc = nlp()(text)
    return [t.lemma_.lower() for t in doc
            if not t.is_punct and not t.is_space and not (drop_stop_words and t.is_stop)]
