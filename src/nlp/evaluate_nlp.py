"""Evaluate the NLP layer on its own, without any LLM call.

The gold information is read automatically from each question's reference SQL:
- columns used outside the JOIN ... ON clauses  -> schema linking (recall@k)
- string literals in WHERE ('France', 'Red')    -> value linking
- years compared with a year column (= 2012)    -> year extraction
- FiscalYear / FiscalQuarter used or not        -> fiscal vs calendar
- fact date key joined to the date table        -> date role (order / ship / due)

python -m src.nlp.evaluate_nlp
Output: results/nlp_evaluation.md
"""
import json
import re

import pandas as pd

from src.config import load_questions, load_settings, load_yaml, path
from src.extract_model import card_to_text
from src.nlp.entities import _date_roles, extract, predicted_roles
from src.nlp.schema_linking import default_index
from src.nlp.text import split_identifier
from src.prompts import format_library

ON_RE = re.compile(r"\bON\b(.*?)(?=\bJOIN\b|\bWHERE\b|\bGROUP\b|\bORDER\b|;|$)", re.I | re.S)
ALIAS_RE = re.compile(r"\b(?:FROM|JOIN)\s+(\w+)\s+(\w+)", re.I)
REF_RE = re.compile(r"\b(\w+)\.(\w+)\b")


def gold_from_sql(sql: str, card: dict) -> dict:
    aliases = {a: t for t, a in ALIAS_RE.findall(sql)}
    on_text = " ".join(ON_RE.findall(sql))
    body = ON_RE.sub(" ", sql)
    columns = sorted({f"{aliases[a]}[{c}]" for a, c in REF_RE.findall(body) if a in aliases})
    date = (card.get("date_table") or {}).get("table")
    roles = set()
    for a, c in REF_RE.findall(on_text):
        if a in aliases and aliases[a] != date and c.lower().endswith("datekey"):
            role = " ".join(w for w in split_identifier(c).split() if w not in ("date", "key"))
            if role:   # a plain DateKey (finance, quota...) has no role to choose
                roles.add(role)
    where = sql.split("WHERE", 1)[1] if "WHERE" in sql.upper() else ""
    return {
        "columns": columns,
        "values": re.findall(r"=\s*'([^']+)'", where),
        "years": sorted({int(y) for y in re.findall(r"Year\s*=\s*(\d{4})", sql)}),
        "fiscal": bool(re.search(r"\bFiscal", sql)),
        "roles": roles,
    }


def recall(found: list[str], gold: list[str]) -> float:
    return len(set(found) & set(gold)) / len(gold) if gold else 1.0


def main():
    cfg = load_settings()["nlp"]
    idx = default_index()
    card, library = idx.card, load_yaml("library")
    questions = [q for q in load_questions() if q["expected"] == "answer"]
    k = cfg["top_k_columns"]
    full_card = card_to_text(card)
    full_lib = format_library(library)

    rows, details = [], []
    for q in questions:
        gold = gold_from_sql(q["reference_sql"], card)
        frame = extract(q["question"], card)
        row = {"id": q["id"], "level": q["level"], "gold columns": len(gold["columns"])}
        for method in ("bm25", "dense", "hybrid"):
            ranking = idx.link(q["question"], None, method)["column_ranking"]
            row[f"{method} R@5"] = recall(ranking[:5], gold["columns"])
            row[f"{method} R@{k}"] = recall(ranking[:k], gold["columns"])
        linked = idx.link(q["question"], frame)
        row[f"hybrid+frame R@{k}"] = recall(linked["columns"], gold["columns"])
        row["all found"] = set(gold["columns"]) <= set(linked["columns"])

        found_values = {v["value"] for v in frame["values"]}
        row["values"] = recall([v for v in gold["values"] if v.lower() in found_values], gold["values"])
        # precision: no word linked to a value the query does not filter on ("revenue" -> AccountType 'Revenue')
        spurious = sorted(found_values - {v.lower() for v in gold["values"]})
        row["no spurious value"] = not spurious
        facts = {t["name"] for t in card["tables"] if t["role"] == "fact"}
        gold_facts = {c.split("[")[0] for c in gold["columns"]} & facts
        predicted_fact = linked["main_fact"] or next(iter(facts))
        row["main fact"] = predicted_fact in gold_facts if gold_facts else True
        frame_years = set(frame["years"]) | {int(d[:4]) for d in frame["dates"]}
        row["years"] = set(gold["years"]) <= frame_years
        row["fiscal"] = gold["fiscal"] == frame["fiscal"]
        row["date role"] = predicted_roles(frame, card) == gold["roles"] if gold["roles"] else True

        pruned = card_to_text(card, linked["columns"])
        lib = format_library([m for m in library if m["name"] in linked["measures"]])
        row["prompt chars"] = len(full_card) + len(full_lib)
        row["pruned chars"] = len(pruned) + len(lib)
        rows.append(row)
        missing = sorted(set(gold["columns"]) - set(linked["columns"]))
        if missing or row["values"] < 1 or spurious or not row["main fact"] or not row["years"]                 or not row["fiscal"] or not row["date role"]:
            details.append(f"- **{q['id']}** {q['question']}  \n  missing columns: {missing or '-'}; "
                           f"gold values {gold['values'] or '-'} vs found {sorted(found_values) or '-'}; "
                           f"main fact {predicted_fact} vs gold {sorted(gold_facts) or '-'}; "
                           f"gold roles {sorted(gold['roles']) or '-'} vs predicted {sorted(predicted_roles(frame, card))}")

    df = pd.DataFrame(rows)
    pct = lambda s: f"{100 * s.mean():.0f}%"
    schema = pd.DataFrame([
        {"Method": "BM25 (lemmas)", "Recall@5": pct(df["bm25 R@5"]), f"Recall@{k}": pct(df[f"bm25 R@{k}"])},
        {"Method": "Dense (embeddings)", "Recall@5": pct(df["dense R@5"]), f"Recall@{k}": pct(df[f"dense R@{k}"])},
        {"Method": "Hybrid (RRF)", "Recall@5": pct(df["hybrid R@5"]), f"Recall@{k}": pct(df[f"hybrid R@{k}"])},
        {"Method": "Hybrid + question frame + glossary", "Recall@5": "-", f"Recall@{k}": pct(df[f"hybrid+frame R@{k}"])},
    ])
    entities = pd.DataFrame([
        {"Extraction": "Filter values linked (e.g. 'France', 'Red')", "Score": pct(df["values"])},
        {"Extraction": "No spurious value link (precision)", "Score": pct(df["no spurious value"])},
        {"Extraction": "Main fact table (when the model has several)", "Score": pct(df["main fact"])},
        {"Extraction": "Years found", "Score": pct(df["years"])},
        {"Extraction": "Fiscal vs calendar", "Score": pct(df["fiscal"])},
        {"Extraction": "Date role (order / ship / due)", "Score": pct(df["date role"])},
        {"Extraction": "Questions with every needed column in the prompt", "Score": pct(df["all found"])},
    ])
    saving = 1 - df["pruned chars"].sum() / df["prompt chars"].sum()

    text = (f"## NLP layer evaluation ({len(df)} answerable questions)\n\n"
            f"Model: {card['model']}: {len(card['tables'])} tables "
            f"({sum(t['role'] == 'fact' for t in card['tables'])} fact tables), "
            f"{sum(len(t['columns']) for t in card['tables'])} columns, {len(card['relationships'])} relationships.  \n"
            f"Gold information is read from the reference SQL. Embedding model: `{cfg['embedding_model']}`.\n\n"
            f"### Schema linking: share of the needed columns that are retrieved\n\n{schema.to_markdown(index=False)}\n\n"
            f"### Question frame\n\n{entities.to_markdown(index=False)}\n\n"
            f"### Prompt size\n\nModel card + library: {df['prompt chars'].mean() / 4:.0f} tokens on average (~ chars/4) "
            f"in full, {df['pruned chars'].mean() / 4:.0f} after schema linking (-{100 * saving:.0f}%).\n\n"
            f"### Questions with a miss\n\n" + ("\n".join(details) or "None.") + "\n")
    out = path("nlp_evaluation")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
