"""Question frame: what the question asks for, extracted before calling the LLM.

NLP course ch. II (tokenization, lemmatization) and named-entity style extraction:
- numbers and dates (rules + spaCy part-of-speech tags),
- ranking (superlatives found with the JJS/RBS tags: "highest", "most", "lowest"),
- date role ("shipped" -> the ship date relationship), read from the model's relationships,
- values ("France", "Bikes", "red") linked to the columns that contain them, by exact or fuzzy
  matching against the sample values of the model card (no value is hard-coded),
- grouping phrases ("per sales territory country") from spaCy noun chunks.

Everything specific to the data comes from the model card, so the same code works on another model.

Try it:  python -m src.nlp.entities "What was the revenue of orders shipped in 2012?"
"""
import json
import re
import sys

from rapidfuzz import fuzz

from src.config import load_settings, path
from src.nlp.text import lemmas, nlp, split_identifier

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
DESC_WORDS = {"high", "large", "big", "most", "good", "great", "top", "many"}
ASC_WORDS = {"low", "small", "least", "few", "bad", "little"}
# lemma -> calculation cue shown to the LLM
CUES = {
    "average": "average", "mean": "average",
    "total": "sum / total", "sum": "sum / total",
    "distinct": "distinct count", "unique": "distinct count",
    "rate": "ratio (a rate, not an amount)", "ratio": "ratio (a rate, not an amount)",
    "percentage": "ratio (a rate, not an amount)", "share": "ratio (a rate, not an amount)",
    "growth": "comparison between two periods", "compare": "comparison between two periods",
}
YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
DATE_RES = [
    re.compile(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", re.I),   # June 30, 2013
    re.compile(r"\b(\d{1,2})\s+(" + "|".join(MONTHS) + r"),?\s+(\d{4})\b", re.I),   # 30 June 2013
]
ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
QUARTER_RE = re.compile(r"\bQ([1-4])\b|\b(first|second|third|fourth)\s+quarter\b", re.I)


def _date_roles(card: dict) -> list[dict]:
    """Roles of the date table: 'OrderDateKey' -> 'order', 'ShipDateKey' -> 'ship'."""
    date = card.get("date_table") or {}
    roles = []
    for r in card["relationships"]:
        if r["to"].split("[")[0] != date.get("table"):
            continue
        column = r["from"].split("[")[1].rstrip("]")
        words = [w for w in split_identifier(column).split() if w not in ("date", "key", "id")]
        if words:
            roles.append({"role": " ".join(words), "relationship": f"{r['from']} -> {r['to']}", "active": r["active"]})
    return roles


def _value_index(card: dict, min_len: int) -> dict[str, list[str]]:
    """lowercased sample value -> columns that contain it."""
    index = {}
    for t in card["tables"]:
        for c in t["columns"]:
            for v in c.get("value_index") or c.get("sample_values", []):
                if len(v) < min_len or v.replace(".", "").isdigit():
                    continue
                index.setdefault(v.lower(), []).append(f"{t['name']}[{c['name']}]")
    return index


def _schema_words(card: dict) -> set[str]:
    """Lemmas of the words in table and column names: 'AnnualRevenue' -> annual, revenue."""
    names = [t["name"].removeprefix("Dim").removeprefix("Fact") for t in card["tables"]]
    names += [c["name"] for t in card["tables"] for c in t["columns"]]
    return set(lemmas(" ".join(split_identifier(n) for n in names)))


def _link_values(doc, index: dict, threshold: int, skip: list[tuple[int, int]] = (),
                 schema_words: set[str] = frozenset()) -> list[dict]:
    """Longest n-grams first; a token used by one match is not reused.
    skip: character ranges already explained (dates), whose tokens are not linked to values.
    schema_words: a single word that names a table or column ("revenue", "customers", "units") is
    read as that column, not as a value: in the full model 'Revenue' is also an AccountType value."""
    words = [t for t in doc if not t.is_punct]
    used = {t.i for t in doc if any(a <= t.idx < b for a, b in skip)}
    found = []
    for n in range(4, 0, -1):
        for i in range(len(words) - n + 1):
            span = words[i:i + n]
            if any(t.i in used for t in span) or span[0].is_stop or span[-1].is_stop or span[0].like_num:
                continue
            # a schema word is a column, not a value... unless a cue says it is a value ("because of the price")
            prev = " ".join(t.lower_ for t in doc[max(span[0].i - 3, 0):span[0].i])
            if n == 1 and span[0].lemma_.lower() in schema_words and \
                    not re.search(r"\b(because of( the)?|reason( is)?)$", prev):
                continue
            surface = " ".join(t.text.lower() for t in span)
            lemma = " ".join(t.lemma_.lower() for t in span)
            best, score = None, 0
            for value in index:
                if value in (surface, lemma) or (n == 1 and value.endswith("s") and value[:-1] == lemma):
                    best, score = value, 100
                    break
                if len(value) >= 5 and abs(len(value) - len(surface)) <= 3:
                    s = fuzz.ratio(value, surface)
                    if s > score:
                        best, score = value, s
            if best and score >= threshold:
                used.update(t.i for t in span)
                found.append({"text": " ".join(t.text for t in span), "value": best,
                              "columns": index[best], "score": score})
    return found


def _ranking(doc) -> dict | None:
    for t in doc:
        if t.tag_ in ("JJS", "RBS") or t.lower_ == "top":
            lemma = t.lemma_.lower()
            order = "ascending (lowest first)" if lemma in ASC_WORDS or t.lower_ in ("least", "fewest") \
                else "descending (highest first)"
            numbers = [int(x.text) for x in doc if x.like_num and x.text.isdigit()
                       and not YEAR_RE.fullmatch(x.text) and x.i < t.i + 3]
            return {"n": numbers[0] if numbers else 1, "order": order, "word": t.text}
    return None


def _group_by(doc) -> list[str]:
    phrases = []
    for chunk in doc.noun_chunks:
        first = chunk[0]
        prev = doc[chunk.start - 1] if chunk.start > 0 else None
        if first.lower_ in ("each", "every") or (prev is not None and prev.lower_ in ("per", "by", "each", "every")):
            words = [t.text for t in chunk if t.lower_ not in ("each", "every", "the")]
            if words:
                phrases.append(" ".join(words))
    return phrases


def extract(question: str, card: dict) -> dict:
    cfg = load_settings()["nlp"]
    doc = nlp()(question)
    lemma_set = {t.lemma_.lower() for t in doc}
    text = question.lower()

    dates, date_spans = [], []
    for rx in DATE_RES:
        for m in rx.finditer(question):
            date_spans.append(m.span())
            g = m.groups()
            month, day = (g[0], g[1]) if not g[0].isdigit() else (g[1], g[0])
            dates.append(f"{g[2]}-{MONTHS.index(month.lower()) + 1:02d}-{int(day):02d}")
    for m in ISO_RE.finditer(question):
        dates.append("-".join(m.groups()))
        date_spans.append(m.span())
    date_years = {d[:4] for d in dates}
    years = sorted({int(y) for y in YEAR_RE.findall(question)} - {int(y) for y in date_years})

    months = sorted({MONTHS.index(t.lower_) + 1 for t in doc if t.lower_ in MONTHS} -
                    {int(d[5:7]) for d in dates})
    quarters = sorted({int(m.group(1)) if m.group(1) else
                       ["first", "second", "third", "fourth"].index(m.group(2).lower()) + 1
                       for m in QUARTER_RE.finditer(question)})

    roles = [r for r in _date_roles(card) if set(r["role"].split()) <= lemma_set]
    cues = sorted({label for lemma, label in CUES.items() if lemma in lemma_set})
    if "how many" in text:
        cues.append("count")
    if "year-to-date" in text or "year to date" in text or re.search(r"\bytd\b", text):
        cues.append("year-to-date (cumulative since January 1)")

    return {
        "question": question,
        "years": years,
        "dates": dates,
        "months": months,
        "quarters": quarters,
        "fiscal": "fiscal" in lemma_set,
        "ranking": _ranking(doc),
        "date_roles": roles,
        "values": _link_values(doc, _value_index(card, cfg["min_value_length"]), cfg["fuzzy_threshold"], date_spans,
                              _schema_words(card)),
        "group_by": _group_by(doc),
        "cues": cues,
        "concepts": _concepts(lemma_set, card),
    }


def _concepts(lemma_set: set[str], card: dict) -> list[dict]:
    """Glossary concepts named by the question ("salesperson" -> employee name columns)."""
    glossary = path("glossary")
    if not glossary.exists():
        return []
    import yaml

    known = {f"{t['name']}[{c['name']}]" for t in card["tables"] for c in t["columns"]}
    found = []
    for entry in yaml.safe_load(glossary.read_text(encoding="utf-8")) or []:
        columns = [c for c in entry["columns"] if c in known]
        if columns and any(set(lemmas(term)) <= lemma_set for term in entry["terms"]):
            found.append({"columns": columns, "hint": entry["hint"]})
    return found


def predicted_roles(frame: dict, card: dict) -> set[str]:
    """Date roles the query needs.

    A named inactive role ("shipped", "due") wins: in "orders shipped in 2012", "orders" is the
    sales order, not the order date. The active (default) role is added when nothing else is named,
    or when there are more periods than named inactive roles ("placed in 2012 but shipped in 2013").
    """
    inactive = {r["role"] for r in frame["date_roles"] if not r["active"]}
    periods = len(frame["years"]) + len(frame["dates"])
    active = [r["role"] for r in _date_roles(card) if r["active"]]
    roles = set(inactive)
    if active and (not inactive or periods > len(inactive)):
        roles.add(active[0])
    return roles


def parent_child(card: dict, table: str) -> tuple[str, str] | None:
    """(key, parent key) of a parent-child hierarchy table: DimAccount -> (AccountKey, ParentAccountKey)."""
    t = next((t for t in card["tables"] if t["name"] == table), None)
    names = {c["name"] for c in t["columns"]} if t else set()
    for c in names:
        if c.startswith("Parent") and c.endswith("Key") and c.removeprefix("Parent") in names:
            return c.removeprefix("Parent"), c
    return None


def frame_to_text(frame: dict, card: dict, columns: list[str] | None = None, fact: str | None = None) -> str:
    """The frame as hints for the prompt. Empty string when nothing was found.
    columns, fact: the columns kept by schema linking and the main fact table it chose (models with
    several fact tables); only that table's date roles are shown."""
    lines = []
    facts = {t["name"] for t in card["tables"] if t["role"] == "fact"}
    if len(facts) < 2:
        fact = None
    if fact:
        others = sorted({c.split("[")[0] for c in columns or []} - {fact} & facts)
        lines.append(f"- Main fact table (schema linking): {fact}"
                     + (f"; also retrieved: {', '.join(others)}, use them only if the question needs them"
                        if others else ""))
    if frame["years"]:
        kind = "fiscal" if frame["fiscal"] else "calendar"
        lines.append(f"- Year(s): {', '.join(map(str, frame['years']))} ({kind} year"
                     f"{'' if kind == 'calendar' else ': use the fiscal columns of the date table, not the calendar ones'})")
    elif frame["fiscal"]:
        lines.append("- Fiscal period: use the fiscal columns of the date table, not the calendar ones")
    if frame["dates"]:
        lines.append(f"- Date(s): {', '.join(frame['dates'])}")
    if frame["months"]:
        lines.append(f"- Month number(s): {', '.join(map(str, frame['months']))}")
    if frame["quarters"]:
        lines.append(f"- Quarter(s): {', '.join(map(str, frame['quarters']))}")
    if frame["ranking"]:
        r = frame["ranking"]
        lines.append(f"- Ranking: keep the top {r['n']}, {r['order']} (word: \"{r['word']}\")")
    has_period = frame["years"] or frame["dates"] or frame["months"] or frame["quarters"]
    needed = predicted_roles(frame, card)
    inactive_named = any(not r["active"] for r in frame["date_roles"])
    if has_period or inactive_named:
        for r in _date_roles(card):
            if r["role"] not in needed or (fact and not r["relationship"].startswith(fact + "[")):
                continue
            if not r["active"]:
                lines.append(f"- Date role \"{r['role']}\": {r['relationship']} is INACTIVE, "
                             f"activate it with USERELATIONSHIP inside CALCULATE")
            elif inactive_named:
                lines.append(f"- The other period uses the active relationship ({r['relationship']}): "
                             f"two date roles are filtered at once")
            else:
                lines.append(f"- Date role: the active relationship ({r['relationship']})")
    for v in frame["values"]:
        cols = v["columns"]
        where = cols[0] if len(cols) == 1 else ", ".join(cols) + " (choose the one that fits the meaning)"
        value = _original_case(v['value'], card)
        lines.append(f"- Value \"{v['text']}\" = '{value}' in {where}")
        for col in cols:
            table = col.split("[")[0]
            pc = parent_child(card, table)
            if pc:
                key, parent = (f"{table}[{k}]" for k in pc)
                lines.append(f"  {table} is a parent-child hierarchy: '{value}' may be a parent whose amounts are "
                             f"on its children. Filter the row AND its children: VAR k = LOOKUPVALUE({key}, {col}, "
                             f"\"{value}\") and the filter FILTER(ALL({table}), {key} = k || {parent} = k)")
    for c in frame.get("concepts", []):
        lines.append(f"- {c['hint']}")
    if frame["group_by"]:
        lines.append(f"- Group by: {', '.join(frame['group_by'])}")
    if frame["cues"]:
        lines.append(f"- Calculation: {', '.join(frame['cues'])}")
    if not lines:
        return ""
    return "QUESTION ANALYSIS (automatic NLP pre-processing; use it, but trust the model if they disagree):\n" + \
        "\n".join(lines)


def _original_case(value: str, card: dict) -> str:
    for t in card["tables"]:
        for c in t["columns"]:
            for v in c.get("value_index") or c.get("sample_values", []):
                if v.lower() == value:
                    return v
    return value


if __name__ == "__main__":
    card = json.loads(path("model_card_json").read_text(encoding="utf-8"))
    q = " ".join(sys.argv[1:]) or "What was the revenue of the Bikes category per sales territory country in 2013?"
    f = extract(q, card)
    print(json.dumps(f, indent=2, ensure_ascii=False))
    print()
    print(frame_to_text(f, card))
