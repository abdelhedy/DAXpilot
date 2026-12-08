"""Prompt construction and parsing of the model answer (structured JSON output)."""
import json
import re

SYSTEM = """You are a Power BI expert. You write DAX queries against the data model described below.

Rules:
- Use only the tables and columns of the model, with their exact names.
- Write ONE DAX query (optional DEFINE block, then EVALUATE) that returns a table answering the question.
- Return only the columns the question asks for.
- Text filter values must match the listed values exactly.
- An INACTIVE relationship is only used if you activate it with USERELATIONSHIP inside CALCULATE or CALCULATETABLE.
- In SUMMARIZECOLUMNS, a filter argument must be a table (e.g. TREATAS({{2013}}, DimDate[CalendarYear])),
  never a boolean expression such as DimDate[CalendarYear] = 2013. Its arguments come in this order:
  group-by columns, then filter tables, then "name", expression pairs.
- Put the aggregations inside SUMMARIZECOLUMNS as "name", expression pairs: the filter tables of
  SUMMARIZECOLUMNS do NOT reach an ADDCOLUMNS written around it. Inside ADDCOLUMNS or FILTER, wrap
  each aggregation in CALCULATE and repeat the filters it needs.
- DAX has no ";" statement separator: VAR ... VAR ... RETURN, with nothing between them.
- If the question cannot be answered with this model, or is too ambiguous, refuse.

Answer with a JSON object only, no other text:
{{"plan": "one or two sentences: measure, filters, grouping, date relationship to use",
  "status": "answer" or "cannot_answer",
  "dax": "the DAX query (empty string when refusing)",
  "reason": "why you refuse (empty string when answering)"}}

{model_card}"""

LIBRARY_BLOCK = """

VALIDATED MEASURES LIBRARY
These measures do NOT exist in the model yet. They are validated definitions that you must reuse.
When the question needs one of them:
- define it in the DEFINE block, with exactly the expression given below,
- then reference it by its name only, in brackets: [{example_name}].
  Never write the table name in a measure reference: [{example_table}[{example_name}]] is invalid DAX.
  The table name only appears in the DEFINE line.
Every measure you reference must be defined in the DEFINE block of your query, otherwise the query fails.

Example:
DEFINE
    MEASURE {example_table}[{example_name}] = {example_dax}
EVALUATE
ROW("{example_name}", CALCULATE([{example_name}]))

{measures}"""

RETRY_ERROR = """The query failed in Power BI with this error:
{error}

Fix the query. Answer with the same JSON format."""

RETRY_EMPTY = """The query ran but returned {what}. Check the filters, the text values and the relationship used.
If the query is right, return it unchanged. Answer with the same JSON format."""


def format_library(library: list[dict]) -> str:
    lines = []
    for m in library:
        synonyms = ", ".join(m.get("synonyms", []))
        lines.append(f"- {m['table']}[{m['name']}] (synonyms: {synonyms}): {m['definition']}")
        lines.append(f"  = {m['dax']}")
    return "\n".join(lines)


def build_messages(model_card: str, question: str, library: list[dict] | None = None,
                   frame_text: str = "") -> list[dict]:
    system = SYSTEM.format(model_card=model_card)
    if library:
        example = library[0]
        system += LIBRARY_BLOCK.format(measures=format_library(library), example_table=example["table"],
                                       example_name=example["name"], example_dax=example["dax"])
    user = f"Question: {question}"
    if frame_text:
        user += "\n\n" + frame_text
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def parse_answer(text: str) -> tuple[str, str, str]:
    """Returns (output_type, content, plan): ("cannot_answer", reason, plan) or ("dax", query, plan).

    Reads the JSON answer; falls back to the older free-text format (```dax block or CANNOT_ANSWER:)
    when the model did not return valid JSON.
    """
    data = _json(text)
    if data is not None:
        plan = str(data.get("plan", "")).strip()
        status = str(data.get("status", "")).lower()
        dax = str(data.get("dax") or "").strip()
        if status == "cannot_answer" or not dax:
            return "cannot_answer", str(data.get("reason") or "no reason given").strip(), plan
        if "\\n" in dax and "\n" not in dax:  # escaped twice by the model: "DEFINE\\n  MEASURE ..."
            dax = dax.replace("\\n", "\n").replace("\\t", "\t").replace('\\"', '"')
        return "dax", _strip_fence(dax), plan

    # JSON-looking but invalid (e.g. unescaped quotes inside the query): read the fields leniently
    if '"dax"' in text:
        status = re.search(r'"status"\s*:\s*"(\w+)"', text)
        dax = re.search(r'"dax"\s*:\s*"(.*)"\s*,\s*"reason"', text, re.DOTALL) or \
            re.search(r'"dax"\s*:\s*"(.*)"\s*}', text, re.DOTALL)
        if status and status.group(1).lower() == "cannot_answer":
            reason = re.search(r'"reason"\s*:\s*"(.*?)"', text)
            return "cannot_answer", reason.group(1) if reason else "no reason given", ""
        if dax:
            query = dax.group(1).replace("\\n", "\n").replace('\\"', '"').strip()
            return "dax", _strip_fence(query), ""

    match = re.search(r"CANNOT_ANSWER:\s*(.*)", text)
    if match:
        return "cannot_answer", match.group(1).strip(), ""
    block = re.search(r"```(?:dax)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return "dax", (block.group(1) if block else text).strip(), ""


def _json(text: str) -> dict | None:
    text = _strip_fence(text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _strip_fence(text: str) -> str:
    m = re.fullmatch(r"\s*```[a-zA-Z]*\s*(.*?)\s*```\s*", text, re.DOTALL)
    return m.group(1) if m else text
