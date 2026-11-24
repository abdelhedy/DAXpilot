"""Prompt construction and parsing of the model answer."""
import re

SYSTEM = """You are a Power BI expert. You write DAX queries against the data model described below.

Rules:
- Use only the tables and columns of the model, with their exact names.
- Return ONE DAX query (optional DEFINE block, then EVALUATE) that returns a table answering the question.
- Text filter values must match the listed values exactly.
- An INACTIVE relationship is only used if you activate it with USERELATIONSHIP inside CALCULATE or CALCULATETABLE.
- If the question cannot be answered with this model, or is too ambiguous, reply exactly:
  CANNOT_ANSWER: <short reason>
- Output only the DAX query inside a ```dax code block. No explanation.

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


def format_library(library: list[dict]) -> str:
    lines = []
    for m in library:
        synonyms = ", ".join(m.get("synonyms", []))
        lines.append(f"- {m['table']}[{m['name']}] (synonyms: {synonyms}): {m['definition']}")
        lines.append(f"  = {m['dax']}")
    return "\n".join(lines)


def build_messages(model_card: str, question: str, library: list[dict] | None = None) -> list[dict]:
    system = SYSTEM.format(model_card=model_card)
    if library:
        example = library[0]
        system += LIBRARY_BLOCK.format(measures=format_library(library), example_table=example["table"],
                                       example_name=example["name"], example_dax=example["dax"])
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Question: {question}"},
    ]


def parse_answer(text: str) -> tuple[str, str]:
    """Returns (output_type, content): ("cannot_answer", reason) or ("dax", query)."""
    match = re.search(r"CANNOT_ANSWER:\s*(.*)", text)
    if match:
        return "cannot_answer", match.group(1).strip()
    block = re.search(r"```(?:dax)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return "dax", (block.group(1) if block else text).strip()
