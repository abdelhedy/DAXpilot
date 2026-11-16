"""Build the model card (structure of the data model) from SQL Server metadata.

Run once, and again whenever the model changes:  python -m src.extract_model
Outputs: data/model_card.json (for code) and data/model_card.txt (for the prompt).
"""
import json

from src.config import load_settings, path
from src.db import query

TEXT_TYPES = {"nvarchar", "varchar", "nchar", "char"}
SKIP_TYPES = {"varbinary", "binary", "image", "xml", "geography", "geometry"}


def get_columns(schema: str, tables: list[str]):
    marks = ",".join("?" * len(tables))
    return query(
        f"""SELECT TABLE_NAME, COLUMN_NAME, DATA_TYPE
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_SCHEMA = ? AND TABLE_NAME IN ({marks})
            ORDER BY TABLE_NAME, ORDINAL_POSITION""",
        (schema, *tables),
    )


def get_foreign_keys():
    return query(
        """SELECT tp.name AS from_table, cp.name AS from_column,
                  tr.name AS to_table,   cr.name AS to_column
           FROM sys.foreign_keys fk
           JOIN sys.foreign_key_columns fkc ON fk.object_id = fkc.constraint_object_id
           JOIN sys.tables tp  ON fkc.parent_object_id = tp.object_id
           JOIN sys.columns cp ON fkc.parent_object_id = cp.object_id
                              AND fkc.parent_column_id = cp.column_id
           JOIN sys.tables tr  ON fkc.referenced_object_id = tr.object_id
           JOIN sys.columns cr ON fkc.referenced_object_id = cr.object_id
                              AND fkc.referenced_column_id = cr.column_id"""
    )


def sample_values(schema, table, column, max_distinct, max_values):
    full = f"[{schema}].[{table}]"
    n = query(f"SELECT COUNT(DISTINCT [{column}]) AS n FROM {full}").iloc[0, 0]
    if n == 0 or n > max_distinct:
        return None
    df = query(
        f"SELECT DISTINCT TOP ({max_values}) [{column}] AS v FROM {full} "
        f"WHERE [{column}] IS NOT NULL ORDER BY [{column}]"
    )
    return [str(v) for v in df["v"]]


def build_card() -> dict:
    cfg = load_settings()["model"]
    schema, tables = cfg["schema"], cfg["tables"]
    date_col = (cfg["date_table"]["table"], cfg["date_table"]["date_column"])
    excluded = [k.lower() for k in cfg.get("exclude_column_keywords", [])]

    # Relationships between in-scope tables
    fks = get_foreign_keys()
    fks = fks[fks["from_table"].isin(tables) & fks["to_table"].isin(tables)]
    inactive = {r.replace(" ", "") for r in cfg.get("inactive_relationships", [])}
    relationships = []
    for r in fks.itertuples():
        text = f"{r.from_table}[{r.from_column}]->{r.to_table}[{r.to_column}]"
        relationships.append({
            "from": f"{r.from_table}[{r.from_column}]",
            "to": f"{r.to_table}[{r.to_column}]",
            "active": text not in inactive,
        })

    # Fact table = points to other tables, and no table points to it
    referenced, referencing = set(fks["to_table"]), set(fks["from_table"])

    cols = get_columns(schema, tables)
    card_tables = []
    for table in tables:
        columns = []
        for c in cols[cols["TABLE_NAME"] == table].itertuples():
            name, dtype = c.COLUMN_NAME, c.DATA_TYPE
            is_date_col = (table, name) == date_col
            if dtype in SKIP_TYPES:
                continue
            if not is_date_col and any(k in name.lower() for k in excluded):
                continue
            col = {"name": name, "type": dtype}
            if dtype in TEXT_TYPES:
                values = sample_values(schema, table, name,
                                       cfg["max_distinct_for_samples"], cfg["max_sample_values"])
                if values:
                    col["sample_values"] = values
            columns.append(col)
        card_tables.append({
            "name": table,
            "role": "fact" if table in referencing and table not in referenced else "dimension",
            "columns": columns,
        })

    return {
        "database": load_settings()["sql"]["database"],
        "date_table": cfg["date_table"],
        "tables": card_tables,
        "relationships": relationships,
    }


def card_to_text(card: dict) -> str:
    """Compact text version of the card, used inside the prompt."""
    lines = [f"DATA MODEL: {card['database']}", ""]
    for t in card["tables"]:
        lines.append(f"TABLE {t['name']} ({t['role']})")
        for c in t["columns"]:
            line = f"  - {c['name']} ({c['type']})"
            if c.get("sample_values"):
                line += " values: " + ", ".join(c["sample_values"])
            lines.append(line)
        lines.append("")
    lines.append("RELATIONSHIPS (many -> one):")
    for r in card["relationships"]:
        status = "active" if r["active"] else "INACTIVE (use USERELATIONSHIP)"
        lines.append(f"  - {r['from']} -> {r['to']} [{status}]")
    d = card["date_table"]
    lines.append("")
    lines.append(f"DATE TABLE: {d['table']}[{d['date_column']}] (marked as date table)")
    return "\n".join(lines)


if __name__ == "__main__":
    card = build_card()
    path("model_card_json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    text = card_to_text(card)
    path("model_card_txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n~{len(text) // 4} tokens. Saved to data/model_card.json and data/model_card.txt")
