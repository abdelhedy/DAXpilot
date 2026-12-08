"""Build the model card (structure of the data model) from the model open in Power BI Desktop.

Open your .pbix in Power BI Desktop, then run once, and again whenever the model changes:
python -m src.extract_model
Outputs: data/model_card.json (for code) and data/model_card.txt (for the prompt).

Everything is read from the .pbix itself: tables, columns and types, relationships (active or not,
filter direction), the table marked as date table and the measures already in the model.
"""
import json
from collections import Counter

import pandas as pd

from src.config import load_settings, path, scope_settings
from src.pbi import connect, ref, run_query

# Tabular data types (TMSCHEMA_COLUMNS.ExplicitDataType)
DATA_TYPES = {2: "text", 6: "integer", 8: "decimal", 9: "date", 10: "fixed decimal", 11: "boolean", 17: "binary"}
ROW_NUMBER_COLUMN = 3  # internal column Power BI adds to every table


def read_metadata(conn) -> dict[str, pd.DataFrame]:
    return {
        "tables": run_query(conn, "SELECT [ID], [Name], [DataCategory], [IsHidden] FROM $SYSTEM.TMSCHEMA_TABLES"),
        "columns": run_query(conn, """SELECT [ID], [TableID], [ExplicitName], [InferredName], [ExplicitDataType], [InferredDataType],
                                             [Type], [IsKey] FROM $SYSTEM.TMSCHEMA_COLUMNS"""),
        "relationships": run_query(conn, """SELECT [FromTableID], [FromColumnID], [ToTableID], [ToColumnID],
                                                   [IsActive], [CrossFilteringBehavior]
                                            FROM $SYSTEM.TMSCHEMA_RELATIONSHIPS"""),
        "measures": run_query(conn, "SELECT [TableID], [Name], [Expression] FROM $SYSTEM.TMSCHEMA_MEASURES"),
    }


def sample_values(conn, table: str, columns: list[str], max_distinct: int, max_values: int,
                  index_max: int = 0) -> tuple[dict, dict]:
    """Example values of the text columns that have few distinct values (shown in the prompt), and
    every value of the columns with up to `index_max` values (only used to link question words to
    values: 'EURO' is one of 105 currency names, 'Travel Expenses' one of 99 account names)."""
    if not columns:
        return {}, {}
    counts = ", ".join(
        f'"c{i}", COUNTROWS(FILTER(DISTINCT({ref(table, c)}), NOT ISBLANK({ref(table, c)})))'
        for i, c in enumerate(columns)
    )
    n = run_query(conn, f"EVALUATE ROW({counts})").iloc[0].tolist()
    samples, index = {}, {}
    for c, count in zip(columns, n):
        if not count or count > max(max_distinct, index_max):
            continue
        col = ref(table, c)
        df = run_query(conn, f"EVALUATE FILTER(DISTINCT({col}), NOT ISBLANK({col})) ORDER BY {col}")
        values = [str(v) for v in df.iloc[:, 0]]
        if count <= max_distinct:
            samples[c] = values[:max_values]
        if count > max_distinct or len(values) > max_values:
            index[c] = values
    return samples, index


def build_card() -> dict:
    cfg = load_settings()["model"]
    excluded = [k.lower() for k in cfg.get("exclude_column_keywords", [])]
    conn = connect()
    try:
        meta = read_metadata(conn)
        tables = meta["tables"]
        # Hidden tables are Power BI internals (auto date/time tables...)
        visible = tables[~tables["IsHidden"].astype(bool)]
        scope = scope_settings()
        if scope.get("tables"):
            visible = visible[visible["Name"].isin(scope["tables"])]
        table_name = dict(zip(tables["ID"], tables["Name"]))
        cols = meta["columns"]
        cols = cols.assign(Name=cols["ExplicitName"].fillna(cols["InferredName"]))
        # Calculated columns have ExplicitDataType 1 ("automatic"): their real type is the inferred one
        cols = cols.assign(ExplicitDataType=cols["ExplicitDataType"].where(cols["ExplicitDataType"] != 1,
                                                                           cols["InferredDataType"]))
        column_name = dict(zip(cols["ID"], cols["Name"]))

        # Relationships between visible tables
        relationships = []
        for r in meta["relationships"].itertuples():
            if r.FromTableID not in visible["ID"].values or r.ToTableID not in visible["ID"].values:
                continue
            relationships.append({
                "from": f"{table_name[r.FromTableID]}[{column_name[r.FromColumnID]}]",
                "to": f"{table_name[r.ToTableID]}[{column_name[r.ToColumnID]}]",
                "active": bool(r.IsActive),
                "both_directions": r.CrossFilteringBehavior == 2,
            })
        # A fact table has more outgoing (many-side) than incoming relationships: this also holds for
        # FactInternetSales, which is the "one" side of the FactInternetSalesReason bridge.
        outgoing = Counter(r["from"].split("[")[0] for r in relationships)
        incoming = Counter(r["to"].split("[")[0] for r in relationships)

        date_table = None
        card_tables = []
        for t in visible.itertuples():
            tcols = cols[(cols["TableID"] == t.ID) & (cols["Type"] != ROW_NUMBER_COLUMN)]
            if t.DataCategory == "Time":
                key = tcols[tcols["IsKey"].astype(bool)]
                date_table = {"table": t.Name, "date_column": key["Name"].iloc[0] if len(key) else None}
            kept = [c for c in tcols.itertuples()
                    if (date_table and c.Name == date_table["date_column"] and t.Name == date_table["table"])
                    or not any(k in c.Name.lower() for k in excluded)]
            kept = [c for c in kept if c.ExplicitDataType != 17]  # binary (images)
            text_cols = [c.Name for c in kept if c.ExplicitDataType == 2]
            samples, index = sample_values(conn, t.Name, text_cols, cfg["max_distinct_for_samples"],
                                           cfg["max_sample_values"], cfg.get("value_index_max_distinct", 0))
            columns = []
            for c in kept:
                col = {"name": c.Name, "type": DATA_TYPES.get(c.ExplicitDataType, "other")}
                if c.Name in samples:
                    col["sample_values"] = samples[c.Name]
                if c.Name in index and not any(k.lower() in c.Name.lower()
                                               for k in cfg.get("value_index_exclude_keywords", [])):
                    col["value_index"] = index[c.Name]
                columns.append(col)
            card_tables.append({
                "name": t.Name,
                "role": "fact" if outgoing[t.Name] > incoming[t.Name] else "dimension",
                "columns": columns,
            })

        measures = [{"table": table_name[m.TableID], "name": m.Name, "expression": m.Expression}
                    for m in meta["measures"].itertuples() if m.TableID in visible["ID"].values]
    finally:
        conn.Close()

    return {
        "model": scope.get("name", "Power BI model"),
        "date_table": date_table,
        "tables": card_tables,
        "relationships": relationships,
        "measures": measures,
    }


def relationships_between(card: dict, tables: set[str]) -> list[dict]:
    """Relationships on a many -> one path from a kept table to another kept table.

    FactInternetSales and DimProductCategory are kept -> the two hops through DimProductSubcategory
    are kept too, so the model sees how the filter travels.
    """
    out = {}
    for r in card["relationships"]:
        out.setdefault(r["from"].split("[")[0], []).append(r)
    kept = []

    def walk(table, path, seen):
        for r in out.get(table, []):
            target = r["to"].split("[")[0]
            if target in seen:
                continue
            if target in tables:
                kept.extend(x for x in path + [r] if x not in kept)
            walk(target, path + [r], seen | {target})

    for t in tables:
        walk(t, [], {t})
    return [r for r in card["relationships"] if r in kept]   # model order


def card_to_text(card: dict, keep_columns: list[str] | None = None) -> str:
    """Compact text version of the card, used inside the prompt.

    keep_columns: optional list of 'Table[Column]' (from schema linking). Only those columns are
    listed; tables without a kept column are left out, and so are the relationships that do not
    lie on a path between two kept tables (a 26-table model has 40+ relationships).
    """
    keep = set(keep_columns) if keep_columns is not None else None
    relationships = card["relationships"]
    if keep is not None:
        relationships = relationships_between(card, {ref.split("[")[0] for ref in keep})
        # Their key columns stay visible: USERELATIONSHIP needs them
        for r in relationships:
            keep.update((r["from"], r["to"]))
    lines = [f"DATA MODEL: {card['model']}", ""]
    if keep is not None:
        lines += ["(Only the columns most relevant to this question are listed.)", ""]
    for t in card["tables"]:
        columns = [c for c in t["columns"] if keep is None or f"{t['name']}[{c['name']}]" in keep]
        if keep is not None and not columns:
            continue
        lines.append(f"TABLE {t['name']} ({t['role']})")
        for c in columns:
            line = f"  - {c['name']} ({c['type']})"
            if c.get("sample_values"):
                line += " values: " + ", ".join(c["sample_values"])
            lines.append(line)
        lines.append("")
    lines.append("RELATIONSHIPS (many -> one):")
    for r in relationships:
        status = "active" if r["active"] else "INACTIVE (use USERELATIONSHIP)"
        if r["both_directions"]:
            status += ", filters in both directions"
        lines.append(f"  - {r['from']} -> {r['to']} [{status}]")
    if card["measures"]:
        lines.append("")
        lines.append("MEASURES ALREADY IN THE MODEL:")
        for m in card["measures"]:
            lines.append(f"  - {m['table']}[{m['name']}] = {' '.join(m['expression'].split())}")
    lines.append("")
    d = card["date_table"]
    if d:
        lines.append(f"DATE TABLE: {d['table']}[{d['date_column']}] (marked as date table)")
    else:
        lines.append("DATE TABLE: none marked as date table")
    return "\n".join(lines)


if __name__ == "__main__":
    card = build_card()
    if not card["date_table"]:
        print("Warning: no table is marked as date table in the .pbix (time intelligence may give wrong results).\n")
    path("model_card_json").write_text(json.dumps(card, indent=2, ensure_ascii=False), encoding="utf-8")
    text = card_to_text(card)
    path("model_card_txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n~{len(text) // 4} tokens. Saved to {path('model_card_json').name} and {path('model_card_txt').name}")
