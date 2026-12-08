"""Compare a DAX result with the gold result of the reference SQL.

Rules (set in config/settings.yaml, section `dax`):
- column names, column order and row order are ignored;
- numbers are equal within a relative tolerance (rel_tol) or an absolute one (abs_tol);
- extra columns are accepted when a subset of the columns matches the gold result exactly
  (e.g. the query also returns the year it filtered on): the answer is right, only more verbose;
- rows with a blank value are dropped when the gold result has none (Power BI hides them too).
"""
import math
from itertools import combinations

import pandas as pd


def _cell(value):
    """('n', float) for numbers, ('s', text) for everything else, None for blanks."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or value == "":
        return None
    try:
        return ("n", float(value))
    except (TypeError, ValueError):
        return ("s", str(value).strip())


def _row_key(row: tuple, decimals: int = 2) -> tuple:
    """Order-independent key of a row, used to sort cells and rows before comparing."""
    return tuple(sorted(("", "") if c is None else (c[0], round(c[1], decimals) if c[0] == "n" else c[1])
                        for c in row))


def _rows(df: pd.DataFrame) -> list[tuple]:
    rows = []
    for r in df.itertuples(index=False):
        cells = tuple(_cell(v) for v in r)
        rows.append(cells)
    return rows


def _same_cell(a, b, rel_tol: float, abs_tol: float) -> bool:
    if a is None or b is None:
        return a is b
    if a[0] != b[0]:
        return False
    if a[0] == "n":
        return math.isclose(a[1], b[1], rel_tol=rel_tol, abs_tol=abs_tol)
    return a[1] == b[1]


def _same_rows(actual: list[tuple], gold: list[tuple], rel_tol: float, abs_tol: float) -> bool:
    if len(actual) != len(gold):
        return False

    def order(rows):
        # sort cells inside each row, then sort rows, so that column and row order do not matter
        normalized = [tuple(sorted(r, key=lambda c: (c[0], c[1]) if c else ("", ""))) for r in rows]
        return sorted(normalized, key=lambda r: _row_key(r))

    for ra, rg in zip(order(actual), order(gold)):
        if len(ra) != len(rg) or not all(_same_cell(a, b, rel_tol, abs_tol) for a, b in zip(ra, rg)):
            return False
    return True


def compare(actual: pd.DataFrame, gold: pd.DataFrame, cfg: dict) -> tuple[bool, str]:
    """Returns (correct, note)."""
    rel_tol = cfg.get("rel_tol", 1e-4)
    abs_tol = cfg.get("abs_tol", 1e-6)
    notes = []

    if actual.shape[1] < gold.shape[1]:
        return False, f"{actual.shape[1]} column(s) instead of {gold.shape[1]}"

    gold_rows = _rows(gold)
    actual_rows = _rows(actual)
    gold_has_blank = any(c is None for r in gold_rows for c in r)

    def drop_blanks(rows):
        if gold_has_blank or not cfg.get("ignore_blank_rows", True):
            return rows
        return [r for r in rows if None not in r]

    # 1. Same number of columns: direct comparison
    if actual.shape[1] == gold.shape[1]:
        kept = drop_blanks(actual_rows)
        if len(kept) < len(actual_rows):
            notes.append(f"{len(actual_rows) - len(kept)} blank row(s) ignored")
        if _same_rows(kept, gold_rows, rel_tol, abs_tol):
            return True, "; ".join(notes)
        return False, "; ".join(notes + [_diff(kept, gold_rows)])

    # 2. More columns than expected: accept if some subset of columns matches
    n = gold.shape[1]
    for cols in combinations(range(actual.shape[1]), n):
        sub = [tuple(r[i] for i in cols) for r in actual_rows]
        kept = drop_blanks(sub)
        if _same_rows(kept, gold_rows, rel_tol, abs_tol):
            extra = [actual.columns[i] for i in range(actual.shape[1]) if i not in cols]
            notes.append(f"extra column(s) ignored: {', '.join(map(str, extra))}")
            if len(kept) < len(sub):
                notes.append(f"{len(sub) - len(kept)} blank row(s) ignored")
            return True, "; ".join(notes)
    return False, f"{actual.shape[1]} column(s) instead of {gold.shape[1]}, no subset matches"


def _diff(actual: list[tuple], gold: list[tuple]) -> str:
    notes = []
    if len(actual) != len(gold):
        notes.append(f"{len(actual)} row(s) instead of {len(gold)}")
    ka = {_row_key(r) for r in actual if None not in r}
    kg = {_row_key(r) for r in gold if None not in r}
    missing, extra = kg - ka, ka - kg
    if missing:
        notes.append(f"{len(missing)} expected row(s) missing, e.g. {sorted(missing)[0]}")
    if extra:
        notes.append(f"{len(extra)} unexpected row(s), e.g. {sorted(extra)[0]}")
    return "; ".join(notes) or "values differ"
