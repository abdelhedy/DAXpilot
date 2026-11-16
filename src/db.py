"""SQL Server access. Test with: python -m src.db"""
import pandas as pd
import pyodbc

from src.config import load_settings


def connect():
    s = load_settings()["sql"]
    conn_str = (
        f"DRIVER={{{s['driver']}}};SERVER={s['server']};DATABASE={s['database']};"
        "Trusted_Connection=yes;TrustServerCertificate=yes;"
    )
    return pyodbc.connect(conn_str)


def query(sql: str, params: tuple = ()) -> pd.DataFrame:
    with connect() as conn:
        cur = conn.cursor()
        cur.execute(sql, params)
        columns = [c[0] for c in cur.description]
        rows = [tuple(r) for r in cur.fetchall()]
    return pd.DataFrame.from_records(rows, columns=columns)


if __name__ == "__main__":
    print(query("SELECT @@VERSION AS version").iloc[0, 0])
    print(query("SELECT COUNT(*) AS nb_tables FROM sys.tables"))
