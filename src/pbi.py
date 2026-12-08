"""Access to the model open in Power BI Desktop (local Analysis Services engine, via ADOMD.NET).

Test with: python -m src.pbi
"""
import glob
import os
import sys

import pandas as pd

from src.config import load_settings

PORT_FILES = [
    r"%LOCALAPPDATA%\Microsoft\Power BI Desktop\AnalysisServicesWorkspaces\*\Data\msmdsrv.port.txt",
    r"%USERPROFILE%\Microsoft\Power BI Desktop Store App\AnalysisServicesWorkspaces\*\Data\msmdsrv.port.txt",
]


def find_server(cfg: dict) -> str:
    """'localhost:<port>' of the open Power BI Desktop model (or the server set in the settings)."""
    if cfg.get("server", "auto") != "auto":
        return cfg["server"]
    files = [f for p in PORT_FILES for f in glob.glob(os.path.expandvars(p))]
    if not files:
        sys.exit("No open Power BI model found. Open your .pbix in Power BI Desktop and retry.")
    if len(files) > 1:
        print(f"{len(files)} Power BI models found, using the most recently opened one.")
    latest = max(files, key=os.path.getmtime)
    with open(latest, encoding="utf-16-le") as f:
        port = f.read().strip().lstrip("﻿")
    return f"localhost:{port}"


ADOMD_DIRS = r"C:\Program Files\Microsoft.NET\ADOMD.NET\*"


def find_adomd(cfg: dict) -> str:
    """Folder of the ADOMD.NET client: the configured one, or the newest version installed."""
    configured = cfg.get("adomd_dir", "auto")
    if configured != "auto" and os.path.isfile(os.path.join(configured, "Microsoft.AnalysisServices.AdomdClient.dll")):
        return configured
    found = [d for d in glob.glob(ADOMD_DIRS)
             if os.path.isfile(os.path.join(d, "Microsoft.AnalysisServices.AdomdClient.dll"))]
    if not found:
        sys.exit("ADOMD.NET client not found. Install it from "
                 "https://learn.microsoft.com/analysis-services/client-libraries and retry.")
    newest = max(found, key=lambda d: int(os.path.basename(d)) if os.path.basename(d).isdigit() else 0)
    if configured != "auto":
        print(f"ADOMD.NET not found in {configured}, using {newest}.")
    return newest


def connect():
    import clr  # pythonnet

    cfg = load_settings()["dax"]
    sys.path.append(find_adomd(cfg))
    clr.AddReference("Microsoft.AnalysisServices.AdomdClient")
    from Microsoft.AnalysisServices.AdomdClient import AdomdConnection

    server = find_server(cfg)
    conn = AdomdConnection(f"Data Source={server}")
    conn.Open()
    print(f"Connected to Power BI model on {server}\n")
    return conn


def run_query(conn, query: str) -> pd.DataFrame:
    """Runs a DAX query (or a $SYSTEM DMV query) and returns the result as a DataFrame."""
    cmd = conn.CreateCommand()
    cmd.CommandText = query
    reader = cmd.ExecuteReader()
    try:
        columns = [reader.GetName(i) for i in range(reader.FieldCount)]
        rows = []
        while reader.Read():
            rows.append([to_python(reader.GetValue(i)) for i in range(reader.FieldCount)])
    finally:
        reader.Close()
    return pd.DataFrame(rows, columns=columns)


def to_python(value):
    if value is None or type(value).__name__ == "DBNull":
        return None
    if isinstance(value, (int, float, str, bool)):
        return value
    from System import Convert, Decimal
    from System.Globalization import CultureInfo

    if isinstance(value, Decimal):
        return float(Convert.ToDouble(value))
    # System.DateTime... formatted independently of the Windows language (no decimal comma)
    return value.ToString(CultureInfo.InvariantCulture) if hasattr(value, "ToString") else str(value)


def ref(table: str, column: str | None = None) -> str:
    """DAX reference: 'Table' or 'Table'[Column], with the names escaped."""
    t = "'" + table.replace("'", "''") + "'"
    return t if column is None else f"{t}[{column.replace(']', ']]')}]"


if __name__ == "__main__":
    c = connect()
    print(run_query(c, "SELECT [Name] FROM $SYSTEM.TMSCHEMA_TABLES WHERE NOT [IsHidden]"))
    c.Close()
