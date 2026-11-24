# DAXpilot

From business questions to validated DAX.

Turn a business question written in plain language into a **DAX query** on a Power BI model, and **measure how often the result is correct**.

## The problem

LLMs know DAX syntax, but not your data model. On a real model they invent table names, use the wrong relationship or the wrong business definition, and can return a query that runs but gives a **wrong number**. In BI, a wrong number that looks right is the worst outcome.

## The approach

A deterministic, generic workflow (no table name is hard-coded in the Python code):

```
Power BI ────► 1. Model card read from the .pbix (tables, columns, example values,
  model           relationships active/inactive, date table, existing measures)
                        │
Question ─────► 2. Prompt = model card (+ validated measures library)
                        │
                3. LLM generates a DAX query  (or CANNOT_ANSWER if out of model / ambiguous)
                        │
                4. Query run in Power BI / DAX Studio, compared with a reference SQL result
```

**Experiment:** does a library of validated, governed measures make the generated DAX more reliable?
Each question is run in two configurations: `no_library` and `library`.

## Data

- **AdventureWorksDW2025** (Microsoft sample data warehouse), restored on **SQL Server 2025 (Developer)**.
- Scope V1: the Internet sales star schema, 8 tables: `FactInternetSales`, `DimDate`, `DimProduct`, `DimProductSubcategory`, `DimProductCategory`, `DimCustomer`, `DimGeography`, `DimSalesTerritory`.
- Sales from 2010-12-29 to 2014-01-28 (60,398 rows). 2010 and 2014 are partial years.
- Built-in traps used in the test set: inactive date relationships (ship and due dates), partial years, fiscal vs calendar periods, out-of-model questions (reseller sales).

## Project structure

```
config/settings.yaml     everything specific to the warehouse and the LLM
data/model_card.*        structure of the model (generated)
data/library.yaml        validated measures library
data/questions.yaml      test set (question, level, reference SQL)
data/gold/               correct results (generated from reference SQL)
src/db.py                SQL Server connection (reference results)
src/pbi.py               connection to the model open in Power BI Desktop
src/extract_model.py     builds the model card from the .pbix
src/llm.py               LLM call (Groq or Ollama) with disk cache and retries
src/prompts.py           prompt construction and answer parsing
src/run_reference.py     runs the reference SQL
src/generate_dax.py      generates the DAX queries
src/run_dax.py           runs the DAX on the open Power BI model and scores it
src/evaluate.py          computes the results table
results/                 generated queries, logs, evaluation sheet, summary
```

## Setup (Windows)

**Prerequisites:** SQL Server with AdventureWorksDW2025 restored, Power BI Desktop, Python 3.10+, the ODBC driver for SQL Server (check with `Get-OdbcDriver` in PowerShell, version 17 or 18), a free Groq API key (console.groq.com).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env        # then put your Groq key in .env
```

Check `config/settings.yaml` (server name, ODBC driver version, model name).

**Power BI model:** import the 8 tables from SQL Server (Import mode), check that `FactInternetSales[OrderDateKey] -> DimDate[DateKey]` is the active date relationship, mark `DimDate` as date table on `FullDateAlternateKey`, save the `.pbix`. Keep it open in Power BI Desktop for steps 3 and 6: the model card is read from it, so relationships and the date table never need to be copied by hand.

## Run

```powershell
python -m src.db                 # 1. test the SQL Server connection
python -m src.llm --list-models  # 2. test the LLM key and pick a model
python -m src.extract_model      # 3. build the model card from the open .pbix
python -m src.run_reference      # 4. compute the correct results
python -m src.generate_dax       # 5. generate the DAX queries (both configurations)
```

Then open your `.pbix` in Power BI Desktop and run:

```powershell
python -m src.run_dax            # 6. run every generated query on the open model and score it
```

Each result is compared with `data/gold/<id>.csv` (column names, column order and row order are ignored, numbers are rounded to 2 decimals) and `runs`, `correct` and `notes` are filled in `results/evaluation.csv`. Refusals are scored too. Requires ADOMD.NET (installed with SQL Server tools or DAX Studio), path set in `dax.adomd_dir`.

```powershell
python -m src.evaluate           # 7. results table -> results/summary.md
```

LLM answers are cached in `.cache/`: re-running costs no API quota.

## Results

*To be completed.*

## Limitations

- AdventureWorks is a well-known public sample: LLMs may have seen it during training. The 2025 version of the data warehouse keeps the original sales dates.
- DAX results are checked manually on a small test set.
- The model card describes the structure of the model, not business meaning: column descriptions and synonyms are not used yet.

## Next steps

- Generalisation: same code on a second star schema (finance) or a second warehouse, without code changes.
- Automatic execution of the DAX queries from Python.
- NLP understanding step (entity extraction + schema linking) before generation.
- Agent version (tools to explore the model and test queries), compared with this workflow.
