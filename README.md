# DAXpilot

From business questions to validated DAX.

Turn a business question written in plain language (typed or spoken, English or French) into a **DAX query** on a Power BI model, run it, and **measure how often the result is correct**.

![DAXpilot web interface: a French question answered with a chart](docs/demo_answer.jpg)

## The problem

LLMs know DAX syntax, but not your data model. On a real model they invent table names, use the wrong relationship or the wrong business definition, and can return a query that runs but gives a **wrong number**. In BI, a wrong number that looks right is the worst outcome.

## The approach

A deterministic, generic workflow (no table name is hard-coded in the Python code):

```
Power BI ────► 1. Model card read from the .pbix (tables, columns, example values,
  model           relationships active/inactive, date table, existing measures)
                        │
Question ─────► 2. NLP layer (no LLM)
                   a. Question frame: spaCy lemmas and POS tags + rules → years, dates, fiscal/calendar,
                      ranking ("top 5", "highest"), date role ("shipped" → ship date relationship),
                      values linked to columns by exact/fuzzy matching ("France", "red", "Bikes")
                   b. Business concepts from a small glossary ("salesperson" → DimEmployee, "employees"
                      → current rows only), hierarchies (parent/child accounts)
                   c. Schema linking: BM25 on lemmas + sentence embeddings (bi-encoder), fused with RRF
                      → only the relevant columns, relationships and library measures go into the prompt
                   d. Main fact table (10 in the full model): named in the question, reached by a linked
                      value, or voted by the retrieved columns → its date roles only
                        │
                3. Prompt = focused model card + question frame (+ validated measures library)
                        │
                4. LLM answers in JSON: a short plan + the DAX query (or a refusal)
                        │
                5. Query run on the open Power BI model. On an error or an empty result, the message
                   goes back to the LLM for a corrected query (self-correction, at most N rounds)
                        │
                6. Result compared with the reference SQL result
```

**Experiments** (ablation, `config/settings.yaml`):

| Experiment  | Library | Model card | Question frame | Self-correction |
|-------------|---------|------------|----------------|-----------------|
| `baseline`  | no      | full       | no             | no              |
| `library`   | yes     | full       | no             | no              |
| `nlp`       | yes     | linked     | yes            | no              |
| `nlp_retry` | yes     | linked     | yes            | 2 rounds        |

The NLP layer is also evaluated on its own, without any LLM call: schema-linking recall@k for BM25,
dense and hybrid retrieval, and accuracy of the extracted values, years, fiscal flag and date role.
The gold answers are read automatically from each question's reference SQL.

## Data

- **AdventureWorksDW2025** (Microsoft sample data warehouse), restored on **SQL Server 2025 (Developer)**.
- Two scopes of the same `.pbix`, chosen with `model.scope` in `config/settings.yaml` or the
  `NL2DAX_SCOPE` environment variable. Each scope has its own model card, NLP evaluation and results folder.

| Scope | Tables | Columns | Relationships | Test set |
|-------|--------|---------|---------------|----------|
| `internet` (default) | 8: the Internet sales star schema (`FactInternetSales`, `DimDate`, `DimProduct`, `DimProductSubcategory`, `DimProductCategory`, `DimCustomer`, `DimGeography`, `DimSalesTerritory`) | 108 | 10 | `data/questions.yaml`: 30 questions (26 to answer, 4 to refuse) |
| `full` | 26: the whole warehouse, 10 fact tables (Internet and reseller sales, sales reasons, quotas, finance, currency rates, call center, inventory, surveys, product descriptions) | 271 | 43 | 30 questions + `data/questions_full.yaml`: 69 questions (63 to answer, 6 to refuse) |

- Internet sales from 2010-12-29 to 2014-01-28 (60,398 rows). 2010 and 2014 are partial years.
- Built-in traps: inactive date relationships (ship and due dates), partial years, fiscal vs calendar
  periods, out-of-model questions. In the full model, every new question names its trap (`trap:`):
  the right fact table among 10 (14 questions), a relationship path that is inactive, many-to-many or a
  hierarchy (14), a column that looks right but is not (5), tricky rows such as employee history (2),
  plausible questions that are not in the model (6). The 4 questions that had to be refused on the
  Internet model (reseller revenue, budget, reseller profit, employees) become answerable.

## Project structure

```
config/settings.yaml     everything specific to the warehouse and the LLM
data/model_card*.*       structure of the model, one per scope (generated)
data/library.yaml        validated measures library (also the business glossary of measures)
data/glossary.yaml       business concepts no column name says (salesperson, headcount...)
data/questions.yaml      test set (question, level, reference SQL)
data/questions_full.yaml extra questions for the full model, each with its trap
data/gold/               correct results (generated from reference SQL)
docs/                    screenshots of the web interface
src/db.py                SQL Server connection (reference results)
src/pbi.py               connection to the model open in Power BI Desktop
src/extract_model.py     builds the model card from the .pbix
src/llm.py               LLM call (Groq or Ollama) with disk cache and retries
src/prompts.py           prompt construction and JSON answer parsing
src/run_reference.py     runs the reference SQL
src/nlp/text.py          spaCy pipeline, lemmas, identifier splitting
src/nlp/entities.py      question frame (years, dates, ranking, date role, linked values)
src/nlp/lexical_features.py  stateless 6-D normalized lexical feature extractor f_lex(q)
src/nlp/adaptive_router.py   Track 2B MLP router predicting per-query RRF weights (<0.5 ms CPU)
src/nlp/schema_linking.py  hybrid retrieval of columns and measures (BM25 + embeddings + weighted RRF)
src/nlp/evaluate_nlp.py  evaluates the NLP layer against the reference SQL
app.py                   web interface (Streamlit): text or voice question -> DAX -> result
src/speech.py            speech recognition with Whisper (Groq API)
src/assistant.py         answers one question (used by app.py)
src/pipeline.py          NLP -> prompt -> LLM -> Power BI -> self-correction -> score
src/scoring.py           compares a DAX result with the gold result
src/evaluate.py          results tables
src/benchmark.py         runs the pipeline for several LLMs and compares them
scripts/                 synthetic router pair generator, 5-fold CV trainer, and RRF ablation benchmark
models/                  trained Track 2B router checkpoint (adaptive_rrf_router.pt)
tests/                   unit and integration tests for Adaptive RRF and pipeline flags
results/                 generated queries, traces, evaluation sheet, summaries, ablation reports
```

## Setup (Windows)

**Prerequisites:** SQL Server with AdventureWorksDW2025 restored, Power BI Desktop, Python 3.10+, the ODBC driver for SQL Server (check with `Get-OdbcDriver` in PowerShell, version 17 or 18), a free Groq API key (console.groq.com).

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build is enough
pip install -r requirements.txt
python -m spacy download en_core_web_sm
copy .env.example .env        # then put your Groq key in .env
```

Check `config/settings.yaml` (server name, ODBC driver version, model name).

**Power BI model:** import the tables from SQL Server (Import mode), mark `DimDate` as date table on
`FullDateAlternateKey`, save the `.pbix`. Keep it open in Power BI Desktop for steps 3 and 6: the model
card is read from it, so relationships and the date table never need to be copied by hand. Check the
relationships Power BI did not detect on its own:

- `OrderDateKey -> DimDate[DateKey]` active, `DueDateKey` and `ShipDateKey` inactive, for both
  `FactInternetSales` and `FactResellerSales` (the key columns, not the `OrderDate` date columns);
- `FactResellerSales[SalesTerritoryKey] -> DimSalesTerritory` active (and `DimEmployee[SalesTerritoryKey]` inactive);
- sales reasons: Power BI has no composite keys, so add the calculated column
  `OrderLineKey = [SalesOrderNumber] & "-" & [SalesOrderLineNumber]` to `FactInternetSales` and
  `FactInternetSalesReason`, then relate them with cross-filter direction *Both*.

ADOMD.NET (installed with SQL Server tools or DAX Studio) is found automatically
(`dax.adomd_dir: auto` picks the newest version under `C:\Program Files\Microsoft.NET\ADOMD.NET`).

## Run

```powershell
python -m src.db                 # 1. test the SQL Server connection
python -m src.llm --list-models  # 2. test the LLM key and pick a model
python -m src.extract_model      # 3. build the model card from the open .pbix
python -m src.run_reference      # 4. compute the correct results
python -m src.nlp.evaluate_nlp   # 5. evaluate the NLP layer alone (no LLM, no Power BI)
python -m src.pipeline           # 6. generate, run on the open .pbix, self-correct and score
python -m src.evaluate           # 7. results tables -> results/<model>/summary.md
```

For the full model, set the scope first; everything else is the same:

```powershell
$env:NL2DAX_SCOPE = "full"
python -m src.extract_model      # -> data/model_card_full.*
python -m src.nlp.evaluate_nlp   # -> results/nlp_evaluation_full.md
python -m src.pipeline --configs baseline nlp_retry   # -> results/openai_gpt-oss-20b_full/
```

Step 6 runs every experiment of `default_experiments`. Restrict it with
`python -m src.pipeline --configs baseline nlp_retry q05 q19`. Each result is compared with
`data/gold/<id>.csv`: column names, column order and row order are ignored, numbers match within a
relative tolerance of 0.01%, and extra columns are accepted when a subset of the columns gives
exactly the expected result. Refusals are scored too. Requires ADOMD.NET (see Setup).

To look at the NLP layer on one question:

```powershell
python -m src.nlp.entities "What was the revenue of orders shipped in 2012?"
python -m src.nlp.schema_linking "How many units of red products were sold in total?"
```

LLM answers are cached in `.cache/`: re-running costs no API quota. Each query's full trace
(prompt, NLP selection, every attempt and Power BI's answer) is saved next to it as a `.json` file.

## Web interface (text or voice)

```powershell
pip install -r requirements.txt   # adds streamlit
streamlit run app.py              # opens http://localhost:8501
```

Ask a question by typing it, by picking one of the test set, or by **speaking** into the microphone.
Speech recognition uses **Whisper** (encoder-decoder Transformer) on Groq, with the same API key as the
LLM: `whisper-large-v3-turbo` transcribes an English question, `whisper-large-v3` translates a French
question straight to English (the NLP layer works in English). A typed French question is translated by
the LLM. The question then goes through the same pipeline (`src/assistant.py` reuses `src/pipeline.py`);
the page shows the plan, the DAX query, what the NLP layer selected, every self-correction round and the
result (table, chart or single value) when the `.pbix` is open in Power BI Desktop. Without Power BI, the
page still shows the generated query. Settings: section `speech` of `config/settings.yaml`.
French guide: `GUIDE_INTERFACE_FR.md`.

"Comment j'ai trouvé la réponse" opens the trace of one answer: the LLM's plan, what the NLP layer
found in the question, the 15 columns kept by schema linking and the library measures used.

![The trace of an answer: plan, question analysis, retrieved columns and measures](docs/demo_explanation.jpg)

## Results

### NLP layer alone (`python -m src.nlp.evaluate_nlp`, no LLM)

| Schema linking                                | Recall@5 | Recall@15 |
|-----------------------------------------------|----------|-----------|
| BM25 on lemmas                                | 34%      | 42%       |
| Dense embeddings (`bge-small-en-v1.5`)        | 42%      | 62%       |
| Hybrid RRF — equal weights (`0.50 / 0.50`)    | 41%      | 59%       |
| Hybrid RRF — dense-prior default (`0.25 / 0.75`) | **44%** | **62%** |
| Hybrid + question frame + glossary expansion  | **85%**  | **98%**   |

Details: `results/nlp_evaluation.md` and `results/nlp_evaluation_full.md`.

### Hybrid Retrieval & Adaptive RRF Ablation ([results/ablation_adaptive_rrf.md](results/ablation_adaptive_rrf.md))

To investigate whether per-query learned RRF routing beats static fusion without leaking the 30-question test split:

- **Strict Anti-Leakage Training Setup:** `scripts/generate_synthetic_router_pairs.py` generated **480 stratified synthetic pairs** (`data/synthetic_router_train.jsonl`) across 4 query archetypes (`literal_value_anchored`, `vocabulary_gap_paraphrase`, `hybrid_mixed_constraint`, `multihop_inactive_trap`), enforcing max BGE cosine similarity `<= 0.818` (`<= 0.82` threshold) against `data/questions.yaml` and unbiased raw BM25 vs. Dense RR rollouts (`|dRR| >= 0.02`, temperature `tau = 0.15`).
- **5-Fold Stratified Cross-Validation (`scripts/train_rrf_router.py`):** A 50.5K-parameter MLP (`[e_q || f_lex(q)]`, `384 + 6 = 390` dims, zero extra transformer pass) achieves **73.33% ± 2.68%** out-of-fold routing direction accuracy (vs. 63.3% majority baseline; `Val KL = 0.1223 ± 0.0262`) at **0.471 ms** CPU routing latency (`models/adaptive_rrf_router.pt`).
- **Held-Out Benchmark (`N = 26` answerable questions, `scripts/eval_ablation_adaptive_rrf.py`):**

| Fusion Method | Mean `[w_sp, w_dn]` | Raw R@5 | Raw R@15 | Full Pipeline R@15 | CPU Latency |
|---------------|---------------------|---------|----------|--------------------|-------------|
| `B0`: Static Equal RRF (`--rrf-mode static_equal`) | `[0.50, 0.50]` | 41.03% | 59.29% | 98.08% (25/26) | 0.000 ms |
| **`B1`: Static Dense-Prior (`--rrf-mode static`, default)** | **`[0.25, 0.75]`** | **43.59%** | **62.50%** | **98.08% (25/26)** | **0.000 ms** |
| `A2a`: Track 2A Z-Score / Entropy Heuristic | `[0.70, 0.30]` | 35.90% | 45.51% | 98.08% (25/26) | 0.211 ms |
| `A2b`: Track 2B MLP Router (`--rrf-mode adaptive_2b`) | `[0.48, 0.52]` | 39.10% | 58.33% | 98.08% (25/26) | 0.471 ms |

- **Key Empirical Finding:** `A2b` substantially outperforms zero-parameter score-distribution weighting (`A2a`: `58.33%` vs. `45.51%` Raw R@15) and improves `Direct` R@5 (`48.1% -> 51.9%`). However, across DAXpilot's 117-item BI schema, **92% (24/26)** of queries have a vocabulary gap between business terms (*"revenue"*, *"margin rate"*) and physical SQL columns (`SalesAmount`, `TotalProductCost`), while year digits (`2013`) and glossary words (*"margin"*) still trigger lexical features on abstract KPI queries. Consequently, **`B1` (`0.25 / 0.75` Dense-Prior Static RRF)** wins raw schema retrieval (**43.59% R@5 / 62.50% R@15** at zero overhead, beating both single retrievers) and is set as the production default (`--rrf-mode static`). Once `forced(frame)` + glossary expansion run, `B0`, `B1`, and `A2b` all converge to **98.08% R@15**. Track 2B remains lazily loaded and CLI-selectable (`python -m src.pipeline --rrf-mode adaptive_2b`) for ablation and unstructured/open-domain corpora, logging `rrf_mode` and `rrf_weights` in each query trace JSON.

### End-to-end (pipeline)

`openai/gpt-oss-20b` on Groq, temperature 0, 30 questions (26 to answer, 4 to refuse), run on the
open Power BI model (`results/openai_gpt-oss-20b/summary.md`):

| Experiment  | Overall correct | DAX correct | Correct refusals | Avg prompt tokens |
|-------------|-----------------|-------------|------------------|-------------------|
| `baseline`  | 70% (21/30)     | 69% (18/26) | 3/4              | 1,918             |
| `library`   | 87% (26/30)     | 85% (22/26) | 4/4              | 2,601             |
| `nlp`       | 83% (25/30)     | 85% (22/26) | 3/4              | 1,272             |
| `nlp_retry` | 90% (27/30)     | 92% (24/26) | 3/4              | 1,642             |

- The measures library and the NLP layer both bring the biggest gain over the baseline (+13 to +20 points).
- The NLP layer reaches the same DAX accuracy as the full library prompt with half the prompt tokens.
- Self-correction repairs queries that fail in Power BI (2 questions in each of our runs).
- Two runs with slightly different prompts gave the same totals but flipped one or two questions each
  way: on 30 questions, a gap of 1 or 2 questions between experiments is noise.
- Remaining failures: q27 (fiscal quarters) fails in every experiment; q26 (two date roles at once)
  gets the right plan but an empty result; q06 (reseller revenue) is refused only with the full library.
- For q26–q30, the `nlp` and `nlp_retry` rows come from the first full run: the rerun after the last
  fixes stopped on Groq's daily token limit (200k tokens per day on the free tier). The prompts have
  changed a little since (fewer relationships listed), so a rerun may differ by a question or two.

**Full model (preliminary).** `results/openai_gpt-oss-20b_full/summary.md`: only part of the 69
questions has been run so far (Groq's daily limit). On the 21 questions run with both setups:

| Experiment  | Correct | Avg prompt tokens | Avg latency |
|-------------|---------|-------------------|-------------|
| `baseline`  | 15/21   | 4,436             | 24 s        |
| `nlp_retry` | 21/21   | 1,143             | 4 s         |

The whole model card no longer fits comfortably in the prompt, and the baseline mostly fails on
the traps (wrong SUMMARIZECOLUMNS arguments, a refused answerable question, an answered impossible
one). Caveat: the glossary entries and prompt rules were added after seeing the first failures on
these same questions, so `nlp_retry` is measured on questions it was tuned on.

## Limitations

- AdventureWorks is a well-known public sample: LLMs may have seen it during training. The 2025 version of the data warehouse keeps the original sales dates.
- The test set is small (30 questions), so a difference of one or two questions between experiments is not significant.
- The model card describes the structure of the model; business meaning comes only from the measures
  library and a small hand-written glossary.
- The full-model end-to-end run is partial, and the questions it covers were used to tune the glossary.

## Next steps

- Finish the full-model run on all 69 questions, then on questions written after the glossary was frozen.
- Generalisation: same code on a second warehouse (e.g. Contoso), without code changes.
- Fine-tuned BERT classifier to route out-of-model questions before any LLM call.
- French versions of the test set, to measure the translation step of the interface.
- Agent version (tools to explore the model and test queries), compared with this workflow.
