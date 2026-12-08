<div align="center">

# DAXpilot

**From business questions to validated DAX.**

<p align="center">
  <a href="./README.md"><strong>🇬🇧 English</strong></a> ·
  <a href="./README.fr.md">🇫🇷 Français</a>
</p>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)]()
[![Power BI](https://img.shields.io/badge/Power%20BI-DAX%20%2B%20ADOMD.NET-F2C811)]()
[![SQL Server](https://img.shields.io/badge/SQL%20Server-2025-CC2927)]()
[![spaCy](https://img.shields.io/badge/spaCy-NLP-09A3D5?logo=spacy&logoColor=white)]()
[![Embeddings](https://img.shields.io/badge/Embeddings-bge--small--en--v1.5-FFD21E?logo=huggingface&logoColor=black)]()
[![Retrieval](https://img.shields.io/badge/Retrieval-BM25%20%2B%20RRF-6E40C9)]()
[![LLM](https://img.shields.io/badge/LLM-gpt--oss--20b%20on%20Groq-F55036)]()
[![Whisper](https://img.shields.io/badge/Speech-Whisper-412991)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-RRF%20router-EE4C2C?logo=pytorch&logoColor=white)]()
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20UI-FF4B4B?logo=streamlit&logoColor=white)]()

</div>

Turn a business question written in plain language (typed or spoken, English or French) into a **DAX query** on a Power BI model, run it, and **measure how often the result is correct**.

📄 **Project report** (French): [rapport_DAXpilot.pdf](docs/rapport_DAXpilot.pdf), covering the problem, the architecture, the tests and the results.

![DAXpilot web interface: a French question answered with a chart](docs/demo_answer.jpg)

## ✨ Highlights

- **93%** correct answers on the whole 26-table warehouse (69 questions), against 78% for an LLM given the full model
- **96%** on the trap questions (inactive relationships, right fact table among 10, questions to refuse), against 62%
- A **3× shorter prompt** and **4× faster** answers thanks to schema linking (4,543 → 1,432 tokens, 23 s → 5 s)
- Questions **typed or spoken**, in English or in French (Whisper)
- Every answer **checked automatically** against the result of a reference SQL query

## 📑 Table of contents

- [1. The problem](#1-the-problem)
- [2. The approach](#2-the-approach)
- [3. Data](#3-data)
- [4. Getting started](#4-getting-started)
  - [4.1 Setup (Windows)](#41-setup-windows)
  - [4.2 Run](#42-run)
  - [4.3 Web interface (text or voice)](#43-web-interface-text-or-voice)
- [5. Results](#5-results)
  - [5.1 NLP layer alone (no LLM)](#51-nlp-layer-alone-no-llm)
  - [5.2 Fusion of the rankings (RRF)](#52-fusion-of-the-rankings-rrf)
  - [5.3 End-to-end (pipeline)](#53-end-to-end-pipeline)
- [6. Limitations and next steps](#6-limitations-and-next-steps)
- [7. Project structure](#7-project-structure)
- [8. Team, acknowledgements and license](#8-team-acknowledgements-and-license)

---

## 1. The problem

LLMs know DAX syntax, but not your data model. On a real model they invent table names, use the wrong relationship or the wrong business definition, and can return a query that runs but gives a **wrong number**. In BI, a wrong number that looks right is the worst outcome.

## 2. The approach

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

## 3. Data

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

## 4. Getting started

Everything runs on Windows, with SQL Server and Power BI Desktop on the same machine.

### 4.1 Setup (Windows)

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

### 4.2 Run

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
exactly the expected result. Refusals are scored too. Requires ADOMD.NET (see [Setup](#41-setup-windows)).

To look at the NLP layer on one question:

```powershell
python -m src.nlp.entities "What was the revenue of orders shipped in 2012?"
python -m src.nlp.schema_linking "How many units of red products were sold in total?"
```

LLM answers are cached in `.cache/`: re-running costs no API quota. Each query's full trace
(prompt, NLP selection, every attempt and Power BI's answer) is saved next to it as a `.json` file.

### 4.3 Web interface (text or voice)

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

## 5. Results

### 5.1 NLP layer alone (no LLM)

Command: `python -m src.nlp.evaluate_nlp`.

Recall@15 = share of the columns a question needs that are in the 15 columns given to the LLM.
Default fusion: RRF with equal weights (`rrf_mode: static_equal`), chosen after comparing the three modes below.

| | Internet scope | Full scope |
|---|---|---|
| Model | 8 tables, 1 fact, 108 columns | 26 tables, 10 facts, 271 columns |
| Answerable questions | 26 | 63 |
| Recall@15, BM25 on lemmas | 42% | 40% |
| Recall@15, dense embeddings (`bge-small-en-v1.5`) | 62% | 49% |
| Recall@15, hybrid RRF, equal weights 0.50 / 0.50 (**default**) | 59% | 57% |
| Recall@15, hybrid RRF, dense prior 0.25 / 0.75 | 62% | 55% |
| Recall@15, hybrid RRF, adaptive MLP router | 58% | 53% |
| **Recall@15, hybrid + question frame + glossary** | **100%** | **99%** |
| Questions with every needed column in the prompt | 100% | 97% |
| Filter values found / no spurious value | 100% / 100% | 98% / 100% |
| Main fact table | - (one fact) | 100% |
| Years / fiscal flag / date role | 100% each | 100% each |
| Model card + library in the prompt | ~1,900 → ~550 tokens (-71%) | ~4,300 → ~530 tokens (-88%) |

Choice of the fusion mode, with the question frame and glossary (what the LLM actually receives):

| Mode | Full model: recall@15 / every column / main fact | Internet model | Extra time |
|------|--------------------------------------------------|----------------|------------|
| `static` (0.25 / 0.75) | 98% / 94% / 98% | 100% | none |
| `static_equal` (0.50 / 0.50) | **99% / 97% / 100%** | 100% | none |
| `adaptive_2b` (MLP router) | **99%** / 95% / **100%** | 100% | +0.3 ms per question, +2.8 s to load PyTorch and the router on a cold start |

The router ties equal weights but needs a trained model and PyTorch at start-up, so equal weights are
the default; the router stays available with `--rrf-mode adaptive_2b`.

Details: `results/nlp_evaluation.md` and `results/nlp_evaluation_full.md`.

Lessons:
- Retrieval alone gets worse as the model grows (dense recall 62% → 49%), and fails anyway on
  business words: column names (`SalesAmount`) do not share words with "revenue". What closes the gap
  is domain knowledge: the values found in the question, the measures library and the glossary.
- The best fusion weights depend on the model: the dense prior wins on retrieval alone on the Internet
  model (62% vs 59%), equal weights win on the full model (57% vs 55%). Once the question frame and
  glossary are added, the differences shrink to one or two questions out of 63.
- The model tripled, the prompt did not grow: schema linking is what makes a large model usable with
  a small context window (Groq's free tier allows 8,000 tokens per minute).
- The full model showed problems the small one hid, now fixed: "revenue", "customers", "units" were
  linked as *values* (`DimAccount[AccountType] = 'Revenue'`...) in about 19 of 26 questions, and the
  date hints mixed Internet and reseller sales. A word that names a table or column is no longer read
  as a value, and only the main fact table's date roles are shown.
- These numbers are measured on the questions the library and glossary were written for, so they are
  optimistic.

### 5.2 Fusion of the rankings (RRF)

Full study: [results/ablation_adaptive_rrf.md](results/ablation_adaptive_rrf.md).

The default fusion gives BM25 and the dense search the same weight. We also tested a dense prior
(0.25 / 0.75) and a small MLP router (50.5k parameters, trained on 480 synthetic questions with no
leakage towards the test set) that predicts the weights for each question.

- The router learns a real signal: it picks the right dominant retriever in **73%** of cases in 5-fold
  cross-validation, against 63% for the majority class.
- It does not beat a fixed weighting: on retrieval alone, the dense prior wins on the Internet model
  (62.5% vs 59.3% recall@15) and equal weights win on the full model (57% vs 55%).
- Once the question frame and the glossary are added, all variants converge (98–99% recall@15).

Equal weights stay the default (no extra dependency or start-up time); the router remains available
with `--rrf-mode adaptive_2b`.

### 5.3 End-to-end (pipeline)

`openai/gpt-oss-20b` on Groq, temperature 0, 30 questions (26 to answer, 4 to refuse), run on the
open Power BI model (`results/openai_gpt-oss-20b/summary.md`):

| Experiment  | Overall correct | DAX correct | Correct refusals | Avg prompt tokens |
|-------------|-----------------|-------------|------------------|-------------------|
| `baseline`  | 77% (23/30)     | 77% (20/26) | 3/4              | 1,952             |
| `library`   | 87% (26/30)     | 85% (22/26) | 4/4              | 2,635             |
| `nlp`       | 87% (26/30)     | 88% (23/26) | 3/4              | 1,267             |
| `nlp_retry` | **90% (27/30)** | **92% (24/26)** | 3/4          | 1,531             |

- The measures library and the NLP layer bring the main gain over the baseline (+10 to +13 points).
- The NLP layer reaches the DAX accuracy of the full library prompt with half the prompt tokens.
- Self-correction repairs queries that fail in Power BI.
- Runs with slightly different prompts flipped one or two questions each way: on 30 questions, a gap
  of 1 or 2 questions between experiments is noise.
- Remaining failures: q27 (fiscal quarters) fails in every experiment; q26 (two date roles at once)
  is refused or gets an empty result; q06 (reseller revenue, not in this model) is refused only with
  the full library.
- q01–q10 were rerun with the current prompts; the rerun of q11–q30 stopped on Groq's daily token
  limit (200k tokens per day on the free tier), so their rows come from the previous run.

**Full model.** All 69 questions (63 to answer, 6 to refuse), same LLM
(`results/openai_gpt-oss-20b_full/summary.md`):

| Experiment  | Overall correct | DAX correct | Correct refusals | Fixed by retry | Avg prompt tokens | Avg latency |
|-------------|-----------------|-------------|------------------|----------------|-------------------|-------------|
| `baseline`  | 78% (54/69)     | 78% (49/63) | 5/6              | -              | 4,543             | 23 s        |
| `nlp_retry` | **93% (64/69)** | **92% (58/63)** | **6/6**      | 7              | 1,432             | 5 s         |

| Level  | `baseline` | `nlp_retry` |
|--------|------------|-------------|
| simple | 82%        | 100%        |
| medium | 91%        | 83%         |
| tricky | 62%        | 96%         |

- The NLP layer matters most on the traps (62% → 96%): right fact table among 10, inactive or
  many-to-many relationships, misleading columns, impossible questions. The prompt is 3 times smaller
  and answers come 4 times faster.
- Self-correction repaired 7 queries.
- `nlp_retry` still fails on 5 questions: f03 (counts all 701 resellers of `DimReseller` instead of
  the 489 that ordered in 2013, the question's trap), f13 (filters France through the reseller's
  address instead of the sales territory), q04 (a badly written measure reference that 3 attempts do
  not fix), q16 (the year filter does not reach the revenue calculation, so the ranking is wrong) and
  q26 (refuses to combine order date and ship date).
- Caveat: the glossary entries and prompt rules were added after seeing the first failures on
  these same questions, so `nlp_retry` is measured on questions it was tuned on.

## 6. Limitations and next steps

**Limitations**

- The test sets are small (30 questions on the Internet model, 69 on the full model), so a difference of
  one or two questions between experiments is not significant.
- The model card describes the structure of the model; business meaning comes only from the measures
  library and a small hand-written glossary.
- The full-model questions were used to tune the glossary and the prompt rules.

**Next steps**

- Generalisation: same code on a second warehouse (e.g. Contoso), without code changes.
- Fine-tuned BERT classifier to route out-of-model questions before any LLM call.
- French versions of the test set, to measure the translation step of the interface.
- Agent version (tools to explore the model and test queries), compared with this workflow.

## 7. Project structure

<details>
<summary>Show the repository tree</summary>

```
DAXpilot/
├── README.md / README.fr.md        # this file (EN / FR)
├── GUIDE_INTERFACE_FR.md           # how to launch and use the web interface (French)
├── DAXpilot_architecture.pdf       # architecture diagram
├── requirements.txt                # Python dependencies
├── .env.example                    # Groq API key, to copy into .env
├── app.py                          # web interface (Streamlit): text or voice question -> DAX -> result
├── .streamlit/config.toml          # look of the web interface
│
├── config/
│   └── settings.yaml               # everything specific to the warehouse, the LLM and the experiments
│
├── data/
│   ├── model_card.json / .txt      # structure of the model, Internet scope (generated from the .pbix)
│   ├── model_card_full.json / .txt # same for the full model (26 tables)
│   ├── library.yaml                # validated measures library (also the glossary of measures)
│   ├── glossary.yaml               # business concepts no column name says (salesperson, headcount...)
│   ├── questions.yaml              # test set: 30 questions with level and reference SQL
│   ├── questions_full.yaml         # 39 extra questions for the full model, each with its trap
│   ├── gold/                       # correct results, computed from the reference SQL
│   └── synthetic_router_train.jsonl  # 480 synthetic questions to train the adaptive RRF router
│
├── src/
│   ├── config.py                   # settings, paths, scope (internet / full)
│   ├── db.py                       # SQL Server connection (reference results)
│   ├── pbi.py                      # connection to the model open in Power BI Desktop (ADOMD.NET)
│   ├── extract_model.py            # builds the model card from the .pbix
│   ├── run_reference.py            # runs the reference SQL -> data/gold/
│   ├── llm.py                      # LLM call (Groq or Ollama), disk cache, retries
│   ├── prompts.py                  # prompt construction and JSON answer parsing
│   ├── pipeline.py                 # NLP -> prompt -> LLM -> Power BI -> self-correction -> score
│   ├── scoring.py                  # compares a DAX result with the gold result
│   ├── evaluate.py                 # results tables -> results/<model>/summary.md
│   ├── benchmark.py                # runs the pipeline for several LLMs and compares them
│   ├── assistant.py                # answers one question (used by app.py)
│   ├── speech.py                   # speech recognition and translation with Whisper (Groq)
│   └── nlp/
│       ├── text.py                 # spaCy pipeline, lemmas, identifier splitting
│       ├── entities.py             # question frame: years, dates, ranking, date role, values, concepts
│       ├── schema_linking.py       # columns and measures: BM25 + embeddings + weighted RRF, main fact table
│       ├── lexical_features.py     # 6 lexical features of a question (input of the router)
│       ├── adaptive_router.py      # small MLP that predicts the RRF weights per question
│       └── evaluate_nlp.py         # evaluates the NLP layer against the reference SQL (no LLM)
│
├── scripts/
│   ├── generate_synthetic_router_pairs.py  # builds the router training set
│   ├── train_rrf_router.py                 # 5-fold cross-validation and training of the router
│   └── eval_ablation_adaptive_rrf.py       # compares the RRF variants
├── models/
│   └── adaptive_rrf_router.pt      # trained router
├── tests/
│   └── test_adaptive_rrf.py        # tests of the RRF variants and pipeline options
├── docs/
│   ├── rapport_DAXpilot.pdf        # project report (French, 9 pages)
│   └── demo_*.jpg                  # screenshots of the web interface
│
└── results/
    ├── nlp_evaluation.md           # NLP layer, Internet scope
    ├── nlp_evaluation_full.md      # NLP layer, full model
    ├── ablation_adaptive_rrf.md    # RRF ablation study
    ├── openai_gpt-oss-20b/         # end-to-end run, Internet scope: queries, traces, evaluation, summary
    ├── openai_gpt-oss-20b_full/    # end-to-end run, full model
    └── run_*.txt, log.txt          # console logs of the runs
```

</details>

## 8. Team, acknowledgements and license

**Team:** Yasmine Abdelhedi, Khalil Zaghla, Emna Kaaniche, 3rd year Data Science at ENETCOM (Sfax).
Project for the *Natural Language Processing* and *Generative AI* courses, supervised by
Nessrine Trabelsi (2026–2027).

**Acknowledgements:** the AdventureWorksDW2025 sample data warehouse (Microsoft); `gpt-oss-20b` and
Whisper, served by Groq; `bge-small-en-v1.5` (BAAI); spaCy.

**License:** academic project, all rights reserved by the authors.
