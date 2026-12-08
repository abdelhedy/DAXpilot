"""Standalone synthetic training-pair generator for Track 2B (Query-Adaptive Weighted RRF MLP Router).

Generates 450-500 schema-grounded, stratified synthetic training queries strictly isolated from
the 30 held-out benchmark questions in `data/questions.yaml`, computes raw BM25 vs. Dense
(`BAAI/bge-small-en-v1.5`) reciprocal-rank rollouts without glossary synonym expansion or frame forcing,
filters ambiguous ties, and writes temperature-scaled soft target weights to `data/synthetic_router_train.jsonl`.

Usage:
    python scripts/generate_synthetic_router_pairs.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Ensure repository root is importable when invoked as `python scripts/generate_synthetic_router_pairs.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openai import APIConnectionError, APIStatusError, BadRequestError, OpenAI, RateLimitError

from src.config import load_settings, load_yaml, path
from src.nlp.schema_linking import SchemaIndex, _encoder
from src.nlp.text import split_identifier

BATCH_CACHE_DIR = ROOT / ".cache" / "synthetic_router_batches"

# Archetype names and default target counts (480 total -> 25% / 35% / 25% / 15%)
ARCHETYPES = (
    "literal_value_anchored",
    "vocabulary_gap_paraphrase",
    "hybrid_mixed_constraint",
    "multihop_inactive_trap",
)
DEFAULT_BUCKET_QUOTAS = {
    "literal_value_anchored": 120,      # 25.0%
    "vocabulary_gap_paraphrase": 168,   # 35.0%
    "hybrid_mixed_constraint": 120,     # 25.0%
    "multihop_inactive_trap": 72,       # 15.0%
}

# Semantic concept hints so Bucket 2 & Bucket 3 prompts describe columns without leaking identifier tokens
COLUMN_CONCEPT_HINTS = {
    "FactInternetSales[SalesAmount]": "gross online transaction proceeds / top-line billing",
    "FactInternetSales[OrderQuantity]": "volume of items purchased / unit count moved",
    "FactInternetSales[ExtendedAmount]": "pre-discount line-itemgross value",
    "FactInternetSales[UnitPrice]": "per-item selling price charged",
    "FactInternetSales[UnitPriceDiscountPct]": "percentage markdown rate applied per item",
    "FactInternetSales[DiscountAmount]": "monetary markdown / promotional price reduction",
    "FactInternetSales[ProductStandardCost]": "baseline per-unit manufacturing expense",
    "FactInternetSales[TotalProductCost]": "aggregate cost of goods sold / COGS expenditure",
    "FactInternetSales[TaxAmt]": "government levy / sales duty collected",
    "FactInternetSales[Freight]": "shipping fee / parcel delivery charge",
    "FactInternetSales[SalesOrderNumber]": "distinct checkout invoice / purchase transaction count",
    "FactInternetSales[SalesOrderLineNumber]": "individual basket line-item entries",
    "FactInternetSales[CarrierTrackingNumber]": "courier shipment tracking code",
    "FactInternetSales[CustomerPONumber]": "buyer purchase reference code",
    "FactInternetSales[RevisionNumber]": "invoice modification version count",
    "DimCustomer[YearlyIncome]": "buyer annual household earnings / salary level",
    "DimCustomer[TotalChildren]": "offspring count / total kids in buyer family",
    "DimCustomer[NumberChildrenAtHome]": "dependents currently residing in the household",
    "DimCustomer[EnglishEducation]": "academic attainment / schooling credential",
    "DimCustomer[EnglishOccupation]": "job role / professional vocation tier",
    "DimCustomer[HouseOwnerFlag]": "homeownership status (property owner vs renter)",
    "DimCustomer[NumberCarsOwned]": "personal automobile / vehicle count owned",
    "DimCustomer[CommuteDistance]": "daily workplace travel mileage bracket",
    "DimCustomer[MaritalStatus]": "wedlock / married vs single demographic",
    "DimCustomer[Gender]": "male vs female buyer demographic",
    "DimCustomer[BirthDate]": "buyer date of birth / age cohort",
    "DimCustomer[DateFirstPurchase]": "initial buyer onboarding / first acquisition date",
    "DimProduct[StandardCost]": "catalog baseline production cost",
    "DimProduct[ListPrice]": "catalog retail sticker price / MSRP",
    "DimProduct[DealerPrice]": "wholesale distributor price",
    "DimProduct[SafetyStockLevel]": "minimum warehouse buffer inventory threshold",
    "DimProduct[ReorderPoint]": "inventory replenishment trigger threshold",
    "DimProduct[Weight]": "physical mass / heaviness of the item",
    "DimProduct[DaysToManufacture]": "factory production lead-time duration",
    "DimProduct[Size]": "numeric dimension / frame measurement",
    "DimProduct[SizeRange]": "dimension bracket / apparel or frame sizing band",
    "DimProduct[Color]": "paint finish / shade",
    "DimProduct[ProductLine]": "catalog series tier",
    "DimProduct[Class]": "quality grade tier",
    "DimProduct[Style]": "rider cut / design configuration",
    "DimProduct[ModelName]": "catalog design family",
    "DimProduct[EnglishProductName]": "individual merchandise SKU title",
    "DimProductCategory[EnglishProductCategoryName]": "top-level merchandise division",
    "DimProductSubcategory[EnglishProductSubcategoryName]": "mid-tier merchandise group",
    "DimGeography[City]": "municipality / urban locality",
    "DimGeography[StateProvinceName]": "regional state or province jurisdiction",
    "DimGeography[PostalCode]": "zip / mailing zone code",
    "DimGeography[EnglishCountryRegionName]": "nation of residence",
    "DimSalesTerritory[SalesTerritoryRegion]": "commercial coverage sub-zone",
    "DimSalesTerritory[SalesTerritoryCountry]": "commercial market nation",
    "DimSalesTerritory[SalesTerritoryGroup]": "continental commercial super-region",
    "DimDate[CalendarYear]": "12-month January-to-December period",
    "DimDate[CalendarQuarter]": "three-month calendar period",
    "DimDate[CalendarSemester]": "six-month half-year period",
    "DimDate[MonthNumberOfYear]": "numeric month index (1-12)",
    "DimDate[EnglishMonthName]": "named month of the year",
    "DimDate[WeekNumberOfYear]": "ISO / annual week index",
    "DimDate[EnglishDayNameOfWeek]": "weekday name (Monday-Sunday)",
}

QUERY_STYLES = [
    "concise analyst keyword request (e.g., 'Break down ... by ...')",
    "executive KPI question (e.g., 'How does ... compare across ...?')",
    "imperative BI report prompt (e.g., 'Show ... grouped by ...')",
    "audit / operational check (e.g., 'Report ... for transactions matching ...')",
    "direct analytical inquiry starting with 'Across ...' or 'Among ...'",
    "ranking or distribution inquiry (e.g., 'List ... alongside ...')",
    "slice-and-dice filter prompt starting with 'For ...'",
    "finance / operations summary (e.g., 'Summarize ... segmented by ...')",
]

GENERIC_ALLOWED_WORDS = {
    "date", "year", "month", "week", "day", "number", "name", "english",
    "key", "alternate", "full", "total", "flag", "amount", "fact", "dim", "per",
}


def resolve_llm_client(cfg: dict) -> tuple[OpenAI, str]:
    """Build OpenAI-compatible client using settings.yaml (`NL2DAX_GROQ_API_KEY` or `GROQ_API_KEY`)."""
    env_name = cfg.get("api_key_env") or ""
    api_key = (
        os.getenv(env_name, "")
        or os.getenv("GROQ_API_KEY", "")
        or os.getenv("OPENAI_API_KEY", "")
        or "not-needed"
    )
    model = cfg["model"]
    return OpenAI(base_url=cfg["base_url"], api_key=api_key), model


FALLBACK_GROQ_MODELS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]


def call_llm_batch(client: OpenAI, model: str, cfg: dict, messages: list[dict], seed_tag: str, min_items: int = 4) -> list[dict]:
    """Call the configured LLM for a batch of specs with disk caching, TPD model fallback, and rate-limit backoff."""
    cache_key = hashlib.sha256(
        json.dumps({"seed_tag": seed_tag, "model": model, "messages": messages}, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    BATCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = BATCH_CACHE_DIR / f"{cache_key}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if len(cached.get("items", [])) >= min_items:
            return cached["items"]

    active_model = os.environ.get("_ACTIVE_FALLBACK_MODEL") or model
    payload = {
        "model": active_model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": min(int(cfg.get("max_tokens", 8000)), 2800),
        "response_format": {"type": "json_object"},
    }
    if "gpt-oss" in active_model.lower():
        payload["reasoning_effort"] = "low"

    max_retries = max(int(cfg.get("max_retries", 10)), 10)
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(**payload)
            text = resp.choices[0].message.content or "{}"
            parsed = _parse_batch_json(text)
            if len(parsed) >= min_items:
                cache_file.write_text(json.dumps({"items": parsed, "used_model": payload["model"]}, indent=2, ensure_ascii=False), encoding="utf-8")
            time.sleep(min(float(cfg.get("pause_s", 2)), 1.0))
            return parsed
        except BadRequestError as e:
            if "reasoning_effort" in payload:
                payload.pop("reasoning_effort")
                continue
            if "response_format" in payload:
                payload.pop("response_format")
                continue
            print(f"  [warn] BadRequestError on batch: {str(e)[:120]}", flush=True)
            return []
        except (RateLimitError, APIConnectionError) as e:
            if "per day" in str(e).lower():
                tried = payload["model"]
                next_models = [m for m in FALLBACK_GROQ_MODELS if m != tried]
                if next_models:
                    fb = next_models[0]
                    os.environ["_ACTIVE_FALLBACK_MODEL"] = fb
                    payload["model"] = fb
                    if "gpt-oss" in fb.lower():
                        payload["reasoning_effort"] = "low"
                    else:
                        payload.pop("reasoning_effort", None)
                    print(f"  [quota-fallback] Daily token limit reached on '{tried}'; switching to '{fb}'...", flush=True)
                    continue
                raise RuntimeError(f"Daily LLM API quota reached across models: {e}") from e
            response = getattr(e, "response", None)
            retry_after = response.headers.get("retry-after") if response is not None else None
            wait = min(max(6 * (attempt + 1), float(retry_after or 0) + 1.0), 65.0)
            print(f"  [rate-limit] {type(e).__name__}, waiting {wait:.1f}s (attempt {attempt + 1}/{max_retries})...", flush=True)
            time.sleep(wait)
        except APIStatusError as e:
            if e.status_code == 413 and payload["max_tokens"] > 1500:
                payload["max_tokens"] = max(1500, int(payload["max_tokens"] * 0.65))
                continue
            raise
    return []


def _parse_batch_json(text: str) -> list[dict]:
    """Leniently extract `items` list from JSON object or JSON array response."""
    cleaned = text.strip()
    m = re.fullmatch(r"\s*```[a-zA-Z]*\s*(.*?)\s*```\s*", cleaned, re.DOTALL)
    if m:
        cleaned = m.group(1).strip()

    for opener, closer in (("{", "}"), ("[", "]")):
        s, e = cleaned.find(opener), cleaned.rfind(closer)
        if 0 <= s < e:
            try:
                obj = json.loads(cleaned[s : e + 1])
                if isinstance(obj, list):
                    return [x for x in obj if isinstance(x, dict)]
                if isinstance(obj, dict):
                    for k in ("items", "queries", "questions", "pairs", "data"):
                        if isinstance(obj.get(k), list):
                            return [x for x in obj[k] if isinstance(x, dict)]
            except json.JSONDecodeError:
                continue
    salvaged = [
        {"spec_id": m.group(1), "question": m.group(2)}
        for m in re.finditer(r'\{\s*"spec_id"\s*:\s*"([^"]+)"\s*,\s*"question"\s*:\s*"((?:[^"\\]|\\.)+)"\s*\}', cleaned)
    ]
    return salvaged


def build_raw_rollout_index(card: dict, library: list[dict]) -> SchemaIndex:
    """Build SchemaIndex with `library.yaml` hand-curated synonyms stripped for unbiased raw rollout."""
    stripped_library = [{**m, "synonyms": []} for m in (library or [])]
    return SchemaIndex(card, stripped_library)


def collect_schema_pools(card: dict, library: list[dict]) -> dict:
    """Organize schema columns, sample values, measures, and relationships for stratified sampling."""
    all_columns = []
    value_columns = []  # (ref, table, col, [usable_values])
    metric_columns = []
    dimension_columns = []
    key_suffixes = ("Key",)

    for t in card["tables"]:
        tname = t["name"]
        for c in t["columns"]:
            cname = c["name"]
            ref = f"{tname}[{cname}]"
            all_columns.append((ref, tname, cname, c["type"], c.get("sample_values", [])))

            vals = [
                v for v in c.get("sample_values", [])
                if len(v.strip()) >= 2 and v.strip().upper() != "NA"
            ]
            # Keep single-letter codes only when paired with clear context, prefer >=2 chars or distinctive codes
            distinctive_vals = [v for v in vals if len(v.strip()) >= 2]
            if distinctive_vals:
                value_columns.append((ref, tname, cname, distinctive_vals))

            if not cname.endswith(key_suffixes):
                if t["role"] == "fact" and c["type"] in ("fixed decimal", "decimal", "integer"):
                    metric_columns.append(ref)
                elif c["type"] in ("fixed decimal", "decimal", "integer") and cname in (
                    "YearlyIncome", "TotalChildren", "NumberChildrenAtHome", "NumberCarsOwned",
                    "StandardCost", "ListPrice", "DealerPrice", "SafetyStockLevel",
                    "ReorderPoint", "Weight", "DaysToManufacture",
                ):
                    metric_columns.append(ref)
                else:
                    dimension_columns.append(ref)

    inactive_rels = [r for r in card["relationships"] if not r["active"]]
    fiscal_cols = [
        f"DimDate[{c['name']}]"
        for t in card["tables"] if t["name"] == "DimDate"
        for c in t["columns"] if "Fiscal" in c["name"]
    ]
    date_cols = [
        f"DimDate[{c['name']}]"
        for t in card["tables"] if t["name"] == "DimDate"
        for c in t["columns"] if not c["name"].endswith("Key") and "Fiscal" not in c["name"]
    ]
    measures = [m["name"] for m in (library or [])]

    return {
        "all_columns": all_columns,
        "value_columns": value_columns,
        "metric_columns": metric_columns,
        "dimension_columns": dimension_columns,
        "inactive_rels": inactive_rels,
        "fiscal_cols": fiscal_cols,
        "date_cols": date_cols,
        "measures": measures,
        "measure_defs": {m["name"]: m["definition"] for m in (library or [])},
    }


def forbidden_tokens_for_entities(entities: list[str]) -> list[str]:
    """Identifier tokens strictly forbidden in vocabulary-gap / paraphrased segments."""
    tokens = set()
    for ent in entities:
        if "[" in ent:
            tname, cname = ent.split("[", 1)
            cname = cname.rstrip("]")
            raw_words = split_identifier(tname).split() + split_identifier(cname).split()
        else:
            raw_words = split_identifier(ent).split()
        for w in raw_words:
            w = w.lower().strip()
            if len(w) >= 3 and w not in GENERIC_ALLOWED_WORDS:
                tokens.add(w)
                if w.endswith("s") and len(w) > 4:
                    tokens.add(w[:-1])
    return sorted(tokens)


def describe_entity_without_leaking(ent: str, measure_defs: dict[str, str]) -> str:
    """Return a conceptual description of a schema entity without exposing its identifier tokens."""
    if ent in COLUMN_CONCEPT_HINTS:
        return COLUMN_CONCEPT_HINTS[ent]
    if ent in measure_defs:
        return f"business KPI concept: {measure_defs[ent]}"
    if "[" in ent:
        tname, cname = ent.split("[", 1)
        cname = cname.rstrip("]")
        return f"concept represented by {split_identifier(cname)} in {split_identifier(tname)} (paraphrase completely)"
    return f"business metric concept ({ent})"


def _compatible_dims(metric_ref: str, dims: list[str]) -> list[str]:
    """Keep star-schema combinations realistic (product metrics with product dims, customer metrics with customer/geo dims)."""
    if metric_ref.startswith("DimProduct["):
        allowed = ("DimProduct[", "DimProductSubcategory[", "DimProductCategory[")
        filtered = [d for d in dims if d.startswith(allowed)]
        return filtered or dims
    if metric_ref.startswith("DimCustomer["):
        allowed = ("DimCustomer[", "DimGeography[", "DimSalesTerritory[")
        filtered = [d for d in dims if d.startswith(allowed)]
        return filtered or dims
    return dims


def _compatible_value_cols(metric_ref: str, value_cols: list[tuple]) -> list[tuple]:
    if metric_ref.startswith("DimProduct["):
        filtered = [vc for vc in value_cols if vc[0].startswith(("DimProduct[", "DimProductCategory["))]
        return filtered or value_cols
    if metric_ref.startswith("DimCustomer["):
        filtered = [vc for vc in value_cols if vc[0].startswith(("DimCustomer[", "DimGeography[", "DimSalesTerritory["))]
        return filtered or value_cols
    return value_cols


def sample_specs(
    rng: random.Random,
    pools: dict,
    bucket_needs: dict[str, int],
    batch_size: int = 16,
) -> list[dict]:
    """Create up to `batch_size` stratified query generation specs for buckets needing more items."""
    specs = []
    # Build weighted pool of needed archetypes
    weighted_choices = []
    for arch, need in bucket_needs.items():
        if need > 0:
            weighted_choices.extend([arch] * max(1, need))
    if not weighted_choices:
        return []

    sales_metrics = [m for m in pools["metric_columns"] if m.startswith("FactInternetSales[")]

    for idx in range(batch_size):
        arch = rng.choice(weighted_choices)
        style = rng.choice(QUERY_STYLES)
        spec_id = f"s{idx + 1}"

        if arch == "literal_value_anchored":
            # Sample 1 metric first, then 1-2 compatible columns with sample_values
            metric = rng.choice(pools["metric_columns"])
            compat_vcols = _compatible_value_cols(metric, pools["value_columns"])
            n_val_cols = 2 if (len(compat_vcols) >= 2 and rng.random() < 0.40) else 1
            chosen_vcols = rng.sample(compat_vcols, k=n_val_cols)
            literals = []
            gold = []
            literal_notes = []
            for ref, _t, cname, vals in chosen_vcols:
                val = rng.choice(vals)
                gold.append(ref)
                literals.append(val)
                literal_notes.append(f"exact value '{val}' (for {split_identifier(cname)})")
            if metric not in gold:
                gold.append(metric)
            _, mc = metric.split("[", 1)
            mc_words = split_identifier(mc.rstrip("]"))
            specs.append({
                "spec_id": spec_id,
                "archetype": arch,
                "style": style,
                "gold_entities": gold,
                "required_literals": literals,
                "forbidden_tokens": [],
                "prompt_brief": (
                    f"[Literal/Value-Anchored] Write a concise BI question ({style}) asking for "
                    f"'{mc_words}' filtered to {', '.join(literal_notes)}. "
                    f"MUST include the exact literal string(s) {literals} verbatim (preserve exact spelling)."
                ),
            })

        elif arch == "vocabulary_gap_paraphrase":
            # Sample 1 metric/measure + 1-2 compatible dimensions (2-4 gold entities total); forbid all identifier tokens
            paraphrasable_metrics = [m for m in pools["metric_columns"] if m in COLUMN_CONCEPT_HINTS]
            paraphrasable_dims = [d for d in pools["dimension_columns"] if d in COLUMN_CONCEPT_HINTS]
            primary_metric = rng.choice(paraphrasable_metrics)
            compat_dims = _compatible_dims(primary_metric, paraphrasable_dims)
            n_dims = rng.choice([1, 2, 2])
            d_pick = rng.sample(compat_dims, k=min(n_dims, len(compat_dims)))
            gold = [primary_metric]
            if primary_metric.startswith("FactInternetSales[") and rng.random() < 0.25:
                second_m = rng.choice([m for m in sales_metrics if m in COLUMN_CONCEPT_HINTS and m != primary_metric])
                gold.append(second_m)
            gold.extend(d for d in d_pick if d not in gold)
            if primary_metric.startswith("FactInternetSales[") and rng.random() < 0.20 and pools["measures"] and len(gold) < 4:
                meas = rng.choice(pools["measures"])
                gold.append(meas)
            gold = gold[:4]
            forb = forbidden_tokens_for_entities(gold)
            concepts = [describe_entity_without_leaking(g, pools["measure_defs"]) for g in gold]
            specs.append({
                "spec_id": spec_id,
                "archetype": arch,
                "style": style,
                "gold_entities": gold,
                "required_literals": [],
                "forbidden_tokens": forb,
                "prompt_brief": (
                    f"[Vocabulary-Gap Paraphrase] Write a natural business question ({style}) analyzing "
                    f"{concepts[0]} broken down or filtered by {'; '.join(concepts[1:])}. "
                    f"STRICTLY FORBIDDEN words (do NOT use any of these or their plurals): {forb}."
                ),
            })

        elif arch == "hybrid_mixed_constraint":
            # 1 exact literal sample value OR calendar year + 1-2 paraphrased KPIs
            paraphrasable_metrics = [m for m in pools["metric_columns"] if m in COLUMN_CONCEPT_HINTS]
            paraphrasable_dims = [d for d in pools["dimension_columns"] if d in COLUMN_CONCEPT_HINTS]
            use_year = rng.random() < 0.30
            if use_year:
                primary_metric = rng.choice([m for m in sales_metrics if m in COLUMN_CONCEPT_HINTS])
            else:
                primary_metric = rng.choice(paraphrasable_metrics)
            kpi_targets = [primary_metric]
            compat_dims = _compatible_dims(primary_metric, paraphrasable_dims)
            if rng.random() < 0.45 and compat_dims:
                extra_dim = rng.choice(compat_dims)
                if extra_dim not in kpi_targets:
                    kpi_targets.append(extra_dim)

            forb = forbidden_tokens_for_entities(kpi_targets)
            concepts = [describe_entity_without_leaking(g, pools["measure_defs"]) for g in kpi_targets]

            if use_year:
                yr = str(rng.choice([2011, 2012, 2013, 2014]))
                gold = list(dict.fromkeys(["DimDate[CalendarYear]"] + kpi_targets))
                literals = [yr]
                anchor_desc = f"the exact year '{yr}'"
            else:
                compat_vcols = _compatible_value_cols(primary_metric, pools["value_columns"])
                vref, _vt, _vcname, vals = rng.choice(compat_vcols)
                val = rng.choice(vals)
                gold = list(dict.fromkeys([vref] + [k for k in kpi_targets if k != vref]))
                forb = [w for w in forb if w not in val.lower()]
                literals = [val]
                anchor_desc = f"the exact filter value '{val}'"

            specs.append({
                "spec_id": spec_id,
                "archetype": arch,
                "style": style,
                "gold_entities": gold,
                "required_literals": literals,
                "forbidden_tokens": forb,
                "prompt_brief": (
                    f"[Hybrid Mixed Constraint] Combine {anchor_desc} (MUST appear verbatim) with "
                    f"paraphrased business concept(s): {'; '.join(concepts)} ({style}). "
                    f"STRICTLY FORBIDDEN words for the KPI part: {forb}."
                ),
            })

        else:  # multihop_inactive_trap
            trap_mode = rng.choice(["ship_inactive", "due_inactive", "dual_date", "geo_territory_inactive", "fiscal_multihop"])
            metric = rng.choice(sales_metrics)
            mc_concept = describe_entity_without_leaking(metric, pools["measure_defs"])

            if trap_mode == "ship_inactive":
                dcol = rng.choice(["DimDate[CalendarYear]", "DimDate[EnglishMonthName]", "DimDate[CalendarQuarter]", "DimDate[FiscalYear]"])
                gold = list(dict.fromkeys(["FactInternetSales[ShipDateKey]", dcol, metric]))
                brief = (
                    f"[Inactive Relationship - ShipDateKey] Ask ({style}) about {mc_concept} specifically based on when "
                    f"parcels were shipped / dispatched / handed to carrier across {split_identifier(dcol.split('[')[1].rstrip(']'))}."
                )
            elif trap_mode == "due_inactive":
                dcol = rng.choice(["DimDate[CalendarYear]", "DimDate[CalendarQuarter]", "DimDate[EnglishMonthName]", "DimDate[FiscalQuarter]"])
                gold = list(dict.fromkeys(["FactInternetSales[DueDateKey]", dcol, metric]))
                brief = (
                    f"[Inactive Relationship - DueDateKey] Ask ({style}) about {mc_concept} grouped or filtered by when "
                    f"orders were scheduled / payment or delivery was due ({split_identifier(dcol.split('[')[1].rstrip(']'))})."
                )
            elif trap_mode == "dual_date":
                second_key = rng.choice(["FactInternetSales[ShipDateKey]", "FactInternetSales[DueDateKey]"])
                role_word = "shipped/dispatched" if "Ship" in second_key else "due/scheduled"
                yr1, yr2 = rng.sample(["2011", "2012", "2013", "2014"], k=2)
                gold = list(dict.fromkeys(["FactInternetSales[OrderDateKey]", second_key, "DimDate[CalendarYear]", metric]))
                brief = (
                    f"[Dual Date Relationship Trap] Ask ({style}) about {mc_concept} for orders placed in {yr1} "
                    f"that were {role_word} in {yr2}."
                )
            elif trap_mode == "geo_territory_inactive":
                gcol = rng.choice(["DimGeography[City]", "DimGeography[StateProvinceName]", "DimGeography[EnglishCountryRegionName]"])
                tcol = rng.choice(["DimSalesTerritory[SalesTerritoryRegion]", "DimSalesTerritory[SalesTerritoryGroup]", "DimSalesTerritory[SalesTerritoryCountry]"])
                gold = list(dict.fromkeys(["DimGeography[SalesTerritoryKey]", gcol, tcol, metric]))
                brief = (
                    f"[Multi-Hop Geography/Territory Trap] Ask ({style}) comparing {mc_concept} by buyer residence "
                    f"({COLUMN_CONCEPT_HINTS.get(gcol, gcol)}) alongside commercial territory ({COLUMN_CONCEPT_HINTS.get(tcol, tcol)})."
                )
            else:  # fiscal_multihop
                fcol = rng.choice(pools["fiscal_cols"])
                hop_cols = rng.choice([
                    ["DimProductCategory[EnglishProductCategoryName]", "DimProductSubcategory[EnglishProductSubcategoryName]"],
                    ["DimCustomer[EnglishEducation]", "DimGeography[EnglishCountryRegionName]"],
                    ["DimProduct[Color]", "DimProductCategory[EnglishProductCategoryName]"],
                ])
                gold = list(dict.fromkeys([fcol] + hop_cols + [metric]))
                f_words = split_identifier(fcol.split("[")[1].rstrip("]"))
                hop_desc = " and ".join(COLUMN_CONCEPT_HINTS.get(c, c) for c in hop_cols)
                brief = (
                    f"[Fiscal & Multi-Hop Join] Ask ({style}) for {mc_concept} broken down by explicit '{f_words}' "
                    f"(must mention 'fiscal') and {hop_desc}."
                )

            specs.append({
                "spec_id": spec_id,
                "archetype": arch,
                "style": style,
                "gold_entities": gold,
                "required_literals": ["fiscal"] if trap_mode == "fiscal_multihop" else [],
                "forbidden_tokens": [],
                "prompt_brief": brief,
            })

    return specs


def build_generation_messages(specs: list[dict]) -> list[dict]:
    """Construct system + user messages to generate a JSON batch of realistic BI questions."""
    system = (
        "You generate realistic business-intelligence user questions over an e-commerce bicycle & accessories "
        "star-schema data warehouse. For every item in the input list:\n"
        "1. Produce ONE natural, grammatical single-sentence question or analyst request (8 to 22 words).\n"
        "2. Strictly include every string in `required_literals` verbatim.\n"
        "3. NEVER use any word listed in `forbidden_tokens` (nor its plural/stem).\n"
        "4. Vary sentence openings naturally (avoid starting every question with 'What was the...').\n"
        "5. Never mention SQL, DAX, table names (`FactInternetSales`, `DimDate`), or bracket syntax.\n\n"
        "Respond with a JSON object ONLY:\n"
        '{"items": [{"spec_id": "s1", "question": "..."}, ...]}'
    )
    lines = [f"- {s['spec_id']}: {s['prompt_brief']}" for s in specs]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "Generate one question per spec:\n" + "\n".join(lines)},
    ]


def passes_lexical_constraints(question: str, spec: dict) -> tuple[bool, str]:
    """Verify verbatim literals and forbidden-token rules before embedding rollout."""
    q_clean = question.strip()
    if len(q_clean) < 15 or len(q_clean.split()) < 4 or len(q_clean.split()) > 35:
        return False, "invalid_length"
    if any(bad in q_clean for bad in ("FactInternetSales", "DimProduct", "DimCustomer", "DimDate", "EVALUATE", "SELECT ")):
        return False, "schema_identifier_leak"

    q_lower = q_clean.lower()
    for lit in spec.get("required_literals", []):
        if lit.lower() not in q_lower:
            return False, f"missing_literal:{lit}"

    q_words = set(re.findall(r"[a-z]+", q_lower))
    for forb in spec.get("forbidden_tokens", []):
        f = forb.lower()
        if f in q_words or (f + "s") in q_words or (f + "ed") in q_words:
            return False, f"forbidden_token:{f}"

    return True, "ok"


def compute_mean_rr(ranking: list[int], gold_indices: list[int]) -> float:
    """Mean Reciprocal Rank (1-based) across all gold entities in `gold_indices`."""
    pos_of = {item_idx: rank for rank, item_idx in enumerate(ranking, start=1)}
    rrs = [1.0 / pos_of[g] for g in gold_indices if g in pos_of]
    return float(sum(rrs) / len(rrs)) if rrs else 0.0


def compute_soft_targets(rr_sparse: float, rr_dense: float, tau: float = 0.15) -> list[float]:
    """Temperature-scaled softmax over `[rr_sparse, rr_dense]` (`tau = 0.15`)."""
    m = max(rr_sparse, rr_dense)
    e_s = math.exp((rr_sparse - m) / tau)
    e_d = math.exp((rr_dense - m) / tau)
    denom = e_s + e_d
    w_s = e_s / denom
    w_d = e_d / denom
    return [round(w_s, 6), round(1.0 - round(w_s, 6), 6)]


def generate_dataset(
    target_quotas: dict[str, int],
    max_test_sim: float = 0.82,
    max_self_sim: float = 0.90,
    min_rr_gap: float = 0.02,
    tau: float = 0.15,
    batch_size: int = 20,
    seed: int = 42,
    max_rounds: int = 160,
    checkpoint_path: Path | None = None,
) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    settings = load_settings()
    card = json.loads(path("model_card_json").read_text(encoding="utf-8"))
    library = load_yaml("library")
    benchmark_questions = [q["question"] for q in load_yaml("questions")]

    print("1. Initializing raw SchemaIndex (synonyms & frame expansion disabled) and BGE encoder...", flush=True)
    rollout_index = build_raw_rollout_index(card, library)
    ref_to_idx = {it["ref"]: i for i, it in enumerate(rollout_index.items)}
    encoder = _encoder()

    q_prefix = settings["nlp"].get("query_prefix", "")
    bench_vecs = encoder.encode(benchmark_questions, normalize_embeddings=True)
    bench_vecs_pref = (
        encoder.encode([q_prefix + q for q in benchmark_questions], normalize_embeddings=True)
        if q_prefix else bench_vecs
    )

    pools = collect_schema_pools(card, library)
    client, llm_model = resolve_llm_client(settings["llm"])
    print(f"2. Connected LLM config: model='{llm_model}' | base_url='{settings['llm']['base_url']}'", flush=True)
    print(f"   Schema items indexed: {len(rollout_index.items)} | Held-out benchmark questions: {len(benchmark_questions)}", flush=True)
    print(f"   Target stratified quotas: {target_quotas} (total={sum(target_quotas.values())})\n", flush=True)

    retained: list[dict] = []
    retained_vecs: list[np.ndarray] = []
    retained_by_bucket = Counter()
    stats = Counter()

    for round_idx in range(1, max_rounds + 1):
        needs = {b: target_quotas[b] - retained_by_bucket[b] for b in ARCHETYPES}
        remaining = sum(max(0, v) for v in needs.values())
        if remaining == 0:
            break

        specs = sample_specs(rng, pools, needs, batch_size=batch_size)
        spec_by_id = {s["spec_id"]: s for s in specs}
        messages = build_generation_messages(specs)
        items = call_llm_batch(client, llm_model, settings["llm"], messages, seed_tag=f"seed{seed}_r{round_idx}")
        if not items:
            stats["empty_llm_batches"] += 1
            continue

        # Pre-filter valid candidates in this batch
        valid_candidates = []
        for item in items:
            stats["total_generated"] += 1
            sid = str(item.get("spec_id", "")).strip()
            q_text = str(item.get("question", "")).strip()
            spec = spec_by_id.get(sid)
            if spec is None or not q_text:
                stats["dropped_malformed"] += 1
                continue
            arch = spec["archetype"]
            if retained_by_bucket[arch] >= target_quotas[arch]:
                stats["dropped_bucket_full"] += 1
                continue
            ok, reason = passes_lexical_constraints(q_text, spec)
            if not ok:
                stats[f"dropped_{reason.split(':')[0]}"] += 1
                continue
            gold_indices = [ref_to_idx[g] for g in spec["gold_entities"] if g in ref_to_idx]
            if not gold_indices:
                stats["dropped_no_gold"] += 1
                continue
            valid_candidates.append((q_text, spec, gold_indices))

        if not valid_candidates:
            continue

        cand_texts = [c[0] for c in valid_candidates]
        cand_vecs = encoder.encode(cand_texts, normalize_embeddings=True)
        cand_vecs_pref = (
            encoder.encode([q_prefix + t for t in cand_texts], normalize_embeddings=True)
            if q_prefix else cand_vecs
        )

        for (q_text, spec, gold_indices), q_vec, q_vec_pref in zip(valid_candidates, cand_vecs, cand_vecs_pref):
            arch = spec["archetype"]
            if retained_by_bucket[arch] >= target_quotas[arch]:
                stats["dropped_bucket_full"] += 1
                continue

            # 1. Strict anti-leakage check against all 30 questions in data/questions.yaml (both raw & prefixed)
            max_t_sim = max(float(np.max(bench_vecs @ q_vec)), float(np.max(bench_vecs_pref @ q_vec_pref)))
            if max_t_sim > max_test_sim:
                stats["dropped_test_leakage"] += 1
                continue

            # 2. Deduplication against already-accepted synthetic questions
            if retained_vecs:
                train_sims = np.vstack(retained_vecs) @ q_vec
                if float(np.max(train_sims)) > max_self_sim:
                    stats["dropped_duplicate"] += 1
                    continue

            # 3. Raw BM25 vs Dense rollout on SchemaIndex (no synonym expansion, no frame forcing)
            bm25_ranking = rollout_index.rank_bm25(q_text)
            dense_ranking = rollout_index.rank_dense(q_text)
            rr_sparse = compute_mean_rr(bm25_ranking, gold_indices)
            rr_dense = compute_mean_rr(dense_ranking, gold_indices)

            # 4. Tie filter: |rr_sparse - rr_dense| < 0.02
            if abs(rr_sparse - rr_dense) < min_rr_gap:
                stats["dropped_ambiguous_tie"] += 1
                continue

            weights = compute_soft_targets(rr_sparse, rr_dense, tau=tau)
            record = {
                "id": f"syn_{len(retained) + 1:04d}",
                "archetype": arch,
                "question": q_text,
                "gold_entities": spec["gold_entities"],
                "rr_sparse": round(rr_sparse, 6),
                "rr_dense": round(rr_dense, 6),
                "target_weights": weights,
                "max_test_similarity": round(max_t_sim, 6),
            }
            retained.append(record)
            retained_vecs.append(q_vec)
            retained_by_bucket[arch] += 1
            stats["retained"] += 1

        if round_idx % 2 == 0 or sum(retained_by_bucket.values()) == sum(target_quotas.values()):
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                with open(checkpoint_path, "w", encoding="utf-8") as cf:
                    for rec in retained:
                        cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"   [Round {round_idx:3d}] retained={len(retained)}/{sum(target_quotas.values())} "
                f"| buckets={dict(retained_by_bucket)} "
                f"| generated={stats['total_generated']} "
                f"| leak_drop={stats['dropped_test_leakage']} "
                f"| tie_drop={stats['dropped_ambiguous_tie']}",
                flush=True,
            )

    return retained, dict(stats)


def print_summary_report(records: list[dict], stats: dict, out_path: Path, max_test_sim: float):
    """Print detailed audit & verification summary of the generated synthetic router dataset."""
    print("\n" + "=" * 78)
    print("SYNTHETIC ROUTER DATASET SUMMARY (Track 2B - Query-Adaptive Weighted RRF)")
    print("=" * 78)
    print(f"Output path             : {out_path}")
    print(f"Total LLM generated     : {stats.get('total_generated', 0)}")
    print(f"Total clean retained    : {len(records)}")
    print(f"Dropped (test sim>{max_test_sim:.2f}) : {stats.get('dropped_test_leakage', 0)}")
    print(f"Dropped (self dup>0.90) : {stats.get('dropped_duplicate', 0)}")
    print(f"Dropped (|dRR| < 0.02)  : {stats.get('dropped_ambiguous_tie', 0)}")
    print(f"Dropped (bucket quota)  : {stats.get('dropped_bucket_full', 0)}")
    other_drops = sum(
        v for k, v in stats.items()
        if k.startswith("dropped_") and k not in (
            "dropped_test_leakage", "dropped_duplicate", "dropped_ambiguous_tie", "dropped_bucket_full"
        )
    )
    print(f"Dropped (lexical check) : {other_drops}")

    if not records:
        print("WARNING: No records generated.")
        return

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_bucket[r["archetype"]].append(r)

    print("\nArchetype Distribution & Mean Soft Target Weights:")
    print(f"{'Archetype':<28} | {'Count':>5} | {'Share':>6} | {'Mean RR_sp':>10} | {'Mean RR_dn':>10} | {'Mean [w_sp, w_dn]':>19} | {'Sparse>Dense':>12}")
    print("-" * 106)
    for arch in ARCHETYPES:
        rows = by_bucket.get(arch, [])
        if not rows:
            continue
        cnt = len(rows)
        share = 100.0 * cnt / len(records)
        m_rr_s = sum(x["rr_sparse"] for x in rows) / cnt
        m_rr_d = sum(x["rr_dense"] for x in rows) / cnt
        m_ws = sum(x["target_weights"][0] for x in rows) / cnt
        m_wd = sum(x["target_weights"][1] for x in rows) / cnt
        sp_win = 100.0 * sum(1 for x in rows if x["rr_sparse"] > x["rr_dense"]) / cnt
        print(
            f"{arch:<28} | {cnt:5d} | {share:5.1f}% | {m_rr_s:10.4f} | {m_rr_d:10.4f} | "
            f"[{m_ws:6.3f}, {m_wd:6.3f}]   | {sp_win:10.1f}%"
        )

    global_max_sim = max(r["max_test_similarity"] for r in records)
    min_rr_diff = min(abs(r["rr_sparse"] - r["rr_dense"]) for r in records)
    overall_ws = sum(r["target_weights"][0] for r in records) / len(records)
    overall_wd = sum(r["target_weights"][1] for r in records) / len(records)
    overall_sp_win = sum(1 for r in records if r["rr_sparse"] > r["rr_dense"])

    print("-" * 106)
    print(f"Overall Mean Target Weights : [w_sparse={overall_ws:.4f}, w_dense={overall_wd:.4f}]")
    print(f"Modality Preference Split   : Sparse-preferred={overall_sp_win} ({100*overall_sp_win/len(records):.1f}%) | "
          f"Dense-preferred={len(records)-overall_sp_win} ({100*(len(records)-overall_sp_win)/len(records):.1f}%)")
    print(f"Min |rr_sparse - rr_dense|  : {min_rr_diff:.6f} (required >= 0.020000)")
    print(f"Max similarity to test set  : {global_max_sim:.6f} (required <= {max_test_sim:.2f} -> "
          f"{'PASS' if global_max_sim <= max_test_sim else 'FAIL'})")
    print("=" * 78)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate stratified synthetic router training pairs for Track 2B.")
    p.add_argument("--target-total", type=int, default=480, help="Total clean pairs to retain (default: 480, within 450-500).")
    p.add_argument("--batch-size", type=int, default=20, help="Specs per LLM call (default: 20).")
    p.add_argument("--max-test-sim", type=float, default=0.82, help="Max cosine similarity to data/questions.yaml (default: 0.82).")
    p.add_argument("--max-self-sim", type=float, default=0.90, help="Max cosine similarity among synthetic pairs (default: 0.90).")
    p.add_argument("--min-rr-gap", type=float, default=0.02, help="Minimum |rr_sparse - rr_dense| to keep (default: 0.02).")
    p.add_argument("--tau", type=float, default=0.15, help="Softmax temperature for soft targets (default: 0.15).")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    p.add_argument("--max-rounds", type=int, default=160, help="Maximum LLM batch rounds (default: 160).")
    p.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "synthetic_router_train.jsonl",
        help="Output JSONL path (default: data/synthetic_router_train.jsonl).",
    )
    return p.parse_args()


def main():
    args = parse_args()
    total = args.target_total
    quotas = {
        "literal_value_anchored": round(total * 0.25),
        "vocabulary_gap_paraphrase": round(total * 0.35),
        "hybrid_mixed_constraint": round(total * 0.25),
    }
    quotas["multihop_inactive_trap"] = total - sum(quotas.values())

    records, stats = generate_dataset(
        target_quotas=quotas,
        max_test_sim=args.max_test_sim,
        max_self_sim=args.max_self_sim,
        min_rr_gap=args.min_rr_gap,
        tau=args.tau,
        batch_size=args.batch_size,
        seed=args.seed,
        max_rounds=args.max_rounds,
        checkpoint_path=args.output,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print_summary_report(records, stats, args.output, args.max_test_sim)


if __name__ == "__main__":
    main()
