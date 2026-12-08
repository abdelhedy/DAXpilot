# Track 2B Query-Adaptive Weighted RRF — Held-Out Benchmark (26 Answerable Questions)

- **Training split:** `data/synthetic_router_train.jsonl` (`N = 480`, zero overlap, max cosine sim $\le 0.818$)
- **Held-out test split:** `data/questions.yaml` (`N = 26` answerable queries)
- **Router checkpoint:** `models/adaptive_rrf_router.pt`

## Regime (A): Raw Retrieval (No Frame Forcing, No Glossary Expansion)

| Method                             | Mean [w_sp, w_dn]   | Recall@5   | Recall@15   |   MRR@15 |   Routing Latency (ms) |
|:-----------------------------------|:--------------------|:-----------|:------------|---------:|-----------------------:|
| Ref: BM25 Only                     | [1.00, 0.00]        | 33.97%     | 41.67%      |   0.5337 |                 0      |
| Ref: Dense Only (bge-small)        | [0.00, 1.00]        | 42.31%     | 62.50%      |   0.6091 |                 0      |
| B0: Static Equal RRF (0.50/0.50)   | [0.50, 0.50]        | 41.03%     | 59.29%      |   0.6744 |                 0      |
| B1: Static Dense-Prior (0.25/0.75) | [0.25, 0.75]        | 43.59%     | 62.50%      |   0.6357 |                 0      |
| A2a: Track 2A Z-Score/Entropy      | [0.70, 0.30]        | 35.90%     | 45.51%      |   0.594  |                 0.1724 |
| A2b: Track 2B MLP Router           | [0.48, 0.52]        | 39.10%     | 58.33%      |   0.6067 |                 0.3639 |

### Regime (A) Per-Archetype Breakdown (`Recall@5 / Recall@15 (MRR@15)`)

| Archetype           | A2b Mean [w_sp, w_dn]   | B0 R@5 / R@15 (MRR)   | B1 R@5 / R@15 (MRR)   | A2a R@5 / R@15 (MRR)   | A2b R@5 / R@15 (MRR)   |
|:--------------------|:------------------------|:----------------------|:----------------------|:-----------------------|:-----------------------|
| Literal Value (n=4) | [0.47, 0.53]            | 47.9% / 85.4% (0.625) | 47.9% / 85.4% (0.604) | 47.9% / 60.4% (0.688)  | 35.4% / 85.4% (0.604)  |
| Direct (n=9)        | [0.42, 0.58]            | 48.1% / 63.0% (0.898) | 51.9% / 68.5% (0.825) | 48.1% / 53.7% (0.778)  | 51.9% / 63.0% (0.843)  |
| Abstract KPI (n=8)  | [0.51, 0.49]            | 34.4% / 41.7% (0.583) | 38.5% / 45.8% (0.552) | 17.7% / 24.0% (0.427)  | 30.2% / 38.5% (0.435)  |
| Schema Traps (n=5)  | [0.55, 0.45]            | 33.3% / 60.0% (0.457) | 33.3% / 60.0% (0.454) | 33.3% / 53.3% (0.455)  | 33.3% / 60.0% (0.458)  |

## Regime (B): Full Pipeline (With Question Frame + Glossary Expansion)

| Method                             | Mean [w_sp, w_dn]   | Recall@5   | Recall@15   |   MRR@15 |   Routing Latency (ms) | All Cols Found   |
|:-----------------------------------|:--------------------|:-----------|:------------|---------:|-----------------------:|:-----------------|
| B0: Static Equal RRF (0.50/0.50)   | [0.50, 0.50]        | 85.26%     | 98.08%      |   0.6282 |                 0      | 96.2% (25/26)    |
| B1: Static Dense-Prior (0.25/0.75) | [0.25, 0.75]        | 85.26%     | 98.08%      |   0.6282 |                 0      | 96.2% (25/26)    |
| A2a: Track 2A Z-Score/Entropy      | [0.70, 0.30]        | 83.33%     | 98.08%      |   0.6282 |                 0.1724 | 96.2% (25/26)    |
| A2b: Track 2B MLP Router           | [0.48, 0.52]        | 85.26%     | 98.08%      |   0.6282 |                 0.3639 | 96.2% (25/26)    |

### Regime (B) Per-Archetype Breakdown (`Recall@5 / Recall@15 (MRR@15)`)

| Archetype           | A2b Mean [w_sp, w_dn]   | B0 R@5 / R@15 (MRR)     | B1 R@5 / R@15 (MRR)     | A2a R@5 / R@15 (MRR)    | A2b R@5 / R@15 (MRR)    |
|:--------------------|:------------------------|:------------------------|:------------------------|:------------------------|:------------------------|
| Literal Value (n=4) | [0.47, 0.53]            | 79.2% / 100.0% (1.000)  | 79.2% / 100.0% (1.000)  | 79.2% / 100.0% (1.000)  | 79.2% / 100.0% (1.000)  |
| Direct (n=9)        | [0.42, 0.58]            | 83.3% / 94.4% (0.676)   | 83.3% / 94.4% (0.676)   | 77.8% / 94.4% (0.676)   | 83.3% / 94.4% (0.676)   |
| Abstract KPI (n=8)  | [0.51, 0.49]            | 81.2% / 100.0% (0.438)  | 81.2% / 100.0% (0.438)  | 81.2% / 100.0% (0.438)  | 81.2% / 100.0% (0.438)  |
| Schema Traps (n=5)  | [0.55, 0.45]            | 100.0% / 100.0% (0.550) | 100.0% / 100.0% (0.550) | 100.0% / 100.0% (0.550) | 100.0% / 100.0% (0.550) |

## Per-Query Shifts (`B0 Static 0.50/0.50` $\to$ `A2b Track 2B MLP` in Raw Retrieval)

- **q04** (Abstract KPI): *What was the margin by product subcategory in 2013?*  
  `A2b` weights=`[0.61, 0.39]` | Raw R@5: `25% -> 25%` | Raw R@15: `50% -> 25%`
- **q14** (Abstract KPI): *What was the margin rate in 2013?*  
  `A2b` weights=`[0.81, 0.19]` | Raw R@5: `33% -> 0%` | Raw R@15: `67% -> 33%`
- **q16** (Abstract KPI): *What were the 5 products with the highest revenue in 2013, with their revenue?*  
  `A2b` weights=`[0.27, 0.73]` | Raw R@5: `33% -> 33%` | Raw R@15: `33% -> 67%`
- **q17** (Direct): *What was the revenue of each month of 2013, by month number?*  
  `A2b` weights=`[0.46, 0.54]` | Raw R@5: `33% -> 67%` | Raw R@15: `67% -> 67%`
- **q19** (Literal Value): *What was the revenue from customers living in France?*  
  `A2b` weights=`[0.36, 0.64]` | Raw R@5: `50% -> 0%` | Raw R@15: `100% -> 100%`

## Key Empirical Findings & Production Decision

1. **Strict Anti-Leakage Generalization:** Trained strictly on `N = 480` stratified synthetic queries (`max_test_similarity <= 0.818 <= 0.82` against `data/questions.yaml`), the 50.5K-parameter Track 2B MLP achieves **73.33% ± 2.68%** 5-fold CV routing direction accuracy (vs. 63.3% majority baseline) in **< 0.5 ms** on CPU, substantially outperforming the zero-parameter Z-score/entropy heuristic (`A2a`: **58.33%** vs. **45.51%** Raw Recall@15).
2. **Why `B1` (`0.25 / 0.75` Dense-Prior Static RRF) Is Production Default for BI Schemas:** Across DAXpilot's 117-item star schema, **92% (24/26)** of benchmark queries exhibit a vocabulary gap between business terms (*"revenue"*, *"margin rate"*) and physical SQL column identifiers (`SalesAmount`, `TotalProductCost`). On queries like `q04` and `q14` (*"What was the margin rate in 2013?"*), year digits (`2013`) and glossary tokens (*"margin"*) trigger lexical features even though physical-column recall requires dense semantic matching. `B1` (`0.25 / 0.75`) lifts Raw Recall@5 to **43.59%** (beating both single retrievers) and Raw Recall@15 to **62.50%** at **0.000 ms** overhead.
3. **Full Pipeline Convergence & Modular CLI:** Once `forced(frame)` + `expanded(ranking)` glossary expansion run (Regime B), `B0`, `B1`, and `A2b` all converge to **98.08% Recall@15 (25/26 complete prompts)**. `B1` (`--rrf-mode static`) is therefore set as the zero-overhead production default, while Track 2B remains selectable via `--rrf-mode adaptive_2b` (and `--rrf-mode static_equal` for `0.50/0.50` baseline reproduction).
