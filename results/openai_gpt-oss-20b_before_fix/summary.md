## Results

| Configuration   | Overall correct   | DAX runs    | DAX correct   | Correct refusals   |   Avg prompt tokens |   Avg latency (s) |
|:----------------|:------------------|:------------|:--------------|:-------------------|--------------------:|------------------:|
| library         | 80% (24/30)       | 81% (21/26) | 77% (20/26)   | 100% (4/4)         |                2431 |              8.1  |
| no_library      | 70% (21/30)       | 88% (23/26) | 73% (19/26)   | 50% (2/4)          |                1784 |              6.31 |

## Correct by level

| level   | library   | no_library   |
|:--------|:----------|:-------------|
| medium  | 60%       | 60%          |
| simple  | 90%       | 80%          |
| tricky  | 90%       | 70%          |