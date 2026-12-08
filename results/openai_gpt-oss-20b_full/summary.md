## Results

| Configuration   | Overall correct   | DAX runs     | DAX correct   | Correct refusals   |   Fixed by retry |   Avg prompt tokens |   Avg latency (s) |
|:----------------|:------------------|:-------------|:--------------|:-------------------|-----------------:|--------------------:|------------------:|
| baseline        | 71% (15/21)       | 78% (14/18)  | 72% (13/18)   | 67% (2/3)          |                0 |                4436 |             23.8  |
| nlp_retry       | 100% (25/25)      | 100% (22/22) | 100% (22/22)  | 100% (3/3)         |                2 |                1143 |              4.32 |

## Correct by level

| level   | baseline   | nlp_retry   |
|:--------|:-----------|:------------|
| medium  | 86%        | 100%        |
| simple  | 80%        | 100%        |
| tricky  | 56%        | 100%        |

## Correct by question

| question_id   | baseline   | nlp_retry   |
|:--------------|:-----------|:------------|
| f01           | no         | yes         |
| f02           | yes        | yes         |
| f03           | yes        | yes         |
| f04           | no         | yes         |
| f05           | yes        | yes         |
| f06           | yes        | yes         |
| f07           | yes        | yes         |
| f08           | yes        | yes         |
| f09           | yes        | yes         |
| f10           | yes        | yes         |
| f11           | yes        | yes         |
| f12           | no         | yes         |
| f13           | yes        | yes         |
| f14           | yes        | yes         |
| f15           | yes        | yes         |
| f16           | no         | yes         |
| f24           | nan        | yes         |
| f26           | nan        | yes         |
| f28           | nan        | yes         |
| f29           | nan        | yes         |
| f32           | no         | yes         |
| q06           | yes        | yes         |
| q28           | no         | yes         |
| q29           | yes        | yes         |
| q30           | yes        | yes         |