## Results

| Configuration   | Overall correct   | DAX runs    | DAX correct   | Correct refusals   |   Fixed by retry |   Avg prompt tokens |   Avg latency (s) |
|:----------------|:------------------|:------------|:--------------|:-------------------|-----------------:|--------------------:|------------------:|
| baseline        | 77% (23/30)       | 81% (21/26) | 77% (20/26)   | 75% (3/4)          |                0 |                1952 |             12.88 |
| library         | 87% (26/30)       | 85% (22/26) | 85% (22/26)   | 100% (4/4)         |                0 |                2635 |              8.99 |
| nlp             | 87% (26/30)       | 92% (24/26) | 88% (23/26)   | 75% (3/4)          |                0 |                1267 |              5    |
| nlp_retry       | 90% (27/30)       | 92% (24/26) | 92% (24/26)   | 75% (3/4)          |                1 |                1531 |              5.86 |

## Correct by level

| level   | baseline   | library   | nlp   | nlp_retry   |
|:--------|:-----------|:----------|:------|:------------|
| medium  | 80%        | 90%       | 90%   | 100%        |
| simple  | 70%        | 90%       | 100%  | 100%        |
| tricky  | 80%        | 80%       | 70%   | 70%         |

## Correct by question

| question_id   | baseline   | library   | nlp   | nlp_retry   |
|:--------------|:-----------|:----------|:------|:------------|
| q01           | yes        | yes       | yes   | yes         |
| q02           | yes        | no        | yes   | yes         |
| q03           | yes        | yes       | yes   | yes         |
| q04           | yes        | yes       | yes   | yes         |
| q05           | yes        | yes       | yes   | yes         |
| q06           | no         | yes       | no    | no          |
| q07           | yes        | yes       | yes   | yes         |
| q08           | yes        | yes       | yes   | yes         |
| q09           | yes        | yes       | yes   | yes         |
| q10           | no         | yes       | yes   | yes         |
| q11           | yes        | yes       | yes   | yes         |
| q12           | no         | yes       | yes   | yes         |
| q13           | no         | yes       | yes   | yes         |
| q14           | no         | yes       | yes   | yes         |
| q15           | yes        | yes       | yes   | yes         |
| q16           | yes        | no        | yes   | yes         |
| q17           | no         | yes       | no    | yes         |
| q18           | yes        | yes       | yes   | yes         |
| q19           | yes        | yes       | yes   | yes         |
| q20           | yes        | yes       | yes   | yes         |
| q21           | yes        | yes       | yes   | yes         |
| q22           | yes        | yes       | yes   | yes         |
| q23           | yes        | yes       | yes   | yes         |
| q24           | yes        | no        | yes   | yes         |
| q25           | yes        | yes       | yes   | yes         |
| q26           | yes        | yes       | no    | no          |
| q27           | no         | no        | no    | no          |
| q28           | yes        | yes       | yes   | yes         |
| q29           | yes        | yes       | yes   | yes         |
| q30           | yes        | yes       | yes   | yes         |