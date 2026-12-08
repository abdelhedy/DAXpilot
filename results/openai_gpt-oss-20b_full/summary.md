## Results

| Configuration   | Overall correct   | DAX runs    | DAX correct   | Correct refusals   |   Fixed by retry |   Avg prompt tokens |   Avg latency (s) |
|:----------------|:------------------|:------------|:--------------|:-------------------|-----------------:|--------------------:|------------------:|
| baseline        | 78% (54/69)       | 89% (56/63) | 78% (49/63)   | 83% (5/6)          |                0 |                4543 |             23.24 |
| nlp_retry       | 93% (64/69)       | 97% (61/63) | 92% (58/63)   | 100% (6/6)         |                7 |                1432 |              5.18 |

## Correct by level

| level   | baseline   | nlp_retry   |
|:--------|:-----------|:------------|
| medium  | 91%        | 83%         |
| simple  | 82%        | 100%        |
| tricky  | 62%        | 96%         |

## Correct by question

| question_id   | baseline   | nlp_retry   |
|:--------------|:-----------|:------------|
| f01           | yes        | yes         |
| f02           | yes        | yes         |
| f03           | yes        | no          |
| f04           | yes        | yes         |
| f05           | yes        | yes         |
| f06           | yes        | yes         |
| f07           | yes        | yes         |
| f08           | yes        | yes         |
| f09           | yes        | yes         |
| f10           | yes        | yes         |
| f11           | yes        | yes         |
| f12           | no         | yes         |
| f13           | yes        | no          |
| f14           | yes        | yes         |
| f15           | yes        | yes         |
| f16           | no         | yes         |
| f17           | yes        | yes         |
| f18           | yes        | yes         |
| f19           | yes        | yes         |
| f20           | yes        | yes         |
| f21           | yes        | yes         |
| f22           | yes        | yes         |
| f23           | yes        | yes         |
| f24           | yes        | yes         |
| f25           | no         | yes         |
| f26           | yes        | yes         |
| f27           | yes        | yes         |
| f28           | no         | yes         |
| f29           | yes        | yes         |
| f30           | no         | yes         |
| f31           | yes        | yes         |
| f32           | no         | yes         |
| f33           | yes        | yes         |
| f34           | yes        | yes         |
| f35           | yes        | yes         |
| f36           | yes        | yes         |
| f37           | yes        | yes         |
| f38           | yes        | yes         |
| f39           | yes        | yes         |
| q01           | no         | yes         |
| q02           | yes        | yes         |
| q03           | yes        | yes         |
| q04           | yes        | no          |
| q05           | yes        | yes         |
| q06           | yes        | yes         |
| q07           | yes        | yes         |
| q08           | no         | yes         |
| q09           | no         | yes         |
| q10           | yes        | yes         |
| q11           | no         | yes         |
| q12           | yes        | yes         |
| q13           | yes        | yes         |
| q14           | yes        | yes         |
| q15           | no         | yes         |
| q16           | yes        | no          |
| q17           | yes        | yes         |
| q18           | yes        | yes         |
| q19           | yes        | yes         |
| q20           | yes        | yes         |
| q21           | no         | yes         |
| q22           | yes        | yes         |
| q23           | yes        | yes         |
| q24           | yes        | yes         |
| q25           | yes        | yes         |
| q26           | no         | no          |
| q27           | yes        | yes         |
| q28           | no         | yes         |
| q29           | yes        | yes         |
| q30           | no         | yes         |