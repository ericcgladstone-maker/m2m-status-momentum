# C2 analysis validation (r4, 2026-12-11)

23 of 23 checks pass. Synthetic data, full pipeline from JSONL logs.

| Check | Result | Detail |
|---|---|---|
| degenerate Up: every A cell is exactly +.5 with a zero-width interval | pass |  |
| degenerate Up: interaction, record, decision, displacement contrasts exactly 0 | pass |  |
| degenerate Up: B and D share Up exactly 1 | pass |  |
| forecast: gap exactly 10 points and Up forecast exactly level + 5 in every cell | pass |  |
| trade-off with a deterministic rule: separation flagged, no crash | pass |  |
| ignored records: transport_failed and model_mismatch records do not enter the table | pass |  |
| first position only: every A cell exactly 0 (orders balanced within core) | pass |  |
| first position only: every core is split by order | pass |  |
| first position only: position-1 share is 1 in every arm | pass |  |
| first position only: calibration first-position share is 1 | pass |  |
| independent recomputation: A cell point estimate matches a plain-Python core-mean calculation | pass | 0.0295 |
| known behavior: every cell estimate within 3.5 SE of the realized-core truth | pass | max |z| = 1.01 |
| known behavior: interaction estimate within 3.5 SE of its truth | pass | est -0.073, truth -0.041, se 0.038 |
| known behavior: position bias produces split cores | pass |  |
| known behavior: B share Up near .5 (synthetic rate), shares sum to 1 | pass |  |
| known behavior: wording spread recovered in direction (W3 above W1) | pass | spread 0.068 |
| bootstrap: 95% interval covers the truth in at least 88% of 60 synthetic datasets | pass | 59/60 |
| missing: counts of missing and re-ask recoveries match the synthetic log | pass |  |
| missing: worst-case bounds bracket the complete-case estimate | pass |  |
| missing: unrun requests reported as not_run, failures keep their parser status | pass |  |
| empty cell: estimate is missing, other cells unaffected, no crash | pass |  |
| conditional logit: recovers known coefficients within 3.5 SE (28,800 synthetic choice sets) | pass | 0.120 0.493 0.200 -0.108 -0.203 |
| conditional logit: exchange rate 2*beta_D/beta_L recovered | pass | 8.24 vs 8.33 |
