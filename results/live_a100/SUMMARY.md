# FinSight live run

Releases answered: 512; scored against the companies' later XBRL figures: 442; can't be scored: 0; still waiting for a 10-Q: 70. Valid JSON: 100%.

| Companies | Answered | Scored | All four right | period_end | revenue | net_income | eps_diluted | All four right, figures in text |
|---|---|---|---|---|---|---|---|---|
| Not in training | 466 | 398 | 57% | 98% | 73% | 66% | 86% | 88% (n=244) |
| In training (earlier releases) | 46 | 44 | 25% | 100% | 27% | 75% | 86% | 28% (n=36) |

Model time per release: p50 0.96 s, p95 1.04 s.

Companies that file no total revenue (most banks): 43 scored; revenue correctly left null in 0%, made up in 43; all four right 0%.

Wrong fields by cause (figures in text): should_be_null 29, prior_year_quarter 25, other 12, scale 11, year_to_date 6, likely_non_gaap 2, wrong_period 2.
