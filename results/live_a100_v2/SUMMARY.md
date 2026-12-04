# FinSight live run

Releases answered: 512; scored against the companies' later XBRL figures: 442; can't be scored: 0; still waiting for a 10-Q: 70. Valid JSON: 99%.

| Companies | Answered | Scored | All four right | period_end | revenue | net_income | eps_diluted | All four right, figures in text |
|---|---|---|---|---|---|---|---|---|
| Not in training | 466 | 398 | 58% | 97% | 73% | 69% | 89% | 91% (n=244) |
| In training (earlier releases) | 46 | 44 | 91% | 100% | 100% | 91% | 98% | 100% (n=36) |

Model time per release: p50 0.96 s, p95 1.04 s.

Companies that file no total revenue (most banks): 44 scored; revenue correctly left null in 100%, made up in 0; all four right 80%.

Wrong fields by cause (figures in text): other 9, prior_year_quarter 8, year_to_date 6, missing 5, wrong_period 3, scale 3.
