# FinSight live run

Releases answered: 512; scored against the companies' later XBRL figures: 399; can't be scored: 0; still waiting for a 10-Q: 113. Valid JSON: 100%.

| Companies | Answered | Scored | All four right | period_end | revenue | net_income | eps_diluted | All four right, figures in text |
|---|---|---|---|---|---|---|---|---|
| Not in training | 498 | 386 | 59% | 98% | 75% | 67% | 87% | 90% (n=240) |
| In training (earlier releases) | 14 | 13 | 85% | 100% | 92% | 85% | 92% | 91% (n=11) |

Model time per release: p50 0.96 s, p95 1.04 s.

Wrong fields by cause (figures in text): prior_year_quarter 23, other 11, scale 9, year_to_date 3, wrong_period 2.
