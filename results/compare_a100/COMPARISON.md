# FinSight comparison (earnings)

Same held-out inputs and instruction for every system; greedy decoding for the local models. Accuracy is the share of releases with every field right (field columns: share right per field). Local latency is one request at a time; local cost is GPU price times GPU seconds, hosted cost is the provider's token price.

| System | earnings accuracy | earnings_null accuracy | period_end | revenue | net_income | eps_diluted | Cost per 1K | p50 latency | p95 latency | Tokens in / out |
|---|---|---|---|---|---|---|---|---|---|---|
| base (mistralai/Mistral-7B-Instruct-v0.3) | 14.0% (n=100) | – | 91.0% | 20.0% | 15.0% | 88.0% | n/a | 1.85 s | 2.23 s | 2752 / 66 |
| rag (mistralai/Mistral-7B-Instruct-v0.3) | 68.0% (n=100) | – | 99.0% | 88.0% | 74.0% | 96.0% | n/a | 2.42 s | 2.66 s | 8277 / 65 |
| finetuned (mistralai/Mistral-7B-Instruct-v0.3 + FinSight adapter) | 94.0% (n=100) | 0.0% (n=97) | 100.0% | 100.0% | 94.0% | 97.0% | n/a | 3.88 s | 4.75 s | 2757 / 63 |

**Where the errors come from** (count of wrong fields by cause)

| System | Errors |
|---|---|
| base | scale 134, other 30, sign 12, wrong_period 9, likely_non_gaap 1 |
| rag | other 30, year_to_date 10, likely_non_gaap 1, wrong_period 1, sign 1 |
| finetuned | year_to_date 6, prior_year_quarter 2, other 1 |

GPU price used for local cost: not set. With 100 test releases, accuracy carries roughly ±5 points of sampling error.
