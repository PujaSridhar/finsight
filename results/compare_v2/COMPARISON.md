# FinSight comparison (earnings)

Same held-out inputs and instruction for every system; greedy decoding for the local models. Accuracy is the share of releases with every field right (field columns: share right per field). Local latency is one request at a time; local cost is GPU price times GPU seconds, hosted cost is the provider's token price.

| System | earnings accuracy | earnings_null accuracy | period_end | revenue | net_income | eps_diluted | Cost per 1K | p50 latency | p95 latency | Tokens in / out |
|---|---|---|---|---|---|---|---|---|---|---|
| finetuned (mistralai/Mistral-7B-Instruct-v0.3 + FinSight adapter) | 97.0% (n=100) | 94.8% (n=97) | 100.0% | 99.0% | 97.0% | 99.0% | n/a | 3.58 s | 4.02 s | 2760 / 59 |

**Where the errors come from** (count of wrong fields by cause)

| System | Errors |
|---|---|
| finetuned | prior_year_quarter 2, year_to_date 2, other 1 |

GPU price used for local cost: not set. With 100 test releases, accuracy carries roughly ±5 points of sampling error.
