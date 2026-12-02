# FinSight comparison (earnings)

Same held-out inputs and instruction for every system; greedy decoding for the local models. Accuracy is the share of releases with every field right (field columns: share right per field). Local latency is one request at a time; local cost is GPU price times GPU seconds, hosted cost is the provider's token price.

| System | earnings accuracy | period_end | revenue | net_income | eps_diluted | Cost per 1K | p50 latency | p95 latency | Tokens in / out |
|---|---|---|---|---|---|---|---|---|---|
| finetuned (mistralai/Mistral-7B-Instruct-v0.3 + FinSight adapter) | 94.0% (n=100) | 100.0% | 100.0% | 94.0% | 97.0% | n/a | 4.09 s | 4.85 s | 2752 / 65 |

**Where the errors come from** (count of wrong fields by cause)

| System | Errors |
|---|---|
| finetuned | year_to_date 6, prior_year_quarter 2, other 1 |

GPU price used for local cost: not set. With 100 test releases, accuracy carries roughly ±5 points of sampling error.
