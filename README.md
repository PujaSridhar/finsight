# FinSight: earnings releases to structured data with a fine-tuned 7B model

When a company reports a quarter, its press release hits SEC EDGAR and every desk that trades on earnings races
to pull out the same few numbers. FinSight fine-tunes Mistral-7B-Instruct with QLoRA on a free T4 to read a
release and return them as JSON:

```json
{"period_end": "2024-09-28", "revenue": 94930000000, "net_income": 14736000000, "eps_diluted": 0.97}
```

> **Speed:** about 1 s per release (p50 1.00 s, p95 1.05 s) served with vLLM on one A100, one request at a time,
> at 94% fully right. The same adapter took 4.1 s in 4-bit `transformers` on the A100 and about 30 s on a free T4.

The question this project answers with measurements, not claims: **is a fine-tuned small model worth it compared
with prompting a base model, adding retrieval, or calling a large hosted model**, on accuracy, cost per release
and latency? The labels needed to train and test it are free: weeks after each release, the company files the
same figures in machine-readable XBRL, which the SEC publishes.

[Design doc](docs/DESIGN.md) · [Production path](docs/PRODUCTION.md) · [Live run](docs/LIVE.md)

| Step | Notebook | Runtime |
|---|---|---|
| 1. Build the dataset from SEC EDGAR | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PujaSridhar/finsight/blob/main/notebooks/01_build_dataset.ipynb) | CPU, 30–60 min |
| 2. QLoRA fine-tuning | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PujaSridhar/finsight/blob/main/notebooks/02_train_qlora.ipynb) | T4, ~3–4 h |
| 3. Compare: base, RAG, fine-tuned, hosted | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PujaSridhar/finsight/blob/main/notebooks/03_compare.ipynb) | T4, ~1 h per system |
| 4. Demo | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PujaSridhar/finsight/blob/main/notebooks/04_demo.ipynb) | T4 |
| 5. Serve with vLLM | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PujaSridhar/finsight/blob/main/notebooks/05_serve.ipynb) | T4 |
| 6. Live session: answer new releases as they are filed | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PujaSridhar/finsight/blob/main/notebooks/06_live.ipynb) | T4, a few hours |

## Results

Held-out earnings releases from companies never seen in training, the same instruction for every system,
100 test releases. Revenue and net income count as right within 0.5%, EPS within half a cent, period end exactly.

| System | GPU | All 4 fields right | Revenue | Net income | Diluted EPS | Period | Prompt tokens | p50 latency | p95 latency |
|---|---|---|---|---|---|---|---|---|---|
| Base Mistral-7B-Instruct | T4 | 12% | 18% | 13% | 88% | 90% | 2,752 | 29.0 s | 33.2 s |
| **FinSight (QLoRA, T4 run)** | T4 | **89%** | **93%** | **90%** | **91%** | **100%** | 2,752 | 30.1 s | 34.1 s |
| Base Mistral-7B-Instruct | A100 | 14% | 20% | 15% | 88% | 91% | 2,752 | 1.85 s | 2.23 s |
| Base + 2 retrieved examples (RAG) | A100 | 68% | 88% | 74% | 96% | 99% | 8,277 | 2.42 s | 2.66 s |
| **FinSight (QLoRA, A100 run)** | A100 | **94%** | **100%** | **94%** | **97%** | **100%** | 2,752 | 4.09 s\* | 4.85 s\* |
| **FinSight, A100 run, served with vLLM** | A100 | **94%**† | **100%** | **94%** | **96%** | **100%** | same | **1.00 s** | **1.05 s** |
| **FinSight v2 (adds banks, A100 run)** | A100 | **97%** | **99%** | **97%** | **99%** | **100%** | ‡ | ‡ | ‡ |
| Large hosted model (Claude) | | _not yet run_ | | | | | | | |

Fine-tuning took the share of releases with every field right from 12% to 89% on a free T4, and the longer A100
run took it to 94%. Retrieval is the strong alternative: showing the base model the two most similar training
releases with their answers took it from 14% to 68%, but it triples the prompt and still misses about one release
in three. With 100 test releases, each figure carries roughly ±5 points of sampling error, so those gaps are far
larger than the noise; the step from 89% to 94% between the two training runs is within it, and so is base at 12%
on the T4 against 14% on the A100.

Latencies only compare within a GPU, one release at a time.

\* In 4-bit `transformers` the adapter runs unmerged on top of the quantized weights, which is why this row is
slower than base on the same GPU; it is a test harness, not how the model is served. The vLLM row is the serving
path ([scripts/serve_vllm.sh](scripts/serve_vllm.sh): FP8 weights plus the LoRA adapter), at about 1 s per release.

† vLLM row: the eval gate's 50 fixed test releases, so ±7 points; 100% of its answers were valid JSON.

‡ v2 was timed and its tokens counted together with its bank test releases, so those figures aren't comparable
with the rows above (about 2,760 tokens in per release); served with vLLM in the live run it took the same 0.96 s per release as the first model.
v2 is described [below](#v2-banks-and-answering-null).

**Why the wrong answers are wrong.** The comparison labels every wrong field by the trap it fell into:

| | Wrong fields (of 400) | Main cause |
|---|---|---|
| Base (T4) | 191 | Units: 138 answers had the right figure at the wrong scale (for example millions read as dollars); then 30 other, 12 wrong sign, 10 wrong period, 1 likely non-GAAP |
| RAG (A100) | 43 | Other: 30 wrong numbers that match none of the known traps; then 10 year-to-date, 1 likely non-GAAP, 1 wrong period, 1 wrong sign |
| FinSight (T4 run) | 26 | Year-to-date: 22 answers took the year-to-date total instead of the quarter; then 2 year-ago quarter, 1 units, 1 other |
| FinSight (A100 run) | 9 | Year-to-date: 6; then 2 year-ago quarter, 1 other |
| FinSight v2 (A100) | 5 | 2 year-to-date, 2 year-ago quarter, 1 other |

The base model mostly knows *which* number to read but not its scale. Two worked examples in the prompt fix the
scale (no RAG answer was off by a unit), but not the harder reading mistakes. The fine-tuned model has learned the scale
and the format, and its remaining mistake is a specific one: picking the year-to-date column in releases that print
both. Three passes over the data on the A100 cut those from 22 to 6, and they remain the target for the next round
of training data.

**How it was run.** The T4 rows ran on a Kaggle T4 with the model loaded in 4-bit through Hugging Face
`transformers`, one release at a time, about 65 tokens out per release. The A100 rows ran the same way on one A100
on the Rutgers CS Slurm cluster: the fine-tuned row at the end of its training job, base and RAG with
`python scripts/rutgers.py submit compare` ([results/compare_a100/COMPARISON.md](results/compare_a100/COMPARISON.md)).
The vLLM row is the served model from `submit serve-eval`. Cost per 1K releases is left out because
no GPU price was set for the run.

**T4 training run.** One pass over the 799 training releases that fit in 3,072 tokens (50 optimizer steps,
2 h 26 min on a T4); 185 longer releases were left out. Final validation loss 0.0058 on 68 validation releases.

### A100 run

Config: [`configs/earnings_a100.yaml`](configs/earnings_a100.yaml), on one A100 on the Rutgers CS Slurm cluster
([docs/RUTGERS.md](docs/RUTGERS.md)). Same data, prompt and LoRA shape as the T4 run; what changed is 3 passes
instead of 1, releases up to 4,096 tokens instead of 3,072, and the checkpoint with the lowest validation loss kept.

- Training: all 984 training releases (none too long at 4,096 tokens, against 799 on the T4), 186 optimizer steps,
  87 min on the A100.
- Validation loss: 0.0055 for the kept checkpoint, step 100 of 186 (the last evaluation, near the end of the third
  pass, was 0.0058). That is on all 102 validation releases, longer ones included, so it isn't directly
  comparable with the T4's 0.0058.
- Test, all 4 fields right: 94% (T4 run: 89%).
- Year-to-date errors: 6 (T4 run: 22).
- Speed with `transformers` in 4-bit on the A100, one release at a time: 4.1 s p50, 4.9 s p95.
- Served with vLLM on the A100 (FP8 weights plus the LoRA adapter, [scripts/serve_vllm.sh](scripts/serve_vllm.sh)),
  50 fixed test releases: 94% fully right and 100% valid JSON; period end 100%, revenue 100%, net income 94%,
  diluted EPS 96%. The 3 releases it missed had 5 wrong fields between them: 2 year-to-date, 2 year-ago quarter, 1 other.
  The same score as `transformers` in 4-bit, so FP8 serving costs no accuracy on this sample (±7 points at n=50).
- Serving speed with vLLM on the A100, one release at a time over the same 50 releases: 1.00 s p50, 1.05 s p95,
  0.99 s mean ([results/latency_vllm_a100.json](results/latency_vllm_a100.json)). That is about 4 times faster than
  4-bit `transformers` on the same GPU.

![Training and validation loss, A100 run](results/loss_curve_earnings_a100.png)

### v2: banks, and answering null

The first live run showed a gap the test set couldn't: the model never saw a release without a total revenue
line, so on banks it made one up (see [the live section](#first-run-every-earnings-release-filed-on-28-and-29-october-2026)).
v2 fixes it in the data. Config: [`configs/earnings_v2_a100.yaml`](configs/earnings_v2_a100.yaml); dataset build:
`python scripts/rutgers.py build-null` ([docs/RUTGERS.md](docs/RUTGERS.md)).

- Data: the 984 training releases plus 588 releases from 129 financial companies that report no total revenue
  (banks, mostly), labeled `revenue: null` with net income and EPS as usual, filed by 30 September 2026 so the live
  days stay out. Split by company like the rest: 25 such releases from 5 companies go to validation and 97 from
  21 other companies form a separate bank test set. The instruction no longer contains an example number.
- Training: 1,572 releases, 3 passes, 297 optimizer steps, 145 min on the A100; validation loss 0.0049 for the
  kept checkpoint ([loss curve](results/loss_curve_earnings_v2.png)).

| Test set (companies never seen in training) | First model (A100 run) | v2 |
|---|---|---|
| Original 100 test releases, all 4 right | 94% | **97%** |
| 97 bank releases, all 4 right | 0% | **95%** |
| 97 bank releases, revenue correctly null | 0 of 97 | **97 of 97** |

On the bank releases the first model gave a revenue every time. With the example number gone from the
instruction it no longer wrote 1234, but it picked some other figure instead, so removing the example alone
doesn't fix it; training on correct `null` answers does. (The first model was given v2's instruction here,
which it wasn't trained on; on the original 100 releases it is shown with its own.) v2's 5 misses on the bank set
are all net income. On the original test set v2 is no worse, and the 3-point gain is within the ±5-point noise.
Files: [results/compare_v2](results/compare_v2/COMPARISON.md), and the first model on the bank set in
[results/compare_a100](results/compare_a100/COMPARISON.md).

### Still to run

- **Hosted model.** Optional; needs an `ANTHROPIC_API_KEY`.

![Training and validation loss, T4 run](results/loss_curve_earnings.png)

## Live: answering releases as they are filed

The test set is the past. The live run watches SEC EDGAR for new earnings releases, answers each one within
seconds to minutes of filing, and writes the answer down with its timestamp. Weeks later, when the company files
the same quarter in its 10-Q, every answer is scored automatically against the official figures, and a public
page shows accuracy over time and latency. The answer is always logged before the answer key exists, so the
numbers can't be tuned after the fact. The log is plain JSON lines on the `live-data` branch.

Run it free on busy earnings days in Colab (notebook 6), or around the clock with the scheduled GitHub job and a
pay-per-second GPU endpoint; [docs/LIVE.md](docs/LIVE.md) has both, with what each costs.

### First run: every earnings release filed on 28 and 29 October 2026

On the Rutgers A100, the model answered every earnings 8-K filed on those two days: 516 releases, none of them
in the dataset, about 1 s each (p50 0.96 s, p95 1.04 s, vLLM). The answers were logged first and scored later
against the figures each company filed in its 10-Q. Full log: [results/live_a100](results/live_a100/)
([summary](results/live_a100/SUMMARY.md)).

The numbers below were scored on 3 December. The linked summary was scored again on 4 December, with more
10-Qs filed and v2's training companies counted as "in training"; that rescoring is the before column further down.

| Companies | Scored | All 4 fields right | All 4 right, where the filed figures appear in the release |
|---|---|---|---|
| Never seen in training | 386 | 59% | **90%** (n=240) |
| Earlier releases were in training | 13 | 85% | 91% (n=11) |

The last column is the like-for-like number: the test set keeps only releases whose filed figures appear in the
text, and there the model held up on releases it had never seen (90%, about ±4 points, against 94% on the test
set). For the other 148 releases the 10-Q figure is not printed in the release (a bank's "revenue", an insurer's
total, a figure restated between release and 10-Q), so a miss there is as often the answer key as the model.
Another 113 releases are still waiting for their 10-Q and 4 had no release document.

Among the like-for-like misses the main trap moved: 23 wrong fields took the year-ago quarter, against 2 on the
test set, then 11 other, 9 scale, 3 year-to-date and 2 wrong period.

**A failure the test set could not show.** 22 of the 516 answers (4%) contain 1234, the example number in the
instruction, mostly as a revenue of 1,234,000,000. Nearly all are banks, insurers, REITs and utilities, whose
releases have no single total-revenue line. The dataset keeps a release only if all four figures can be labeled,
so the model never saw a correct `null` during training; when a figure is missing it copies the example
instead. None of these 22 is in the like-for-like column, so they don't flatter or hurt it. The fix is in the
data, not the prompt: add releases with a field that is legitimately absent, labeled `null`, and take the
example number out of the instruction.

**The fix, measured on the same two days.** v2 (above) answered the same 516 releases again
([log](results/live_a100_v2/), [summary](results/live_a100_v2/SUMMARY.md)). By then more 10-Qs had been filed, so
both models are scored on the same 442 releases:

| | First model | v2 |
|---|---|---|
| Answers containing the placeholder 1234 | 22 | **0** |
| Bank releases (no total revenue, 43 scored): revenue left null | 0 of 43 | **43 of 43** |
| Same bank releases, all 4 right | 0% | **79%** |
| New companies, filed figures in the release (n=244), all 4 right | 88% | **91%** |
| Valid JSON | 511 of 512 | 508 of 512 |
| Model time per release (vLLM, A100) | 0.96 s | 0.96 s |

The 88% is lower than the 90% above because more of the first model's answers could be scored by then. Some of
the 43 bank releases come from companies whose earlier releases were in v2's training data, so the clean measure
on unseen banks is the 95% on the held-out bank set. v2 also learned a new habit: on 42 other scored releases
whose 10-Q does report a revenue, it answered `null`. In 37 of them that figure is not printed in the text the
model reads, and the first model got only 4 of the 42 right (13 were 1234), so an honest `null` replaced a wrong
number. In 5 the figure is in the text and v2 should have found it; those are its new errors.

## What's interesting about it

- **Free, verified labels.** Each release is labeled with the figures the company later filed in XBRL (the first
  filing, not a later restatement), and kept only if those exact figures appear in the text the model reads.
  `data/earnings/stats.json` counts every release dropped and why.
- **A test that matches the real traps.** Releases print the year-ago quarter and year-to-date next to the
  current quarter and lead with adjusted EPS; the labels include those distractor values, so the evaluation can
  say which trap a model fell into.
- **No leakage.** Train, validation and test are split by company, and the build asserts it.
- **Honest baselines.** Retrieval-augmented prompting is the strongest no-training alternative, and a large hosted
  model is the strongest alternative overall. If fine-tuning doesn't beat the first on accuracy and the second on
  cost and speed, the table will show it.
- **Live, self-scoring evaluation.** New releases are answered as they are filed and scored weeks later against
  the company's own XBRL, so accuracy keeps being measured on data the model has never seen.
- **A production path.** vLLM serving (FP8 weights plus the LoRA adapter) behind a small API with request logging,
  a CI eval gate on every change, and a monitoring and retraining plan that uses later 10-Qs as delayed labels.
- **Runs on free hardware.** 4-bit QLoRA on a 16 GB T4, resumable training and evaluation, and a laptop is enough
  for the data build and every test.

## How it works

```mermaid
flowchart LR
    A[SEC EDGAR 8-K<br/>Item 2.02, Ex. 99.1] --> B[Release text<br/>head + income statement]
    X[XBRL companyfacts<br/>later 10-Q / 10-K] --> L[Label + year-ago<br/>and YTD distractors]
    B --> V{Figures appear<br/>in the text?}
    L --> V
    V -->|yes| D[train / val / test<br/>by company]
    D --> T[QLoRA SFT<br/>Mistral-7B-Instruct]
    T --> C[compare.py<br/>base · RAG · fine-tuned · hosted]
    T --> S[vLLM + FastAPI<br/>/v1/extract]
```

**Data.** `python -m finsight.earnings` takes the first 150 companies in the SEC's ticker file, finds their
earnings 8-Ks since 2019, downloads Exhibit 99.1, and cuts each release to the opening 2,000 characters plus the
income statement, 6,000 characters in all (about 2,650 tokens; release text averages 2.3 characters per token). It needs `SEC_USER_AGENT` set to your name and email, which the SEC
requires of every client. Banks and insurers mostly drop out (no standard revenue tag), and fourth quarters are
underrepresented (their quarterly figures are usually not tagged in the 10-K).

**Training.** `configs/earnings_t4.yaml`: 4-bit NF4 with double quantization, LoRA r=16 / alpha=32 on all seven
projection matrices, loss on the JSON answer only, lr 2e-4 cosine, effective batch 16, max length 3,072 (longer
examples dropped, never truncated), checkpoints every 10 steps. An optional warm-up stage on 18K verified
FinQA / TAT-QA questions (`configs/qlora_t4.yaml`, then `init_adapter`) is kept as an ablation; see the design doc.

**Comparison.** `python -m finsight.compare --system {base,rag,finetuned,hosted}` writes per-release predictions
with latency and token counts, and `--report` builds the table above. The hosted model reads
`ANTHROPIC_API_KEY` from the environment and is optional.

## Run it yourself

```bash
git clone https://github.com/PujaSridhar/finsight && cd finsight
export SEC_USER_AGENT="Your Name your.email@example.com"

# CPU / laptop: data and tests
pip install -r requirements-dev.txt
python -m finsight.earnings --companies 5 --out data/earnings_check     # 2-minute check
python -m finsight.earnings                                             # full build
python -m pytest -q

# GPU (T4 or better)
pip install -r requirements.txt
huggingface-cli login       # Mistral-7B-Instruct-v0.3 is gated: accept its terms on Hugging Face first
python -m finsight.train --config configs/earnings_smoke.yaml           # 10-minute check
python -m finsight.train --config configs/earnings_t4.yaml              # add --resume after a disconnect
python -m finsight.compare --system base
python -m finsight.compare --system rag
python -m finsight.compare --system finetuned --adapter outputs/finsight-earnings/final
ANTHROPIC_API_KEY=... python -m finsight.compare --system hosted        # optional
python -m finsight.compare --report --gpu-hourly-usd <your GPU price>
python app.py --adapter outputs/finsight-earnings/final --compare --share

# Longer run on a Slurm cluster with an A100 (Rutgers CS steps, driven from a laptop): docs/RUTGERS.md
python scripts/rutgers.py --help

# Serving (fresh environment)
pip install -r requirements-serve.txt
bash scripts/serve_vllm.sh outputs/finsight-earnings/final
python -m finsight.serve --backend vllm

# Live (CPU; the model runs at an endpoint like the one above)
pip install -r requirements-live.txt
python -m finsight.live poll --model-url http://localhost:8000 --loop --interval 60
python -m finsight.live score && python -m finsight.dashboard
```

## Repository layout

```
finsight/
  edgar.py       SEC EDGAR client, HTML to text, release excerpt
  earnings.py    the task: schema, prompt, XBRL labels, verification, scoring, dataset build
  tasks.py       one interface over the earnings task and the QA warm-up task
  train.py       QLoRA fine-tuning with loss on the answer only
  inference.py   batched generation with token counts and timing
  retrieval.py   BM25 few-shot retrieval for the RAG baseline
  compare.py     base vs RAG vs fine-tuned vs hosted: accuracy, cost, latency
  serve.py       FastAPI service in front of vLLM (or an in-process model)
  ci_eval.py     CI eval gate: re-score saved results, smoke-eval a served model
  monitor.py     daily summary of the request log
  live.py        live watcher: poll EDGAR, answer new releases, score them once the 10-Q is filed
  dashboard.py   the public live page, built from the live log
  data.py, prompts.py, metrics.py, evaluate.py, judge.py
                 optional FinQA / TAT-QA warm-up stage and its evaluation
app.py           Gradio demo: release URL or text in, JSON and timing out
configs/         training configs, prices for cost per release, eval-gate thresholds
scripts/         vLLM launch script, scheduled live job, Rutgers Slurm helper (rutgers.py)
slurm/           Slurm jobs for a longer A100 training run and a vLLM eval (docs/RUTGERS.md)
notebooks/       Colab notebooks for each step (00 is the original v1 data notebook)
docs/            design doc, production path, live run, Rutgers cluster steps
tests/           unit tests; models are replaced by stand-ins, so they run on a laptop
```

## Limitations

- A research prototype, not a trading system: no market-data integration, and nothing it outputs is advice.
- Four fields. Adjusted EPS and guidance are what traders watch most, but XBRL doesn't label them; that is the
  next step in the design doc.
- Coverage leans to large US companies and to the first three quarters of the fiscal year. Banks and similar
  companies with no total revenue line are in v2's data with revenue `null`; insurers and others whose 10-Q revenue
  isn't printed in the release still can't be labeled.
- A few hundred test releases give a few points of sampling error; compare systems on the same releases.
- The model reads a 6,000-character excerpt (opening plus income statement) because a free T4 trains on at most
  3,072 tokens. Releases whose figures appear only past that cut are dropped at build time
  (`data/earnings/stats.json` counts them) and could be missed at serving time; a larger GPU can read more.

## Data and credits

- [SEC EDGAR](https://www.sec.gov/edgar) filings and the [XBRL companyfacts API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces);
  downloaded at build time under the SEC's fair-access rules, not redistributed here.
- Warm-up data: [FinQA](https://github.com/czyssrs/FinQA) (MIT), [TAT-QA](https://github.com/NExTplusplus/TAT-QA)
  (CC BY 4.0), and [FinanceBench](https://github.com/patronus-ai/financebench) for evaluation only.
- [QLoRA](https://arxiv.org/abs/2305.14314); base model
  [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3); serving with
  [vLLM](https://github.com/vllm-project/vllm).
