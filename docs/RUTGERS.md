# Training FinSight on the Rutgers CS GPU cluster

The first FinSight adapter was trained on a free 16 GB T4: one pass over the 799 training releases that fit in
3,072 tokens (50 optimizer steps, 2 h 26 min). The 185 longer releases were left out. The cluster's A100s (40 GB)
allow a longer run, set in [`configs/earnings_a100.yaml`](../configs/earnings_a100.yaml):

| | T4 run (`earnings_t4.yaml`) | A100 run (`earnings_a100.yaml`) |
|---|---|---|
| Releases that fit | 799 of 984 (up to 3,072 tokens) | most of the 984 (up to 4,096 tokens) |
| Passes over the data | 1 | 3 |
| Validation | at the end, 68 releases | every 20 steps, whole split |
| Kept as `final/` | last step | the checkpoint with the lowest validation loss |
| Precision | fp16 | bf16 |

The data, prompt, LoRA shape, learning rate and effective batch (16 releases per step) are the same, so the
two adapters compare directly. The A100 validation set includes the longer releases, so its validation loss is not
directly comparable with the T4's 0.0058; the 100-release test run at the end of the job is the fair comparison.

## What's in the repo

- `slurm/env.sh`: where everything lives on the cluster. `FINSIGHT_ROOT` (default `/common/users/$USER/finsight`)
  is the one setting to change if you need more space. `/tmp` is capped at 3 GB there, so temp files go under it too.
- `slurm/setup.sh`: run on a login node: `env` (training venv), `download` (Mistral-7B into the cache),
  `serve-env` (vLLM venv), `check`.
- `slurm/train_a100.sbatch`: training on one GPU, then the fine-tuned model on the 100 test releases
  (`results/compare_a100/`). Resubmitting resumes from the latest checkpoint.
- `slurm/serve_eval_a100.sbatch`: serves the adapter with vLLM, runs the eval gate on 50 releases and records the
  time per release.
- `scripts/rutgers.py`: does all of the above from your laptop over one SSH login.

Jobs run with `HF_HUB_OFFLINE=1` from the cache that `download` fills on the login node. They work the same whether
or not compute nodes have internet access.

## Before you start (once)

1. You can log in to an iLab machine: `ssh NETID@ilab1.cs.rutgers.edu`.
2. You have a Hugging Face read token, and your account has accepted the Mistral-7B-Instruct-v0.3 terms.
3. Put the dataset on your laptop. In Google Drive, open My Drive › finsight › data, right-click the `earnings`
   folder, choose Download, then unzip it, for example to `~/Downloads/earnings`. It must contain `train.jsonl`,
   `val.jsonl` and `test_earnings.jsonl`. Using this copy keeps the test set identical to the Kaggle comparison.
4. Clone the repo on your laptop and check out this branch (or `main` once it is merged).

## The commands, in order

Run these from the repo folder on your laptop. Step 2 is the only one that asks you for anything.

```bash
# 1. who you are on the cluster (and, for step 5, your Hugging Face token; it is never written to a file)
export RUTGERS_NETID=your_netid
export HF_TOKEN=hf_...

# 2. log in once: type your password and approve Duo. The connection stays open for 8 hours.
python scripts/rutgers.py connect

# 3. copy the code and the dataset up
python scripts/rutgers.py push --data ~/Downloads/earnings

# 4. build the Python environment on the login node (about 10 minutes)
python scripts/rutgers.py setup env

# 5. cache Mistral-7B on the cluster (about 15 GB)
python scripts/rutgers.py download

# 6. check everything is in place, and see the GPU type names
python scripts/rutgers.py check
python scripts/rutgers.py gpus

# 7. submit the training job (the GPU name is whatever `gpus` lists for the A100: a100, on rlab2, which has 4)
#    It prints the job number, e.g. 123456; use that number below in place of JOBID.
python scripts/rutgers.py submit train --gpu a100:1

# 8. follow it
python scripts/rutgers.py wait JOBID        # prints state changes, then the end of the log
python scripts/rutgers.py logs JOBID        # the last 60 lines at any time
python scripts/rutgers.py status            # all your jobs

# 9. bring the adapter, training summary, loss curve and test results back
python scripts/rutgers.py fetch
```

If no A100 is free, an RTX A6000 (48 GB) runs the same config: `--gpu a6000:1`. To stop a job:
`python scripts/rutgers.py cancel JOBID`. If the SSH connection expires, run step 2 again; nothing on the
cluster is lost.

After training, serve the new adapter with vLLM and run the eval gate. This is also what measures serving speed:
it times 50 test releases one at a time and writes `results/latency_vllm_a100.json` (p50 and p95 seconds per
release), which `fetch` brings back for the README's speed line.

```bash
python scripts/rutgers.py setup serve-env
python scripts/rutgers.py submit serve-eval --gpu a100:1
```

To fill the base and RAG rows of the comparison on the same GPU, run the two baselines on the 100 test releases
the fine-tuned run used. RAG puts the two most similar training releases and their answers into the prompt, about
three times the tokens, which is what ran out of memory on the 16 GB T4. Results land in `results/compare_a100/`
next to the fine-tuned run, and `COMPARISON.md` there is rebuilt with all three; `fetch` brings it back.

```bash
python scripts/rutgers.py submit compare --gpu a100:1             # base and RAG; --systems rag for RAG only
```

### The demo, privately (notebook 4)

The demo page runs on an A100 next to vLLM, and you open it on your laptop through the SSH connection you already
have. Nothing is published: only your laptop can see it. Pasting a release works anywhere; sec.gov URLs also need
`SEC_USER_AGENT` set on your Mac, which `submit` passes along on the connection's input, never on a command line.

```bash
python scripts/rutgers.py setup serve-env      # once (skip if serve-eval already ran)
python scripts/rutgers.py setup demo-env       # once: a small gradio environment, kept apart from vLLM
python scripts/rutgers.py submit demo          # prints the job number
python scripts/rutgers.py logs JOBID           # wait for "Demo is up" (vLLM takes a few minutes to load)
python scripts/rutgers.py tunnel JOBID         # then open http://localhost:7860
python scripts/rutgers.py tunnel JOBID --stop  # when you're done; `cancel JOBID` ends the job (2 hours by default)
```

### Real releases from EDGAR (notebook 6)

The GPU nodes have no internet, so the live run is split. `submit live` first finds every earnings 8-K filed on
the past days you give, from EDGAR's daily index, and caches the releases on the login node (a few minutes). Then
it queues an A100 job that serves the adapter and answers them, offline. When that job has finished, `score-live`
goes back to the login node and scores each answer against the figures the company later filed in its 10-Q, so
days a few weeks old give a score straight away. Companies whose earlier releases were in the training data are
reported apart, in `results/live_a100/SUMMARY.md`; the live page is in `results/live_a100/site/`. `fetch` brings
both back.

```bash
export SEC_USER_AGENT="Your Name your.email@example.com"   # the SEC asks every client for this
python scripts/rutgers.py submit live                                    # 2026-10-28 and 2026-10-29
python scripts/rutgers.py submit live --dates 2026-10-22,2026-10-23      # other past days
python scripts/rutgers.py wait JOBID                                     # until the answers are in
python scripts/rutgers.py score-live                                     # score them, build the page and summary
python scripts/rutgers.py fetch
```

Watching new filings as they come in needs the model and the internet on one machine, which the cluster's GPU
nodes don't give; notebook 6 does that on Colab.

### v2: banks, and answering null (configs/earnings_v2_a100.yaml)

The first live run found the model making up a revenue for banks, whose income statement has no total revenue
line: the v1 data had no such releases, so it never learned to answer null. `build-null` adds a few releases each
from those companies (largest 1,500 companies by market value, finance SIC codes, filed by 2026-09-30 so the live
days stay out) to a copy of the data in `data/earnings_v2`; the v1 test file is copied unchanged. Training then
evaluates v2 on the same 100 test releases plus the new bank test releases, and v1 on the bank releases too.

```bash
export SEC_USER_AGENT="Your Name your.email@example.com"
python scripts/rutgers.py build-null                 # login node, in the background, 15 to 30 minutes
python scripts/rutgers.py build-null --log           # until it prints the stats
python scripts/rutgers.py submit train --config configs/earnings_v2_a100.yaml
python scripts/rutgers.py wait JOBID                 # about 1.5 to 2 hours
python scripts/rutgers.py submit live --live-dir results/live_a100_v2 --adapter outputs/finsight-earnings-v2/final
python scripts/rutgers.py wait JOBID
python scripts/rutgers.py score-live --live-dir results/live_a100_v2
python scripts/rutgers.py score-live                 # v1's log again: its bank answers can be scored now
python scripts/rutgers.py fetch --run outputs/finsight-earnings-v2
```

## Without the helper (plain SSH)

```bash
ssh NETID@ilab1.cs.rutgers.edu
mkdir -p /common/users/$USER/finsight && cd /common/users/$USER/finsight
git clone https://github.com/PujaSridhar/finsight repo && cd repo   # add -b BRANCH to try a branch
# copy the dataset from your laptop, in a second terminal:
#   scp ~/Downloads/earnings/*.jsonl NETID@ilab1.cs.rutgers.edu:/common/users/NETID/finsight/repo/data/earnings/
bash slurm/setup.sh env
read -rs HF_TOKEN && export HF_TOKEN       # paste the token; it is not echoed or saved
bash slurm/setup.sh download
unset HF_TOKEN
bash slurm/setup.sh check
mkdir -p slurm-logs && sbatch -G a100:1 slurm/train_a100.sbatch
squeue -u $USER
tail -f slurm-logs/finsight-train-JOBID.out
```

The adapter ends up in `outputs/finsight-earnings-a100/final/`, the summary in
`outputs/finsight-earnings-a100/training_summary.json`, and the test results in `results/compare_a100/`.

## Prompt for Claude Code on your laptop

Run step 2 (`connect`) yourself first, in your own terminal, so the password and Duo stay with you. Then paste:

> In this repo, follow docs/RUTGERS.md to train FinSight on the Rutgers CS cluster using scripts/rutgers.py. I have
> already run `python scripts/rutgers.py connect` and exported RUTGERS_NETID and HF_TOKEN in this terminal. The
> dataset is in ~/Downloads/earnings. Run, in order: push --data ~/Downloads/earnings, setup env, download, check,
> gpus. Pick the A100's type name from the gpus output and submit train with it (use a6000:1 if no A100 is listed).
> Then run wait with the job id. If a command fails, show me the error and the last 40 lines of the job log, and
> stop: don't change the training config, don't type any password, and never print or save HF_TOKEN. If SSH says
> the connection expired, ask me to run connect again. When the job completes, run fetch and summarize
> outputs/finsight-earnings-a100/training_summary.json (steps, best checkpoint, final validation loss) and
> results/compare_a100/COMPARISON.md.

## If something goes wrong

- **`SSH failed` right after `connect` said "Connected", or `ControlSocket ... already exists`**: a connection
  file was left from an earlier session. `connect` now removes it and checks that the shared connection is up; if
  it still fails, run `disconnect`, then `rm -f ~/.ssh/cm-finsight-*`, then `connect`.
- **`connect` says "Already connected" but the next command says `SSH failed`**: the laptop slept or changed
  network and the old connection stopped working without closing. `connect` now tests it with a real command and
  replaces it; with older code, run `disconnect`, then `rm -f ~/.ssh/cm-finsight-*`, then `connect`.
- **`wait` says "Lost the connection to the cluster"**: the job is unaffected and keeps its place in the queue.
  You don't need `wait` running; `connect` and `status JOBID` whenever you like, and `fetch` once it says COMPLETED.
- **A job sits in PENDING with `(AssocGrpNodeLimit)`**: your Slurm group already has all the nodes it may use at
  once (your own other jobs count). It starts by itself when one frees up.
- **`sbatch: error: Invalid generic resource`**: the GPU name differs. Use a name from `python scripts/rutgers.py gpus`.
- **`Job rejected: Please do not specify the number of CPUs`**: the cluster sets CPUs itself. The job scripts no
  longer ask for any; pull the latest code, `push`, and submit again.
- **`submit` says sbatch did not submit the job**: sbatch's own error is printed just above; nothing was queued.
- **The job stops at once with "can't use this GPU's driver"**: the venv's torch was built for a newer CUDA than
  the GPU driver (for example a CUDA 13 build on a CUDA 12.9 driver). Run `python scripts/rutgers.py setup env`
  again: it reads the driver's CUDA version and installs the matching torch build from PyTorch's index (12.8 for a
  12.9 driver), then submit again. To force a build: `TORCH_INDEX=https://download.pytorch.org/whl/cu126` before
  `bash slurm/setup.sh env` on the login node.
- **vLLM (serve-eval) fails to start with a CUDA or driver error**: the same mismatch in the vLLM venv; vLLM's
  install notes list builds for older CUDA versions.
- **`tunnel` says it could not forward the port**: run `connect` again if the connection expired, or add
  `--port 7861` if something on your laptop already uses 7860 (then open that port).
- **The live job says no fetched releases are waiting**: run `submit live` again; it fetches them on the login node
  before it queues the job.
- **`OSError: ... offline mode`**: the model was not cached. Run `download` again, then `check`.
- **Out of disk**: run `quota -vs` on the cluster. Set `FINSIGHT_ROOT` to `/freespace/local/$USER/finsight` or
  `/filer/tmp1/$USER/finsight` (no quota, not backed up). Then repeat `push`, `setup env` and `download`.
- **The job is killed after a week, or pre-empted**: submit the same command again; it resumes from the latest
  checkpoint.
