#!/bin/bash -l
# Notebook 06 on one A100: vLLM serves the adapter and the live watcher answers real earnings releases from SEC
# EDGAR, then scores the answers against the figures the companies later filed and builds the live page.
#   MODE=backfill (default): past days from EDGAR's daily index, DATES="2026-10-28 2026-10-29". Days a few weeks
#     old can be scored at once, because the companies' 10-Qs are already filed.
#   MODE=poll: watch the latest filings every 30 s for HOURS hours (busiest 6-9 am and 4-6 pm Eastern on weekdays).
# Submit with: python scripts/rutgers.py submit live --dates ... (or --mode poll --hours 3 --begin 2026-12-03T06:00)
# Needs SEC_USER_AGENT (your name and email, which the SEC asks every client for; submit passes it from your Mac)
# and internet on the GPU node, which the job checks first. Writes everything to results/live_a100/.
#SBATCH --job-name=finsight-live
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --mem=48g
#SBATCH --time=08:00:00
set -euo pipefail
source slurm/env.sh
source "$SERVE_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
ADAPTER="${ADAPTER:-outputs/finsight-earnings-a100/final}"
MODE="${MODE:-backfill}"
DATES="${DATES:-2026-10-28 2026-10-29}"
HOURS="${HOURS:-3}"
PORT="${PORT:-8000}"
LIVE_DIR="results/live_a100"

[ -n "${SEC_USER_AGENT:-}" ] || { echo "SEC_USER_AGENT is not set: export it on your Mac and submit again."; exit 1; }
if ! curl -sf -o /dev/null --max-time 30 -A "$SEC_USER_AGENT" "$(python -c 'from finsight.edgar import CURRENT_FEED_URL; print(CURRENT_FEED_URL)')"; then
  echo "This GPU node ($(hostname)) cannot reach www.sec.gov, so the live run can't fetch releases here."
  exit 2
fi
echo "sec.gov is reachable from $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv

PORT="$PORT" bash scripts/serve_vllm.sh "$ADAPTER" > "slurm-logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
for _ in $(seq 120); do
  if curl -sf "http://localhost:$PORT/health" > /dev/null; then echo "vLLM is up"; break; fi
  if ! kill -0 $server 2>/dev/null; then echo "vLLM exited:"; tail -50 "slurm-logs/vllm-$SLURM_JOB_ID.log"; exit 1; fi
  sleep 10
done
curl -sf "http://localhost:$PORT/health" > /dev/null || { echo "vLLM did not start in 20 minutes"; exit 1; }

live() { python -m finsight.live --live-dir "$LIVE_DIR" "$@"; }
if [ "$MODE" = poll ]; then
  live poll --model-url "http://localhost:$PORT" --loop --interval 30 --max-hours "$HOURS"
else
  for d in $DATES; do echo "== $d"; live backfill --date "$d" --model-url "http://localhost:$PORT"; done
fi
live score
python -m finsight.dashboard --live "$LIVE_DIR" --out "$LIVE_DIR/site"
python scripts/live_summary.py "$LIVE_DIR" --train data/earnings/train.jsonl data/earnings/val.jsonl \
  | tee "$LIVE_DIR/SUMMARY.md"
echo "done: live $MODE with $ADAPTER"
