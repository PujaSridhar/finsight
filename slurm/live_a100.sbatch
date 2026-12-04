#!/bin/bash -l
# Notebook 06 on one A100: vLLM serves the adapter and answers real earnings releases from SEC EDGAR.
# The GPU nodes have no internet, so the work is split three ways (scripts/rutgers.py runs the other two parts):
#   1. login node: find the earnings releases filed on past days and cache them (submit live does this first)
#   2. this job:   answer every cached release, offline, and write the answers to results/live_a100/
#   3. login node: score the answers against the figures the companies later filed (score-live), then fetch
# Submit with: python scripts/rutgers.py submit live --dates 2026-10-28,2026-10-29
#SBATCH --job-name=finsight-live
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --mem=48g
#SBATCH --time=02:00:00
set -euo pipefail
source slurm/env.sh
source "$SERVE_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
ADAPTER="${ADAPTER:-outputs/finsight-earnings-a100/final}"
PORT="${PORT:-8000}"
LIVE_DIR="${LIVE_DIR:-results/live_a100}"

waiting=$(python -c "from finsight.live import Store; print(len(Store('$LIVE_DIR').pending))")
if [ "$waiting" = 0 ]; then
  echo "No fetched releases are waiting in $LIVE_DIR. Run 'python scripts/rutgers.py submit live' again; it fetches them first."
  exit 2
fi
echo "$waiting releases fetched on the login node are waiting to be answered"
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

python -m finsight.live --live-dir "$LIVE_DIR" --offline answer --model-url "http://localhost:$PORT"
echo "done: answered with $ADAPTER. Next, on your Mac: python3 scripts/rutgers.py score-live"
