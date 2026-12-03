#!/bin/bash -l
# The demo (notebook 04) on one A100, private: vLLM serves FinSight and the base model, and the Gradio app runs
# next to it. Nothing is published; open it from your Mac through the SSH connection you already have:
#   python scripts/rutgers.py submit demo        then, once the log says "Demo is up":
#   python scripts/rutgers.py tunnel JOBID       and open http://localhost:7860
# The job ends after its time limit (2 hours unless you pass --time) or with `rutgers.py cancel JOBID`.
# Needs: python scripts/rutgers.py setup serve-env and setup demo-env (once each). Pasting a release works offline; sec.gov URLs need SEC_USER_AGENT
# (submit passes yours along if it is set on your Mac) and internet on the GPU node.
#SBATCH --job-name=finsight-demo
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --mem=48g
#SBATCH --time=02:00:00
set -euo pipefail
source slurm/env.sh
source "$SERVE_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
ADAPTER="${ADAPTER:-outputs/finsight-earnings-a100/final}"
PORT="${PORT:-8000}"
DEMO_PORT="${DEMO_PORT:-7860}"
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -x "$DEMO_VENV/bin/python" ] || { echo "No demo venv: run 'python scripts/rutgers.py setup demo-env' once, then submit again."; exit 1; }

PORT="$PORT" bash scripts/serve_vllm.sh "$ADAPTER" > "slurm-logs/vllm-$SLURM_JOB_ID.log" 2>&1 &
server=$!
trap 'kill $server 2>/dev/null || true' EXIT
for _ in $(seq 120); do
  if curl -sf "http://localhost:$PORT/health" > /dev/null; then echo "vLLM is up"; break; fi
  if ! kill -0 $server 2>/dev/null; then echo "vLLM exited:"; tail -50 "slurm-logs/vllm-$SLURM_JOB_ID.log"; exit 1; fi
  sleep 10
done
curl -sf "http://localhost:$PORT/health" > /dev/null || { echo "vLLM did not start in 20 minutes"; exit 1; }

echo "Demo is up on $(hostname) port $DEMO_PORT. On your Mac: python scripts/rutgers.py tunnel $SLURM_JOB_ID"
# Listens on all interfaces so the login node can forward to it; no public link (--share is not passed).
"$DEMO_VENV/bin/python" app.py --vllm-url "http://localhost:$PORT" --compare --host 0.0.0.0 --port "$DEMO_PORT"
