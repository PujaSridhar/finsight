#!/bin/bash -l
# Base Mistral and the RAG baseline (base + the 2 most similar training releases in the prompt) on the same 100 test
# releases as the A100 fine-tuned run, so all three A100 rows sit in one table. RAG ran out of memory on the 16 GB T4.
#   mkdir -p slurm-logs && SYSTEMS="base rag" sbatch -G a100:1 slurm/compare_a100.sbatch
# Predictions are resumable: resubmitting carries on where a job stopped. Results go to results/compare_a100/,
# next to the fine-tuned run from train_a100.sbatch, and COMPARISON.md is rebuilt with every system found there.
#SBATCH --job-name=finsight-compare
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --mem=48g
set -euo pipefail
source slurm/env.sh
source "$TRAIN_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1

SYSTEMS="${SYSTEMS:-base rag}"
echo "job $SLURM_JOB_ID on $(hostname), systems: $SYSTEMS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit(f"torch {torch.__version__} (CUDA {torch.version.cuda}) can't use this GPU's driver. "
             "On the login node run: bash slurm/setup.sh env, then submit again.")
print("torch", torch.__version__, "CUDA", torch.version.cuda, "on", torch.cuda.get_device_name(0))
PY

for system in $SYSTEMS; do
  case "$system" in
    base|rag) ;;
    *) echo "unknown system '$system' (this job runs base and/or rag; the fine-tuned run is part of train)"; exit 2 ;;
  esac
  # One request at a time, as in the other rows, so latency_s is what one release takes on the A100.
  python -m finsight.compare --system "$system" --out-dir results/compare_a100
done
python -m finsight.compare --report --out-dir results/compare_a100
echo "done: results/compare_a100/COMPARISON.md"
