#!/bin/bash -l
# Longer FinSight QLoRA run on one A100 (configs/earnings_a100.yaml), then the fine-tuned model on the 100 test
# releases. Submit from the repo directory on a Rutgers login node:
#   mkdir -p slurm-logs && sbatch -G a100:1 slurm/train_a100.sbatch
# Check the GPU type name first with: sinfo -o "%25N %50f %G". Resubmitting the same command resumes from the
# latest checkpoint, which covers the cluster's one-week limit or a pre-empted job.
#SBATCH --job-name=finsight-train
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --mem=48g
set -euo pipefail
source slurm/env.sh
source "$TRAIN_VENV/bin/activate"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # weights come from $HF_HOME, filled by setup.sh download
export PYTHONUNBUFFERED=1

CONFIG="${CONFIG:-configs/earnings_a100.yaml}"
RUN_EVAL="${RUN_EVAL:-1}"
cfg() { python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1])).get(sys.argv[2]) or sys.argv[3])" "$CONFIG" "$@"; }
out_dir="$(cfg output_dir '')"
data_dir="$(cfg data_dir data/earnings)"
eval_dir="$(cfg eval_out_dir results/compare_a100)"
before="$(cfg compare_with_adapter '')"

echo "job $SLURM_JOB_ID on $(hostname), config $CONFIG"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# Stop now, with the fix, if this torch build can't use the node's driver (a CUDA build newer than the driver).
python - <<'PY'
import sys, torch
if not torch.cuda.is_available():
    sys.exit(f"torch {torch.__version__} (CUDA {torch.version.cuda}) can't use this GPU's driver. "
             "On the login node run: bash slurm/setup.sh env   (it installs the torch build that matches the driver), "
             "then submit again.")
print("torch", torch.__version__, "CUDA", torch.version.cuda, "on", torch.cuda.get_device_name(0))
PY

resume=""
if compgen -G "$out_dir/checkpoint-*" > /dev/null; then resume="--resume"; echo "resuming from $out_dir"; fi
python -m finsight.train --config "$CONFIG" $resume

if [ "$RUN_EVAL" = "1" ]; then
  # Same 100 test releases and scoring as notebook 03 (plus the bank releases in a v2 data dir). Latency here is
  # A100 latency, not comparable with T4 rows.
  python -m finsight.compare --system finetuned --adapter "$out_dir/final" --data-dir "$data_dir" --out-dir "$eval_dir"
  if [ -n "$before" ] && [ -d "$before" ]; then
    # The earlier adapter on the same new test releases, for a before/after (its other results stay as they were).
    python -m finsight.compare --system finetuned --adapter "$before" --data-dir "$data_dir" --sets earnings_null \
      --out-dir results/compare_a100
  fi
fi
echo "done: adapter in $out_dir/final"
