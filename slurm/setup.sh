#!/bin/bash -l
# Run on a Rutgers login node (iLab or rLab), never inside a job:
#   bash slurm/setup.sh env        create the training venv (about 10 minutes, about 6 GB)
#   bash slurm/setup.sh serve-env  create the vLLM venv, only needed for slurm/serve_eval_a100.sbatch
#   bash slurm/setup.sh demo-env   create a small gradio venv, only needed for slurm/demo_a100.sbatch
#   bash slurm/setup.sh download   fetch Mistral-7B into $HF_HOME; needs HF_TOKEN in the environment
#   bash slurm/setup.sh check      show what is in place
# Jobs run offline from these caches, so they work even if compute nodes have no internet.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$here/env.sh"
cd "$FINSIGHT_REPO"

# The CUDA version the GPU driver supports, as nvidia-smi reports it (e.g. 12.9). Login nodes have the same
# driver as the GPU nodes; if this one has no nvidia-smi, ask a GPU node.
driver_cuda() {
  local v
  v="$(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*$' || true)"
  [ -n "$v" ] || v="$(srun -G 1 -t 2 nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | grep -o '[0-9.]*$' || true)"
  echo "${v:-12.8}"
}

# PyTorch's wheel index for the newest CUDA build the driver can run.
torch_index_for_driver() {
  local v major minor tag
  v="$(driver_cuda)"; major="${v%%.*}"; minor="${v#*.}"; minor="${minor%%.*}"
  if [ "$major" -ge 13 ]; then tag=cu130
  elif [ "$major" -eq 12 ] && [ "$minor" -ge 8 ]; then tag=cu128
  elif [ "$major" -eq 12 ] && [ "$minor" -ge 6 ]; then tag=cu126
  else echo "GPU driver supports CUDA $v; PyTorch needs 12.6 or newer" >&2; exit 1
  fi
  echo "https://download.pytorch.org/whl/$tag"
}

case "${1:-check}" in
  env)
    [ -x "$TRAIN_VENV/bin/python" ] || "$PYTHON_BIN" -m venv "$TRAIN_VENV"
    "$TRAIN_VENV/bin/pip" install -q --upgrade pip
    # torch first, built for a CUDA version the GPU driver supports. The default PyPI wheel can be built for a
    # newer CUDA than the cluster's driver (then the job finds no GPU), so take it from PyTorch's index for the
    # driver's CUDA version. Override with TORCH_INDEX=https://download.pytorch.org/whl/cuXYZ if needed.
    torch_index="${TORCH_INDEX:-$(torch_index_for_driver)}"
    want="${torch_index##*/}"   # e.g. cu128
    have="$("$TRAIN_VENV/bin/python" -c "import torch; print('cu' + (torch.version.cuda or '').replace('.', ''))" 2>/dev/null || true)"
    echo "GPU driver supports CUDA $(driver_cuda); torch build wanted: $want; installed: ${have:-none}"
    if [ "$have" != "$want" ]; then
      "$TRAIN_VENV/bin/pip" uninstall -q -y torch 2>/dev/null || true
      "$TRAIN_VENV/bin/pip" install -q torch --index-url "$torch_index"
    fi
    # keep that torch build while the rest installs
    "$TRAIN_VENV/bin/python" -c "import torch; print('torch==' + torch.__version__)" > "$FINSIGHT_ROOT/torch-constraint.txt"
    "$TRAIN_VENV/bin/pip" install -q -r requirements.txt -r requirements-dev.txt -c "$FINSIGHT_ROOT/torch-constraint.txt"
    "$TRAIN_VENV/bin/python" -c "import torch, transformers, peft, bitsandbytes, sentencepiece, google.protobuf; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, '| peft', peft.__version__)"
    # the tokenizer is what the job loads first; check it loads offline from the cache (skipped before download)
    if [ -d "$HF_HOME/hub/models--${MODEL_ID//\//--}" ]; then
      HF_HUB_OFFLINE=1 "$TRAIN_VENV/bin/python" -c "from transformers import AutoTokenizer; import os; AutoTokenizer.from_pretrained(os.environ['MODEL_ID']); print('tokenizer: loads')"
    fi
    ;;
  serve-env)
    [ -x "$SERVE_VENV/bin/python" ] || "$PYTHON_BIN" -m venv "$SERVE_VENV"
    "$SERVE_VENV/bin/pip" install -q --upgrade pip
    "$SERVE_VENV/bin/pip" install -q -r requirements-serve.txt pyyaml
    "$SERVE_VENV/bin/python" -c "import vllm; print('vllm', vllm.__version__)"
    ;;
  demo-env)
    # The demo page only talks to the vLLM server over HTTP, so it needs gradio and no torch.
    [ -x "$DEMO_VENV/bin/python" ] || "$PYTHON_BIN" -m venv "$DEMO_VENV"
    "$DEMO_VENV/bin/pip" install -q --upgrade pip
    "$DEMO_VENV/bin/pip" install -q "gradio>=5" "httpx>=0.27" "pydantic>=2"
    "$DEMO_VENV/bin/python" -c "import gradio; print('gradio', gradio.__version__)"
    ;;
  download)
    if [ -z "${HF_TOKEN:-}" ]; then
      echo "HF_TOKEN is not set. Export it in this shell (it is not written to disk), then run again." >&2
      exit 2
    fi
    "$TRAIN_VENV/bin/python" - <<PY
import os
from huggingface_hub import snapshot_download
path = snapshot_download(
    os.environ["MODEL_ID"],
    token=os.environ["HF_TOKEN"],
    # the safetensors shards, config and tokenizer; skips consolidated.safetensors, a second 14 GB copy
    allow_patterns=["*.json", "model-*.safetensors", "tokenizer*", "*.model"],
)
print("model cached at", path)
PY
    ;;
  check)
    echo "root:  $FINSIGHT_ROOT"
    echo "repo:  $(git -C "$FINSIGHT_REPO" log --oneline -1 2>/dev/null || echo "$FINSIGHT_REPO (copied without git)")"
    for f in data/earnings/train.jsonl data/earnings/val.jsonl data/earnings/test_earnings.jsonl; do
      if [ -f "$f" ]; then echo "data:  $f ($(wc -l < "$f") rows)"; else echo "data:  MISSING $f"; fi
    done
    [ -x "$TRAIN_VENV/bin/python" ] && echo "venv:  $TRAIN_VENV" || echo "venv:  MISSING (bash slurm/setup.sh env)"
    [ -x "$SERVE_VENV/bin/python" ] && echo "vllm:  $SERVE_VENV" || echo "vllm:  not set up (only needed for serve-eval, demo and live)"
    [ -x "$DEMO_VENV/bin/python" ] && echo "demo:  $DEMO_VENV" || echo "demo:  not set up (only needed for the demo job)"
    if [ -d "$HF_HOME/hub/models--${MODEL_ID//\//--}" ]; then
      echo "model: cached ($(du -sh "$HF_HOME/hub/models--${MODEL_ID//\//--}" | cut -f1))"
    else
      echo "model: MISSING (HF_TOKEN=... bash slurm/setup.sh download)"
    fi
    quota -vs 2>/dev/null | tail -n +1 || true
    ;;
  *)
    echo "usage: bash slurm/setup.sh {env|serve-env|demo-env|download|check}" >&2; exit 2 ;;
esac
