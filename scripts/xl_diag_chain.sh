#!/usr/bin/env bash
# Phase 1 Part D chain (VM, repo root). One job per VM: setup (venv, model snapshot), then the controller.
# Usage: bash scripts/xl_diag_chain.sh <q15|q7|l8> <deadline_epoch_seconds> (controller time = deadline - now, after setup). HF_TOKEN (Llama only) comes from the environment
# of the calling shell; it is never written to disk by this script.
set -uo pipefail
cd "$(dirname "$0")/.."
MODEL="$1"; DEADLINE="$2"
RUN=runs/diag/$MODEL; mkdir -p $RUN
export PATH="$HOME/.local/bin:$PATH" PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
echo "$(date -u +%T) chain start model=$MODEL deadline=$(date -u -d @$DEADLINE +%T)" >> $RUN/chain.log
{
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  [ -x .venv/bin/python ] || uv venv -q -p 3.12 .venv
  source .venv/bin/activate
  uv pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install -q -r requirements-gpu.txt
  ( cd data && sha256sum -c --quiet XL_SHA256SUMS ) && echo "data checksums OK"
  python - "$MODEL" <<'PY'
import sys, torch
assert torch.cuda.is_available(), "no CUDA"
from huggingface_hub import snapshot_download
sys.path.insert(0, "scripts")
from xl_diag_gpu import MODELS
mid, rev = MODELS[sys.argv[1]]
print(mid, rev, snapshot_download(mid, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"]))
PY
} > $RUN/setup.log 2>&1
if [ $? -ne 0 ]; then
  echo "$(date -u +%T) setup FAILED" >> $RUN/chain.log; echo "ERROR setup failed" > $RUN/status.txt
  echo "$(date -u +%T) CHAIN_DONE" >> $RUN/chain.log; exit 1
fi
source .venv/bin/activate
MAXMIN=$(( (DEADLINE - $(date +%s)) / 60 ))
echo "$(date -u +%T) setup ok; controller max-minutes=$MAXMIN" >> $RUN/chain.log
python scripts/xl_diag_gpu.py --model $MODEL --run $RUN --data data --data-b6 data_b6 --data-diag data_diag \
  --max-minutes "$MAXMIN" > $RUN/stdout.log 2>&1
echo "$(date -u +%T) controller exit rc=$? status=$(cat $RUN/status.txt 2>/dev/null)" >> $RUN/chain.log
echo "$(date -u +%T) CHAIN_DONE" >> $RUN/chain.log
