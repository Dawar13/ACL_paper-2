#!/usr/bin/env bash
# Phase 1 (rest) LIW chain (VM, repo root). One job per VM: setup (venv, model snapshots), then the controller.
# Usage: bash scripts/xl_liw_chain.sh <r0q15|r0big|r1b> <deadline_epoch_seconds> [rung0.json]
# Controller time = deadline - now (after setup). HF_TOKEN (Llama, r0big only) comes from the environment of the
# calling shell; it is never written to disk by this script.
set -uo pipefail
cd "$(dirname "$0")/.."
JOB="$1"; DEADLINE="$2"; RUNG0="${3:-}"
RUN=runs/liw/$JOB; mkdir -p $RUN
export PATH="$HOME/.local/bin:$PATH" PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
echo "$(date -u +%T) chain start job=$JOB deadline=$(date -u -d @$DEADLINE +%T)" >> $RUN/chain.log
{
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  [ -x .venv/bin/python ] || uv venv -q -p 3.12 .venv
  source .venv/bin/activate
  uv pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install -q -r requirements-gpu.txt
  ( cd data && sha256sum -c --quiet XL_SHA256SUMS ) && echo "data checksums OK"
  python - "$JOB" <<'PY'
import sys, torch
assert torch.cuda.is_available(), "no CUDA"
from huggingface_hub import snapshot_download
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from xl import config as C
from xl_liw_gpu import BIG
pats = ["*.json", "*.safetensors", "*.txt", "tokenizer*"]
todo = [BIG["q7"], BIG["l8"]] if sys.argv[1] == "r0big" else [(C.MODEL_ID, C.MODEL_REV)]
for mid, rev in todo:
    print(mid, rev, snapshot_download(mid, revision=rev, allow_patterns=pats))
PY
} > $RUN/setup.log 2>&1
if [ $? -ne 0 ]; then
  echo "$(date -u +%T) setup FAILED" >> $RUN/chain.log; echo "ERROR setup failed" > $RUN/status.txt
  echo "$(date -u +%T) CHAIN_DONE" >> $RUN/chain.log; exit 1
fi
source .venv/bin/activate
MAXMIN=$(( (DEADLINE - $(date +%s)) / 60 ))
echo "$(date -u +%T) setup ok; controller max-minutes=$MAXMIN" >> $RUN/chain.log
EXTRA=""
[ -n "$RUNG0" ] && EXTRA="--rung0 $RUNG0"
python scripts/xl_liw_gpu.py --job $JOB --run $RUN --data data --data-b6 data_b6 --max-minutes "$MAXMIN" $EXTRA \
  > $RUN/stdout.log 2>&1
echo "$(date -u +%T) controller exit rc=$? status=$(cat $RUN/status.txt 2>/dev/null)" >> $RUN/chain.log
echo "$(date -u +%T) CHAIN_DONE" >> $RUN/chain.log
