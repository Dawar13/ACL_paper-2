#!/usr/bin/env bash
# CTW chain (VM, repo root). One job per VM: setup (venv, model snapshot), then the controller.
# Usage: bash scripts/xl_ctw_chain.sh <job> <deadline_epoch_seconds>
#   job r0_q15 | r0_q7 | r0_l8   -> scripts/xl_ctw_r0.py --model <q15|q7|l8>
#   job r1_*                     -> scripts/xl_ctw_r1.py --job <job>
# Controller time = deadline - now (after setup). HF_TOKEN comes from the environment of the calling shell; this script
# never writes it to disk.
set -uo pipefail
cd "$(dirname "$0")/.."
JOB="$1"; DEADLINE="$2"
RUN=runs/ctw/$JOB; mkdir -p $RUN
export PATH="$HOME/.local/bin:$PATH" PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
echo "$(date -u +%T) chain start job=$JOB deadline=$(date -u -d @$DEADLINE +%T)" >> $RUN/chain.log
case "$JOB" in
  r0_*) MODEL=${JOB#r0_}; CTRL="scripts/xl_ctw_r0.py --model $MODEL";;
  r1_*) MODEL=$(echo "$JOB" | sed -E 's/^r1_([a-z0-9]+)_.*/\1/'); CTRL="scripts/xl_ctw_r1.py --job $JOB";;
  *) echo "unknown job $JOB" >> $RUN/chain.log; exit 2;;
esac
{
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  [ -x .venv/bin/python ] || uv venv -q -p 3.12 .venv
  source .venv/bin/activate
  uv pip install -q huggingface_hub==1.20.1
  # model download runs while the rest installs
  python - "$MODEL" > $RUN/download.log 2>&1 <<'PY' &
import sys
from huggingface_hub import snapshot_download
sys.path.insert(0, ".")
M = {"q15": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
     "q7": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
     "l8": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659")}
mid, rev = M[sys.argv[1]]
print(mid, rev, snapshot_download(mid, revision=rev, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"]))
if sys.argv[1] != "q15":
    mid, rev = M["q15"]
    print(mid, snapshot_download(mid, revision=rev, allow_patterns=["*.json", "tokenizer*"]))
PY
  DL=$!
  uv pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install -q -r requirements-gpu.txt datasets==4.4.1
  # Rung 1 edit VMs: MEMIT's Wikipedia sample streams in the background (network/CPU) while the GPU works
  case "$JOB" in r1_*_edit)
    [ -f runs/ctw/wiki100k.jsonl.done ] || nohup python scripts/xl_ctw_wiki_sample.py runs/ctw/wiki100k.jsonl \
      > runs/ctw/wiki_sample.log 2>&1 &;;
  esac
  ( cd data && sha256sum -c --quiet XL_SHA256SUMS ) && echo "data checksums OK"
  python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))"
  wait $DL && cat $RUN/download.log
} > $RUN/setup.log 2>&1
if [ $? -ne 0 ]; then
  echo "$(date -u +%T) setup FAILED" >> $RUN/chain.log; echo "ERROR setup failed" > $RUN/status.txt
  echo "$(date -u +%T) CHAIN_DONE" >> $RUN/chain.log; exit 1
fi
source .venv/bin/activate
MAXMIN=$(( (DEADLINE - $(date +%s)) / 60 ))
echo "$(date -u +%T) setup ok; controller max-minutes=$MAXMIN" >> $RUN/chain.log
python $CTRL --run $RUN --max-minutes "$MAXMIN" > $RUN/stdout.log 2>&1
echo "$(date -u +%T) controller exit rc=$? status=$(cat $RUN/status.txt 2>/dev/null)" >> $RUN/chain.log
echo "$(date -u +%T) CHAIN_DONE" >> $RUN/chain.log
