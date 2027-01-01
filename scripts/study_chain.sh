#!/usr/bin/env bash
# Study v4 chain (VM, repo root). One VM = one job list: setup (venv, model snapshots), then the controller.
# Usage: bash scripts/study_chain.sh <vm> <deadline_epoch_seconds>     vm in q7-core q7-abl l8-core l8-abl c-edit breadth
#        (v5 Part D: vq-a vl-a vq-b vl-b)
# HF_TOKEN comes from the calling shell's environment (ssh stdin); never written to disk.
set -uo pipefail
cd "$(dirname "$0")/.."
VM="$1"; DEADLINE="$2"
RUN=runs/study/$VM; mkdir -p $RUN
export PATH="$HOME/.local/bin:$PATH" PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
echo "$(date -u +%T) chain start vm=$VM deadline=$(date -u -d @$DEADLINE +%T)" >> $RUN/chain.log
case "$VM" in
  q7-core|q7-abl) MODELS="q7";;
  l8-core|l8-abl) MODELS="l8";;
  c-edit) MODELS="q7 l8 q7base l8base";;
  breadth) MODELS="mistral q14 q15";;
  vq-a) MODELS="q7";;
  vl-a) MODELS="l8";;
  vq-b) MODELS="q7 q15 q14";;
  vl-b) MODELS="l8 mistral";;
  vl-c) MODELS="l8";;
  v7) MODELS="l8 q7 mistral";;
  assets) MODELS="nllb";;
  geo) MODELS="q7 l8 mistral q14 q15 q7base l8base";;
  geo2) MODELS="q7 q14 q15 q7base";;
  *) echo "unknown vm $VM" >> $RUN/chain.log; exit 2;;
esac
{
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
  [ -x .venv/bin/python ] || uv venv -q -p 3.12 .venv
  source .venv/bin/activate
  uv pip install -q huggingface_hub==1.20.1
  # the first model downloads while the rest installs; later models download in the background (controller waits on .done)
  nohup python scripts/study_download.py $MODELS > $RUN/download.log 2>&1 &
  uv pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
  uv pip install -q -r requirements-gpu.txt datasets==4.4.1 scikit-learn==1.6.1 scipy==1.15.2 pymorphy3==2.0.6 \
      pymorphy3-dicts-ru==2.4.417150.4580142
  case "$VM" in vq-b|vl-b) uv pip install -q umap-learn==0.6.1;; esac
  case "$VM" in c-edit|vl-c)
    [ -f runs/study/wiki20k.jsonl.done ] || nohup python scripts/xl_ctw_wiki_sample.py runs/study/wiki20k.jsonl 20000 \
      > runs/study/wiki_sample.log 2>&1 &;;
  esac
  ( cd data && sha256sum -c --quiet XL_SHA256SUMS ) && echo "data checksums OK"
  ( cd data_study && python ../scripts/study_check_manifest.py MANIFEST.json ) && echo "data_study checksums OK"
  python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print(torch.cuda.get_device_name(0))"
} > $RUN/setup.log 2>&1
if [ $? -ne 0 ]; then
  echo "$(date -u +%T) setup FAILED" >> $RUN/chain.log; echo "ERROR setup failed" > $RUN/status.txt
  echo "$(date -u +%T) CHAIN_DONE" >> $RUN/chain.log; exit 1
fi
source .venv/bin/activate
MAXMIN=$(( (DEADLINE - $(date +%s)) / 60 ))
echo "$(date -u +%T) setup ok; controller max-minutes=$MAXMIN" >> $RUN/chain.log
if [ "$VM" = geo ]; then python scripts/study_geo_vm.py --run $RUN --max-minutes "$MAXMIN" > $RUN/stdout.log 2>&1
elif [ "$VM" = geo2 ]; then python scripts/study_geo_vm.py --run $RUN --max-minutes "$MAXMIN" --plan "q7:G1,G2,G4;q14:G1,G2;q15:G1,G2;q7base:G1" > $RUN/stdout.log 2>&1
elif [ "$VM" = assets ]; then python scripts/study_assets_vm.py --run $RUN --max-minutes "$MAXMIN" > $RUN/stdout.log 2>&1
else python scripts/study_vm.py --vm $VM --run $RUN --max-minutes "$MAXMIN" ${RESUME:+--resume $RESUME} >> $RUN/stdout.log 2>&1; fi
echo "$(date -u +%T) controller exit rc=$? status=$(cat $RUN/status.txt 2>/dev/null)" >> $RUN/chain.log
echo "$(date -u +%T) CHAIN_DONE" >> $RUN/chain.log
