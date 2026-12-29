#!/usr/bin/env bash
# Evidence dossier GPU chain (VM, repo root): Part B controller, then B6. One job at a time.
#   bash scripts/xl_dossier_chain.sh <main_minutes> <b6_minutes>
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
RUN=runs/xl_v2/dossier
mkdir -p $RUN
echo "$(date -u +%T) main start (cap $1 min)" >> runs/xl_v2/dossier_chain.log
python scripts/xl_dossier_gpu.py --run $RUN --data data --parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json \
  --max-minutes "$1" > $RUN/main_stdout.log 2>&1
echo "$(date -u +%T) main exit rc=$? status=$(cat $RUN/status.txt 2>/dev/null)" >> runs/xl_v2/dossier_chain.log
if grep -q '^HARDSTOP' $RUN/status.txt 2>/dev/null; then
  echo "$(date -u +%T) b6 exit rc=skipped status=main HARDSTOP, B6 not run" >> runs/xl_v2/dossier_chain.log; exit 0
fi
echo "$(date -u +%T) b6 start (cap $2 min)" >> runs/xl_v2/dossier_chain.log
python scripts/xl_dossier_b6.py --run $RUN --data data --labels data_b6/labels_b6.json --max-minutes "$2" \
  > $RUN/b6_stdout.log 2>&1
echo "$(date -u +%T) b6 exit rc=$? status=$(cat $RUN/b6_status.txt 2>/dev/null)" >> runs/xl_v2/dossier_chain.log
