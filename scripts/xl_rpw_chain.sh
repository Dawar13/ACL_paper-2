#!/usr/bin/env bash
# Phase 1 final RPW GPU chain (VM, repo root). One job: setup, then the controller.
#   bash scripts/xl_rpw_chain.sh <controller_minutes>
set -u
cd "$(dirname "$0")/.."
RUN=runs/rpw
mkdir -p $RUN
echo "$(date -u +%T) setup start" >> $RUN/chain.log
if ! bash scripts/xl_vm_setup.sh > $RUN/setup.log 2>&1; then
  echo "$(date -u +%T) setup FAILED" >> $RUN/chain.log; echo "ERROR setup failed" > $RUN/status.txt; exit 1
fi
source .venv/bin/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
echo "$(date -u +%T) controller start (cap $1 min)" >> $RUN/chain.log
python scripts/xl_rpw_gpu.py --run $RUN --data data --data-b6 data_b6 \
  --parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json --max-minutes "$1" > $RUN/stdout.log 2>&1
echo "$(date -u +%T) controller exit rc=$? status=$(cat $RUN/status.txt 2>/dev/null)" >> $RUN/chain.log
echo "CHAIN_DONE" >> $RUN/chain.log
