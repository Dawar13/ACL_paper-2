#!/usr/bin/env bash
# Protocol v2 Phase 1 on the GPU VM. One controller, one GPU job at a time, stages in order.
# Continues to the next stage ONLY on PASS. Any other outcome stops the chain.
# Writes runs/xl_v2/CHAIN_STATUS.json, which the laptop watcher reads:
#   {"state": "running"|"green_done"|"red_stopped", "stage": ..., "status": ..., "time": ...}
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1          # both models are pre-downloaded by xl_vm_setup.sh; no network needed mid-stage
RUN=runs/xl_v2
mkdir -p "$RUN"
LOG="$RUN/chain.log"

status() {  # state stage status
  printf '{"state": "%s", "stage": "%s", "status": "%s", "time": "%s"}\n' "$1" "$2" "$3" "$(date -u +%FT%TZ)" > "$RUN/CHAIN_STATUS.json.tmp"
  mv "$RUN/CHAIN_STATUS.json.tmp" "$RUN/CHAIN_STATUS.json"
  echo "[$(date -u +%T)] state=$1 stage=$2 status=$3" | tee -a "$LOG"
}

gate() {  # gate letter -> status string from decisions.json (MISSING if absent)
  python -c "import json,sys; d=json.load(open('$RUN/decisions.json')); print(d.get('gates',{}).get('$1',{}).get('status','MISSING'))" 2>/dev/null || echo MISSING
}

stop_red() { status red_stopped "$1" "$2"; python -m xl.run report >> "$LOG" 2>&1; exit 1; }

# The kit's watchdog enforces each cap; the outer timeout (cap + 2 min) is only a backstop.
# A stage continues the chain only if it exits 0 (its gate is PASS) AND decisions.json says PASS.
status running profile -
timeout -s KILL 12m python -m xl.run profile --max-minutes 10 --execute >> "$LOG" 2>&1 || stop_red profile "profile rc=$? (error or forecast exceeds a cap)"

status running stage1 -
timeout -s KILL 77m python -m xl.run stage1 --max-minutes 75 --execute >> "$LOG" 2>&1; rc=$?
A=$(gate A); [ $rc = 0 ] && [ "$A" = PASS ] || stop_red stage1 "Gate A $A (rc=$rc)"

status running stage2 -
timeout -s KILL 32m python -m xl.run stage2 --max-minutes 30 --execute >> "$LOG" 2>&1; rc=$?
A=$(gate A); [ $rc = 0 ] && [ "$A" = PASS ] || stop_red stage2 "Gate A $A (rc=$rc)"

status running stage3 -
timeout -s KILL 107m python -m xl.run stage3 --max-minutes 105 --execute >> "$LOG" 2>&1; rc=$?
B=$(gate B); [ $rc = 0 ] && [ "$B" = PASS ] || stop_red stage3 "Gate B $B (rc=$rc)"

python -m xl.run report >> "$LOG" 2>&1
status green_done stage3 "Gate B PASS"
