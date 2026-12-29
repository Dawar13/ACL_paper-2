#!/usr/bin/env bash
# Decisive run on the GPU VM (final owner decision, 28 Dec 2026 23:15 IST; reports/DECISIONS_LOG.md).
#   setsid nohup bash scripts/xl_decisive_gpu.sh <session_t0_epoch> [BUDGET=120] > runs_decisive_stdout.log 2>&1 < /dev/null &
# profile -> budget check (C1-C4 or stop and report) -> python -m xl.run decisive. One controller, one GPU job.
# Writes runs/xl_v2/CHAIN_STATUS.json for the laptop watcher: running | green_done | red_stopped.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
T0=${1:?epoch seconds the session budget counts from}; BUDGET=${2:-120}; RESERVE=6   # RESERVE: copy + pause
RUN=runs/xl_v2
LOG="$RUN/chain.log"
status() {
  printf '{"state": "%s", "stage": "%s", "status": "%s", "time": "%s", "billed_min": %s}\n' "$1" "$2" "$3" \
    "$(date -u +%FT%TZ)" "$(( ($(date +%s) - T0) / 60 ))" > "$RUN/CHAIN_STATUS.json.tmp"
  mv "$RUN/CHAIN_STATUS.json.tmp" "$RUN/CHAIN_STATUS.json"
  echo "[$(date -u +%T)] state=$1 stage=$2 status=$3 billed=$(( ($(date +%s) - T0) / 60 ))min" | tee -a "$LOG"
}
jget() { python -c "import json,sys; d=json.load(open('$1')); print($2)" 2>/dev/null || echo MISSING; }
stop_red() { status red_stopped "$1" "$2"; exit 1; }

echo "[$(date -u +%T)] ===== decisive session (final owner decision 28 Dec 23:15 IST), budget ${BUDGET} billed min =====" | tee -a "$LOG"
PARENT_JOB=$(ls -d $RUN/jobs/parent__* 2>/dev/null | head -1)
[ -f "$PARENT_JOB/parent.json" ] || stop_red setup "Stage 1 parent evaluation not found"

status running profile -
[ -f "$RUN/forecast.json" ] && cp "$RUN/forecast.json" "$RUN/forecast_stage1_profile.json"
TP=$(date +%s)
timeout -s KILL 12m python -m xl.run profile --max-minutes 10 --execute >> "$LOG" 2>&1; rc=$?
# the profile exits 1 when the (not authorized) Stage 3 forecast exceeds its cap; only a fresh decisive forecast matters
FRESH=$(python -c "import os; print(os.path.getmtime('$RUN/forecast.json') >= $TP)" 2>/dev/null)
F4=$(jget "$RUN/forecast.json" "d['decisive_forecast_min']['C1-C4']")
F3=$(jget "$RUN/forecast.json" "d['decisive_forecast_min']['C1-C3']")
[ "$FRESH" = True ] && [ "$F4" != MISSING ] || stop_red profile "profile rc=$rc, no fresh decisive forecast"

LEFT=$(( BUDGET - ($(date +%s) - T0) / 60 - RESERVE ))
echo "[$(date -u +%T)] decisive forecast: C1-C4 ${F4} min, C1-C3 ${F3} min; ${LEFT} min left of ${BUDGET}" | tee -a "$LOG"
python -c "import sys; sys.exit(0 if float('$F4') <= $LEFT else 1)" || \
  stop_red budget "decisive forecast ${F4} min (C1-C4) > ${LEFT} min left; owner rule: cut calibration to C1-C3 (forecast ${F3} min) and report before starting"
CAP=$(python -c "print(int(min(120, $LEFT)))")
status running decisive "cap ${CAP} min, forecast ${F4} min, C1-C4"
timeout -s KILL $((CAP + 2))m python -m xl.run decisive --max-minutes $CAP --execute \
    --parent-job "$PARENT_JOB" --calib C1,C2,C3,C4 >> "$LOG" 2>&1; rc=$?
ST=$(jget "$RUN/decisive.json" "d['status']")
[ $rc = 0 ] && [ "$ST" = DONE ] || stop_red decisive "decisive run $ST (rc=$rc)"
status green_done decisive "DONE: premise $(jget "$RUN/decisive.json" "d['premise']['verdict']"), method $(jget "$RUN/decisive.json" "d['method']['verdict']")"
