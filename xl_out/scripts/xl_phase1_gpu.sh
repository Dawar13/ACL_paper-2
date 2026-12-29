#!/usr/bin/env bash
# Gears on the GPU VM (owner decision 28 Dec). One controller, one GPU job at a time. Continues ONLY on PASS.
#   setsid nohup bash scripts/xl_phase1_gpu.sh <instance_created_epoch> > runs_chain_stdout.log 2>&1 < /dev/null &
# Gear 0a (VM part: tests + scorer check) -> Gear 0b (checks, selection, confirmation) -> [non-PASS: 1.5B
# supplied-fact check + cost, stop] -> profile -> Stage 1 -> Stage 2 (Gate A) -> budget check -> Stage 3 (Gate B).
# Writes runs/xl_v2/CHAIN_STATUS.json for the laptop watcher: state running | green_done | red_stopped.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1          # models were downloaded by xl_vm_setup.sh
T0=${1:?epoch seconds the budget counts from}; BUDGET=${2:-330}; RESERVE=6     # RESERVE: copy + pause after the chain
RUN=runs/xl_v2
mkdir -p "$RUN"
LOG="$RUN/chain.log"
status() {
  printf '{"state": "%s", "stage": "%s", "status": "%s", "time": "%s", "billed_min": %s}\n' "$1" "$2" "$3" \
    "$(date -u +%FT%TZ)" "$(( ($(date +%s) - T0) / 60 ))" > "$RUN/CHAIN_STATUS.json.tmp"
  mv "$RUN/CHAIN_STATUS.json.tmp" "$RUN/CHAIN_STATUS.json"
  echo "[$(date -u +%T)] state=$1 stage=$2 status=$3 billed=$(( ($(date +%s) - T0) / 60 ))min" | tee -a "$LOG"
}
jget() { python -c "import json,sys; d=json.load(open('$1')); print($2)" 2>/dev/null || echo MISSING; }
gate() { jget "$RUN/decisions.json" "d.get('gates',{}).get('$1',{}).get('status','MISSING')"; }
stop_red() { status red_stopped "$1" "$2"; python -m xl.run report >> "$LOG" 2>&1; exit 1; }

# Gear 0a, VM part (owner choice 28 Dec): the full test suite on the VM CPU (GPU hidden) and the scorer reference
# check (FP32 on the GPU) must both pass before Gear 0b starts.
if [ "$(jget "$RUN/gear0.json" "d['status']")" = PASS ]; then
  echo "[$(date -u +%T)] Gear 0 PASS carried in ($RUN/gear0.json): parent qualification done, starting at the profile" | tee -a "$LOG"
else
if [ "$(jget "$RUN/gear0a.json" "d['status']")" = PASS ]; then
  echo "[$(date -u +%T)] Gear 0a PASS carried in from the laptop CPU run ($RUN/gear0a.json)" | tee -a "$LOG"
else
status running gear0a -
( HF_HUB_OFFLINE=0 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 timeout -s KILL 15m python -m pytest -q tests/ > "$RUN/tests.log" 2>&1; echo $? > "$RUN/tests.rc" ) &
TESTS=$!
timeout -s KILL 8m python scripts/xl_gear0a_refcheck.py "$RUN/gear0a_refcheck.json" >> "$LOG" 2>&1
wait $TESTS
G0A=$(python - <<'PY'
import json
r = json.load(open("runs/xl_v2/gear0a_refcheck.json")) if __import__("os").path.exists("runs/xl_v2/gear0a_refcheck.json") else {}
t = open("runs/xl_v2/tests.rc").read().strip() if __import__("os").path.exists("runs/xl_v2/tests.rc") else "missing"
st = "PASS" if (t == "0" and r.get("pass") is True) else "FAIL"
json.dump({"status": st, "tests_rc": t, "refcheck": r}, open("runs/xl_v2/gear0a.json", "w"), indent=1)
print(st)
PY
)
[ "$G0A" = PASS ] || stop_red gear0a "Gear 0a $G0A (tests rc=$(cat $RUN/tests.rc 2>/dev/null), refcheck in $RUN/gear0a_refcheck.json)"
fi

status running gear0b_checks -
timeout -s KILL 5m python scripts/xl_gear0b_checks.py >> "$LOG" 2>&1 || stop_red gear0b_checks "phrasing/label checks failed (rc=$?)"
status running gear0b -
timeout -s KILL 13m python scripts/xl_gear0b_gpu.py --max-minutes 12 >> "$LOG" 2>&1; rc=$?
G0=$(jget "$RUN/gear0b.json" "d['status']")
if [ $rc != 0 ] || [ "$G0" != PASS ]; then
  status running gear0b_1.5B "Gear 0b $G0"
  HF_HUB_OFFLINE=0 timeout -s KILL 11m python scripts/xl_gear0b_gpu.py --max-minutes 10 \
      --model Qwen/Qwen2.5-1.5B-Instruct --confirm-only >> "$LOG" 2>&1
  stop_red gear0b "Gear 0b $G0 (rc=$rc); 1.5B supplied-fact check run, stopping as the owner decision says"
fi
fi

status running profile -
timeout -s KILL 12m python -m xl.run profile --max-minutes 10 --execute >> "$LOG" 2>&1; rc=$?
if [ $rc != 0 ]; then
  # owner decision: report before Stage 3 if it will not fit; Stages 1-2 run when their own forecasts fit their caps
  OK12=$(jget "$RUN/forecast.json" "d['fits']['stage1'] and d['fits']['stage2']")
  [ "$OK12" = True ] || stop_red profile "profile rc=$rc (error, or a Stage 1/2 forecast exceeds its cap)"
  echo "[$(date -u +%T)] Stage 3 forecast $(jget "$RUN/forecast.json" "d['forecast_min']['stage3']") min exceeds its cap; Stages 1-2 proceed, Stage 3 is checked again before it starts" | tee -a "$LOG"
fi

status running stage1 -
timeout -s KILL 117m python -m xl.run stage1 --max-minutes 115 --execute >> "$LOG" 2>&1; rc=$?
A=$(gate A); [ $rc = 0 ] && [ "$A" = PASS ] || stop_red stage1 "Gate A $A (rc=$rc)"

status running stage2 -
timeout -s KILL 47m python -m xl.run stage2 --max-minutes 45 --execute >> "$LOG" 2>&1; rc=$?
A=$(gate A); [ $rc = 0 ] && [ "$A" = PASS ] || stop_red stage2 "Gate A $A (rc=$rc)"

# Stage 3 must fit in what remains of the budget's billed minutes (owner decision): report before starting otherwise
LEFT=$(( BUDGET - ($(date +%s) - T0) / 60 - RESERVE ))
F3=$(jget "$RUN/forecast.json" "d['forecast_min']['stage3']")
CAP3=$(python -c "print(int(min(${STAGE3_CAP:-160}, $LEFT)))")    # STAGE3_CAP only by owner decision
python -c "import sys; sys.exit(0 if float('$F3') <= $CAP3 else 1)" 2>/dev/null || \
  stop_red stage3_budget "Stage 3 forecast ${F3} min does not fit: ${LEFT} min left of ${BUDGET} (cap used ${CAP3})"
status running stage3 "cap ${CAP3} min, forecast ${F3} min"
timeout -s KILL $((CAP3 + 2))m python -m xl.run stage3 --max-minutes $CAP3 --execute >> "$LOG" 2>&1; rc=$?
B=$(gate B); [ $rc = 0 ] && [ "$B" = PASS ] || stop_red stage3 "Gate B $B (rc=$rc)"

python -m xl.run report >> "$LOG" 2>&1
status green_done stage3 "Gate B PASS"
