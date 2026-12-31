#!/usr/bin/env bash
# Restart a running study controller with --resume after a re-plan (31 Dec 2026), on the VM, in the background:
#   nohup setsid bash scripts/study_restart_vm.sh <vm> > runs/study/<vm>/restart.log 2>&1 &
# Waits until the running step ends (a new END line), stops the old chain and controller, keeps the old study.json and
# stdout as *_r1, then runs the controller with --resume to the SAME deadline and writes CHAIN_DONE when it exits.
set -u
cd "$(dirname "$0")/.."
VM=$1; RUN=runs/study/$VM
say() { echo "$(date -u +%T) restart: $*" | tee -a $RUN/chain.log; }
CPID=$(pgrep -f "^bash scripts/study_chain.sh $VM " | head -1)
PPID_=$(pgrep -f "^python scripts/study_vm.py --vm $VM " | head -1)
DEADLINE=$(tr '\0' ' ' < /proc/$CPID/cmdline | awk '{print $4}')
[ -n "$CPID" ] && [ -n "$PPID_" ] && [ -n "$DEADLINE" ] || { say "FAILED: chain=$CPID controller=$PPID_ deadline=$DEADLINE"; exit 1; }
n0=$(grep -c " END " $RUN/stdout.log)
say "waiting for the running step to end (chain $CPID, controller $PPID_, deadline $(date -u -d @$DEADLINE +%T))"
for i in $(seq 1 450); do [ "$(grep -c " END " $RUN/stdout.log)" -gt "$n0" ] && break; sleep 2; done
kill -9 "$CPID"; kill -9 "$PPID_"; sleep 3
say "stopped after: $(grep " END " $RUN/stdout.log | tail -1 | cut -c1-120)"
cp $RUN/study.json $RUN/study_r1.json; mv $RUN/stdout.log $RUN/stdout_r1.log
export PATH="$HOME/.local/bin:$PATH" PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
source .venv/bin/activate
MAXMIN=$(( (DEADLINE - $(date +%s)) / 60 ))
say "controller resumed (hypothesis-first plan), max-minutes=$MAXMIN"
python scripts/study_vm.py --vm $VM --run $RUN --max-minutes "$MAXMIN" --resume $RUN/study_r1.json > $RUN/stdout.log 2>&1
echo "$(date -u +%T) controller exit rc=$? status=$(cat $RUN/status.txt 2>/dev/null)" >> $RUN/chain.log
echo "$(date -u +%T) CHAIN_DONE" >> $RUN/chain.log
