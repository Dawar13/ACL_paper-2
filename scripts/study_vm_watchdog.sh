#!/usr/bin/env bash
# VM-side safety net (user-approved 31 Dec 2026): pause THIS instance if the laptop guard has not deleted it in time.
#   JL_API_KEY=<from ssh stdin, env only> bash scripts/study_vm_watchdog.sh <instance_id> <job> <t0_epoch> <cap_min> [grace_min]
# Pauses at the earliest of: t0 + cap + grace; grace minutes after the chain log shows the finish mark; or (v5) the
# controller (laptop guard) not touching the heartbeat file for HB_MIN (10) minutes. A missing heartbeat file counts
# from the watchdog's start.
# Pausing stops GPU billing and keeps the disk, so the laptop can resume, copy and delete later.
# The key is never written to disk or to the log. JL_BIN overrides the jl binary (tests).
set -u
set +x
ID=$1; JOB=$2; T0=$3; CAP=$4; GRACE=${5:-15}
LOG=${WATCHDOG_LOG:-$HOME/watchdog.log}
CHAIN=${WATCHDOG_CHAIN:-$HOME/st/write-once/runs/study/$JOB/chain.log}
MARK=${DONE_MARK:-CHAIN_DONE}
TICK=${WATCHDOG_TICK:-30}
HB=${WATCHDOG_HB:-$HOME/heartbeat}
HB_MIN=${HB_MIN:-10}
START=$(date +%s)
export JL_NO_UPDATE_CHECK=1
say() { echo "$(date -u +%T) $*" >> "$LOG"; }
[ -n "${JL_API_KEY:-}" ] || { say "no key in the environment: watchdog not armed"; exit 2; }
JL=${JL_BIN:-}
if [ -z "$JL" ]; then
  for i in $(seq 1 40); do command -v uv >/dev/null || [ -x "$HOME/.local/bin/uv" ] && break; sleep 15; done
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1; }
  uv tool install -q jarvislabs==0.2.19 >/dev/null 2>&1 || uv tool install jarvislabs==0.2.19 >/dev/null 2>&1
  JL=$HOME/.local/bin/jl
fi
if "$JL" list --json >/dev/null 2>&1; then say "armed for instance $ID: auth ok"; else say "armed for instance $ID: auth check FAILED (rc $?)"; fi
LIMIT=$(( T0 + (CAP + GRACE) * 60 ))
done_at=0
while true; do
  now=$(date +%s)
  if [ $done_at = 0 ] && grep -q "$MARK" "$CHAIN" 2>/dev/null; then done_at=$now; say "chain finish seen; pause at $(date -u -d @$((now + GRACE*60)) +%T) unless deleted"; fi
  why=""
  [ $now -ge $LIMIT ] && why="cap + ${GRACE} min reached"
  [ $done_at -gt 0 ] && [ $now -ge $(( done_at + GRACE * 60 )) ] && why="${GRACE} min after the chain finished"
  hb=$(stat -c %Y "$HB" 2>/dev/null || echo "$START")
  [ "$hb" -lt "$START" ] && hb=$START
  [ $now -ge $(( hb + HB_MIN * 60 )) ] && why="controller silent for ${HB_MIN} min (heartbeat $(date -u -d @$hb +%T))"
  if [ -n "$why" ]; then
    for try in $(seq 1 10); do
      if "$JL" pause "$ID" -y >/dev/null 2>&1; then say "PAUSED instance $ID ($why), try $try"; exit 0; fi
      say "pause of $ID failed (try $try)"; sleep 60
    done
    say "pause of $ID failed 10 times"; exit 1
  fi
  sleep "$TICK"
done
