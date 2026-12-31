#!/usr/bin/env bash
# Create ONE 1xH200 VM for a study VM job, ship the repo bundle and data, start the chain (HF_TOKEN only over ssh stdin, never
# written to disk), and print "LAUNCHED <id> <ip> <t0>" for the laptop guard (started separately).
# Usage: bash scripts/study_launch_laptop.sh <vm> <vm_name> <cap_minutes> <ship_dir> [extras...]
# extras: *.tar -> runs/study/in/ ; *.tgz -> extracted at the repo root.
# ship_dir holds repo.bundle (branch study-v4) and data.tgz (data, data_b6, data_ctw, data_study).
set -u
JOB=$1; NAME=$2; CAP=$3; SHIP=$4; shift 4
ROOT=/c/Users/djtde/Downloads/write-once-acl27
OUT=$ROOT/xl_out/study/$JOB; mkdir -p "$OUT"
LOG=$OUT/launch.log
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -i $HOME/.ssh/id_ed25519"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
say() { echo "$(date -u +%T) $*" | tee -a "$LOG"; }
T0=$(date +%s)
say "creating $NAME for $JOB (cap $CAP min)"
CR=$(jl create --gpu H200 --vm --name "$NAME" --storage 150 -y --json 2>>"$LOG")
echo "$CR" >> "$LOG"
ID=$(echo "$CR" | python -c "import json,sys,re; t=sys.stdin.read(); m=re.search(r'\"machine_id\"\s*:\s*(\d+)', t); print(m.group(1) if m else '')")
[ -n "$ID" ] || { say "create FAILED"; exit 1; }
say "created instance $ID"
HOST=""
for i in $(seq 1 60); do
  HOST=$(jl list --json 2>/dev/null | python -c "
import json,sys
for x in json.load(sys.stdin):
    if str(x.get('machine_id')) == '$ID' and x.get('ssh_command') and x.get('status') == 'Running':
        print(x['ssh_command'].split('@')[-1].strip()); break")
  [ -n "$HOST" ] && break; sleep 10
done
[ -n "$HOST" ] || { say "no IP for $ID after 10 min: pausing"; jl pause "$ID" -y >> "$LOG" 2>&1; exit 1; }
for i in $(seq 1 60); do ssh $SSHO ubuntu@$HOST true 2>/dev/null && break; sleep 10; done
say "ssh ready at $HOST"
ok=0
for try in 1 2; do
  if timeout 900 scp -q $SSHO "$SHIP/repo.bundle" "$SHIP/data.tgz" "$@" ubuntu@$HOST: 2>>"$LOG"; then ok=1; break; fi
  say "upload failed (try $try)"
done
[ $ok = 1 ] || { say "upload failed twice: pausing $ID"; jl pause "$ID" -y >> "$LOG" 2>&1; exit 1; }
ADS=""
for f in "$@"; do ADS="$ADS $(basename "$f")"; done
timeout 300 ssh $SSHO ubuntu@$HOST "set -e; mkdir -p st && cd st && rm -rf write-once && git clone -q -b study-v4 ~/repo.bundle write-once \
  && cd write-once && tar xzf ~/data.tgz && for t in $ADS; do case \$t in \
     *.tar) mkdir -p runs/study/in; tar xf ~/\$t -C runs/study/in;; \
     *.tgz) tar xzf ~/\$t;; esac; done; git log --oneline -1; ls runs/study 2>/dev/null || true" >> "$LOG" 2>&1 || { say "unpack failed: pausing"; jl pause "$ID" -y >> "$LOG" 2>&1; exit 1; }
DEADLINE=$(( T0 + (CAP - 7) * 60 ))
timeout 60 ssh $SSHO ubuntu@$HOST "read -r HF_TOKEN; export HF_TOKEN; cd st/write-once && \
  nohup setsid bash scripts/study_chain.sh $JOB $DEADLINE </dev/null >/dev/null 2>&1 &" < "$HOME/.cache/huggingface/token"
# VM self-pause safety net (user-approved 31 Dec 2026): the Jarvis key goes over ssh stdin into one watchdog process's
# environment only (never to disk or logs); it pauses this instance at cap + 15 min, or 15 min after the chain finishes.
JPY="$APPDATA/uv/tools/jarvislabs/Scripts/python.exe"
"$JPY" -c "import sys; from jarvislabs.config import resolve_token as r; sys.stdout.buffer.write(((r() or '') + '\n').encode())" | \
  timeout 60 ssh $SSHO ubuntu@$HOST "read -r JL_API_KEY; [ -n \"\$JL_API_KEY\" ] || exit 9; export JL_API_KEY; \
  cd st/write-once && nohup setsid bash scripts/study_vm_watchdog.sh $ID $JOB $T0 $CAP 15 </dev/null >/dev/null 2>&1 &" \
  ; sleep 20; say "watchdog: $(ssh $SSHO ubuntu@$HOST 'tail -1 ~/watchdog.log 2>/dev/null || echo NOT STARTED' 2>&1)"
sleep 5
ssh $SSHO ubuntu@$HOST "cat st/write-once/runs/study/$JOB/chain.log" >> "$LOG" 2>&1
say "chain started; controller deadline $(date -u -d @$DEADLINE +%T)"
echo "LAUNCHED $ID $HOST $T0"
