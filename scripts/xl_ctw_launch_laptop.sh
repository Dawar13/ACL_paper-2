#!/usr/bin/env bash
# Create ONE 1xH200 VM for a CTW job, ship the repo bundle and data, start the chain (HF_TOKEN only over ssh stdin, never
# written to disk), and print "LAUNCHED <id> <ip> <t0>" for the laptop guard (started separately).
# Usage: bash scripts/xl_ctw_launch_laptop.sh <job> <vm_name> <cap_minutes> <ship_dir> [extras...]
# extras: adapter_<arm>_<state>.tar -> runs/ctw/adapters/<arm>_<state>/ ; *.tgz -> extracted at the repo root.
# ship_dir holds repo.bundle (branch xl-v2) and data.tgz (data, data_b6, data_ctw).
set -u
JOB=$1; NAME=$2; CAP=$3; SHIP=$4; shift 4
ROOT=/c/Users/djtde/Downloads/write-once-acl27
OUT=$ROOT/xl_out/ctw/$JOB; mkdir -p "$OUT"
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
timeout 300 ssh $SSHO ubuntu@$HOST "set -e; mkdir -p ctw && cd ctw && rm -rf write-once && git clone -q -b xl-v2 ~/repo.bundle write-once \
  && cd write-once && tar xzf ~/data.tgz && for t in $ADS; do case \$t in \
     adapter_*.tar) n=\${t#adapter_}; n=\${n%.tar}; mkdir -p runs/ctw/adapters/\$n; tar xf ~/\$t -C runs/ctw/adapters/\$n;; \
     *.tgz) tar xzf ~/\$t;; esac; done; git log --oneline -1; ls runs/ctw runs/ctw/adapters 2>/dev/null || true" >> "$LOG" 2>&1 || { say "unpack failed: pausing"; jl pause "$ID" -y >> "$LOG" 2>&1; exit 1; }
DEADLINE=$(( T0 + (CAP - 7) * 60 ))
timeout 60 ssh $SSHO ubuntu@$HOST "read -r HF_TOKEN; export HF_TOKEN; cd ctw/write-once && \
  nohup setsid bash scripts/xl_ctw_chain.sh $JOB $DEADLINE </dev/null >/dev/null 2>&1 &" < "$HOME/.cache/huggingface/token"
sleep 5
ssh $SSHO ubuntu@$HOST "cat ctw/write-once/runs/ctw/$JOB/chain.log" >> "$LOG" 2>&1
say "chain started; controller deadline $(date -u -d @$DEADLINE +%T)"
echo "LAUNCHED $ID $HOST $T0"
