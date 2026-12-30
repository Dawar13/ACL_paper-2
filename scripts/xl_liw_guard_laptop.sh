#!/usr/bin/env bash
# Laptop guard for one LIW VM (the Jarvis credentials stay on the laptop). One guard per VM.
#   bash scripts/xl_liw_guard_laptop.sh <instance_id> <vm_ip> <t0_epoch_seconds> <r0q15|r0big|r1b> <cap_minutes>
# Every 60 s it reads runs/liw/<job>/chain.log on the VM.
#  - r0q15: at RUNG0_DONE it copies rung0.json (sha256 checked) to the laptop and writes RUNG0_FETCHED, so r1-b can start.
#  - On CHAIN_DONE, or billed time >= cap: copy the small files (liw.json, compressed predictions, logs, configs, git
#    bundle) and the 1.5B adapters of LIW, BN-S2 and OCD-S2 (one archive per state), verify every sha256 (5-minute
#    timeout per file, two tries). All copied -> destroy ONLY this instance and confirm it is gone; any file failed
#    twice -> PAUSE it instead. VM unreachable for 10 minutes -> pause.
# The controller stops itself at its own --max-minutes; the guard does not kill processes.
set -u
ID=$1; HOST=$2; T0=$3; JOB=$4; CAP=$5
R=liw/write-once
OUT=/c/Users/djtde/Downloads/write-once-acl27/xl_out/liw/$JOB
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -i $HOME/.ssh/id_ed25519"
SSH="ssh $SSHO ubuntu@$HOST"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
mkdir -p "$OUT"
LOG="$OUT/guard.log"
say() { echo "$(date -u +%T) $*" | tee -a "$LOG"; }
RUN=runs/liw/$JOB

fetch1() {   # fetch1 <remote path> <local name>: two tries, sha256 checked
  local rsha; rsha=$($SSH "sha256sum $R/$1 | cut -c1-64" 2>/dev/null)
  for try in 1 2; do
    if timeout 300 scp -q $SSHO "ubuntu@$HOST:$R/$1" "$OUT/$2" && [ -n "$rsha" ] && [ "$(sha256sum "$OUT/$2" | cut -c1-64)" = "$rsha" ]; then
      say "copied $2 (sha256 ok, try $try)"; return 0; fi
    say "copy of $2 failed (try $try)"
  done
  return 1
}

pack() {
  # small archive (no weights) + one archive per adapter state of LIW, BN-S2 (r1b) and the regenerated OCD-S2
  $SSH "cd $R && mkdir -p /tmp/out && rm -f /tmp/out/* && \
        git bundle create /tmp/out/repo.bundle --all >/dev/null 2>&1; \
        tar czf /tmp/out/liw_${JOB}.tgz --exclude='*.safetensors' --exclude='*.pt' --exclude='*.bin' $RUN && \
        (find $RUN -name '*.safetensors' -printf '%s %p\n' 2>/dev/null > /tmp/out/STATES_LIST.txt; true) && \
        for d in $RUN/states/LIW/P?? $RUN/states/BN-S2/P?? $RUN/rpw_regen/OCD-S2/states/OCD-S2/P??; do \
          [ -f \$d/adapter_model.safetensors ] || continue; \
          n=\$(echo \$d | sed -E 's#.*/(LIW|BN-S2|OCD-S2)/(P[12][AB])\$#\1_\2#'); \
          tar cf /tmp/out/adapter_\$n.tar -C \$d . ; done; \
        cd /tmp/out && sha256sum * > /tmp/SHA256SUMS && cat /tmp/SHA256SUMS && du -cb * | tail -1" > "$OUT/.remote_sums" 2>>"$LOG"
}

finish() {
  say "FINISH: $1"
  ok=1
  if pack; then
    say "packed: $(tail -1 "$OUT/.remote_sums")"
    while read -r sha f; do
      case "$sha" in [0-9a-f]*) ;; *) continue;; esac
      [ ${#sha} -eq 64 ] || continue
      got=0
      for try in 1 2; do
        if timeout 300 scp -q $SSHO "ubuntu@$HOST:/tmp/out/$f" "$OUT/$f" && [ "$(sha256sum "$OUT/$f" | cut -c1-64)" = "$sha" ]; then
          say "copied $f ($(stat -c %s "$OUT/$f") bytes, sha256 ok, try $try)"; got=1; break
        else say "copy of $f failed (try $try)"; fi
      done
      [ $got = 1 ] || ok=0
    done < "$OUT/.remote_sums"
    grep -E '^[0-9a-f]{64} ' "$OUT/.remote_sums" > "$OUT/SHA256SUMS"
    ( cd "$OUT" && sha256sum -c SHA256SUMS >> "$LOG" 2>&1 ) || ok=0
  else
    say "packing on the VM FAILED"; ok=0
  fi
  if [ $ok = 1 ]; then
    jl destroy "$ID" -y >> "$LOG" 2>&1; say "destroy requested for $ID"
    sleep 30
    if jl list --json 2>/dev/null | grep -q "\"machine_id\": *$ID[,}]"; then say "instance $ID still listed after destroy"; jl list 2>&1 | grep -E "$ID" | tee -a "$LOG"
    else say "instance $ID no longer listed: billing stopped"; fi
  else
    jl pause "$ID" -y >> "$LOG" 2>&1; say "a copy failed twice: instance $ID PAUSED (not deleted)"
  fi
  say "billed minutes (creation to finish): $(( ($(date +%s) - T0) / 60 ))"
  echo DONE > "$OUT/GUARD_DONE"
  exit 0
}

fails=0
while true; do
  sleep 60
  el=$(( ($(date +%s) - T0) / 60 ))
  [ $el -ge $CAP ] && finish "billed time cap reached (${el} min >= ${CAP} min)"
  st=$($SSH "cd $R && tail -2 $RUN/chain.log 2>/dev/null; echo '|'; cat $RUN/status.txt 2>/dev/null; echo '|'; python3 -c \"import json;d=json.load(open('$RUN/liw.json'));print(d['timeline'][-1]['what'][:160])\" 2>/dev/null" 2>/dev/null)
  if [ -z "$st" ]; then fails=$((fails+1)); say "ssh failed ($fails)"
    [ $fails -ge 10 ] && { say "VM unreachable for 10 min: pausing"; jl pause "$ID" -y >> "$LOG" 2>&1; echo PAUSED > "$OUT/GUARD_DONE"; exit 3; }
    continue; fi
  fails=0
  echo "$st" | tr '\n' ' ' > "$OUT/last_status.txt"
  if [ "$JOB" = r0q15 ] && [ ! -f "$OUT/RUNG0_FETCHED" ] && $SSH "grep -q RUNG0_DONE $R/$RUN/chain.log" 2>/dev/null; then
    if fetch1 "$RUN/rung0.json" rung0.json; then echo "$(date -u +%T)" > "$OUT/RUNG0_FETCHED"; say "RUNG0 fetched at ${el} min"
    else say "rung0.json fetch failed twice (will retry next poll)"; fi
  fi
  if echo "$st" | grep -q CHAIN_DONE; then finish "chain finished: $(echo "$st" | tr '\n' ' ' | cut -c1-300)"; fi
  [ $((el % 10)) -eq 0 ] && say "elapsed ${el} min | $(echo "$st" | tr '\n' ' ' | cut -c1-250)"
done
