#!/usr/bin/env bash
# Laptop guard for one CTW VM (the Jarvis credentials stay on the laptop). One guard per VM.
#   [ADAPTERS=1] bash scripts/xl_ctw_guard_laptop.sh <instance_id> <vm_ip> <t0_epoch_seconds> <job> <cap_minutes>
# Every 60 s it reads runs/ctw/<job>/chain.log on the VM.
#  - On CHAIN_DONE, or billed time >= cap: copy the small files (result JSON, compressed predictions, logs, configs, git
#    bundle), verify every sha256 (5-minute timeout per file, two tries). All copied -> destroy ONLY this instance and confirm it is gone; any file failed
#    twice -> PAUSE it instead. VM unreachable for 10 minutes -> pause.
# The controller stops itself at its own --max-minutes; the guard does not kill processes.
set -u
ID=$1; HOST=$2; T0=$3; JOB=$4; CAP=$5
R=ctw/write-once
OUT=/c/Users/djtde/Downloads/write-once-acl27/xl_out/ctw/$JOB
SSHO="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -i $HOME/.ssh/id_ed25519"
SSH="ssh $SSHO ubuntu@$HOST"
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
mkdir -p "$OUT"
LOG="$OUT/guard.log"
say() { echo "$(date -u +%T) $*" | tee -a "$LOG"; }
RUN=runs/ctw/$JOB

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
  # small archive: no weights and no edit deltas (deltas are regenerated from code and seeds; their sha256 are in the
  # result JSON). Kept: the R0.6 neuron attribution (neurons.pt) and CTW-LoRA adapters of one model (ADAPTERS=1).
  $SSH "cd $R && mkdir -p /tmp/out && rm -f /tmp/out/* && \
        git bundle create /tmp/out/repo.bundle --all >/dev/null 2>&1; \
        tar czf /tmp/out/ctw_${JOB}.tgz --exclude='*.safetensors' --exclude='*.bin' --exclude='$RUN/deltas' \
            --exclude='$RUN/states' --exclude='$RUN/rpw_regen/*/states' --exclude='$RUN/cov' $RUN && \
        (find $RUN -name '*.safetensors' -printf '%s %p\n' 2>/dev/null > /tmp/out/STATES_LIST.txt; true) && \
        if [ '${ADAPTERS:-0}' = 1 ]; then for d in $RUN/states/CTW-LoRA/P??; do \
          [ -f \$d/adapter_model.safetensors ] || continue; tar cf /tmp/out/adapter_CTW-LoRA_\$(basename \$d).tar -C \$d . ; done; fi; \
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
  st=$($SSH "cd $R && tail -2 $RUN/chain.log 2>/dev/null; echo '|'; cat $RUN/status.txt 2>/dev/null; echo '|'; python3 -c \"import json;d=json.load(open('$RUN/'+('r0.json' if '$JOB'.startswith('r0') else 'r1.json')));print(d['timeline'][-1]['what'][:160])\" 2>/dev/null" 2>/dev/null)
  if [ -z "$st" ]; then fails=$((fails+1)); say "ssh failed ($fails)"
    [ $fails -ge 10 ] && { say "VM unreachable for 10 min: pausing"; jl pause "$ID" -y >> "$LOG" 2>&1; echo PAUSED > "$OUT/GUARD_DONE"; exit 3; }
    continue; fi
  fails=0
  echo "$st" | tr '\n' ' ' > "$OUT/last_status.txt"
  if echo "$st" | grep -q "${DONE_MARK:-CHAIN_DONE}"; then finish "chain finished: $(echo "$st" | tr '\n' ' ' | cut -c1-300)"; fi
  [ $((el % 10)) -eq 0 ] && say "elapsed ${el} min | $(echo "$st" | tr '\n' ' ' | cut -c1-250)"
done
