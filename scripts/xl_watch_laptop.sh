#!/usr/bin/env bash
# Laptop-side watcher for the protocol v2 Phase 1 GPU run (the Jarvis credentials stay on the laptop).
#   bash scripts/xl_watch_laptop.sh <instance_id> <vm_ip> <t0_epoch_seconds> [cap_minutes=270]
# Every 60 s it reads runs/xl_v2/CHAIN_STATUS.json on the VM.
#   green_done            -> copy results (+ large files that fit), then PAUSE the instance
#   red_stopped / chain died / total time > cap
#                         -> stop the chain, copy results (+ large files that fit), then DESTROY the instance,
#                            but only if the results copy was verified; otherwise PAUSE and alert.
set -u
ID=$1; HOST=$2; T0=$3; CAP=${4:-270}
R=xlv2/write-once                                  # code + runs on the VM, relative to ~
OUT=/c/Users/djtde/Downloads/write-once-acl27/xl_out
RESERVE=$((1024*1024*1024))                        # keep 1 GB free on the laptop
SSH="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $HOME/.ssh/id_ed25519 ubuntu@$HOST"
export PYTHONUTF8=1
mkdir -p "$OUT"
LOG="$OUT/watch.log"
say() { echo "$(date -u +%T) $*" | tee -a "$LOG"; }
free_bytes() { df -B1 --output=avail /c | tail -1 | tr -d ' '; }

copy_results() {
  # Large files (> 100 MB) are listed with sha256 and size; everything else is streamed as one tarball.
  $SSH "cd $R && find runs/xl_v2 -type f -size +100M > runs/xl_v2/BIG.txt; \
        (while read f; do echo \"\$(sha256sum \"\$f\" | cut -c1-64) \$(stat -c %s \"\$f\") \$f\"; done < runs/xl_v2/BIG.txt) > runs/xl_v2/BIG_SHA256.txt; \
        tar czf /tmp/xl_results.tgz --exclude-from=runs/xl_v2/BIG.txt runs/xl_v2 scripts reports PROTOCOL_v2.md && \
        stat -c %s /tmp/xl_results.tgz && sha256sum /tmp/xl_results.tgz | cut -c1-64" > "$OUT/.remote_meta" 2>>"$LOG" || return 1
  local size sha; size=$(sed -n 1p "$OUT/.remote_meta"); sha=$(sed -n 2p "$OUT/.remote_meta")
  [ $(( $(free_bytes) - size )) -gt $RESERVE ] || { say "not enough laptop disk for results ($size bytes)"; return 1; }
  scp -q -o BatchMode=yes -i "$HOME/.ssh/id_ed25519" "ubuntu@$HOST:/tmp/xl_results.tgz" "$OUT/xl_results.tgz" || return 1
  [ "$(sha256sum "$OUT/xl_results.tgz" | cut -c1-64)" = "$sha" ] || { say "results checksum mismatch"; return 1; }
  tar xzf "$OUT/xl_results.tgz" -C "$OUT" || return 1
  say "results copied and verified ($size bytes, sha256 $sha)"
}

copy_big() {  # large files in listed order, while they fit above the reserve
  while read -r sha size f; do
    [ -n "${f:-}" ] || continue
    if [ $(( $(free_bytes) - size )) -gt $RESERVE ]; then
      mkdir -p "$OUT/$(dirname "$f")"
      if scp -q -o BatchMode=yes -i "$HOME/.ssh/id_ed25519" "ubuntu@$HOST:$R/$f" "$OUT/$f" && \
         [ "$(sha256sum "$OUT/$f" | cut -c1-64)" = "$sha" ]; then say "copied $f ($size bytes)"; else say "FAILED copying $f"; fi
    else
      say "skipped $f ($size bytes): laptop disk; sha256 kept in runs/xl_v2/BIG_SHA256.txt"
    fi
  done < "$OUT/runs/xl_v2/BIG_SHA256.txt"
}

copy_old() {  # Phase 1 (SMF) files on the VM disk, most important first; only before a destroy, while they fit
  local OLD=write-once-acl27/repo/write-once D="$OUT/phase1_vm"
  mkdir -p "$D"
  for p in runs/healed_main runs/grid/v2_main_t1000_lr0.03_ep8 runs/worlds/eval_A.pt runs/worlds/eval_B.pt \
           runs/worlds/calib#0_A.pt runs/worlds/calib#0_B.pt runs/healed_topk64 runs/grid/v2_topk64_t1000_lr0.03_ep8; do
    local size; size=$($SSH "cd $OLD && [ -e '$p' ] && du -sb '$p' | cut -f1" 2>/dev/null)
    [ -n "$size" ] || { say "phase1 $p: not on VM"; continue; }
    if [ $(( $(free_bytes) - size )) -gt $RESERVE ]; then
      $SSH "cd $OLD && find '$p' -type f -exec sha256sum {} +" > "$D/.sums" 2>>"$LOG"
      if $SSH "cd $OLD && tar cf - '$p'" 2>>"$LOG" | tar xf - -C "$D" && (cd "$D" && sha256sum -c --quiet .sums); then
        cat "$D/.sums" >> "$D/SHA256SUMS"; say "phase1 copied $p ($size bytes)"
      else say "phase1 FAILED copying $p"; fi
    else
      say "phase1 skipped $p ($size bytes): laptop disk"
      $SSH "cd $OLD && find '$p' -type f -exec sha256sum {} +" >> "$D/SKIPPED_SHA256SUMS" 2>>"$LOG"
    fi
  done
}

finish() {  # kind reason
  say "FINISH $1: $2"
  $SSH "pkill -f '^bash scripts/xl_phase1_gpu.sh' ; pkill -f '^python -m xl.run' ; true" 2>/dev/null
  if copy_results; then
    [ "$1" = green ] || copy_old          # Phase 1 SMF files first (smaller, not regenerable bit-exactly)
    copy_big                              # then large kit files (full-FT states can be regenerated from recipe + seed)
    if [ "$1" = green ]; then jl pause "$ID" -y >> "$LOG" 2>&1; say "instance PAUSED"
    else jl destroy "$ID" -y >> "$LOG" 2>&1; say "instance DESTROYED"; fi
  else
    jl pause "$ID" -y >> "$LOG" 2>&1; say "results copy FAILED: instance PAUSED instead of destroyed"; exit 2
  fi
  jl list 2>&1 | grep -E "$ID" | tee -a "$LOG"
  exit 0
}

fails=0
while true; do
  sleep 60
  el=$(( ($(date +%s) - T0) / 60 ))
  if [ $el -ge $CAP ]; then finish red "total GPU time cap reached (${el} min >= ${CAP} min)"; fi
  st=$($SSH "cat $R/runs/xl_v2/CHAIN_STATUS.json 2>/dev/null; echo; pgrep -fc '^bash scripts/xl_phase1_gpu.sh' || true" 2>/dev/null)
  if [ -z "$st" ]; then fails=$((fails+1)); say "ssh failed ($fails)"; [ $fails -ge 10 ] && { say "VM unreachable for 10 min"; exit 3; }; continue; fi
  fails=0
  state=$(echo "$st" | python -c "import sys,json; l=sys.stdin.read().splitlines(); print(json.loads(l[0])['state'] if l and l[0].startswith('{') else 'none')" 2>/dev/null)
  alive=$(echo "$st" | tail -1)
  case "$state" in
    green_done)  finish green "$(echo "$st" | head -1)";;
    red_stopped) finish red "$(echo "$st" | head -1)";;
    *) if [ "${alive:-0}" = 0 ]; then finish red "chain process not running (state=$state)"; fi;;
  esac
  [ $((el % 10)) -eq 0 ] && say "elapsed ${el} min, $(echo "$st" | head -1)"
done
