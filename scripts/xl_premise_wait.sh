#!/usr/bin/env bash
# Laptop: wait until the decisive premise exists on the VM, copy it (small file), print the numbers.
#   bash scripts/xl_premise_wait.sh <vm_ip>
set -u
HOST=$1; R=xlv2/write-once; OUT=/c/Users/djtde/Downloads/write-once-acl27/xl_out/decisive
O="-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o BatchMode=yes -o ConnectTimeout=20 -i $HOME/.ssh/id_ed25519"
mkdir -p "$OUT"
for i in $(seq 1 200); do
  if ssh $O ubuntu@$HOST "test -f $R/runs/xl_v2/decisive_premise.json" 2>/dev/null; then
    timeout 120 scp -q $O "ubuntu@$HOST:$R/runs/xl_v2/decisive_premise.json" "ubuntu@$HOST:$R/runs/xl_v2/decisive.json" "$OUT/" && \
      PYTHONUTF8=1 python scripts/xl_decisive_summary.py "$OUT" && exit 0
  fi
  st=$(ssh $O ubuntu@$HOST "cat $R/runs/xl_v2/CHAIN_STATUS.json" 2>/dev/null)
  case "$st" in *red_stopped*|*green_done*) echo "chain ended before the premise: $st"; exit 1;; esac
  sleep 60
done
echo "timed out waiting for the premise"; exit 1
