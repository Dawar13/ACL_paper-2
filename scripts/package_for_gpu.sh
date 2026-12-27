#!/usr/bin/env bash
# Laptop side: freeze the data with checksums and pack everything the GPU VM needs into one archive.
# On the VM:  tar xzf write-once-phase1.tar.gz && cd write-once-acl27/repo/write-once && bash scripts/gpu_bootstrap.sh
set -euo pipefail
cd "$(dirname "$0")/.."                      # repo/write-once
( cd data && sha256sum facts.jsonl labels.json pools.json templates_*.json heal_text.jsonl \
    background_text.jsonl heldout_text.jsonl > SHA256SUMS )
cd ../..                                     # write-once-acl27
OUT="${1:-../write-once-phase1.tar.gz}"
tar czf "$OUT" --exclude='.venv' --exclude='runs' --exclude='results' --exclude='__pycache__' \
    --exclude='.pytest_cache' --exclude='*.pt' -C .. "$(basename "$PWD")"
echo "packed $OUT ($(du -h "$OUT" | cut -f1)); data checksums in repo/write-once/data/SHA256SUMS"
