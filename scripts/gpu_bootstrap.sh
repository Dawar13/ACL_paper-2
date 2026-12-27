#!/usr/bin/env bash
# One-shot setup + Phase 1 launch on the H200 VM. Run from the repo root after copying the repo (with data/).
#   bash scripts/gpu_bootstrap.sh            # setup, checks, then the full Phase 1 run (resumable)
# Everything after setup runs under nohup; follow with:  tail -f runs/phase1_gpu.log
set -euo pipefail
cd "$(dirname "$0")/.."

nvidia-smi
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 \
  || python -m pip install -q torch   # fallback: default wheel for this driver
python -m pip install -q -r requirements-gpu.txt
python - <<'EOF'
import torch; assert torch.cuda.is_available(), "CUDA not available"
print("torch", torch.__version__, "|", torch.cuda.get_device_name(0), "|", round(torch.cuda.get_device_properties(0).total_memory/2**30), "GB")
EOF

# data integrity: must match the hashes produced on the laptop
( cd data && sha256sum -c --quiet SHA256SUMS ) && echo "data checksums OK"

# pre-download the model once (all concurrent jobs then read the local cache)
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'))"

# fast checks on the GPU box before spending GPU time
python -m pytest -q tests/

git init -q 2>/dev/null || true
git add -A && git commit -qm "Phase 1 GPU run start" 2>/dev/null || true
git tag -f phase1-gpu-start >/dev/null 2>&1 || true

mkdir -p runs
nohup python scripts/phase1_gpu.py --max_par ${MAX_PAR:-10} > runs/phase1_gpu.log 2>&1 &
echo "launched PID $!  ->  tail -f runs/phase1_gpu.log"
