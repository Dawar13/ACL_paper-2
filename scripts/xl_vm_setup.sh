#!/usr/bin/env bash
# Runs on the GPU VM after ~/xlv2/write-once has been extracted from the laptop archive.
# Reuses the Phase 1 venv (Python 3.12, torch 2.11.0 cu128, transformers 5.12.1), adds the pinned kit packages,
# checks the GPU and the data checksums, runs the 12 kit tests, then starts the Phase 1 chain in the background.
set -euo pipefail
cd "$(dirname "$0")/.."
OLD=$HOME/write-once-acl27/repo/write-once/.venv
[ -e .venv ] || ln -s "$OLD" .venv
source .venv/bin/activate
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
UV=$(command -v uv || echo "$HOME/.local/bin/uv")     # the Phase 1 venv was made by uv and has no pip
"$UV" pip install --python .venv/bin/python -q -r requirements-gpu.txt
python - <<'EOF'
import torch, transformers, peft, datasets
assert torch.cuda.is_available(), "no CUDA"
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0),
      "transformers", transformers.__version__, "peft", peft.__version__, "datasets", datasets.__version__)
EOF
sha256sum -c data/XL_SHA256SUMS --quiet && echo "data checksums OK"
python -c "
from huggingface_hub import snapshot_download
from xl import config as C
print('qwen', snapshot_download(C.MODEL_ID, revision=C.MODEL_REV))
from xl.pivot import NLLB_ID, NLLB_REV
print('nllb', snapshot_download(NLLB_ID, revision=NLLB_REV))
"
rm -f runs/xl_v2/LOCK
python -m xl.run test
echo "SETUP OK (start the chain with: setsid nohup bash scripts/xl_phase1_gpu.sh > runs_chain_stdout.log 2>&1 < /dev/null &)"
