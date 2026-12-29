#!/usr/bin/env bash
# Fresh Jarvis VM (28 Dec, gears): Python 3.12 venv via uv, the exact laptop package versions, GPU check, data
# checksums, pinned model snapshots. Does not start the chain.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; }
export PATH="$HOME/.local/bin:$PATH"
export PYTHONUTF8=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false
[ -x .venv/bin/python ] || uv venv -q -p 3.12 .venv
source .venv/bin/activate
uv pip install -q torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -q -r requirements-gpu.txt
python - <<'PY'
import torch, transformers, peft
assert torch.cuda.is_available(), "no CUDA"
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0),
      round(torch.cuda.get_device_properties(0).total_memory / 2**30), "GB | transformers", transformers.__version__, "| peft", peft.__version__)
PY
( cd data && sha256sum -c --quiet XL_SHA256SUMS ) && echo "data checksums OK"
python - <<'PY'
from huggingface_hub import snapshot_download
from xl import config as C
from xl.pivot import NLLB_ID, NLLB_REV
print("qwen", snapshot_download(C.MODEL_ID, revision=C.MODEL_REV))
print("nllb", snapshot_download(NLLB_ID, revision=NLLB_REV))
PY
mkdir -p runs/xl_v2 && rm -f runs/xl_v2/LOCK
echo "SETUP OK"
