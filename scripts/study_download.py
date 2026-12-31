"""Download pinned model snapshots in order; writes runs/study/models/<key>.done when each is complete.
Usage (VM): python scripts/study_download.py q7 l8 ...   (HF_TOKEN from the environment for gated models)"""
import json
import os
import sys
import time

from huggingface_hub import snapshot_download

MODELS = {   # key: (id, revision) -- revisions read from the Hub API on 31 Dec 2026 (DECISIONS_LOG)
    "q7": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "l8": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
    "q15": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "q14": ("Qwen/Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"),
    "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71"),
    "q7base": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796"),
    "l8base": ("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"),
    "nllb": ("facebook/nllb-200-3.3B", "1a07f7d195896b2114afcb79b7b57ab512e7b43e"),
}
PATTERNS = {"mistral": ["*.json", "model-*.safetensors", "*.model", "tokenizer*"],
            "nllb": ["*.json", "*.bin", "*.model", "tokenizer*", "sentencepiece*"]}
os.makedirs("runs/study/models", exist_ok=True)
for key in sys.argv[1:]:
    mid, rev = MODELS[key]
    t0 = time.time()
    for attempt in (1, 2):
        try:
            p = snapshot_download(mid, revision=rev, allow_patterns=PATTERNS.get(key, ["*.json", "*.safetensors", "*.txt", "tokenizer*"]))
            break
        except Exception as e:  # noqa: BLE001
            print(key, "attempt", attempt, "failed:", repr(e)[:300], flush=True)
            p = None
    with open(f"runs/study/models/{key}.done", "w") as fh:
        json.dump({"key": key, "id": mid, "revision": rev, "path": p, "ok": p is not None,
                   "minutes": round((time.time() - t0) / 60, 2)}, fh)
    print(key, mid, rev, p, round((time.time() - t0) / 60, 2), "min", flush=True)
