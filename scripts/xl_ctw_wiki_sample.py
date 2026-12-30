"""Materialise MEMIT's 100k-document Wikipedia sample (xl.editors.wiki_sample) to a jsonl, once per VM.
Runs in the background during setup (network/CPU only); covariance code waits for <out>.done.
Usage: python scripts/xl_ctw_wiki_sample.py <out.jsonl> [n]"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xl import editors as E  # noqa: E402

out = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 100_000
t0 = time.time()
tmp = out + ".tmp"
k = 0
with open(tmp, "w", encoding="utf-8") as fh:
    for t in E.wiki_sample(n=n, log=lambda *x: print(*x, flush=True)):
        fh.write(json.dumps(t, ensure_ascii=False) + "\n")
        k += 1
os.replace(tmp, out)
with open(out + ".done", "w") as fh:
    fh.write(json.dumps({"n": k, "minutes": round((time.time() - t0) / 60, 2)}) + "\n")
print("done", k, round((time.time() - t0) / 60, 2), "min", flush=True)
