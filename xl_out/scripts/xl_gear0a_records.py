"""Gear 0a (CPU): recompute the parent's preflight records (D[:200], held-out phrasings) with every candidate
score kept, so the 31-minute GPU aggregates can be audited per record. Also the parent's no-context (closed)
predictions for the default-answer check. FP32 on CPU, same prompts, labels and scorer as the kit."""
import argparse, json, os, sys, time
import torch
from xl.data import Assets, load_facts
from xl.modeling import load_model, load_tokenizer
import functools
import xl.evaluate as XE
from xl.evaluate import items_for, score_items

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--langs", default="en,de,ru,hi")
ap.add_argument("--out", default="runs/gear0a/parent_records.jsonl")
ap.add_argument("--closed-langs", default="ru")
ap.add_argument("--batch-tokens", type=int, default=4000)
a = ap.parse_args()
XE.cont_logprobs = functools.partial(XE.cont_logprobs, batch_tokens=a.batch_tokens)   # CPU speed only; same scores
torch.set_num_threads(os.cpu_count())
tok = load_tokenizer(); A = Assets.load("data"); D = load_facts("data/facts_v2.jsonl", "D")[:a.n]
m = load_model(dtype=torch.float32).eval()
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, "w", encoding="utf-8") as f:
    for l in a.langs.split(","):
        for cond, worlds in (("context", "AB"),) + ((("closed", "A"),) if l in a.closed_langs.split(",") else ()):
            for w in worlds:
                t = time.time()
                its = items_for(D, A, tok, w, l, l, "heldout", cond)
                with torch.no_grad():
                    rows = score_items(m, tok, its, keep_scores=True)
                for it, r in zip(its, rows):
                    r["prompt_len"] = len(it["prompt"]); r["cand_lens"] = [len(c) - 1 for c in it["cands"]]; r["sem"] = it["sem"]
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                acc = 100 * sum(r["correct"] for r in rows) / len(rows)
                print(f"{l} {cond} {w}: {acc:.2f}% of {len(rows)} ({time.time() - t:.0f}s)", flush=True)
