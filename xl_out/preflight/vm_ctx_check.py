"""GPU check before Stage 1: parent supplied-context accuracy on D[:200] (Gate A needs >= 90 in en/ru/hi),
shared vs plain scoring agreement and speed, and a CUDA reference check of the scorer."""
import collections, json, time, torch
from xl import config as C
from xl.data import Assets, load_facts
from xl.modeling import load_model, load_tokenizer, reference_logprob, cont_logprobs
import xl.modeling as XM
from xl.evaluate import run_facts, items_for
tok = load_tokenizer(); A = Assets.load("data"); D = load_facts("data/facts_v2.jsonl", "D")
m = load_model()
out = {}
for l in ("en", "de", "ru", "hi"):
    for w in "AB":
        t = time.time(); rows = run_facts(m, tok, D[:200], A, w, l, l, "heldout", "context"); dt = time.time() - t
        acc = 100 * sum(r["correct"] for r in rows) / len(rows)
        per = collections.defaultdict(list)
        for r in rows:
            per[r.get("relation") or r.get("rel") or "?"].append(r["correct"])
        out[f"{l}{w}"] = acc
        print(f"ctx {l} {w}: {acc:.1f}% of {len(rows)} ({dt:.1f}s)", {k: round(100 * sum(v) / len(v)) for k, v in per.items()}, flush=True)
# shared vs plain agreement on a closed-set batch (Hindi, world A)
its = items_for(D[:100], A, tok, "A", "hi", "hi", "heldout")
P = [it["prompt"] for it in its for c in it["cands"]]; Cn = [c for it in its for c in it["cands"]]
torch.cuda.synchronize(); t = time.time(); a, _ = cont_logprobs(m, P, Cn, tok.pad_token_id, share_prefix=False); torch.cuda.synchronize(); tp = time.time() - t
torch.cuda.synchronize(); t = time.time(); b, _ = cont_logprobs(m, P, Cn, tok.pad_token_id, share_prefix=True); torch.cuda.synchronize(); ts = time.time() - t
print(f"scoring {len(P)} seqs: plain {tp:.2f}s shared {ts:.2f}s, max |diff| {float((a - b).abs().max()):.4f}, mean {float((a - b).abs().mean()):.5f}")
# argmax agreement per item
k = 0; agree = 0
for it in its:
    n = len(it["cands"]); agree += int(a[k:k + n].argmax() == b[k:k + n].argmax()); k += n
print(f"argmax agreement {agree}/{len(its)}")
ref = [reference_logprob(m, P[i], Cn[i]) for i in range(0, 200, 20)]
print("plain vs fp32-head full-seq reference (bf16 body):", [round(float(a[i]) - r, 3) for i, r in zip(range(0, 200, 20), ref)])
json.dump(out, open("runs/xl_v2_ctx_check.json", "w"))
