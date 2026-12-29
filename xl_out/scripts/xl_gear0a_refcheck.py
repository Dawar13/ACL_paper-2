"""Gear 0a item 5 (CPU, FP32, real Qwen2.5-0.5B-Instruct): the batched shared-prefix scorer against the unbatched
full-sequence reference on real Russian supplied-fact items (both worlds, every relation, both held-out phrasings,
every candidate). PASS: argmax agreement 100% and max |difference| <= 1e-3 nats (logged before the run)."""
import json, os, random, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xl.data import Assets, load_facts  # noqa: E402
from xl.evaluate import items_for  # noqa: E402
from xl.modeling import cont_logprobs, load_model, load_tokenizer, reference_logprob  # noqa: E402

torch.set_num_threads(os.cpu_count())
torch.backends.cuda.matmul.allow_tf32 = False          # true FP32 on the GPU
torch.backends.cudnn.allow_tf32 = False
OUT = sys.argv[1] if len(sys.argv) > 1 else "runs/gear0a/refcheck.json"
tok = load_tokenizer(); A = Assets.load("data"); D = load_facts("data/facts_v2.jsonl", "D")[:200]
m = load_model(dtype=torch.float32).eval()
rng = random.Random(270129)
by_rel = {}
for f in D:
    by_rel.setdefault(f["relation"], []).append(f)
pick = [f for r in sorted(by_rel) for f in rng.sample(by_rel[r], 2)]           # 2 facts per relation = 12 facts
its = [it for w in "AB" for it in items_for(pick, A, tok, w, "ru", "ru", "heldout", "context")]
P = [it["prompt"] for it in its for c in it["cands"]]; Cn = [c for it in its for c in it["cands"]]
with torch.no_grad():
    lp, _ = cont_logprobs(m, P, Cn, tok.pad_token_id, share_prefix=True)
    lpp, _ = cont_logprobs(m, P, Cn, tok.pad_token_id, share_prefix=False, batch_tokens=4000)
    ref = torch.tensor([reference_logprob(m, p, c) for p, c in zip(P, Cn)])
lp, lpp = lp.float().cpu(), lpp.float().cpu()                 # reference is built on the CPU
d_sh, d_pl = (lp - ref).abs(), (lpp - ref).abs()
agree, pos = 0, 0
for it in its:
    K = len(it["cands"]); agree += int(lp[pos:pos + K].argmax() == ref[pos:pos + K].argmax()); pos += K
out = {"items": len(its), "sequences": len(P), "max_abs_diff_shared": float(d_sh.max()), "mean_abs_diff_shared": float(d_sh.mean()),
       "max_abs_diff_plain_batched": float(d_pl.max()), "argmax_agreement": f"{agree}/{len(its)}",
       "pass": agree == len(its) and float(d_sh.max()) <= 1e-3 and float(d_pl.max()) <= 1e-3}
out["device"] = str(next(m.parameters()).device)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"), indent=1)
print(json.dumps(out, indent=1))
