"""Reader non-finite diagnosis (owner go-ahead 29 Dec 2026, ACL27_PAPER_PLAN.md section 8.1). GPU, read-only except one
optimizer step on a throw-away reader. Replays step 1 of R1_single / Russian exactly as train_reader ran it in the
decisive run (same schedule, same locality sample, same calibration states found under the first session's code hash).

Reports, for the answer term and the locality term back-propagated separately: the loss, every non-finite gradient
(parameter and site) and max |grad|; reader parameter dtypes; the locality term on each single unpadded sequence;
-inf / NaN in the KL inputs; non-finite forward activations at valid and at padding positions; and whether the
parent without any adapter reproduces it. Usage (repo root, on the VM):
  python scripts/xl_reader_diag.py --run runs/xl_v2 --code 59e9d11c0a94 --out runs/xl_v2/reader_diag.json"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
import traceback
import warnings

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xl import config as C                                                     # noqa: E402
from xl.data import Assets, load_facts                                          # noqa: E402
from xl.modeling import autocast, body_head, device, layers, load_tokenizer     # noqa: E402
from xl.reader import (LoraBank, Reader, _locality, _student_scores, build_items, ctx_seqs,  # noqa: E402
                       make_schedule)
from xl.stages import _background                                               # noqa: E402
from xl.writers import stable_seed                                              # noqa: E402

RECIPE = {"lr": 2e-4, "step": 150}


def job(run, name, cfg, code):
    jid = hashlib.sha256(json.dumps({"name": name, "cfg": cfg, "code": code}, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return os.path.join(run, "jobs", f"{name}__{jid}")


def grads(reader, lang):
    out = {}
    for nm, P in (("U", reader.U[lang]), ("V", reader.V[lang])):
        g = P.grad
        if g is None:
            out[nm] = None
            continue
        out[nm] = {"dtype": str(g.dtype), "finite": bool(torch.isfinite(g).all()),
                   "n_nan": int(torch.isnan(g).sum()), "n_inf": int(torch.isinf(g).sum()),
                   "max_abs_finite": float(g[torch.isfinite(g)].abs().max()) if torch.isfinite(g).any() else None,
                   "sites": {str(s): {"finite": bool(torch.isfinite(g[k]).all()), "n_nan": int(torch.isnan(g[k]).sum()),
                                      "max_abs": float(g[k][torch.isfinite(g[k])].abs().max()) if torch.isfinite(g[k]).any() else None}
                             for k, s in enumerate(reader.sites)}}
    return out


def zero(reader):
    for p in reader.parameters():
        p.grad = None


def stats(t):
    t = t.detach().float()
    fin = torch.isfinite(t)
    return {"shape": list(t.shape), "n_nan": int(torch.isnan(t).sum()), "n_posinf": int((t == float("inf")).sum()),
            "n_neginf": int((t == float("-inf")).sum()),
            "min": float(t[fin].min()) if fin.any() else None, "max": float(t[fin].max()) if fin.any() else None}


def run_backward(fn, reader, lang, anomaly=False):
    """fn() -> scalar loss. Returns loss, gradient report and (anomaly mode) the first failing backward op."""
    zero(reader)
    rec = {}
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:
            if anomaly:
                with torch.autograd.detect_anomaly(check_nan=True):
                    loss = fn()
                    rec["loss"] = float(loss.detach())
                    loss.backward()
            else:
                loss = fn()
                rec["loss"] = float(loss.detach())
                loss.backward()
            rec["error"] = None
        except Exception as e:                                            # anomaly mode raises at the first NaN
            rec["error"] = repr(e)[:1500]
        rec["warnings"] = [str(w.message)[:3000] for w in W][:3]
    rec["grads"] = grads(reader, lang)
    zero(reader)
    return rec


def locality_parts(model, reader, lang, seqs, pad_id, sites):
    """_locality's tensors, plus forward activations at every reader site, split into valid and padding positions."""
    body, head = body_head(model)
    dev = next(head.parameters()).device
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s); mask[i, :len(s)] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    valid = mask.bool()
    cap = {}
    hs = [layers(model)[s].register_forward_hook(lambda m, i, o, s=s: cap.__setitem__(s, (o[0] if isinstance(o, tuple) else o).detach()))
          for s in sites]
    out = {}
    try:
        for tag, act in (("off", None), ("on", lang)):
            reader.active = act
            with torch.no_grad(), autocast():
                hl = body(input_ids=ids, attention_mask=mask).last_hidden_state
                lg = head(hl[valid])
            out[tag] = {"last_hidden_valid": stats(hl[valid]), "last_hidden_pad": stats(hl[~valid]) if (~valid).any() else None,
                        "logits_bf16": stats(lg), "logits_dtype": str(lg.dtype),
                        "log_softmax": stats(F.log_softmax(lg.float(), -1)),
                        "sites": {str(s): {"valid": stats(cap[s][valid]), "pad": stats(cap[s][~valid]) if (~valid).any() else None}
                                  for s in sites}}
    finally:
        for h in hs:
            h.remove()
        reader.active = None
    out["lens"] = [len(s) for s in seqs]
    out["n_pad_positions"] = int((~valid).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/xl_v2")
    ap.add_argument("--data", default="data")
    ap.add_argument("--code", required=True, help="code hash of the session that trained the states")
    ap.add_argument("--out", default="runs/xl_v2/reader_diag.json")
    ap.add_argument("--arm", default="R1_single")
    ap.add_argument("--lang", default="ru")
    a = ap.parse_args()
    t0 = time.time()
    R, seed, lang, arm = C.READER, C.MASTER_SEED, a.lang, a.arm
    res = {"arm": arm, "lang": lang, "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "sdp": {k: getattr(torch.backends.cuda, k)() for k in ("flash_sdp_enabled", "mem_efficient_sdp_enabled",
                                                                 "math_sdp_enabled", "cudnn_sdp_enabled")
                   if hasattr(torch.backends.cuda, k)}}
    tok = load_tokenizer(C.MODEL_ID)
    A = Assets.load(a.data)
    fp = os.path.join(a.data, "facts_v2.jsonl")
    calib = {c: load_facts(fp, c) for c in C.CALIB}
    paths = {}
    for c in C.CALIB:
        for w in "AB":
            d = job(a.run, f"state_lora_{c}_{w}", RECIPE, a.code)
            paths[f"{c}{w}"] = json.load(open(os.path.join(d, "DONE.json")))["path"]
    bank = LoraBank(paths, C.MODEL_ID)
    model = bank.model
    cfg = getattr(model, "config", None) or model.base_model.model.config
    res["attn_implementation"] = getattr(cfg, "_attn_implementation", None)
    res["model_param_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
    d_model = body_head(model)[1].in_features
    reader = Reader(d_model, R["sites"], R["rank"], [lang], seed=stable_seed(seed, "reader", lang)).to(device())
    reader.attach(model)
    res["reader_param_dtypes"] = {n: str(p.dtype) for n, p in reader.named_parameters()}
    res["reader_requires_grad"] = {n: p.requires_grad for n, p in reader.named_parameters()}

    # exact step-1 inputs of train_reader
    sched = make_schedule(arm, calib, A, lang, R["steps"], seed)
    st = sched[0]
    items = build_items(st, A, tok, lang, seed)
    worlds = ("A",) if arm == "R1_single" else ("A", "B")
    bg = _background(a.data).get(lang, [])
    bg_tok = [tok(t, add_special_tokens=False)["input_ids"][:64] for t in bg]
    rng = random.Random(f"{seed}:loc:{lang}")
    seqs = rng.sample(bg_tok, min(4, len(bg_tok)))
    if arm != "R2_align":
        seqs += ctx_seqs(calib[st["c"]], A, tok, lang, "A", n=4, seed=1)
    pad = tok.pad_token_id
    res["step1"] = {"group": st["c"], "n_items": len(items), "loc_lens": [len(s) for s in seqs], "pad_id": pad}

    def ans(st_=None, items_=None):
        st_, items_ = st_ or st, items_ or items
        reader.active = lang
        ce = []
        for w in worlds:
            sc = _student_scores(bank.use(st_["c"] + w), tok, A, items_, lang, grad=True)
            for it, (lp, nt) in zip(items_, sc):
                gi = it["sub"].index(it["f"]["answer_" + w])
                ce.append(-lp[gi] / nt[gi])
        return torch.stack(ce).mean()

    loc_model = bank.use(st["c"] + worlds[0])
    loc = lambda s=None: _locality(loc_model, reader, lang, s or seqs, pad)
    def safe(key, fn):
        try:
            res[key] = fn()
        except Exception as e:                                                # one broken check never hides the others
            res[key] = {"exception": repr(e)[:1500], "grads": {"U": None, "V": None}, "error": repr(e)[:300], "warnings": []}
        zero(reader); reader.active = None
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    safe("answer_term", lambda: run_backward(ans, reader, lang))
    safe("locality_term", lambda: run_backward(loc, reader, lang))
    safe("locality_term_anomaly", lambda: run_backward(loc, reader, lang, anomaly=True))
    safe("answer_term_anomaly", lambda: run_backward(ans, reader, lang, anomaly=True))
    safe("locality_forward", lambda: locality_parts(loc_model, reader, lang, seqs, pad, R["sites"]))
    safe("locality_single_unpadded", lambda: [dict(run_backward(lambda s=s: loc([s]), reader, lang), len=len(s)) for s in seqs])
    safe("locality_bg_only_padded", lambda: run_backward(lambda: loc(seqs[:4]), reader, lang))
    safe("locality_ctx_only_padded", lambda: run_backward(lambda: loc(seqs[4:]), reader, lang))

    def parent_only():
        with model.disable_adapter():                                         # the parent alone, no adapter
            return run_backward(lambda: _locality(model, reader, lang, seqs, pad), reader, lang)
    safe("locality_parent_no_adapter", parent_only)
    json.dump(res, open(a.out, "w"), indent=1, default=str)                   # partial results survive a later failure

    # the full step as train_reader ran it, then step 2
    zero(reader)
    opt = torch.optim.AdamW(list(reader.parameters()), lr=R["lr"], weight_decay=0.0)
    l1 = R["w_ans"] * ans() + R["w_loc"] * loc()
    l1.backward()
    full = {"loss": float(l1.detach()), "grads": grads(reader, lang)}
    full["clip_total_norm"] = float(torch.nn.utils.clip_grad_norm_(list(reader.parameters()), 1.0))
    opt.step()
    full["params_finite_after_step"] = {n: bool(torch.isfinite(p).all()) for n, p in reader.named_parameters()}
    st2 = sched[1]
    with torch.no_grad():
        full["step2_answer_loss"] = float(ans(st2, build_items(st2, A, tok, lang, seed)))
    res["full_step1"] = full
    reader.detach()
    res["seconds"] = round(time.time() - t0, 1)
    json.dump(res, open(a.out, "w"), indent=1, default=str)

    def short(r):
        if r is None:
            return "-"
        if isinstance(r, dict) and "exception" in r:
            return "CHECK FAILED: " + r["exception"][:300]
        g = r["grads"]
        f = lambda k: "none" if g[k] is None else (f"finite max {g[k]['max_abs_finite']:.3g}" if g[k]["finite"] else
                                                   f"NON-FINITE nan={g[k]['n_nan']} inf={g[k]['n_inf']} sites=" +
                                                   ",".join(s for s, v in g[k]["sites"].items() if not v["finite"]))
        return f"loss {r.get('loss')}, U: {f('U')}, V: {f('V')}, error: {(r['error'] or '')[:160]}"
    print("attn:", res["attn_implementation"], "| reader dtypes:", res["reader_param_dtypes"], "| sdp:", res["sdp"])
    for k in ("answer_term", "locality_term", "answer_term_anomaly", "locality_term_anomaly", "locality_bg_only_padded",
              "locality_ctx_only_padded", "locality_parent_no_adapter"):
        print(f"{k}: {short(res[k])}")
    for r in (res["locality_single_unpadded"] if isinstance(res["locality_single_unpadded"], list) else []):
        print(f"single unpadded len {r['len']}: {short(r)}")
    lf = res["locality_forward"]
    for tag in (("off", "on") if "off" in lf else ()):
        print(f"forward {tag}: log_softmax {lf[tag]['log_softmax']}, pad hidden {lf[tag]['last_hidden_pad']}")
        for s, v in lf[tag]["sites"].items():
            print(f"   site {s}: valid nan={v['valid']['n_nan']} inf={v['valid']['n_posinf'] + v['valid']['n_neginf']} | "
                  f"pad {v['pad'] and (v['pad']['n_nan'], v['pad']['n_posinf'] + v['pad']['n_neginf'], v['pad']['max'])}")
    print("full step 1:", {k: v for k, v in full.items() if k != "grads"}, "| grads:", short(full))
    for r in (res["locality_term_anomaly"],):
        for w in r["warnings"]:
            print("ANOMALY TRACE:", w[:2500])
    print(f"done in {res['seconds']} s -> {a.out}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
