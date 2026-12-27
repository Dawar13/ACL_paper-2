"""Attach memory layers and warm them up ("heal") on multilingual text; then compute background slot
counts for SMF's TF-IDF selection. Only memory parameters train (backbone frozen, adapters untouched).

Usage:
  python -m wo.train.heal --model Qwen/Qwen2.5-0.5B-Instruct --layers 8,12,16 --n_sub 256 --topk 32 \
     --text data/heal_text.jsonl --background data/background_text.jsonl --steps 3000 --out runs/healed
Inputs: jsonl files with {"text": ...}; use a language-balanced mix (en,de,fr,ru,hi,ar,zh), e.g. from
public Wikipedia / FineWeb-2 / Aya samples. Keep the background corpus disjoint from the heal corpus.
"""
from __future__ import annotations

import argparse
import json
import os
import random

import torch

from ..model.retrofit import attach_memory, get_memories, set_record
from ..train.smf import access_counts
from ..utils.snapshot import memories_checksum


def read_texts(path, limit=None, lang=None):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if lang is not None and r.get("lang") != lang:
                continue
            out.append(r["text"])
            if limit and len(out) >= limit:
                break
    return out


@torch.no_grad()
def perplexity(model, tok, texts, dev, bsz=16, max_len=256):
    """Token-level perplexity (mean NLL over all predicted tokens)."""
    import math
    nll, n = 0.0, 0
    for i in range(0, len(texts), bsz):
        enc = tok(texts[i:i + bsz], return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(dev)
        logits = model(**enc).logits[:, :-1].float()
        tgt = enc["input_ids"][:, 1:]
        m = enc["attention_mask"][:, 1:].bool()
        lp = torch.nn.functional.cross_entropy(logits.transpose(1, 2), tgt, reduction="none")
        nll += float(lp[m].sum()); n += int(m.sum())
    return math.exp(nll / max(1, n))


def memory_core_params(mems):
    ps = []
    for m in mems:
        ps += [m.q_proj.weight, *m.q_norm.parameters(), m.sub_keys, m.values, m.out_proj.weight, m.gate]
    return ps


def save_memory(mems, path, extra=None):
    state = {f"mem{i}": {k: v.detach().cpu() for k, v in m.state_dict().items()} for i, m in enumerate(mems)}
    state["extra"] = extra or {}
    torch.save(state, path)


def load_memory(mems, path):
    state = torch.load(path)
    for i, m in enumerate(mems):
        missing, unexpected = m.load_state_dict(state[f"mem{i}"], strict=False)
        # only language adapters may be absent/extra (they are added later); core memory must load fully
        bad = [k for k in missing + unexpected if not k.startswith(("q_adapters.", "o_adapters."))]
        assert not bad, f"memory state mismatch in {path} mem{i}: {bad}"
    return state.get("extra", {})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--layers", default="8,12,16")
    ap.add_argument("--n_sub", type=int, default=256)
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--d_key", type=int, default=128)
    ap.add_argument("--text", required=True)
    ap.add_argument("--background", required=True)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--bsz", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bg_docs", type=int, default=20000)
    ap.add_argument("--out", default="runs/healed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--heldout", default=None, help="jsonl with {text, lang}: perplexity check vs the original model")
    ap.add_argument("--ppl_langs", default="en,hi,de,ru,fr,ar,zh")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed); random.seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev)
    for p in model.parameters():
        p.requires_grad_(False)
    heldout = {}
    ppl = {}
    if args.heldout:
        heldout = {l: read_texts(args.heldout, lang=l) for l in args.ppl_langs.split(",")}
        heldout = {l: t for l, t in heldout.items() if t}
        model.eval()
        ppl["original"] = {l: perplexity(model, tok, t, dev, args.bsz, args.max_len) for l, t in heldout.items()}
        print("original perplexity", ppl["original"], flush=True)
    mems = attach_memory(model, [int(x) for x in args.layers.split(",")], languages=(),
                         n_sub=args.n_sub, topk=args.topk, d_key=args.d_key)
    for m in mems:
        m.float()
    params = memory_core_params(mems)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    texts = read_texts(args.text)
    curve = []
    model.train()
    for step in range(args.steps):
        batch = random.sample(texts, min(args.bsz, len(texts)))
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=args.max_len).to(dev)
        labels = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss = model(**enc, labels=labels).loss
        loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        curve.append(loss.item())
        if step % 100 == 0:
            print(f"heal step {step} loss {loss.item():.4f}", flush=True)

    # background slot counts for TF-IDF
    model.eval()
    bg = read_texts(args.background, limit=args.bg_docs)
    counts = [torch.zeros(m.n_slots, device=dev) for m in mems]
    set_record(model, True)
    with torch.no_grad():
        for i in range(0, len(bg), args.bsz):
            enc = tok(bg[i:i + args.bsz], return_tensors="pt", padding=True, truncation=True, max_length=args.max_len).to(dev)
            model(**enc)
            for c, m in zip(counts, mems):
                c += access_counts(m, enc["attention_mask"])
    set_record(model, False)
    os.makedirs(args.out, exist_ok=True)
    save_memory(mems, os.path.join(args.out, "memory.pt"),
                extra={"args": vars(args), "background_counts": [c.cpu() for c in counts],
                       "background_total": float(sum(c.sum() for c in counts) / len(counts))})
    report = {"loss_first100_mean": sum(curve[:100]) / max(1, len(curve[:100])),
              "loss_last100_mean": sum(curve[-100:]) / max(1, len(curve[-100:])),
              "loss_curve": curve, "checksum": memories_checksum(mems),
              "gates": [float(m.gate) for m in mems]}  # gate_init 0.1; a collapse to ~0 switches the memory off
    if heldout:
        ppl["healed"] = {l: perplexity(model, tok, t, dev, args.bsz, args.max_len) for l, t in heldout.items()}
        ppl["rel_change"] = {l: ppl["healed"][l] / ppl["original"][l] - 1 for l in heldout}
        report["perplexity"] = ppl
        print("healed perplexity", ppl["healed"], "relative change", ppl["rel_change"], flush=True)
    json.dump(report, open(os.path.join(args.out, "heal_report.json"), "w", encoding="utf-8"), indent=1)
    print("saved healed memory; checksum", memories_checksum(mems))


if __name__ == "__main__":
    main()
