"""Train language interfaces (query + output adapters around the frozen memory) on CALIBRATION worlds only.

Strict isolation: adapters never see evaluation entities, evaluation facts or evaluation memories.
Backbone and memory are frozen; only the adapters of the trained languages get gradients.

Method presets (all matched in data, steps and adapter size):
  align2       : two-sided alignment only (routing JS + memory-output MSE to English), no answers
  writeread    : answer loss with ONE world per fact (ordinary write-read supervision)
  combined     : align2 + writeread                       <- strongest matched baseline
  paired       : combined, but answer loss under BOTH worlds of each fact
  paired_effect: paired + effect matching + stability     <- the proposed method
  shared_*     : same as above but one adapter shared by all languages (tests per-language modules)
  keyonly/valueonly: restrict adapters to query side / output side (ablations)

Usage:
  python -m wo.train.train_interfaces --healed runs/healed --worlds runs/worlds --facts data/facts.jsonl \
     --data data --langs de,ru,hi --method paired_effect --steps 1500 --out runs/adapters/paired_effect.pt
"""
from __future__ import annotations

import argparse
import json
import os
import random
from typing import Dict, List

import torch

from ..eval.evaluate import build_prompt_ids, candidate_ids
from ..model.retrofit import attach_memory, add_language, get_memories, set_language, set_record
from ..utils.snapshot import World, load_world, snapshot_values
from .losses import (RunningScale, answer_logprob, effect_matching_loss, last_prompt_positions,
                     paired_answer_loss, stability_loss)
from ..model.memory_layer import routing_alignment_loss

PRESETS = {
    "align2":        dict(answer="none",   effect=0.0, stable=0.0, route=1.0, outalign=1.0),
    "writeread":     dict(answer="single", effect=0.0, stable=0.0, route=0.0, outalign=0.0),
    "combined":      dict(answer="single", effect=0.0, stable=0.0, route=0.1, outalign=0.1),
    "paired":        dict(answer="paired", effect=0.0, stable=0.0, route=0.1, outalign=0.1),
    "paired_effect": dict(answer="paired", effect=1.0, stable=0.5, route=0.1, outalign=0.1),
}


def adapter_key(lang: str, shared: bool) -> str:
    return "shared" if shared else lang


def stable_foil(f: dict, labels: Dict) -> str:
    """Deterministic foil for unchanged facts (same foil under both worlds)."""
    import hashlib
    pool = [x for x in labels[f["pool"]] if x != f["answer_A"]]
    h = int(hashlib.md5(f["fact_id"].encode()).hexdigest(), 16)
    return pool[h % len(pool)]


def lang_batch(tok, facts, lang, templates, labels, q_idx: List[int], world: str, foil_world: str):
    """Prompt ids (reading language), gold label ids under `world`, foil label ids.
    q_idx fixes the question paraphrase per fact so both worlds see the same prompt."""
    P, G, F = [], [], []
    for f, qi in zip(facts, q_idx):
        qs = templates[lang][f["relation"]]["questions"]
        q = qs[min(qi, len(qs) - 1)].format(E=f["entity"])
        instr = templates[lang].get("_instruction", "Answer with only the answer.")
        P.append(build_prompt_ids(tok, q, instr))
        gold = f["answer_" + world]
        foil = f["answer_" + foil_world]
        if foil == gold:  # unchanged fact
            foil = stable_foil(f, labels)
        G.append(candidate_ids(tok, labels[f["pool"]][gold].get(lang, [gold])[0]))
        F.append(candidate_ids(tok, labels[f["pool"]][foil].get(lang, [foil])[0]))
    return P, G, F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--healed", default="runs/healed")
    ap.add_argument("--worlds", default="runs/worlds", help="dir with calib#k_A.pt / calib#k_B.pt")
    ap.add_argument("--facts", default="data/facts.jsonl")
    ap.add_argument("--data", default="data", help="dir with templates_<lang>.json and labels.json")
    ap.add_argument("--langs", default="de,ru,hi")
    ap.add_argument("--method", default="paired_effect")
    ap.add_argument("--shared", action="store_true")
    ap.add_argument("--scope", default="both", choices=["both", "key", "value"])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bsz", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", default="#0,#1,#2,#3", help="calibration world pairs to train on (K)")
    ap.add_argument("--effect_weight", type=float, default=None, help="override the preset's effect weight")
    ap.add_argument("--outalign_norm", default="rel", choices=["rel", "raw"],
                    help="rel: MSE / mean-square of the English memory output (scale-free); raw: plain MSE")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = dict(PRESETS[args.method])
    if args.effect_weight is not None:
        cfg["effect"] = args.effect_weight

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .heal import load_memory
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev)
    healed = torch.load(os.path.join(args.healed, "memory.pt"))
    a = healed["extra"]["args"]
    mems = attach_memory(model, [int(x) for x in a["layers"].split(",")], languages=(),
                         n_sub=a["n_sub"], topk=a["topk"], d_key=a["d_key"], adapter_rank=args.rank)
    for m in mems:
        m.float()
    load_memory(mems, os.path.join(args.healed, "memory.pt"))
    base = snapshot_values(mems)
    langs = args.langs.split(",")
    keys = sorted({adapter_key(l, args.shared) for l in langs})
    for k in keys:
        add_language(model, k)
    for p in model.parameters():
        p.requires_grad_(False)
    params = []
    for m in mems:
        for k in keys:
            if args.scope in ("both", "key"):
                params += list(m.q_adapters[k].parameters())
            if args.scope in ("both", "value"):
                params += list(m.o_adapters[k].parameters())
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    facts = [json.loads(l) for l in open(args.facts, encoding="utf-8")]
    pairs = args.pairs.split(",")
    calib = [f for f in facts if f["split"] == "calib" and f["pair"] in pairs]
    assert {f["pair"] for f in calib} == set(pairs), f"missing calibration pairs in facts: {pairs}"
    assert not any(f["split"] != "calib" for f in calib)
    worlds = {(p, w): World.load(os.path.join(args.worlds, f"calib{p}_{w}.pt")).to(dev) for p in pairs for w in "AB"}
    labels = json.load(open(os.path.join(args.data, "labels.json"), encoding="utf-8"))
    templates = {l: json.load(open(os.path.join(args.data, f"templates_{l}.json"), encoding="utf-8")) for l in langs}
    templates["en"] = json.load(open(os.path.join(args.data, "templates_en.json"), encoding="utf-8"))
    scales = {l: RunningScale() for l in langs + ["en"]}
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    assert args.bsz <= 16, "routing records come from one answer_logprob chunk (16); use bsz <= 16"
    term_sums = {}
    model.train()
    for step in range(args.steps):
        pair = rng.choice(pairs)
        batch = rng.sample([f for f in calib if f["pair"] == pair], args.bsz)
        lang = rng.choice(langs)
        key = adapter_key(lang, args.shared)
        loss = torch.zeros((), device=dev)
        terms = {}
        s, s_en = {}, {}
        single_world = rng.choice("AB")
        q_idx = [rng.randrange(3) for _ in batch]
        for w, fw in (("A", "B"), ("B", "A")):
            if cfg["answer"] in ("single", "none") and w != single_world and cfg["route"] == 0 and cfg["outalign"] == 0:
                continue
            load_world(mems, base, worlds[(pair, w)])
            P, G, F = lang_batch(tok, batch, lang, templates, labels, q_idx, w, fw)
            set_language(model, key)
            set_record(model, cfg["route"] > 0 or cfg["outalign"] > 0)
            lg = answer_logprob(model, P, G, pad_id)
            recs_l = [m.last_routing for m in mems]
            lf = answer_logprob(model, P, F, pad_id) if (cfg["effect"] > 0 or cfg["stable"] > 0) else None
            s[w] = (lg, lf)
            if cfg["route"] > 0 or cfg["outalign"] > 0 or cfg["effect"] > 0:
                Pe, Ge, Fe = lang_batch(tok, batch, "en", templates, labels, q_idx, w, fw)
                set_language(model, None)
                with torch.no_grad():
                    lge = answer_logprob(model, Pe, Ge, pad_id)
                    recs_en = [m.last_routing for m in mems]
                    lfe = answer_logprob(model, Pe, Fe, pad_id) if cfg["effect"] > 0 else None
                s_en[w] = (lge, lfe)
                pos_l = last_prompt_positions(P, dev)
                pos_e = last_prompt_positions(Pe, dev)
                b = torch.arange(len(P), device=dev)
                for rl, re_ in zip(recs_l, recs_en):
                    if cfg["route"] > 0:
                        term = cfg["route"] * routing_alignment_loss(rl, re_, pos_l, pos_e) / len(mems)
                        terms["route"] = terms.get("route", 0.0) + float(term)
                        loss = loss + term
                    if cfg["outalign"] > 0:
                        # pre-gate memory outputs are ~1e-2 per dimension, so a plain MSE is ~1e-4 and a 0.1 weight
                        # would switch the term off; dividing by the anchor's mean square makes it O(1)
                        tgt = re_.out[b, pos_e].detach()
                        mse = torch.nn.functional.mse_loss(rl.out[b, pos_l], tgt)
                        if args.outalign_norm == "rel":
                            mse = mse / tgt.pow(2).mean().clamp_min(1e-12)
                        term = cfg["outalign"] * mse / len(mems)
                        terms["outalign"] = terms.get("outalign", 0.0) + float(term)
                        loss = loss + term
            set_record(model, False)
            if cfg["answer"] == "single" and w == single_world:
                terms["answer"] = float(-lg.mean())
                loss = loss - lg.mean()
        if cfg["answer"] == "paired":
            pa = paired_answer_loss(s["A"][0], s["B"][0])
            terms["answer"] = float(pa)
            loss = loss + pa
        if cfg["effect"] > 0 or cfg["stable"] > 0:
            changed = torch.tensor([f["changed"] for f in batch], device=dev)
            sA = s["A"][0] - s["A"][1]          # margin gold-vs-foil under A
            sB_rev = s["B"][1] - s["B"][0]      # under B, foil(=A's answer) minus gold(=B's answer)
            # for changed facts: Delta = s_l(M_A) - s_l(M_B) with s = logP(a) - logP(b)
            delta_l = sA - sB_rev
            if cfg["effect"] > 0 and changed.any():
                sAe = s_en["A"][0] - s_en["A"][1]
                sBe_rev = s_en["B"][1] - s_en["B"][0]
                delta_en = sAe - sBe_rev
                sig_l = scales[lang].update(delta_l[changed]); sig_e = scales["en"].update(delta_en[changed])
                term = cfg["effect"] * effect_matching_loss(delta_l[changed], delta_en[changed], sig_l, sig_e)
                terms["effect"] = float(term)
                loss = loss + term
            if cfg["stable"] > 0 and (~changed).any():
                # unchanged facts: gold==same answer in both worlds; margin vs foil should not move
                mA = s["A"][0] - s["A"][1]
                mB = s["B"][0] - s["B"][1]
                term = cfg["stable"] * stability_loss(mA[~changed], mB[~changed])
                terms["stable"] = float(term)
                loss = loss + term
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        for k, v in terms.items():
            term_sums[k] = term_sums.get(k, 0.0) + v
        if step % 50 == 0:
            print(f"[{args.method}] step {step} lang {lang} loss {loss.item():.4f} "
                  + " ".join(f"{k}={v:.4f}" for k, v in terms.items()), flush=True)

    state = {f"mem{i}": {k: {"q": m.q_adapters[k].state_dict(), "o": m.o_adapters[k].state_dict()} for k in keys}
             for i, m in enumerate(mems)}
    state["meta"] = {"method": args.method, "langs": langs, "shared": args.shared, "scope": args.scope, "rank": args.rank,
                     "pairs": pairs, "steps": args.steps, "seed": args.seed, "lr": args.lr, "bsz": args.bsz, "cfg": cfg,
                     "calib_entities": sorted({f["entity"] for f in calib}), "outalign_norm": args.outalign_norm,
                     "mean_loss_terms": {k: v / args.steps for k, v in term_sums.items()}}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(state, args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
