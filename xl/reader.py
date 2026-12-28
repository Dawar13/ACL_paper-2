"""Language readers attached to frozen writer states, and their training arms.

Reader (one per target language): at the output of blocks `sites`, h <- h + U V RMSNorm(h), rank r,
V random, U zero (identity at init). Every writer and parent weight stays frozen.

Counterfactual-world training (ours): each calibration entity is written in two worlds A and B that
disagree on 2 of 4 facts. The same target-language question must yield A's answer under writer A and
B's answer under writer B, so a reader cannot pass by memorising answers; it has to read the writer.
"""
from __future__ import annotations

import hashlib
import math
import json
import os
import random
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .data import Assets
from .modeling import (answer_ids, autocast, body_head, cont_logprobs, device, layers, load_model, prompt_ids,
                       train_attention)
from .writers import stable_seed


class Reader(nn.Module):
    def __init__(self, d_model: int, sites: List[int], rank: int, langs: List[str], seed: int):
        super().__init__()
        self.sites = list(sites)
        g = torch.Generator().manual_seed(seed)
        self.V = nn.ParameterDict({l: nn.Parameter(torch.randn(len(sites), rank, d_model, generator=g) / d_model ** 0.5)
                                   for l in langs})
        self.U = nn.ParameterDict({l: nn.Parameter(torch.zeros(len(sites), d_model, rank)) for l in langs})
        self.active: Optional[str] = None
        self._handles = []

    def attach(self, model):
        L = layers(model)
        for k, s in enumerate(self.sites):
            self._handles.append(L[s].register_forward_hook(self._hook(k)))
        return self

    def detach(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _hook(self, k):
        def f(mod, inp, out):
            if self.active is None:
                return out
            h = out[0] if isinstance(out, tuple) else out
            x = h.float()
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
            d = (x @ self.V[self.active][k].t()) @ self.U[self.active][k].t()
            h2 = h + d.to(h.dtype)
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        return f

    def checksum(self) -> str:
        h = hashlib.sha256()
        for k in sorted(self.state_dict()):
            h.update(self.state_dict()[k].detach().cpu().numpy().tobytes())
        return h.hexdigest()[:16]


# ---------------- writer state banks ----------------
class LoraBank:
    """All LoRA world states as named adapters on one frozen parent; use(name) switches state."""

    def __init__(self, adapters: Dict[str, str], model_id: str = C.MODEL_ID):
        from peft import PeftModel
        names = list(adapters)
        base = load_model(model_id)
        self.model = PeftModel.from_pretrained(base, adapters[names[0]], adapter_name=names[0])
        for n in names[1:]:
            self.model.load_adapter(adapters[n], adapter_name=n)
        self.model.to(device()).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.names = names

    def use(self, name: str):
        self.model.set_adapter(name, inference_mode=True)     # plain set_adapter re-enables requires_grad on the adapter
        return self.model


class ModelBank:
    """Separate full models (full fine-tuning states or adapter-writer states)."""

    def __init__(self, models: Dict[str, object]):
        self.models = models

    def use(self, name: str):
        return self.models[name]


# ---------------- training data ----------------
def cand_subset(f: dict, assets: Assets, n: int, seed: int) -> List[str]:
    pool = assets.pool_labels(f["pool"])
    keep = list(dict.fromkeys([f["answer_A"], f["answer_B"]]))
    rest = [p for p in pool if p not in keep]
    random.Random(f"{seed}:cands:{f['fact_id']}").shuffle(rest)
    sub = set(keep + rest[:max(0, n - len(keep))])
    return [p for p in pool if p in sub]


def teacher_cache(bank, calib: Dict[str, List[dict]], assets: Assets, tok, seed: int = C.MASTER_SEED,
                  n_cands: int = C.READER["n_train_cands"]) -> Dict:
    """English teacher on the writer without reader: per fact and world, mean over English train templates of
    log-softmax over the candidate subset; plus the raw paired effect d_en = m_en(A) - m_en(B)."""
    out = {}
    for c, facts in calib.items():
        raw = {}
        for w in ("A", "B"):
            model = bank.use(f"{c}{w}")
            prompts, conts, own = [], [], []
            for f in facts:
                sub = cand_subset(f, assets, n_cands, seed)
                for qi, q in enumerate(f["questions_en"]):
                    p = prompt_ids(tok, q, assets.instruction("en"), "eval")
                    for s in sub:
                        prompts.append(p); conts.append(answer_ids(tok, assets.canonical(f["pool"], s, "en"))); own.append((f["fact_id"], qi, s))
            lp, _ = cont_logprobs(model, prompts, conts, tok.pad_token_id)
            lp = lp.cpu()
            tab = {}
            for (fid, qi, s), v in zip(own, lp.tolist()):
                tab.setdefault(fid, {}).setdefault(qi, {})[s] = v
            raw[w] = tab
        for f in facts:
            sub = cand_subset(f, assets, n_cands, seed)
            ent = {"cands": sub}
            for w in ("A", "B"):
                per_t = [torch.log_softmax(torch.tensor([raw[w][f["fact_id"]][qi][s] for s in sub]), 0)
                         for qi in raw[w][f["fact_id"]]]
                ent[f"lp_{w}"] = (torch.logsumexp(torch.stack(per_t), 0) - math.log(len(per_t))).tolist()
                if f["changed"]:
                    ent[f"m_{w}"] = float(np.mean([raw[w][f["fact_id"]][qi][f["answer_A"]] - raw[w][f["fact_id"]][qi][f["answer_B"]]
                                                   for qi in raw[w][f["fact_id"]]]))
            if f["changed"]:
                ent["d_en"] = ent["m_A"] - ent["m_B"]
            out[f["fact_id"]] = ent
    return out


def effect_targets(arm: str, calib: Dict[str, List[dict]], teacher: Dict, seed: int) -> Dict[str, float]:
    """Teacher effect per changed calibration fact; shuffled (within relation, fixed non-identity
    permutation) or per-relation constant for the control arms."""
    facts = [f for fs in calib.values() for f in fs if f["changed"]]
    t = {f["fact_id"]: teacher[f["fact_id"]]["d_en"] for f in facts}
    if arm == "R6_shuffled_effect":
        by_rel = {}
        for f in facts:
            by_rel.setdefault(f["relation"], []).append(f["fact_id"])
        out = {}
        for r, ids in sorted(by_rel.items()):
            rng = random.Random(f"{seed}:shuffle:{r}")
            for _ in range(1000):
                perm = ids[:]
                rng.shuffle(perm)
                if len(ids) < 2 or all(a != b for a, b in zip(ids, perm)):
                    break
            for a, b in zip(ids, perm):
                out[a] = t[b]
        return out
    if arm == "R7_const_effect":
        by_rel = {}
        for f in facts:
            by_rel.setdefault(f["relation"], []).append(t[f["fact_id"]])
        means = {r: float(np.mean(v)) for r, v in by_rel.items()}
        return {f["fact_id"]: means[f["relation"]] for f in facts}
    return t


def _student_scores(model, tok, assets, items, lang, grad=True):
    prompts, conts = [], []
    for it in items:
        for s in it["sub"]:
            prompts.append(it["prompt"]); conts.append(answer_ids(tok, assets.canonical(it["f"]["pool"], s, lang)))
    lp, nt = cont_logprobs(model, prompts, conts, tok.pad_token_id, grad=grad)
    K = len(items[0]["sub"]) if items else 0
    out, pos = [], 0
    for it in items:
        k = len(it["sub"])
        out.append((lp[pos:pos + k], nt[pos:pos + k]))
        pos += k
    return out


def _locality(model, reader, lang, seqs, pad_id):
    body, head = body_head(model)
    dev = next(head.parameters()).device
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s); mask[i, :len(s)] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    valid = mask.bool()
    reader.active = None
    with torch.no_grad(), autocast():
        p_off = F.log_softmax(head(body(input_ids=ids, attention_mask=mask).last_hidden_state[valid]).float(), -1)
    reader.active = lang
    with autocast():
        q_on = F.log_softmax(head(body(input_ids=ids, attention_mask=mask).last_hidden_state[valid]).float(), -1)
    return F.kl_div(q_on, p_off, log_target=True, reduction="batchmean")


def _pooled(model, tok, texts, site, pad_id):
    captured = {}
    L_ = layers(model)
    hk = L_[site].register_forward_hook(lambda m, i, o: captured.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    enc = [tok(t, add_special_tokens=False)["input_ids"][:96] for t in texts]
    L = max(len(e) for e in enc)
    dev = next(model.parameters()).device
    ids = torch.full((len(enc), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(enc), L), dtype=torch.long)
    for i, e in enumerate(enc):
        ids[i, :len(e)] = torch.tensor(e); mask[i, :len(e)] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    body, _ = body_head(model)
    try:
        with autocast():
            body(input_ids=ids, attention_mask=mask)
    finally:
        hk.remove()
    h = captured["h"].float()
    m = mask.unsqueeze(-1).float()
    if L > 1:      # drop position 0: its massive activation (one dimension, |z| > 100) dominates a plain mean
        m[:, 0] = 0
        m[mask.sum(1) == 1, 0] = 1
    return (h * m).sum(1) / m.sum(1)


def make_schedule(arm: str, calib: Dict[str, List[dict]], assets: Assets, lang: str, steps: int, seed: int,
                  batch_pairs: int = C.READER["batch_pairs"]) -> List[dict]:
    """Identical batches for every paired arm; R1 gets the same number of item-forward passes from world A."""
    rng = random.Random(f"{seed}:sched:{lang}")
    groups = list(calib)
    sched = []
    for s in range(steps):
        if s % len(groups) == 0:
            rng.shuffle(groups)
        c = groups[s % len(groups)]
        fs = calib[c]
        ch = [f for f in fs if f["changed"]]; un = [f for f in fs if not f["changed"]]
        n = batch_pairs if arm != "R1_single" else 2 * batch_pairs
        pick = rng.sample(ch, n // 2) + rng.sample(un, n // 2)
        tsel = [rng.randrange(len(assets.question_sets(lang, f["relation"])[0])) for f in pick]
        sched.append({"c": c, "facts": pick, "tmpl": tsel})
    return sched


def build_items(step: dict, assets, tok, lang, seed, n_cands=C.READER["n_train_cands"]):
    items = []
    for f, t in zip(step["facts"], step["tmpl"]):
        q = assets.question_sets(lang, f["relation"])[0][t].format(E=f["entity"])
        items.append({"f": f, "prompt": prompt_ids(tok, q, assets.instruction(lang), "eval"),
                      "sub": cand_subset(f, assets, n_cands, seed)})
    return items


def ctx_seqs(facts, assets, tok, lang, world, n=4, seed=0):
    rng = random.Random(seed)
    out = []
    for f in rng.sample(facts, min(n, len(facts))):
        q = assets.question_sets(lang, f["relation"])[0][0].format(E=f["entity"])
        ctx = f["entity"] + " — " + assets.relation_name(lang, f["relation"]) + ": " + assets.canonical(f["pool"], f["answer_" + world], lang)
        p = prompt_ids(tok, q, assets.instruction(lang), "eval", ctx)
        out.append(p + answer_ids(tok, assets.canonical(f["pool"], f["answer_" + world], lang)))
    return out


def sigma_scales(bank, calib, assets, tok, lang, teacher, seed) -> Dict[str, float]:
    """One fixed scale per language: median |no-reader effect| on changed calibration items, floored."""
    d = []
    for c, fs in calib.items():
        ch = [f for f in fs if f["changed"]]
        m = {}
        for w in ("A", "B"):
            model = bank.use(f"{c}{w}")
            items = [{"f": f, "prompt": prompt_ids(tok, assets.question_sets(lang, f["relation"])[0][0].format(E=f["entity"]),
                                                    assets.instruction(lang), "eval"), "sub": [f["answer_A"], f["answer_B"]]} for f in ch]
            sc = _student_scores(model, tok, assets, items, lang, grad=False)
            m[w] = [float(s[0][0] - s[0][1]) for s in sc]
        d += [a - b for a, b in zip(m["A"], m["B"])]
    d_en = [teacher[f["fact_id"]]["d_en"] for fs in calib.values() for f in fs if f["changed"]]
    fl = C.READER["sigma_floor"]
    return {"sigma_l": max(fl, float(np.median(np.abs(d)))), "sigma_en": max(fl, float(np.median(np.abs(d_en)))),
            "teacher_sign_errors": float(np.mean([x <= 0 for x in d_en])), "teacher_mean": float(np.mean(d_en)),
            "teacher_sd": float(np.std(d_en)), "noreader_mean": float(np.mean(d))}


def train_reader(*args, **kwargs) -> Dict:
    """Train one reader arm (see _train_reader) with the training attention kernels (modeling.train_attention)."""
    with train_attention():
        return _train_reader(*args, **kwargs)


def _train_reader(arm: str, lang: str, bank, calib: Dict[str, List[dict]], assets: Assets, tok, out_dir: str,
                  teacher: Optional[Dict] = None, scales: Optional[Dict] = None, parent=None,
                  parallel: Optional[List[tuple]] = None, background: Optional[List[str]] = None,
                  steps: int = C.READER["steps"], save_steps: List[int] = C.READER["save"],
                  seed: int = C.MASTER_SEED, w_aux: float = C.READER["w_aux"], answer_only: bool = False,
                  should_stop: Optional[Callable] = None, log_grads: bool = False) -> Dict:
    R = C.READER
    d_model = body_head(bank.use(next(iter(calib)) + "A"))[1].in_features
    reader = Reader(d_model, R["sites"], R["rank"], [lang], seed=stable_seed(seed, "reader", lang)).to(device())
    models = {id(bank.use(f"{c}{w}")): bank.use(f"{c}{w}") for c in calib for w in "AB"}
    for m in models.values():
        reader.attach(m)
    if parent is not None:
        reader.attach(parent)
    params = list(reader.parameters())
    opt = torch.optim.AdamW(params, lr=R["lr"], weight_decay=0.0)
    targets = effect_targets(arm, calib, teacher, seed) if arm in ("R5_paired_effect", "R6_shuffled_effect", "R7_const_effect") else None
    sched = make_schedule(arm, calib, assets, lang, steps, seed) if arm != "R2_align" else None
    bg_tok = [tok(t, add_special_tokens=False)["input_ids"][:64] for t in (background or [])]
    rng = random.Random(f"{seed}:loc:{lang}")
    pad = tok.pad_token_id
    log = {"arm": arm, "lang": lang, "steps": [], "saved": [], "checksum_init": reader.checksum()}
    os.makedirs(out_dir, exist_ok=True)
    for step in range(1, steps + 1):
        reader.active = lang
        parts = {}
        if arm == "R2_align":
            batch = [parallel[(step * R["align_batch"] + i) % len(parallel)] for i in range(R["align_batch"])]
            reader.active = None
            with torch.no_grad():
                ze = _pooled(parent, tok, [e for e, _ in batch], R["align_site"], pad)
            reader.active = lang
            zt = _pooled(parent, tok, [t for _, t in batch], R["align_site"], pad)
            sim = F.normalize(zt, dim=-1) @ F.normalize(ze, dim=-1).t() / R["align_temp"]
            lab = torch.arange(len(batch), device=sim.device)
            parts["align"] = 0.5 * (F.cross_entropy(sim, lab) + F.cross_entropy(sim.t(), lab))
            loc_model = parent
            loss = parts["align"]
        else:
            st = sched[step - 1]
            items = build_items(st, assets, tok, lang, seed)
            worlds = ("A",) if arm == "R1_single" else ("A", "B")
            sc = {}
            for w in worlds:
                sc[w] = _student_scores(bank.use(st["c"] + w), tok, assets, items, lang, grad=True)
            ce = []
            for w in worlds:
                for it, (lp, nt) in zip(items, sc[w]):
                    gi = it["sub"].index(it["f"]["answer_" + w])
                    ce.append(-lp[gi] / nt[gi])
            parts["ans"] = torch.stack(ce).mean()
            loss = R["w_ans"] * parts["ans"]
            if not answer_only and arm != "R1_single":
                js = []
                for it, (la, _), (lb, _) in zip(items, sc["A"], sc["B"]):
                    if it["f"]["changed"]:
                        continue
                    lpa, lpb = F.log_softmax(la, 0), F.log_softmax(lb, 0)
                    lm = torch.logsumexp(torch.stack([lpa, lpb]), 0) - math.log(2.0)
                    js.append(0.5 * ((lpa.exp() * (lpa - lm)).sum() + (lpb.exp() * (lpb - lm)).sum()))
                if js:
                    parts["unch_js"] = torch.stack(js).mean()
                    loss = loss + R["w_unch"] * parts["unch_js"]
                if arm == "R4_paired_distill":
                    kl = []
                    for w in worlds:
                        for it, (lp, _) in zip(items, sc[w]):
                            tl = torch.tensor(teacher[it["f"]["fact_id"]][f"lp_{w}"], device=lp.device)
                            kl.append(F.kl_div(F.log_softmax(lp, 0), tl, log_target=True, reduction="sum"))
                    parts["distill"] = torch.stack(kl).mean()
                    loss = loss + w_aux * parts["distill"]
                if targets is not None:
                    hub = []
                    for it, (la, _), (lb, _) in zip(items, sc["A"], sc["B"]):
                        f = it["f"]
                        if not f["changed"]:
                            continue
                        ia, ib = it["sub"].index(f["answer_A"]), it["sub"].index(f["answer_B"])
                        d = (la[ia] - la[ib]) - (lb[ia] - lb[ib])
                        tgt = targets[f["fact_id"]] / scales["sigma_en"]
                        hub.append(F.huber_loss(d / scales["sigma_l"], torch.tensor(tgt, device=d.device), delta=R["huber_delta"]))
                    parts["effect"] = torch.stack(hub).mean()
                    loss = loss + w_aux * parts["effect"]
            loc_model = bank.use(st["c"] + worlds[0])
        if not answer_only and bg_tok:
            seqs = rng.sample(bg_tok, min(4, len(bg_tok)))
            if arm != "R2_align":
                seqs += ctx_seqs(calib[sched[step - 1]["c"]], assets, tok, lang, "A", n=4, seed=step)
            parts["loc"] = _locality(loc_model, reader, lang, seqs, pad)
            loss = loss + R["w_loc"] * parts["loc"]
        opt.zero_grad(set_to_none=True)
        vals = {k: float(v.detach()) for k, v in parts.items()}
        if not torch.isfinite(loss):          # safeguard (29 Dec): stop the arm at its first bad step, never skip it
            log.update(status="nonfinite", nonfinite_steps=[step], nonfinite={"step": step, "what": "loss", "parts": vals})
            break
        loss.backward()
        bad = nonfinite_grads(reader, lang)
        if bad:
            log.update(status="nonfinite", nonfinite_steps=[step],
                       nonfinite={"step": step, "what": "gradient", "params": bad, "loss": float(loss.detach()), "parts": vals})
            break
        gn = {}
        if log_grads and step <= 3:
            gn = {"gU": float(reader.U[lang].grad.norm()) if reader.U[lang].grad is not None else 0.0,
                  "gV": float(reader.V[lang].grad.norm()) if reader.V[lang].grad is not None else 0.0}
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step <= 3 or step % 25 == 0:
            log["steps"].append({"step": step, "loss": float(loss.detach()), **vals, **gn})
        if step in save_steps:
            path = os.path.join(out_dir, f"reader_step{step:04d}.pt")
            torch.save(reader.state_dict(), path)
            log["saved"].append({"step": step, "path": path, "checksum": reader.checksum()})
        if should_stop is not None and should_stop():
            log["status"] = "time_cap"
            break
    log.setdefault("status", "ok")
    reader.active = None
    reader.detach()
    json.dump(log, open(os.path.join(out_dir, "train_log.json"), "w"), indent=1)
    return log


def nonfinite_grads(reader: "Reader", lang: str) -> List[dict]:
    """Every reader parameter and site whose gradient holds a NaN or an infinity (checked before clipping, which would
    otherwise spread one bad value into every parameter)."""
    bad = []
    for name, P in (("U", reader.U[lang]), ("V", reader.V[lang])):
        g = P.grad
        if g is None:
            continue
        for k, site in enumerate(reader.sites):
            if not torch.isfinite(g[k]).all():
                bad.append({"param": name, "site": site, "n_nan": int(torch.isnan(g[k]).sum()), "n_inf": int(torch.isinf(g[k]).sum())})
    return bad


def load_reader(path: str, d_model: int, lang: str, seed: int = C.MASTER_SEED) -> Reader:
    R = C.READER
    r = Reader(d_model, R["sites"], R["rank"], [lang], seed=stable_seed(seed, "reader", lang)).to(device())
    r.load_state_dict(torch.load(path, map_location=device()))
    for p in r.parameters():
        p.requires_grad_(False)
    return r
