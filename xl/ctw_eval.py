"""CTW Rung 1 evaluation (owner instruction v2, 30 Dec 2026, section 6), for any arm whose edit is active on `model`
(LoRA adapter, side-path weight deltas, GRACE wrapper). `off()` returns a context manager under which the same model
behaves as the parent (used for prose KL, so no parent logits are stored).

- closed_union:  closed-book items scored over target + English labels: accuracy (argmax over target labels, summed and
                 length-normalised) and fidelity flags (overall argmax is a target label).
- supplied:      Phase 1 supplied-fact condition (the fact in the question's language in the prompt).
- native:        mLAMA native facts (test split), full-sentence scoring.
- unrelated:     split D entities (not written), prediction unchanged vs the parent.
- prose:         FLORES-200 devtest, per-token KL(parent || arm) and NLL ratio, per language.
- freegen:       greedy decoding (16 tokens) on 200 changed-fact items per language, exact match vs labels.json aliases."""
from __future__ import annotations

import math
import random
from typing import Callable, Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from . import ctw as CT
from . import ctw_data as CD
from . import dossier as D
from . import rpw as R
from .evaluate import items_for
from .modeling import body_head, im_end_id

LANGS = ["en", "de", "ru", "hi", "fr", "zh", "es"]
NON_EN = LANGS[1:]
SUP_LANGS = ["en", "de", "ru", "hi"]
SEED = 300101
GEN_TOK = 16


def _rows(items, lp, nt, extra=None):
    out = []
    for k, it in enumerate(items):
        K, kt = len(it["cands"]), it.get("n_target", len(it["cands"]))
        s, n = lp[k, :K], nt[k, :K].float()
        pred = it["sem"][int(s[:kt].argmax())]
        pred_n = it["sem"][int((s[:kt] / n[:kt]).argmax())]
        r = {x: it[x] for x in ("fact_id", "entity", "relation", "changed", "world", "q_lang", "template", "gold") if x in it}
        r.update(pred=pred, correct=pred == it["gold"], correct_norm=pred_n == it["gold"])
        if kt < K:
            r.update(is_target=bool(int(s.argmax()) < kt), is_target_ln=bool(int((s / n).argmax()) < kt),
                     differs=bool(it.get("differs", True)))
        out.append(r)
    return out


def closed_union(model, S, facts, world, langs=LANGS, templates=None) -> List[dict]:
    tok, A = S["tok"], S["A"]
    rows = []
    for l in langs:
        its = items_for(facts, A, tok, world, l, l, "heldout", "closed", template_ids=templates)
        if l != "en":
            its = [{**it, "differs": it["gold"] in it["sem_en"]} for it in D.add_en_cands(its, A, tok, facts)]
        lp, nt = CT.score(model, its, S["pad"])
        rows += _rows(its, lp, nt)
    return rows


def fidelity(rows, key="is_target_ln"):
    v = [r[key] for r in rows if r.get("changed") and r.get("differs") and key in r]
    return None if not v else round(100 * float(np.mean(v)), 1)


def supplied(model, S, facts, world, langs=SUP_LANGS) -> List[dict]:
    tok, A = S["tok"], S["A"]
    rows = []
    for l in langs:
        its = items_for(facts, A, tok, world, l, l, "heldout", "context")
        lp, nt = CT.score(model, its, S["pad"])
        rows += _rows(its, lp, nt)
    return rows


def native(model, S, part="test") -> Dict[str, float]:
    out = {}
    for l in LANGS:
        its = CD.mlama_items(S["tok"], S["native"][part], S["native"]["pools"], l, with_tail=True)
        if not its:
            continue
        lp, nt = CT.score(model, its, S["pad"])
        ok = [it["sem"][int(lp[k, :len(it["cands"])].argmax())] == it["gold"] for k, it in enumerate(its)]
        out[l] = round(100 * float(np.mean(ok)), 1)
    return out


def unrelated_preds(model, S) -> Dict[tuple, str]:
    tok, A = S["tok"], S["A"]
    out = {}
    for l in LANGS:
        its = items_for(S["D"], A, tok, "A", l, l, "heldout", "closed", template_ids=[0])
        lp, nt = CT.score(model, its, S["pad"])
        for r in _rows(its, lp, nt):
            out[(r["fact_id"], l)] = r["pred"]
    return out


def unrelated(model, S) -> Dict[str, float]:
    if "D_parent" not in S:
        raise KeyError("parent predictions on split D are missing (S['D_parent'])")
    p = unrelated_preds(model, S)
    out = {}
    for l in LANGS:
        ks = [k for k in p if k[1] == l]
        out[l] = round(100 * float(np.mean([p[k] == S["D_parent"][k] for k in ks])), 1) if ks else None
    return out


@torch.no_grad()
def prose(model, S, off: Callable, batch_tokens: int = 1 << 15) -> Dict[str, Dict[str, float]]:
    """Per language: mean per-token KL(parent || arm) (nats) and NLL ratio arm / parent over FLORES devtest (200)."""
    tok = S["tok"]
    body, head = body_head(model)
    dev = next(head.parameters()).device
    out = {}
    for l in LANGS:
        seqs = [tok(s)["input_ids"] for s in S["flores"][l]]
        order = sorted(range(len(seqs)), key=lambda k: -len(seqs[k]))
        kl = nll_a = nll_p = 0.0
        cnt = 0
        i = 0
        while i < len(order):
            Lm = len(seqs[order[i]])
            ch = order[i:i + max(1, batch_tokens // Lm)]
            i += len(ch)
            ids = torch.full((len(ch), Lm), S["pad"], dtype=torch.long)
            am = torch.zeros((len(ch), Lm), dtype=torch.long)
            for r, k in enumerate(ch):
                ids[r, :len(seqs[k])] = torch.tensor(seqs[k])
                am[r, :len(seqs[k])] = 1
            ids, am = ids.to(dev), am.to(dev)
            valid = am[:, 1:].bool()
            tgt = ids[:, 1:][valid]

            def logp():
                with CT.autocast():
                    h = body(input_ids=ids, attention_mask=am).last_hidden_state[:, :-1][valid]
                return h
            ha = logp()
            with off():
                hp = logp()
            w = head.weight
            for s0 in range(0, ha.shape[0], 1024):
                la = F.log_softmax(F.linear(ha[s0:s0 + 1024].float(), w.float()), -1)
                lp_ = F.log_softmax(F.linear(hp[s0:s0 + 1024].float(), w.float()), -1)
                t = tgt[s0:s0 + 1024]
                kl += float((lp_.exp() * (lp_ - la)).sum())
                nll_a -= float(la.gather(1, t[:, None]).sum())
                nll_p -= float(lp_.gather(1, t[:, None]).sum())
            cnt += int(tgt.numel())
        out[l] = {"kl_per_token": round(kl / max(cnt, 1), 5), "nll_ratio": round(nll_a / max(nll_p, 1e-9), 5),
                  "tokens": cnt}
    return out


# ---------------------------------------------------------------- free generation
@torch.no_grad()
def greedy(model, S, prompts: Sequence[List[int]], max_new: int = GEN_TOK, batch: int = 64) -> List[str]:
    tok = S["tok"]
    dev = next(model.parameters()).device
    stop = {im_end_id(tok), tok.eos_token_id}
    outs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda k: -len(prompts[k]))
    for b0 in range(0, len(order), batch):
        ch = order[b0:b0 + batch]
        Lm = max(len(prompts[k]) for k in ch)
        ids = torch.full((len(ch), Lm), S["pad"], dtype=torch.long)
        am = torch.zeros((len(ch), Lm), dtype=torch.long)
        for r, k in enumerate(ch):
            p = prompts[k]
            ids[r, Lm - len(p):] = torch.tensor(p)
            am[r, Lm - len(p):] = 1
        ids, am = ids.to(dev), am.to(dev)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        with CT.autocast():
            o = model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True)
        cache, nxt, last = o.past_key_values, o.logits[:, -1].argmax(-1), pos[:, -1]
        gen = [[] for _ in ch]
        alive = [True] * len(ch)
        for t in range(max_new):
            for r in range(len(ch)):
                if alive[r]:
                    if int(nxt[r]) in stop:
                        alive[r] = False
                    else:
                        gen[r].append(int(nxt[r]))
            if not any(alive) or t == max_new - 1:
                break
            am = torch.cat([am, torch.ones((len(ch), 1), dtype=am.dtype, device=dev)], 1)
            last = last + 1
            with CT.autocast():
                o = model(input_ids=nxt[:, None], attention_mask=am, position_ids=last[:, None], past_key_values=cache,
                          use_cache=True)
            cache, nxt = o.past_key_values, o.logits[:, -1].argmax(-1)
        for r, k in enumerate(ch):
            outs[k] = tok.decode(gen[r], skip_special_tokens=True)
    return outs


def gen_pairs(facts, n: int, seed_tag: str = "gen") -> List[tuple]:
    rng = random.Random(f"{SEED}:{seed_tag}")
    pairs = [(f["fact_id"], w) for f in sorted(facts, key=lambda f: f["fact_id"]) if f["changed"] for w in "AB"]
    return sorted(rng.sample(pairs, min(n, len(pairs))))


def freegen(model, S, facts, world, pairs: set, langs=LANGS, context: bool = False) -> List[dict]:
    """Rows for the (fact, world) pairs of this world. context=True: the B0 teacher prompt (English fact line)."""
    tok, A = S["tok"], S["A"]
    byid = {f["fact_id"]: f for f in facts}
    rows = []
    for l in langs:
        its = [it for it in items_for(facts, A, tok, world, l, l, "heldout", "closed", template_ids=[0])
               if (it["fact_id"], world) in pairs]
        if context:
            its = [{**it, "prompt": S["teacher_prompt"](byid[it["fact_id"]], l, world)} for it in its]
        outs = greedy(model, S, [it["prompt"] for it in its])
        for it, o in zip(its, outs):
            f = byid[it["fact_id"]]
            gold = {R.norm_text(x) for x in [A.canonical(f["pool"], it["gold"], l)] + A.aliases(f["pool"], it["gold"], l)}
            rows.append({"fact_id": it["fact_id"], "world": world, "q_lang": l, "out": o, "em": R.norm_text(o) in gold,
                         "script": R.in_target_script(o, l)})
    return rows


def gen_summary(rows) -> Dict[str, Dict]:
    out = {}
    for l in LANGS:
        v = [r for r in rows if r["q_lang"] == l]
        if v:
            out[l] = {"n": len(v), "exact_match_pct": round(100 * float(np.mean([r["em"] for r in v])), 1),
                      "target_script_pct": round(100 * float(np.mean([r["script"] for r in v])), 1)}
    return out


def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)
