"""Closed-set fact scoring, supplied-context controls, cross question/answer diagnosis, greedy generation."""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional

import torch

from . import config as C
from .data import Assets
from .modeling import answer_ids, cont_logprobs, greedy_batch, prompt_ids

SEP = " — "


def items_for(facts: List[dict], assets: Assets, tok, world: str, q_lang: str, a_lang: Optional[str] = None,
              tset: str = "heldout", condition: str = "closed", wrapper: str = "eval",
              template_ids: Optional[List[int]] = None) -> List[dict]:
    """One item per (fact, template). condition: closed | context (world's answer supplied) | conflict
    (the other world's answer supplied)."""
    a_lang = a_lang or q_lang
    instr = assets.instruction(q_lang)
    items = []
    for f in facts:
        if q_lang == "en":
            qs = f["questions_en"] if tset == "train" else f["questions_en_heldout"]
        else:
            tr, ho = assets.question_sets(q_lang, f["relation"])
            qs = [q.format(E=f["entity"]) for q in (tr if tset == "train" else ho)]
        sem = assets.pool_labels(f["pool"])
        gold = f["answer_" + world]
        ctx = None
        if condition in ("context", "conflict"):
            shown = gold if condition == "context" else f["answer_" + ("B" if world == "A" else "A")]
            ctx = f["entity"] + SEP + assets.relation_name(q_lang, f["relation"]) + ": " + assets.canonical(f["pool"], shown, a_lang)
        for t, q in enumerate(qs):
            if template_ids is not None and t not in template_ids:
                continue
            items.append({"fact_id": f["fact_id"], "entity": f["entity"], "relation": f["relation"], "changed": f["changed"],
                          "world": world, "q_lang": q_lang, "a_lang": a_lang, "tset": tset, "template": t,
                          "condition": condition, "prompt": prompt_ids(tok, q, instr, wrapper, ctx),
                          "sem": sem, "gold": gold, "other": f["answer_" + ("B" if world == "A" else "A")],
                          "cands": [answer_ids(tok, assets.canonical(f["pool"], s, a_lang)) for s in sem]})
    return items


def score_items(model, tok, items: List[dict], keep_scores: bool = False) -> List[dict]:
    prompts, conts, owner = [], [], []
    for k, it in enumerate(items):
        for c in it["cands"]:
            prompts.append(it["prompt"]); conts.append(c); owner.append(k)
    if not prompts:
        return []
    lp, nt = cont_logprobs(model, prompts, conts, tok.pad_token_id)
    lp, nt = lp.cpu(), nt.cpu()
    rows, pos = [], 0
    for it in items:
        K = len(it["cands"])
        s, n = lp[pos:pos + K], nt[pos:pos + K].float()
        pos += K
        pred = it["sem"][int(s.argmax())]
        pred_n = it["sem"][int((s / n).argmax())]
        gi, oi = it["sem"].index(it["gold"]), it["sem"].index(it["other"])
        r = {k: it[k] for k in ("fact_id", "entity", "relation", "changed", "world", "q_lang", "a_lang", "tset",
                                "template", "condition", "gold")}
        r.update(pred=pred, correct=pred == it["gold"], pred_norm=pred_n, correct_norm=pred_n == it["gold"],
                 lp_gold=float(s[gi]), lp_other=float(s[oi]), n_cands=K)
        if keep_scores:
            r["scores"] = [round(float(x), 4) for x in s]
        rows.append(r)
    return rows


def run_facts(model, tok, facts, assets, world, q_lang, a_lang=None, tset="heldout", condition="closed", **kw):
    return score_items(model, tok, items_for(facts, assets, tok, world, q_lang, a_lang, tset, condition), **kw)


# ---------------- generation ----------------
_PUNCT = re.compile(r"[\W_]+", re.UNICODE)


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFC", s).lower()
    s = "".join(ch if not unicodedata.category(ch).startswith("P") else " " for ch in s)
    return " ".join(s.split())


def _starts(out: str, alias: str) -> bool:
    a = normalize(alias)
    return bool(a) and (out == a or out.startswith(a + " "))


def judge(output: str, gold: str, pool_sems: List[str], assets: Assets, pool: str, lang: str) -> str:
    """correct | wrong | missing | english_correct (gold given in English for a non-English query) | ambiguous"""
    out = normalize(output)
    hits = [s for s in pool_sems if any(_starts(out, a) for a in assets.aliases(pool, s, lang))]
    if len(hits) > 1:
        hits = [h for h in hits if any(normalize(a) == out for a in assets.aliases(pool, h, lang))] or hits
    if len(hits) == 1:
        return "correct" if hits[0] == gold else "wrong"
    if len(hits) > 1:
        return "ambiguous"
    if lang != "en" and any(_starts(out, a) for a in assets.aliases(pool, gold, "en")):
        return "english_correct"
    return "missing"


@torch.no_grad()
def run_generation(model, tok, facts, assets, world, lang, template: int = 0) -> List[dict]:
    its = items_for(facts, assets, tok, world, lang, lang, "heldout", "closed", template_ids=[template])
    outs = greedy_batch(model, tok, [it["prompt"] for it in its])
    pools = {f["fact_id"]: f["pool"] for f in facts}
    rows = []
    for it, out in zip(its, outs):
        verdict = judge(out, it["gold"], it["sem"], assets, pools[it["fact_id"]], lang)
        rows.append({"fact_id": it["fact_id"], "entity": it["entity"], "relation": it["relation"], "changed": it["changed"],
                     "world": world, "lang": lang, "generated": out, "verdict": verdict, "correct": verdict == "correct"})
    return rows
