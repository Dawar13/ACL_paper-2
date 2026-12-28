"""Retention probes. Texts and QA come from Belebele (FLORES passages + 4-way questions, parallel across
languages, CC-BY-SA 4.0). Passages are split by link into disjoint alarm / decision / final / spare sets."""
from __future__ import annotations

import json
import math
import os
import random
from typing import Dict, List

import torch

from . import config as C
from .evaluate import run_facts
from .modeling import cont_logprobs, prompt_ids, token_nll

BELEBELE = {"en": "eng_Latn", "de": "deu_Latn", "ru": "rus_Cyrl", "hi": "hin_Deva"}
QA_INSTR = "Read the passage and answer with the number of the correct option (1, 2, 3 or 4)."


def cache_belebele(data_dir: str, langs=C.LANGS) -> None:
    from datasets import load_dataset
    for l in langs:
        path = os.path.join(data_dir, f"belebele_{l}.jsonl")
        if os.path.exists(path):
            continue
        d = load_dataset("facebook/belebele", BELEBELE[l], split="test")
        with open(path, "w") as f:
            for x in d:
                f.write(json.dumps({k: x[k] for k in ("link", "question_number", "flores_passage", "question",
                                                      "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4",
                                                      "correct_answer_num")}, ensure_ascii=False) + "\n")


def belebele_sets(data_dir: str, langs=C.LANGS) -> Dict:
    """{lang: {"alarm_docs","dec_docs","dec2_docs","final_docs": [str], "alarm_qa","dec_qa","dec2_qa","final_qa": [dict]}}"""
    raw = {l: [json.loads(x) for x in open(os.path.join(data_dir, f"belebele_{l}.jsonl"))] for l in langs}
    links = sorted({x["link"] for x in raw["en"]})
    random.Random(f"{C.MASTER_SEED}:belebele").shuffle(links)
    groups = {"alarm": links[:32], "dec": links[32:232], "final": links[232:432], "dec2": links[432:]}
    out = {}
    for l in langs:
        by_link = {}
        for x in raw[l]:
            by_link.setdefault(x["link"], []).append(x)
        s = {}
        for g, ls in groups.items():
            s[f"{g}_docs"] = [by_link[k][0]["flores_passage"] for k in ls if k in by_link]
        # QA batches are disjoint BY PASSAGE: the decision batch takes whole passages (in shuffled order) until it has
        # 200 questions; the decision passages it did not need go to the second predesignated batch (borderline checks).
        qa_n = {"alarm": 32, "dec": 200, "final": 200}
        extra_dec2 = []
        for g, ls in groups.items():
            order = list(ls)
            random.Random(f"{C.MASTER_SEED}:qa:{g}").shuffle(order)
            qs, used = [], 0
            for k in order:
                pq = sorted(by_link.get(k, []), key=lambda z: z["question_number"])
                if g in qa_n and len(qs) >= qa_n[g]:
                    if g == "dec":
                        extra_dec2.extend(pq)
                    continue
                qs.extend(pq)
            s[f"{g}_qa"] = qs[:qa_n[g]] if g in qa_n else qs
        s["dec2_qa"] = extra_dec2 + s["dec2_qa"]
        out[l] = s
    return out


def ppl(model, tok, docs: List[str], max_len: int = 512) -> Dict:
    seqs = [tok(d, add_special_tokens=False)["input_ids"][:max_len] for d in docs]
    nll, n = token_nll(model, seqs, tok.pad_token_id)
    return {"nll": nll, "ntok": n, "nats_per_token": nll / max(1, n), "ppl": math.exp(nll / max(1, n))}


def mcq(model, tok, items: List[dict]) -> List[bool]:
    prompts, conts = [], []
    digits = [tok(str(k), add_special_tokens=False)["input_ids"] for k in (1, 2, 3, 4)]
    for x in items:
        q = (x["flores_passage"] + "\n\nQuestion: " + x["question"] + "\n" +
             "\n".join(f"{k}) {x[f'mc_answer{k}']}" for k in (1, 2, 3, 4)))
        p = prompt_ids(tok, q, QA_INSTR, "eval")
        for d in digits:
            prompts.append(p); conts.append(d)
    if not prompts:
        return []
    lp, _ = cont_logprobs(model, prompts, conts, tok.pad_token_id)
    lp = lp.view(-1, 4).cpu()
    return [int(lp[i].argmax()) + 1 == int(x["correct_answer_num"]) for i, x in enumerate(items)]


def health(model, tok, assets, bsets: Dict, dev_facts: List[dict], world: str, which: str = "dec",
           langs=C.LANGS, ctx_facts: int = None) -> Dict:
    """Retention for one state. world = the state's own world (context controls use that world's answers)."""
    out = {}
    facts = dev_facts if ctx_facts is None else dev_facts[:ctx_facts]
    for l in langs:
        s = bsets[l]
        p = ppl(model, tok, s[f"{which}_docs"])
        qa = mcq(model, tok, s[f"{which}_qa"]) if which != "alarm" else []
        rows = run_facts(model, tok, facts, assets, world, l, l, "heldout", "context")
        out[l] = {**p, "qa": qa, "qa_acc": 100 * sum(qa) / max(1, len(qa)) if qa else None,
                  "ctx": [r["correct"] for r in rows], "ctx_acc": 100 * sum(r["correct"] for r in rows) / max(1, len(rows)),
                  "ctx_rows": [{k: r[k] for k in ("fact_id", "entity", "changed", "template", "world", "correct", "correct_norm", "pred")}
                               for r in rows]}      # for the supplied-fact paired gap (reporting only)
    return out


def compare(parent: Dict, state: Dict, langs=C.LANGS) -> Dict:
    """Per-language deltas vs the parent on identical inputs (paired)."""
    res = {}
    for l in langs:
        a, b = parent[l], state[l]
        ratio = b["ppl"] / a["ppl"]
        qa_drop = None
        if a.get("qa") and b.get("qa"):
            qa_drop = 100 * (sum(a["qa"]) - sum(b["qa"])) / len(a["qa"])
        ctx_drop = 100 * (sum(a["ctx"]) - sum(b["ctx"])) / max(1, len(a["ctx"]))
        res[l] = {"ppl_ratio": ratio, "extra_nats": b["nats_per_token"] - a["nats_per_token"],
                  "qa_drop": qa_drop, "ctx_drop": ctx_drop, "ctx_acc": b["ctx_acc"],
                  "ppl_parent": a["ppl"], "ppl_state": b["ppl"], "ntok": b["ntok"]}
    return res
