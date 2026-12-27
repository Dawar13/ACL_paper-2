"""Evaluate fact reading in one language under one or two memory worlds.

Scoring (both reported):
  - closed-set: rank all pool labels (in the reading language) by log P(label | prompt); correct if
    the gold label wins. Robust for small models; this is the main Gate metric.
  - generation: greedy decode up to 12 tokens; correct if normalised output starts with a gold label/alias.

Conditions:
  - "memory":  question only (the fact must come from memory)
  - "ceiling": the fact is given in context in the reading language ("<E> — <relation name>: <label>")
               with the BASE memory (no writes) -> measures the model's competence in that language.

Output rows (one per fact): fact_id, entity, relation, changed, lang, correct_A, correct_B, logp margins.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

import torch

from ..model.retrofit import get_memories, set_language
from ..train.losses import answer_logprob
from ..utils.snapshot import World, load_world
from .metrics import match

SEP = " — "


def build_prompt_ids(tok, question: str, instruction: str, context: Optional[str] = None) -> List[int]:
    content = instruction + "\n" + (context + "\n" if context else "") + question
    text = tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def candidate_ids(tok, label: str) -> List[int]:
    return tok(label, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def closed_set_scores(model, tok, prompt_ids: List[int], labels: List[str], pad_id: int) -> torch.Tensor:
    cands = [candidate_ids(tok, l) for l in labels]
    return answer_logprob(model, [prompt_ids] * len(cands), cands, pad_id=pad_id, chunk=max(16, len(cands)))


@torch.no_grad()
def greedy(model, tok, prompt_ids: List[int], max_new_tokens: int = 12) -> str:
    dev = next(model.parameters()).device
    ids = torch.tensor([prompt_ids], device=dev)
    out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                         do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0, len(prompt_ids):], skip_special_tokens=True)


def first_label(labels: Dict, pool: str, en_label: str, lang: str) -> str:
    vals = labels[pool][en_label].get(lang) or labels[pool][en_label]["en"]
    return vals[0]


@torch.no_grad()
def _scores_with_en_routing(model, tok, mems, p_target, p_en, labels_list, pad_id, adapter_lang=None):
    """Routing-replay intervention: force the slots/weights the memory used at the last English prompt
    position onto the last target-language prompt position (all other positions untouched)."""
    from .interventions import clear_override, record_routing, set_routing_override
    dev = next(model.parameters()).device
    ids_en = torch.tensor([p_en], device=dev)
    set_language(model, None)  # English reads through the base interface
    rout = record_routing(model, mems, ids_en, torch.ones_like(ids_en),
                          torch.tensor([len(p_en) - 1], device=dev))
    set_language(model, adapter_lang)
    cands = [candidate_ids(tok, l) for l in labels_list]
    out, chunk = [], 16
    for c0 in range(0, len(cands), chunk):
        cc = cands[c0:c0 + chunk]
        B = len(cc)
        L = len(p_target) + max(len(c) for c in cc)
        rout_b = [(i.expand(B, -1).contiguous(), w.expand(B, -1).contiguous()) for i, w in rout]
        set_routing_override(mems, rout_b, L, torch.full((B,), len(p_target) - 1, device=dev, dtype=torch.long))
        out.append(answer_logprob(model, [p_target] * B, cc, pad_id=pad_id, chunk=B))
        clear_override(mems)
    return torch.cat(out)


@torch.no_grad()
def evaluate(model, tok, facts: List[dict], lang: str, templates: Dict, labels: Dict,
             worlds: Dict[str, World], base_values, condition: str = "memory", question_set: str = "questions",
             adapter_lang: Optional[str] = None, use_generation: bool = False, q_index: int = 0,
             replay_en_templates: Optional[Dict] = None, ceiling_world: Optional[World] = None) -> List[dict]:
    """worlds: {'A': World, 'B': World}. For condition='ceiling' worlds are ignored (base memory).
    replay_en_templates: if given, run the routing-replay intervention (English routing forced)."""
    mems = get_memories(model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    set_language(model, adapter_lang)
    instr = templates.get("_instruction", "Answer with only the answer, in one or two words.")
    rows = {f["fact_id"]: {"fact_id": f["fact_id"], "entity": f["entity"], "relation": f["relation"],
                           "changed": f["changed"], "lang": lang, "condition": condition} for f in facts}
    world_names = ["A", "B"] if condition == "memory" else ["A", "B"]
    for wname in world_names:
        if condition == "memory":
            load_world(mems, base_values, worlds[wname])
        else:
            load_world(mems, base_values, ceiling_world or World(rows=[torch.empty(0, dtype=torch.long)] * len(mems),
                                                                 data=[torch.empty(0)] * len(mems)))
        for f in facts:
            rel_t = templates[f["relation"]]
            qs = rel_t[question_set] if question_set in rel_t else rel_t["questions"]
            q = qs[min(q_index, len(qs) - 1)].format(E=f["entity"])
            gold_en = f["answer_" + wname]
            gold = labels[f["pool"]][gold_en].get(lang) or labels[f["pool"]][gold_en]["en"]
            ctx = None
            if condition == "ceiling":
                ctx = f["entity"] + SEP + rel_t.get("relation_name", f["relation"]) + ": " + gold[0]
            p = build_prompt_ids(tok, q, instr, ctx)
            pool_labels = [first_label(labels, f["pool"], x, lang) for x in labels[f["pool"]]]
            if f["pool"] == "years":
                pool_labels = [str(y) for y in range(1950, 2020)]
            if replay_en_templates is not None and condition == "memory":
                qe = replay_en_templates[f["relation"]]["questions"]
                p_en = build_prompt_ids(tok, qe[min(q_index, len(qe) - 1)].format(E=f["entity"]),
                                        replay_en_templates.get("_instruction", instr))
                sc = _scores_with_en_routing(model, tok, mems, p, p_en, pool_labels, pad_id, adapter_lang)
            else:
                sc = closed_set_scores(model, tok, p, pool_labels, pad_id)
            pred = pool_labels[int(sc.argmax())]
            ok = match(pred, gold, mode="exact")
            r = rows[f["fact_id"]]
            r[f"correct_{wname}"] = bool(ok)
            r[f"pred_{wname}"] = pred
            # sensitivity check (not a gate metric): per-token mean log-prob, removes the bias toward short labels
            n_tok = torch.tensor([len(candidate_ids(tok, l)) for l in pool_labels], device=sc.device, dtype=sc.dtype)
            r[f"correct_{wname}_tokmean"] = bool(match(pool_labels[int((sc / n_tok).argmax())], gold, mode="exact"))
            if use_generation:
                g = greedy(model, tok, p)
                r[f"gen_{wname}"] = g
                r[f"gen_correct_{wname}"] = bool(match(g, gold, mode="prefix"))
    set_language(model, None)
    return list(rows.values())


def save_rows(rows: List[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
