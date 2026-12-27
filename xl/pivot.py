"""Translate-test pivot baseline: translate the target-language question to English with NLLB-200
(600M distilled), ask the same English-trained writer, map the semantic answer back. Reported against
the readers together with its extra latency and model size; never used to pass a gate."""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np
import torch

from . import metrics as M
from .evaluate import score_items
from .modeling import answer_ids, device, prompt_ids

NLLB_CODES = {"en": "eng_Latn", "de": "deu_Latn", "ru": "rus_Cyrl", "hi": "hin_Deva"}
NLLB_ID = "facebook/nllb-200-distilled-600M"
NLLB_REV = "f8d333a098d19b4fd9a8b18f94170487ad3f821d"   # snapshot used for the Phase 1 template translation


class Translator:
    def __init__(self, model_id: str = NLLB_ID):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        rev = NLLB_REV if model_id == NLLB_ID else None
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=rev)
        dt = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_id, torch_dtype=dt, revision=rev).to(device()).eval()

    @torch.no_grad()
    def __call__(self, texts: List[str], src: str, tgt: str = "en", batch: int = 64) -> List[str]:
        self.tok.src_lang = NLLB_CODES[src]
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok(texts[i:i + batch], return_tensors="pt", padding=True).to(device())
            gen = self.model.generate(**enc, forced_bos_token_id=self.tok.convert_tokens_to_ids(NLLB_CODES[tgt]),
                                      num_beams=4, max_new_tokens=64)
            out += self.tok.batch_decode(gen, skip_special_tokens=True)
        return out


def pivot_eval(env, banks: Dict, decision: List[str], langs: List[str]) -> Dict:
    ctx, tok, A = env.ctx, env.tok, env.assets
    cache_p = os.path.join(ctx.run_dir, "pivot_translations.json")
    cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {}
    facts = [f for s in decision for f in env.facts(s)]
    qs = {}
    for l in langs:
        for f in facts:
            _, ho = A.question_sets(l, f["relation"])
            for t, q in enumerate(ho):
                qs[(l, f["fact_id"], t)] = q.format(E=f["entity"])
    todo = {l: sorted({q for (ll, _, _), q in qs.items() if ll == l and f"{l}|{q}" not in cache}) for l in langs}
    lat = {}
    if any(todo.values()):
        tr = Translator()
        for l in langs:
            if todo[l]:
                t0 = time.time()
                outs = tr(todo[l], l)
                for q, o in zip(todo[l], outs):
                    cache[f"{l}|{q}"] = o
                lat[f"{l}_batched_sec_per_q"] = (time.time() - t0) / len(todo[l])
            t0 = time.time()
            for q in todo[l][:20] or list(qs.values())[:20]:
                tr([q], l, batch=1)
            lat[f"{l}_single_sec_per_q"] = (time.time() - t0) / 20
        json.dump(cache, open(cache_p, "w"), ensure_ascii=False, indent=0)
        del tr
    fmap = {f["fact_id"]: f for f in facts}
    preserved = {l: float(np.mean([fmap[fid]["entity"] in cache[f"{l}|{q}"] for (ll, fid, t), q in qs.items() if ll == l])) for l in langs}
    out = {"entity_preserved": preserved, "latency": lat, "nllb": NLLB_ID}
    for wk, bank in banks.items():
        out[wk] = {}
        for l in langs:
            rows = []
            for s in decision:
                for w in ("A", "B"):
                    items = []
                    for f in env.facts(s):
                        _, ho = A.question_sets(l, f["relation"])
                        for t in range(len(ho)):
                            en_q = cache[f"{l}|{qs[(l, f['fact_id'], t)]}"]
                            sem = A.pool_labels(f["pool"])
                            items.append({"fact_id": f["fact_id"], "entity": f["entity"], "relation": f["relation"],
                                          "changed": f["changed"], "world": w, "q_lang": l, "a_lang": "en", "tset": "heldout",
                                          "template": t, "condition": "pivot", "gold": f["answer_" + w],
                                          "other": f["answer_" + ("B" if w == "A" else "A")], "sem": sem,
                                          "prompt": prompt_ids(tok, en_q, A.instruction("en"), "eval"),
                                          "cands": [answer_ids(tok, A.canonical(f["pool"], x, "en")) for x in sem]})
                    rows += score_items(bank.use(s + w), tok, items)
            ctx.append_rows("predictions.jsonl", rows, {"writer": wk, "split": "+".join(decision), "reader": "pivot_nllb"})
            out[wk][l] = M.summary(rows)
    return out
