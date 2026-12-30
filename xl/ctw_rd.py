"""Reader Distillation (RD), the CTW instruction's branch B4 method (30 Dec 2026).

The OCD-S2 recipe (xl/rpw.py train_arm, loss "ocd": token-level full-vocabulary KL(teacher || student) at the answer
positions, plus 0.1 * KL_keep; LoRA r16 on all blocks; 300 steps), with two changes:
  - the continuation is the frozen parent's own greedy answer, generated with the English fact line in the prompt and
    the instruction "Answer in {language}." for the question's language (OCD-S2: the argmax over the label pool);
  - questions are the parent's self-translations of the 6 English training phrasings (xl/liw.py self_translate,
    held-out templates excluded), in K languages; FR, ZH, ES and HI are never training languages when K <= 4.
The student prompt is the closed-book prompt (instruction + question). Nothing in any target language about any fact
comes from outside the model: the target-language answers are the parent's own generations.
"""
from __future__ import annotations

from collections import Counter
from typing import Dict, List, Sequence

import torch

from . import liw as L
from . import rpw as R
from .data import Assets
from .modeling import autocast, base_lm, im_end_id, prompt_ids

# K counts question languages including English, as the LIW curve over E did. Languages are added in a fixed order;
# FR and ZH enter only at K = 8, so at K <= 4 the unseen set is {FR, ZH, ES, HI} and at K = 8 it is {ES, HI}.
ORDER = ["en", "ru", "de", "ja", "ar", "ko", "fr", "zh"]
KSETS = {2: ORDER[:2], 4: ORDER[:4], 8: ORDER[:8]}
HELD_OUT = ("fr", "zh", "es", "hi")
LANG_NAME = {"en": "English", "de": "German", "ru": "Russian", "hi": "Hindi", "fr": "French", "zh": "Chinese",
             "es": "Spanish", "ja": "Japanese", "ar": "Arabic", "ko": "Korean"}
ANSWER_IN = "Answer in {name}."
GEN_TOKENS = 16

assert all(not (set(KSETS[k]) & set(HELD_OUT)) for k in KSETS if k <= 4)


def translations(parent, tok, assets: Assets, langs: Sequence[str]) -> Dict:
    """{lang: {rel: {"kept": [templates with {E}], "all": [...]}}} for every non-English language in `langs`."""
    L.LANG_NAME.update(LANG_NAME)
    other = [l for l in langs if l != "en"]
    rels = [r for r in R.RELATIONS]
    heldout = {l: {r: assets.question_sets(l, r)[1] for r in rels} for l in other}
    return L.self_translate(parent, tok, other, heldout)


def train_questions(f: dict, lang: str, tr: Dict) -> List[str]:
    if lang == "en":
        return list(f["questions_en"])
    return [t.replace("{E}", f["entity"]) for t in tr[lang][f["relation"]]["kept"]]


def teacher_context(f: dict, assets: Assets, world: str, lang: str) -> str:
    return R.en_fact_line(f, assets, world) + "\n" + ANSWER_IN.format(name=LANG_NAME[lang])


def rd_pair(tok, f: dict, assets: Assets, world: str, lang: str, q: str) -> Dict:
    """Student = closed-book training prompt; teacher = the same with the English fact line and the answer-language
    line before the question. Positions from the entity on are aligned at offset d (ok_e)."""
    instr = R.instruction(assets, lang)
    S = prompt_ids(tok, q, instr, "train")
    T = prompt_ids(tok, q, instr, "train", teacher_context(f, assets, world, lang))
    q0, e = R.anchors(tok, q, instr, "train", f["entity"], S)
    d = len(T) - len(S)
    return dict(S=S, T=T, q0=q0, e=e, d=d, ok_e=T[e + d:] == S[e:], ok_q=T[q0 + d:] == S[q0:])


@torch.no_grad()
def greedy_ids(model, tok, prompts: Sequence[List[int]], max_new: int = GEN_TOKENS, batch: int = 128,
               keep_unfinished: bool = False):
    """Greedy continuations as token ids, cut after the first end-of-turn token; None if none within max_new
    (keep_unfinished, laptop dry runs only: the max_new tokens plus end-of-turn instead of None)."""
    dev = next(model.parameters()).device
    lm = base_lm(model)
    stops = {im_end_id(tok), tok.eos_token_id}
    out = []
    for b0 in range(0, len(prompts), batch):
        ps = prompts[b0:b0 + batch]
        n = max(len(p) for p in ps)
        ids = torch.full((len(ps), n), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(ps), n), dtype=torch.long)
        for i, p in enumerate(ps):
            ids[i, n - len(p):] = torch.tensor(p)
            mask[i, n - len(p):] = 1
        with autocast():
            g = lm.generate(input_ids=ids.to(dev), attention_mask=mask.to(dev), max_new_tokens=max_new,
                            do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                            eos_token_id=sorted(stops), pad_token_id=tok.pad_token_id)
        for row in g[:, n:].tolist():
            k = next((i for i, t in enumerate(row) if t in stops), None)
            if k is None:
                out.append(row + [im_end_id(tok)] if keep_unfinished else None)
            else:
                out.append(row[:k] + [im_end_id(tok)])
    return out


def build_examples(parent, tok, facts: List[dict], assets: Assets, world: str, langs: Sequence[str], tr: Dict,
                   keep_unfinished: bool = False):
    """(examples, data log) for rpw.train_arm(examples=...). Every (fact, language, kept phrasing) gives one example
    whose continuation is the parent's answer to the teacher prompt. Dropped: misaligned prompts, unfinished or empty
    answers. gold_match (answer text equals a gold label or alias in that language, normalised) is logged only."""
    pairs, meta = [], []
    total, dropped = Counter(), Counter()
    for f in facts:
        for lang in langs:
            for q in train_questions(f, lang, tr):
                total[lang] += 1
                try:
                    pr = rd_pair(tok, f, assets, world, lang, q)
                except (ValueError, AssertionError):
                    dropped[lang + ":anchor"] += 1
                    continue
                if not pr["ok_e"]:
                    dropped[lang + ":align"] += 1
                    continue
                pairs.append(pr)
                meta.append((f, lang))
    conts = greedy_ids(parent, tok, [p["T"] for p in pairs], keep_unfinished=keep_unfinished)
    ex, gm, samples = [], Counter(), {}
    for pr, (f, lang), c in zip(pairs, meta, conts):
        if c is None or len(c) < 2:
            dropped[lang + ":answer"] += 1
            continue
        text = tok.decode(c[:-1], skip_special_tokens=True).strip()
        gold = assets.aliases(f["pool"], f["answer_" + world], lang) + [f["answer_" + world]]
        gm[lang + ":n"] += 1
        gm[lang + ":match"] += int(R.norm_text(text) in {R.norm_text(x) for x in gold})
        samples.setdefault(lang, [])
        if len(samples[lang]) < 5:
            samples[lang].append({"q": f["entity"], "answer": text, "gold": f["answer_" + world]})
        ex.append(dict(pr, cont=c, lang=lang, fact_id=f["fact_id"]))
    log = {"total": dict(total), "dropped": dict(dropped), "n_examples": len(ex),
           "teacher_gold_match_pct": {l: round(100 * gm[l + ":match"] / gm[l + ":n"], 1)
                                      for l in langs if gm[l + ":n"]},
           "samples": samples}
    return ex, log


def spec_for(n_layers: int) -> Dict:
    """The OCD-S2 recipe's spec on this model: full-vocabulary answer KL + keep, LoRA on every block."""
    return R.arm_spec("OCD", n_layers)
