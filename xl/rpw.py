"""Read-Point Writing (RPW) and its baselines: Phase 1 final (owner instruction 29 Dec 2026; DECISIONS_LOG 13:10 UTC).

Teacher = the frozen parent (adapters disabled, no grad) with the English fact line in the prompt (dossier B0 format);
student = the trained model, same prompt without the fact line. Positions are aligned from the last token of the entity
in the question to the end of the continuation, at the same offset after the fact line (token ids must be identical).

  RPW  L = mean_p ||h_S(p) - h_T(p)||^2 / ||h_T(p)||^2 at block t (24)            + L_keep, LoRA on blocks 0..t
  OCD  L = KL(teacher || student) at the final prompt and answer positions          + L_keep, LoRA on all blocks
  DCD  L = mean_l mean_p ||h_S - h_T||_1 / ||h_T||_1 over all blocks + OCD KL       + L_keep, LoRA on all blocks
  LEG  L = CE(English answer) + 3 (L_rd + L_kp) (LEGIBLE, one hop)                           LoRA on all blocks
  L_keep = 0.1 [KL(parent || student) on 8 background sentences + at the answer positions of 4 supplied-fact prompts]

"Block L" state = residual stream after decoder block L (0-based), as in xl/dossier.py."""
from __future__ import annotations

import hashlib
import math
import os
import random
import time
import unicodedata
from collections import Counter
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from . import config as C
from .data import EN_INSTRUCTION, RELATIONS, Assets
from .evaluate import SEP, items_for
from .modeling import (EVAL_SYSTEM, _head_fp32, _head_logprobs, answer_ids, autocast, body_head, cont_logprobs, greedy,
                       layers, prompt_ids, train_attention)
from .phase1b import KL_MAXLEN, KL_PER_LANG, LABEL_LANGS, Capture, _h, _pad, _replace, label_token_index
from .writers import build_examples, make_trainable, save_state, stable_seed

T_STAR = 24                    # dossier B1/B3 read-complete block
T_EARLY = 20                   # ablation A4
KEEP_W = 0.1
SUP_PER_STEP = 4
SUP_LANGS = ["en", "de", "ru", "hi"]
SETTING_LANGS = {"S1": ["en"], "S2": ["en", "de", "ru"]}
STEPS = {"S1": 150, "S2": 300}
LEG_W, LEG_DESC, LEG_OTHERS = 3.0, 4, 3
LR = C.WRITERS["lora"]["lr"]   # 2e-4


def arm_spec(arm: str, n_layers: int, t_star: int = T_STAR, t_early: int = T_EARLY) -> Dict:
    last = n_layers - 1
    rpw = dict(loss="rpw", t=t_star, lora_max=t_star, pos="aligned", word=0.0, keep=True)
    specs = {"RPW": rpw,
             "OCD": dict(loss="ocd", lora_max=last, keep=True),
             "DCD": dict(loss="dcd", lora_max=last, keep=True),
             "LEG": dict(loss="leg", t=t_star, lora_max=last, keep=False),
             "A1_word": dict(rpw, word=1.0),
             "A2_allblocks": dict(rpw, lora_max=last),
             "A3_onepos": dict(rpw, pos="final"),
             "A4_t20": dict(rpw, t=t_early, lora_max=t_early)}
    return dict(specs[arm])


def lora_regex(maxl: int) -> str:
    """LoRA on q/k/v/o/gate/up/down in blocks 0..maxl only (same pattern as dossier B5)."""
    ls = "|".join(str(i) for i in range(maxl + 1))
    return rf".*\.layers\.({ls})\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


# ---------------------------------------------------------------- prompts and aligned positions
def chat_text(tok, question: str, instruction: str, wrapper: str, context: Optional[str] = None):
    """The exact text prompt_ids tokenizes (xl/modeling.py), and its user turn."""
    user = instruction + "\n" + (context + "\n" if context else "") + question
    msgs = ([{"role": "system", "content": EVAL_SYSTEM}] if wrapper == "eval" else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), user


def anchors(tok, question: str, instruction: str, wrapper: str, entity: str, prompt: List[int]):
    """(first question token, last entity token) indices in the student prompt (no fact line)."""
    text, user = chat_text(tok, question, instruction, wrapper)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) != list(prompt):
        raise AssertionError("student prompt text does not reproduce prompt_ids")
    q0 = text.index(user) + len(instruction) + 1
    assert text[q0:q0 + len(question)] == question
    e0 = question.rfind(entity)
    if e0 < 0:
        raise ValueError(f"entity {entity!r} not in question {question!r}")
    a, b = q0 + e0, q0 + e0 + len(entity)
    offs = enc["offset_mapping"]
    qt = [k for k, (s, e) in enumerate(offs) if s < q0 + len(question) and e > q0]
    et = [k for k, (s, e) in enumerate(offs) if s < b and e > a]
    return qt[0], et[-1]


def en_fact_line(f: dict, assets: Assets, world: str) -> str:
    return f["entity"] + SEP + assets.relation_name("en", f["relation"]) + ": " + \
        assets.canonical(f["pool"], f["answer_" + world], "en")


def instruction(assets: Assets, lang: str) -> str:
    return EN_INSTRUCTION if lang == "en" else assets.instruction(lang)


def questions(f: dict, assets: Assets, lang: str, tset: str) -> List[str]:
    if lang == "en":
        return f["questions_en"] if tset == "train" else f["questions_en_heldout"]
    tr, ho = assets.question_sets(lang, f["relation"])
    return [q.replace("{E}", f["entity"]) for q in (tr if tset == "train" else ho)]


def make_pair(tok, f: dict, assets: Assets, world: str, lang: str, q: str, wrapper: str) -> Dict:
    instr = instruction(assets, lang)
    S = prompt_ids(tok, q, instr, wrapper)
    T = prompt_ids(tok, q, instr, wrapper, en_fact_line(f, assets, world))
    q0, e = anchors(tok, q, instr, wrapper, f["entity"], S)
    d = len(T) - len(S)
    return dict(S=S, T=T, q0=q0, e=e, d=d, ok_e=T[e + d:] == S[e:], ok_q=T[q0 + d:] == S[q0:])


@torch.no_grad()
def teacher_labels(parent, tok, facts: List[dict], assets: Assets, world: str, lang: str) -> Dict[tuple, Dict]:
    """(fact_id, training phrasing) -> the parent's argmax over the `lang` pool with the English fact in the
    training-wrapper prompt (S2 continuation; DECISIONS_LOG item 4). gold_match is logged, never used."""
    prompts, conts, owner = [], [], []
    for f in facts:
        for t, q in enumerate(questions(f, assets, lang, "train")):
            p = make_pair(tok, f, assets, world, lang, q, "train")["T"]
            for s in assets.pool_labels(f["pool"]):
                prompts.append(p); conts.append(answer_ids(tok, assets.canonical(f["pool"], s, lang)))
                owner.append((f["fact_id"], t, s))
    lp, _ = cont_logprobs(parent, prompts, conts, tok.pad_token_id)
    best = {}
    for (fid, t, s), v in zip(owner, lp.tolist()):
        if (fid, t) not in best or v > best[(fid, t)][1]:
            best[(fid, t)] = (s, v)
    gold = {f["fact_id"]: f["answer_" + world] for f in facts}
    return {k: {"sem": s, "gold_match": s == gold[k[0]]} for k, (s, _) in best.items()}


def build_train(tok, facts: List[dict], assets: Assets, world: str, setting: str, tlabels: Optional[Dict] = None):
    """Training examples (one per fact x training phrasing x question language of the setting) and drop counts.
    S1 order = writers.build_examples order (fact, then phrasing)."""
    ex, dropped, total = [], Counter(), Counter()
    for f in facts:
        for lang in SETTING_LANGS[setting]:
            for t, q in enumerate(questions(f, assets, lang, "train")):
                total[lang] += 1
                pr = make_pair(tok, f, assets, world, lang, q, "train")
                if lang == "en":
                    cont = answer_ids(tok, f["answer_" + world])         # gold English label (as W0)
                else:
                    cont = answer_ids(tok, assets.canonical(f["pool"], tlabels[lang][(f["fact_id"], t)]["sem"], lang))
                if not pr["ok_e"]:
                    dropped[lang] += 1
                    continue
                ex.append(dict(pr, cont=cont, lang=lang, fact_id=f["fact_id"]))
    return ex, {"total": dict(total), "dropped": dict(dropped)}


def keep_items(tok, facts: List[dict], assets: Assets, world: str) -> Dict[str, Dict[str, List[tuple]]]:
    """fact_id -> lang -> [(prompt, gold continuation)]: Phase 1 supplied-fact prompts, training phrasings."""
    out: Dict[str, Dict[str, List[tuple]]] = {}
    for l in SUP_LANGS:
        for it in items_for(facts, assets, tok, world, l, l, "train", "context"):
            out.setdefault(it["fact_id"], {}).setdefault(l, []).append((it["prompt"], it["cands"][it["sem"].index(it["gold"])]))
    return out


# ---------------------------------------------------------------- loss terms
def _kl(lq_h, lp_h, hw, hb):
    """KL(parent || student) over the full vocabulary, FP32, mean over positions."""
    with torch.autocast(device_type=lq_h.device.type, enabled=False):
        lp = F.log_softmax(F.linear(lp_h.float(), hw, hb), -1)
        lq = F.log_softmax(F.linear(lq_h.float(), hw, hb), -1)
        return F.kl_div(lq, lp, log_target=True, reduction="batchmean")


def _pred_positions(prompts: Sequence[List[int]], conts: Sequence[List[int]], offs: Optional[Sequence[int]] = None):
    """(rows, student positions, teacher positions, targets): the positions that predict each continuation token."""
    rr, ps, pt, tg = [], [], [], []
    for r, (p, c) in enumerate(zip(prompts, conts)):
        for k, x in enumerate(c):
            rr.append(r); ps.append(len(p) - 1 + k); pt.append(len(p) - 1 + k + (offs[r] if offs else 0)); tg.append(x)
    return rr, ps, pt, tg


def keep_terms(model, body, hw, hb, bt: List[dict], sup: Dict, ktok: Dict, krng, srng, pad, dev) -> Dict:
    ks = [s for l in LABEL_LANGS for s in krng.sample(ktok[l], KL_PER_LANG)]
    kid, kmask = _pad(ks, pad, dev)
    valid = kmask.bool()
    with torch.no_grad(), model.disable_adapter(), autocast():
        hp = body(input_ids=kid, attention_mask=kmask).last_hidden_state[valid]
    with autocast():
        hq = body(input_ids=kid, attention_mask=kmask).last_hidden_state[valid]
    out = {"kl_bg": _kl(hq, hp, hw, hb)}
    fids = list(dict.fromkeys(b["fact_id"] for b in bt))
    srng.shuffle(fids)
    pairs = [srng.choice(sup[fid][SUP_LANGS[j % len(SUP_LANGS)]]) for j, fid in enumerate(fids[:SUP_PER_STEP])]
    seqs = [p + c for p, c in pairs]
    rr, ps, _, _ = _pred_positions([p for p, _ in pairs], [c for _, c in pairs])
    ids, mask = _pad(seqs, pad, dev)
    R, P = torch.tensor(rr, device=dev), torch.tensor(ps, device=dev)
    with torch.no_grad(), model.disable_adapter(), autocast():
        hp = body(input_ids=ids, attention_mask=mask).last_hidden_state[R, P]
    with autocast():
        hq = body(input_ids=ids, attention_mask=mask).last_hidden_state[R, P]
    out["kl_sup"] = _kl(hq, hp, hw, hb)
    return out


def distill_terms(model, body, hw, hb, bt: List[dict], spec: Dict, n_layers: int, pad, dev) -> Dict:
    """Loss parts of one batch. spec["answer"] == "ce" (OCD only; v7 B4, T7 with hard targets): the answer loss is the
    token CE on the continuation (the teacher's greedy tokens), so the teacher pass is skipped and no kl_out is made."""
    kind = spec["loss"]
    hard = spec.get("answer") == "ce"
    if hard and kind != "ocd":
        raise ValueError(f"answer='ce' is an OCD option, not {kind!r}")
    capl = list(range(n_layers)) if kind == "dcd" else ([spec["t"]] if kind == "rpw" else [])
    one = spec.get("pos") == "final"
    rr, ps, pt = [], [], []
    for r, b in enumerate(bt):
        start = len(b["S"]) - 1 if one else b["e"]
        end = len(b["S"]) if one else len(b["S"]) + len(b["cont"])
        for p in range(start, end):
            rr.append(r); ps.append(p); pt.append(p + b["d"])
    qr, qs, qt, tg = _pred_positions([b["S"] for b in bt], [b["cont"] for b in bt], [b["d"] for b in bt])
    R, PS, PT = (torch.tensor(x, device=dev) for x in (rr, ps, pt))
    QR, QS, QT, TG = (torch.tensor(x, device=dev) for x in (qr, qs, qt, tg))
    idsT, mT = _pad([b["T"] + b["cont"] for b in bt], pad, dev)
    idsS, mS = _pad([b["S"] + b["cont"] for b in bt], pad, dev)
    cap = Capture(model, capl) if capl else None
    try:
        if not hard:
            with torch.no_grad(), model.disable_adapter(), autocast():
                lastT = body(input_ids=idsT, attention_mask=mT).last_hidden_state
        hT = {l: cap.out[l][R, PT].float() for l in capl}
        with autocast():
            lastS = body(input_ids=idsS, attention_mask=mS).last_hidden_state
        hS = {l: cap.out[l][R, PS].float() for l in capl}
    finally:
        if cap is not None:
            cap.remove()
    out = {}
    with torch.autocast(device_type=dev.type if hasattr(dev, "type") else "cuda", enabled=False):
        lpS = F.log_softmax(F.linear(lastS[QR, QS].float(), hw, hb), -1)
        tok_lp = lpS.gather(1, TG[:, None]).squeeze(1)
        out["ce"] = -tok_lp.mean()
        en = torch.tensor([bt[r]["lang"] == "en" for r in qr], device=dev)
        out["ce_en"] = (-tok_lp[en].mean()).detach() if bool(en.any()) else torch.tensor(float("nan"))
        if kind in ("ocd", "dcd") and not hard:
            lpT = F.log_softmax(F.linear(lastT[QR, QT].float(), hw, hb), -1)
            out["kl_out"] = F.kl_div(lpS, lpT, log_target=True, reduction="batchmean")     # KL(teacher || student)
        if kind == "rpw":
            t = spec["t"]
            out["read"] = ((hS[t] - hT[t]).pow(2).sum(-1) / hT[t].pow(2).sum(-1)).mean()
        if kind == "dcd":
            out["dcd"] = torch.stack([((hS[l] - hT[l]).abs().sum(-1) / hT[l].abs().sum(-1)).mean() for l in capl]).mean()
    return out


# ---------------------------------------------------------------- LEGIBLE (one hop)
SEED_NP = {"hq_country": "the country where {E} has its headquarters",
           "founding_city": "the city where {E} was founded",
           "founding_year": "the year in which {E} was founded",
           "sport": "the sport that {E} sponsors",
           "logo_color": "the main colour of the {E} logo",
           "mascot": "the animal that is the mascot of {E}"}
PLACEHOLDER = "Zorvexa"
LEG_HEADER = "Rewrite each question as a short noun phrase that names its answer.\n\n"
DESC_TEXT = "This is about {d}."


@torch.no_grad()
def leg_descriptions(parent, tok, one_fact_per_rel: Dict[str, dict]) -> Dict[str, Dict]:
    """4 English noun-phrase descriptions per relation, generated greedily by the parent from a five-shot prompt over the
    other relations (one hand-written seed each). Fallback to the relation's own seed is counted."""
    out = {}
    for r in RELATIONS:
        shots = ""
        for r2 in RELATIONS:
            if r2 == r:
                continue
            f2 = one_fact_per_rel[r2]
            q2 = f2["questions_en"][0].replace(f2["entity"], PLACEHOLDER)
            shots += f"Question: {q2}\nNoun phrase: {SEED_NP[r2].replace('{E}', PLACEHOLDER)}\n\n"
        f = one_fact_per_rel[r]
        got, raw = [], []
        for q in f["questions_en"]:
            if len(got) == LEG_DESC:
                break
            qq = q.replace(f["entity"], PLACEHOLDER)
            ids = tok(LEG_HEADER + shots + f"Question: {qq}\nNoun phrase:", add_special_tokens=False)["input_ids"]
            gen = greedy(parent, tok, ids, max_new_tokens=20)
            line = gen.strip().split("\n")[0].strip().rstrip(".").strip()
            raw.append({"question": qq, "output": gen})
            if PLACEHOLDER in line and line not in got and len(line) <= 120 and "{" not in line:
                got.append(line)
        n_fb = 0
        seed = SEED_NP[r].replace("{E}", PLACEHOLDER)
        while len(got) < LEG_DESC:
            got.append(seed); n_fb += 1
        out[r] = {"descriptions": [g.replace(PLACEHOLDER, "{E}") for g in got], "raw": raw, "n_fallback": n_fb}
    return out


def desc_text(desc: str, entity: str):
    d = desc.replace("{E}", entity)
    text = DESC_TEXT.format(d=d)
    s = text.index(d)
    return text, s, s + len(d)


def leg_terms(model, body, hw, hb, bt: List[dict], leg: Dict, world: str, t: int, lrng, tok, pad, dev) -> Dict:
    """CE on the English answer (W0 data) + L_rd (description of the batch's facts -> c_en(o) of the parent at block t)
    + L_kp (descriptions of 3 split-V entities of the same relation held at the parent's own states)."""
    qr, qs, _, tg = _pred_positions([b["S"] for b in bt], [b["cont"] for b in bt])
    ids, mask = _pad([b["S"] + b["cont"] for b in bt], pad, dev)
    facts = list({b["f"]["fact_id"]: b["f"] for b in bt}.values())
    rd, kp = [], []
    for f in facts:
        rd.append((desc_text(lrng.choice(leg["desc"][f["relation"]]["descriptions"]), f["entity"]),
                   leg["conc"][(f["pool"], f["answer_" + world])]))
        pool = leg["others"][f["relation"]]
        for g in lrng.sample(pool, min(LEG_OTHERS, len(pool))):
            kp.append(desc_text(lrng.choice(leg["desc"][g["relation"]]["descriptions"]), g["entity"]))
    texts = [x[0] for x, _ in rd] + [x[0] for x in kp]
    pos = [label_token_index(tok, x[0], x[1], x[2]) for x, _ in rd] + [label_token_index(tok, *x) for x in kp]
    tids, tmask = _pad([tok(s, add_special_tokens=False)["input_ids"] for s in texts], pad, dev)
    rows, P = torch.arange(len(texts), device=dev), torch.tensor(pos, device=dev)
    nr = len(rd)
    cap = Capture(model, [t])
    try:
        with torch.no_grad(), model.disable_adapter(), autocast():
            body(input_ids=tids[nr:], attention_mask=tmask[nr:])
        hP = cap.out[t][rows[:len(kp)], P[nr:]].float()
        with autocast():
            last = body(input_ids=ids, attention_mask=mask).last_hidden_state
            body(input_ids=tids, attention_mask=tmask)
        hs = cap.out[t][rows, P].float()
    finally:
        cap.remove()
    out = {}
    with torch.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", enabled=False):
        lp = F.log_softmax(F.linear(last[torch.tensor(qr, device=dev), torch.tensor(qs, device=dev)].float(), hw, hb), -1)
        out["ce"] = -lp.gather(1, torch.tensor(tg, device=dev)[:, None]).mean()
        out["ce_en"] = out["ce"].detach()
        cv = torch.stack([c for _, c in rd]).to(dev).float()
        out["rd"] = ((hs[:nr] - cv).pow(2).sum(-1) / cv.pow(2).sum(-1)).mean()
        out["kp"] = ((hs[nr:] - hP).pow(2).sum(-1) / hP.pow(2).sum(-1)).mean()
    return out


# ---------------------------------------------------------------- training
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def train_arm(arm: str, spec: Dict, setting: str, facts: List[dict], world: str, split: str, tok, assets: Assets,
              out_dir: Optional[str], kl_text: Dict[str, List[str]], tlabels: Optional[Dict] = None,
              leg: Optional[Dict] = None, steps: Optional[int] = None, seed: int = C.MASTER_SEED,
              model_id: str = C.MODEL_ID, should_stop: Optional[Callable] = None, examples=None) -> Dict:
    """Trains one state (one split, one world). out_dir None = smoke test (no save). Returns the log.
    examples: optional (examples, data log) replacing build_train (Reader Distillation, xl/ctw_rd.py)."""
    T = C.TRAIN
    steps = steps or STEPS[setting]
    t0 = time.time()
    with train_attention():
        lspec = dict(C.WRITERS["lora"], targets=lora_regex(spec["lora_max"]))
        model, _ = make_trainable("lora", lspec, seed=stable_seed(seed, "lora"), model_id=model_id)
        model.train()
        body, head = body_head(model)
        dev = next(head.parameters()).device
        hw, hb = _head_fp32(head)
        nl = len(layers(model))
        log = {"arm": arm, "setting": setting, "world": world, "split": split, "spec": spec, "steps": [], "status": "ok"}
        if spec["loss"] == "leg":
            ex = [dict(S=p, cont=a, f=f, lang="en", fact_id=f["fact_id"])
                  for (p, a), f in zip(build_examples(facts, world, tok),
                                       [f for f in facts for _ in f["questions_en"]])]
            log["data"] = {"total": {"en": len(ex)}, "dropped": {}}
        elif examples is not None:
            ex, log["data"] = examples
        else:
            ex, log["data"] = build_train(tok, facts, assets, world, setting, tlabels)
        spe = -(-len(ex) // T["batch"])
        warm = max(1, round(T["warmup_frac"] * spe * T["epochs"]))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=T["wd"], betas=(0.9, 0.999), eps=1e-8)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
        rng = random.Random(f"{seed}:order:{split}:{world}")           # W0's data order rule
        krng = random.Random(f"{seed}:kl:{split}:{world}")
        srng = random.Random(f"{seed}:sup:{split}:{world}")
        lrng = random.Random(f"{seed}:leg:{split}:{world}")
        ktok = {l: [tok(t, add_special_tokens=False)["input_ids"][:KL_MAXLEN] for t in v if t.strip()]
                for l, v in kl_text.items()} if spec["keep"] else None
        sup = keep_items(tok, facts, assets, world) if spec["keep"] else None
        log.update(n_examples=len(ex), steps_per_epoch=spe, warmup=warm, planned_steps=steps,
                   n_trainable=sum(p.numel() for p in params))
        step, pad = 0, tok.pad_token_id
        while step < steps:
            idx = list(range(len(ex)))
            rng.shuffle(idx)
            for b0 in range(0, len(idx), T["batch"]):
                bt = [ex[i] for i in idx[b0:b0 + T["batch"]]]
                if spec["loss"] == "leg":
                    parts = leg_terms(model, body, hw, hb, bt, leg, world, spec["t"], lrng, tok, pad, dev)
                    loss = parts["ce"] + LEG_W * (parts["rd"] + parts["kp"])
                else:
                    parts = distill_terms(model, body, hw, hb, bt, spec, nl, pad, dev)
                    if spec["loss"] == "rpw":
                        loss = parts["read"] + spec["word"] * parts["ce"]
                    elif spec["loss"] == "ocd":
                        loss = parts["ce"] if spec.get("answer") == "ce" else parts["kl_out"]
                    else:
                        loss = parts["dcd"] + parts["kl_out"]
                if spec["keep"]:
                    parts.update(keep_terms(model, body, hw, hb, bt, sup, ktok, krng, srng, pad, dev))
                    loss = loss + KEEP_W * (parts["kl_bg"] + parts["kl_sup"])
                vals = {k: float(v.detach()) for k, v in parts.items()}
                if not torch.isfinite(loss):
                    log.update(status="nonfinite", nonfinite={"step": step + 1, "what": "loss", "parts": vals})
                    return log
                opt.zero_grad(set_to_none=True)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(params, T["clip"])
                if not torch.isfinite(gn):
                    log.update(status="nonfinite", nonfinite={"step": step + 1, "what": "gradient", "parts": vals})
                    return log
                opt.step(); sched.step()
                step += 1
                if step == 1 or step % 10 == 0 or step == steps:
                    log["steps"].append({"step": step, "loss": float(loss.detach()), "grad_norm": float(gn), **vals})
                if step >= steps or (should_stop is not None and should_stop()):
                    break
            if should_stop is not None and should_stop():
                break
        log["final_step"] = step
        log["train_min"] = round((time.time() - t0) / 60, 3)
        log["s_per_step"] = round((time.time() - t0) / max(1, step), 3)
        if step < steps:
            log["status"] = "time_cap"
        elif out_dir is not None:
            model.eval()
            save_state("lora", model, None, out_dir)
            log["path"] = out_dir
            log["sha256"] = {n: sha256_file(os.path.join(out_dir, n)) for n in sorted(os.listdir(out_dir))
                             if os.path.isfile(os.path.join(out_dir, n))}
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return log


# ---------------------------------------------------------------- evaluation helpers
ROW_KEYS = ("fact_id", "entity", "relation", "changed", "world", "q_lang", "a_lang", "template", "condition", "gold")


@torch.no_grad()
def score_union(model, tok, items: List[dict]) -> List[dict]:
    """Items from dossier.add_en_cands (target candidates first, then English labels). correct = argmax over the target
    labels (the Phase 1 rule); is_target = the overall argmax is a target label; differs = the gold value's target label
    differs from its English label."""
    prompts, conts = [], []
    for it in items:
        for c in it["cands"]:
            prompts.append(it["prompt"]); conts.append(c)
    lp, _ = cont_logprobs(model, prompts, conts, tok.pad_token_id)
    lp = lp.cpu()
    rows, pos = [], 0
    for it in items:
        K, n = len(it["cands"]), it["n_target"]
        s = lp[pos:pos + K]
        pos += K
        pred = it["sem"][int(s[:n].argmax())]
        r = {k: it[k] for k in ROW_KEYS}
        r.update(pred=pred, correct=pred == it["gold"], is_target=bool(int(s.argmax()) < n),
                 differs=it["gold"] in it.get("sem_en", []))
        rows.append(r)
    return rows


class Writer:
    """Replaces the residual after block l at (rows, pos) by vals while armed (scoring only)."""
    def __init__(self, model, l: int):
        self.idx = None
        self.h = layers(model)[l].register_forward_hook(self._hook)

    def _hook(self, m, i, o):
        if self.idx is None:
            return None
        h = _h(o).clone()
        r, p, v = self.idx
        h[r, p] = v.to(h.dtype)
        return _replace(o, h)

    def remove(self):
        self.h.remove()


@torch.no_grad()
def p0_scores(model, tok, recs: List[Dict], Ls: Sequence[int], batch_tokens: int = 1 << 16) -> Dict[str, torch.Tensor]:
    """recs: one per (item, candidate) with S, T (eval prompts), cand, e, q0, d. Summed continuation log-probs under:
    closed, teacher, method@L (teacher states after block L written into the closed run at the aligned positions e..end,
    per candidate), all@L (every position from the first question token)."""
    body, head = body_head(model)
    dev = next(head.parameters()).device
    names = ["closed", "teacher"] + [f"{v}@{L}" for L in Ls for v in ("method", "all")]
    out = {k: torch.zeros(len(recs), dtype=torch.float32) for k in names}
    order = sorted(range(len(recs)), key=lambda i: len(recs[i]["T"]) + len(recs[i]["cand"]))
    pad = tok.pad_token_id
    b0 = 0
    while b0 < len(order):
        L_ = len(recs[order[b0]]["T"]) + len(recs[order[b0]]["cand"])
        n = 1
        while b0 + n < len(order):
            L2 = len(recs[order[b0 + n]]["T"]) + len(recs[order[b0 + n]]["cand"])
            if (n + 1) * max(L_, L2) > batch_tokens:
                break
            L_, n = max(L_, L2), n + 1
        bi = order[b0:b0 + n]
        b0 += n
        rs = [recs[i] for i in bi]
        qr, qs, qt, tg = _pred_positions([r["S"] for r in rs], [r["cand"] for r in rs], [r["d"] for r in rs])
        QR, QS, QT, TG = (torch.tensor(x, device=dev) for x in (qr, qs, qt, tg))
        own = torch.tensor(qr)

        def lp_of(last, P):
            v = _head_logprobs(head, last[QR, P], TG).float().cpu()
            return torch.zeros(len(rs)).index_add_(0, own, v)

        idsT, mT = _pad([r["T"] + r["cand"][:-1] for r in rs], pad, dev)
        idsS, mS = _pad([r["S"] + r["cand"][:-1] for r in rs], pad, dev)
        cap = Capture(model, list(Ls))
        with autocast():
            lastT = body(input_ids=idsT, attention_mask=mT).last_hidden_state
        hT = dict(cap.out)
        cap.remove()
        bidx = torch.tensor(bi)
        out["teacher"][bidx] = lp_of(lastT, QT)
        with autocast():
            out["closed"][bidx] = lp_of(body(input_ids=idsS, attention_mask=mS).last_hidden_state, QS)
        for L in Ls:
            w = Writer(model, L)
            try:
                for var in ("method", "all"):
                    rr, pp = [], []
                    for k, r in enumerate(rs):
                        start = r["e"] if var == "method" else r["q0"]
                        for p in range(start, len(r["S"]) + len(r["cand"]) - 1):
                            rr.append(k); pp.append(p)
                    R, P = torch.tensor(rr, device=dev), torch.tensor(pp, device=dev)
                    PT = P + torch.tensor([rs[k]["d"] for k in rr], device=dev)
                    w.idx = (R, P, hT[L][R, PT])
                    with autocast():
                        out[f"{var}@{L}"][bidx] = lp_of(body(input_ids=idsS, attention_mask=mS).last_hidden_state, QS)
                    w.idx = None
            finally:
                w.remove()
    return out


SCRIPT = {"ru": "CYRILLIC", "hi": "DEVANAGARI", "zh": "CJK", "ja": ("HIRAGANA", "KATAKANA", "CJK"), "ar": "ARABIC",
          "ko": "HANGUL"}


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = "".join(ch if not unicodedata.category(ch).startswith(("P", "S")) else " " for ch in s)
    return " ".join(s.split())


def in_target_script(s: str, lang: str) -> bool:
    letters = [ch for ch in s if ch.isalpha()]
    if not letters:
        return False
    keys = SCRIPT.get(lang, "LATIN")
    keys = keys if isinstance(keys, tuple) else (keys,)
    hit = sum(any(k in unicodedata.name(ch, "") for k in keys) for ch in letters)
    return hit / len(letters) > 0.5


def recovery(arm: float, base: float, ceil: float) -> float:
    return float("nan") if not math.isfinite(ceil - base) or abs(ceil - base) < 1e-9 else 100 * (arm - base) / (ceil - base)
