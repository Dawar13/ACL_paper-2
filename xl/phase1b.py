"""Phase 1b (owner decision 29 Dec 2026 morning; reports/DECISIONS_LOG.md): a method for the answer step.

Step A, oracle test (inference only). Concept vector c(o) for answer o = the parent's residual stream after block l at the
last token of o's name in "This is about {o}." written in EN, DE, RU, HI (each language's canonical label), averaged over
the four languages (Dumas et al., ACL 2025). On the plain-LoRA states, RU/HI closed-book questions (held-out phrasings),
the residual after block l at the final prompt position is: O0 left alone; O1 replaced by the same written model's state
on the English version of the question; O2 replaced by c(correct answer). l is chosen on V by O2 (RU/HI average); the
P1+P2 numbers at that l decide Step A.

Step B, concept-anchored writing (only if Step A is GO). Same LoRA recipe, init, data order, schedule and step as plain
LoRA, English questions only:
  L = answer CE + LAMBDA * (1 - cos(h_l at the final prompt position, c(o))) + W_KL * KL(parent || writer) on OPUS-100.
Arms: W0 plain LoRA (existing states), W1 concept over 4 languages (ours), W2 concept from English only,
W3 multilingual answer labels (same English questions, no concept term). Verdicts pre-declared, computed at the end."""
from __future__ import annotations

import json
import os
import random
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from . import metrics as M
from .control import Ctx
from .evaluate import items_for, run_facts
from .modeling import answer_ids, autocast, body_head, layers, train_attention, _head_fp32, _head_logprobs
from .writers import build_examples, make_trainable, save_state, stable_seed

LAYERS = [8, 10, 12, 14, 16, 18, 20]       # residual stream after block l (0-based, of 28)
LAMBDA, W_KL = 1.0, 0.1                    # fixed by the owner, no tuning
KL_PER_LANG, KL_MAXLEN = 2, 64             # KL batch per step: 2 OPUS-100 sentences per language, 64 tokens
RECIPE = {"lr": 2e-4, "step": 150}         # plain-LoRA recipe of the decisive run
CONCEPT_TEXT = {"en": "This is about {o}.", "de": "Hier geht es um {o}.",
                "ru": "Речь идёт о следующем: {o}.",      # the label stays in the nominative (canonical form)
                "hi": "यह {o} के बारे में है।"}
STEP_A = dict(o2_min=60.0, gap_min=20.0, near=10.0, o0_tol=2.0)
STEP_B = dict(gain_w0=15.0, gain_w3=8.0, en_min=80.0, sup_drop_max=2.0, ppl_max=C.GATE_A["ppl_ratio_max"])
ARMS_B = ["W1_concept4", "W3_multiling", "W2_concept_en"]   # run order: the two arms of the verdict first
# final owner instruction (29 Dec 05:30 IST): matched control W0K = plain LoRA + keep term; W3 samples the answer language
# uniformly per (epoch, example). W1/W2 as above.
ARMS_FINAL = ["W0K_keep", "W3_multiling_u", "W2_concept_en"]
LABEL_LANGS = ["en", "de", "ru", "hi"]
TARGETS = ["ru", "hi"]


class HardStop(Exception):
    pass


# ---------------------------------------------------------------- residual-stream hooks
def _h(o):
    return o[0] if isinstance(o, tuple) else o


def _replace(o, h):
    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h


class Capture:
    """Records the residual stream after each block in `ls` for every forward while active."""
    def __init__(self, model, ls):
        self.out, self.hs = {}, []
        for l in ls:
            self.hs.append(layers(model)[l].register_forward_hook(lambda m, i, o, l=l: self.out.__setitem__(l, _h(o))))

    def remove(self):
        for h in self.hs:
            h.remove()


class Patch:
    """Replaces the residual stream after block l at (rows[k], pos[k]) by vecs[k] (no-grad scoring only)."""
    def __init__(self, model, l):
        self.rows = None
        self.h = layers(model)[l].register_forward_hook(self._hook)

    def _hook(self, m, i, o):
        if self.rows is None:
            return None
        h = _h(o).clone()
        h[self.rows, self.pos] = self.vecs.to(h.dtype)
        return _replace(o, h)

    def remove(self):
        self.h.remove()


def _pad(seqs, pad_id, dev):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(s); mask[r, :len(s)] = 1
    return ids.to(dev), mask.to(dev)


# ---------------------------------------------------------------- concept vectors (parent)
def label_token_index(tok, text: str, start: int, end: int) -> int:
    """Index of the last token that overlaps characters [start, end) of text (the last token of the label)."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    idx = [k for k, (a, b) in enumerate(enc["offset_mapping"]) if a < end and b > start]
    if not idx:
        raise ValueError(f"label not found in tokens: {text!r}")
    return idx[-1]


@torch.no_grad()
def concept_vectors(model, tok, assets, pools: List[str], ls: List[int], langs=LABEL_LANGS) -> Dict:
    """{l: {(pool, en_label): {"avg": c, "en": c_en}}}: residual after block l at the label's last token, float32."""
    body, head = body_head(model)
    dev = next(head.parameters()).device
    keys, seqs, pos = [], [], []
    for p in pools:
        for o in assets.pool_labels(p):
            for lang in langs:
                lab = assets.canonical(p, o, lang)
                pre = CONCEPT_TEXT[lang].split("{o}")[0]
                text = CONCEPT_TEXT[lang].format(o=lab)
                keys.append((p, o, lang)); seqs.append(tok(text, add_special_tokens=False)["input_ids"])
                pos.append(label_token_index(tok, text, len(pre), len(pre) + len(lab)))
    vec = {l: {} for l in ls}
    cap = Capture(model, ls)
    try:
        for b0 in range(0, len(seqs), 256):
            ids, mask = _pad(seqs[b0:b0 + 256], tok.pad_token_id, dev)
            with autocast():
                body(input_ids=ids, attention_mask=mask)
            rows = torch.arange(ids.shape[0], device=dev); pp = torch.tensor(pos[b0:b0 + 256], device=dev)
            for l in ls:
                hv = cap.out[l][rows, pp].float()
                for k, key in enumerate(keys[b0:b0 + 256]):
                    vec[l][key] = hv[k]
    finally:
        cap.remove()
    out = {l: {} for l in ls}
    for l in ls:
        for p in pools:
            for o in assets.pool_labels(p):
                vs = [vec[l][(p, o, lang)] for lang in langs]
                out[l][(p, o)] = {"avg": torch.stack(vs).mean(0), "en": vec[l][(p, o, "en")]}
    return out


# ---------------------------------------------------------------- patched closed-set scoring
@torch.no_grad()
def prompt_states(model, tok, items: List[dict], ls: List[int]) -> List[Dict[int, torch.Tensor]]:
    """Residual after block l at each item's final prompt position."""
    body, head = body_head(model)
    dev = next(head.parameters()).device
    out = []
    cap = Capture(model, ls)
    try:
        for b0 in range(0, len(items), 256):
            ps = [it["prompt"] for it in items[b0:b0 + 256]]
            ids, mask = _pad(ps, tok.pad_token_id, dev)
            with autocast():
                body(input_ids=ids, attention_mask=mask)
            rows = torch.arange(len(ps), device=dev); last = torch.tensor([len(p) - 1 for p in ps], device=dev)
            got = {l: cap.out[l][rows, last].float() for l in ls}
            out += [{l: got[l][k] for l in ls} for k in range(len(ps))]
    finally:
        cap.remove()
    return out


@torch.no_grad()
def score_patched(model, tok, items: List[dict], layer: Optional[int] = None, vecs=None, batch_seqs: int = 384) -> List[dict]:
    """Closed-set scoring (same rows as evaluate.score_items) with the residual after block `layer` at the final prompt
    position replaced by vecs[i] for item i (vecs None: no patch). Right padding, one pass per prompt+candidate."""
    body, head = body_head(model)
    dev = next(head.parameters()).device
    seqs = [(i, c) for i, it in enumerate(items) for c in range(len(it["cands"]))]
    seqs.sort(key=lambda x: -(len(items[x[0]]["prompt"]) + len(items[x[0]]["cands"][x[1]])))
    lp = {}
    patch = Patch(model, layer) if vecs is not None else None
    try:
        for b0 in range(0, len(seqs), batch_seqs):
            bt = seqs[b0:b0 + batch_seqs]
            full = [items[i]["prompt"] + items[i]["cands"][c] for i, c in bt]
            ids, mask = _pad(full, tok.pad_token_id, dev)
            if patch is not None:
                patch.rows = torch.arange(len(bt), device=dev)
                patch.pos = torch.tensor([len(items[i]["prompt"]) - 1 for i, _ in bt], device=dev)
                patch.vecs = torch.stack([vecs[i] for i, _ in bt]).to(dev)
            with autocast():
                h = body(input_ids=ids, attention_mask=mask).last_hidden_state
            rr, pp, tg, own = [], [], [], []
            for r, (i, c) in enumerate(bt):
                P, cand = len(items[i]["prompt"]), items[i]["cands"][c]
                for t, tokid in enumerate(cand):
                    rr.append(r); pp.append(P - 1 + t); tg.append(tokid); own.append(r)
            v = _head_logprobs(head, h[torch.tensor(rr, device=dev), torch.tensor(pp, device=dev)], torch.tensor(tg, device=dev))
            s = torch.zeros(len(bt), device=dev).index_add_(0, torch.tensor(own, device=dev), v).cpu()
            for r, key in enumerate(bt):
                lp[key] = float(s[r])
    finally:
        if patch is not None:
            patch.remove()
    rows = []
    for i, it in enumerate(items):
        s = torch.tensor([lp[(i, c)] for c in range(len(it["cands"]))])
        n = torch.tensor([float(len(c)) for c in it["cands"]])
        pred, pred_n = it["sem"][int(s.argmax())], it["sem"][int((s / n).argmax())]
        gi, oi = it["sem"].index(it["gold"]), it["sem"].index(it["other"])
        r = {k: it[k] for k in ("fact_id", "entity", "relation", "changed", "world", "q_lang", "a_lang", "tset",
                                "template", "condition", "gold")}
        r.update(pred=pred, correct=pred == it["gold"], pred_norm=pred_n, correct_norm=pred_n == it["gold"],
                 lp_gold=float(s[gi]), lp_other=float(s[oi]), n_cands=len(it["cands"]))
        rows.append(r)
    return rows


def oracle_rows(model, tok, assets, facts: List[dict], world: str, lang: str, conc: Dict, ls: List[int],
                with_o0: bool = True) -> Dict:
    """O0, and O1/O2 at every l in ls, on changed facts (held-out phrasings, full pools)."""
    ch = [f for f in facts if f["changed"]]
    its = items_for(ch, assets, tok, world, lang, lang, "heldout")
    en = items_for(ch, assets, tok, world, "en", "en", "heldout")
    n_en = {}
    for it in en:
        n_en[it["fact_id"]] = n_en.get(it["fact_id"], 0) + 1
    en_state = {(it["fact_id"], it["template"]): s for it, s in zip(en, prompt_states(model, tok, en, ls))}
    pool = {f["fact_id"]: f["pool"] for f in ch}
    out = {"O0": score_patched(model, tok, its)} if with_o0 else {}
    for l in ls:
        v1 = [en_state[(it["fact_id"], it["template"] % n_en[it["fact_id"]])][l] for it in its]
        v2 = [conc[l][(pool[it["fact_id"]], it["gold"])]["avg"] for it in its]
        out[f"O1@{l}"] = score_patched(model, tok, its, l, v1)
        out[f"O2@{l}"] = score_patched(model, tok, its, l, v2)
    return out


def step_a_verdict(p_rows: Dict, recorded_o0: Dict, layer: int) -> Dict:
    """p_rows[lang][cond] on P1+P2 at the chosen layer; recorded_o0[lang] = premise closed-book paired (13.6 / 5.0)."""
    res = {"layer": layer, "lang": {}}
    for l in TARGETS:
        R = p_rows[l]
        o0, o1, o2 = (M.rate(R[k], True, "paired") for k in ("O0", "O1", "O2"))
        d = M.paired_diff(R["O2"], R["O1"])
        res["lang"][l] = {"O0": o0, "O0_recorded": recorded_o0[l], "O1": o1, "O2": o2, "O2_minus_O1": d,
                          "O1_ci": M.boot_mean(M.entity_means(M.fact_values(R["O1"], True, "paired"))),
                          "O2_ci": M.boot_mean(M.entity_means(M.fact_values(R["O2"], True, "paired"))),
                          "go": o2 >= STEP_A["o2_min"] and d["est"] >= STEP_A["gap_min"] and d["lo"] > 0}
    L = res["lang"]
    if any(abs(L[l]["O0"] - L[l]["O0_recorded"]) > STEP_A["o0_tol"] for l in TARGETS):
        res["status"], res["reason"] = "INVALID", f"O0 does not reproduce the recorded closed-book accuracy within {STEP_A['o0_tol']} points"
    elif all(L[l]["go"] for l in TARGETS):
        res["status"], res["reason"] = "GO", "O2 >= 60 and O2 - O1 >= 20 (lower bound > 0) in RU and HI"
    else:
        why = []
        if any(abs(L[l]["O2"] - L[l]["O1"]) <= STEP_A["near"] for l in TARGETS):
            why.append("O1 within 10 points of O2: the written state is already translatable, the loss is on the question side")
        if any(L[l]["O2"] < STEP_A["o2_min"] for l in TARGETS):
            why.append("O2 < 60: injecting the concept does not help")
        if not why:
            why.append("O2 - O1 below 20 points or its lower bound <= 0")
        res["status"], res["reason"] = "STOP", "; ".join(why)
    res["rule"] = ("GO iff, for RU and HI on P1+P2 at the l chosen on V: O2 >= 60 and O2 - O1 >= 20 with entity-clustered "
                   "95% lower bound > 0; INVALID if O0 differs from the recorded closed-book accuracy by more than 2 points")
    return res


def choose_layer(v_rows: Dict) -> int:
    """Highest RU/HI-average O2 paired accuracy on V; the smaller layer on a tie."""
    score = {l: float(np.mean([M.rate(v_rows[g][f"O2@{l}"], True, "paired") for g in TARGETS])) for l in LAYERS}
    best = max(score.values())
    return min(l for l in LAYERS if score[l] == best)


# ---------------------------------------------------------------- Step B writer
def kl_texts(data_dir: str) -> Dict[str, List[str]]:
    """OPUS-100: de/ru/hi from background.json (train split); English = English sides of the en-de pairs in parallel.json
    (validation+test). Neither is Belebele/FLORES."""
    bg = json.load(open(os.path.join(data_dir, "background.json"), encoding="utf-8"))
    par = json.load(open(os.path.join(data_dir, "parallel.json"), encoding="utf-8"))
    en = list(dict.fromkeys(p[0] for p in par["de"]))[:1000]
    return {"en": en, "de": bg["de"], "ru": bg["ru"], "hi": bg["hi"]}


def train_anchored(arm: str, facts: List[dict], world: str, split: str, tok, assets, out_dir: str, layer: int,
                   conc: Dict, kl_text: Dict[str, List[str]], seed: int = C.MASTER_SEED, model_id: str = C.MODEL_ID,
                   stop_step: int = RECIPE["step"], should_stop=None) -> Dict:
    """Plain-LoRA recipe (same init seed, data order, warmup schedule over the planned 8 epochs, batch, clip, lr, stop
    step) plus the arm's terms. W1/W2: + LAMBDA * (1 - cos) at the final prompt position + W_KL * KL. W3: answers cycle
    through the EN/DE/RU/HI labels (example j of a fact in epoch e uses LABEL_LANGS[(j + e) % 4]) + W_KL * KL."""
    T, spec = C.TRAIN, C.WRITERS["lora"]
    with train_attention():
        model, _ = make_trainable("lora", spec, seed=stable_seed(seed, "lora"), model_id=model_id)
        model.train()
        body, head = body_head(model)
        dev = next(head.parameters()).device
        ex = build_examples(facts, world, tok)
        meta = [(f, j) for f in facts for j in range(len(f["questions_en"]))]
        assert len(meta) == len(ex)
        spe = -(-len(ex) // T["batch"])
        planned = spe * T["epochs"]
        warm = max(1, round(T["warmup_frac"] * planned))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=RECIPE["lr"], weight_decay=T["wd"], betas=(0.9, 0.999), eps=1e-8)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
        rng = random.Random(f"{seed}:order:{split}:{world}")            # identical order to plain LoRA
        lrng = random.Random(f"{seed}:w3lang:{split}:{world}")            # W3 uniform: answer language per (epoch, example)
        krng = random.Random(f"{seed}:kl:{split}:{world}")
        ktok = {l: [tok(t, add_special_tokens=False)["input_ids"][:KL_MAXLEN] for t in v if t.strip()] for l, v in kl_text.items()}
        cap = Capture(model, [layer]) if arm in ("W1_concept4", "W2_concept_en") else None
        ckey = "avg" if arm == "W1_concept4" else "en"
        log = {"arm": arm, "world": world, "split": split, "layer": layer, "steps": [], "status": "ok", "warmup": warm,
               "planned_steps": planned, "n_examples": len(ex)}
        step, pad = 0, tok.pad_token_id
        try:
            for epoch in range(T["epochs"]):
                idx = list(range(len(ex)))
                rng.shuffle(idx)
                ulang = [LABEL_LANGS[lrng.randrange(len(LABEL_LANGS))] for _ in range(len(ex))]
                for b0 in range(0, len(idx), T["batch"]):
                    bi = idx[b0:b0 + T["batch"]]
                    prompts = [ex[i][0] for i in bi]
                    if arm == "W3_multiling":
                        ans = [answer_ids(tok, assets.canonical(meta[i][0]["pool"], meta[i][0]["answer_" + world],
                                                                LABEL_LANGS[(meta[i][1] + epoch) % 4]), eos=True) for i in bi]
                    elif arm == "W3_multiling_u":
                        ans = [answer_ids(tok, assets.canonical(meta[i][0]["pool"], meta[i][0]["answer_" + world], ulang[i]),
                                          eos=True) for i in bi]
                    else:                                                     # W0K, W1, W2: the English answer
                        ans = [ex[i][1] for i in bi]
                    ids, mask = _pad([p + a for p, a in zip(prompts, ans)], pad, dev)
                    with autocast():
                        h = body(input_ids=ids, attention_mask=mask).last_hidden_state
                    rr = [r for r, (p, a) in enumerate(zip(prompts, ans)) for _ in a]
                    pp = [len(p) - 1 + t for p, a in zip(prompts, ans) for t in range(len(a))]
                    tg = [x for a in ans for x in a]
                    lp = _head_logprobs(head, h[torch.tensor(rr, device=dev), torch.tensor(pp, device=dev)], torch.tensor(tg, device=dev))
                    parts = {"ce": -lp.sum() / len(tg)}
                    if cap is not None:
                        hl = cap.out[layer][torch.arange(len(bi), device=dev), torch.tensor([len(p) - 1 for p in prompts], device=dev)].float()
                        cv = torch.stack([conc[layer][(meta[i][0]["pool"], meta[i][0]["answer_" + world])][ckey] for i in bi]).to(dev)
                        parts["cos"] = (1 - F.cosine_similarity(hl, cv, dim=-1)).mean()
                    ks = [s for l in LABEL_LANGS for s in krng.sample(ktok[l], KL_PER_LANG)]
                    kid, kmask = _pad(ks, pad, dev)
                    valid = kmask.bool()
                    with torch.no_grad(), model.disable_adapter(), autocast():
                        hp = body(input_ids=kid, attention_mask=kmask).last_hidden_state[valid]
                    with autocast():
                        hq = body(input_ids=kid, attention_mask=kmask).last_hidden_state[valid]
                    hw, hb = _head_fp32(head)
                    with torch.autocast(device_type=hp.device.type, enabled=False):          # KL in FP32
                        lp_p = F.log_softmax(F.linear(hp.float(), hw, hb), -1)
                        lq = F.log_softmax(F.linear(hq.float(), hw, hb), -1)
                        parts["kl"] = F.kl_div(lq, lp_p, log_target=True, reduction="batchmean")  # KL(parent || writer)
                    loss = parts["ce"] + W_KL * parts["kl"] + (LAMBDA * parts["cos"] if "cos" in parts else 0.0)
                    vals = {k: float(v.detach()) for k, v in parts.items()}
                    if not torch.isfinite(loss):
                        log.update(status="nonfinite", nonfinite={"step": step + 1, "what": "loss", "parts": vals}); return log
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(params, T["clip"])
                    if not torch.isfinite(gn):
                        log.update(status="nonfinite", nonfinite={"step": step + 1, "what": "gradient", "parts": vals}); return log
                    opt.step(); sched.step()
                    step += 1
                    if step == 1 or step % 10 == 0:
                        log["steps"].append({"step": step, "loss": float(loss.detach()), **vals})
                    if step >= stop_step or (should_stop is not None and should_stop()):
                        break
                if step >= stop_step or (should_stop is not None and should_stop()):
                    break
        finally:
            if cap is not None:
                cap.remove()
        log["final_step"] = step
        if step < stop_step:
            log["status"] = "time_cap"; return log
        model.eval()
        path = os.path.join(out_dir, f"step{step:05d}")
        save_state("lora", model, None, path)
        log["path"] = path
        del model, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return log


# ---------------------------------------------------------------- Step B verdict
def step_b_verdict(closed: Dict, sup: Dict, states: Dict, have: List[str]) -> Dict:
    """closed/sup[arm][lang] = rows on P1+P2; states[arm][state] = verify_state output."""
    pair = lambda x, y: [(closed[x][l], closed[y][l]) for l in TARGETS]
    con = {}
    for x, y in (("W1_concept4", "W0_plain"), ("W1_concept4", "W3_multiling"), ("W2_concept_en", "W0_plain"),
                 ("W3_multiling", "W0_plain"), ("W1_concept4", "W2_concept_en")):
        if x in have and y in have:
            con[f"{x}-{y}"] = {"macro": M.macro_diff(pair(x, y)), **{l: M.paired_diff(closed[x][l], closed[y][l]) for l in TARGETS}}
    res = {"contrasts": con}
    if not all(a in have for a in ("W1_concept4", "W3_multiling")):
        res.update(verdict="no verdict", reason="W1 or W3 missing")
        return res
    g = lambda k, bar: con[k]["macro"]["est"] >= bar and con[k]["macro"]["lo"] > 0 and all(con[k][l]["est"] > 0 for l in TARGETS)
    w1 = states["W1_concept4"]
    sup_drop = {l: M.rate(sup["W0_plain"][l], True, "paired") - M.rate(sup["W1_concept4"][l], True, "paired") for l in ("en", "ru", "hi")}
    checks = {"W1_minus_W0": g("W1_concept4-W0_plain", STEP_B["gain_w0"]),
              "W1_minus_W3": g("W1_concept4-W3_multiling", STEP_B["gain_w3"]),
              "english_heldout": all(v["en_acc_heldout"] >= STEP_B["en_min"] for v in w1.values()),
              "supplied_drop": all(d <= STEP_B["sup_drop_max"] for d in sup_drop.values()),
              "perplexity": all(v[l]["ppl_ratio"] <= STEP_B["ppl_max"] for v in w1.values() for l in C.LANGS)}
    res.update(checks=checks, supplied_drop_vs_W0=sup_drop, verdict="GO" if all(checks.values()) else "no verdict",
               rule=("GO iff W1 - W0 >= 15 and W1 - W3 >= 8 (RU/HI average, entity-clustered 95% lower bound > 0, positive "
                     "in RU and in HI), English held-out >= 80 on every W1 state, supplied-fact paired drop <= 2 vs W0 in "
                     "EN, RU and HI, perplexity <= x1.10 vs the parent in all 4 languages on every W1 state"))
    return res


def step_b_final_verdict(closed: Dict, sup: Dict, states: Dict, have: List[str]) -> Dict:
    """Final owner instruction: matched control W0K. closed/sup[arm][lang] = rows on P1+P2; states[arm][state] =
    {"en_acc_heldout", lang: {"ppl_ratio"}}."""
    pair = lambda x, y, kind="paired": [(closed[x][l], closed[y][l]) for l in TARGETS]
    con = {}
    for x, y in (("W1_concept4", "W0K_keep"), ("W1_concept4", "W3_multiling_u"), ("W2_concept_en", "W0K_keep"),
                 ("W2_concept_en", "W3_multiling_u"), ("W3_multiling_u", "W0K_keep"), ("W0K_keep", "W0_plain"),
                 ("W1_concept4", "W0_plain"), ("W1_concept4", "W2_concept_en")):
        if x in have and y in have:
            con[f"{x}-{y}"] = {"macro": M.macro_diff(pair(x, y)),
                               **{l: M.paired_diff(closed[x][l], closed[y][l]) for l in TARGETS},
                               "per_world": {k: {l: M.paired_diff(closed[x][l], closed[y][l], kind=k) for l in TARGETS}
                                             for k in ("acc_A", "acc_B")}}
    en_mean = {a: float(np.mean([v["en_acc_heldout"] for v in states[a].values()])) for a in have if states.get(a)}
    under = sorted(a for a, v in en_mean.items() if v < STEP_B["en_min"] and a != "W0_plain")
    res = {"contrasts": con, "en_heldout_mean": en_mean, "underlearned": under}
    need = ("W1_concept4", "W0K_keep", "W3_multiling_u")
    if not all(a in have for a in need):
        res.update(verdict="no verdict", reason=f"missing arm(s): {[a for a in need if a not in have]}"); return res
    if "W1_concept4" in under:
        res.update(verdict="no verdict", reason="W1 UNDERLEARNED"); return res
    g = lambda k, bar: con[k]["macro"]["est"] >= bar and con[k]["macro"]["lo"] > 0 and all(con[k][l]["est"] > 0 for l in TARGETS)
    w1 = states["W1_concept4"]
    sup_drop = {l: M.rate(sup["W0K_keep"][l], True, "paired") - M.rate(sup["W1_concept4"][l], True, "paired") for l in ("en", "ru", "hi")}
    checks = {"W1_minus_W0K": g("W1_concept4-W0K_keep", STEP_B["gain_w0"]),
              "W1_minus_W3": g("W1_concept4-W3_multiling_u", STEP_B["gain_w3"]),
              "english_heldout": all(v["en_acc_heldout"] >= STEP_B["en_min"] for v in w1.values()),
              "supplied_drop": all(d <= STEP_B["sup_drop_max"] for d in sup_drop.values()),
              "perplexity": all(v[l]["ppl_ratio"] <= STEP_B["ppl_max"] for v in w1.values() for l in C.LANGS)}
    res.update(checks=checks, supplied_drop_vs_W0K=sup_drop, verdict="GO" if all(checks.values()) else "no verdict",
               rule=("PHASE 1 METHOD GO iff W1 - W0K >= 15 and W1 - W3 >= 8 (RU/HI average, entity-clustered 95% lower bound "
                     "> 0, positive in RU and in HI), English held-out >= 80 on every W1 state, supplied-fact paired drop "
                     "<= 2 vs W0K in EN, RU and HI, perplexity <= x1.10 vs the parent in all 4 languages on every W1 state"))
    return res
