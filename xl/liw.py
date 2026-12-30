"""Language-Invariant Writing (LIW): owner instruction 30 Dec 2026, "Phase 1 (rest): a 3-rung ladder" (DECISIONS_LOG).

Write one fact with a LoRA trained on questions in several languages (environments E):
  task = KL(teacher || student) over the language-e candidate answers (softmax of the summed log-probs over the pool).
         Teacher = the frozen parent with the English fact line in the prompt (B0 format, training wrapper), question
         and candidates in language e. Student = the same prompt without the fact line.
  inv  = mean_q ||w_q - wbar_f||^2 / (||wbar_f||^2 + 1e-6). w_q = student residual - parent residual (adapters off, same
         input) after block t*, at the last token of the entity in the question and at the final prompt position (the
         two positions stacked into one vector); wbar_f = the mean of w over the batch questions of the same fact.
  keep = KL(parent || student) on the W0K background sentences (2 OPUS-100 sentences per language, en/de/ru/hi).
  L = task + lam * inv + 0.1 * keep. LoRA r16/a32 on q,k,v,o,gate,up,down in blocks 0..t* (bottleneck) or all blocks.
Batch = 8 facts x 4 questions (EN, DE, RU, a second EN phrasing) = 32; AdamW 2e-4, Phase 1 warm-up, clip 1.0, 300 steps.
"Block L" = the residual stream after decoder block L (0-based), as in xl/dossier.py and xl/rpw.py."""
from __future__ import annotations

import contextlib
import os
import random
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from . import config as C
from . import rpw as R
from .data import Assets, en_templates
from .modeling import _head_fp32, _head_logprobs, answer_ids, autocast, body_head, greedy_batch, layers, prompt_ids, \
    train_attention
from .phase1b import KL_MAXLEN, KL_PER_LANG, LABEL_LANGS, _h, _pad, _replace
from .writers import make_trainable, save_state, stable_seed

KEEP_W = 0.1
INV_EPS = 1e-6
STEPS = 300
FACTS_PER_STEP = 8
SLOTS = {"EDR": ["en", "de", "ru", "en"],        # Rung 1 environments: one EN, one DE, one RU, one extra EN phrasing
         "EN": ["en", "en", "en", "en"]}         # LIW-EN: invariance across EN phrasings only
# explicit target-language instruction, appended to the teacher's instruction only if A2 fails (instruction R0-A2)
ANSWER_IN = {"de": "Antworten Sie auf Deutsch.", "ru": "Отвечай на русском языке.", "fr": "Répondez en français.",
             "zh": "请用中文回答。", "hi": "हिंदी में उत्तर दें।", "es": "Responda en español.", "ja": "日本語で答えてください。",
             "ar": "أجب باللغة العربية."}
LANG_NAME = {"en": "English", "de": "German", "ru": "Russian", "ja": "Japanese", "ar": "Arabic"}
TRANS_PROMPT = "Translate the following question into {lang}. Output only the translation.\n\n{text}"
STAND_IN = "Varomex"          # invented company name that stands in for {E} while a template is translated
CHRF_MIN = 45.0


class Stop(Exception):
    pass


# ---------------------------------------------------------------- forward passes
def prompt_states(model, prompts: Sequence[List[int]], pad_id: int, layer: int, pos: Sequence[Sequence[int]]) -> torch.Tensor:
    """No-grad residual after block `layer` at pos[b] (same count per prompt) -> [B, P, H] FP32. The forward pass stops
    after that block."""
    body, head = body_head(model)
    dev = next(head.parameters()).device
    ids, mask = _pad(prompts, pad_id, dev)
    Rr = torch.tensor([b for b, ps in enumerate(pos) for _ in ps], device=dev)
    Pp = torch.tensor([p for ps in pos for p in ps], device=dev)
    got = {}

    def hook(m, i, o):
        got["h"] = _h(o)[Rr, Pp].float()
        raise Stop()

    hd = layers(model)[layer].register_forward_hook(hook)
    try:
        with torch.no_grad(), autocast():
            body(input_ids=ids, attention_mask=mask)
    except Stop:
        pass
    finally:
        hd.remove()
    return got["h"].reshape(len(prompts), -1, got["h"].shape[-1])


def cand_pass(model, prompts: Sequence[List[int]], cands: Sequence[Sequence[List[int]]], pad_id: int,
              layer: Optional[int] = None, cap_pos: Optional[Sequence[Sequence[int]]] = None,
              add: Optional[torch.Tensor] = None, grad: bool = False):
    """Shared-prefix scoring of every candidate of every prompt in one pass (prompts are run once, right padded; each
    candidate continues on the prompt's cache with explicit positions, as modeling._cont_logprobs_shared).
    layer/cap_pos: the residual after block `layer` at cap_pos[b] is returned ([B, P, H] FP32) and, if `add` ([B, P, H])
    is given, `add` is added there first. Both act on the prompt pass only.
    Returns (lp [B, Kmax] summed continuation log-probs, -inf where a prompt has fewer candidates; ntok [B, Kmax]; h)."""
    from transformers import DynamicCache
    body, head = body_head(model)
    dev = next(head.parameters()).device
    hw, hb = _head_fp32(head)
    B = len(prompts)
    plen = [len(p) for p in prompts]
    ids, mask = _pad(prompts, pad_id, dev)
    st = {"on": True, "h": None}
    hd = None
    if layer is not None:
        Rr = torch.tensor([b for b, ps in enumerate(cap_pos) for _ in ps], device=dev)
        Pp = torch.tensor([p for ps in cap_pos for p in ps], device=dev)

        def hook(m, i, o):
            if not st["on"]:
                return None
            h = _h(o)
            if add is not None:
                h = h.index_put((Rr, Pp), add.reshape(-1, h.shape[-1]).to(device=h.device, dtype=h.dtype), accumulate=True)
            st["h"] = h[Rr, Pp].float().reshape(B, -1, h.shape[-1])
            return _replace(o, h) if add is not None else None

        hd = layers(model)[layer].register_forward_hook(hook)
    pairs = [(b, k) for b in range(B) for k in range(len(cands[b]))]
    pb = torch.tensor([b for b, _ in pairs], device=dev)
    pk = torch.tensor([k for _, k in pairs], device=dev)
    ctx = contextlib.nullcontext() if grad else torch.no_grad()
    try:
        with ctx:
            with autocast():
                out = body(input_ids=ids, attention_mask=mask, use_cache=True)
            st["on"] = False
            hl, cache = out.last_hidden_state, out.past_key_values
            last = hl[torch.arange(B, device=dev), torch.tensor([n - 1 for n in plen], device=dev)]
            with torch.autocast(device_type=last.device.type, enabled=False):
                lp1 = F.log_softmax(F.linear(last.float(), hw, hb), -1)
            tot = lp1[pb, torch.tensor([cands[b][k][0] for b, k in pairs], device=dev)]
            rest = [(j, b, k) for j, (b, k) in enumerate(pairs) if len(cands[b][k]) > 1]
            if rest:
                M = max(len(cands[b][k]) - 1 for _, b, k in rest)
                P = len(rest)
                ids2 = torch.full((P, M), pad_id, dtype=torch.long)
                mask2 = torch.zeros((P, M), dtype=torch.long)
                pos2 = torch.zeros((P, M), dtype=torch.long)
                for r, (_, b, k) in enumerate(rest):
                    c = cands[b][k][:-1]
                    ids2[r, :len(c)] = torch.tensor(c); mask2[r, :len(c)] = 1
                    pos2[r] = plen[b] + torch.arange(M)
                bidx = torch.tensor([b for _, b, _ in rest], device=dev)
                exp = DynamicCache()
                for li, lyr in enumerate(cache.layers):
                    exp.update(lyr.keys.index_select(0, bidx), lyr.values.index_select(0, bidx), li)
                full_mask = torch.cat([mask.index_select(0, bidx), mask2.to(dev)], dim=1)
                with autocast():
                    h2 = body(input_ids=ids2.to(dev), attention_mask=full_mask, position_ids=pos2.to(dev),
                              past_key_values=exp, use_cache=True).last_hidden_state
                rr, tt, tg, own = [], [], [], []
                for r, (j, b, k) in enumerate(rest):
                    for t in range(len(cands[b][k]) - 1):
                        rr.append(r); tt.append(t); tg.append(cands[b][k][t + 1]); own.append(j)
                lp2 = _head_logprobs(head, h2[torch.tensor(rr, device=dev), torch.tensor(tt, device=dev)],
                                     torch.tensor(tg, device=dev))
                tot = tot.index_add(0, torch.tensor(own, device=dev), lp2)
    finally:
        if hd is not None:
            hd.remove()
    K = max(len(c) for c in cands)
    lp = torch.full((B, K), float("-inf"), device=dev).index_put((pb, pk), tot)
    nt = torch.zeros((B, K), device=dev).index_put((pb, pk), torch.tensor([float(len(cands[b][k])) for b, k in pairs], device=dev))
    return lp, nt, st["h"]


def cand_kl(t_logp: torch.Tensor, s_lp: torch.Tensor) -> torch.Tensor:
    """Mean over rows of KL(teacher || student) between candidate distributions. t_logp: teacher log-probabilities
    (already normalised over the row's candidates, -inf on padding); s_lp: student summed log-probs (-inf on padding)."""
    valid = torch.isfinite(t_logp)
    s_logp = torch.log_softmax(s_lp.masked_fill(~valid, float("-inf")), -1).masked_fill(~valid, 0.0)
    t_safe = t_logp.masked_fill(~valid, 0.0)
    pt = t_logp.exp()                                            # 0 on padding
    return (pt * (t_safe - s_logp)).sum(-1).mean()


def invariance(w: torch.Tensor, groups: Sequence[int]) -> torch.Tensor:
    """mean_q ||w_q - wbar_g(q)||^2 / (||wbar_g(q)||^2 + 1e-6); w [Q, D] FP32, groups = fact index of each question."""
    g = torch.tensor(groups, device=w.device)
    G = int(g.max()) + 1
    cnt = torch.zeros(G, device=w.device).index_add(0, g, torch.ones(len(groups), device=w.device))
    wbar = torch.zeros(G, w.shape[1], device=w.device, dtype=w.dtype).index_add(0, g, w) / cnt[:, None]
    num = (w - wbar[g]).pow(2).sum(-1)
    den = wbar[g].pow(2).sum(-1) + INV_EPS
    return (num / den).mean()


# ---------------------------------------------------------------- data
def with_questions(assets: Assets, lang_tpls: Dict[str, Dict[str, List[str]]],
                   heldout: Dict[str, Dict[str, List[str]]]) -> Assets:
    """A copy of assets whose TRAINING question templates are replaced where lang_tpls has any (an empty list keeps the
    original templates of that relation). The held-out templates are pinned to `heldout` (the original split, from
    Assets.question_sets), so the evaluation questions never change."""
    tpl = {l: dict(v) for l, v in assets.templates.items()}
    for l, rels in lang_tpls.items():
        for rel, qs in rels.items():
            if qs:
                tpl[l][rel] = dict(tpl[l][rel], questions=list(qs), questions_heldout=list(heldout[l][rel]))
    return Assets(assets.labels, tpl, assets.fixture)


def with_instruction(assets: Assets, extra: Dict[str, str]) -> Assets:
    """A copy of assets whose instruction in each given language has `extra[lang]` appended (teacher only)."""
    tpl = {l: dict(v) for l, v in assets.templates.items()}
    for l, s in extra.items():
        tpl[l]["_instruction"] = assets.instruction(l) + " " + s
    return Assets(assets.labels, tpl, assets.fixture)


def pool_cands(tok, assets: Assets, f: dict, lang: str) -> List[List[int]]:
    return [answer_ids(tok, assets.canonical(f["pool"], s, lang)) for s in assets.pool_labels(f["pool"])]


def build_examples(tok, facts: List[dict], qa: Assets, ta: Assets, world: str, langs: Sequence[str]) -> Dict:
    """fact_id -> lang -> [example]: one example per training phrasing. Student prompt = training wrapper, instruction
    and question of `lang` (qa: the chosen question source); teacher prompt = the same plus the English fact line, with
    ta's instruction (A2 decision). pos = (last entity token, final prompt position) in the student prompt."""
    out: Dict[str, Dict[str, List[dict]]] = {}
    for f in facts:
        cands = {l: pool_cands(tok, qa, f, l) for l in langs}
        for l in langs:
            for t, q in enumerate(R.questions(f, qa, l, "train")):
                instr = R.instruction(qa, l)
                S = prompt_ids(tok, q, instr, "train")
                T = prompt_ids(tok, q, R.instruction(ta, l), "train", R.en_fact_line(f, qa, world))
                _, e = R.anchors(tok, q, instr, "train", f["entity"], S)
                out.setdefault(f["fact_id"], {}).setdefault(l, []).append(
                    dict(fact_id=f["fact_id"], lang=l, t=t, S=S, T=T, pos=(e, len(S) - 1), cands=cands[l]))
    return out


@torch.no_grad()
def teacher_dists(parent, tok, ex: Dict, batch: int = 64) -> None:
    """Adds `tlogp` (teacher log-probabilities over the example's candidates, CPU FP32) and `targ` to every example."""
    flat = [x for d in ex.values() for v in d.values() for x in v]
    for i in range(0, len(flat), batch):
        bt = flat[i:i + batch]
        lp, _, _ = cand_pass(parent, [x["T"] for x in bt], [x["cands"] for x in bt], tok.pad_token_id)
        lq = torch.log_softmax(lp, -1).cpu()
        for x, row in zip(bt, lq):
            x["tlogp"] = row[:len(x["cands"])].clone()
            x["targ"] = int(row.argmax())


class Cycler:
    """Deterministic phrasing order per (fact, language): a reshuffled cycle; take(k) returns k distinct indices."""
    def __init__(self, n: int, rng: random.Random):
        self.n, self.rng, self.q = n, rng, []

    def take(self, k: int) -> List[int]:
        got: List[int] = []
        while len(got) < min(k, self.n):
            if not self.q:
                self.q = list(range(self.n)); self.rng.shuffle(self.q)
            i = self.q.pop()
            if i not in got:
                got.append(i)
        while len(got) < k:                                  # fewer phrasings than slots: reuse in cycle order
            got.append(got[len(got) % self.n])
        return got


def batches(ex: Dict, fids: List[str], slots: Sequence[str], rng: random.Random):
    """Infinite generator of steps: each epoch shuffles the facts; a step = FACTS_PER_STEP facts x the slots."""
    langs = sorted(set(slots))                               # fixed order: set order varies between processes
    cyc = {(f, l): Cycler(len(ex[f][l]), random.Random(f"{rng.random()}")) for f in fids for l in langs}
    need = {l: slots.count(l) for l in langs}
    while True:
        order = list(fids)
        rng.shuffle(order)
        for b0 in range(0, len(order) - FACTS_PER_STEP + 1, FACTS_PER_STEP):
            bt, grp = [], []
            for g, f in enumerate(order[b0:b0 + FACTS_PER_STEP]):
                take = {l: cyc[(f, l)].take(k) for l, k in need.items()}
                used = {l: 0 for l in need}
                for l in slots:
                    bt.append(ex[f][l][take[l][used[l]]]); used[l] += 1; grp.append(g)
            yield bt, grp


# ---------------------------------------------------------------- training
def keep_bg(model, body, hw, hb, ktok: Dict, krng: random.Random, pad: int, dev) -> torch.Tensor:
    """The W0K background keep term: KL(parent || student), full vocabulary, 2 sentences per language (en/de/ru/hi)."""
    ks = [s for l in LABEL_LANGS for s in krng.sample(ktok[l], KL_PER_LANG)]
    kid, kmask = _pad(ks, pad, dev)
    valid = kmask.bool()
    with torch.no_grad(), model.disable_adapter(), autocast():
        hp = body(input_ids=kid, attention_mask=kmask).last_hidden_state[valid]
    with autocast():
        hq = body(input_ids=kid, attention_mask=kmask).last_hidden_state[valid]
    return R._kl(hq, hp, hw, hb)


def liw_terms(model, body, hw, hb, bt: List[dict], grp: List[int], t: int, pad: int, dev, inv: bool = True) -> Dict:
    S = [x["S"] for x in bt]
    pos = [list(x["pos"]) for x in bt]
    lp, _, hS = cand_pass(model, S, [x["cands"] for x in bt], pad, layer=t, cap_pos=pos, grad=True)
    K = lp.shape[1]
    tl = torch.full((len(bt), K), float("-inf"))
    for r, x in enumerate(bt):
        tl[r, :len(x["tlogp"])] = x["tlogp"]
    out = {"task": cand_kl(tl.to(dev), lp)}
    with torch.no_grad():
        out["s_acc"] = (lp.argmax(-1).cpu() == torch.tensor([x["targ"] for x in bt])).float().mean()
    if inv:
        with model.disable_adapter():
            hP = prompt_states(model, S, pad, t, pos)
        w = (hS - hP).reshape(len(bt), -1)
        out["inv"] = invariance(w, grp)
        out["w_norm"] = w.detach().norm(dim=-1).mean()
    return out


def warmup_steps(ex: Dict, fids: List[str], langs: Sequence[str]) -> int:
    """Phase 1 warm-up rule: warmup_frac x (steps per epoch over all training examples of the environments) x epochs."""
    T = C.TRAIN
    n = sum(len(ex[f][l]) for f in fids for l in set(langs))
    return max(1, round(T["warmup_frac"] * (-(-n // T["batch"])) * T["epochs"]))


def train_liw(arm: str, spec: Dict, ex: Dict, facts: List[dict], world: str, split: str, tok, out_dir: Optional[str],
              kl_text: Dict[str, List[str]], steps: int = STEPS, seed: int = C.MASTER_SEED, model_id: str = C.MODEL_ID,
              should_stop: Optional[Callable] = None, return_model: bool = False, log_every: int = 10) -> Dict:
    """spec: lam (0 = no invariance term), lora_max (last LoRA block), t (read point), slots (SLOTS key).
    Trains one state; out_dir None = no save (smoke test / A4). Returns the log (and the model if return_model)."""
    T = C.TRAIN
    t0 = time.time()
    slots = SLOTS[spec["slots"]]
    lam = float(spec["lam"])
    with train_attention():
        lspec = dict(C.WRITERS["lora"], targets=R.lora_regex(spec["lora_max"]))
        model, _ = make_trainable("lora", lspec, seed=stable_seed(seed, "lora"), model_id=model_id)
        model.train()
        body, head = body_head(model)
        dev = next(head.parameters()).device
        hw, hb = _head_fp32(head)
        fids = [f["fact_id"] for f in facts]
        warm = warmup_steps(ex, fids, slots)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=R.LR, weight_decay=T["wd"], betas=(0.9, 0.999), eps=1e-8)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
        rng = random.Random(f"{seed}:liw:{split}:{world}")
        krng = random.Random(f"{seed}:kl:{split}:{world}")
        ktok = {l: [tok(x, add_special_tokens=False)["input_ids"][:KL_MAXLEN] for x in v if x.strip()]
                for l, v in kl_text.items()}
        log = {"arm": arm, "world": world, "split": split, "spec": spec, "steps": [], "status": "ok", "warmup": warm,
               "planned_steps": steps, "n_trainable": sum(p.numel() for p in params), "n_facts": len(fids)}
        gen = batches(ex, fids, slots, rng)
        pad = tok.pad_token_id
        step = 0
        while step < steps:
            bt, grp = next(gen)
            parts = liw_terms(model, body, hw, hb, bt, grp, spec["t"], pad, dev, inv=lam > 0)
            parts["keep"] = keep_bg(model, body, hw, hb, ktok, krng, pad, dev)
            loss = parts["task"] + KEEP_W * parts["keep"] + (lam * parts["inv"] if lam > 0 else 0.0)
            vals = {k: float(v.detach()) for k, v in parts.items()}
            if not torch.isfinite(loss):
                log.update(status="nonfinite", nonfinite={"step": step + 1, "what": "loss", "parts": vals})
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, T["clip"])
            if not torch.isfinite(gn):
                log.update(status="nonfinite", nonfinite={"step": step + 1, "what": "gradient", "parts": vals})
                break
            opt.step(); sched.step()
            step += 1
            if step == 1 or step % log_every == 0 or step == steps:
                log["steps"].append({"step": step, "loss": float(loss.detach()), "grad_norm": float(gn), **vals})
            if should_stop is not None and should_stop():
                break
        log["final_step"] = step
        log["train_min"] = round((time.time() - t0) / 60, 3)
        log["s_per_step"] = round((time.time() - t0) / max(1, step), 3)
        if log["status"] == "ok" and step < steps:
            log["status"] = "time_cap"
        if log["status"] == "ok" and out_dir is not None:
            model.eval()
            save_state("lora", model, None, out_dir)
            log["path"] = out_dir
            log["sha256"] = {n: R.sha256_file(os.path.join(out_dir, n)) for n in sorted(os.listdir(out_dir))
                             if os.path.isfile(os.path.join(out_dir, n))}
    del opt
    if return_model:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return log, model
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return log


# ---------------------------------------------------------------- writes, mechanism, patched scoring
def eval_positions(tok, assets: Assets, items: List[dict], byid: Dict[str, dict]) -> List[List[int]]:
    """(last entity token, final prompt position) of each eval item (eval wrapper)."""
    out = []
    for it in items:
        f = byid[it["fact_id"]]
        q = R.questions(f, assets, it["q_lang"], it["tset"])[it["template"]]
        _, e = R.anchors(tok, q, assets.instruction(it["q_lang"]), "eval", f["entity"], it["prompt"])   # as items_for
        out.append([e, len(it["prompt"]) - 1])
    return out


@torch.no_grad()
def writes(model, tok, prompts: List[List[int]], pos: List[List[int]], t: int, batch: int = 256) -> torch.Tensor:
    """w = arm residual - parent residual (adapters off) after block t at pos -> [N, P, H] FP32 on CPU."""
    out = []
    for i in range(0, len(prompts), batch):
        a = prompt_states(model, prompts[i:i + batch], tok.pad_token_id, t, pos[i:i + batch])
        with model.disable_adapter():
            p = prompt_states(model, prompts[i:i + batch], tok.pad_token_id, t, pos[i:i + batch])
        out.append((a - p).cpu())
    return torch.cat(out)


def variance_split(W: torch.Tensor) -> Dict:
    """W [F, L, D]: per fact, shared energy ||mean_l w_l||^2 over total energy mean_l ||w_l||^2 (language-specific =
    1 - shared). Returns the mean over facts (in %) and the number of facts."""
    tot = W.pow(2).sum(-1).mean(1)
    sh = W.mean(1).pow(2).sum(-1)
    ok = tot > 0
    share = (sh[ok] / tot[ok]).numpy() if bool(ok.any()) else np.array([])
    return {"shared_pct": round(100 * float(share.mean()), 1) if share.size else None,
            "specific_pct": round(100 * (1 - float(share.mean())), 1) if share.size else None, "n": int(share.size)}


def cross_cos(W: torch.Tensor, langs: Sequence[str], ref: str = "en") -> Dict[str, float]:
    """Mean over facts of cos(w_ref, w_l) for every other language l (W [F, L, D])."""
    i = list(langs).index(ref)
    return {l: round(float(F.cosine_similarity(W[:, i], W[:, j], dim=-1).mean()), 3)
            for j, l in enumerate(langs) if l != ref}


@torch.no_grad()
def score_patched(model, tok, items: List[dict], pos: List[List[int]], t: Optional[int], add: Optional[torch.Tensor],
                  batch: int = 48) -> List[dict]:
    """Union scoring (items from dossier.add_en_cands) with `add[i]` ([P, H]) added after block t at pos[i] on the
    prompt pass. correct = argmax over the target labels; is_target / is_target_ln = the overall argmax (summed /
    length-normalised log-prob) is a target label."""
    rows = []
    for i in range(0, len(items), batch):
        bt = items[i:i + batch]
        a = None if add is None else add[i:i + batch].to(next(model.parameters()).device)
        lp, nt, _ = cand_pass(model, [x["prompt"] for x in bt], [x["cands"] for x in bt], tok.pad_token_id,
                              layer=t if add is not None else None, cap_pos=pos[i:i + batch] if add is not None else None,
                              add=a)
        lp, nt = lp.cpu(), nt.cpu()
        for x, s, n in zip(bt, lp, nt):
            rows.append(union_row(x, s[:len(x["cands"])], n[:len(x["cands"])]))
    return rows


def union_row(it: dict, s: torch.Tensor, n: torch.Tensor) -> dict:
    k = it["n_target"]
    pred = it["sem"][int(s[:k].argmax())]
    r = {key: it[key] for key in R.ROW_KEYS}
    r.update(pred=pred, correct=pred == it["gold"], is_target=bool(int(s.argmax()) < k),
             is_target_ln=bool(int((s / n).argmax()) < k), differs=it["gold"] in it.get("sem_en", []))
    return r


# ---------------------------------------------------------------- A3: self-translated questions
def chat_prompt(tok, text: str) -> List[int]:
    t = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    return tok(t, add_special_tokens=False)["input_ids"]


def clean_output(s: str) -> str:
    s = s.strip().split("\n")[0].strip()
    for q in ('"', "'", "«", "»", "“", "”", "「", "」"):
        s = s.strip(q)
    return s.strip()


@torch.no_grad()
def self_translate(parent, tok, langs: Sequence[str], heldout: Dict[str, Dict[str, List[str]]]) -> Dict:
    """The parent translates the 6 EN training phrasings per relation into each language (greedy, 48 tokens) and back
    into English. Kept iff the stand-in name appears exactly once, the back-translation has chrF >= 45 against the
    English source, and the template is not a held-out template. Returns {lang: {rel: {"kept": [...], "all": [...]}}}."""
    import sacrebleu
    en = en_templates()
    jobs = [(l, r, q) for l in langs for r, spec in en.items() if not r.startswith("_") for q in spec["questions"]]
    src = [q.replace("{E}", STAND_IN) for _, _, q in jobs]
    fwd = [clean_output(o) for o in greedy_batch(parent, tok, [chat_prompt(tok, TRANS_PROMPT.format(lang=LANG_NAME[l], text=s))
                                                               for (l, _, _), s in zip(jobs, src)], max_new_tokens=48)]
    back = [clean_output(o) for o in greedy_batch(parent, tok, [chat_prompt(tok, TRANS_PROMPT.format(lang="English", text=x))
                                                                for x in fwd], max_new_tokens=48)]
    out: Dict = {}
    for (l, r, q), s, x, b in zip(jobs, src, fwd, back):
        chrf = float(sacrebleu.sentence_chrf(b, [s]).score)
        tpl = x.replace(STAND_IN, "{E}")
        ok = x.count(STAND_IN) == 1 and chrf >= CHRF_MIN and tpl not in heldout.get(l, {}).get(r, [])
        d = out.setdefault(l, {}).setdefault(r, {"kept": [], "all": []})
        d["all"].append({"en": q, "translation": x, "back": b, "chrf": round(chrf, 1), "kept": bool(ok)})
        if ok and tpl not in d["kept"]:
            d["kept"].append(tpl)
    return out
