"""Evidence dossier, Part B (owner request 29 Dec 2026): diagnostics on the frozen parent and on plain LoRA.

Information only, no method experiment. Same tokenizer, chat template, candidate sets and summed continuation
log-probability as Phase 1 (xl/evaluate.py). New pieces:
  * teacher_items: Phase 1 supplied-fact prompt, but the fact line is in English (relation name and value), while the
    instruction, question and answer candidates are in the target language (B0). For English it is exactly the
    Phase 1 supplied-fact item.
  * TailScorer: shared-prefix scoring that runs prompt[:-1] once and then [final prompt token] + candidate[:-1] per
    candidate on top of the cached prefix. The final prompt position and every answer position are computed in the
    tail pass, so hooks there act exactly on "the final prompt position and all answer positions". With no hook it
    gives the same log-probabilities as score_items (checked on the GPU before any result is used).
  * Block (B1): from block L on, the tail queries may not attend to the fact-line tokens (custom boolean mask per
    block via a self-attention pre-hook; blocks < L get the ordinary causal + padding mask).
  * Patch (B2): residual stream after block L at the final prompt position replaced (or a delta added).
  * capture_final / logit lens / geometry helpers (B3, B4).
Conventions: "layer L" = residual stream after decoder block L (0-based, 28 blocks), as in xl/phase1b.py."""
from __future__ import annotations

import contextlib
import random
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from . import config as C
from . import metrics as M
from .data import Assets
from .evaluate import SEP, items_for
from .modeling import (EVAL_SYSTEM, _head_fp32, _head_logprobs, answer_ids, autocast, body_head, layers,
                       prompt_ids)

N_LAYERS = 28
SUBSET_SEED = 270129          # fixed 400-fact subset = 100 of the 200 P1+P2 entities (4 facts each)


# ---------------------------------------------------------------- items
def subset_entities(facts: List[dict], n_entities: int = 100, seed: int = SUBSET_SEED) -> set:
    ents = sorted({f["entity"] for f in facts})
    return set(random.Random(seed).sample(ents, n_entities))


def _chat_text(tok, question: str, instruction: str, context: Optional[str]) -> str:
    user = instruction + "\n" + (context + "\n" if context else "") + question
    msgs = [{"role": "system", "content": EVAL_SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def fact_token_positions(tok, question: str, instruction: str, context: str, prompt: List[int]) -> List[int]:
    """Token indices (in prompt) of every token that overlaps the characters of the fact line."""
    text = _chat_text(tok, question, instruction, context)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    assert list(enc["input_ids"]) == list(prompt), "teacher prompt text does not reproduce prompt_ids"
    user = instruction + "\n" + context + "\n" + question
    u0 = text.index(user)
    a, b = u0 + len(instruction) + 1, u0 + len(instruction) + 1 + len(context)
    assert text[a:b] == context
    pos = [k for k, (s, e) in enumerate(enc["offset_mapping"]) if s < b and e > a]
    assert pos and max(pos) < len(prompt) - 1
    return pos


def teacher_items(facts: List[dict], assets: Assets, tok, world: str, lang: str, tset: str = "heldout") -> List[dict]:
    """B0: English fact line in the prompt; instruction, question and answer candidates in `lang`.
    Built from items_for(condition="closed") so question, candidates and metadata are identical; only the context differs."""
    base = items_for(facts, assets, tok, world, lang, lang, tset, "closed")
    by_id = {f["fact_id"]: f for f in facts}
    instr = assets.instruction(lang)
    out = []
    for it in base:
        f = by_id[it["fact_id"]]
        if lang == "en":
            qs = f["questions_en"] if tset == "train" else f["questions_en_heldout"]
        else:
            tr, ho = assets.question_sets(lang, f["relation"])
            qs = [q.format(E=f["entity"]) for q in (tr if tset == "train" else ho)]
        q = qs[it["template"]]
        ctx = f["entity"] + SEP + assets.relation_name("en", f["relation"]) + ": " + \
            assets.canonical(f["pool"], it["gold"], "en")
        p = prompt_ids(tok, q, instr, "eval", ctx)
        assert p[-1] == it["prompt"][-1]
        out.append({**it, "condition": "teacher_en_fact", "prompt": p, "context": ctx,
                    "fact_pos": fact_token_positions(tok, q, instr, ctx, p)})
    return out


def add_en_cands(items: List[dict], assets: Assets, tok, facts: List[dict]) -> List[dict]:
    """Union candidate set for the language-switch count: target candidates first (scored exactly as Phase 1),
    then each English canonical label whose string differs from the target canonical label of the same value."""
    pool = {f["fact_id"]: f["pool"] for f in facts}
    out = []
    for it in items:
        p = pool[it["fact_id"]]
        tgt = [assets.canonical(p, s, it["a_lang"]) for s in it["sem"]]
        extra, extra_sem = [], []
        for s in it["sem"]:
            en = assets.canonical(p, s, "en")
            if en not in tgt:
                extra.append(answer_ids(tok, en)); extra_sem.append(s)
        out.append({**it, "n_target": len(it["cands"]), "cands": it["cands"] + extra, "sem_en": extra_sem})
    return out


def rows_from(items: List[dict], lp: torch.Tensor, nt: torch.Tensor) -> List[dict]:
    """Same fields and rule as xl.evaluate.score_items (argmax of summed log-prob over the target candidates).
    With English extras: switch_en = the best candidate overall is an English label."""
    rows, pos = [], 0
    for it in items:
        K = len(it["cands"])
        kt = it.get("n_target", K)
        s, n = lp[pos:pos + K], nt[pos:pos + K].float()
        pos += K
        st = s[:kt]
        pred = it["sem"][int(st.argmax())]
        pred_n = it["sem"][int((st / n[:kt]).argmax())]
        gi, oi = it["sem"].index(it["gold"]), it["sem"].index(it["other"])
        r = {k: it[k] for k in ("fact_id", "entity", "relation", "changed", "world", "q_lang", "a_lang", "tset",
                                "template", "condition", "gold")}
        r.update(pred=pred, correct=pred == it["gold"], pred_norm=pred_n, correct_norm=pred_n == it["gold"],
                 lp_gold=float(s[gi]), lp_other=float(s[oi]), n_cands=kt)
        if K > kt:
            r["switch_en"] = bool(int(s.argmax()) >= kt)
        rows.append(r)
    return rows


# ---------------------------------------------------------------- hooks
class Cond:
    """A tail-pass intervention. begin(info) installs hooks for one tail batch, end() removes them."""
    name = "none"

    def begin(self, model, info):
        pass

    def end(self):
        pass


class Block(Cond):
    """B1: blocks >= L: tail queries (final prompt position + answer positions) cannot attend to fact-line tokens."""
    def __init__(self, L: int, fact_mask: torch.Tensor):
        self.L, self.fact_mask, self.hs = L, fact_mask, []          # fact_mask: (n_items, max_prompt) bool
        self.name = f"block{L}"

    def begin(self, model, info):
        P, Lp, M = info["P"], info["Lp"], info["M"]
        dev = info["prefix_mask"].device
        causal = torch.tril(torch.ones(M, M, dtype=torch.bool, device=dev))
        tail = causal[None] & info["tail_mask"][:, None, :]                       # (P, M, M)
        pre = info["prefix_mask"][:, None, :].expand(P, M, Lp)                     # (P, M, Lp)
        base = torch.cat([pre, tail], dim=2)[:, None]                              # (P, 1, M, Lp+M)
        fm = self.fact_mask[info["item"], :Lp]                                     # (P, Lp)
        blocked = torch.cat([pre & ~fm[:, None, :], tail], dim=2)[:, None]
        for l, layer in enumerate(layers(model)):
            m = blocked if l >= self.L else base
            self.hs.append(layer.self_attn.register_forward_pre_hook(
                lambda mod, args, kw, m=m: (args, {**kw, "attention_mask": m}), with_kwargs=True))

    def end(self):
        for h in self.hs:
            h.remove()
        self.hs = []


class Patch(Cond):
    """B2: residual after block L at the final prompt position (tail position 0): replace by vec, or add vec."""
    def __init__(self, L: int, vecs: torch.Tensor, mode: str, name: str):
        assert mode in ("replace", "add")
        self.L, self.vecs, self.mode, self.name, self.h = L, vecs, mode, name, None   # vecs: (n_items, d)

    def begin(self, model, info):
        v = self.vecs[info["item"]]

        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h.clone()
            if self.mode == "replace":
                h[:, 0] = v.to(h.dtype)
            else:
                h[:, 0] = (h[:, 0].float() + v.float()).to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        self.h = layers(model)[self.L].register_forward_hook(hook)

    def end(self):
        if self.h is not None:
            self.h.remove()
            self.h = None


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def tail_score(model, tok, items: List[dict], conds: Sequence[Cond], prefix_tokens: int = 1 << 17,
               tail_tokens: int = 1 << 15, kv_budget: int = 1 << 19) -> Dict[str, List[dict]]:
    """{cond.name: rows}. Prefix = prompt[:-1] (unpatched, run once per item); tail = [prompt[-1]] + cand[:-1],
    position len(prompt)-1+t, keys = prefix (padding hidden) + causal tail."""
    from transformers import DynamicCache
    body, head = body_head(model)
    dev = next(head.parameters()).device
    pad = tok.pad_token_id
    offs = np.cumsum([0] + [len(it["cands"]) for it in items])
    n_pairs = int(offs[-1])
    lp = {c.name: torch.zeros(n_pairs, dtype=torch.float32, device=dev) for c in conds}
    nt = torch.tensor([len(c) for it in items for c in it["cands"]])
    order = sorted(range(len(items)), key=lambda k: -len(items[k]["prompt"]))
    clen = lambda pr: len(items[pr[1]]["cands"][pr[2]])
    i = 0
    while i < len(order):
        Lp = len(items[order[i]]["prompt"]) - 1
        chunk = []
        while i < len(order) and (not chunk or (len(chunk) + 1) * Lp <= prefix_tokens):
            chunk.append(order[i]); i += 1
        B = len(chunk)
        ids = torch.full((B, Lp), pad, dtype=torch.long)
        mask = torch.zeros((B, Lp), dtype=torch.long)
        plen = []
        for b, k in enumerate(chunk):
            p = items[k]["prompt"][:-1]
            ids[b, :len(p)] = torch.tensor(p); mask[b, :len(p)] = 1; plen.append(len(p) + 1)
        ids, mask = ids.to(dev), mask.to(dev)
        with autocast():
            cache = body(input_ids=ids, attention_mask=mask, use_cache=True).past_key_values
        pairs = [(b, k, j) for b, k in enumerate(chunk) for j in range(len(items[k]["cands"]))]
        r0 = 0
        while r0 < len(pairs):
            Mx, r1 = 0, r0
            while r1 < len(pairs):
                m = max(Mx, clen(pairs[r1]))
                n = r1 - r0 + 1
                if r1 > r0 and (n * m > tail_tokens or n * Lp > kv_budget):
                    break
                Mx = m; r1 += 1
            bt = pairs[r0:r1]; r0 = r1
            P = len(bt)
            ids2 = torch.full((P, Mx), pad, dtype=torch.long)
            m2 = torch.zeros((P, Mx), dtype=torch.long)
            pos2 = torch.zeros((P, Mx), dtype=torch.long)
            tg_r, tg_t, tg_id, tg_pair = [], [], [], []
            for r, (b, k, j) in enumerate(bt):
                c = items[k]["cands"][j]
                seq = [items[k]["prompt"][-1]] + list(c[:-1])
                ids2[r, :len(seq)] = torch.tensor(seq); m2[r, :len(seq)] = 1
                pos2[r] = plen[b] - 1 + torch.arange(Mx)
                for t in range(len(c)):
                    tg_r.append(r); tg_t.append(t); tg_id.append(c[t]); tg_pair.append(int(offs[k]) + j)
            bidx = torch.tensor([b for b, _, _ in bt], device=dev)
            info = {"P": P, "Lp": Lp, "M": Mx, "item": torch.tensor([k for _, k, _ in bt], device=dev),
                    "prefix_mask": mask.index_select(0, bidx).bool(), "tail_mask": m2.to(dev).bool()}
            full_mask = torch.cat([mask.index_select(0, bidx), m2.to(dev)], dim=1)
            for cnd in conds:
                exp = DynamicCache()
                for li, layer in enumerate(cache.layers):
                    exp.update(layer.keys.index_select(0, bidx), layer.values.index_select(0, bidx), li)
                cnd.begin(model, info)
                try:
                    with autocast():
                        h = body(input_ids=ids2.to(dev), attention_mask=full_mask, position_ids=pos2.to(dev),
                                 past_key_values=exp, use_cache=True).last_hidden_state
                finally:
                    cnd.end()
                sel = h[torch.tensor(tg_r, device=dev), torch.tensor(tg_t, device=dev)]
                v = _head_logprobs(head, sel, torch.tensor(tg_id, device=dev))
                lp[cnd.name].index_add_(0, torch.tensor(tg_pair, device=dev), v)
                del exp, h
        del cache
    return {name: rows_from(items, x.cpu(), nt) for name, x in lp.items()}


def fact_mask_tensor(items: List[dict], dev) -> torch.Tensor:
    L = max(len(it["prompt"]) for it in items)
    fm = torch.zeros((len(items), L), dtype=torch.bool)
    for k, it in enumerate(items):
        fm[k, it["fact_pos"]] = True
    return fm.to(dev)


# ---------------------------------------------------------------- states
@torch.no_grad()
def capture_final(model, tok, items: List[dict], ls: Sequence[int] = tuple(range(N_LAYERS)), batch: int = 256) -> torch.Tensor:
    """(n_items, len(ls), d) bfloat16 on the model device: residual after block l at the final prompt position."""
    body, head = body_head(model)
    dev = next(head.parameters()).device
    d = body.config.hidden_size
    out = torch.zeros((len(items), len(ls), d), dtype=torch.bfloat16, device=dev)
    got = {}
    hs = [layers(model)[l].register_forward_hook(
        lambda m, i, o, l=l: got.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in ls]
    try:
        for b0 in range(0, len(items), batch):
            ps = [it["prompt"] for it in items[b0:b0 + batch]]
            Lm = max(len(p) for p in ps)
            ids = torch.full((len(ps), Lm), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(ps), Lm), dtype=torch.long)
            for r, p in enumerate(ps):
                ids[r, :len(p)] = torch.tensor(p); mask[r, :len(p)] = 1
            with autocast():
                body(input_ids=ids.to(dev), attention_mask=mask.to(dev))
            rows = torch.arange(len(ps), device=dev)
            last = torch.tensor([len(p) - 1 for p in ps], device=dev)
            for j, l in enumerate(ls):
                out[b0:b0 + len(ps), j] = got[l][rows, last].to(torch.bfloat16)
    finally:
        for h in hs:
            h.remove()
    return out


@torch.no_grad()
def logit_lens_ranks(model, states: torch.Tensor, targets: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    """states (n, Ly, d); targets (n, T) token ids -> ranks (n, Ly, T): number of vocabulary entries with a strictly
    higher logit than the target after the final RMSNorm and the (FP32) unembedding. Rank 0 = top-1."""
    body, head = body_head(model)
    w, b = _head_fp32(head)
    n, Ly, _ = states.shape
    out = torch.zeros((n, Ly, targets.shape[1]), dtype=torch.long)
    with torch.autocast(device_type=states.device.type, enabled=False):
        for l in range(Ly):
            for s in range(0, n, chunk):
                h = body.norm(states[s:s + chunk, l].float())
                lg = torch.nn.functional.linear(h, w, b)                      # (c, V) fp32
                tg = targets[s:s + chunk].to(lg.device)
                tv = lg.gather(1, tg)                                         # (c, T)
                out[s:s + chunk, l] = (lg[:, None, :] > tv[:, :, None]).sum(-1).cpu()
    return out


def cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1)


# ---------------------------------------------------------------- metrics
def switch_rate(rows: List[dict]):
    """(% of items whose top candidate is an added English label, n items) over the items that HAVE a distinct English
    candidate (labels identical in both languages, e.g. years or German 'Japan', add none); None if no such item."""
    d = [r["switch_en"] for r in rows if "switch_en" in r]
    return (100 * float(np.mean(d)), len(d)) if d else None


def lang_summary(rows: List[dict], draws: int = C.BOOT_DRAWS_DEV) -> Dict:
    """Item accuracy over all facts and both worlds (template-averaged per fact, entity-clustered), per-world
    accuracy and paired accuracy on changed facts."""
    out = {"n_rows": len(rows)}
    if not rows:
        return out
    out["acc_all"] = M.boot_mean(M.entity_means(M.fact_values(rows, None, "acc")), draws)
    for k in ("acc_A", "acc_B", "paired"):
        out[f"changed_{k}"] = M.boot_mean(M.entity_means(M.fact_values(rows, True, k)), draws)
    sw = switch_rate(rows)
    if sw is not None:
        out["switch_en_pct"], out["switch_en_n"] = sw
    return out


def retention(teacher: List[dict], blocked: List[dict], draws: int = C.BOOT_DRAWS_DEV) -> Dict:
    """Share of the teacher's correct items (fact, world, template) that stay correct; entity-clustered CI."""
    key = lambda r: (r["fact_id"], r["world"], r["template"])
    t = {key(r): r for r in teacher}
    per = {}
    for r in blocked:
        tr = t[key(r)]
        if tr["correct"]:
            per.setdefault(r["entity"], []).append(float(r["correct"]))
    em = {e: float(np.mean(v)) for e, v in per.items()}
    out = M.boot_mean(em, draws)
    out["n_teacher_correct"] = int(sum(len(v) for v in per.values()))
    out["pooled"] = 100 * float(np.mean([x for v in per.values() for x in v])) if per else float("nan")
    return out


def by_lang(rows: List[dict]) -> Dict[str, List[dict]]:
    d: Dict[str, List[dict]] = {}
    for r in rows:
        d.setdefault(r["q_lang"], []).append(r)
    return d
