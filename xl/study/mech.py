"""Part M of the "Found but Not Said" study (instruction §7: M1-M10, ECLeKTic), G6 (§5), Lu et al.'s recall and
translation vectors and Wang et al.'s linear shortcut (§8). Owner: agent E.

Conventions (reports/study/ARCHITECTURE.md, reports/study/lu_wang_methods.md):
- "state after block l" = output of layers(model)[l] (= output_hidden_states[l + 1]), pre final norm.
- Lu et al.'s resid_pre[l] (input of block l) = output of block l - 1: a vector "added at layer l" is an Edit on block
  l - 1's output (so l >= 1 here; see the deviations in the final report).
- Relative depth = block / nb; depth_layer(nb, f) = round(f * nb) clipped to [0, nb - 1].
- Logit lens = the model's final norm, then the unembedding in FP32.
- Every public function takes the session S (S["tok"], S["pad"]; optional S["A"], S["wrapper"], S["log"], S["left"],
  S["out"], S["dump"], S["flores"]) and returns a JSON-able dict (numbers only); big arrays go to S["out"]/mech/*.npz.

Items: the battery's ranking items (xl.study.battery.rank_items: union `cands` with sem_l/idx_l and sem_en/idx_en) or
Phase 1 style items (cands aligned with sem; EN candidates from `cands_en` or built with battery.label_ids). F3 = argmax
of the summed log-probability over the target-label candidates (first maximum in pool order), F4 = the same over the
EN-label candidates. Optional item fields: ent_pos (entity token indices), ent_surface / entity_shown (the entity as it
appears in the prompt), user (user-turn text).
"""
from __future__ import annotations

import difflib
import json
import math
import os
import random
import re
import zlib
from collections import defaultdict, namedtuple
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from xl.ctw import Edit, NeuronAblation, _edit_hook, _prompt_mask, _Stop, capture
from xl.ctw import score as ctw_score
from xl.ctw_data import span_tokens
from xl.modeling import EVAL_SYSTEM, _head_fp32, autocast, body_head, layers, train_attention
from xl.study.common import check_time

SEED = 270129
MLP_MODULES = ("gate_proj", "up_proj", "down_proj")
ATTN_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")
WRITE_MODULES = ("o_proj", "down_proj")            # modules whose output is written into the residual stream
M2_CLASSES = ("say", "read", "find", "unresolved", "read_untestable")
LAPE_COLUMNS = ("en", "de", "tr", "ru", "hi", "zh", "as")
NAN = float("nan")


# ===================================================================================== small helpers
def _log(S, msg: str) -> None:
    f = S.get("log") if isinstance(S, dict) else None
    (f or print)(f"[mech] {msg}")


def _dev(model):
    return next(body_head(model)[1].parameters()).device


def n_blocks(model) -> int:
    return len(layers(model))


def depth_layer(nb: int, frac: float) -> int:
    return min(nb - 1, max(0, int(round(frac * nb))))


def layer_span(nb: int, lo: float, hi: float) -> List[int]:
    return list(range(depth_layer(nb, lo), depth_layer(nb, hi) + 1))


def _chunks(n: int, size: int):
    for i in range(0, n, size):
        yield list(range(i, min(n, i + size)))


def _fid(it):
    return it.get("fact_id", it.get("uuid"))


def _ent(it):
    return it.get("entity") or it.get("sub") or str(_fid(it))


def _qlang(it):
    return it.get("q_lang", it.get("lang"))


def _ent_surface(it):
    return it.get("ent_surface") or it.get("entity_shown") or it.get("entity") or it.get("sub")


_META = ("fact_id", "entity", "relation", "changed", "world", "q_lang", "a_lang", "template", "fmt", "condition", "gold")


def _meta(it: dict) -> dict:
    r = {k: it[k] for k in _META if k in it}
    r.setdefault("fact_id", _fid(it))
    r.setdefault("entity", _ent(it))
    r.setdefault("q_lang", _qlang(it))
    return r


def _key(it) -> tuple:
    return (_fid(it), _qlang(it), it.get("world"), it.get("template"))


def _f(x, nd: int = 6):
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def _g(x, sig: int = 6):
    """Rounded to `sig` significant digits (probabilities), None for non-finite."""
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else float(f"{x:.{sig}g}")


def _clean(d):
    """JSON-able copy: numpy scalars -> float, NaN -> None, tensors dropped."""
    if isinstance(d, dict):
        return {str(k): _clean(v) for k, v in d.items() if not isinstance(v, (torch.Tensor, np.ndarray)) or
                getattr(v, "ndim", 1) == 0}
    if isinstance(d, (list, tuple)):
        return [_clean(v) for v in d]
    if isinstance(d, (np.floating, float)):
        return _f(d)
    if isinstance(d, (np.integer,)):
        return int(d)
    if isinstance(d, (np.bool_,)):
        return bool(d)
    if isinstance(d, torch.Tensor):
        return _clean(d.item())
    return d


def _save(S, name: str, **arrays) -> Optional[str]:
    if not isinstance(S, dict) or not S.get("out"):
        return None
    d = os.path.join(S["out"], "mech")
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name + ".npz")
    np.savez_compressed(p, **{k: (v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v))
                              for k, v in arrays.items()})
    return p


def _dump(S, name: Optional[str], rows: List[dict]) -> None:
    if name and isinstance(S, dict) and callable(S.get("dump")):
        S["dump"](name, rows)


# ------------------------------------------------------------------ bootstrap (xl.study.metrics conventions)
def entity_table(rows: Iterable[dict], key) -> Dict[str, float]:
    """entity -> mean over its facts of (mean over the fact's rows of key); key: field name or fn(row) -> value."""
    per, ent = defaultdict(list), {}
    for r in rows:
        v = key(r) if callable(key) else r.get(key)
        if v is None:
            continue
        v = float(v)
        if not math.isfinite(v):
            continue
        f = (r.get("fact_id"), r.get("q_lang"))
        per[f].append(v)
        ent[f] = r.get("entity", f)
    e = defaultdict(list)
    for f, vs in per.items():
        e[ent[f]].append(float(np.mean(vs)))
    return {k: float(np.mean(v)) for k, v in e.items()}


def boot(rows: Iterable[dict], key) -> Dict:
    """Entity-clustered bootstrap (2,000 draws, seed 270129) of the mean of key: {est, lo, hi, n_entities, n}."""
    rows = list(rows)
    t = entity_table(rows, key)
    n = sum(1 for r in rows if (key(r) if callable(key) else r.get(key)) is not None)
    if not t:
        return {"est": None, "lo": None, "hi": None, "n_entities": 0, "n": n}
    from xl.study import metrics as SM
    r = SM.boot_mean(t)
    return _clean({"est": r["est"], "lo": r["lo"], "hi": r["hi"], "n_entities": r["n_entities"], "n": n})


def boot_stat(tables: Dict[str, Dict[str, float]], fn: Callable[[Dict[str, float]], float], name: str = "x") -> Dict:
    from xl.study import metrics as SM
    r = SM.boot_stats(tables, {name: fn})[name]
    return _clean({k: v for k, v in r.items() if k != "samples"})


# ===================================================================================== item views and scoring
View = namedtuple("View", "cands sem_l idx_l sem_en idx_en g_l g_en")
_QID = re.compile(r"^Q\d+$")


def _en_label(S, it, s: str) -> str:
    if it.get("lab_en") and s in it["lab_en"]:
        return it["lab_en"][s]
    A = S.get("A")
    if A is not None and it.get("pool"):
        try:
            return A.canonical(it["pool"], s, "en")
        except Exception:
            pass
    return s


def _en_cands(S, it) -> Optional[List[List[int]]]:
    if it.get("cands_en"):
        return [list(c) for c in it["cands_en"]]
    if _qlang(it) == "en" and it.get("a_lang", "en") == "en":
        return [list(c) for c in it["cands"]]
    if "uuid" in it or any(_QID.match(str(s)) for s in it["sem"]):
        return None                                       # mLAMA items: pass cands_en explicitly
    try:
        from xl.study.battery import label_ids
        return [list(label_ids(S, _en_label(S, it, s), "en")) for s in it["sem"]]
    except Exception:
        from xl.modeling import answer_ids
        return [list(answer_ids(S["tok"], _en_label(S, it, s))) for s in it["sem"]]


def view(S, it: dict) -> View:
    """Union candidates of an item with the target-label and EN-label index maps (pool order)."""
    if "idx_l" in it:
        cands = [list(c) for c in it["cands"]]
        sem_l, idx_l = list(it["sem_l"]), list(it["idx_l"])
        sem_en, idx_en = list(it.get("sem_en") or []), list(it.get("idx_en") or [])
    else:
        cands = [list(c) for c in it["cands"]]
        sem_l, idx_l = list(it["sem"]), list(range(len(it["sem"])))
        ce = _en_cands(S, it)
        if ce is None:
            sem_en, idx_en = [], []
        else:
            sem_en = list(it.get("sem_en") or it["sem"])
            idx_en = list(range(len(cands), len(cands) + len(ce)))
            cands = cands + ce
    g = it["gold"]
    return View(cands, sem_l, idx_l, sem_en, idx_en, sem_l.index(g) if g in sem_l else None,
                sem_en.index(g) if g in sem_en else None)


def _slice_edits(edits: Sequence[Edit], idx: List[int]) -> List[Edit]:
    t = torch.tensor(idx, dtype=torch.long)
    return [Edit(e.layer, e.vecs[t], [e.pos[k] for k in idx], e.mode) for e in edits]


def score_items(S, model, items: List[dict], edits: Sequence[Edit] = (), knock: Optional[List[dict]] = None,
                chunk: int = 256, what: str = "score", views: Optional[List[View]] = None) -> Dict:
    """F3 (target words) and F4 (English words) of the same prompts in one prefix-shared pass (xl.ctw.score with
    optional edits / attention knockout). Returns numpy arrays over items: ct, ce (correct), pt, pe (predicted pool
    index), lpt, lpe (gold log-probs), has_en, top_en (the best EN-only candidate beats every target candidate), and
    lp (list of per-item FP32 tensors over the union candidates)."""
    n = len(items)
    views = views or [view(S, it) for it in items]
    o = {"ct": np.zeros(n, bool), "ce": np.zeros(n, bool), "pt": np.full(n, -1), "pe": np.full(n, -1),
         "lpt": np.full(n, NAN), "lpe": np.full(n, NAN), "has_en": np.zeros(n, bool), "top_en": np.zeros(n, bool),
         "lp": [None] * n}
    for idx in _chunks(n, chunk):
        check_time(S, 2.0, what)
        sub = [{"prompt": items[k]["prompt"], "cands": views[k].cands} for k in idx]
        lp, _ = ctw_score(model, sub, S["pad"], edits=_slice_edits(edits, idx),
                          knock=[knock[k] for k in idx] if knock is not None else None)
        for j, k in enumerate(idx):
            v = views[k]
            s = lp[j, :len(v.cands)].clone()
            o["lp"][k] = s
            st = s[v.idx_l]
            o["pt"][k] = int(st.argmax())
            if v.g_l is not None:
                o["ct"][k] = o["pt"][k] == v.g_l
                o["lpt"][k] = float(st[v.g_l])
            if v.idx_en:
                se = s[v.idx_en]
                o["has_en"][k] = True
                o["pe"][k] = int(se.argmax())
                if v.g_en is not None:
                    o["ce"][k] = o["pe"][k] == v.g_en
                    o["lpe"][k] = float(se[v.g_en])
                tset = {tuple(v.cands[i]) for i in v.idx_l}
                only = [float(se[j2]) for j2, i in enumerate(v.idx_en) if tuple(v.cands[i]) not in tset]
                o["top_en"][k] = bool(only) and max(only) > float(st.max())
    return o


# ===================================================================================== forward runner and logit lens
@torch.no_grad()
def run(model, prompts: Sequence[List[int]], pad: int, *, edits: Sequence[Edit] = (), grab: Sequence[int] = (),
        tokens: Optional[torch.Tensor] = None, top1: bool = False, knocks: Optional[List[dict]] = None,
        knock_layers: Optional[Sequence[int]] = None, batch_tokens: int = 1 << 15) -> Dict:
    """One batched forward pass per chunk (right padding). edits: xl.ctw.Edit on block outputs (applied before any
    grab on the same block); grab: blocks whose final-position output is returned as states (n, len(grab), d) FP32
    CPU; tokens (n, T) ids -> lp (n, T) final-position log-probs (FP32 head); top1 -> final top-1 ids; knocks
    (xl.ctw._prompt_mask format) applied in knock_layers only (all blocks if None)."""
    dev = _dev(model)
    body, head = body_head(model)
    grab = list(grab)
    n = len(prompts)
    need_head = tokens is not None or top1
    wb = _head_fp32(head) if need_head else None
    st = None
    lpt = torch.full((n, tokens.shape[1]), NAN) if tokens is not None else None
    t1 = torch.zeros(n, dtype=torch.long) if top1 else None
    order = sorted(range(n), key=lambda k: -len(prompts[k]))
    i = 0
    while i < n:
        Lm = len(prompts[order[i]])
        ch = order[i:i + max(1, batch_tokens // Lm)]
        i += len(ch)
        B = len(ch)
        ids = torch.full((B, Lm), pad, dtype=torch.long)
        am = torch.zeros((B, Lm), dtype=torch.long)
        for r, k in enumerate(ch):
            ids[r, :len(prompts[k])] = torch.tensor(prompts[k])
            am[r, :len(prompts[k])] = 1
        ids, am = ids.to(dev), am.to(dev)
        fin = torch.tensor([len(prompts[k]) - 1 for k in ch], device=dev)
        rows = torch.arange(B, device=dev)
        ck = torch.tensor(ch)
        got, hs = {}, []
        try:
            for e in edits:
                pos = torch.tensor([e.pos[k] if e.pos[k] >= 0 else len(prompts[k]) - 1 for k in ch], device=dev)
                hs.append(layers(model)[e.layer].register_forward_hook(
                    _edit_hook(rows, pos, e.vecs[ck].to(dev).float(), e.mode)))
            for l in grab:
                def g(mod, inp, out, l=l):
                    h = out[0] if isinstance(out, tuple) else out
                    got[l] = h[rows, fin].float()
                hs.append(layers(model)[l].register_forward_hook(g))
            if knocks is not None:
                m4 = _prompt_mask(am, [knocks[k] for k in ch])
                kl = range(len(layers(model))) if knock_layers is None else knock_layers
                for l in kl:
                    hs.append(layers(model)[l].self_attn.register_forward_pre_hook(
                        lambda mod, args, kw, m=m4: (args, {**kw, "attention_mask": m}), with_kwargs=True))
            if not need_head and grab:
                def stop(mod, inp, out):
                    raise _Stop
                hs.append(layers(model)[max(grab)].register_forward_hook(stop))
            out = None
            try:
                with autocast():
                    out = body(input_ids=ids, attention_mask=am)
            except _Stop:
                pass
        finally:
            for h in hs:
                h.remove()
        if grab:
            vals = torch.stack([got[l] for l in grab], 1).cpu()
            if st is None:
                st = torch.zeros((n, len(grab), vals.shape[-1]))
            st[ck] = vals
        if need_head:
            last = out.last_hidden_state[rows, fin].float()
            lg = last @ wb[0].T
            if wb[1] is not None:
                lg = lg + wb[1]
            lps = F.log_softmax(lg, -1)
            if tokens is not None:
                tk = tokens[ck].to(dev)
                lpt[ck] = lps.gather(1, tk.clamp_min(0)).masked_fill(tk < 0, NAN).cpu()
            if top1:
                t1[ck] = lps.argmax(-1).cpu()
            del lps, lg
    return {"states": st, "lp": lpt, "top1": t1}


@torch.no_grad()
def lens(model, H: torch.Tensor, fn: Callable, rows: int = 256, wb=None) -> None:
    """Logit lens of states H (N, d): calls fn(logprobs (r, V) FP32 on the model device, slice) chunk by chunk."""
    body, head = body_head(model)
    dev = _dev(model)
    w, b = wb or _head_fp32(head)
    norm = body.norm
    for i in range(0, len(H), rows):
        x = norm(H[i:i + rows].to(dev, norm.weight.dtype)).float()
        lg = x @ w.T
        if b is not None:
            lg = lg + b
        fn(F.log_softmax(lg, -1), slice(i, i + len(x)))


def final_states(S, model, items: List[dict], blocks: Optional[Sequence[int]] = None, edits: Sequence[Edit] = (),
                 chunk: int = 256, half: bool = True) -> torch.Tensor:
    """(n, len(blocks), d) final-position states (FP16 on CPU when half, to bound memory at 7B)."""
    blocks = list(range(n_blocks(model))) if blocks is None else list(blocks)
    out = None
    for idx in _chunks(len(items), chunk):
        check_time(S, 2.0, "states")
        st = run(model, [items[k]["prompt"] for k in idx], S["pad"], edits=_slice_edits(edits, idx), grab=blocks)["states"]
        st = st.half() if half else st
        if out is None:
            out = torch.zeros((len(items),) + tuple(st.shape[1:]), dtype=st.dtype)
        out[idx] = st
    return out


# ===================================================================================== M1 conversion curves
def m1_conversion(S, model, items: List[dict], name: Optional[str] = None, chunk: int = 64) -> Dict:
    """Pool-restricted logit lens at the final position, every block. Per item: rank of the gold value among the pool
    values decoded by the first token of their EN label (rank_en) and of their target label (rank_l), 0 = top-1
    (rank = number of pool values with a strictly higher first-token log-prob); probabilities of the gold's two first
    tokens over the full vocabulary (p_en, p_l). found_layer = first block >= 50% depth with the gold top-1 among the
    pool in either form; found_m2 = top-1 in either form at some block in [50% depth, nb - 3] (M2's test);
    converted = P(target first token) > P(EN first token) at the last block (None when the two first tokens are the
    same token or the EN form is missing)."""
    nb = n_blocks(model)
    L50, L3 = depth_layer(nb, 0.5), nb - 3
    wb = _head_fp32(body_head(model)[1])
    rows = []
    for idx in _chunks(len(items), chunk):
        check_time(S, 2.0, "M1")
        sub = [items[k] for k in idx]
        views = [view(S, it) for it in sub]
        H = run(model, [it["prompt"] for it in sub], S["pad"], grab=range(nb))["states"]
        Kmax = max(len(v.idx_l) + len(v.idx_en) for v in views)
        T = torch.zeros((len(sub), Kmax), dtype=torch.long)
        for r, v in enumerate(views):
            ft = [v.cands[j][0] for j in v.idx_l] + [v.cands[j][0] for j in v.idx_en]
            T[r, :len(ft)] = torch.tensor(ft)
        Tr = T.repeat_interleave(nb, 0)
        res = torch.empty((len(sub) * nb, Kmax))

        def fn(lps, sl):
            res[sl] = lps.gather(1, Tr[sl].to(lps.device)).cpu()
        lens(model, H.reshape(-1, H.shape[-1]), fn, wb=wb)
        res = res.view(len(sub), nb, Kmax)
        for r, (it, v) in enumerate(zip(sub, views)):
            Kl, Ke = len(v.idx_l), len(v.idx_en)
            row = _meta(it)
            rk = {}
            for form, s, g in (("l", res[r, :, :Kl], v.g_l), ("en", res[r, :, Kl:Kl + Ke], v.g_en)):
                if g is None or s.shape[1] == 0:
                    rk[form] = None
                    row["rank_" + form] = row["p_" + form] = None
                    continue
                rank = (s > s[:, g:g + 1]).sum(1)
                rk[form] = rank
                row["rank_" + form] = rank.tolist()
                row["p_" + form] = [_g(math.exp(x)) for x in s[:, g].tolist()]
            top = torch.zeros(nb, dtype=torch.bool)
            for form in ("l", "en"):
                if rk[form] is not None:
                    top |= rk[form] == 0
            fl = [l for l in range(L50, nb) if top[l]]
            row.update(found_layer=fl[0] if fl else None, found_rel=_f(fl[0] / nb) if fl else None, found=bool(fl),
                       found_m2=bool(top[L50:L3 + 1].any()), nb=nb)
            if v.g_l is not None and v.g_en is not None:
                tl, te = v.cands[v.idx_l[v.g_l]][0], v.cands[v.idx_en[v.g_en]][0]
                row["first_same"] = tl == te
                row["converted"] = None if tl == te else bool(res[r, nb - 1, v.g_l] > res[r, nb - 1, Kl + v.g_en])
            else:
                row["first_same"], row["converted"] = None, None
            rows.append(row)
    _dump(S, name, rows)
    return {"rows": rows, "summary": m1_summary(rows, nb)}


def m1_summary(rows: List[dict], nb: int) -> Dict:
    by = defaultdict(list)
    for r in rows:
        by[r["q_lang"]].append(r)
    out = {}
    for lang, rs in sorted(by.items()):
        d = {"n": len(rs)}
        for form in ("l", "en"):
            ok = [r for r in rs if r.get("rank_" + form) is not None]
            if not ok:
                continue
            d["top1_" + form] = [_f(np.mean([r["rank_" + form][l] == 0 for r in ok])) for l in range(nb)]
            d["mean_rank_" + form] = [_f(np.mean([r["rank_" + form][l] for r in ok])) for l in range(nb)]
            d["mean_p_" + form] = [_g(np.mean([r["p_" + form][l] or 0.0 for r in ok])) for l in range(nb)]
        d["found"] = boot(rs, lambda r: float(r["found"]))
        d["found_m2"] = boot(rs, lambda r: float(r["found_m2"]))
        d["converted"] = boot(rs, lambda r: None if r.get("converted") is None else float(r["converted"]))
        fr = [r["found_rel"] for r in rs if r.get("found_rel") is not None]
        d["mean_found_rel"] = _f(np.mean(fr)) if fr else None
        out[lang] = d
    return out


# ===================================================================================== M2 Read / Find / Say
def pair_source(items: List[dict], src_items: List[dict]) -> List[Optional[dict]]:
    """Patch source per item: same fact, world and template index; else the same fact and world (lowest template)."""
    by3, by2 = {}, {}
    for s in src_items:
        by3.setdefault((_fid(s), s.get("world"), s.get("template")), s)
        k2 = (_fid(s), s.get("world"))
        if k2 not in by2 or (s.get("template") or 0) < (by2[k2].get("template") or 0):
            by2[k2] = s
    return [by3.get((_fid(it), it.get("world"), it.get("template"))) or by2.get((_fid(it), it.get("world")))
            for it in items]


def entity_positions(tok, prompt: Sequence[int], entity: Optional[str]) -> Optional[List[int]]:
    """Token indices of the LAST occurrence of `entity` in the decoded prompt (None if absent or not reproducible)."""
    if not entity:
        return None
    text = tok.decode(list(prompt), skip_special_tokens=False, clean_up_tokenization_spaces=False)
    e0 = text.rfind(entity)
    if e0 < 0:
        return None
    try:
        return span_tokens(tok, text, list(prompt), e0, e0 + len(entity))
    except (AssertionError, ValueError):
        return None


def ent_pos(S, it) -> Optional[List[int]]:
    if it.get("ent_pos"):
        return list(it["ent_pos"])
    return entity_positions(S["tok"], it["prompt"], _ent_surface(it))


def read_plan(S, items: List[dict], src: List[Optional[dict]]) -> Tuple[List[dict], List[dict]]:
    """Read-rescue plan: the entity token ids must be identical in the item and its source (checked; mismatches are
    listed and skipped)."""
    plan, bad = [], []
    for it, s in zip(items, src):
        p = {"ok": False}
        if s is None:
            p["why"] = "no source item"
        else:
            a, b = ent_pos(S, it), ent_pos(S, s)
            if a is None or b is None:
                p["why"] = "entity not located"
                bad.append({**_meta(it), "why": p["why"]})
            else:
                ia, ib = [it["prompt"][j] for j in a], [s["prompt"][j] for j in b]
                if ia != ib:
                    p["why"] = "entity token ids differ"
                    bad.append({**_meta(it), "why": p["why"], "ids": ia, "src_ids": ib})
                else:
                    p.update(ok=True, pos=a, src_pos=b)
        plan.append(p)
    return plan, bad


def _pad(pos: List[int], P: int) -> List[int]:
    return list(pos) + [pos[-1]] * (P - len(pos))


def read_edits(S, model, src_prompts: List[List[int]], src_pos: List[List[int]], tgt_pos: List[List[int]],
               upto: int) -> List[Edit]:
    """Replace the entity-token states of blocks 0..upto by the source run's (position-aligned token by token)."""
    P = max(len(p) for p in tgt_pos)
    H = capture(model, src_prompts, S["pad"], [_pad(p, P) for p in src_pos], list(range(upto + 1)))
    tp = [_pad(p, P) for p in tgt_pos]
    return [Edit(l, H[:, l, j].contiguous(), [tp[r][j] for r in range(len(tp))], "set")
            for l in range(upto + 1) for j in range(P)]


def find_edits(S, model, src_prompts: List[List[int]], layer: int) -> List[Edit]:
    H = capture(model, src_prompts, S["pad"], [[-1]] * len(src_prompts), [layer])[:, 0, 0]
    return [Edit(layer, H, [-1] * len(src_prompts), "set")]


def vec_edits(items: List[dict], layer: int, vecs, scale: float = 1.0) -> List[Edit]:
    """Add scale * v (v = vecs[q_lang], else vecs["*"], or one tensor) to the INPUT of block `layer` (= output of
    block layer - 1) at the final position (Lu et al.'s resid_pre[layer]); layer >= 1."""
    if layer < 1:
        raise ValueError("resid_pre[0] (the embeddings) is not supported; use layer >= 1")
    V = torch.stack([(vecs if isinstance(vecs, torch.Tensor) else vecs.get(_qlang(it), vecs.get("*"))).float()
                     for it in items]) * scale
    return [Edit(layer - 1, V, [-1] * len(items), "add")]


def _patched(S, model, items: List[dict], ks: List[int], make_edits: Callable[[List[int]], List[Edit]],
             chunk: int, what: str) -> Dict[int, Tuple[bool, bool, bool]]:
    out = {}
    for c in _chunks(len(ks), chunk):
        kk = [ks[j] for j in c]
        sub = [items[k] for k in kk]
        r = score_items(S, model, sub, edits=make_edits(kk), what=what)
        for j, k in enumerate(kk):
            out[k] = (bool(r["ct"][j]), bool(r["ce"][j]), bool(r["top_en"][j]))
    return out


def m2_decompose(S, model, items: List[dict], src_items: List[dict], cfg: Dict, m1_rows: Optional[List[dict]] = None,
                 name: Optional[str] = None, chunk: int = 32) -> Dict:
    """M2 on ℓ items with their patch sources (EN questions; for ECLeKTic the source-language questions).
    cfg: find_layer (block whose final-position output is copied), say_layer (Lu resid_pre index), say_vecs
    ({lang|"*": (d,)}), say_scale (default 1), read_upto (default 50% depth).
    Per item: correct (F3), found (M1 window [50% depth, nb - 3]), read/find/say = the patch makes F3 right (wrong
    items) or flip_* = the patch makes a right item wrong; *_en = rescued into the English word (F4 becomes right
    while F3 stays wrong). cls (wrong items): found -> say; else read rescue -> read; else find rescue -> find; else
    unresolved; not found and Read untestable (entity ids differ / no source) -> read_untestable."""
    nb = n_blocks(model)
    upto = cfg.get("read_upto", depth_layer(nb, 0.5))
    src = pair_source(items, src_items)
    base = score_items(S, model, items, what="M2 base")
    if m1_rows is None:
        m1_rows = m1_conversion(S, model, items)["rows"]
    plan, bad = read_plan(S, items, src)
    ok = [k for k, p in enumerate(plan) if p["ok"]]
    rd = _patched(S, model, items, ok, lambda kk: read_edits(
        S, model, [src[k]["prompt"] for k in kk], [plan[k]["src_pos"] for k in kk], [plan[k]["pos"] for k in kk], upto),
        chunk, "M2 read")
    hs = [k for k, s in enumerate(src) if s is not None]
    fd = _patched(S, model, items, hs, lambda kk: find_edits(S, model, [src[k]["prompt"] for k in kk],
                                                              cfg["find_layer"]), chunk * 4, "M2 find")
    allk = list(range(len(items)))
    sy = _patched(S, model, items, allk, lambda kk: vec_edits([items[k] for k in kk], cfg["say_layer"],
                                                              cfg["say_vecs"], cfg.get("say_scale", 1.0)),
                  chunk * 4, "M2 say")
    rows = []
    for k, it in enumerate(items):
        c, ce = bool(base["ct"][k]), bool(base["ce"][k])
        r = _meta(it)
        r.update(correct=c, correct_en=ce, found=bool(m1_rows[k]["found_m2"]), read_testable=k in rd,
                 lp_gold_l=_f(base["lpt"][k]), lp_gold_en=_f(base["lpe"][k]))
        for nm, res in (("read", rd), ("find", fd), ("say", sy)):
            if k not in res:
                r[nm] = r[nm + "_en"] = r["flip_" + nm] = None
                continue
            pt, pe, _ = res[k]
            if c:
                r[nm] = r[nm + "_en"] = None
                r["flip_" + nm] = not pt
            else:
                r[nm] = pt
                r[nm + "_en"] = (not pt) and pe and not ce
                r["flip_" + nm] = None
        if c:
            r["cls"] = None
        elif r["found"]:
            r["cls"] = "say"
        elif not r["read_testable"]:
            r["cls"] = "read_untestable"
        elif r["read"]:
            r["cls"] = "read"
        elif r["find"]:
            r["cls"] = "find"
        else:
            r["cls"] = "unresolved"
        rows.append(r)
    _dump(S, name, rows)
    return {"rows": rows, "read_skipped": bad, "summary": m2_summary(rows), "cfg": {
        "find_layer": cfg["find_layer"], "say_layer": cfg["say_layer"], "say_scale": cfg.get("say_scale", 1.0),
        "read_upto": upto, "nb": nb}}


def m2_summary(rows: List[dict], by: str = "q_lang") -> Dict:
    """Shares of the M2 classes among F3-wrong items, each rescue rate on its own, the flip sanity check (<= 5%)."""
    groups = defaultdict(list)
    for r in rows:
        groups[r.get(by)].append(r)
    groups["all"] = list(rows)
    out = {}
    for g, rs in groups.items():
        wrong = [r for r in rs if not r["correct"]]
        corr = [r for r in rs if r["correct"]]
        d = {"n": len(rs), "n_wrong": len(wrong), "n_correct": len(corr)}
        for c in M2_CLASSES:
            d["share_" + c] = boot(wrong, lambda r, c=c: float(r["cls"] == c))
        testable = [r for r in wrong if r["cls"] != "read_untestable"]
        for c in ("say", "read", "find", "unresolved"):
            d["share_" + c + "_testable"] = boot(testable, lambda r, c=c: float(r["cls"] == c))
        flips = {}
        for x in ("read", "find", "say"):
            d["rescue_" + x] = boot(wrong, lambda r, x=x: None if r[x] is None else float(r[x]))
            d["rescue_" + x + "_en"] = boot(wrong, lambda r, x=x: None if r[x + "_en"] is None else float(r[x + "_en"]))
            d["flip_" + x] = boot(corr, lambda r, x=x: None if r["flip_" + x] is None else float(r["flip_" + x]))
            flips[x] = d["flip_" + x]["est"]
        d["sanity_flips_le_5pct"] = all(v is None or v <= 0.05 for v in flips.values())
        out[str(g)] = d
    return out


def choose_find_layer(S, model, dev_items: List[dict], dev_src: List[dict], lo: float = 0.4, hi: float = 0.6) -> Dict:
    """Find-rescue layer: the block in [40%, 60%] depth with the highest rescue rate of F3-wrong dev items (T1, ru)."""
    nb = n_blocks(model)
    src = pair_source(dev_items, dev_src)
    base = score_items(S, model, dev_items, what="find layer")
    wrong = [k for k in range(len(dev_items)) if not base["ct"][k] and src[k] is not None]
    grid = []
    for m in layer_span(nb, lo, hi):
        res = _patched(S, model, dev_items, wrong, lambda kk, m=m: find_edits(S, model, [src[k]["prompt"] for k in kk], m),
                       128, "find layer")
        grid.append({"layer": m, "rescue": _f(np.mean([res[k][0] for k in wrong])) if wrong else None})
    best = max(grid, key=lambda g: (g["rescue"] or -1.0, -g["layer"]))
    return {"layer": best["layer"], "grid": grid, "n_wrong": len(wrong)}


# ===================================================================================== Lu et al. (M3, G6, Say rescue)
LU_TRANSLATION = "Translate a word from English to {lang}. Word: '{word}'. Translated: '"   # PNT code wording


def lang_name(code: str) -> str:
    """Lower-case English language name for Lu's translation prompt (their code writes e.g. 'japanese')."""
    if code == "zh-Hant":
        return "traditional chinese"
    try:
        from xl.study.langs import NAME
        nm = NAME.get(code, code)
    except Exception:
        nm = {"en": "English", "de": "German", "fr": "French", "es": "Spanish", "ru": "Russian", "hi": "Hindi",
              "zh": "Chinese", "ja": "Japanese", "ko": "Korean", "tr": "Turkish"}.get(code, code)
    return nm.split(" (")[0].lower()


def wrap_user(S, text: str) -> List[int]:
    """Prompt ids of a single user turn in the session's wrapper (battery.build_prompt without an instruction)."""
    if callable(S.get("wrap_user")):
        return list(S["wrap_user"](text))
    try:
        from xl.study.battery import build_prompt
        return list(build_prompt(S, text))
    except ImportError:
        tok, w = S["tok"], S.get("wrapper", "eval")
        if w == "plain":
            return list(tok(f"Question: {text}\nAnswer:")["input_ids"])
        msgs = ([{"role": "system", "content": EVAL_SYSTEM}] if w == "eval" else []) + [{"role": "user", "content": text}]
        return list(tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                        add_special_tokens=False)["input_ids"])


_SENT = "\u2063SENT\u2063"


def user_text(S, it: dict) -> str:
    """The user-turn text of a chat item (it["user"] if given; else cut from the decoded prompt around the wrapper)."""
    if it.get("user"):
        return it["user"]
    tok = S["tok"]
    ref = tok.decode(wrap_user(S, _SENT), skip_special_tokens=False, clean_up_tokenization_spaces=False)
    pre, suf = ref.split(_SENT)
    text = tok.decode(list(it["prompt"]), skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if not (text.startswith(pre) and text.endswith(suf)):
        raise ValueError("cannot cut the user turn out of the prompt (pass item['user'])")
    return text[len(pre):len(text) - len(suf)]


def label_text(S, it: dict, which: str = "l") -> Optional[str]:
    """Gold label text in the target (l) or EN form."""
    g = it["gold"]
    lab = it.get("lab_l" if which == "l" else "lab_en")
    if lab and g in lab:
        return lab[g]
    if which == "en":
        return _en_label(S, it, g)
    v = view(S, it)
    if v.g_l is None:
        return None
    return S["tok"].decode(v.cands[v.idx_l[v.g_l]], skip_special_tokens=True).strip()


def icl_prompt(S, demos: List[dict], query: dict) -> List[int]:
    """Lu's 5-shot ICL prompt in our wrapper: chat = one user/assistant turn per demonstration then the query turn;
    plain = '<prompt text> <answer>\\n\\n' per demonstration then the query prompt text."""
    tok, w = S["tok"], S.get("wrapper", "eval")
    if w == "plain":
        def txt(it):
            return tok.decode(list(it["prompt"]), skip_special_tokens=True, clean_up_tokenization_spaces=False)
        text = "".join(f"{txt(d)} {label_text(S, d)}\n\n" for d in demos) + txt(query)
        return list(tok(text)["input_ids"])
    msgs = [{"role": "system", "content": EVAL_SYSTEM}] if w == "eval" else []
    for d in demos:
        msgs += [{"role": "user", "content": user_text(S, d)}, {"role": "assistant", "content": label_text(S, d)}]
    msgs.append({"role": "user", "content": user_text(S, query)})
    return list(tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True),
                    add_special_tokens=False)["input_ids"])


def _mean_states(S, model, prompts: List[List[int]], blocks: List[int], edits_fn=None, chunk: int = 256) -> torch.Tensor:
    acc, n = None, 0
    for idx in _chunks(len(prompts), chunk):
        check_time(S, 2.0, "mean states")
        sub = [prompts[k] for k in idx]
        ed = edits_fn([{"prompt": p} for p in sub]) if edits_fn else ()
        st = run(model, sub, S["pad"], edits=ed, grab=blocks)["states"].sum(0)
        acc = st if acc is None else acc + st
        n += len(sub)
    return acc / max(n, 1)


def lu_translation_vectors(S, model, recall_items: List[dict], layers_: Optional[Sequence[int]] = None,
                           per_lang: bool = False, recall: Optional[Dict] = None) -> Dict:
    """Δ(L) = mean_T resid_pre[L] - mean_C resid_pre[L] at the final position (Lu Eq. 1). C = the fact-recall prompts
    (all languages incl. EN); T = translation prompts of each non-EN item's gold EN label into its language (PNT code
    wording, wrapped like a user turn). Pooled over languages ("*"); per_lang adds one vector per language. recall
    (a selected recall vector {layer, scale, vec}) is applied while computing mean_C (combined condition)."""
    nb = n_blocks(model)
    Ls = list(layers_) if layers_ is not None else [L for L in layer_span(nb, 0.70, 1.0) if 1 <= L <= nb - 1]
    blocks = [L - 1 for L in Ls]
    efn = (lambda its: vec_edits(its, recall["layer"], recall["vec"], recall["scale"])) if recall else None
    C = {lang: [it["prompt"] for it in recall_items if _qlang(it) == lang] for lang in {_qlang(it) for it in recall_items}}
    T = defaultdict(list)
    seen = set()
    for it in recall_items:
        lang = _qlang(it)
        if lang == "en":
            continue
        w = label_text(S, it, "en")
        if (w, lang) in seen:
            continue
        seen.add((w, lang))
        T[lang].append(wrap_user(S, LU_TRANSLATION.format(lang=lang_name(lang), word=w)))
    allC = [p for v in C.values() for p in v]
    allT = [p for v in T.values() for p in v]
    vec = {"*": _mean_states(S, model, allT, blocks) - _mean_states(S, model, allC, blocks, efn)}
    if per_lang:
        for lang in T:
            vec[lang] = _mean_states(S, model, T[lang], blocks) - _mean_states(S, model, C[lang], blocks, efn)
    return {"layers": Ls, "vec": vec, "n_C": len(allC), "n_T": len(allT)}


def lu_recall_vectors(S, model, items: List[dict], layers_: Optional[Sequence[int]] = None, n_shot: int = 5,
                      seed: int = 0) -> Dict:
    """r(L) = mean over train items of the block-L output (resid_post[L]) at the final position of a 5-shot ICL prompt
    (demonstrations: other facts of the same relation and question language, train items only, seeded)."""
    nb = n_blocks(model)
    Ls = list(layers_) if layers_ is not None else list(range(1, max(1, depth_layer(nb, 5 / 28)) + 1))
    grp = defaultdict(list)
    for it in items:
        grp[(it.get("relation"), _qlang(it))].append(it)
    rng = random.Random(seed)
    prompts = []
    for key in sorted(grp, key=str):
        g = grp[key]
        for it in g:
            pool = [d for d in g if _fid(d) != _fid(it)]
            if not pool:
                continue
            demos = rng.sample(pool, min(n_shot, len(pool)))
            prompts.append(icl_prompt(S, demos, it))
    m = _mean_states(S, model, prompts, Ls)
    return {"layers": Ls, "vec": m, "n": len(prompts)}


def lu_match(pred: str, answer: str) -> bool:
    """Lu's agnostic-correct match: difflib ratio >= 0.6 (no spaCy lemmatisation here) or substring either way."""
    p, a = pred.strip().lower(), answer.strip().lower()
    if not p or not a:
        return False
    return difflib.SequenceMatcher(None, p, a).ratio() >= 0.6 or p in a or a in p


def lu_agnostic(S, model, items: List[dict], blocks: Sequence[int], edits: Sequence[Edit] = (),
                chunk: int = 128) -> np.ndarray:
    """(n, len(blocks)) bool: the logit-lens top-1 token at the final position after block b matches the gold EN label."""
    tok = S["tok"]
    blocks = list(blocks)
    wb = _head_fp32(body_head(model)[1])
    out = np.zeros((len(items), len(blocks)), bool)
    for idx in _chunks(len(items), chunk):
        check_time(S, 2.0, "Lu agnostic")
        sub = [items[k] for k in idx]
        H = run(model, [it["prompt"] for it in sub], S["pad"], edits=_slice_edits(edits, idx), grab=blocks)["states"]
        top = torch.empty(len(sub) * len(blocks), dtype=torch.long)

        def fn(lps, sl):
            top[sl] = lps.argmax(-1).cpu()
        lens(model, H.reshape(-1, H.shape[-1]), fn, wb=wb)
        top = top.view(len(sub), len(blocks))
        for r, it in enumerate(sub):
            ans = label_text(S, it, "en") or ""
            for j in range(len(blocks)):
                out[idx[r], j] = lu_match(tok.decode([int(top[r, j])]), ans)
    return out


def lu_split(S, model, items: List[dict], layer: Optional[int] = None, dev_items: Optional[List[dict]] = None,
             sweep: Tuple[float, float] = (0.70, 1.0), name: Optional[str] = None) -> Dict:
    """Lu's error split: final (F3) correct x agnostic correct (top-1 logit-lens token matches the EN answer) at the
    analysis block. layer None: the block in the sweep (≈ 0.7N..N-1, their 20-27 of 28) with the highest agnostic rate
    on F3-correct dev items (on `items` themselves when no dev set is given; flagged)."""
    nb = n_blocks(model)
    sw = [l for l in layer_span(nb, *sweep) if l <= nb - 1]
    chosen_on = "given"
    if layer is None:
        di = dev_items if dev_items else items
        chosen_on = "dev" if dev_items else "test (no dev set given)"
        b = score_items(S, model, di, what="Lu split dev")
        ag = lu_agnostic(S, model, di, sw)
        corr = b["ct"]
        rate = [float(ag[corr, j].mean()) if corr.any() else 0.0 for j in range(len(sw))]
        layer = sw[int(np.argmax(rate))]
    base = score_items(S, model, items, what="Lu split")
    ag = lu_agnostic(S, model, items, sw)
    j = sw.index(layer) if layer in sw else None
    if j is None:
        ag2 = lu_agnostic(S, model, items, [layer])[:, 0]
    else:
        ag2 = ag[:, j]
    rows = []
    for k, it in enumerate(items):
        r = _meta(it)
        r.update(correct=bool(base["ct"][k]), agnostic=bool(ag2[k]),
                 agnostic_sweep={str(l): bool(ag[k, i]) for i, l in enumerate(sw)})
        rows.append(r)
    _dump(S, name, rows)
    out = {"layer": layer, "chosen_on": chosen_on, "sweep": sw, "by_lang": {}}
    groups = defaultdict(list)
    for r in rows:
        groups[r["q_lang"]].append(r)
    groups["all"] = rows
    for g, rs in groups.items():
        wrong = [r for r in rs if not r["correct"]]
        out["by_lang"][g] = {
            "n": len(rs), "n_wrong": len(wrong),
            "found_mistranslated": boot(wrong, lambda r: float(r["agnostic"])),
            "cells": {"final_correct_agnostic_correct": sum(r["correct"] and r["agnostic"] for r in rs),
                      "final_correct_agnostic_wrong": sum(r["correct"] and not r["agnostic"] for r in rs),
                      "final_wrong_agnostic_correct": sum((not r["correct"]) and r["agnostic"] for r in rs),
                      "final_wrong_agnostic_wrong": sum((not r["correct"]) and not r["agnostic"] for r in rs)},
            "found_mistranslated_by_layer": {str(l): _f(np.mean([r["agnostic_sweep"][str(l)] for r in wrong]))
                                             if wrong else None for l in sw}}
    return out


def _acc(S, model, items, edits=()) -> float:
    return float(score_items(S, model, items, edits=edits, what="select")["ct"].mean()) if items else NAN


def lu_select_recall(S, model, dev_items: List[dict], rv: Dict, analysis_layer: int,
                     scales: Sequence[float] = (1, 2, 3, 4, 5), criterion: str = "agnostic") -> Dict:
    """(layer, scale) of the recall vector by Lu's rule: the highest dev rate of intermediate-English correctness
    (agnostic at the analysis block); criterion="final" uses F3 accuracy instead."""
    def crit(ed):
        if criterion == "final":
            return _acc(S, model, dev_items, ed)
        return float(lu_agnostic(S, model, dev_items, [analysis_layer], ed)[:, 0].mean())
    grid = [{"layer": None, "scale": 0, "value": _f(crit(()))}]
    for j, L in enumerate(rv["layers"]):
        for sc in scales:
            grid.append({"layer": L, "scale": sc, "value": _f(crit(vec_edits(dev_items, L, rv["vec"][j], sc)))})
    best = max(grid[1:], key=lambda g: g["value"] if g["value"] is not None else -1)
    return {"layer": best["layer"], "scale": best["scale"], "vec": rv["vec"][rv["layers"].index(best["layer"])],
            "grid": grid, "criterion": criterion}


def lu_select_translation(S, model, dev_items: List[dict], tv: Dict, scales: Sequence[float] = (1.0, 2.0),
                          key: str = "*", extra: Sequence[Edit] = ()) -> Dict:
    """Translation-vector block and scale with the largest dev F3 accuracy (Lu: 'largest improvement')."""
    grid = [{"layer": None, "scale": 0, "value": _f(_acc(S, model, dev_items, extra))}]
    for j, L in enumerate(tv["layers"]):
        vecs = {k: v[j] for k, v in tv["vec"].items()}
        for sc in scales:
            ed = list(extra) + vec_edits(dev_items, L, vecs if key == "lang" else vecs["*"], sc)
            grid.append({"layer": L, "scale": sc, "value": _f(_acc(S, model, dev_items, ed))})
    best = max(grid[1:], key=lambda g: g["value"] if g["value"] is not None else -1)
    j = tv["layers"].index(best["layer"])
    vec = {k: v[j] for k, v in tv["vec"].items()} if key == "lang" else tv["vec"]["*"][j]
    return {"layer": best["layer"], "scale": best["scale"], "vec": vec, "grid": grid}


def lu_edits(items: List[dict], recall: Optional[Dict] = None, translation: Optional[Dict] = None) -> List[Edit]:
    ed = []
    if recall:
        ed += vec_edits(items, recall["layer"], recall["vec"], recall["scale"])
    if translation:
        ed += vec_edits(items, translation["layer"], translation["vec"], translation["scale"])
    return ed


def lu_select(S, model, train_items: List[dict], dev_items: List[dict], analysis_layer: Optional[int] = None,
              recall_scales=(1, 2, 3, 4, 5), translation_scales=(1.0, 2.0)) -> Dict:
    """Build and select Lu's two vectors on one model: recall (train ICL prompts; dev intermediate-English rule),
    translation alone (dev F3), and the combined condition (Δ recomputed with the selected recall vector active, then
    block and scale of Δ re-selected on dev F3; recall kept at its own selection)."""
    nb = n_blocks(model)
    if analysis_layer is None:
        analysis_layer = lu_split(S, model, dev_items, dev_items=dev_items)["layer"]
    rv = lu_recall_vectors(S, model, train_items)
    rsel = lu_select_recall(S, model, dev_items, rv, analysis_layer, recall_scales)
    tv = lu_translation_vectors(S, model, train_items)
    tsel = lu_select_translation(S, model, dev_items, tv, translation_scales)
    tv2 = lu_translation_vectors(S, model, train_items, layers_=tv["layers"], recall=rsel)
    rec = vec_edits(dev_items, rsel["layer"], rsel["vec"], rsel["scale"])
    csel = lu_select_translation(S, model, dev_items, tv2, translation_scales, extra=rec)
    norms = {"recall_rel_norm": _f(float(rsel["scale"] * rsel["vec"].norm()))}
    _log(S, f"Lu: analysis block {analysis_layer}, recall L={rsel['layer']} x{rsel['scale']}, translation "
            f"L={tsel['layer']} x{tsel['scale']}, combined L={csel['layer']} x{csel['scale']} (nb={nb})")
    return {"analysis_layer": analysis_layer, "recall": rsel, "translation": tsel, "combined_translation": csel,
            "info": {"n_recall_prompts": rv["n"], "n_C": tv["n_C"], "n_T": tv["n_T"], **norms}}


def _cfg_json(sel: Dict) -> Dict:
    return {k: _clean(v) for k, v in sel.items() if k not in ("vec",)}


def m3_lu_interventions(S, model, sets: Dict[str, List[dict]], sel: Dict, name: Optional[str] = None) -> Dict:
    """Lu's interventions as tests: F3 accuracy per set (taught T1/T6/T7, native) and language with no intervention,
    + recall, + translation, + both; gains = paired per-item differences with entity-clustered CIs. H2(M3): the gain
    on each taught set minus the gain on the native set (independent cluster sets)."""
    conds = {"recall": lambda its: lu_edits(its, recall=sel["recall"]),
             "translation": lambda its: lu_edits(its, translation=sel["translation"]),
             "both": lambda its: lu_edits(its, recall=sel["recall"], translation=sel["combined_translation"])}
    out = {"cfg": {k: _cfg_json(sel[k]) for k in ("recall", "translation", "combined_translation")}, "sets": {}}
    rows_all = {}
    for sname, items in sets.items():
        base = score_items(S, model, items, what=f"M3 {sname}")
        rows = [dict(_meta(it), set=sname, base=float(base["ct"][k])) for k, it in enumerate(items)]
        for cname, fn in conds.items():
            r = score_items(S, model, items, edits=fn(items), what=f"M3 {sname} {cname}")
            for k in range(len(items)):
                rows[k][cname] = float(r["ct"][k])
                rows[k]["gain_" + cname] = float(r["ct"][k]) - rows[k]["base"]
        rows_all[sname] = rows
        by = defaultdict(list)
        for r in rows:
            by[r["q_lang"]].append(r)
        by["all"] = rows
        out["sets"][sname] = {g: {**{c: boot(rs, c) for c in ("base",) + tuple(conds)},
                                  **{"gain_" + c: boot(rs, "gain_" + c) for c in conds}} for g, rs in by.items()}
        _dump(S, f"{name}_{sname}" if name else None, rows)
    if "native" in rows_all:
        from xl.study import metrics as SM
        out["h2_m3"] = {}
        for sname, rows in rows_all.items():
            if sname == "native":
                continue
            out["h2_m3"][sname] = {c: _clean(SM.boot_two_sample(entity_table(rows, "gain_" + c),
                                                                 entity_table(rows_all["native"], "gain_" + c)))
                                   for c in conds}
    return out


def g6_lu_reference(S, model, train_items: List[dict], dev_items: List[dict], test_items: List[dict],
                    name: Optional[str] = None) -> Dict:
    """G6: Lu et al.'s healthy reference on native facts (main languages): their error split and their two
    interventions, selected on dev."""
    sel = lu_select(S, model, train_items, dev_items)
    split = lu_split(S, model, test_items, layer=sel["analysis_layer"], name=f"{name}_split" if name else None)
    m3 = m3_lu_interventions(S, model, {"native": test_items}, sel, name=name)
    return {"split": split, "interventions": m3, "info": sel["info"], "analysis_layer": sel["analysis_layer"]}


def choose_say(S, model, dev_items: List[dict], tv: Dict, scales: Sequence[float] = (1.0,)) -> Dict:
    """M2's Say rescue: Lu's translation vector, block (0.7N..N-1) and scale chosen by dev F3 accuracy."""
    sel = lu_select_translation(S, model, dev_items, tv, scales)
    vec = sel["vec"]
    return {"say_layer": sel["layer"], "say_scale": sel["scale"],
            "say_vecs": vec if isinstance(vec, dict) else {"*": vec}, "grid": sel["grid"]}


# ===================================================================================== M4 geometry of the new fact
def _centre(X: torch.Tensor) -> torch.Tensor:
    return X - X.mean(0, keepdim=True)


def load_centroids(obj) -> Dict:
    """G5e native concept centroids: {"layers": [blocks], "relations": {rel: {"values": [EN labels], "C": (nL, nV, d),
    optional "mu": (nL, d) the relation mean}}} (dict, or a torch.load / np.load path to one)."""
    if isinstance(obj, str):
        obj = torch.load(obj, map_location="cpu", weights_only=False) if obj.endswith((".pt", ".pth")) else \
            dict(np.load(obj, allow_pickle=True))
    rels = obj.get("relations", obj)
    L = list(obj.get("layers", []))
    out = {}
    for rel, d in rels.items():
        if not isinstance(d, dict) or "C" not in d:
            continue
        C = torch.as_tensor(np.asarray(d["C"]), dtype=torch.float32)
        out[rel] = {"values": list(d["values"]), "C": C, "layers": list(d.get("layers", L)),
                    "mu": None if d.get("mu") is None else torch.as_tensor(np.asarray(d["mu"]), dtype=torch.float32)}
    return out


def _probe_fit(Xtr, ytr, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    if len(set(ytr)) < 2:
        return None
    sc = StandardScaler().fit(Xtr)
    return sc, LogisticRegression(max_iter=2000, random_state=seed).fit(sc.transform(Xtr), ytr)


def _probe_acc(fit, Xte, yte, pools, per_item: bool = False):
    """Accuracy with the prediction restricted to each item's pool (values the probe never saw cannot be predicted).
    per_item: the list of per-item hits (0/1) instead of their mean (for entity-clustered CIs)."""
    if fit is None or len(Xte) == 0:
        return None
    sc, clf = fit
    P = clf.predict_log_proba(sc.transform(Xte))
    cls = {c: i for i, c in enumerate(clf.classes_)}
    hit = []
    for r, (y, pool) in enumerate(zip(yte, pools)):
        cand = [c for c in pool if c in cls]
        if not cand:
            hit.append(0.0)
            continue
        pred = max(cand, key=lambda c: P[r, cls[c]])
        hit.append(float(pred == y))
    return hit if per_item else float(np.mean(hit))


def _pca2(X: torch.Tensor) -> Tuple[torch.Tensor, List[Optional[float]]]:
    """2-D PCA of the rows of X (centred here): coordinates (n, 2) with a deterministic sign (the largest-|loading|
    coordinate of each component is positive) and the explained-variance shares of the two components."""
    X = _centre(X.float())
    U, Sv, Vh = torch.linalg.svd(X, full_matrices=False)
    sgn = torch.sign(Vh[:2].gather(1, Vh[:2].abs().argmax(1, keepdim=True)))[:, 0]
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    coords = U[:, :2] * Sv[:2] * sgn
    ev = (Sv ** 2) / (Sv ** 2).sum()
    return coords, [_f(ev[0]), _f(ev[1]) if len(ev) > 1 else None]


def m4_geometry(S, model, items_en: List[dict], items_l: List[dict], *, centroids=None,
                bridge_layer: Optional[int] = None, probe_layers: Optional[Sequence[int]] = None,
                item_y: Optional[Dict] = None, arm: str = "", n_pca: int = 3000, seed: int = SEED,
                name: Optional[str] = None, states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                pca_layers: Optional[Sequence[int]] = None, probe_ci: bool = False) -> Dict:
    """M4 on one model: meaning-vs-language index (cos(same fact EN vs ℓ) - mean cos(different facts in ℓ)), concept
    alignment vs G5e centroids, the cross-lingual probe (train EN states of half the entities, test ℓ states of the
    other half, with a Hewitt-Liang control task), PCA panels at 25% depth / bridge peak / 90% depth, and the per-item
    scatter (x = cross-lingual similarity at the bridge peak, y = item_y[(fact_id, q_lang)] e.g. effect share).
    States are mean-centred per block over all evaluated states before every cosine (G convention).
    D4 extensions (defaults keep the M4 behaviour): states = (H of items_en, H of items_l) from final_states (no
    forward pass here); pca_layers = the PCA blocks (None: 25% / bridge / 90%; () skips the panels); probe_ci = an
    entity-clustered CI per language and block for the probe accuracy, and per-item probe rows dumped as
    <name>_probe. items_en is the probe's training language (for T3 pass the RU items: its training language)."""
    nb = n_blocks(model)
    bridge_layer = depth_layer(nb, 0.5) if bridge_layer is None else bridge_layer
    src = pair_source(items_l, items_en)
    if states is not None:
        Hen, Hl = states
        if len(Hen) != len(items_en) or len(Hl) != len(items_l):
            raise ValueError(f"states do not match the items ({len(Hen)}/{len(items_en)}, {len(Hl)}/{len(items_l)})")
    else:
        Hen = final_states(S, model, items_en)
        Hl = final_states(S, model, items_l)
    en_index = {id(s): i for i, s in enumerate(items_en)}
    pair = [en_index[id(s)] if s is not None else None for s in src]
    langs = sorted({_qlang(it) for it in items_l})
    out = {"arm": arm, "bridge_layer": bridge_layer, "nb": nb}
    mvl_rows = []
    xs = {}
    # ------------------------------------------------------------- meaning vs language
    for l in range(nb):
        mu = torch.cat([Hen[:, l].float(), Hl[:, l].float()]).mean(0)
        Zen = F.normalize(Hen[:, l].float() - mu, dim=-1)
        Zl = F.normalize(Hl[:, l].float() - mu, dim=-1)
        for lang in langs:
            ks = [k for k, it in enumerate(items_l) if _qlang(it) == lang]
            if not ks:
                continue
            Z = Zl[ks]
            G = Z @ Z.T
            fids = [_fid(items_l[k]) for k in ks]
            same = torch.tensor([[a == b for b in fids] for a in fids])
            G = G.masked_fill(same, NAN)
            diff = torch.nanmean(G, 1)
            for j, k in enumerate(ks):
                if pair[k] is None:
                    continue
                cs = float(Zl[k] @ Zen[pair[k]])
                if l == bridge_layer:
                    xs[k] = cs
                mvl_rows.append({**_meta(items_l[k]), "layer": l, "same": cs, "diff": float(diff[j]),
                                 "index": cs - float(diff[j])})
    out["mvl"] = {lang: [boot([r for r in mvl_rows if r["q_lang"] == lang and r["layer"] == l], "index")
                         for l in range(nb)] for lang in langs}
    # ------------------------------------------------------------- concept alignment (G5e)
    if centroids is not None:
        cen = load_centroids(centroids)
        crow = []
        for H, its in ((Hen, items_en), (Hl, items_l)):
            for rel in sorted({it.get("relation") for it in its}, key=str):
                if rel not in cen:
                    continue
                c = cen[rel]
                ks = [k for k, it in enumerate(its) if it.get("relation") == rel]
                vi = {v: i for i, v in enumerate(c["values"])}
                for j, l in enumerate(c["layers"]):
                    if l >= nb:
                        continue
                    X = H[ks, l].float()
                    mu = c["mu"][j] if c["mu"] is not None else X.mean(0)
                    Cc = F.normalize(c["C"][j] - (c["mu"][j] if c["mu"] is not None else 0), dim=-1)
                    sim = F.normalize(X - mu, dim=-1) @ Cc.T
                    am = sim.argmax(1)
                    for r, k in enumerate(ks):
                        g = vi.get(its[k]["gold"])
                        if g is None:
                            continue
                        crow.append({**_meta(its[k]), "layer": l, "hit": float(int(am[r]) == g)})
        out["concept"] = {lang: {str(l): boot([r for r in crow if r["q_lang"] == lang and r["layer"] == l], "hit")
                                 for l in sorted({r["layer"] for r in crow})} for lang in ["en"] + langs}
        out["concept_bridge"] = {lang: boot([r for r in crow if r["q_lang"] == lang and r["layer"] == bridge_layer],
                                            "hit") for lang in ["en"] + langs}
        out["concept_rows_bridge"] = [{k: r[k] for k in ("fact_id", "entity", "q_lang", "layer", "hit")}
                                      for r in crow if r["layer"] == bridge_layer]
        _dump(S, f"{name}_concept" if name else None, crow)
    # ------------------------------------------------------------- cross-lingual probe with control task
    ents = sorted({_ent(it) for it in items_en})
    random.Random(seed).shuffle(ents)
    tr_e = set(ents[:len(ents) // 2])
    tr = [k for k, it in enumerate(items_en) if _ent(it) in tr_e]
    te_en = [k for k, it in enumerate(items_en) if _ent(it) not in tr_e]

    def ctrl(it):
        pool = view(S, it).sem_l
        return random.Random(f"{seed}:{_fid(it)}").choice(sorted(pool))
    probe, prows = {}, []
    for l in (list(probe_layers) if probe_layers is not None else range(nb)):
        check_time(S, 2.0, "M4 probe")
        Xtr = Hen[tr, l].float().numpy()
        real = _probe_fit(Xtr, [items_en[k]["gold"] for k in tr], seed)
        control = _probe_fit(Xtr, [ctrl(items_en[k]) for k in tr], seed)
        res = {"en_test": _f(_probe_acc(real, Hen[te_en, l].float().numpy(), [items_en[k]["gold"] for k in te_en],
                                        [view(S, items_en[k]).sem_l for k in te_en]))}
        for lang in langs:
            ks = [k for k, it in enumerate(items_l) if _qlang(it) == lang and _ent(it) not in tr_e]
            Xte = Hl[ks, l].float().numpy()
            pools = [view(S, items_l[k]).sem_l for k in ks]
            a = _probe_acc(real, Xte, [items_l[k]["gold"] for k in ks], pools, per_item=probe_ci)
            c = _probe_acc(control, Xte, [ctrl(items_l[k]) for k in ks], pools, per_item=probe_ci)
            if probe_ci:
                ha, hc = a, c
                a = float(np.mean(ha)) if ha else None
                c = float(np.mean(hc)) if hc else None
                rr = [{**_meta(items_l[k]), "layer": l, "hit": ha[j] if ha else None, "ctrl": hc[j] if hc else None}
                      for j, k in enumerate(ks)]
                prows += rr
            res[lang] = {"acc": _f(a), "control": _f(c), "selectivity": _f(a - c) if a is not None and c is not None
                         else None, "n": len(ks)}
            if probe_ci:
                res[lang]["ci"] = boot(rr, "hit")
        probe[str(l)] = res
    out["probe"] = probe
    if probe_ci:
        _dump(S, f"{name}_probe" if name else None, prows)
    # ------------------------------------------------------------- PCA panels
    pl = [depth_layer(nb, 0.25), bridge_layer, depth_layer(nb, 0.9)] if pca_layers is None else list(pca_layers)
    if pl:
        allH = torch.cat([Hen, Hl])
        lab_lang = [_qlang(it) for it in items_en] + [_qlang(it) for it in items_l]
        lab_gold = [it["gold"] for it in items_en] + [it["gold"] for it in items_l]
        sel = list(range(len(allH)))
        if len(sel) > n_pca:
            sel = sorted(random.Random(seed).sample(sel, n_pca))
        pca, arrays = {}, {}
        for l in pl:
            coords, ev = _pca2(allH[sel, l])
            arrays[f"pca_{l}"] = coords
            pca[str(l)] = {"explained": ev,
                           "points": [[_f(coords[i, 0], 4), _f(coords[i, 1], 4)] for i in range(min(len(sel), 600))]}
        out["pca"] = {"layers": pl, "n": len(sel), "lang": [lab_lang[i] for i in sel[:600]],
                      "gold": [lab_gold[i] for i in sel[:600]], "panels": pca,
                      "path": _save(S, f"{name or 'm4'}_pca", sel=np.array(sel), **arrays)}
    # ------------------------------------------------------------- per-item scatter
    sc = []
    for k, x in xs.items():
        it = items_l[k]
        y = None
        if item_y is not None:
            y = item_y.get((_fid(it), _qlang(it)), item_y.get(_fid(it)))
        sc.append({"fact_id": _fid(it), "entity": _ent(it), "q_lang": _qlang(it), "x": _f(x), "y": _f(y), "arm": arm})
    out["scatter"] = sc
    _dump(S, f"{name}_mvl" if name else None, mvl_rows)
    return out


def h7_statistic(concept_rows_t7: List[dict], concept_rows_t1: List[dict], bridge_layer: int,
                 langs: Optional[Sequence[str]] = None) -> Dict:
    """H7: concept alignment at the bridge-peak layer, T7 - T1 (same entities; non-EN questions pooled)."""
    def tab(rows):
        return entity_table([r for r in rows if r["layer"] == bridge_layer and r["q_lang"] != "en" and
                             (langs is None or r["q_lang"] in langs)], "hit")
    return boot_stat({"t7": tab(concept_rows_t7), "t1": tab(concept_rows_t1)}, lambda m: m["t7"] - m["t1"], "h7")


# ===================================================================================== M5 causal tracing, knockout
def embedding_noise_std(S, model, entities: Iterable[str]) -> float:
    """Meng et al.'s sigma: std of all entries of the subject-token embeddings (subjects tokenised on their own)."""
    tok = S["tok"]
    E = body_head(model)[0].embed_tokens.weight
    ids = [tok(e, add_special_tokens=False)["input_ids"] for e in sorted(set(entities)) if e]
    X = torch.cat([E[torch.tensor(i, device=E.device)].float() for i in ids if i])
    return float(X.std())


@torch.no_grad()
def causal_trace(S, model, it: dict, noise: float, samples: int = 10, cfg_batch: int = 16, seed: int = 1) -> Optional[Dict]:
    """Meng et al. (ROME) hidden-state causal trace of one prompt: Gaussian noise (std = noise, fixed RandomState(1),
    the same draw for every restore) added to the subject-token embeddings of `samples` copies; restore one block
    output at one position from the clean run; P(first token of the gold target label) at the final position, mean
    over the copies. Positions before the first subject token are skipped (their restore is a no-op)."""
    body, head = body_head(model)
    dev = _dev(model)
    nb = n_blocks(model)
    ep = ent_pos(S, it)
    v = view(S, it)
    if not ep or v.g_l is None:
        return None
    ans = v.cands[v.idx_l[v.g_l]][0]
    prompt = list(it["prompt"])
    T = len(prompt)
    s0, s1 = min(ep), max(ep)
    wb = _head_fp32(head)
    clean = {}

    def keep(l):
        def h(mod, inp, out):
            clean[l] = (out[0] if isinstance(out, tuple) else out)[0].detach()
        return h
    hs = [layers(model)[l].register_forward_hook(keep(l)) for l in range(nb)]
    try:
        with autocast():
            o = body(input_ids=torch.tensor([prompt], device=dev))
    finally:
        for h in hs:
            h.remove()

    def p_of(last):
        lg = last.float() @ wb[0].T
        if wb[1] is not None:
            lg = lg + wb[1]
        return torch.softmax(lg, -1)[:, ans]
    high = float(p_of(o.last_hidden_state[:, -1])[0])
    d = clean[0].shape[-1]
    nz = torch.from_numpy(np.random.RandomState(seed).randn(samples, len(ep), d)).to(dev, clean[0].dtype) * noise
    ept = torch.tensor(ep, device=dev)

    def run_cfgs(cfgs):
        R = len(cfgs) * samples
        noise_rows = nz.repeat(len(cfgs), 1, 1)

        def emb_hook(mod, inp, out):
            out = out.clone()
            out[:, ept] = out[:, ept] + noise_rows.to(out.dtype)
            return out
        per = defaultdict(list)
        for c, cfg in enumerate(cfgs):
            if cfg is not None:
                for s in range(samples):
                    per[cfg[0]].append((c * samples + s, cfg[1]))
        hk = [body.embed_tokens.register_forward_hook(emb_hook)]
        for l, lst in per.items():
            rr = torch.tensor([a for a, _ in lst], device=dev)
            pp = torch.tensor([b for _, b in lst], device=dev)

            def rest(mod, inp, out, l=l, rr=rr, pp=pp):
                h = (out[0] if isinstance(out, tuple) else out).clone()
                h[rr, pp] = clean[l][pp].to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            hk.append(layers(model)[l].register_forward_hook(rest))
        try:
            with autocast():
                oo = body(input_ids=torch.tensor([prompt] * R, device=dev))
        finally:
            for h in hk:
                h.remove()
        return p_of(oo.last_hidden_state[:, -1]).view(len(cfgs), samples).mean(1).cpu()
    low = float(run_cfgs([None])[0])
    grid = [(l, t) for t in range(s0, T) for l in range(nb)]
    P = torch.zeros((nb, T - s0))
    for c in _chunks(len(grid), cfg_batch):
        check_time(S, 2.0, "M5 trace")
        cf = [grid[j] for j in c]
        p = run_cfgs(cf)
        for j, (l, t) in enumerate(cf):
            P[l, t - s0] = p[j]
    return {"high": high, "low": low, "scores": P, "s0": s0, "s1": s1, "T": T}


MENG_CATS = ("first_subject", "middle_subject", "last_subject", "first_subsequent", "further", "last")


def meng_categories(ie: torch.Tensor, s0: int, s1: int, T: int) -> np.ndarray:
    """(nb, 6) mean indirect effect per Meng et al.'s token categories (NaN where a category is empty)."""
    rel = {"first_subject": [s0], "middle_subject": list(range(s0 + 1, s1)), "last_subject": [s1],
           "first_subsequent": [s1 + 1] if s1 + 1 < T - 1 else [], "further": list(range(s1 + 2, T - 1)),
           "last": [T - 1] if T - 1 > s1 else []}
    out = np.full((ie.shape[0], 6), NAN)
    for j, c in enumerate(MENG_CATS):
        cols = [t - s0 for t in rel[c]]
        if cols:
            out[:, j] = ie[:, cols].mean(1).numpy()
    return out


@torch.no_grad()
def attention_knockout(S, model, items: List[dict], window: int = 9, chunk: int = 64) -> Dict:
    """Geva et al. (2023): block the final position from attending to the entity tokens in a window of `window`
    blocks centred on each block; relative change (%) of P(first token of the gold target label)."""
    nb = n_blocks(model)
    half = window // 2
    keep = [(k, ent_pos(S, it), view(S, it)) for k, it in enumerate(items)]
    keep = [(k, ep, v) for k, ep, v in keep if ep and v.g_l is not None]
    prompts = [items[k]["prompt"] for k, _, _ in keep]
    toks = torch.tensor([[v.cands[v.idx_l[v.g_l]][0]] for _, _, v in keep])
    knocks = [{"q": [len(items[k]["prompt"]) - 1], "k": ep} for k, ep, _ in keep]
    base = run(model, prompts, S["pad"], tokens=toks)["lp"][:, 0]
    M = torch.zeros((len(keep), nb))
    for l in range(nb):
        check_time(S, 2.0, "M5 knockout")
        win = list(range(max(0, l - half), min(nb, l + half + 1)))
        lp = run(model, prompts, S["pad"], tokens=toks, knocks=knocks, knock_layers=win)["lp"][:, 0]
        M[:, l] = (torch.exp(lp) - torch.exp(base)) / torch.exp(base) * 100
    return {"items": [items[k] for k, _, _ in keep], "rel_change": M, "base_p": torch.exp(base)}


def m5_tracing(S, model, items: List[dict], n_facts: int = 50, samples: int = 10, window: int = 9,
               noise: Optional[float] = None, seed: int = SEED, name: Optional[str] = None) -> Dict:
    """M5 on one model: causal-tracing heatmaps (block x Meng category, mean AIE = P_restored - P_corrupted) and
    attention-knockout curves, per question language, on n_facts facts shared by every language (seeded sample,
    first template per fact and language). noise = 3 x the subject-embedding std when None."""
    by = defaultdict(dict)
    for it in sorted(items, key=lambda x: x.get("template") or 0):
        by[_qlang(it)].setdefault(_fid(it), it)
    common = sorted(set.intersection(*[set(d) for d in by.values()]), key=str) if by else []
    pick = set(random.Random(seed).sample(common, min(n_facts, len(common))))
    sel = {lang: [d[f] for f in sorted(pick, key=str)] for lang, d in by.items()}
    if noise is None:
        noise = 3.0 * embedding_noise_std(S, model, [_ent_surface(it) for its in sel.values() for it in its])
    nb = n_blocks(model)
    out = {"noise": _f(noise), "n_facts": len(pick), "nb": nb, "by_lang": {}}
    arrays = {}
    for lang, its in sorted(sel.items()):
        cats, highs, lows = [], [], []
        for it in its:
            tr = causal_trace(S, model, it, noise, samples)
            if tr is None:
                continue
            ie = tr["scores"] - tr["low"]
            cats.append(meng_categories(ie, tr["s0"], tr["s1"], tr["T"]))
            highs.append(tr["high"])
            lows.append(tr["low"])
            arrays[f"{lang}_{_fid(it)}"] = tr["scores"]
        ko = attention_knockout(S, model, its, window)
        heat = np.nanmean(np.stack(cats), 0) if cats else np.full((nb, 6), NAN)
        out["by_lang"][lang] = {"n_traced": len(cats), "high": _f(np.mean(highs)) if highs else None,
                                "low": _f(np.mean(lows)) if lows else None, "categories": list(MENG_CATS),
                                "aie": [[_f(x) for x in row] for row in heat],
                                "knockout_rel_change": [_f(x) for x in ko["rel_change"].mean(0).tolist()],
                                "knockout_n": len(ko["items"]), "window": window}
        arrays[f"{lang}_knockout"] = ko["rel_change"]
    out["path"] = _save(S, name or "m5", **arrays)
    return out


# ===================================================================================== M6 weight space
_MOD_RE = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)")


def normalize_delta(delta: Dict) -> Dict[Tuple[int, str], torch.Tensor]:
    """{(layer, module) | "model.layers.L.mlp.down_proj[...]": ΔW | (B, A, scale)} -> {(layer, short name): ΔW}."""
    out = {}
    for k, v in delta.items():
        if isinstance(k, tuple):
            l, m = int(k[0]), str(k[1]).split(".")[-1]
        else:
            mm = _MOD_RE.search(str(k))
            if not mm:
                continue
            l, m = int(mm.group(1)), mm.group(2)
        if isinstance(v, (tuple, list)):
            Bm, Am, s = v
            v = float(s) * (Bm.float() @ Am.float())
        out[(l, m)] = v
    return out


def _module(model, l: int, m: str):
    lay = layers(model)[l]
    return getattr(lay.mlp if m in MLP_MODULES else lay.self_attn, m)


def _kurtosis(x: torch.Tensor) -> float:
    x = x.double().flatten()
    c = x - x.mean()
    m2 = (c * c).mean()
    return float((c ** 4).mean() / (m2 * m2) - 3.0) if m2 > 0 else NAN


def neuron_change_map(delta: Dict, nb: int, dff: Optional[int] = None) -> torch.Tensor:
    """(nb, d_ff): sqrt(||Δgate_i||² + ||Δup_i||²) (row change) + ||Δdown_{:,i}|| (column change); 0 where absent."""
    D = normalize_delta(delta)
    if dff is None:
        for (l, m), v in D.items():
            if m in MLP_MODULES:
                dff = v.shape[0] if m != "down_proj" else v.shape[1]
                break
    out = torch.zeros((nb, dff or 0))
    if not dff:
        return out
    for l in range(nb):
        rs = torch.zeros(dff)
        for m in ("gate_proj", "up_proj"):
            if (l, m) in D:
                rs += D[(l, m)].float().pow(2).sum(1).cpu()
        c = rs.sqrt()
        if (l, "down_proj") in D:
            c += D[(l, "down_proj")].float().pow(2).sum(0).sqrt().cpu()
        out[l] = c
    return out


def top_mask(cmap: torch.Tensor, frac: float = 0.01) -> torch.Tensor:
    """bool mask of the top `frac` most-changed neurons (global over layers; ties by index)."""
    k = max(1, int(math.ceil(frac * cmap.numel())))
    m = torch.zeros(cmap.numel(), dtype=torch.bool)
    if float(cmap.sum()) > 0:
        m[torch.topk(cmap.flatten(), k).indices] = True
    return m.view_as(cmap)


def matched_random(mask: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Random mask with the same number of neurons per layer (layer-matched random set)."""
    out = torch.zeros_like(mask)
    for l in range(mask.shape[0]):
        c = int(mask[l].sum())
        if c:
            out[l, torch.randperm(mask.shape[1], generator=gen)[:c]] = True
    return out


def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    u = int((a | b).sum())
    return int((a & b).sum()) / u if u else NAN


def jaccard_matrix(maps: Dict[str, torch.Tensor], frac: float = 0.01, draws: int = 100, seed: int = SEED) -> Dict:
    """Jaccard of the arms' top-1% neuron sets for every pair, against layer-matched random sets (draws)."""
    tops = {a: top_mask(m, frac) for a, m in maps.items()}
    names = sorted(tops)
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            g = torch.Generator().manual_seed(seed + zlib.crc32(f"{a}|{b}".encode()) % 100000)
            rj = [jaccard(matched_random(tops[a], g), matched_random(tops[b], g)) for _ in range(draws)]
            J = jaccard(tops[a], tops[b])
            rm = float(np.mean(rj))
            out[f"{a}|{b}"] = {"jaccard": _f(J), "random_mean": _f(rm), "random_lo": _f(np.percentile(rj, 2.5)),
                               "random_hi": _f(np.percentile(rj, 97.5)), "ratio": _f(J / rm) if rm > 0 else None}
    return out


def label_token_sets(S, items: Iterable[dict]) -> Dict:
    """First tokens of the pool labels the battery scores: {"en": set, "l": {lang: set}} (from the items' candidates)."""
    en, tl = set(), defaultdict(set)
    for it in items:
        v = view(S, it)
        en |= {v.cands[j][0] for j in v.idx_en}
        if _qlang(it) == "en":
            en |= {v.cands[j][0] for j in v.idx_l}
        else:
            tl[_qlang(it)] |= {v.cands[j][0] for j in v.idx_l}
    return {"en": en, "l": dict(tl)}


def _lda_basis(lda, l: int, d: int) -> Optional[torch.Tensor]:
    """Orthonormal (d, k) basis of G4's language subspace at block l. lda: {l: (k, d)} | (nb, k, d) | {"dirs": ...}."""
    if lda is None:
        return None
    if isinstance(lda, dict) and "dirs" in lda:
        lda = {int(a): b for a, b in zip(lda.get("layers", range(len(lda["dirs"]))), lda["dirs"])}
    if isinstance(lda, dict):
        M = lda.get(l, lda.get(str(l)))
    else:
        M = lda[l] if l < len(lda) else None
    if M is None:
        return None
    M = torch.as_tensor(np.asarray(M), dtype=torch.float32)
    if M.dim() == 1:
        M = M[None]
    if M.shape[-1] != d:
        M = M.T
    Q, _ = torch.linalg.qr(M.T)
    return Q


def subspace_energy(Dw: torch.Tensor, Q: torch.Tensor, draws: int = 100, seed: int = SEED) -> Dict:
    """Share of ||ΔW||_F² in the output subspace span(Q) vs random subspaces of the same dimension (draws)."""
    Dw = Dw.float()
    tot = float(Dw.pow(2).sum())
    obs = float((Q.T.to(Dw.device) @ Dw).pow(2).sum()) / tot if tot > 0 else NAN
    g = torch.Generator().manual_seed(seed)
    k, d = Q.shape[1], Q.shape[0]
    rs = []
    for _ in range(draws):
        R, _ = torch.linalg.qr(torch.randn(d, k, generator=g))
        rs.append(float((R.T.to(Dw.device) @ Dw).pow(2).sum()) / tot if tot > 0 else NAN)
    rs = np.array(rs)
    return {"obs": _f(obs), "random_mean": _f(rs.mean()), "random_lo": _f(np.percentile(rs, 2.5)),
            "random_hi": _f(np.percentile(rs, 97.5)), "ratio": _f(obs / rs.mean()) if rs.mean() > 0 else None,
            "p_ge": _f((1 + (rs >= obs).sum()) / (1 + len(rs))), "dim": k}


def m6_weights(S, model, delta: Dict, *, label_sets: Optional[Dict] = None, lda=None, top: int = 8, n_tok: int = 50,
               draws: int = 100, hist_fracs: Sequence[float] = (0.25, 0.5, 0.9), bins: int = 64, spectral: bool = True,
               name: Optional[str] = None) -> Dict:
    """M6 for one arm. model = the PARENT (for ||W||). Per (layer, module): ||ΔW||_F, ||ΔW||/||W||, mean |Δ|, max |Δ|,
    excess kurtosis; histograms at 25/50/90% depth; effective rank exp(H(σ/Σσ)) and the top-8 singular values; for the
    residual-writing modules (o_proj, down_proj): the delta logit lens of the top-8 output directions (top-50 tokens
    classified as EN-label first tokens / target-label first tokens per language / other; each direction oriented so
    that its largest logit is positive) and the language-subspace energy vs random subspaces. Saves the neuron change
    map and the top-8 output directions to npz."""
    D = normalize_delta(delta)
    nb = n_blocks(model)
    body, head = body_head(model)
    dev = _dev(model)
    hist_layers = {depth_layer(nb, f) for f in hist_fracs}
    per, hist, arrays = [], {}, {}
    WU = gamma = None
    if spectral and label_sets is not None:
        WU, _ = _head_fp32(head)
        gamma = body.norm.weight.float()
    for (l, m) in sorted(D):
        check_time(S, 2.0, "M6")
        Dw = D[(l, m)].to(dev).float()
        W = _module(model, l, m).weight.float()
        fro = float(Dw.norm())
        rec = {"layer": l, "module": m, "rel_depth": _f(l / nb), "fro": _f(fro), "rel": _f(fro / float(W.norm())),
               "mean_abs": _f(float(Dw.abs().mean()), 9), "max_abs": _f(float(Dw.abs().max()), 9),
               "kurtosis": _f(_kurtosis(Dw))}
        if l in hist_layers:
            mx = float(Dw.abs().max()) or 1e-12
            hist[f"{l}.{m}"] = {"edges": [_f(x, 9) for x in torch.linspace(-mx, mx, bins + 1).tolist()],
                                "counts": [int(c) for c in torch.histc(Dw.flatten(), bins, -mx, mx).tolist()]}
        if spectral:
            U, Sv, _ = torch.linalg.svd(Dw, full_matrices=False)
            p = Sv / Sv.sum() if float(Sv.sum()) > 0 else Sv
            H = float(-(p[p > 0] * p[p > 0].log()).sum())
            rec.update(erank=_f(math.exp(H)), sv_entropy=_f(H), sv_top=[_f(x, 9) for x in Sv[:top].tolist()],
                       energy_top=_f(float((Sv[:top] ** 2).sum() / (Sv ** 2).sum())) if fro > 0 else None)
            kk = int(min(top, int((Sv > 1e-6 * Sv[0]).sum()))) if float(Sv[0]) > 0 else 0
            if m in WRITE_MODULES and kk:
                Ut = U[:, :kk]                                   # directions with a non-zero singular value only
                arrays[f"U_{l}_{m}"] = Ut.cpu()
                if WU is not None:
                    lg = (WU * gamma) @ Ut                                   # (V, top)
                    flip = (-lg).max(0).values > lg.max(0).values
                    lg[:, flip] = -lg[:, flip]
                    tk = torch.topk(lg, n_tok, dim=0).indices.T.cpu().tolist()   # (top, n_tok)
                    allt = set().union(*label_sets["l"].values()) if label_sets["l"] else set()
                    sh = {"en": [], "target_any": [], "other": []}
                    shl = defaultdict(list)
                    for row in tk:
                        s = set(row)
                        sh["en"].append(len(s & label_sets["en"]) / n_tok)
                        sh["target_any"].append(len(s & allt) / n_tok)
                        sh["other"].append(len(s - label_sets["en"] - allt) / n_tok)
                        for lang, ts in label_sets["l"].items():
                            shl[lang].append(len(s & ts) / n_tok)
                    rec["lens"] = {**{k: _f(np.mean(v)) for k, v in sh.items()},
                                   "target": {k: _f(np.mean(v)) for k, v in shl.items()}, "n_dirs": kk}
                Q = _lda_basis(lda, l, Dw.shape[0])
                if Q is not None:
                    rec["lang_energy"] = subspace_energy(Dw, Q.to(dev), draws)
        per.append(rec)
        del Dw
    dff = getattr(getattr(model, "config", None), "intermediate_size", None)
    cmap = neuron_change_map(D, nb, dff)
    out = {"per": per, "hist": hist, "nb": nb,
           "path": _save(S, name or "m6", cmap=cmap, **arrays)}
    out["by_module"] = {}
    for m in sorted({r["module"] for r in per}):
        rs = [r for r in per if r["module"] == m]
        out["by_module"][m] = {"fro_total": _f(math.sqrt(sum((r["fro"] or 0) ** 2 for r in rs))),
                               "rel_mean": _f(np.mean([r["rel"] or 0 for r in rs])),
                               "lens_en_mean": _f(np.mean([r["lens"]["en"] for r in rs if "lens" in r])) if
                               any("lens" in r for r in rs) else None,
                               "lang_energy_ratio_mean": _f(np.mean([r["lang_energy"]["ratio"] for r in rs
                                                                      if r.get("lang_energy") and
                                                                      r["lang_energy"]["ratio"] is not None]))
                               if any(r.get("lang_energy") for r in rs) else None}
    return out


def band_norms(delta: Dict, nb: int, bands: Optional[Dict[str, Sequence[int]]] = None) -> Dict[str, float]:
    """||ΔW||_F per layer band (thirds of depth by default)."""
    bands = bands or default_bands(nb)
    D = normalize_delta(delta)
    acc = defaultdict(float)
    for (l, m), v in D.items():
        for b, ls in bands.items():
            if l in ls:
                acc[b] += float(v.float().pow(2).sum())
    return {b: _f(math.sqrt(acc[b])) for b in bands}


def default_bands(nb: int) -> Dict[str, List[int]]:
    a, b = nb // 3, (2 * nb) // 3
    return {"low": list(range(0, a)), "mid": list(range(a, b)), "high": list(range(b, nb))}


def top_dirs(delta: Dict, r: int = 8) -> Dict[Tuple[int, str], torch.Tensor]:
    """Top-r left singular vectors (output side) of every ΔW (fewer if the rank is lower)."""
    out = {}
    for key, v in normalize_delta(delta).items():
        U, Sv, _ = torch.linalg.svd(v.float(), full_matrices=False)
        k = int(min(r, (Sv > 1e-6 * Sv[0]).sum())) if float(Sv[0]) > 0 else 0
        if k:
            out[key] = U[:, :k].cpu()
    return out


def principal_angles(dirs_a: Dict, dirs_b: Dict) -> Dict:
    """Principal angles between two arms' ΔW output subspaces per (layer, module) (top_dirs of each arm)."""
    per = []
    for key in sorted(set(dirs_a) & set(dirs_b)):
        A, B = dirs_a[key], dirs_b[key]
        c = torch.linalg.svdvals(A.T @ B).clamp(0, 1)
        per.append({"layer": key[0], "module": key[1], "cos": [_f(x) for x in c.tolist()],
                    "deg": [_f(math.degrees(math.acos(x))) for x in c.tolist()],
                    "mean_cos2": _f(float((c ** 2).mean())), "random_cos2": _f(min(A.shape[1], B.shape[1]) / A.shape[0])})
    by = defaultdict(list)
    for r in per:
        by[r["module"]].append(r["mean_cos2"])
    return {"per": per, "by_module": {m: _f(np.mean(v)) for m, v in by.items()}}


def grad_norm_bands(records, nb: int, bands: Optional[Dict[str, Sequence[int]]] = None) -> List[Dict]:
    """Gradient norm per layer band from checkpoint logs: records = list (or JSON/JSONL path) of {"step", "grad_norm":
    {layer index | parameter name containing 'layers.L.': norm}}; band norm = sqrt(sum of squares)."""
    if isinstance(records, str):
        with open(records, encoding="utf-8") as f:
            txt = f.read().strip()
        records = json.loads(txt) if txt.startswith("[") else [json.loads(x) for x in txt.splitlines() if x.strip()]
    bands = bands or default_bands(nb)
    out = []
    for rec in records:
        g = rec.get("grad_norm") or rec.get("grad_norms") or {}
        acc = defaultdict(float)
        for k, v in g.items():
            mm = re.search(r"layers\.(\d+)\.", str(k))
            l = int(mm.group(1)) if mm else (int(k) if str(k).isdigit() else None)
            if l is None or v is None:
                continue
            for b, ls in bands.items():
                if l in ls:
                    acc[b] += float(v) ** 2
        out.append({"step": rec.get("step"), **{b: _f(math.sqrt(acc[b])) for b in bands}})
    return out


# ===================================================================================== M7 language neurons
def load_lape(obj, nb: Optional[int] = None) -> Dict[str, Dict[int, List[int]]]:
    """LAPE neuron sets (agent C): path or dict {lang: [[layer, idx], ...] | {layer: [idx...]} | [[idx...] per layer]}
    (optionally under "sets") -> {lang: {layer: [idx...]}}."""
    if isinstance(obj, str):
        with open(obj, encoding="utf-8") as f:
            obj = json.load(f)
    obj = obj.get("sets", obj)
    out = {}
    for lang, v in obj.items():
        d = defaultdict(list)
        if isinstance(v, dict):
            for l, ids in v.items():
                d[int(l)] += [int(i) for i in ids]
        elif v and isinstance(v[0], (list, tuple)) and len(v[0]) == 2 and not (nb and len(v) == nb):
            for l, i in v:
                d[int(l)].append(int(i))
        else:
            for l, ids in enumerate(v):
                d[l] += [int(i) for i in ids]
        out[lang] = {l: sorted(set(ids)) for l, ids in d.items() if ids}
    return out


def lape_mask(sets_lang: Dict[int, List[int]], nb: int, dff: int) -> torch.Tensor:
    m = torch.zeros((nb, dff), dtype=torch.bool)
    for l, ids in sets_lang.items():
        if l < nb and ids:
            m[l, torch.tensor(ids)] = True
    return m


def set_share(cmap: torch.Tensor, mask: torch.Tensor) -> float:
    t = float(cmap.sum())
    return float(cmap[mask].sum()) / t if t > 0 else NAN


def expected_random_share(cmap: torch.Tensor, mask: torch.Tensor) -> float:
    """Exact expectation of the share on a layer-matched random set: Σ_l (c_l / d_ff) * layer_total_l / total."""
    t = float(cmap.sum())
    if t <= 0:
        return NAN
    c = mask.sum(1).float()
    return float((c / mask.shape[1] * cmap.sum(1)).sum()) / t


def m7_overlap(maps: Dict[str, torch.Tensor], lape: Dict, langs: Sequence[str] = LAPE_COLUMNS,
               seeds: Sequence[int] = (0, 1, 2)) -> Dict:
    """Overlap matrix: cell = share of the arm's neuron change on the language's LAPE neurons ÷ the mean share on
    layer-matched random sets (seeds); also the exact expected random share."""
    out = {}
    for arm, cmap in maps.items():
        nb, dff = cmap.shape
        row = {}
        for lang in langs:
            if lang not in lape:
                continue
            m = lape_mask(lape[lang], nb, dff)
            sh = set_share(cmap, m)
            rnd = [set_share(cmap, matched_random(m, torch.Generator().manual_seed(s))) for s in seeds]
            rm = float(np.mean(rnd))
            ex = expected_random_share(cmap, m)
            row[lang] = {"share": _f(sh), "random_share": _f(rm), "ratio": _f(sh / rm) if rm > 0 else None,
                         "expected_random": _f(ex), "ratio_expected": _f(sh / ex) if ex and ex > 0 else None,
                         "n_neurons": int(m.sum())}
        out[arm] = row
    return out


def h8_statistic(cmap: torch.Tensor, en_mask: torch.Tensor, draws: int = 2000, seed: int = SEED) -> Dict:
    """H8: T1's share of neuron change on EN-specific LAPE neurons ÷ the layer-matched random share (exact
    expectation); CI by resampling the EN neurons within each layer (stratified bootstrap, 2,000 draws)."""
    tot = float(cmap.sum())
    sh, ex = set_share(cmap, en_mask), expected_random_share(cmap, en_mask)
    rng = np.random.default_rng(seed)
    bs = np.zeros(draws)
    for l in range(cmap.shape[0]):
        idx = torch.nonzero(en_mask[l]).flatten().numpy()
        if len(idx) == 0:
            continue
        v = cmap[l].numpy()[idx]
        bs += v[rng.integers(0, len(idx), size=(draws, len(idx)))].sum(1)
    r = bs / tot / ex if tot > 0 and ex > 0 else np.full(draws, NAN)
    return {"share": _f(sh), "expected_random": _f(ex), "ratio": _f(sh / ex) if ex > 0 else None,
            "lo": _f(np.percentile(r, 2.5)), "hi": _f(np.percentile(r, 97.5)),
            "supported": bool(np.percentile(r, 2.5) > 1) if np.isfinite(r).all() else None}


def m7_ablation(S, model, items: List[dict], mask: torch.Tensor, measure: str = "f3",
                seeds: Sequence[int] = (0, 1, 2), measure_fn: Optional[Callable] = None, name: Optional[str] = None) -> Dict:
    """Causal test: zero the chosen MLP neurons (Tang et al. deactivate by zeroing the activation; xl.ctw.NeuronAblation
    with zero means) and measure F3 accuracy (measure="f3") or the output-language share (measure="lang": share of items
    whose best candidate is a target-language word rather than an EN-only word; or measure_fn(S, model, items) ->
    per-item values, e.g. the generation judge). Random controls: layer-matched random sets (seeds)."""
    nb, dff = mask.shape

    def values():
        if measure_fn is not None:
            return np.asarray(measure_fn(S, model, items), dtype=float)
        r = score_items(S, model, items, what="M7 ablation")
        return r["ct"].astype(float) if measure == "f3" else 1.0 - r["top_en"].astype(float)

    def with_mask(mk):
        sel = {l: torch.nonzero(mk[l]).flatten() for l in range(nb) if mk[l].any()}
        means = {l: torch.zeros(dff) for l in sel}
        with NeuronAblation(model, sel, means):
            return values()
    base = values()
    abl = with_mask(mask)
    rnd = [with_mask(matched_random(mask, torch.Generator().manual_seed(s))) for s in seeds]
    rm = np.mean(rnd, 0)
    rows = [dict(_meta(it), base=float(base[k]), ablated=float(abl[k]), random=float(rm[k]),
                 effect=float(abl[k] - base[k]), random_effect=float(rm[k] - base[k]),
                 net=float(abl[k] - rm[k])) for k, it in enumerate(items)]
    _dump(S, name, rows)
    return {"base": boot(rows, "base"), "ablated": boot(rows, "ablated"), "random": boot(rows, "random"),
            "effect": boot(rows, "effect"), "random_effect": boot(rows, "random_effect"),
            "effect_minus_random": boot(rows, "net"), "n_neurons": int(mask.sum()), "measure": measure}


# ===================================================================================== M8 depth of the trained change
def _layer_of(name: str) -> Optional[int]:
    mm = re.search(r"layers\.(\d+)\.", name)
    return int(mm.group(1)) if mm else None


class DeltaSetter:
    """Parent model + dense ΔW: keep(layers) sets W = W_parent + ΔW in kept layers and W_parent elsewhere (exact;
    the parent weights of every touched module are kept on CPU)."""

    def __init__(self, model, delta: Dict):
        self.model, self.delta = model, normalize_delta(delta)
        self.orig = {k: _module(model, *k).weight.detach().cpu().clone() for k in self.delta}
        self.cur = set()

    @torch.no_grad()
    def __call__(self, keep: Iterable[int]):
        keep = set(keep)
        for (l, m), d in self.delta.items():
            if (l in keep) == (l in self.cur):
                continue
            w = _module(self.model, l, m).weight
            o = self.orig[(l, m)]
            w.data.copy_((o.to(w.device, torch.float32) + d.to(w.device, torch.float32)).to(w.dtype) if l in keep
                         else o.to(w.device))
        self.cur = keep

    def restore(self):
        self(set())


class LoraSetter:
    """PEFT LoRA model: keep(layers) sets each adapter's scaling to its original value in kept layers, 0 elsewhere."""

    def __init__(self, model):
        self.mods = []
        for nm, mod in model.named_modules():
            if hasattr(mod, "lora_A") and isinstance(getattr(mod, "scaling", None), dict):
                l = _layer_of(nm)
                if l is not None:
                    for a, s in mod.scaling.items():
                        self.mods.append((l, mod, a, s))
        self.all = {l for l, *_ in self.mods}

    def __call__(self, keep: Iterable[int]):
        keep = set(keep)
        for l, mod, a, s in self.mods:
            mod.scaling[a] = s if l in keep else 0.0

    def restore(self):
        self(self.all)


class SwapSetter:
    """Full-FT model + parent block weights: keep(layers) keeps the trained block weights in kept layers and loads the
    parent's elsewhere (parent_layer(l) -> {name relative to the block: tensor}); trained copies are kept on CPU."""

    def __init__(self, model, parent_layer: Callable[[int], Dict[str, torch.Tensor]]):
        self.model, self.parent_layer = model, parent_layer
        self.nb = n_blocks(model)
        self.cur = set(range(self.nb))
        self.trained = {}

    @torch.no_grad()
    def __call__(self, keep: Iterable[int]):
        keep = set(keep)
        for l in range(self.nb):
            if (l in keep) == (l in self.cur):
                continue
            ps = dict(layers(self.model)[l].named_parameters())
            if l not in keep:
                self.trained.setdefault(l, {n: p.detach().cpu().clone() for n, p in ps.items()})
                for n, t in self.parent_layer(l).items():
                    ps[n].data.copy_(t.to(ps[n].device, ps[n].dtype))
            else:
                for n, t in self.trained[l].items():
                    ps[n].data.copy_(t.to(ps[n].device))
        self.cur = keep

    def restore(self):
        self(set(range(self.nb)))


def parent_layer_loader(model_dir: str, prefix: str = "model.layers.") -> Callable[[int], Dict[str, torch.Tensor]]:
    """parent_layer(l) for SwapSetter from a safetensors checkpoint directory (sharded or not)."""
    from safetensors import safe_open
    files = [os.path.join(model_dir, f) for f in os.listdir(model_dir) if f.endswith(".safetensors")]
    where = {}
    for fp in files:
        with safe_open(fp, "pt") as f:
            for k in f.keys():
                where[k] = fp

    def get(l):
        p = f"{prefix}{l}."
        out = {}
        for k, fp in where.items():
            if k.startswith(p):
                with safe_open(fp, "pt") as f:
                    out[k[len(p):]] = f.get_tensor(k)
        return out
    return get


def depth_ks(nb: int, n: int = 8) -> List[int]:
    return sorted({int(round(i * nb / (n - 1))) for i in range(n)})


def m8_depth(S, model, setter, items_en: List[dict], items_l: List[dict], ks: Optional[Sequence[int]] = None,
             name: Optional[str] = None) -> Dict:
    """Keep the trained change only in blocks >= k ("upper") or < k ("lower"), for 8 evenly spaced k in [0, nb]
    (upper k=0 = the trained model, upper k=nb = the parent). EN and non-EN F3 accuracy curves + H4."""
    nb = n_blocks(model)
    ks = list(ks) if ks is not None else depth_ks(nb)
    rows = []
    curves = {"upper": [], "lower": []}
    try:
        for side in ("upper", "lower"):
            for k in ks:
                check_time(S, 3.0, "M8")
                keep = set(range(k, nb)) if side == "upper" else set(range(0, k))
                setter(keep)
                ren = score_items(S, model, items_en, what="M8 en")
                rl = score_items(S, model, items_l, what="M8 l") if items_l else None
                for j, it in enumerate(items_en):
                    rows.append({**_meta(it), "side": side, "k": k, "correct": float(ren["ct"][j])})
                for j, it in enumerate(items_l or []):
                    rows.append({**_meta(it), "side": side, "k": k, "correct": float(rl["ct"][j])})
                sel = [r for r in rows if r["side"] == side and r["k"] == k]
                curves[side].append({"k": k, "frac": _f(k / nb),
                                     "en": boot([r for r in sel if r["q_lang"] == "en"], "correct"),
                                     "non_en": boot([r for r in sel if r["q_lang"] != "en"], "correct")})
    finally:
        setter.restore()
    _dump(S, name, rows)
    return {"ks": ks, "nb": nb, "curves": curves, "h4": h4_statistic(rows, nb, ks)}


def h4_statistic(rows: List[dict], nb: int, ks: Sequence[int], thresh: float = 0.9) -> Dict:
    """H4: the largest k/nb such that keeping blocks >= k' retains >= 90% of the full model's EN accuracy for every
    k' <= k (retention = acc(upper k') / acc(upper 0)); entity-clustered CI. (The instruction's "smallest k at which
    keeping layers >= k retains 90%" is read as the deepest such cut: retention is 100% at k = 0.)"""
    ks = sorted(ks)
    tables = {str(k): entity_table([r for r in rows if r["side"] == "upper" and r["k"] == k and r["q_lang"] == "en"],
                                   "correct") for k in ks}

    def stat(m):
        full = m[str(ks[0])]
        best = 0.0
        for k in ks:
            if not full or m[str(k)] / full < thresh:
                break
            best = k / nb
        return best
    r = boot_stat(tables, stat, "h4")
    r["supported"] = bool(r.get("est") is not None and r["est"] >= 0.5 and (r.get("lo") or 0) > 0.33)
    return r


# ===================================================================================== M9 language steering
def _flores_sents(S, lang: str) -> Optional[List[str]]:
    fl = (S.get("flores") or {}).get("dev") or {}
    keys = [lang]
    try:
        from xl.study.langs import FLORES_PLUS_RENAMED, NLLB
        c = NLLB.get(lang)
        keys += [c, FLORES_PLUS_RENAMED.get(c)]
    except Exception:
        pass
    try:
        from xl.ctw_data import FLORES_CODES
        keys.append(FLORES_CODES.get(lang))
    except Exception:
        pass
    for k in keys:
        if k and k in fl:
            return fl[k]
    return None


def language_directions(S, model, langs: Sequence[str], layers_: Optional[Sequence[int]] = None,
                        n_sent: Optional[int] = None) -> Dict:
    """d_ℓ(l) = mean final-token state of ℓ's FLORES dev sentences - EN's, at each block of the top third
    (sentences tokenised raw with the tokenizer's default special tokens)."""
    nb = n_blocks(model)
    Ls = list(layers_) if layers_ is not None else [l for l in range(nb) if l >= math.ceil(2 * nb / 3)]
    tok = S["tok"]
    means = {}
    for lang in ["en"] + [l for l in langs if l != "en"]:
        sents = _flores_sents(S, lang)
        if not sents:
            _log(S, f"M9: no FLORES dev sentences for {lang}")
            continue
        sents = sents[:n_sent] if n_sent else sents
        means[lang] = _mean_states(S, model, [list(tok(s)["input_ids"]) for s in sents], Ls)
    dirs = {l: means[l] - means["en"] for l in means if l != "en"}
    return {"layers": Ls, "dirs": dirs, "norms": {l: [_f(x) for x in v.norm(dim=-1).tolist()] for l, v in dirs.items()}}


def _steer_edits(items, block: int, vec: torch.Tensor, alpha: float) -> List[Edit]:
    return [Edit(block, (alpha * vec.float())[None].expand(len(items), -1), [-1] * len(items), "add")]


def m9_steering(S, model, dirs: Dict, dev_items: Dict[str, List[dict]], test_items: Dict[str, List[dict]],
                say_rows: List[dict], native_items: Optional[Dict[str, List[dict]]] = None,
                en_items: Optional[List[dict]] = None, alphas: Sequence[float] = (1, 2, 4, 8), seed: int = SEED,
                name: Optional[str] = None) -> Dict:
    """H15: add alpha * d_ℓ(l) at the final position (output of block l) of ℓ questions on T1. Block (top third) and
    alpha chosen per language on dev by F3 accuracy. Report: rescue of the Say failures (M2 rows with cls == "say"),
    damage on native facts (ℓ) and on EN questions (EN items with ℓ's steering), and a random direction of equal norm
    (same block and alpha). H15 = rescue - random rescue (paired per item, entity-clustered CI)."""
    say = {_key(r) for r in say_rows if r.get("cls") == "say"}
    Ls = dirs["layers"]
    out = {"by_lang": {}}
    rows = []
    for lang, dv in dirs["dirs"].items():
        if lang not in test_items:
            continue
        dev = dev_items.get(lang) or []
        grid = []
        for j, L in enumerate(Ls):
            for a in alphas:
                grid.append({"layer": L, "alpha": a, "acc": _f(_acc(S, model, dev, _steer_edits(dev, L, dv[j], a)))})
        best = max(grid, key=lambda g: g["acc"] if g["acc"] is not None else -1)
        j, L, a = Ls.index(best["layer"]), best["layer"], best["alpha"]
        g = torch.Generator().manual_seed(seed + zlib.crc32(f"{lang}:{L}".encode()) % 100000)
        rv = torch.randn(dv.shape[-1], generator=g)
        rv = rv / rv.norm() * dv[j].norm()
        its = [it for it in test_items[lang] if _key(it) in say]
        res = {"layer": L, "alpha": a, "grid": grid, "n_say": len(its), "dev_base": _f(_acc(S, model, dev))}
        if its:
            st = score_items(S, model, its, edits=_steer_edits(its, L, dv[j], a), what="M9 say")
            rr = score_items(S, model, its, edits=_steer_edits(its, L, rv, a), what="M9 rand")
            for k, it in enumerate(its):
                rows.append({**_meta(it), "rescued": float(st["ct"][k]), "rescued_random": float(rr["ct"][k]),
                             "net": float(st["ct"][k]) - float(rr["ct"][k]),
                             "to_en": float((not st["ct"][k]) and st["ce"][k])})
            lr = [r for r in rows if r["q_lang"] == lang]
            res.update(rescue=boot(lr, "rescued"), rescue_random=boot(lr, "rescued_random"), net=boot(lr, "net"),
                       rescue_to_en=boot(lr, "to_en"))
        for tag, its2 in (("native", (native_items or {}).get(lang)), ("en", en_items)):
            if not its2:
                continue
            b = score_items(S, model, its2, what=f"M9 {tag}")["ct"]
            s = score_items(S, model, its2, edits=_steer_edits(its2, L, dv[j], a), what=f"M9 {tag}")["ct"]
            r2 = score_items(S, model, its2, edits=_steer_edits(its2, L, rv, a), what=f"M9 {tag}")["ct"]
            drows = [{**_meta(it), "d": float(s[k]) - float(b[k]), "d_random": float(r2[k]) - float(b[k])}
                     for k, it in enumerate(its2)]
            res["damage_" + tag] = {"steer": boot(drows, "d"), "random": boot(drows, "d_random"),
                                    "base": _f(float(b.mean()))}
        out["by_lang"][lang] = res
    out["h15"] = boot(rows, "net")
    out["h15"]["supported"] = bool(out["h15"].get("lo") is not None and out["h15"]["lo"] > 0)
    _dump(S, name, rows)
    return out


# ===================================================================================== M10 dynamics, H18
def nearest_steps(steps: Sequence[int], fracs: Sequence[float]) -> Dict[float, int]:
    mx = max(steps)
    return {f: min(steps, key=lambda s: (abs(s / mx - f), s)) for f in fracs}


def m10_dynamics(S, ckpts: Sequence[Tuple[int, str]], load: Callable, *, battery: Optional[Callable] = None,
                 delta: Optional[Callable] = None, kind: str = "lora", m1_items: Optional[List[dict]] = None,
                 lape: Optional[Dict] = None, m2: Optional[Callable] = None,
                 m2_fracs: Sequence[float] = (0.10, 0.25, 0.50, 0.75, 1.0), bands=None,
                 release: Optional[Callable] = None, every: Optional[int] = None) -> Dict:
    """Checkpoint driver (T1, T3, T7). ckpts: [(step, path)]; load(S, path) -> model; battery(S, model, step, path)
    -> dict (B: F3/F4 main languages, F9 ru/zh/hi, effect share, ΔLPI); delta(S, path, kind) -> {(layer, module): ΔW}
    (D's train.delta_weights); m2(S, model, step) -> M2 result on ru and zh at the checkpoints nearest 10/25/50/75/100%;
    m1_items -> found rate. Per checkpoint also: ΔW norm per band, the share of the FINAL top-1% neuron set already in
    the checkpoint's top-1% set (top1_in_place), the Jaccard of the top-1% set with the previous evaluated checkpoint's
    (top1_jaccard_prev: stability) and with the final one (top1_jaccard_final), and the share of neuron change on each
    language's LAPE neurons (and ÷ random). every: evaluate only the checkpoints whose step is a multiple of `every`
    (v5 D5: every 20 steps from the every-10-step checkpoints), always keeping the last one. ΔLPI per checkpoint from
    the battery rows: m10_lpi_curve."""
    ckpts = sorted(ckpts)
    if every and ckpts:
        last = ckpts[-1][0]
        ckpts = [c for c in ckpts if c[0] % every == 0 or c[0] == last]
    steps = [s for s, _ in ckpts]
    want = set(nearest_steps(steps, m2_fracs).values()) if m2 else set()
    recs, tops = [], {}
    for step, path in ckpts:
        check_time(S, 5.0, "M10")
        model = load(S, path)
        nb = n_blocks(model)
        rec = {"step": step, "frac": _f(step / max(steps))}
        if battery:
            rec["battery"] = battery(S, model, step, path)
        if m1_items:
            rec["found"] = {lang: d["found"] for lang, d in m1_conversion(S, model, m1_items)["summary"].items()}
        if delta:
            D = delta(S, path, kind)
            rec["dw_band"] = band_norms(D, nb, bands)
            cmap = neuron_change_map(D, nb, getattr(getattr(model, "config", None), "intermediate_size", None))
            tops[step] = top_mask(cmap)
            if lape:
                rec["lape"] = m7_overlap({"x": cmap}, lape)["x"]
            del D
        if m2 and step in want:
            rec["m2"] = m2(S, model, step)
        recs.append(rec)
        if release:
            release(model)
        del model
    if tops:
        fin = tops[steps[-1]]

        def jac(a, b):
            return _f(int((a & b).sum()) / max(1, int((a | b).sum())))
        prev = None
        for rec in recs:
            t = tops.get(rec["step"])
            rec["top1_in_place"] = _f(int((t & fin).sum()) / max(1, int(fin.sum()))) if t is not None else None
            rec["top1_jaccard_final"] = jac(t, fin) if t is not None else None
            rec["top1_jaccard_prev"] = jac(t, prev) if t is not None and prev is not None else None
            prev = t if t is not None else prev
    return {"ckpts": recs, "every": every, "steps": steps}


def m10_lpi_curve(rows_by_step: Dict[int, List[dict]], parent_rows: Optional[List[dict]] = None,
                  langs: Optional[Sequence[str]] = None, fmt: str = "F3") -> Dict:
    """v5 D5: LPI (log P(target label) - log P(EN label), metrics.lpi) and ΔLPI vs the parent on the same items
    (metrics.delta_lpi) per checkpoint and question language, from the checkpoints' battery ranking rows (both worlds
    pooled; rows need lp_gold_l / lp_gold_en, as battery.rank_rows writes them) and the parent's battery rows of the
    same facts. Entity-clustered CIs (2,000 draws, seed 270129). EN is skipped (LPI is 0 there by definition)."""
    from xl.study import metrics as SM
    out = {}
    for step in sorted(rows_by_step):
        rows = [r for r in rows_by_step[step] if r.get("fmt") == fmt]
        ls = list(langs) if langs is not None else sorted({r.get("q_lang") for r in rows if r.get("q_lang") != "en"})
        par = [r for r in (parent_rows or []) if r.get("fmt") == fmt]
        rec = {}
        for lang in ls:
            if lang == "en":
                continue
            rl = [r for r in rows if r.get("q_lang") == lang]
            if not rl:
                continue
            d = {"lpi": _clean({k: v for k, v in SM.lpi(rl).items() if k != "samples"})}
            if par:
                d["delta_lpi"] = _clean({k: v for k, v in SM.delta_lpi(rl, [r for r in par if r.get("q_lang") == lang])
                                        .items() if k != "samples"})
            rec[lang] = d
        out[str(step)] = rec
    return out


def h18_statistic(rows_by_ckpt: Sequence[List[dict]], fmt: str = "F3", langs: Optional[Sequence[str]] = None) -> Dict:
    """H18: max over checkpoints of the non-EN effect share (λ = ℓ, languages pooled) minus the final one, in points;
    rows_by_ckpt: per checkpoint (training order) the battery ranking rows of both worlds (all languages).
    Entity-clustered CI on shared draws; supported if the point >= 3 and the CI lower bound > 0."""
    from xl.study import metrics as SM
    tables = {}
    for c, rows in enumerate(rows_by_ckpt):
        base = SM.select(rows, fmt=fmt)
        nl = [r for r in base if r.get("q_lang") != "en" and (langs is None or r.get("q_lang") in langs)]
        en = [r for r in base if r.get("q_lang") == "en"]
        tables[f"l{c}"] = SM.entity_means(SM.delta_values(nl, "l"))
        tables[f"e{c}"] = SM.entity_means(SM.delta_values(en, "l"))
    C = len(rows_by_ckpt)

    def es(m, c):
        return m[f"l{c}"] / m[f"e{c}"]

    def stat(m):
        return 100.0 * (max(es(m, c) for c in range(C)) - es(m, C - 1))
    r = boot_stat(tables, stat, "h18")
    full = {k: np.mean(list(v.values())) if v else NAN for k, v in tables.items()}
    curve = [_f(100 * full[f"l{c}"] / full[f"e{c}"]) if full[f"e{c}"] else None for c in range(C)]
    r["es_curve"] = curve
    fin = [x if x is not None else -1e9 for x in curve]
    r["peak_index"] = int(np.argmax(fin)) if curve else None
    r["peak_before_last"] = r["peak_index"] is not None and r["peak_index"] < C - 1
    r["supported"] = bool(r.get("est") is not None and r["est"] >= 3 and (r.get("lo") or 0) > 0)
    return r


# ===================================================================================== Wang et al. linear shortcut
class _KV:
    """One prompt's prefix keys/values for a block, expanded to the batch and cast to the new keys' dtype."""

    def __init__(self, kv: Dict[int, tuple], B: int):
        self.kv, self.B = kv, B

    def update(self, k, v, layer_idx, *a, **kw):
        pk, pv = self.kv[layer_idx]
        return (torch.cat([pk.to(k.dtype).expand(self.B, -1, -1, -1), k], dim=2),
                torch.cat([pv.to(v.dtype).expand(self.B, -1, -1, -1), v], dim=2))


@torch.no_grad()
def _prefix_cache(model, prefix: List[int], lo: int, hi: int) -> Dict[int, tuple]:
    if not prefix:
        return {}
    dev = _dev(model)
    with autocast():
        c = body_head(model)[0](input_ids=torch.tensor([prefix], device=dev), use_cache=True).past_key_values
    return {l: (c.layers[l].keys, c.layers[l].values) for l in range(lo, hi + 1)}


def _block_step(model, blk, h: torch.Tensor, P: int, kv: Dict[int, tuple], l: int) -> torch.Tensor:
    """Block l on final-position states h (B, 1, d) at position P attending to the prompt's prefix keys/values."""
    body = body_head(model)[0]
    B = h.shape[0]
    pos = torch.full((B, 1), P, device=h.device, dtype=torch.long)
    pe = body.rotary_emb(h, pos)
    m4 = torch.ones((B, 1, 1, P + 1), dtype=torch.bool, device=h.device)
    o = blk(h, attention_mask=m4, position_ids=pos, past_key_values=_KV(kv, B) if P else None, use_cache=False,
            position_embeddings=pe)
    return o[0] if isinstance(o, tuple) else o


def _block_jacobian(model, blk, h_in: torch.Tensor, P: int, kv: Dict[int, tuple], l: int, rows: int = 256) -> torch.Tensor:
    """d(block l output)/d(block l input) at the final position (d x d, FP32), batched reverse mode."""
    d = h_in.shape[-1]
    dt = next(blk.parameters()).dtype
    J = torch.empty((d, d), dtype=torch.float32, device=h_in.device)
    with torch.enable_grad(), train_attention():
        for i in range(0, d, rows):
            idx = torch.arange(i, min(d, i + rows), device=h_in.device)
            B = len(idx)
            h = h_in.detach().to(dt)[None, None].expand(B, 1, d).clone().requires_grad_(True)
            o = _block_step(model, blk, h, P, kv, l)
            g, = torch.autograd.grad(o[torch.arange(B, device=h.device), 0, idx].sum(), h)
            J[i:i + B] = g[:, 0].float()
    return J


class _Blocks32:
    """FP32 copies of the bypassed blocks (Wang: our choice FP32; on CPU-FP32 models the blocks themselves)."""

    def __init__(self, model):
        self.model, self.c = model, {}

    def __getitem__(self, l):
        blk = layers(self.model)[l]
        if next(blk.parameters()).dtype == torch.float32:
            return blk
        if l not in self.c:
            import copy
            self.c[l] = copy.deepcopy(blk).float()
        return self.c[l]


def wang_item_jacobians(S, model, prompt: List[int], n_lo: int, blocks32: Optional[_Blocks32] = None):
    """Yield (n, W_n = dh_N/dh_n, h_n, z) for every source block n in [n_lo, nb - 2] (chain of per-block Jacobians at
    the final position, prefix keys/values fixed; z = pre-norm output of the last block)."""
    nb = n_blocks(model)
    hi = nb - 1
    blocks32 = blocks32 or _Blocks32(model)
    P = len(prompt) - 1
    kv = _prefix_cache(model, list(prompt[:-1]), n_lo + 1, hi)
    H = run(model, [list(prompt)], S["pad"], grab=range(n_lo, hi + 1))["states"][0].to(_dev(model))
    z = H[hi - n_lo]
    M = None
    for l in range(hi, n_lo, -1):
        J = _block_jacobian(model, blocks32[l], H[l - 1 - n_lo], P, kv, l)
        M = J if M is None else M @ J
        yield l - 1, M, H[l - 1 - n_lo], z


def wang_shortcut(S, model, fit_items: List[dict], dev_items: List[dict], test_items: List[dict],
                  n_range: Optional[Sequence[int]] = None, betas: Optional[Sequence[float]] = None,
                  m_grid: Sequence[int] = (10, 25, 40, 50), per: str = "language", seed: int = SEED,
                  name: Optional[str] = None) -> Dict:
    """Wang et al. (ACL 2025) linear shortcut on one model (T1): f(h_n) = beta * W h_n + b replaces the output of the
    last block at the final position (z = pre-norm output of the last block; then the model's final norm and head).
    W = mean per-sample Jacobian dz/dh_n, b = mean(z - J h_n), over m F3-correct fit items per relation (pooled per
    language, or per (language, relation) with per="relation"). n, m and beta are chosen per group on dev by F3
    accuracy (only the first answer token's distribution changes). Reports F3 base vs shortcut per language, Wang's
    first-token prefix metric, and cross-lingual consistency with EN (intersection / union of correct facts)."""
    nb = n_blocks(model)
    tok = S["tok"]
    dev = _dev(model)
    n_range = list(n_range) if n_range is not None else list(range(int(0.625 * nb), nb - 1))
    betas = list(betas) if betas is not None else [x * 0.25 for x in range(21)]
    n_lo = min(n_range)
    wb = _head_fp32(body_head(model)[1])
    gk = (lambda it: _qlang(it)) if per == "language" else (lambda it: (_qlang(it), it.get("relation")))

    def prep(items):
        """Base scores, final-position states for every n and z, the union candidates' first tokens (padded) and the
        candidates' log-probs without their first token (rest = summed lp - first-token lp at the real z)."""
        r = score_items(S, model, items, what="Wang prep")
        H = final_states(S, model, items, blocks=list(n_range) + [nb - 1], half=False)
        views = [view(S, it) for it in items]
        K = max(len(v.cands) for v in views)
        T = torch.zeros((len(items), K), dtype=torch.long)
        for k, v in enumerate(views):
            T[k, :len(v.cands)] = torch.tensor([c[0] for c in v.cands])
        first = torch.empty((len(items), K))
        lens(model, H[:, -1], lambda lps, sl: first.__setitem__(sl, lps.gather(1, T[sl].to(lps.device)).cpu()), wb=wb)
        rest = torch.full((len(items), K), float("-inf"))
        for k, v in enumerate(views):
            rest[k, :len(v.cands)] = r["lp"][k] - first[k, :len(v.cands)]
        return {"r": r, "H": H, "views": views, "T": T, "rest": rest}

    def eval_cfg(P_, ks, W, b, n, beta):
        """F3 correctness and top-1 first tokens under the shortcut for items ks of a prepared set."""
        j = n_range.index(n)
        z = beta * (P_["H"][ks, j].to(dev) @ W.to(dev).T) + b.to(dev)
        s = torch.empty((len(ks), P_["T"].shape[1]))
        top = torch.empty(len(ks), dtype=torch.long)
        Tk = P_["T"][ks]

        def fn(lps, sl):
            s[sl] = lps.gather(1, Tk[sl].to(lps.device)).cpu()
            top[sl] = lps.argmax(-1).cpu()
        lens(model, z, fn, wb=wb)
        s = s + P_["rest"][ks]
        out_c = []
        for r, k in enumerate(ks):
            v = P_["views"][k]
            st = s[r, v.idx_l]
            out_c.append(v.g_l is not None and int(st.argmax()) == v.g_l)
        return out_c, top.tolist()

    Pf_r = score_items(S, model, fit_items, what="Wang fit filter")
    fit_ok = [it for k, it in enumerate(fit_items) if Pf_r["ct"][k]]
    Pd, Pt = prep(dev_items), prep(test_items)
    groups = sorted({gk(it) for it in fit_ok}, key=str)
    blocks32 = _Blocks32(model)
    chosen = {}
    for g in groups:
        rng = random.Random(f"{seed}:{g}")
        byrel = defaultdict(list)
        for it in fit_ok:
            if gk(it) == g:
                byrel[it.get("relation")].append(it)
        for rel in byrel:
            rng.shuffle(byrel[rel])
        order = []
        for rank in range(max(len(v) for v in byrel.values())):
            for rel in sorted(byrel, key=str):
                if rank < len(byrel[rel]):
                    order.append((rank, byrel[rel][rank]))
        sumW = {n: None for n in n_range}
        sumb = {n: None for n in n_range}
        cnt = 0
        dks = [k for k, it in enumerate(dev_items) if gk(it) == g]
        best = None
        ms = sorted(m_grid)
        i = 0
        for m in ms:
            while i < len(order) and order[i][0] < m:
                check_time(S, 3.0, "Wang fit")
                for n, W, h, z in wang_item_jacobians(S, model, order[i][1]["prompt"], n_lo, blocks32):
                    if n not in sumW:
                        continue
                    bb = z.float() - W @ h.float()
                    sumW[n] = W.clone() if sumW[n] is None else sumW[n] + W
                    sumb[n] = bb if sumb[n] is None else sumb[n] + bb
                cnt += 1
                i += 1
            if not cnt or not dks:
                continue
            for n in n_range:
                Wn, bn = sumW[n] / cnt, sumb[n] / cnt
                for beta in betas:
                    c, _ = eval_cfg(Pd, dks, Wn, bn, n, beta)
                    acc = float(np.mean(c))
                    if best is None or acc > best["dev_acc"]:
                        best = {"n": n, "m": m, "beta": beta, "dev_acc": acc, "n_fit": cnt,
                                "W": Wn.cpu(), "b": bn.cpu()}
            if i >= len(order):
                break
        if best is not None:
            best["dev_base"] = float(np.mean([Pd["r"]["ct"][k] for k in dks]))
            chosen[g] = best
    rows = []
    for g, cfg in chosen.items():
        ks = [k for k, it in enumerate(test_items) if gk(it) == g]
        if not ks:
            continue
        c, t = eval_cfg(Pt, ks, cfg["W"], cfg["b"], cfg["n"], cfg["beta"])
        for j, k in enumerate(ks):
            it = test_items[k]
            lab = label_text(S, it, "l") or ""
            ptok = tok.decode([t[j]]).strip().lower()
            rows.append({**_meta(it), "group": str(g), "base": float(Pt["r"]["ct"][k]), "shortcut": float(c[j]),
                         "gain": float(c[j]) - float(Pt["r"]["ct"][k]),
                         "prefix_ok": float(bool(ptok) and lab.strip().lower().startswith(ptok))})
    by = defaultdict(list)
    for r in rows:
        by[r["q_lang"]].append(r)
    res = {"cfg": {str(g): {k: _clean(v) for k, v in c.items() if k not in ("W", "b")} for g, c in chosen.items()},
           "by_lang": {lang: {x: boot(rs, x) for x in ("base", "shortcut", "gain", "prefix_ok")}
                       for lang, rs in by.items()}, "n_fit_correct": len(fit_ok), "per": per}
    en = {(r["fact_id"], r.get("world"), r.get("template")): r for r in by.get("en", [])}
    clc = {}
    for lang, rs in by.items():
        if lang == "en":
            continue
        for key in ("base", "shortcut"):
            inter = uni = 0
            for r in rs:
                e = en.get((r["fact_id"], r.get("world"), r.get("template")))
                if e is None:
                    continue
                a, b = bool(e[key]), bool(r[key])
                inter += a and b
                uni += a or b
            clc.setdefault(lang, {})[key] = _f(inter / uni) if uni else None
    res["clc"] = clc
    _dump(S, name, rows)
    return res


# ===================================================================================== ECLeKTic (H11) and LPI
def lpi_rows(S, model, items: List[dict]) -> List[dict]:
    """Rows with lp_gold_l / lp_gold_en / same_label for xl.study.metrics.lpi (LPI = log P(target) - log P(EN))."""
    r = score_items(S, model, items, what="LPI")
    out = []
    for k, it in enumerate(items):
        v = view(S, it)
        same = None
        if v.g_l is not None and v.g_en is not None:
            same = v.cands[v.idx_l[v.g_l]] == v.cands[v.idx_en[v.g_en]]
        out.append({**_meta(it), "lp_gold_l": _f(r["lpt"][k]), "lp_gold_en": _f(r["lpe"][k]), "same_label": same,
                    "correct": bool(r["ct"][k])})
    return out


def eclektic_analysis(S, model, items: List[dict], src_items: List[dict], m2_cfg: Dict,
                      name: Optional[str] = None) -> Dict:
    """ECLeKTic on a base model: facts known only in their source language. M1 and M2 on the target-language
    questions with the SOURCE-language question as the patch source, and LPI."""
    from xl.study import metrics as SM
    m1 = m1_conversion(S, model, items, name=f"{name}_m1" if name else None)
    m2 = m2_decompose(S, model, items, src_items, m2_cfg, m1_rows=m1["rows"], name=f"{name}_m2" if name else None)
    lr = lpi_rows(S, model, items)
    _dump(S, f"{name}_lpi" if name else None, lr)
    by = defaultdict(list)
    for r in lr:
        by[r["q_lang"]].append(r)
    return {"m1": m1["summary"], "m2": m2["summary"], "m2_read_skipped": len(m2["read_skipped"]),
            "lpi": {lang: _clean(SM.lpi(rs)) for lang, rs in by.items()}}


# ===================================================================================== D2 found / unsaid (v5 §4)
D2_TESTS = ("transplant", "entity_read", "lu_say", "steer")
D2_PATCH_TESTS = ("transplant", "transplant_mean", "entity_read")    # placebo = a different entity's source run
D2_FLIP_MAX = 0.05


def _d2_key(r: dict) -> tuple:
    """Join key of a D2 item / battery row: (fact_id, q_lang, template, condition)."""
    t = r.get("template")
    return (_fid(r), _qlang(r), 0 if t is None else t, r.get("condition") or "closed")


def d2_base_rows(S, model, items: List[dict], chunk: int = 256) -> List[dict]:
    """Battery-style rows of one model from ONE scoring pass (score_items): fmt "F3" (the item's target labels) and
    fmt "F4" (the item's found labels: EN; for d2_found_items the training-language labels), each with `correct`.
    Use for d2_labels when the battery rows of a state are not at hand (both worlds: call once per world model)."""
    r = score_items(S, model, items, chunk=chunk, what="D2 base")
    rows = []
    for k, it in enumerate(items):
        m = _meta(it)
        if it.get("found_lang"):
            m["found_lang"] = it["found_lang"]
        rows.append({**m, "fmt": "F3", "correct": bool(r["ct"][k])})
        rows.append({**m, "fmt": "F4", "correct": bool(r["ce"][k]) if r["has_en"][k] else None})
    return rows


def d2_labels(rows: Iterable[dict], f3: str = "F3", f4: str = "F4") -> Dict[tuple, dict]:
    """Behavioural found / unsaid per (fact, language, template, condition) from ranking rows (the battery's rank_rows
    or d2_base_rows; worlds A and B). v5 §4 D2: found = F4 right, PAIRED (the world-A row and the world-B row both
    right); unsaid = found and F3 wrong (paired: not right in both worlds). A key with only one world (native facts:
    world A only) is labelled from that world alone (kind "single"). Per key: kind, f3 (paired F3 right), found,
    unsaid, f3_wrong, f3_w / f4_w ({world: right}) and the item meta."""
    cell, meta = defaultdict(dict), {}
    for r in rows:
        if r.get("fmt") not in (f3, f4) or r.get("correct") is None:
            continue
        k = _d2_key(r)
        cell[k][(r["fmt"], r.get("world"))] = bool(r["correct"])
        meta.setdefault(k, {x: r.get(x) for x in ("fact_id", "entity", "relation", "q_lang", "template", "condition",
                                                  "changed")})
    out = {}
    for k, c in cell.items():
        if all((f, w) in c for f in (f3, f4) for w in ("A", "B")):
            kind, ws = "paired", ["A", "B"]
        else:
            ws = [w for (f, w) in sorted(c, key=str) if f == f3 and (f4, w) in c][:1]
            if not ws:
                continue
            kind = "single"
        f3p = all(c[(f3, w)] for w in ws)
        f4p = all(c[(f4, w)] for w in ws)
        out[k] = {**meta[k], "kind": kind, "f3": f3p, "found": f4p, "unsaid": f4p and not f3p, "f3_wrong": not f3p,
                  "f3_w": {w: c[(f3, w)] for w in ws}, "f4_w": {w: c[(f4, w)] for w in ws}}
    return out


def d2_h1(labels: Dict[tuple, dict], langs: Optional[Sequence[str]] = None, pool_exclude: Sequence[str] = ("en",),
          kind: Optional[str] = None, S=None, name: Optional[str] = None) -> Dict:
    """H1 (v5 §4 D2, behavioural; no forward pass): the unsaid share among F3 failures, per language and pooled over
    the languages not in pool_exclude, with entity-clustered bootstrap CIs (2,000 draws, seed 270129; each (fact,
    language) counts once, averaged within entity). H1 criterion (v4.2 §9): pooled CI lower bound > 0.5. Also the
    found rate, the paired F3 accuracy and the unsaid rate among all items. kind: keep only "paired" / "single"
    labels (None: all). name: dump the label rows (one per fact x language) as <name>."""
    rows = [{**{x: v.get(x) for x in ("fact_id", "entity", "relation", "q_lang", "template", "condition", "kind")},
             "f3": float(v["f3"]), "found": float(v["found"]), "unsaid": float(v["unsaid"]),
             "f3_wrong": float(v["f3_wrong"])} for v in labels.values() if kind is None or v["kind"] == kind]
    langs = list(langs) if langs is not None else sorted({r["q_lang"] for r in rows})
    out = {"by_lang": {}, "n_by_kind": dict(sorted(((k, sum(1 for v in labels.values() if v["kind"] == k))
                                                    for k in {v["kind"] for v in labels.values()})))}
    for lang in langs:
        lr = [r for r in rows if r["q_lang"] == lang]
        fw = [r for r in lr if r["f3_wrong"]]
        out["by_lang"][lang] = {"n": len(lr), "n_f3_wrong": len(fw), "n_unsaid": int(sum(r["unsaid"] for r in lr)),
                                "unsaid_share": boot(fw, "unsaid"), "found_rate": boot(lr, "found"),
                                "f3": boot(lr, "f3"), "unsaid_rate": boot(lr, "unsaid")}
    pool = [r for r in rows if r["q_lang"] in langs and r["q_lang"] not in pool_exclude and r["f3_wrong"]]
    ps = boot(pool, "unsaid")
    out["pooled"] = {"langs": [l for l in langs if l not in pool_exclude], "unsaid_share": ps, "n_f3_wrong": len(pool),
                     "h1_supported": bool(ps["lo"] is not None and ps["lo"] > 0.5)}
    _dump(S, name, rows)
    return out


def d2_found_items(S, q_items: List[dict], label_items: List[dict], found_lang: str) -> List[dict]:
    """Items asking q_items' question with q_items' target labels as F3 and, in the found slot (sem_en / idx_en,
    scored as F4), label_items' TARGET labels (same fact, world and template; pair_source). For T3 on EN questions:
    q_items = EN items, label_items = RU items, found_lang = "ru" (found = the training-language label is ranked
    first). Items without a partner are dropped."""
    out = []
    for it, li in zip(q_items, pair_source(q_items, label_items)):
        if li is None:
            continue
        vq, vl = view(S, it), view(S, li)
        cands, index = [], {}

        def add(c):
            t = tuple(c)
            if t not in index:
                index[t] = len(cands)
                cands.append(list(c))
            return index[t]
        idx_l = [add(vq.cands[i]) for i in vq.idx_l]
        idx_en = [add(vl.cands[i]) for i in vl.idx_l]
        base = {k: v for k, v in it.items() if k not in ("cands", "cands_en", "sem", "sem_l", "idx_l", "sem_en",
                                                         "idx_en", "lab_l", "lab_en")}
        out.append({**base, "cands": cands, "sem_l": list(vq.sem_l), "idx_l": idx_l, "sem_en": list(vl.sem_l),
                    "idx_en": idx_en, "found_lang": found_lang})
    return out


def _d2_grid(lo: int, hi: int, step: int) -> List[int]:
    """Every step-th block from lo, always ending at hi."""
    g = list(range(lo, hi + 1, max(1, step)))
    if g and g[-1] != hi:
        g.append(hi)
    return g


def _d2_dev_entities(entities: Iterable[str], frac: float, seed: int) -> set:
    ents = sorted(set(entities), key=str)
    random.Random(f"{seed}:d2dev").shuffle(ents)
    return set(ents[:int(round(frac * len(ents)))])


def _d2_match(items: List[dict], u: List[int], c: List[int], nu: int, nc: int, tag: str) -> Tuple[List[int], List[int]]:
    """Up to nu unsaid items (seeded shuffle) and up to nc correct items matched to them by relation: cycle through the
    chosen unsaid items, each time taking an unused correct item of the same relation, else any unused one."""
    rng = random.Random(tag)
    u, c = sorted(u), sorted(c)
    rng.shuffle(u)
    rng.shuffle(c)
    u = u[:max(0, nu)]
    nc = min(max(0, nc), len(c))
    by, ptr = defaultdict(list), defaultdict(int)
    for k in c:
        by[items[k].get("relation")].append(k)
    used, out, anyp = set(), [], 0
    while len(out) < nc:
        for k in (u or [None]):
            if len(out) >= nc:
                break
            pick = None
            if k is not None:
                rel = items[k].get("relation")
                lst = by[rel]
                while ptr[rel] < len(lst) and lst[ptr[rel]] in used:
                    ptr[rel] += 1
                if ptr[rel] < len(lst):
                    pick = lst[ptr[rel]]
            if pick is None:
                while anyp < len(c) and c[anyp] in used:
                    anyp += 1
                pick = c[anyp] if anyp < len(c) else None
            if pick is None:
                return u, out
            used.add(pick)
            out.append(pick)
    return u, out


def _d2_choose(grid: List[dict], flip_max: float) -> Tuple[Optional[dict], bool]:
    """v5 §4 D2 layer rule: among configurations whose dev flip rate on correct items is <= flip_max, the one with
    the largest (rescue - flip); ties: smaller flip, then grid order. None passing: the best overall, marked invalid."""
    scored = [g for g in grid if g.get("rescue") is not None]
    valid = [g for g in scored if g.get("flip") is not None and g["flip"] <= flip_max]
    pool = valid or scored
    if not pool:
        return None, False
    best = max(pool, key=lambda g: (g["rescue"] - (g["flip"] or 0.0), -(g["flip"] or 0.0)))
    return best, bool(valid)


def _rand_like(v: torch.Tensor, seed: int, tag: str) -> torch.Tensor:
    """A random direction with v's norm (M9's control: seed + crc32(tag) % 100000)."""
    g = torch.Generator().manual_seed(seed + zlib.crc32(tag.encode()) % 100000)
    r = torch.randn(v.shape[-1], generator=g)
    return r / r.norm() * v.float().norm()


def d2_causal(S, model, items: List[dict], src_items: List[dict], *, arm: str, labels: Optional[Dict] = None,
              src_lang: str = "en", tests: Sequence[str] = D2_TESTS, tv: Optional[Dict] = None,
              dirs: Optional[Dict] = None, grid_step: int = 2, lu_scales: Sequence[float] = (1.0, 2.0),
              steer_alphas: Sequence[float] = (1.0, 2.0, 4.0), mean_langs: Optional[Sequence[str]] = None,
              dev_frac: float = 0.25, n_dev: int = 40, n_test: int = 150, flip_max: float = D2_FLIP_MAX,
              seed: int = SEED, chunk: int = 64, name: Optional[str] = None, return_rows: bool = False) -> Dict:
    """D2 causal tests (v5 §4 D2) on ONE model state (one world): which step fails for the unsaid items.

    items: the ℓ-question ranking items of this world (any languages; items in src_lang are skipped); src_items: the
    source-question items of the same facts, world and template (src_lang = "en"; T3 on EN questions: "ru"; for
    mean_langs also the other languages). labels: d2_labels (paired found / F3); None = single-world labels from this
    pass (native facts). Per item of this world: unsaid = found (paired) and F3 wrong in this world; correct = F3
    right in this world (and paired-right when labels are given). Entities are split dev / test (dev_frac, seeded);
    per language up to n_dev dev items (n_dev // 2 unsaid, the rest correct) and up to n_test unsaid + n_test correct
    test items, the correct items matched to the unsaid ones by relation (_d2_match).

    Tests (each patch replaces or adds at the listed blocks; F3 = target labels is scored as usual):
    - transplant: Dumas et al., ACL 2025 ("Separating Tongue from Thought", arXiv 2411.08745), §4.1-4.2: the residual
      stream of the LAST token of the source prompt after block j replaces the last-token residual of the target
      prompt after the same block j (h_{n_T}^{(j)}(T) = h_{n_S}^{(j)}(S)), one block at a time ("we perform the patching
      at one layer at a time", §4.2); the target forward pass then continues unchanged. Deviations: (1) their prompts
      are 5-shot word-translation prompts ending at the output word's opening quote, ours are the study's chat QA
      prompts ending at the assistant turn; source = the same fact asked in src_lang (the v5 one-liner), not a
      different concept; (2) they read P(concept in language) by summing first-token probabilities over BabelNet
      word sets, we score F3 (summed candidate log-probabilities over the pool, the study's scorer); (3) j is chosen on
      dev by the v5 rule, not swept on test. Their §5 / Fig. 4b variant writes the MEAN of the latents of several
      source prompts (pairwise-distinct languages) at block j AND all later blocks at the concept word's last token;
      our prompts carry no token of the answer concept, so that position does not exist here (the subject tokens are
      the entity read test). mean_langs adds test "transplant_mean": §4.1's position and single block, with §5's mean
      over the source runs in mean_langs (excluding the item's own language).
    - entity_read: the entity-token states of blocks 0..l from the source run replace the item's (read_plan: the
      entity token ids must be identical; others are counted as untestable).
    - lu_say: Lu et al.'s translation difference vector (tv = lu_translation_vectors(per_lang=True); the item
      language's vector, else the pooled one) added at resid_pre[L] of the final position, L in tv's span (0.7N..N-1),
      x lu_scales.
    - steer: M9 language steering, alpha * d_ℓ(block) added at the final position, block in dirs' span (top third),
      x steer_alphas (items whose language has no direction, e.g. EN, are not tested).
    Layer choice (every test, dev): _d2_choose over every grid_step-th block (x scale / alpha), flip <= flip_max.
    Placebo (test items): patch tests = the same patch from a DIFFERENT entity's source run (same relation and world,
    a different gold value, seeded choice; entity_read also needs the same entity-token count); vector tests (whose
    patch has no entity) = a random direction of the same norm (M9's control). placebo = the placebo makes F3 right;
    placebo_donor = it makes F3 the donor's answer. net = rescued - placebo per unsaid item (items with a placebo).
    Statistics: entity-clustered bootstrap CIs (mech.boot -> metrics.boot_mean, 2,000 draws, seed 270129).
    Rows: one per test item and test, dumped as <name> (default d2_<arm>). Returns the JSON-able summary (+ "rows"
    if return_rows). No hidden states are saved."""
    nb = n_blocks(model)
    name = f"d2_{arm}" if name is None else name
    cost = {"item_passes": 0, "capture_prompts": 0}
    pdt = next(model.parameters()).dtype
    tests = [t for t in tests] + (["transplant_mean"] if mean_langs and "transplant_mean" not in tests else [])
    src_main = [s for s in src_items if _qlang(s) == src_lang]
    src = pair_source(items, src_main)
    tgt = [k for k, it in enumerate(items) if _qlang(it) != src_lang]
    base = score_items(S, model, items, what="D2 base") if items else None
    cost["item_passes"] += len(items)
    sb = score_items(S, model, src_main, what="D2 src") if src_main else None
    cost["item_passes"] += len(src_main)
    src_ok = {id(s): bool(sb["ct"][j]) for j, s in enumerate(src_main)}
    skipped, agree, unsaid, correct = defaultdict(int), [], [], []
    for k in tgt:
        it = items[k]
        if src[k] is None:
            skipped["no source item"] += 1
            continue
        ct, ce = bool(base["ct"][k]), bool(base["ce"][k])
        if labels is not None:
            lab = labels.get(_d2_key(it))
            if lab is None:
                skipped["no label"] += 1
                continue
            fw = lab.get("f3_w", {}).get(it.get("world"))
            if fw is not None:
                agree.append(float(fw == ct))
            found, f3ok = bool(lab["found"]), bool(lab["f3"])
        else:
            found, f3ok = ce, ct
        if found and not ct:
            unsaid.append(k)
        elif ct and f3ok:
            correct.append(k)
    langs = sorted({_qlang(items[k]) for k in tgt})
    dev_e = _d2_dev_entities([_ent(items[k]) for k in tgt], dev_frac, seed)
    sets = {"dev": {}, "test": {}}
    counts = {}
    for lang in langs:
        cl = {"unsaid": sum(1 for k in unsaid if _qlang(items[k]) == lang),
              "correct": sum(1 for k in correct if _qlang(items[k]) == lang)}
        for split in ("dev", "test"):
            ind = (lambda k: _ent(items[k]) in dev_e) if split == "dev" else (lambda k: _ent(items[k]) not in dev_e)
            u = [k for k in unsaid if _qlang(items[k]) == lang and ind(k)]
            c = [k for k in correct if _qlang(items[k]) == lang and ind(k)]
            if split == "dev":
                nu = min(len(u), n_dev // 2)
                us, cs = _d2_match(items, u, c, nu, n_dev - nu, f"{seed}:{split}:{lang}")
            else:
                us, cs = _d2_match(items, u, c, n_test, n_test, f"{seed}:{split}:{lang}")
            sets[split][lang] = (us, cs)
            cl[f"{split}_unsaid"], cl[f"{split}_correct"] = len(us), len(cs)
        counts[lang] = cl

    def pick(split, which, elig):
        return [k for lang in langs for k in sets[split][lang][which] if elig(k)]

    def run_set(ks, make, what):
        out = {}
        for c in _chunks(len(ks), chunk):
            kk = [ks[j] for j in c]
            r = score_items(S, model, [items[k] for k in kk], edits=make(kk), what=what)
            cost["item_passes"] += len(kk)
            for j, k in enumerate(kk):
                out[k] = (bool(r["ct"][j]), bool(r["top_en"][j]), int(r["pt"][j]))
        return out

    def cap(prompts, pos, blocks):
        parts = []
        for c in _chunks(len(prompts), 64):
            parts.append(capture(model, [prompts[j] for j in c], S["pad"], [pos[j] for j in c], blocks).to(pdt))
            cost["capture_prompts"] += len(c)
        return torch.cat(parts) if parts else None

    by_rel = defaultdict(list)
    for s in sorted(src_main, key=lambda s: str(_fid(s))):
        by_rel[(s.get("relation"), s.get("world"))].append(s)

    def donor(k, test, need=None):
        it = items[k]
        pool = [s for s in by_rel[(it.get("relation"), it.get("world"))]
                if _ent(s) != _ent(it) and s.get("gold") != it.get("gold") and (need is None or need(k, s))]
        return random.Random(f"{seed}:{test}:{_fid(it)}:{_qlang(it)}").choice(pool) if pool else None

    # ------------------------------------------------------------- test definitions
    T = {}
    every = lambda k: True    # noqa: E731
    if "transplant" in tests and src_main:
        gT = _d2_grid(0, nb - 1, grid_step)
        tix = {id(s): j for j, s in enumerate(src_main)}
        HT = cap([s["prompt"] for s in src_main], [[-1]] * len(src_main), gT)

        def mk_tp(cfg, smap):
            gi, L = gT.index(cfg["layer"]), cfg["layer"]
            return lambda kk: [Edit(L, HT[[tix[id(smap(k))] for k in kk], gi, 0].float(), [-1] * len(kk), "set")]
        T["transplant"] = {"grid": [{"layer": L} for L in gT], "make": mk_tp, "elig": every, "kind": "patch",
                           "need": None}
    if "transplant_mean" in tests and mean_langs:
        gM = _d2_grid(0, nb - 1, grid_step)
        msrc = [s for s in src_items if _qlang(s) in set(mean_langs)]
        HM = cap([s["prompt"] for s in msrc], [[-1]] * len(msrc), gM) if msrc else None
        sib = defaultdict(dict)                                  # (fact, world, template) -> {lang: row of HM}
        for j, s in enumerate(msrc):
            sib[(_fid(s), s.get("world"), s.get("template"))].setdefault(_qlang(s), j)

        def mrows(k, s):
            d = sib.get((_fid(s), s.get("world"), s.get("template"))) or {}
            return [j for lang, j in sorted(d.items()) if lang != _qlang(items[k])]

        def mk_tm(cfg, smap):
            gi, L = gM.index(cfg["layer"]), cfg["layer"]
            return lambda kk: [Edit(L, torch.stack([HM[mrows(k, smap(k)), gi, 0].float().mean(0) for k in kk]),
                                    [-1] * len(kk), "set")]
        T["transplant_mean"] = {"grid": [{"layer": L} for L in gM], "make": mk_tm, "kind": "patch",
                                "elig": lambda k: bool(mrows(k, src[k])), "need": lambda k, s: bool(mrows(k, s))}
    if "entity_read" in tests and src_main:
        gE = _d2_grid(0, nb - 1, grid_step)
        plan, bad = read_plan(S, items, src)
        epos = {id(s): ent_pos(S, s) for s in src_main}
        ok_src = [s for s in src_main if epos[id(s)]]
        skipped["entity_read untestable"] = sum(1 for k in tgt if src[k] is not None and not plan[k]["ok"])
        if ok_src:
            P = max(len(epos[id(s)]) for s in ok_src)
            HE = cap([s["prompt"] for s in ok_src], [_pad(epos[id(s)], P) for s in ok_src], list(range(max(gE) + 1)))
            eix = {id(s): j for j, s in enumerate(ok_src)}

            def mk_er(cfg, smap):
                def make(kk):
                    Pk = max(len(plan[k]["pos"]) for k in kk)
                    tp = [_pad(plan[k]["pos"], Pk) for k in kk]
                    ri = torch.tensor([eix[id(smap(k))] for k in kk])
                    ns = [len(epos[id(smap(k))]) for k in kk]
                    ed = []
                    for l in range(cfg["layer"] + 1):
                        for j in range(Pk):
                            ji = torch.tensor([min(j, n - 1) for n in ns])
                            ed.append(Edit(l, HE[ri, l, ji].float(), [tp[r][j] for r in range(len(kk))], "set"))
                    return ed
                return make
            T["entity_read"] = {"grid": [{"layer": L} for L in gE], "make": mk_er, "kind": "patch",
                                "elig": lambda k: plan[k]["ok"],
                                "need": lambda k, s: bool(epos.get(id(s))) and len(epos[id(s)]) == len(plan[k]["pos"])}
    if "lu_say" in tests and tv is not None:
        lgrid = [{"layer": L, "scale": float(sc)} for L in tv["layers"][::max(1, grid_step)] for sc in lu_scales]

        def mk_lu(cfg, placebo):
            j, L = tv["layers"].index(cfg["layer"]), cfg["layer"]
            vec = {kk: v[j] for kk, v in tv["vec"].items()}
            if placebo:
                vec = {kk: _rand_like(v, seed, f"lu:{kk}:{L}") for kk, v in vec.items()}
            return lambda kk: vec_edits([items[k] for k in kk], L, vec, cfg["scale"])
        T["lu_say"] = {"grid": lgrid, "make": mk_lu, "elig": every, "kind": "vector"}
    if "steer" in tests and dirs is not None:
        DD = dirs["dirs"]
        sgrid = [{"layer": L, "alpha": float(a)} for L in dirs["layers"][::max(1, grid_step)] for a in steer_alphas]

        def mk_st(cfg, placebo):
            j, L = dirs["layers"].index(cfg["layer"]), cfg["layer"]
            vec = {lang: (_rand_like(v[j], seed, f"steer:{lang}:{L}") if placebo else v[j].float())
                   for lang, v in DD.items()}
            return lambda kk: [Edit(L, torch.stack([cfg["alpha"] * vec[_qlang(items[k])] for k in kk]),
                                    [-1] * len(kk), "add")]
        T["steer"] = {"grid": sgrid, "make": mk_st, "elig": lambda k: _qlang(items[k]) in DD, "kind": "vector"}

    # ------------------------------------------------------------- dev choice, test, placebo
    rows, res = [], {}
    for test in tests:
        if test not in T:
            res[test] = {"status": "not run (inputs missing)"}
            continue
        D = T[test]
        dev_u, dev_c = pick("dev", 0, D["elig"]), pick("dev", 1, D["elig"])
        if not dev_u:
            res[test] = {"status": "no dev unsaid items", "n_dev_correct": len(dev_c)}
            continue
        real = (lambda cfg: D["make"](cfg, lambda k: src[k])) if D["kind"] == "patch" else \
            (lambda cfg: D["make"](cfg, False))
        grid = []
        for cfg in D["grid"]:
            check_time(S, 2.0, f"D2 {test}")
            o = run_set(dev_u + dev_c, real(cfg), f"D2 {test} dev")
            resc = float(np.mean([o[k][0] for k in dev_u]))
            flip = float(np.mean([not o[k][0] for k in dev_c])) if dev_c else None
            grid.append({**cfg, "rescue": _f(resc), "flip": _f(flip),
                         "valid": flip is not None and flip <= flip_max})
        chosen, valid = _d2_choose(grid, flip_max)
        cfg = {k: v for k, v in chosen.items() if k not in ("rescue", "flip", "valid")}
        te_u, te_c = pick("test", 0, D["elig"]), pick("test", 1, D["elig"])
        o = run_set(te_u + te_c, real(cfg), f"D2 {test} test")
        if D["kind"] == "patch":
            dmap = {k: donor(k, test, D["need"]) for k in te_u}
            pl_ks = [k for k in te_u if dmap[k] is not None]
            po = run_set(pl_ks, D["make"](cfg, lambda k: dmap[k]), f"D2 {test} placebo")
        else:
            dmap, pl_ks = {}, list(te_u)
            po = run_set(pl_ks, D["make"](cfg, True), f"D2 {test} placebo")
        common = {"arm": arm, "test": test, "valid": valid, **cfg}
        trows = []
        for k in te_u:
            it, (ok, ten, _) = items[k], o[k]
            pl = po.get(k)
            d = dmap.get(k)
            plv = float(pl[0]) if pl is not None else None
            pdon = None
            if pl is not None and d is not None:
                sem = view(S, it).sem_l
                pdon = float(0 <= pl[2] < len(sem) and sem[pl[2]] == d.get("gold"))
            trows.append({**_meta(it), **common, "set": "unsaid", "rescued": float(ok), "to_en": float(ten),
                          "placebo": plv, "placebo_donor": pdon, "donor": _fid(d) if d is not None else None,
                          "net": float(ok) - plv if plv is not None else None,
                          "src_correct": src_ok.get(id(src[k]))})
        for k in te_c:
            ok, ten, _ = o[k]
            trows.append({**_meta(items[k]), **common, "set": "correct", "flipped": float(not ok), "to_en": float(ten)})
        rows += trows
        U = [r for r in trows if r["set"] == "unsaid"]
        C = [r for r in trows if r["set"] == "correct"]
        res[test] = {"status": "ok" if valid else "no valid layer", "valid": valid, "chosen": cfg, "grid": grid,
                     "n_test_unsaid": len(U), "n_test_correct": len(C), "n_placebo": len(pl_ks),
                     "rescue": boot(U, "rescued"), "placebo": boot(U, "placebo"), "net_rescue": boot(U, "net"),
                     "flip": boot(C, "flipped"), "rescue_to_en": boot(U, "to_en"),
                     "placebo_donor": boot(U, "placebo_donor"),
                     "rescue_src_correct": boot([r for r in U if r["src_correct"]], "rescued"),
                     "by_lang": {lang: {"n_unsaid": sum(1 for r in U if r["q_lang"] == lang),
                                        "n_correct": sum(1 for r in C if r["q_lang"] == lang),
                                        "rescue": boot([r for r in U if r["q_lang"] == lang], "rescued"),
                                        "placebo": boot([r for r in U if r["q_lang"] == lang], "placebo"),
                                        "net_rescue": boot([r for r in U if r["q_lang"] == lang], "net"),
                                        "flip": boot([r for r in C if r["q_lang"] == lang], "flipped")}
                                 for lang in langs}}
    _dump(S, name, rows)
    out = {"arm": arm, "src_lang": src_lang, "worlds": sorted({str(items[k].get("world")) for k in tgt}),
           "nb": nb, "langs": langs, "counts": counts, "skipped": dict(skipped),
           "label_agreement": _f(np.mean(agree)) if agree else None, "n_dev_entities": len(dev_e),
           "tests": res, "cost": cost,
           "cfg": {"grid_step": grid_step, "lu_scales": list(lu_scales), "steer_alphas": list(steer_alphas),
                   "mean_langs": list(mean_langs) if mean_langs else None, "dev_frac": dev_frac, "n_dev": n_dev,
                   "n_test": n_test, "flip_max": flip_max, "seed": seed}}
    out = _clean(out)
    if return_rows:
        out["rows"] = rows
    return out


def d2_cost(n_items: int, n_src: int, n_langs: int, nb: int, *, n_dev: int = 40, n_test: int = 150,
            grid_step: int = 2, n_lu: int = 0, lu_scales: int = 2, n_steer: int = 0, steer_alphas: int = 3,
            unsaid_share: float = 0.5, worlds_base: int = 2) -> Dict[str, int]:
    """Upper-bound item-pass count of one d2_causal call (+ the d2_base_rows passes for paired labels): base + source
    passes, dev grid (configs x dev items), test (unsaid + correct + placebo) per test. n_lu / n_steer = the blocks of
    tv / dirs (0 = test not run). One item-pass = one prompt (prefix-shared candidates) through the model."""
    g = len(_d2_grid(0, nb - 1, grid_step))
    cfgs = {"transplant": g, "entity_read": g,
            "lu_say": len(range(0, n_lu, max(1, grid_step))) * lu_scales if n_lu else 0,
            "steer": len(range(0, n_steer, max(1, grid_step))) * steer_alphas if n_steer else 0}
    per_lang_test = n_items / max(1, n_langs)
    tu = min(n_test, int(per_lang_test * unsaid_share)) * n_langs
    tc = min(n_test, int(per_lang_test * (1 - unsaid_share))) * n_langs
    dev = n_dev * n_langs
    out = {"base_labels": worlds_base * (n_items + n_src), "base_causal": n_items + n_src,
           "captures": 2 * n_src}
    for t, c in cfgs.items():
        if c:
            out[f"dev_{t}"] = c * dev
            out[f"test_{t}"] = 2 * tu + tc
    out["total"] = int(sum(out.values()))
    return out


# ===================================================================================== D4 inside the new fact (v5 §4)
D4_LANGS = ("en", "de", "ru", "hi", "zh", "as")


def _silhouette(D: torch.Tensor, lab: Sequence) -> np.ndarray:
    """Per-sample silhouette from a distance matrix (Rousseeuw 1987; sklearn's convention: 0 for a sample alone in its
    cluster): s = (b - a) / max(a, b), a = mean distance to its own cluster, b = smallest mean distance to another."""
    names = sorted(set(lab), key=str)
    if len(names) < 2:
        return np.full(len(lab), np.nan)
    ix = {c: i for i, c in enumerate(names)}
    n = len(lab)
    y = torch.tensor([ix[c] for c in lab])
    D = D.double()
    M = torch.zeros(n, len(names), dtype=D.dtype)
    M[torch.arange(n), y] = 1
    cnt = M.sum(0)
    Sm = D @ M
    nown = cnt[y] - 1
    a = Sm[torch.arange(n), y] / nown.clamp(min=1)
    other = Sm / cnt.clamp(min=1)
    other[torch.arange(n), y] = float("inf")
    b = other.min(1).values
    den = torch.maximum(a, b)
    s = torch.where(den > 0, (b - a) / den.clamp(min=1e-300), torch.zeros_like(a))
    s = torch.where(nown > 0, s, torch.zeros_like(s))
    return s.numpy()


def d4_fact_clustering(S, model, items_by_lang: Dict[str, List[dict]], *, arm: str = "",
                       langs: Optional[Sequence[str]] = None, bridge_layer: Optional[int] = None,
                       pca_fracs: Sequence[Optional[float]] = (0.10, None, 0.90), curve_step: int = 1,
                       m4: bool = True, train_lang: str = "en", probe_layers: Optional[Sequence[int]] = None,
                       centroids=None, item_y: Optional[Dict] = None, require_all: bool = True, seed: int = SEED,
                       name: Optional[str] = None, states: Optional[torch.Tensor] = None,
                       return_rows: bool = False) -> Dict:
    """D4 (v5 §4) on one model state: fact clustering of the final-position states of the same fact asked in
    EN, DE, RU, HI, ZH and AS (items_by_lang: {lang: ranking items of one world, template 0}; native facts on the
    parent: the mLAMA items; languages without items are dropped and listed).
    Per block (every curve_step-th, always the last): states mean-centred over all items (G convention), cosine
    distance; silhouette grouped by fact (s_fact) and grouped by question language (s_lang) = the mean per-sample
    silhouette (sklearn's silhouette_score), with entity-clustered CIs (mech.boot over the per-sample values), the
    diff s_fact - s_lang, the share of items whose nearest other item is the same fact (nn_fact) / the same language
    (nn_lang), and s_fact per language. PCA panels: 2-D coordinates at 10% depth, the bridge peak (None in pca_fracs)
    and 90% depth, with fact, language and gold labels. m4: concept alignment (centroids) and the cross-lingual probe
    (train on train_lang states of half the entities, test the other languages; per-language entity-clustered CIs)
    via m4_geometry on the SAME states (no second forward pass; its PCA panels are skipped). For T3 pass
    train_lang="ru". require_all: keep only facts asked in every language (else facts in >= 2 languages).
    states: (N, nb, d) final_states of the kept items in this function's order (tests). Rows (one per item and curve
    block: s_fact, s_lang, diff, nn_fact, nn_lang) are dumped as <name> (default d4_<arm>); compare arms with
    d4_compare (return_rows adds them to the result as "rows"). One forward pass over the kept items; no hidden
    states are saved."""
    nb = n_blocks(model)
    name = f"d4_{arm}" if name is None else name
    bridge_layer = depth_layer(nb, 0.5) if bridge_layer is None else bridge_layer
    want = list(langs) if langs is not None else list(D4_LANGS)
    use = [l for l in want if items_by_lang.get(l)]
    by = {l: {} for l in use}
    for l in use:
        for it in items_by_lang[l]:
            by[l].setdefault(_fid(it), it)
    allf = set().union(*[set(v) for v in by.values()]) if by else set()
    if require_all:
        facts = sorted(set.intersection(*[set(v) for v in by.values()]) if by else set(), key=str)
    else:
        facts = sorted((f for f in allf if sum(f in v for v in by.values()) >= 2), key=str)
    its = [by[l][f] for f in facts for l in use if f in by[l]]
    out = {"arm": arm, "langs": use, "missing_langs": [l for l in want if l not in use], "n_facts": len(facts),
           "n_items": len(its), "bridge_layer": bridge_layer, "nb": nb}
    if len(facts) < 2 or len(use) < 2:
        out["status"] = "too few facts or languages"
        return _clean(out)
    H = states if states is not None else final_states(S, model, its)
    if H.shape[0] != len(its):
        raise ValueError(f"states rows {H.shape[0]} != items {len(its)}")
    fl, ll = [str(_fid(it)) for it in its], [_qlang(it) for it in its]
    cl = _d2_grid(0, nb - 1, curve_step)
    curves = {k: [] for k in ("layers", "s_fact", "s_lang", "diff", "nn_fact", "nn_lang")}
    cis = {"s_fact": [], "s_lang": [], "diff": []}
    by_lang = {l: [] for l in use}
    rows = []
    for l in cl:
        check_time(S, 1.0, "D4")
        X = F.normalize(_centre(H[:, l].double()), dim=-1)
        Dm = (1.0 - X @ X.T).clamp(min=0.0)
        Dm.fill_diagonal_(0.0)
        sf, sl = _silhouette(Dm, fl), _silhouette(Dm, ll)
        Dn = Dm.clone()
        Dn.fill_diagonal_(float("inf"))
        nn = Dn.argmin(1).tolist()
        lr = []
        for i, it in enumerate(its):
            lr.append({"fact_id": _fid(it), "entity": _ent(it), "relation": it.get("relation"), "q_lang": ll[i],
                       "layer": l, "s_fact": _f(sf[i], 4), "s_lang": _f(sl[i], 4), "diff": _f(sf[i] - sl[i], 4),
                       "nn_fact": float(fl[nn[i]] == fl[i]), "nn_lang": float(ll[nn[i]] == ll[i])})
        rows += lr
        curves["layers"].append(l)
        curves["s_fact"].append(_f(np.mean(sf)))
        curves["s_lang"].append(_f(np.mean(sl)))
        curves["diff"].append(_f(np.mean(sf) - np.mean(sl)))
        curves["nn_fact"].append(_f(np.mean([r["nn_fact"] for r in lr])))
        curves["nn_lang"].append(_f(np.mean([r["nn_lang"] for r in lr])))
        for k in cis:
            cis[k].append(boot(lr, k))
        for lang in use:
            by_lang[lang].append(_f(np.mean([sf[i] for i in range(len(its)) if ll[i] == lang])))
    out["curves"] = curves
    out["curves_ci"] = cis
    out["s_fact_by_lang"] = by_lang
    pl = [bridge_layer if f is None else depth_layer(nb, f) for f in pca_fracs]
    panels = {}
    for l in pl:
        coords, ev = _pca2(H[:, l])
        panels[str(l)] = {"explained": ev, "x": [_f(v, 4) for v in coords[:, 0].tolist()],
                          "y": [_f(v, 4) for v in coords[:, 1].tolist()]}
    out["pca"] = {"layers": pl, "fact": fl, "lang": ll, "gold": [str(it.get("gold")) for it in its], "panels": panels}
    if m4 and train_lang in use:
        ie = [i for i in range(len(its)) if ll[i] == train_lang]
        il = [i for i in range(len(its)) if ll[i] != train_lang]
        try:
            out["m4"] = m4_geometry(S, model, [its[i] for i in ie], [its[i] for i in il], centroids=centroids,
                                    bridge_layer=bridge_layer,
                                    probe_layers=list(probe_layers) if probe_layers is not None else
                                    _d2_grid(0, nb - 1, 2), item_y=item_y, arm=arm, seed=seed,
                                    name=f"{name}_m4" if name else None, states=(H[ie], H[il]), pca_layers=(),
                                    probe_ci=True)
        except Exception as e:  # noqa: BLE001  (the clustering result stands without M4)
            out["m4"] = {"error": repr(e)[:300]}
    _dump(S, name, rows)
    out = _clean(out)
    if return_rows:
        out["rows"] = rows
    return out


def d4_compare(rows_a: List[dict], rows_b: List[dict], layers: Optional[Sequence[int]] = None, key: str = "diff",
               overlap: float = 0.8) -> Dict:
    """Arm a minus arm b of the entity mean of key (d4 rows: s_fact, s_lang, diff, nn_fact) per block. Same entities
    (overlap of the smaller entity set >= `overlap`, e.g. T1 vs T7): paired entity bootstrap on the common entities;
    different facts (native vs taught): two-sample bootstrap (metrics.boot_two_sample). 2,000 draws, seed 270129."""
    from xl.study import metrics as SM
    la, lb = {r["layer"] for r in rows_a}, {r["layer"] for r in rows_b}
    out = {}
    for l in (list(layers) if layers is not None else sorted(la & lb)):
        ta = entity_table([r for r in rows_a if r["layer"] == l], key)
        tb = entity_table([r for r in rows_b if r["layer"] == l], key)
        if not ta or not tb:
            out[str(l)] = {"est": None}
            continue
        ov = len(set(ta) & set(tb)) / max(1, min(len(ta), len(tb)))
        if ov >= overlap:
            r = boot_stat({"a": ta, "b": tb}, lambda m: m["a"] - m["b"], "d")
            r["paired"] = True
        else:
            r = _clean({k: v for k, v in SM.boot_two_sample(ta, tb).items() if k != "samples"})
            r["paired"] = False
        out[str(l)] = r
    return out
