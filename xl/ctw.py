"""Concept-Targeted Writing (CTW), owner instruction v2 (30 Dec 2026): the model-side pieces of Rung 0 and Rung 1.

- score():           closed-set scoring with per-item residual edits in the prompt pass and optional attention knockouts.
- capture():         residual / MLP-input / down_proj-input states at chosen positions and blocks.
- concept latents:   Dumas et al. word-translation prompts (src/prompt_tools.py, prompts_from_df), state after block m.
- optimize_deltas(): MEMIT compute_z (memit/compute_z.py) batched over independent deltas, with the word loss
                     (MEMIT's) or the concept loss (InfoNCE on the block-m state at the final position).
- ctx / rel deltas, R0.6 neuron attribution, mean-ablation of a neuron set.
DECISIONS_LOG.md (30 Dec 2026 12:40 UTC) fixes every choice made here."""
from __future__ import annotations

import ast
import csv
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .modeling import autocast, body_head, layers

TAU = 0.07
SEED = 300101
DUMAS_NAME = {"en": "English", "de": "Deutsch", "ru": "Русский", "fr": "Français", "zh": "中文", "es": "Español",
              "hi": "हिन्दी", "ja": "日本語", "ko": "한국어"}       # Dumas et al. lang2name
M_FRACS = (0.45, 0.55, 0.65)


class _Stop(Exception):
    pass


def _dev(model):
    return next(body_head(model)[1].parameters()).device


def m_candidates(n_blocks: int, L: int) -> List[int]:
    return [m for m in sorted({round(f * n_blocks) for f in M_FRACS}) if L < m < n_blocks]


# ------------------------------------------------------------------ scoring with edits and knockouts
@dataclass
class Edit:
    """Add vecs[item] to (or replace by it) block `layer`'s output at prompt position pos[item] (-1 = final position)."""
    layer: int
    vecs: torch.Tensor              # (n_items, d)
    pos: Sequence[int]
    mode: str = "add"


def _edit_hook(rows, pos, vec, mode):
    def hook(mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        if mode == "add":
            h[rows, pos] = (h[rows, pos].float() + vec).to(h.dtype)
        else:
            h[rows, pos] = vec.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return hook


def _mask_hooks(model, m4):
    return [layer.self_attn.register_forward_pre_hook(
        lambda mod, args, kw, m=m4: (args, {**kw, "attention_mask": m}), with_kwargs=True) for layer in layers(model)]


def _prompt_mask(am: torch.Tensor, knocks: List[Optional[dict]]) -> torch.Tensor:
    """(B, 1, Lp, Lp) bool, True = may attend: causal, real keys, minus each item's knocked (query, key) pairs."""
    B, Lp = am.shape
    causal = torch.tril(torch.ones(Lp, Lp, dtype=torch.bool, device=am.device))
    m = causal[None] & am.bool()[:, None, :]
    for b, kn in enumerate(knocks):
        if kn and kn["q"] and kn["k"]:
            q = torch.tensor(kn["q"], device=am.device)
            k = torch.tensor(kn["k"], device=am.device)
            m[b, q[:, None], k[None, :]] = False
    return m[:, None]


@torch.no_grad()
def score(model, items: List[dict], pad_id: int, edits: Sequence[Edit] = (), knock: Optional[List[dict]] = None,
          prompt_tokens: int = 1 << 16, pair_tokens: int = 1 << 16):
    """Summed log P(cand | prompt) per candidate -> (lp (n, K) FP32 CPU, -inf padded; nt (n, K) token counts).
    Edits act on the prompt pass only (the cache carries them to the answer tokens). knock[item] = {"q": prompt query
    positions, "k": key positions, "tail": bool (the answer tokens are also blocked from k)}."""
    from transformers import DynamicCache
    body, head = body_head(model)
    dev = _dev(model)
    n = len(items)
    K = max(len(it["cands"]) for it in items)
    lp = torch.full((n, K), float("-inf"))
    nt = torch.zeros((n, K), dtype=torch.long)
    for k, it in enumerate(items):
        nt[k, :len(it["cands"])] = torch.tensor([len(c) for c in it["cands"]])
    order = sorted(range(n), key=lambda k: -len(items[k]["prompt"]))
    i = 0
    while i < n:
        Lp = len(items[order[i]]["prompt"])
        chunk = order[i:i + max(1, prompt_tokens // Lp)]
        i += len(chunk)
        B = len(chunk)
        ids = torch.full((B, Lp), pad_id, dtype=torch.long)
        am = torch.zeros((B, Lp), dtype=torch.long)
        plen = []
        for b, k in enumerate(chunk):
            p = items[k]["prompt"]
            ids[b, :len(p)] = torch.tensor(p)
            am[b, :len(p)] = 1
            plen.append(len(p))
        ids, am = ids.to(dev), am.to(dev)
        plen_t = torch.tensor(plen, device=dev)
        rows = torch.arange(B, device=dev)
        ck = torch.tensor(chunk)
        hs = []
        try:
            for e in edits:
                pos = torch.tensor([e.pos[k] if e.pos[k] >= 0 else plen[b] - 1 for b, k in enumerate(chunk)], device=dev)
                hs.append(layers(model)[e.layer].register_forward_hook(
                    _edit_hook(rows, pos, e.vecs[ck].to(dev).float(), e.mode)))
            if knock is not None:
                hs += _mask_hooks(model, _prompt_mask(am, [knock[k] for k in chunk]))
            with autocast():
                out = body(input_ids=ids, attention_mask=am, use_cache=True)
        finally:
            for h in hs:
                h.remove()
        cache = out.past_key_values
        last = out.last_hidden_state[rows, plen_t - 1]
        with torch.autocast(device_type=dev.type, enabled=False):
            lp0 = F.log_softmax(head(last.to(head.weight.dtype)).float(), dim=-1)
        for b, k in enumerate(chunk):
            first = torch.tensor([c[0] for c in items[k]["cands"]], device=dev)
            lp[k, :len(first)] = lp0[b, first].cpu()
        del lp0, out
        pairs = [(b, k, j) for b, k in enumerate(chunk) for j, c in enumerate(items[k]["cands"]) if len(c) > 1]
        r0 = 0
        while r0 < len(pairs):
            Mx, r1 = 0, r0
            while r1 < len(pairs):
                mm = max(Mx, len(items[pairs[r1][1]]["cands"][pairs[r1][2]]) - 1)
                if r1 > r0 and (r1 - r0 + 1) * (mm + Lp) > pair_tokens:
                    break
                Mx = mm
                r1 += 1
            bt = pairs[r0:r1]
            r0 = r1
            P = len(bt)
            ids2 = torch.full((P, Mx), pad_id, dtype=torch.long)
            m2 = torch.zeros((P, Mx), dtype=torch.long)
            pos2 = torch.zeros((P, Mx), dtype=torch.long)
            tg_r, tg_t, tg_id = [], [], []
            for r, (b, k, j) in enumerate(bt):
                c = items[k]["cands"][j]
                ids2[r, :len(c) - 1] = torch.tensor(c[:-1])
                m2[r, :len(c) - 1] = 1
                pos2[r] = plen[b] + torch.arange(Mx)
                for t in range(1, len(c)):
                    tg_r.append(r); tg_t.append(t - 1); tg_id.append(c[t])
            bidx = torch.tensor([b for b, _, _ in bt], device=dev)
            exp = DynamicCache()
            for li, lay in enumerate(cache.layers):
                exp.update(lay.keys.index_select(0, bidx), lay.values.index_select(0, bidx), li)
            full = torch.cat([am.index_select(0, bidx), m2.to(dev)], dim=1)
            hs = []
            if knock is not None:
                pre = am.index_select(0, bidx).bool()[:, None, :].expand(P, Mx, Lp).clone()
                for r, (b, k, j) in enumerate(bt):
                    kn = knock[k]
                    if kn and kn.get("tail") and kn["k"]:
                        pre[r, :, torch.tensor(kn["k"], device=dev)] = False
                tail = torch.tril(torch.ones(Mx, Mx, dtype=torch.bool, device=dev))[None] & m2.to(dev).bool()[:, None, :]
                hs = _mask_hooks(model, torch.cat([pre, tail], dim=2)[:, None])
            try:
                with autocast():
                    h = body(input_ids=ids2.to(dev), attention_mask=full, position_ids=pos2.to(dev),
                             past_key_values=exp, use_cache=True).last_hidden_state
            finally:
                for hk in hs:
                    hk.remove()
            sel = h[torch.tensor(tg_r, device=dev), torch.tensor(tg_t, device=dev)]
            with torch.autocast(device_type=dev.type, enabled=False):
                v = torch.cat([F.log_softmax(head(sel[q:q + 1024].to(head.weight.dtype)).float(), -1)
                               .gather(1, torch.tensor(tg_id[q:q + 1024], device=dev)[:, None])[:, 0]
                               for q in range(0, len(tg_id), 1024)])
            v = v.cpu()
            for q, r in enumerate(tg_r):
                b, k, j = bt[r]
                lp[k, j] += v[q]
            del exp, h
        del cache
    return lp, nt


def rows_from(items: List[dict], lp: torch.Tensor, nt: torch.Tensor, keep: Sequence[str] = ()) -> List[dict]:
    """Prediction rows: argmax over the item's own candidates (summed and length-normalised)."""
    out = []
    for k, it in enumerate(items):
        K = len(it["cands"])
        s, n = lp[k, :K], nt[k, :K].float()
        pred, pred_n = it["sem"][int(s.argmax())], it["sem"][int((s / n).argmax())]
        r = {x: it[x] for x in ("fact_id", "entity", "relation", "changed", "world", "q_lang", "template", "gold")
             if x in it}
        r.update({x: it[x] for x in keep if x in it})
        r.update(pred=pred, correct=pred == it["gold"], correct_norm=pred_n == it["gold"])
        out.append(r)
    return out


# ------------------------------------------------------------------ state capture
@torch.no_grad()
def capture(model, prompts: Sequence[List[int]], pad_id: int, pos: Sequence[Sequence[int]], blocks: Sequence[int],
            site: str = "out", batch_tokens: int = 1 << 16, out_device="cpu") -> torch.Tensor:
    """(N, len(blocks), P, d) FP32 states at pos[i] (P positions per prompt, -1 = final). site: out = block output,
    mlp_in = MLP input (post-attention norm output), down_in = down_proj input (MLP neurons). Stops after max(blocks)."""
    dev = _dev(model)
    body = body_head(model)[0]
    top = max(blocks)
    P = len(pos[0])
    res = None
    got = {}

    def grab(l):
        def h(mod, inp, out=None):
            x = inp[0] if site != "out" else (out[0] if isinstance(out, tuple) else out)
            got[l] = x
            if l == top and site == "out":
                raise _Stop
        return h

    def stopper(mod, inp, out):
        raise _Stop

    hs = []
    for l in blocks:
        lay = layers(model)[l]
        if site == "out":
            hs.append(lay.register_forward_hook(grab(l)))
        elif site == "mlp_in":
            hs.append(lay.mlp.register_forward_pre_hook(lambda m, i, l=l: grab(l)(m, i)))
        else:
            hs.append(lay.mlp.down_proj.register_forward_pre_hook(lambda m, i, l=l: grab(l)(m, i)))
    if site != "out":
        hs.append(layers(model)[top].register_forward_hook(stopper))
    order = sorted(range(len(prompts)), key=lambda k: -len(prompts[k]))
    try:
        i = 0
        while i < len(order):
            Lm = len(prompts[order[i]])
            ch = order[i:i + max(1, batch_tokens // Lm)]
            i += len(ch)
            ids = torch.full((len(ch), Lm), pad_id, dtype=torch.long)
            am = torch.zeros((len(ch), Lm), dtype=torch.long)
            pp = []
            for r, k in enumerate(ch):
                ids[r, :len(prompts[k])] = torch.tensor(prompts[k])
                am[r, :len(prompts[k])] = 1
                pp.append([p if p >= 0 else len(prompts[k]) - 1 for p in pos[k]])
            got.clear()
            try:
                with autocast():
                    body(input_ids=ids.to(dev), attention_mask=am.to(dev))
            except _Stop:
                pass
            rr = torch.arange(len(ch), device=dev)[:, None]
            pt = torch.tensor(pp, device=dev)
            vals = torch.stack([got[l][rr, pt].float() for l in blocks], dim=1)       # (b, nb, P, d)
            if res is None:
                res = torch.zeros((len(prompts),) + tuple(vals.shape[1:]), dtype=torch.float32, device=out_device)
            res[torch.tensor(ch, device=res.device)] = vals.to(res.device)
    finally:
        for h in hs:
            h.remove()
    return res


# ------------------------------------------------------------------ concept latents (Dumas et al.)
def load_dumas(path: str) -> List[Dict[str, str]]:
    """Their data/en/word_translation.csv: one row per English word, the first listed translation per language."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            row = {}
            for k, v in r.items():
                if k == "word_original":
                    continue
                try:
                    x = ast.literal_eval(v)
                except (ValueError, SyntaxError):
                    x = v
                row[k] = x[0] if isinstance(x, list) and x else x
            rows.append(row)
    return rows


def concept_prompt(rows: List[Dict[str, str]], o: str, Y: str, n: int = 5) -> str:
    """prompts_from_df(input_lang="en", target_lang=Y, n=5): five few-shot lines, then the query cut after the opening quote."""
    rng = random.Random(f"{SEED}:{o}:{Y}")
    pool = [r for r in rows if r.get("en") and r.get(Y) and r["en"].lower() != o.lower()]
    fs = rng.sample(pool, n)
    src, tgt = DUMAS_NAME["en"] + ": ", DUMAS_NAME[Y] + ": "
    s = "".join(f'{src}"{r["en"]}" - {tgt}"{r[Y]}"\n' for r in fs)
    return s + f'{src}"{o}" - {tgt}"'


@torch.no_grad()
def concept_latents(model, tok, rows, values: Dict[str, List[str]], langs: Sequence[str], blocks: Sequence[int]):
    """{rel: (len(langs), len(blocks), V, d)} raw latents: block outputs at the last position of each prompt."""
    keys, prompts = [], []
    for rel, vals in values.items():
        for a, Y in enumerate(langs):
            for v, o in enumerate(vals):
                keys.append((rel, a, v))
                prompts.append(tok(concept_prompt(rows, o, Y))["input_ids"])
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    st = capture(model, prompts, pad, [[-1]] * len(prompts), blocks)[:, :, 0]            # (N, nb, d)
    out = {rel: torch.zeros((len(langs), len(blocks), len(vals), st.shape[-1])) for rel, vals in values.items()}
    for (rel, a, v), x in zip(keys, st):
        out[rel][a, :, v] = x
    return out, prompts


def concept_targets(raw: Dict[str, torch.Tensor], lang_idx: Sequence[int]) -> Dict[str, torch.Tensor]:
    """c(o) = mean over the chosen target languages, centred on the relation's pool -> {rel: (nb, V, d)}."""
    out = {}
    for rel, x in raw.items():
        c = x[list(lang_idx)].mean(0)
        out[rel] = c - c.mean(dim=1, keepdim=True)
    return out


def infonce(h: torch.Tensor, mu: torch.Tensor, C: torch.Tensor, valid: torch.Tensor, gold: torch.Tensor,
            tau: float = TAU) -> torch.Tensor:
    """Per-row CE of logits cos(h - mu, C[v]) / tau over the valid pool entries. h (B, d); C (B, V, d); valid (B, V)."""
    dt = torch.float64 if torch.float64 in (h.dtype, C.dtype) else torch.float32
    z = F.normalize(h.to(dt) - mu.to(dt), dim=-1)
    logits = torch.einsum("bd,bvd->bv", z, F.normalize(C.to(dt), dim=-1)) / tau
    logits = logits.masked_fill(~valid, float("-inf"))
    return F.cross_entropy(logits, gold, reduction="none")


# ------------------------------------------------------------------ batched MEMIT compute_z
@dataclass
class VSpec:
    """Rewriting and KL prompts for a set of independent deltas ("problems")."""
    prompts: List[List[int]]            # rewriting prompts (word: question prompt + answer tokens[:-1])
    ent: List[int]                      # entity last token per prompt
    prob: List[int]                     # problem per prompt
    w: List[float]                      # per-prompt weight: 1 / (prompts of its fact) -> sum over facts of the mean
    kl_prompts: List[List[int]]         # one "{E} is a" prompt per problem
    kl_ent: List[int]
    ans_start: Optional[List[int]] = None     # word: index of the first answer token
    ans: Optional[List[List[int]]] = None     # word: answer token ids (label + end-of-turn)
    rel: Optional[List[int]] = None           # concept: relation index per prompt
    gold: Optional[List[int]] = None          # concept: gold value index within the relation's pool


class _PrefixKV:
    """Shared-prefix keys/values for blocks above L (they do not depend on delta)."""
    def __init__(self, kv: Dict[int, tuple], B: int):
        self.kv, self.B = kv, B

    def update(self, k, v, layer_idx, *a, **kw):
        pk, pv = self.kv[layer_idx]
        return (torch.cat([pk.expand(self.B, -1, -1, -1), k], dim=2),
                torch.cat([pv.expand(self.B, -1, -1, -1), v], dim=2))


def _run_upper(model, h, am_suf, P, kv, lo, hi):
    """Blocks lo..hi on suffix states h (B, S, d) at positions P.., attending to the shared prefix (kv) and causally."""
    body = body_head(model)[0]
    B, S, _ = h.shape
    dev = h.device
    pos = (P + torch.arange(S, device=dev))[None].expand(B, S)
    tri = torch.tril(torch.ones(S, S, dtype=torch.bool, device=dev))[None] & am_suf.bool()[:, None, :]
    m4 = torch.cat([torch.ones((B, S, P), dtype=torch.bool, device=dev), tri], dim=2)[:, None] if P else tri[:, None]
    pe = body.rotary_emb(h, pos)
    cache = _PrefixKV(kv, B) if P else None
    for l in range(lo, hi + 1):
        o = layers(model)[l](h, attention_mask=m4, position_ids=pos, past_key_values=cache, use_cache=False,
                             position_embeddings=pe)
        h = o[0] if isinstance(o, tuple) else o
    return h


def _lcp(seqs: Sequence[List[int]]) -> int:
    n = min(len(s) for s in seqs)
    for i in range(n):
        t = seqs[0][i]
        if any(s[i] != t for s in seqs):
            return i
    return n


@torch.no_grad()
def _suffix_states(model, prompts, pad_id, P, L, batch_tokens=1 << 16):
    """Block-L outputs for positions P.. of every prompt -> (N, S, d) in the model's compute dtype, suffix mask (N, S)."""
    dev = _dev(model)
    body = body_head(model)[0]
    S = max(len(p) for p in prompts) - P
    st, am_s = None, torch.zeros((len(prompts), S), dtype=torch.long, device=dev)
    got = {}

    def hook(mod, inp, out):
        got["h"] = out[0] if isinstance(out, tuple) else out
        raise _Stop
    hk = layers(model)[L].register_forward_hook(hook)
    try:
        order = sorted(range(len(prompts)), key=lambda k: -len(prompts[k]))
        i = 0
        while i < len(order):
            Lm = len(prompts[order[i]])
            ch = order[i:i + max(1, batch_tokens // Lm)]
            i += len(ch)
            ids = torch.full((len(ch), Lm), pad_id, dtype=torch.long)
            am = torch.zeros((len(ch), Lm), dtype=torch.long)
            for r, k in enumerate(ch):
                ids[r, :len(prompts[k])] = torch.tensor(prompts[k])
                am[r, :len(prompts[k])] = 1
            try:
                with autocast():
                    body(input_ids=ids.to(dev), attention_mask=am.to(dev))
            except _Stop:
                pass
            h = got["h"]
            if st is None:
                st = torch.zeros((len(prompts), S, h.shape[-1]), dtype=h.dtype, device=dev)
            idx = torch.tensor(ch, device=dev)
            w = Lm - P
            st[idx, :w] = h[:, P:]
            am_s[idx, :w] = am[:, P:].to(dev)
    finally:
        hk.remove()
    return st, am_s


@torch.no_grad()
def _prefix_kv(model, prefix: List[int], lo: int, hi: int) -> Dict[int, tuple]:
    if not prefix:
        return {}
    dev = _dev(model)
    with autocast():
        c = body_head(model)[0](input_ids=torch.tensor([prefix], device=dev), use_cache=True).past_key_values
    return {l: (c.layers[l].keys, c.layers[l].values) for l in range(lo, hi + 1)}


def optimize_deltas(model, spec: VSpec, pad_id: int, L: int, hp: Dict, loss: str = "word", m: Optional[int] = None,
                    C: Optional[torch.Tensor] = None, Cvalid: Optional[torch.Tensor] = None,
                    mu: Optional[torch.Tensor] = None, tau: float = TAU, chunk_tokens: int = 1 << 14, log=print) -> Dict:
    """MEMIT compute_z for many independent deltas at once (one per problem). loss="word": MEMIT's NLL of the answer
    tokens; loss="concept": InfoNCE of the block-m state at the final position against the relation's concept targets
    C (n_rel, V, d) with mask Cvalid (n_rel, V). Returns {"delta", "init" (n_prob, d) FP32, "trace": per-step losses}."""
    from .modeling import train_attention
    body, head = body_head(model)
    dev = _dev(model)
    n_layers = len(layers(model))
    top = n_layers - 1 if loss == "word" else m
    assert loss in ("word", "concept") and top > L
    n_prob = len(spec.kl_prompts)
    P = _lcp(spec.prompts)
    P = min(P, min(spec.ent))                     # the entity is never in the shared prefix
    if loss == "word":
        P = min(P, min(spec.ans_start) - 1)
    else:
        P = min(P, min(len(p) for p in spec.prompts) - 1)
    hL, amS = _suffix_states(model, spec.prompts, pad_id, P, L)
    kv = _prefix_kv(model, spec.prompts[0][:P], L + 1, top)
    kL, amK = _suffix_states(model, spec.kl_prompts, pad_id, 0, L)
    prob = torch.tensor(spec.prob, device=dev)
    first = {}
    for r, p in enumerate(spec.prob):
        first.setdefault(p, r)
    init = torch.stack([hL[first[p], spec.ent[first[p]] - P].float() for p in range(n_prob)])
    init_n = init.norm(dim=-1)
    w = torch.tensor(spec.w, device=dev, dtype=torch.float32)
    ent_s = torch.tensor(spec.ent, device=dev) - P

    def kl_logp(D):
        rows = torch.arange(n_prob, device=dev)
        h = kL.clone()
        h[rows, torch.tensor(spec.kl_ent, device=dev)] = (h[rows, torch.tensor(spec.kl_ent, device=dev)].float()
                                                          + D).to(h.dtype)
        with autocast():
            o = _run_upper(model, h, amK, 0, {}, L + 1, n_layers - 1)
            o = body.norm(o[rows, torch.tensor(spec.kl_ent, device=dev)])
        return F.log_softmax(head(o.to(head.weight.dtype)).float(), dim=-1)

    with torch.no_grad():
        kl_init = torch.cat([kl_logp(torch.zeros((n_prob, init.shape[1]), device=dev))])
    D = torch.zeros_like(init, requires_grad=True)
    opt = torch.optim.Adam([D], lr=float(hp["v_lr"]))
    done = torch.zeros(n_prob, dtype=torch.bool, device=dev)
    keep = torch.zeros_like(init)
    trace = []
    order = sorted(range(len(spec.prompts)), key=lambda k: -len(spec.prompts[k]))
    steps = int(hp["v_num_grad_steps"])
    with train_attention():
        for it in range(steps):
            opt.zero_grad(set_to_none=True)
            task = torch.zeros(n_prob, device=dev)
            dl = done.tolist()
            act = [k for k in order if not dl[spec.prob[k]]]     # finished problems are frozen (MEMIT stops at 5e-2)
            i = 0
            while i < len(act):
                S = len(spec.prompts[act[i]]) - P
                ch = act[i:i + max(1, chunk_tokens // max(S, 1))]
                i += len(ch)
                idx = torch.tensor(ch, device=dev)
                h = hL[idx, :S].clone()
                rr = torch.arange(len(ch), device=dev)
                h[rr, ent_s[idx]] = (h[rr, ent_s[idx]].float() + D[prob[idx]]).to(h.dtype)
                with autocast():
                    o = _run_upper(model, h, amS[idx, :S], P, kv, L + 1, top)
                if loss == "word":
                    lr_, lt, lid = [], [], []
                    for r, k in enumerate(ch):
                        a0 = spec.ans_start[k] - P
                        for t, tid in enumerate(spec.ans[k]):
                            lr_.append(r); lt.append(a0 - 1 + t); lid.append(tid)
                    sel = body.norm(o[torch.tensor(lr_, device=dev), torch.tensor(lt, device=dev)])
                    lps = F.log_softmax(head(sel.to(head.weight.dtype)).float(), -1).gather(
                        1, torch.tensor(lid, device=dev)[:, None])[:, 0]
                    per = torch.zeros(len(ch), device=dev).index_add(0, torch.tensor(lr_, device=dev), -lps)
                    per = per / torch.tensor([len(spec.ans[k]) for k in ch], device=dev, dtype=torch.float32)
                else:
                    fin = torch.tensor([len(spec.prompts[k]) - 1 - P for k in ch], device=dev)
                    rel = torch.tensor([spec.rel[k] for k in ch], device=dev)
                    per = infonce(o[rr, fin], mu, C[rel], Cvalid[rel], torch.tensor([spec.gold[k] for k in ch], device=dev), tau)
                contrib = per * w[idx]
                part = torch.zeros(n_prob, device=dev).index_add(0, prob[idx], contrib)
                if it < steps - 1:
                    part.sum().backward()
                task = task + part.detach()
                del o, h
            with torch.set_grad_enabled(it < steps - 1):
                kl = F.kl_div(kl_init, kl_logp(D), log_target=True, reduction="none").sum(-1)       # (n_prob,)
                wd = float(hp["v_weight_decay"]) * (D.norm(dim=-1) / init_n ** 2)
                extra = float(hp["kl_factor"]) * kl + wd
                if it < steps - 1:
                    extra.sum().backward()
            tot = task + extra.detach()
            trace.append({"it": it, "task": float(task.mean()), "kl": float(kl.detach().mean()),
                          "wd": float(wd.detach().mean()), "loss": float(tot.mean()),
                          "done": int((done | (tot < 5e-2)).sum())})
            newly = (tot < 5e-2) & ~done
            keep[newly] = D.detach()[newly]
            done |= newly
            if it == steps - 1 or bool(done.all()):
                break
            opt.step()
            with torch.no_grad():
                mx = float(hp["clamp_norm_factor"]) * init_n
                nrm = D.norm(dim=-1)
                over = nrm > mx
                D[over] = D[over] * (mx[over] / nrm[over])[:, None]
                D[done] = keep[done]
            if log and (it % 5 == 0 or it == steps - 2):
                log(f"  delta[{loss}] it {it}: loss {trace[-1]['loss']:.4f} task {trace[-1]['task']:.4f} "
                    f"kl {trace[-1]['kl']:.4f} done {trace[-1]['done']}/{n_prob}")
    return {"delta": D.detach().float(), "init": init.detach(), "trace": trace, "prefix_len": P}


# ------------------------------------------------------------------ attribution and neuron ablation
def attribution(model, items: List[dict], pad_id: int, blocks: Sequence[int], batch: int = 32) -> torch.Tensor:
    """(len(blocks), d_ff) mean over items of a * d log P(gold continuation) / d a for the MLP neurons (down_proj input)
    at item["sub_pos"]. items: prompt, gold_ids (object tokens), sub_pos. Gradients flow from a leaf on the embeddings."""
    from .modeling import train_attention
    body, head = body_head(model)
    dev = _dev(model)
    acc = None
    acts = {}

    def keep(l):
        def h(m, i):
            acts[l] = i[0]
        return h
    kh = [layers(model)[l].mlp.down_proj.register_forward_pre_hook(keep(l)) for l in blocks]
    try:
        with train_attention(), torch.enable_grad():
            for b0 in range(0, len(items), batch):
                its = items[b0:b0 + batch]
                seqs = [it["prompt"] + it["gold_ids"][:-1] for it in its]
                Lm = max(len(s) for s in seqs)
                ids = torch.full((len(its), Lm), pad_id, dtype=torch.long)
                am = torch.zeros((len(its), Lm), dtype=torch.long)
                for r, s in enumerate(seqs):
                    ids[r, :len(s)] = torch.tensor(s)
                    am[r, :len(s)] = 1
                ids, am = ids.to(dev), am.to(dev)
                emb = body.embed_tokens(ids).detach().requires_grad_(True)
                acts.clear()
                with autocast():
                    hh = body(inputs_embeds=emb, attention_mask=am).last_hidden_state
                tr, tt, ti = [], [], []
                for r, it in enumerate(its):
                    p0 = len(it["prompt"])
                    for t, tid in enumerate(it["gold_ids"]):
                        tr.append(r); tt.append(p0 - 1 + t); ti.append(tid)
                sel = body.norm(hh[torch.tensor(tr, device=dev), torch.tensor(tt, device=dev)])
                lpv = F.log_softmax(head(sel.to(head.weight.dtype)).float(), -1).gather(
                    1, torch.tensor(ti, device=dev)[:, None]).sum()
                g = torch.autograd.grad(lpv, [acts[l] for l in blocks])
                rr = torch.arange(len(its), device=dev)
                sp = torch.tensor([it["sub_pos"] for it in its], device=dev)
                a = torch.stack([acts[l][rr, sp].detach().float() * g[j][rr, sp].float() for j, l in enumerate(blocks)], 1)
                s = a.sum(0)
                acc = s if acc is None else acc + s
                del hh, g, emb
    finally:
        for h in kh:
            h.remove()
    return acc / len(items)


class NeuronAblation:
    """Mean-ablation: the chosen MLP neurons (down_proj input units) of each block are set to their mean activation."""
    def __init__(self, model, sel: Dict[int, torch.Tensor], means: Dict[int, torch.Tensor]):
        self.model, self.sel, self.means, self.hs = model, sel, means, []

    def __enter__(self):
        for l, idx in self.sel.items():
            if len(idx) == 0:
                continue
            mu = self.means[l]

            def pre(mod, inp, idx=idx, mu=mu):
                x = inp[0].clone()
                x[..., idx.to(x.device)] = mu[idx].to(x.device, x.dtype)
                return (x,) + tuple(inp[1:])
            self.hs.append(layers(self.model)[l].mlp.down_proj.register_forward_pre_hook(pre))
        return self

    def __exit__(self, *a):
        for h in self.hs:
            h.remove()
        self.hs = []
