"""Part D (owner instruction 30 Dec 2026): Reading-Slot Memory diagnosis.

A bank of slots. Each slot holds a key (stored pre-RoPE, re-rotated at its bank position) and a value for every KV head,
at the blocks of a window W. Every prompt and answer position attends to the bank at the blocks in W, in addition to its
causal context; slots attend to nothing. Implemented by wrapping the model's SDPA attention function (generic for the
Qwen2 and Llama attention classes, which both call ALL_ATTENTION_FUNCTIONS["sdpa"] with post-RoPE keys).

Positions:
  SEQ  the bank is a prefix: its tokens sit at positions 0..M-1, the prompt starts at M.
  PAR  each fact keeps its own offsets and ends right before the prompt: fact i at [P0 - n_i, P0), P0 = max n_i;
       facts do not see each other (slots never attend to anything).

Also: exact slots (the frozen model's own pre-RoPE keys / values of the fact tokens), a scorer with the memory active
in the prompt pass and in the candidate pass (same rule as Phase 1: summed continuation log-probability), greedy
decoding and token NLL with memory, and the D2 window condition for xl.dossier.tail_score.
Conventions: block l = decoder layer l (0-based)."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .dossier import Cond, rows_from
from .modeling import EVAL_SYSTEM, _head_logprobs, autocast, body_head, im_end_id, layers


# ---------------------------------------------------------------- attention wrapper
class _State:
    bank: Optional["Bank"] = None
    rows: Optional[torch.Tensor] = None          # (B,) bank row of each batch row
    capture: Optional[Dict[int, torch.Tensor]] = None   # tests: post-RoPE keys per block


_S = _State()
_ORIG = None


def install(model=None):
    """Wraps ALL_ATTENTION_FUNCTIONS['sdpa'] once (idempotent); the model must use the sdpa implementation."""
    global _ORIG
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    if _ORIG is None:
        _ORIG = ALL_ATTENTION_FUNCTIONS["sdpa"]
        ALL_ATTENTION_FUNCTIONS["sdpa"] = _mem_sdpa
    if model is not None:
        impl = body_head(model)[0].config._attn_implementation
        assert impl == "sdpa", f"memory attention needs attn_implementation='sdpa', got {impl}"


def _bool_mask(attention_mask, B, T, Tk, dev):
    if attention_mask is None:
        return torch.ones(T, Tk, dtype=torch.bool, device=dev).tril(Tk - T)[None, None].expand(B, 1, T, Tk)
    m = attention_mask[..., :Tk]
    if m.dtype != torch.bool:
        m = m > torch.finfo(m.dtype).min / 2
    return m.expand(B, 1, T, Tk)


def _mem_sdpa(module, query, key, value, attention_mask, **kw):
    l = getattr(module, "layer_idx", None)
    if _S.capture is not None:
        _S.capture[l] = key.detach().clone()
    bank = _S.bank
    if bank is None or l not in bank.k or bank.M == 0:
        return _ORIG(module, query, key, value, attention_mask, **kw)
    B, _, T, _ = query.shape
    Tk = key.shape[2]
    rows = _S.rows
    bk, bv, bm = bank.k[l], bank.v[l], bank.mask
    if bk.shape[0] == 1:
        bk, bv, bm = bk.expand(B, -1, -1, -1), bv.expand(B, -1, -1, -1), bm.expand(B, -1)
    else:
        bk, bv, bm = bk.index_select(0, rows), bv.index_select(0, rows), bm.index_select(0, rows)
    am = _bool_mask(attention_mask, B, T, Tk, query.device)
    full = torch.cat([bm[:, None, None, :].expand(B, 1, T, bank.M), am], dim=-1)
    k2 = torch.cat([bk.to(key.dtype), key], dim=2)
    v2 = torch.cat([bv.to(value.dtype), value], dim=2)
    kw.pop("is_causal", None)
    return _ORIG(module, query, k2, v2, full, is_causal=False, **kw)


@contextlib.contextmanager
def mem_ctx(bank: Optional["Bank"], rows: Optional[torch.Tensor]):
    prev = (_S.bank, _S.rows)
    _S.bank, _S.rows = bank, rows
    try:
        yield
    finally:
        _S.bank, _S.rows = prev


@contextlib.contextmanager
def capture_keys():
    _S.capture = {}
    try:
        yield _S.capture
    finally:
        _S.capture = None


# ---------------------------------------------------------------- slots
def head_shape(model) -> Tuple[int, int]:
    cfg = body_head(model)[0].config
    hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return cfg.num_key_value_heads, hd


def n_layers(model) -> int:
    return len(layers(model))


def chat_text(tok, user: str, gen_prompt: bool = False) -> str:
    msgs = [{"role": "system", "content": EVAL_SYSTEM}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen_prompt)


def span_tokens(tok, full: str, a: int, b: int) -> Tuple[List[int], List[int]]:
    """(ids of `full`, indices of the tokens overlapping characters [a, b) of `full`)."""
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    pos = [k for k, (s, e) in enumerate(enc["offset_mapping"]) if s < b and e > a]
    assert pos, "empty span"
    return list(enc["input_ids"]), pos


def standalone_fact(tok, text: str, c0: int = 0, c1: Optional[int] = None) -> Tuple[List[int], List[int]]:
    """The fact text alone as a user turn with the eval wrapper; span = characters [c0, c1) of the text
    (entity to end of value)."""
    full = chat_text(tok, text)
    u0 = full.index(text)
    return span_tokens(tok, full, u0 + c0, u0 + (len(text) if c1 is None else c1))


@torch.no_grad()
def capture_kv(model, seqs: Sequence[List[int]], spans: Sequence[List[int]], pad_id: int,
               batch_tokens: int = 1 << 16, keep: Optional[Sequence[int]] = None
               ) -> List[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]:
    """Frozen forward over each sequence; returns per sequence {block: (pre-RoPE keys, values)} at its span tokens,
    each (n_span, n_kv_heads, head_dim), kept on the model device in the model dtype."""
    body, head = body_head(model)
    dev = next(head.parameters()).device
    nkv, hd = head_shape(model)
    out: List[Optional[Dict]] = [None] * len(seqs)
    order = sorted(range(len(seqs)), key=lambda k: -len(seqs[k]))
    i = 0
    while i < len(order):
        L = len(seqs[order[i]])
        chunk = []
        while i < len(order) and (not chunk or (len(chunk) + 1) * L <= batch_tokens):
            chunk.append(order[i]); i += 1
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), L), dtype=torch.long)
        for b, k in enumerate(chunk):
            ids[b, :len(seqs[k])] = torch.tensor(seqs[k]); mask[b, :len(seqs[k])] = 1
        got: Dict[Tuple[int, str], torch.Tensor] = {}
        hs = []
        for li, layer in enumerate(layers(model)):
            for nm in ("k", "v"):
                mod = getattr(layer.self_attn, f"{nm}_proj")
                hs.append(mod.register_forward_hook(lambda m, a, o, li=li, nm=nm: got.__setitem__((li, nm), o)))
        try:
            with autocast():
                body(input_ids=ids.to(dev), attention_mask=mask.to(dev), use_cache=False)
        finally:
            for h in hs:
                h.remove()
        for b, k in enumerate(chunk):
            sp = torch.tensor(spans[k], device=dev)
            out[k] = {li: (got[(li, "k")][b].index_select(0, sp).view(len(spans[k]), nkv, hd),
                           got[(li, "v")][b].index_select(0, sp).view(len(spans[k]), nkv, hd))
                      for li in (keep if keep is not None else range(len(layers(model))))}
        del got
    return out


def rotate(model, kpre: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """(n, nkv, hd) pre-RoPE keys -> (nkv, n, hd) keys rotated at positions pos (the model's own rotary embedding,
    FP32)."""
    body = body_head(model)[0]
    x = kpre.float().permute(1, 0, 2)[None]                         # (1, nkv, n, hd)
    cos, sin = body.rotary_emb(x, pos[None].to(kpre.device))        # (1, n, hd)
    cos, sin = cos.float()[:, None], sin.float()[:, None]
    h = x.shape[-1] // 2
    rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return (x * cos + rot * sin)[0]


@dataclass
class Bank:
    k: Dict[int, torch.Tensor]        # block -> (R, nkv, M, hd) rotated keys
    v: Dict[int, torch.Tensor]        # block -> (R, nkv, M, hd)
    mask: torch.Tensor                # (R, M) bool, False = padding
    offset: torch.Tensor              # (R,) long: position of the first prompt token
    M: int
    meta: Dict

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for d in (self.k, self.v) for t in d.values())


def build_bank(model, rows: Sequence[Sequence[Dict[int, Tuple[torch.Tensor, torch.Tensor]]]], window: Sequence[int],
               scheme: str = "SEQ", dtype=None) -> Bank:
    """rows[r] = the facts (capture_kv outputs) of bank row r, in bank order."""
    assert scheme in ("SEQ", "PAR")
    nkv, hd = head_shape(model)
    dev = next(body_head(model)[1].parameters()).device
    dtype = dtype or next(body_head(model)[1].parameters()).dtype
    lens = [[next(iter(f.values()))[0].shape[0] for f in row] for row in rows]
    M = max([sum(x) for x in lens] + [0])
    R = len(rows)
    mask = torch.zeros((R, M), dtype=torch.bool, device=dev)
    offset = torch.zeros(R, dtype=torch.long, device=dev)
    K = {l: torch.zeros((R, nkv, M, hd), dtype=dtype, device=dev) for l in window}
    V = {l: torch.zeros((R, nkv, M, hd), dtype=dtype, device=dev) for l in window}
    for r, row in enumerate(rows):
        P0 = max(lens[r]) if lens[r] else 0
        c = 0
        for f, n in zip(row, lens[r]):
            pos = torch.arange(c, c + n) if scheme == "SEQ" else torch.arange(P0 - n, P0)
            for l in window:
                kp, vv = f[l]
                K[l][r, :, c:c + n] = rotate(model, kp, pos.to(dev)).to(dtype)
                V[l][r, :, c:c + n] = vv.permute(1, 0, 2).to(dtype)
            mask[r, c:c + n] = True
            c += n
        offset[r] = c if scheme == "SEQ" else P0
    return Bank(K, V, mask, offset, M, {"scheme": scheme, "window": list(window), "rows": R})


# ---------------------------------------------------------------- scoring with memory
@torch.no_grad()
def mem_score(model, tok, items: List[dict], bank: Optional[Bank] = None, item_row: Optional[Sequence[int]] = None,
              prefix_tokens: int = 1 << 17, tail_tokens: int = 1 << 15, kv_budget: int = 1 << 19,
              keep_lp: bool = False) -> List[dict]:
    """Phase 1 rule (argmax of summed continuation log-prob) with the bank active everywhere. Prefix = prompt[:-1]
    (positions offset..), tail = [prompt[-1]] + cand[:-1] on the prefix cache. bank=None = the plain model."""
    from transformers import DynamicCache
    body, head = body_head(model)
    dev = next(head.parameters()).device
    pad = tok.pad_token_id
    offs = np.cumsum([0] + [len(it["cands"]) for it in items])
    lp = torch.zeros(int(offs[-1]), dtype=torch.float32, device=dev)
    nt = torch.tensor([len(c) for it in items for c in it["cands"]])
    row_of = torch.tensor(list(item_row) if item_row is not None else [0] * len(items), device=dev)
    base_off = bank.offset if bank is not None else torch.zeros(1, dtype=torch.long, device=dev)
    order = sorted(range(len(items)), key=lambda k: -len(items[k]["prompt"]))
    clen = lambda pr: len(items[pr[1]]["cands"][pr[2]])
    Mb = bank.M if bank is not None else 0                    # every query row also holds the bank's keys / values
    i = 0
    while i < len(order):
        Lp = len(items[order[i]]["prompt"]) - 1
        chunk = []
        while i < len(order) and (not chunk or (len(chunk) + 1) * (Lp + Mb) <= prefix_tokens):
            chunk.append(order[i]); i += 1
        B = len(chunk)
        ids = torch.full((B, Lp), pad, dtype=torch.long)
        mask = torch.zeros((B, Lp), dtype=torch.long)
        plen = []
        for b, k in enumerate(chunk):
            p = items[k]["prompt"][:-1]
            ids[b, :len(p)] = torch.tensor(p); mask[b, :len(p)] = 1; plen.append(len(p) + 1)
        ids, mask = ids.to(dev), mask.to(dev)
        rows = row_of[torch.tensor(chunk, device=dev)]
        off = base_off.index_select(0, rows) if base_off.numel() > 1 else base_off.expand(B)
        pos = off[:, None] + torch.arange(Lp, device=dev)[None]
        with mem_ctx(bank, rows), autocast():
            cache = body(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True).past_key_values
        pairs = [(b, k, j) for b, k in enumerate(chunk) for j in range(len(items[k]["cands"]))]
        r0 = 0
        while r0 < len(pairs):
            Mx, r1 = 0, r0
            while r1 < len(pairs):
                m = max(Mx, clen(pairs[r1]))
                n = r1 - r0 + 1
                if r1 > r0 and (n * m > tail_tokens or n * (Lp + Mb) > kv_budget):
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
                pos2[r] = int(off[b]) + plen[b] - 1 + torch.arange(Mx)
                for t in range(len(c)):
                    tg_r.append(r); tg_t.append(t); tg_id.append(c[t]); tg_pair.append(int(offs[k]) + j)
            bidx = torch.tensor([b for b, _, _ in bt], device=dev)
            full_mask = torch.cat([mask.index_select(0, bidx), m2.to(dev)], dim=1)
            exp = DynamicCache()
            for li, layer in enumerate(cache.layers):
                exp.update(layer.keys.index_select(0, bidx), layer.values.index_select(0, bidx), li)
            with mem_ctx(bank, rows.index_select(0, bidx)), autocast():
                h = body(input_ids=ids2.to(dev), attention_mask=full_mask, position_ids=pos2.to(dev),
                         past_key_values=exp, use_cache=True).last_hidden_state
            sel = h[torch.tensor(tg_r, device=dev), torch.tensor(tg_t, device=dev)]
            v = _head_logprobs(head, sel, torch.tensor(tg_id, device=dev))
            lp.index_add_(0, torch.tensor(tg_pair, device=dev), v)
            del exp, h
        del cache
    rows_out = rows_from(items, lp.cpu(), nt)
    lpc, ntc = lp.cpu(), nt.float()
    for it, r, a in zip(items, rows_out, offs[:-1]):          # union-set extras (D8: summed and length-normalised)
        K, kt = len(it["cands"]), it.get("n_target", len(it["cands"]))
        if keep_lp:
            r["lp_all"] = lpc[int(a):int(a) + K].tolist()
        if K > kt:
            s = lpc[int(a):int(a) + K]
            r["switch_en_norm"] = bool(int((s / ntc[int(a):int(a) + K]).argmax()) >= kt)
            r["differs"] = it["gold"] in it.get("sem_en", [])
    return rows_out


@torch.no_grad()
def mem_greedy(model, tok, prompts: Sequence[List[int]], bank: Optional[Bank] = None,
               item_row: Optional[Sequence[int]] = None, max_new_tokens: int = 12, batch: int = 64) -> List[str]:
    """Greedy decoding with the bank; left padding, positions offset + 0.. over the real tokens."""
    from transformers import DynamicCache
    body, head = body_head(model)
    dev = next(head.parameters()).device
    stop = {im_end_id(tok), tok.eos_token_id}
    row_of = list(item_row) if item_row is not None else [0] * len(prompts)
    outs: List[Optional[str]] = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda k: len(prompts[k]))
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        B, L = len(idx), max(len(prompts[k]) for k in idx)
        ids = torch.full((B, L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((B, L), dtype=torch.long)
        for b, k in enumerate(idx):
            p = prompts[k]
            ids[b, L - len(p):] = torch.tensor(p); mask[b, L - len(p):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        rows = torch.tensor([row_of[k] for k in idx], device=dev)
        off = (bank.offset.index_select(0, rows) if bank is not None and bank.offset.numel() > 1
               else (bank.offset.expand(B) if bank is not None else torch.zeros(B, dtype=torch.long, device=dev)))
        pos = (mask.cumsum(1) - 1).clamp(min=0) + off[:, None]
        cache = DynamicCache()
        gen = [[] for _ in range(B)]
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        cur_ids, cur_pos = ids, pos
        for _ in range(max_new_tokens):
            with mem_ctx(bank, rows), autocast():
                o = body(input_ids=cur_ids, attention_mask=mask, position_ids=cur_pos, past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            nxt = head(o.last_hidden_state[:, -1].to(head.weight.dtype)).argmax(-1)
            for b in range(B):
                if not done[b]:
                    t = int(nxt[b])
                    if t in stop:
                        done[b] = True
                    else:
                        gen[b].append(t)
            if bool(done.all()):
                break
            cur_ids = nxt[:, None]
            cur_pos = cur_pos[:, -1:] + 1
            mask = torch.cat([mask, torch.ones((B, 1), dtype=mask.dtype, device=dev)], dim=1)
        for b, k in enumerate(idx):
            outs[k] = tok.decode(gen[b], skip_special_tokens=True)
    return outs


@torch.no_grad()
def mem_nll(model, seqs: Sequence[List[int]], pad_id: int, bank: Optional[Bank] = None, batch_tokens: int = 1 << 15
            ) -> Tuple[float, int]:
    """Total next-token NLL (nats) and token count, with the bank (row 0) active; positions offset + 0.."""
    body, head = body_head(model)
    dev = next(head.parameters()).device
    off = int(bank.offset[0]) if bank is not None else 0
    Mb = bank.M if bank is not None else 0
    tot, n = 0.0, 0
    order = sorted(range(len(seqs)), key=lambda k: -len(seqs[k]))
    i = 0
    while i < len(order):
        L = len(seqs[order[i]])
        chunk = []
        while i < len(order) and (not chunk or (len(chunk) + 1) * (L + Mb) <= batch_tokens):
            chunk.append(order[i]); i += 1
        ids = torch.full((len(chunk), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), L), dtype=torch.long)
        for b, k in enumerate(chunk):
            ids[b, :len(seqs[k])] = torch.tensor(seqs[k]); mask[b, :len(seqs[k])] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        pos = off + torch.arange(L, device=dev)[None].expand(len(chunk), L)
        rows = torch.zeros(len(chunk), dtype=torch.long, device=dev)
        with mem_ctx(bank, rows), autocast():
            h = body(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
        lpz = torch.log_softmax(head(h[:, :-1].to(head.weight.dtype)).float(), -1)
        tgt = ids[:, 1:]
        ll = lpz.gather(-1, tgt[..., None])[..., 0]
        mm = mask[:, 1:].bool()
        tot += float(-(ll[mm]).sum()); n += int(mm.sum())
    return tot, n


# ---------------------------------------------------------------- D2 window condition (for xl.dossier.tail_score)
class Window(Cond):
    """Tail queries (final prompt position + answer positions) may attend to the fact-line tokens only in blocks
    [a, b); blocked in every other block. Window(L, n_layers) with a = L reproduces dossier Block(L) reversed:
    Block(L) allows [0, L)."""
    def __init__(self, a: int, b: int, fact_mask: torch.Tensor, name: Optional[str] = None):
        self.a, self.b, self.fact_mask, self.hs = a, b, fact_mask, []
        self.name = name or f"win{a}_{b}"

    def begin(self, model, info):
        P, Lp, M = info["P"], info["Lp"], info["M"]
        dev = info["prefix_mask"].device
        causal = torch.tril(torch.ones(M, M, dtype=torch.bool, device=dev))
        tail = causal[None] & info["tail_mask"][:, None, :]
        pre = info["prefix_mask"][:, None, :].expand(P, M, Lp)
        base = torch.cat([pre, tail], dim=2)[:, None]
        fm = self.fact_mask[info["item"], :Lp]
        blocked = torch.cat([pre & ~fm[:, None, :], tail], dim=2)[:, None]
        for l, layer in enumerate(layers(model)):
            m = base if self.a <= l < self.b else blocked
            self.hs.append(layer.self_attn.register_forward_pre_hook(
                lambda mod, args, kw, m=m: (args, {**kw, "attention_mask": m}), with_kwargs=True))

    def end(self):
        for h in self.hs:
            h.remove()
        self.hs = []
