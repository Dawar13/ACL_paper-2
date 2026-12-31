"""Model loading, prompt building and exact continuation scoring."""
from __future__ import annotations

import contextlib
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from . import config as C

EVAL_SYSTEM = "You are a helpful assistant."   # distinct wrapper for evaluation; training uses Qwen's default system text
HEAD_CHUNK = 1024 if torch.cuda.is_available() else 256   # rows per vocab projection (152k vocab)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def autocast():
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _pinned(model_id: str) -> Optional[str]:
    """The protocol's frozen revision for the default model (any other model id, e.g. a test model, is unpinned)."""
    return C.MODEL_REV if model_id == C.MODEL_ID else None


def load_tokenizer(model_id: str = C.MODEL_ID, revision: Optional[str] = None):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision or _pinned(model_id))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_id: str = C.MODEL_ID, dtype=None, revision: Optional[str] = None):
    from transformers import AutoModelForCausalLM
    if dtype is None:
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, revision=revision or _pinned(model_id),
                                             attn_implementation="sdpa")
    m.to(device()).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def base_lm(model):
    """The underlying *ForCausalLM (unwraps peft)."""
    m = model
    if hasattr(m, "get_base_model"):
        m = m.get_base_model()
    return m


def train_attention():
    """Attention kernels for every backward pass through the frozen model (reader training).

    Cause of the 29 Dec reader hard stop (DECISIONS_LOG; runs/xl_v2/reader_diag.json): on the H200 with torch 2.11+cu128,
    scaled-dot-product attention dispatches to cuDNN's fused kernel, whose backward (ScaledDotProductCudnnAttentionBackward0)
    returns NaN on right-padded batches; the same sequences one at a time are finite, and the forward is finite either
    way. Training therefore runs on the flash / memory-efficient / math kernels. Forward-only evaluation keeps the
    default kernels, so its numbers stay identical to every evaluation already recorded (premise, Stage 1)."""
    if not torch.cuda.is_available():
        return contextlib.nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])


def body_head(model):
    m = base_lm(model)
    return m.model, m.lm_head


def layers(model):
    return body_head(model)[0].layers


def im_end_id(tok) -> int:
    """End-of-turn token: <|im_end|> (Qwen; unchanged), <|eot_id|> (Llama 3, Part D), else eos (Mistral)."""
    i = tok.convert_tokens_to_ids("<|im_end|>")
    if i is None or i == tok.unk_token_id:
        i = tok.convert_tokens_to_ids("<|eot_id|>")
    if i is None or i == tok.unk_token_id:
        i = tok.eos_token_id         # Mistral v0.3: an assistant turn ends with </s>
    assert i is not None and i != tok.unk_token_id, "no end-of-turn token"
    return i


SHARE_PREFIX = True       # shared-prefix scoring (same numbers); profile times both paths and records the faster one
_TOK_MEMO: Dict[tuple, tuple] = {}
_TOK_KEEP: Dict[int, object] = {}       # keeps memoised tokenizers alive, so id(tok) cannot be reused


def _memo(tok, key: tuple, fn) -> List[int]:
    """Tokenisation is deterministic; scoring re-tokenises the same prompts and labels millions of times."""
    k = (id(tok),) + key
    if k not in _TOK_MEMO:
        _TOK_KEEP[id(tok)] = tok
        _TOK_MEMO[k] = tuple(fn())
    return list(_TOK_MEMO[k])


def prompt_ids(tok, question: str, instruction: str, wrapper: str = "eval", context: Optional[str] = None) -> List[int]:
    def make():
        user = instruction + "\n" + (context + "\n" if context else "") + question
        msgs = ([{"role": "system", "content": EVAL_SYSTEM}] if wrapper == "eval" else []) + [{"role": "user", "content": user}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok(text, add_special_tokens=False)["input_ids"]
    return _memo(tok, ("p", question, instruction, wrapper, context), make)


def answer_ids(tok, label: str, eos: bool = True) -> List[int]:
    def make():
        ids = tok(label, add_special_tokens=False)["input_ids"]
        return ids + ([im_end_id(tok)] if eos else [])
    return _memo(tok, ("a", label, eos), make)


def boundary_ok(tok, prompt: List[int], label: str) -> bool:
    """Tokenising prompt+label together must equal tokenising them separately."""
    text = tok.decode(prompt, skip_special_tokens=False)
    joint = tok(text + label, add_special_tokens=False)["input_ids"]
    return joint == prompt + tok(label, add_special_tokens=False)["input_ids"]


def cont_logprobs(model, prompts: Sequence[List[int]], conts: Sequence[List[int]], pad_id: int,
                  batch_tokens: int = 60000, grad: bool = False, share_prefix: Optional[bool] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Summed log P(cont | prompt) per item and the number of cont tokens. Right padding (exact for a
    causal model); the LM head is applied only at the positions that predict continuation tokens.
    When prompts repeat (closed-set candidates share one prompt), each distinct prompt is run once and its
    key/value cache is reused for all of its continuations (same result; see _cont_logprobs_shared)."""
    if share_prefix is None:
        share_prefix = SHARE_PREFIX
    if share_prefix and len(prompts) > 1:
        keys = [tuple(p) for p in prompts]
        if len(set(keys)) < len(keys):
            return _cont_logprobs_shared(model, keys, conts, pad_id, batch_tokens, grad)
    body, head = body_head(model)
    dev = next(head.parameters()).device
    n = len(prompts)
    lens = [len(p) + len(c) for p, c in zip(prompts, conts)]
    order = sorted(range(n), key=lambda i: -lens[i])
    out = torch.zeros(n, device=dev, dtype=torch.float32)
    ntok = torch.tensor([len(c) for c in conts], device=dev)
    ctx = contextlib.nullcontext() if grad else torch.no_grad()
    i = 0
    pieces = []
    with ctx:
        while i < n:
            L = lens[order[i]]
            bs = max(1, batch_tokens // max(1, L))
            idx = order[i:i + bs]
            i += bs
            ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.long)
            rows, pos, tgt = [], [], []
            for b, j in enumerate(idx):
                seq = list(prompts[j]) + list(conts[j])
                ids[b, :len(seq)] = torch.tensor(seq)
                mask[b, :len(seq)] = 1
                p0 = len(prompts[j])
                for t in range(len(conts[j])):
                    rows.append(b); pos.append(p0 - 1 + t); tgt.append(conts[j][t])
            ids, mask = ids.to(dev), mask.to(dev)
            with autocast():
                h = body(input_ids=ids, attention_mask=mask).last_hidden_state
            rows_t = torch.tensor(rows, device=dev); pos_t = torch.tensor(pos, device=dev)
            sel = h[rows_t, pos_t]
            tgt_t = torch.tensor(tgt, device=dev)
            lp = _head_logprobs(head, sel, tgt_t)
            item = torch.tensor([idx[r] for r in rows], device=dev)
            if grad:
                pieces.append((item, lp))
            else:
                out.index_add_(0, item, lp)
    if grad:
        out = torch.zeros(n, device=dev, dtype=torch.float32)
        for item, lp in pieces:
            out = out.index_add(0, item, lp)
    return out, ntok


def _head_fp32(head):
    """FP32 weights of the vocabulary projection. Under bf16 autocast the logits would be rounded to bf16
    (0.125-nat steps at typical sizes), which creates exact ties and flips close 4-way and closed-set answers."""
    w = head.weight if head.weight.dtype == torch.float32 else head.weight.float()
    b = None if getattr(head, "bias", None) is None else head.bias.float()
    return w, b


def _head_logprobs(head, sel: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    w, b = _head_fp32(head)
    lps = []
    with torch.autocast(device_type=sel.device.type, enabled=False):     # FP32 even if a caller holds autocast
        for r0 in range(0, sel.shape[0], HEAD_CHUNK):          # bounded memory: vocab is 152k
            logits = F.linear(sel[r0:r0 + HEAD_CHUNK].float(), w, b)
            lps.append(F.log_softmax(logits, dim=-1).gather(1, tgt[r0:r0 + HEAD_CHUNK, None])[:, 0])
    return torch.cat(lps) if lps else sel.new_zeros(0, dtype=torch.float32)


def _cont_logprobs_shared(model, keys: List[tuple], conts: Sequence[List[int]], pad_id: int,
                          batch_tokens: int, grad: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    """Shared-prefix scoring. Each distinct prompt is run once (right padded, positions 0..len-1, as in the plain
    path); its last real position predicts every continuation's first token. The other continuation tokens are run
    on top of the prompt's cache, indexed per pair, with explicit positions len(prompt)+t and a key mask that hides
    the prompt's padding. The model, LoRA layers and reader hooks are position-wise, so this computes the same
    log-probabilities as running prompt+continuation in full (checked against reference_logprob in the tests)."""
    from transformers import DynamicCache
    body, head = body_head(model)
    dev = next(head.parameters()).device
    n = len(keys)
    index: Dict[tuple, int] = {}
    groups: List[List[int]] = []
    for j, k in enumerate(keys):
        if k not in index:
            index[k] = len(groups); groups.append([])
        groups[index[k]].append(j)
    U = list(index)
    order = sorted(range(len(U)), key=lambda u: -len(U[u]))
    ntok = torch.tensor([len(c) for c in conts], device=dev)
    kv_budget = 4 * batch_tokens                            # pair x prompt-length positions held in the expanded cache
    pieces = []
    ctx = contextlib.nullcontext() if grad else torch.no_grad()
    with ctx:
        i = 0
        while i < len(order):
            Lp = len(U[order[i]])
            batch, npairs = [], 0
            while i < len(order) and (not batch or ((len(batch) + 1) * Lp <= batch_tokens
                                                     and (npairs + len(groups[order[i]])) * Lp <= kv_budget)):
                batch.append(order[i]); npairs += len(groups[order[i]]); i += 1
            B = len(batch)
            ids = torch.full((B, Lp), pad_id, dtype=torch.long)
            mask = torch.zeros((B, Lp), dtype=torch.long)
            plen = []
            for b, u in enumerate(batch):
                ids[b, :len(U[u])] = torch.tensor(U[u]); mask[b, :len(U[u])] = 1; plen.append(len(U[u]))
            ids, mask = ids.to(dev), mask.to(dev)
            with autocast():
                out = body(input_ids=ids, attention_mask=mask, use_cache=True)
            h, cache = out.last_hidden_state, out.past_key_values
            # first continuation token of every pair, from the prompt's last real position
            pb, rows_item, tgt = [], [], []
            for b, u in enumerate(batch):
                for j in groups[u]:
                    pb.append(b); rows_item.append(j); tgt.append(conts[j][0])
            sel = h[torch.tensor(pb, device=dev), torch.tensor([plen[b] - 1 for b in pb], device=dev)]
            lp1 = _head_logprobs(head, sel, torch.tensor(tgt, device=dev))
            pieces.append((torch.tensor(rows_item, device=dev), lp1))
            # remaining continuation tokens on top of the per-pair prompt cache
            rest = [(b, j) for b, u in enumerate(batch) for j in groups[u] if len(conts[j]) > 1]
            if rest:
                M = max(len(conts[j]) - 1 for _, j in rest)
                P = len(rest)
                ids2 = torch.full((P, M), pad_id, dtype=torch.long)
                mask2 = torch.zeros((P, M), dtype=torch.long)
                pos2 = torch.zeros((P, M), dtype=torch.long)
                for r, (b, j) in enumerate(rest):
                    c = conts[j][:-1]
                    ids2[r, :len(c)] = torch.tensor(c); mask2[r, :len(c)] = 1
                    pos2[r] = plen[b] + torch.arange(M)
                bidx = torch.tensor([b for b, _ in rest], device=dev)
                exp = DynamicCache()
                for li, layer in enumerate(cache.layers):
                    exp.update(layer.keys.index_select(0, bidx), layer.values.index_select(0, bidx), li)
                full_mask = torch.cat([mask.index_select(0, bidx), mask2.to(dev)], dim=1)
                with autocast():
                    h2 = body(input_ids=ids2.to(dev), attention_mask=full_mask, position_ids=pos2.to(dev),
                              past_key_values=exp, use_cache=True).last_hidden_state
                rr, tt, tg, it2 = [], [], [], []
                for r, (b, j) in enumerate(rest):
                    for t in range(len(conts[j]) - 1):
                        rr.append(r); tt.append(t); tg.append(conts[j][t + 1]); it2.append(j)
                sel2 = h2[torch.tensor(rr, device=dev), torch.tensor(tt, device=dev)]
                lp2 = _head_logprobs(head, sel2, torch.tensor(tg, device=dev))
                pieces.append((torch.tensor(it2, device=dev), lp2))
                del exp
            del cache, out
    res = torch.zeros(n, device=dev, dtype=torch.float32)
    for item, lp in pieces:
        res = res.index_add(0, item, lp) if grad else res.index_add_(0, item, lp)
    return res, ntok


@torch.no_grad()
def reference_logprob(model, prompt: List[int], cont: List[int]) -> float:
    """Unbatched full-sequence reference used only in tests."""
    dev = next(model.parameters()).device
    ids = torch.tensor([list(prompt) + list(cont)], device=dev)
    logits = model(input_ids=ids).logits[0].float()
    lp = F.log_softmax(logits, -1)
    p0 = len(prompt)
    return float(sum(lp[p0 - 1 + t, cont[t]] for t in range(len(cont))))


@torch.no_grad()
def greedy(model, tok, prompt: List[int], max_new_tokens: int = C.MAX_NEW_TOKENS) -> str:
    dev = next(model.parameters()).device
    ids = torch.tensor([prompt], device=dev)
    with autocast():
        out = base_lm(model).generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                                      do_sample=False, temperature=None, top_p=None, top_k=None,
                                      repetition_penalty=1.0,   # Qwen's generation_config sets 1.05; pure greedy needs 1.0
                                      eos_token_id=[im_end_id(tok), tok.eos_token_id], pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, len(prompt):], skip_special_tokens=True)


@torch.no_grad()
def greedy_batch(model, tok, prompts: Sequence[List[int]], max_new_tokens: int = C.MAX_NEW_TOKENS,
                 batch: int = 64) -> List[str]:
    """Batched greedy decoding with left padding (generation checks only; ranking stays unpadded-exact)."""
    dev = next(model.parameters()).device
    outs = []
    lm = base_lm(model)
    for b0 in range(0, len(prompts), batch):
        ps = prompts[b0:b0 + batch]
        L = max(len(p) for p in ps)
        ids = torch.full((len(ps), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(ps), L), dtype=torch.long)
        for i, p in enumerate(ps):
            ids[i, L - len(p):] = torch.tensor(p); mask[i, L - len(p):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        with autocast():
            out = lm.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                              temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                              eos_token_id=[im_end_id(tok), tok.eos_token_id], pad_token_id=tok.pad_token_id)
        outs += [tok.decode(o[L:], skip_special_tokens=True) for o in out]
    return outs


@torch.no_grad()
def token_nll(model, seqs: Sequence[List[int]], pad_id: int, batch_tokens: int = 32768) -> Tuple[float, int]:
    """Total next-token NLL (nats) and token count over all sequences (for perplexity)."""
    body, head = body_head(model)
    dev = next(head.parameters()).device
    total, count = 0.0, 0
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    i = 0
    while i < len(order):
        L = len(seqs[order[i]])
        bs = max(1, batch_tokens // max(1, L))
        idx = order[i:i + bs]
        i += bs
        ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for b, j in enumerate(idx):
            ids[b, :len(seqs[j])] = torch.tensor(seqs[j]); mask[b, :len(seqs[j])] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        with autocast():
            h = body(input_ids=ids, attention_mask=mask).last_hidden_state
        valid = mask[:, 1:].bool()
        hs = h[:, :-1][valid]
        tg = ids[:, 1:][valid]
        w, b = _head_fp32(head)
        with torch.autocast(device_type=hs.device.type, enabled=False):
            for s in range(0, hs.shape[0], HEAD_CHUNK):
                lg = F.linear(hs[s:s + HEAD_CHUNK].float(), w, b)
                total += float(F.cross_entropy(lg, tg[s:s + HEAD_CHUNK], reduction="sum"))
        count += int(valid.sum())
    return total, count
