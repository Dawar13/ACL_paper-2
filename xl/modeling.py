"""Model loading, prompt building and exact continuation scoring."""
from __future__ import annotations

import contextlib
from typing import List, Optional, Sequence, Tuple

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


def body_head(model):
    m = base_lm(model)
    return m.model, m.lm_head


def layers(model):
    return body_head(model)[0].layers


def im_end_id(tok) -> int:
    return tok.convert_tokens_to_ids("<|im_end|>")


def prompt_ids(tok, question: str, instruction: str, wrapper: str = "eval", context: Optional[str] = None) -> List[int]:
    user = instruction + "\n" + (context + "\n" if context else "") + question
    msgs = ([{"role": "system", "content": EVAL_SYSTEM}] if wrapper == "eval" else []) + [{"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(text, add_special_tokens=False)["input_ids"]


def answer_ids(tok, label: str, eos: bool = True) -> List[int]:
    ids = tok(label, add_special_tokens=False)["input_ids"]
    return ids + ([im_end_id(tok)] if eos else [])


def boundary_ok(tok, prompt: List[int], label: str) -> bool:
    """Tokenising prompt+label together must equal tokenising them separately."""
    text = tok.decode(prompt, skip_special_tokens=False)
    joint = tok(text + label, add_special_tokens=False)["input_ids"]
    return joint == prompt + tok(label, add_special_tokens=False)["input_ids"]


def cont_logprobs(model, prompts: Sequence[List[int]], conts: Sequence[List[int]], pad_id: int,
                  batch_tokens: int = 60000, grad: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
    """Summed log P(cont | prompt) per item and the number of cont tokens. Right padding (exact for a
    causal model); the LM head is applied only at the positions that predict continuation tokens."""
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
            lps = []
            for r0 in range(0, sel.shape[0], HEAD_CHUNK):          # bounded memory: vocab is 152k
                with autocast():
                    logits = head(sel[r0:r0 + HEAD_CHUNK])
                lps.append(F.log_softmax(logits.float(), dim=-1).gather(1, tgt_t[r0:r0 + HEAD_CHUNK, None])[:, 0])
            lp = torch.cat(lps)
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
        for s in range(0, hs.shape[0], HEAD_CHUNK):
            with autocast():
                lg = head(hs[s:s + HEAD_CHUNK])
            total += float(F.cross_entropy(lg.float(), tg[s:s + HEAD_CHUNK], reduction="sum"))
        count += int(valid.sum())
    return total, count
