"""Losses for language-interface training.

Paired counterfactual memory training (the method):
  For a fact with answers a (world A) and b (world B), in language l:
      s_l(M) = log P_l(a | x_l, M) - log P_l(b | x_l, M)
      Delta_l = s_l(M_A) - s_l(M_B)            # how much the answer follows the memory switch
  L_answer   : cross-entropy on the correct answer under BOTH worlds (paired)
  L_effect   : Huber(Delta_l / sigma_l - stopgrad(Delta_en / sigma_en))   (changed facts)
  L_stable   : |s_l(M_A) - s_l(M_B)| for unchanged facts, using (correct, foil) answers
  L_locality : KL(base || adapted) on unrelated target-language text
  L_routing  : JS between target and English sub-key distributions (optional, also a baseline)
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn.functional as F


def pad_batch(seqs: Sequence[Sequence[int]], pad_id: int):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, : len(s)] = 1
    return ids, att


def answer_logprob(model, prompt_ids: List[List[int]], answer_ids: List[List[int]], pad_id: int = 0,
                   chunk: int = 16) -> torch.Tensor:
    """Sum of log-probs of answer tokens given prompt, for each example. Returns [N] (differentiable).
    Right-padded; processed in chunks, and log-softmax is taken only at answer positions (the full
    [N, L, vocab] log-softmax does not fit in memory for 150k-token vocabularies)."""
    dev = next(model.parameters()).device
    out = []
    for c0 in range(0, len(prompt_ids), chunk):
        P, A = prompt_ids[c0:c0 + chunk], answer_ids[c0:c0 + chunk]
        ids, att = pad_batch([p + a for p, a in zip(P, A)], pad_id)
        ids, att = ids.to(dev), att.to(dev)
        logits = model(input_ids=ids, attention_mask=att).logits  # [n,L,V]
        for i, (p, a) in enumerate(zip(P, A)):
            pos = torch.arange(len(p) - 1, len(p) - 1 + len(a), device=dev)  # positions predicting answer tokens
            lp = F.log_softmax(logits[i, pos].float(), dim=-1)
            out.append(lp[torch.arange(len(a), device=dev), torch.tensor(a, device=dev)].sum())
        del logits
    return torch.stack(out)


def last_prompt_positions(prompt_ids: List[List[int]], device=None) -> torch.Tensor:
    return torch.tensor([len(p) - 1 for p in prompt_ids], dtype=torch.long, device=device)


def effect_matching_loss(delta_l: torch.Tensor, delta_en: torch.Tensor,
                         sigma_l: float, sigma_en: float, huber_delta: float = 1.0) -> torch.Tensor:
    return F.huber_loss(delta_l / sigma_l, (delta_en / sigma_en).detach(), delta=huber_delta)


def stability_loss(s_A: torch.Tensor, s_B: torch.Tensor) -> torch.Tensor:
    return (s_A - s_B).abs().mean()


def paired_answer_loss(logp_correct_A: torch.Tensor, logp_correct_B: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of the correct answer under both worlds (mean)."""
    return -(logp_correct_A.mean() + logp_correct_B.mean()) / 2


def locality_kl(logits_base: torch.Tensor, logits_adapted: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    p = F.log_softmax(logits_base.float(), -1)
    q = F.log_softmax(logits_adapted.float(), -1)
    kl = (p.exp() * (p - q)).sum(-1)
    m = attention_mask.float()
    return (kl * m).sum() / m.sum().clamp_min(1.0)


class RunningScale:
    """Running std of Delta per language, used to calibrate effect sizes across languages."""

    def __init__(self, momentum: float = 0.99, init: float = 1.0):
        self.m, self.v = momentum, init

    def update(self, x: torch.Tensor) -> float:
        s = float(x.detach().float().std().clamp_min(1e-3)) if x.numel() > 1 else self.v
        self.v = self.m * self.v + (1 - self.m) * s
        return self.v
