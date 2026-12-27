"""Product-key memory layer with language-specific read/write interfaces.

Memory read (Lample et al., 2019, "Large Memory Layers with Product Keys"):
    q      = LN(W_q h + U_l h)                  # U_l: language-specific low-rank query adapter
    s1, s2 = q[:d/2] K1^T, q[d/2:] K2^T          # two sub-key sets of size n_sub each
    S(h)   = top-k of {s1_i + s2_j}              # n_sub^2 slots, exact top-k via product keys
    a_j    = softmax(score_j / tau) over S(h)
    r      = sum_{j in S(h)} a_j M_j             # M: value table (the factual memory)
    out    = gate * (W_o r + V_l r)              # V_l: language-specific low-rank output adapter

Exact update decomposition (used in the paper): if the value table changes by dM on rows W,
then at a fixed position with fixed routing, the change in the retrieved vector is
    d r_l(x) = sum_{j in S_l(x) ∩ W} a_lj(x) dM_j
so a language that never selects a modified row gets zero direct effect from that write.

Language adapters start at zero (B matrices zero-initialised), so an untrained adapter equals
the shared interface. The "shared interface" baseline uses a single adapter name for all languages.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LowRank(nn.Module):
    """x -> B(A(x)); B initialised to zero so the adapter starts as a no-op."""

    def __init__(self, d_in: int, d_out: int, rank: int):
        super().__init__()
        self.A = nn.Linear(d_in, rank, bias=False)
        self.B = nn.Linear(rank, d_out, bias=False)
        nn.init.normal_(self.A.weight, std=1.0 / math.sqrt(d_in))
        nn.init.zeros_(self.B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x))


@dataclass
class RoutingRecord:
    idx: torch.Tensor        # [B, T, k] selected slot ids
    w: torch.Tensor          # [B, T, k] retrieval weights
    s1: torch.Tensor         # [B, T, n_sub] sub-key scores (kept with grad for routing losses)
    s2: torch.Tensor         # [B, T, n_sub]
    out: Optional[torch.Tensor] = None  # [B, T, d_model] memory output before the gate (with grad)


class PKMemory(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_sub: int = 256,
        d_key: int = 128,
        topk: int = 32,
        d_value: Optional[int] = None,
        adapter_rank: int = 16,
        languages: Iterable[str] = ("en",),
        temperature: float = 1.0,
        gate_init: float = 0.1,
        value_init_std: float = 0.02,
    ):
        super().__init__()
        assert d_key % 2 == 0
        self.d_model, self.n_sub, self.d_key, self.topk = d_model, n_sub, d_key, topk
        self.d_value = d_value or d_model
        self.n_slots = n_sub * n_sub
        self.temperature = temperature
        self.adapter_rank = adapter_rank

        self.q_proj = nn.Linear(d_model, d_key, bias=False)
        self.q_norm = nn.LayerNorm(d_key)
        self.sub_keys = nn.Parameter(torch.randn(2, n_sub, d_key // 2) / math.sqrt(d_key // 2))
        self.values = nn.Parameter(torch.randn(self.n_slots, self.d_value) * value_init_std)
        self.out_proj = nn.Linear(self.d_value, d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, std=1.0 / math.sqrt(self.d_value))
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

        self.q_adapters = nn.ModuleDict()
        self.o_adapters = nn.ModuleDict()
        for lang in languages:
            self.add_language(lang)

        # runtime state (set from outside)
        self.current_lang: Optional[str] = None
        self.record: bool = False
        self.last_routing: Optional[RoutingRecord] = None
        # routing override for causal interventions (e.g. replay English routing)
        # dict(idx=[B,T,k] long, w=[B,T,k] float, mask=[B,T] bool)
        self.override: Optional[Dict[str, torch.Tensor]] = None

    # ------------------------------------------------------------------ languages
    def add_language(self, lang: str) -> None:
        if lang in self.q_adapters:
            return
        self.q_adapters[lang] = LowRank(self.d_model, self.d_key, self.adapter_rank)
        self.o_adapters[lang] = LowRank(self.d_value, self.d_model, self.adapter_rank)
        dev = self.values.device
        self.q_adapters[lang].to(dev)
        self.o_adapters[lang].to(dev)

    def adapter_parameters(self, lang: str):
        return list(self.q_adapters[lang].parameters()) + list(self.o_adapters[lang].parameters())

    # ------------------------------------------------------------------ forward
    def scores(self, h: torch.Tensor):
        q = self.q_proj(h)
        lang = self.current_lang
        if lang is not None and lang in self.q_adapters:
            q = q + self.q_adapters[lang](h)
        q = self.q_norm(q)
        q1, q2 = q.chunk(2, dim=-1)
        s1 = q1 @ self.sub_keys[0].t()
        s2 = q2 @ self.sub_keys[1].t()
        return s1, s2

    def route(self, s1: torch.Tensor, s2: torch.Tensor):
        k = self.topk
        v1, i1 = s1.topk(k, dim=-1)
        v2, i2 = s2.topk(k, dim=-1)
        cand = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).flatten(-2)                 # [B,T,k*k]
        cand_idx = (i1.unsqueeze(-1) * self.n_sub + i2.unsqueeze(-2)).flatten(-2)  # [B,T,k*k]
        top_s, pos = cand.topk(k, dim=-1)
        idx = cand_idx.gather(-1, pos)
        w = F.softmax(top_s / self.temperature, dim=-1)
        return idx, w

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s1, s2 = self.scores(h)
        idx, w = self.route(s1, s2)
        if self.override is not None:
            m = self.override["mask"].unsqueeze(-1)  # [B,T,1]
            idx = torch.where(m, self.override["idx"].to(idx.device), idx)
            w = torch.where(m, self.override["w"].to(w.device, w.dtype), w)
        vals = F.embedding(idx, self.values)              # [B,T,k,d_value]
        r = (w.unsqueeze(-1) * vals).sum(dim=-2)          # [B,T,d_value]
        out = self.out_proj(r)
        lang = self.current_lang
        if lang is not None and lang in self.o_adapters:
            out = out + self.o_adapters[lang](r)
        if self.record:
            self.last_routing = RoutingRecord(idx=idx.detach(), w=w.detach(), s1=s1, s2=s2, out=out)
        return self.gate * out


# ---------------------------------------------------------------------- routing losses
def subkey_distributions(s1: torch.Tensor, s2: torch.Tensor, tau: float = 1.0):
    """Differentiable proxy for slot choice: softmax over each sub-key set.
    Product keys mean slot selection is determined by the two sub-key rankings."""
    return F.softmax(s1 / tau, dim=-1), F.softmax(s2 / tau, dim=-1)


def js_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    m = 0.5 * (p + q)
    kl_pm = (p * (torch.log(p + eps) - torch.log(m + eps))).sum(-1)
    kl_qm = (q * (torch.log(q + eps) - torch.log(m + eps))).sum(-1)
    return 0.5 * (kl_pm + kl_qm)


def routing_alignment_loss(rec_target: RoutingRecord, rec_anchor: RoutingRecord,
                           pos_target: torch.Tensor, pos_anchor: torch.Tensor, tau: float = 1.0):
    """JS between sub-key distributions of target-language and (stop-grad) anchor-language reads,
    taken at matched positions (e.g. last prompt token). pos_*: [B] long."""
    b = torch.arange(pos_target.shape[0], device=pos_target.device)
    p1, p2 = subkey_distributions(rec_target.s1[b, pos_target], rec_target.s2[b, pos_target], tau)
    with torch.no_grad():
        a1, a2 = subkey_distributions(rec_anchor.s1[b, pos_anchor], rec_anchor.s2[b, pos_anchor], tau)
    return (js_divergence(p1, a1) + js_divergence(p2, a2)).mean()
