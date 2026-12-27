"""Causal interventions (Experiment 2).

1. Routing replay: run the English question, record the slot ids/weights the memory used at the
   prediction position; run the target-language question with those ids/weights forced at its
   prediction position. If accuracy jumps, addressing (which rows are read) is the bottleneck.
2. Row reversion: revert the rows written for a fact back to their pre-write values (vs. an equal
   number of random written rows). The drop shows the written rows are what carries the fact.
3. Retrieval mass on modified rows: share of retrieval weight a_lj that falls on rows in W.
"""
from __future__ import annotations

from typing import List

import torch

from ..model.memory_layer import PKMemory


@torch.no_grad()
def record_routing(model, mems: List[PKMemory], input_ids, attention_mask, positions: torch.Tensor):
    """Return per-layer (idx, w) at the given positions ([B] long)."""
    for m in mems:
        m.record = True
    model(input_ids=input_ids, attention_mask=attention_mask)
    b = torch.arange(positions.shape[0], device=positions.device)
    out = [(m.last_routing.idx[b, positions].clone(), m.last_routing.w[b, positions].clone()) for m in mems]
    for m in mems:
        m.record = False
        m.last_routing = None
    return out


def set_routing_override(mems: List[PKMemory], routing, seq_len: int, positions: torch.Tensor) -> None:
    """Force recorded (idx, w) at `positions` of a batch with sequence length seq_len."""
    B = positions.shape[0]
    b = torch.arange(B, device=positions.device)
    for m, (idx, w) in zip(mems, routing):
        k = idx.shape[-1]
        full_idx = torch.zeros(B, seq_len, k, dtype=torch.long, device=idx.device)
        full_w = torch.zeros(B, seq_len, k, dtype=w.dtype, device=w.device)
        mask = torch.zeros(B, seq_len, dtype=torch.bool, device=idx.device)
        full_idx[b, positions] = idx
        full_w[b, positions] = w
        mask[b, positions] = True
        m.override = {"idx": full_idx, "w": full_w, "mask": mask}


def clear_override(mems: List[PKMemory]) -> None:
    for m in mems:
        m.override = None


def retrieval_mass_on_rows(idx: torch.Tensor, w: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Share of retrieval weight on modified rows. idx,w: [B,k]; rows: 1-D LongTensor. Returns [B]."""
    hit = torch.isin(idx, rows.to(idx.device))
    return (w * hit).sum(-1)
