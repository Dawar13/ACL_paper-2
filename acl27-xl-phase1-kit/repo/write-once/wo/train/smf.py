"""Sparse Memory Finetuning (SMF) helpers (Lin et al., 2025, arXiv 2510.15103).

Write procedure for one batch of fact sentences:
  1. forward with record=True, collect slot ids accessed on the batch  -> batch_counts
  2. rank slots by TF-IDF against a background corpus                   -> top-t rows
  3. update ONLY those value rows (gradient row mask), everything else frozen

The background counts come from running the healed model (record=True) over a background
corpus (e.g. multilingual pretraining-style text) once and summing slot accesses.
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import torch

from ..model.memory_layer import PKMemory


def access_counts(mem: PKMemory, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Count slot accesses from mem.last_routing (call after a forward pass with record=True)."""
    rec = mem.last_routing
    assert rec is not None, "run a forward pass with record=True first"
    idx = rec.idx  # [B,T,k]
    if attention_mask is not None:
        idx = idx[attention_mask.bool()]
    return torch.bincount(idx.reshape(-1), minlength=mem.n_slots).float()


def tfidf_select(batch_counts: torch.Tensor, background_counts: torch.Tensor, t: int,
                 background_total: Optional[float] = None) -> torch.Tensor:
    """Top-t slots that the batch uses often but the background uses rarely.
    score = tf * log((1 + N_bg) / (1 + bg_count))  (slots unused on the batch get -inf)."""
    n_bg = float(background_total if background_total is not None else background_counts.sum().item())
    idf = torch.log((1.0 + n_bg) / (1.0 + background_counts))
    score = batch_counts * idf
    score = torch.where(batch_counts > 0, score, torch.full_like(score, -math.inf))
    t = min(t, int((batch_counts > 0).sum().item()))
    return score.topk(t).indices


def kl_select(batch_counts: torch.Tensor, background_counts: torch.Tensor, t: int, eps: float = 1e-8) -> torch.Tensor:
    """KL-style selection (Gupta et al., 2026 variant): per-slot contribution p_b log(p_b / p_bg)."""
    pb = batch_counts / batch_counts.sum().clamp_min(1.0)
    pg = background_counts / background_counts.sum().clamp_min(1.0)
    score = pb * (torch.log(pb + eps) - torch.log(pg + eps))
    score = torch.where(batch_counts > 0, score, torch.full_like(score, -math.inf))
    t = min(t, int((batch_counts > 0).sum().item()))
    return score.topk(t).indices


class RowMask:
    """Restrict gradient on mem.values to the selected rows. Use as a context manager."""

    def __init__(self, mem: PKMemory, rows: torch.Tensor):
        self.mem, self.rows, self.handle = mem, rows, None

    def __enter__(self):
        mask = torch.zeros(self.mem.n_slots, 1, device=self.mem.values.device, dtype=self.mem.values.dtype)
        mask[self.rows] = 1.0
        self.handle = self.mem.values.register_hook(lambda g: g * mask)
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            self.handle.remove()


def value_only_params(mems: Iterable[PKMemory]):
    return [m.values for m in mems]
