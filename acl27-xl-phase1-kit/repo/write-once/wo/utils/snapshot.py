"""Memory snapshots, checksums and counterfactual worlds.

A "world" = the healed base memory + the rows written by SMF for that world's facts.
We store worlds as row diffs (rows, data) against the base, so swapping worlds is cheap
and we can prove (by checksum) that evaluation memories were never modified.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List

import torch

from ..model.memory_layer import PKMemory


def checksum(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()).hexdigest()


def memories_checksum(mems: List[PKMemory]) -> str:
    h = hashlib.sha256()
    for m in mems:
        h.update(checksum(m.values).encode())
    return h.hexdigest()


@dataclass
class World:
    """Row diffs for each memory layer: list over layers of (rows LongTensor, data Tensor)."""
    rows: List[torch.Tensor]
    data: List[torch.Tensor]
    name: str = "world"

    def to(self, device) -> "World":
        """Move row diffs to a device once (avoid host->device copies on every world swap)."""
        self.rows = [r.to(device) for r in self.rows]
        self.data = [d.to(device) for d in self.data]
        return self

    def save(self, path: str) -> None:
        torch.save({"rows": [r.cpu() for r in self.rows], "data": [d.cpu() for d in self.data], "name": self.name}, path)

    @staticmethod
    def load(path: str) -> "World":
        d = torch.load(path)
        return World(rows=d["rows"], data=d["data"], name=d.get("name", "world"))


def capture_world(mems: List[PKMemory], base_values: List[torch.Tensor], name: str = "world", atol: float = 0.0) -> World:
    rows, data = [], []
    for m, base in zip(mems, base_values):
        diff = (m.values.detach() - base.to(m.values.device)).abs().amax(dim=1)
        r = torch.nonzero(diff > atol).flatten()
        rows.append(r.cpu())
        data.append(m.values.detach()[r].cpu().clone())
    return World(rows=rows, data=data, name=name)


@torch.no_grad()
def load_world(mems: List[PKMemory], base_values: List[torch.Tensor], world: World) -> None:
    """Reset each memory to base, then apply the world's rows."""
    for m, base, r, d in zip(mems, base_values, world.rows, world.data):
        m.values.copy_(base.to(m.values.device))
        if r.numel():
            m.values[r.to(m.values.device)] = d.to(m.values.device, m.values.dtype)


def snapshot_values(mems: List[PKMemory], device=None) -> List[torch.Tensor]:
    """Copy of the base value tables; kept on the memory's device by default (fast world swaps)."""
    return [m.values.detach().clone().to(device or m.values.device) for m in mems]


@torch.no_grad()
def revert_rows(mems: List[PKMemory], base_values: List[torch.Tensor], rows_per_layer: List[torch.Tensor]) -> None:
    """Row-reversion intervention: put selected rows back to their pre-write (base) values."""
    for m, base, r in zip(mems, base_values, rows_per_layer):
        if r.numel():
            r = r.to(m.values.device)
            m.values[r] = base.to(m.values.device)[r]
