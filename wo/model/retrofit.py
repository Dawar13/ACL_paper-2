"""Attach PKMemory layers to a Hugging Face decoder (Qwen2 / Qwen2.5 / Qwen3 / Llama style).

We add memory IN PARALLEL to the existing MLP of selected layers:  mlp'(x) = mlp(x) + memory(x).
Parallel insertion keeps the pretrained function intact at init (small gate), so "healing" is a short
warm-up that teaches the memory keys/queries to be useful, instead of repairing a damaged model.
(The SMF retrofit papers replace FFNs instead; that is kept as an ablation.)
"""
from __future__ import annotations

from typing import Iterable, List, Optional

import torch.nn as nn

from .memory_layer import PKMemory


class MLPWithMemory(nn.Module):
    def __init__(self, mlp: nn.Module, memory: PKMemory):
        super().__init__()
        self.mlp = mlp
        self.memory = memory

    def forward(self, x, *args, **kwargs):
        # memory is kept in fp32 (stable sparse writes) while the backbone may run in bf16
        mem_out = self.memory(x.to(self.memory.values.dtype)).to(x.dtype)
        return self.mlp(x, *args, **kwargs) + mem_out


def _decoder_layers(model):
    # works for *ForCausalLM models whose backbone is model.model.layers
    base = getattr(model, "model", model)
    layers = getattr(base, "layers", None)
    if layers is None:
        raise ValueError("Could not find decoder layers at model.model.layers")
    return layers


def attach_memory(model, layer_ids: Iterable[int], languages: Iterable[str] = ("en",), **mem_kwargs) -> List[PKMemory]:
    layers = _decoder_layers(model)
    d_model = model.config.hidden_size
    mems = []
    param = next(model.parameters())
    for i in layer_ids:
        mem = PKMemory(d_model=d_model, languages=languages, **mem_kwargs).to(device=param.device)
        layers[i].mlp = MLPWithMemory(layers[i].mlp, mem)
        mems.append(mem)
    return mems


def get_memories(model) -> List[PKMemory]:
    return [m for m in model.modules() if isinstance(m, PKMemory)]


def set_language(model, lang: Optional[str]) -> None:
    for m in get_memories(model):
        m.current_lang = lang


def set_record(model, flag: bool) -> None:
    for m in get_memories(model):
        m.record = flag
        if not flag:
            m.last_routing = None


def add_language(model, lang: str) -> None:
    for m in get_memories(model):
        m.add_language(lang)


def freeze_all_but(model, trainable_params) -> None:
    keep = {id(p) for p in trainable_params}
    for p in model.parameters():
        p.requires_grad_(id(p) in keep)
