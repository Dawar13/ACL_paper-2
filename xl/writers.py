"""Standard writers: LoRA, full fine-tuning, bottleneck adapters. English QA supervision only,
answer-only token cross-entropy, no packing, identical data order across writers within a replicate."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .data import EN_INSTRUCTION, Assets
from .modeling import answer_ids, autocast, cont_logprobs, device, layers, load_model, prompt_ids


def stable_seed(*parts) -> int:
    """Process-independent seed (Python's hash() of str is randomised per process)."""
    return int(hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class BottleneckAdapters(nn.Module):
    """Houlsby-style residual adapter after every transformer block: h + Up(GELU(Down(h))), Up zero-init."""

    def __init__(self, d_model: int, n_layers: int, bottleneck: int):
        super().__init__()
        self.down = nn.ModuleList([nn.Linear(d_model, bottleneck) for _ in range(n_layers)])
        self.up = nn.ModuleList([nn.Linear(bottleneck, d_model) for _ in range(n_layers)])
        for u in self.up:
            nn.init.zeros_(u.weight); nn.init.zeros_(u.bias)
        self.handles = []

    def attach(self, model):
        self.detach()
        for i, layer in enumerate(layers(model)):
            self.handles.append(layer.register_forward_hook(self._hook(i)))
        return self

    def detach(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, i):
        def f(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out
            d = self.up[i](F.gelu(self.down[i](h.to(self.down[i].weight.dtype)))).to(h.dtype)
            h2 = h + d
            return (h2,) + tuple(out[1:]) if isinstance(out, tuple) else h2
        return f


def build_examples(facts: List[dict], world: str, tok) -> List[tuple]:
    ex = []
    for f in facts:
        a = answer_ids(tok, f["answer_" + world], eos=True)      # English canonical label == semantic id
        for q in f["questions_en"]:
            ex.append((prompt_ids(tok, q, EN_INSTRUCTION, "train"), a))
    return ex


def make_trainable(kind: str, spec: Dict, seed: int, model_id: str = C.MODEL_ID):
    """Fresh parent + writer parameters with a fixed init seed (identical for worlds A and B)."""
    if kind == "full":
        model = load_model(model_id, dtype=torch.float32)          # FP32 master weights
        for p in model.parameters():
            p.requires_grad_(True)
        return model, None
    model = load_model(model_id)
    torch.manual_seed(seed)
    if kind == "lora":
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(r=spec["rank"], lora_alpha=spec["alpha"], lora_dropout=spec["dropout"],
                         target_modules=spec["targets"], task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        return model, None
    if kind == "adapter":
        cfg = model.config
        ad = BottleneckAdapters(cfg.hidden_size, cfg.num_hidden_layers, spec["bottleneck"]).to(device()).float()
        ad.attach(model)
        return model, ad
    raise ValueError(kind)


def trainable_params(model, extra):
    ps = [p for p in model.parameters() if p.requires_grad]
    if extra is not None:
        ps += list(extra.parameters())
    return ps


def save_state(kind: str, model, extra, path: str):
    os.makedirs(path, exist_ok=True)
    if kind == "lora":
        model.save_pretrained(path)
    elif kind == "full":
        # FP32, exactly the trained master weights: a bf16 copy would erase most 1e-5-scale updates (embeddings,
        # norms and the FP32 vocabulary projection), so Gate A would evaluate a different state from the one selected
        sd = {k: v.detach().float() for k, v in model.state_dict().items()}
        model.save_pretrained(path, state_dict=sd, safe_serialization=True)
    elif kind == "adapter":
        torch.save(extra.state_dict(), os.path.join(path, "adapters.pt"))
        json.dump({"bottleneck": extra.down[0].out_features}, open(os.path.join(path, "adapter_config.json"), "w"))


def load_state(kind: str, path: str, model_id: str = C.MODEL_ID):
    """Model ready for evaluation (frozen). Returns (model, extra)."""
    if kind == "lora":
        from peft import PeftModel
        base = load_model(model_id)
        m = PeftModel.from_pretrained(base, path).to(device()).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        return m, None
    if kind == "full":
        return load_model(path, dtype=torch.float32), None      # evaluated under bf16 autocast, as in training
    if kind == "adapter":
        base = load_model(model_id)
        b = json.load(open(os.path.join(path, "adapter_config.json")))["bottleneck"]
        ad = BottleneckAdapters(base.config.hidden_size, base.config.num_hidden_layers, b).to(device()).float()
        ad.load_state_dict(torch.load(os.path.join(path, "adapters.pt"), map_location=device()))
        for p in ad.parameters():
            p.requires_grad_(False)
        ad.attach(base)
        return base, ad
    if kind == "parent":
        return load_model(model_id), None
    raise ValueError(kind)


def train_writer(kind: str, spec: Dict, facts: List[dict], world: str, tok, out_dir: str, lr: float,
                 split: str, seed: int = C.MASTER_SEED, stop_step: Optional[int] = None,
                 on_ckpt: Optional[Callable] = None, should_stop: Optional[Callable] = None,
                 model_id: str = C.MODEL_ID, only_final: bool = False) -> Dict:
    """Trains one world. Checkpoints at TRAIN.ckpt_steps and epoch ends; on_ckpt(step, model, extra, path)
    may return "stop". Returns a log dict. The schedule (warmup over the planned 8 epochs) is identical for
    A and B, so stopping B at the step chosen on A reproduces A's recipe exactly."""
    T = C.TRAIN
    model, extra = make_trainable(kind, spec, seed=stable_seed(seed, kind), model_id=model_id)
    model.train()
    ex = build_examples(facts, world, tok)
    spe = math.ceil(len(ex) / T["batch"])
    planned = spe * T["epochs"]
    warm = max(1, round(T["warmup_frac"] * planned))
    ckpts = sorted(set(T["ckpt_steps"] + [e * spe for e in T["ckpt_epochs"]]))
    if stop_step is not None:
        ckpts = [stop_step] if only_final else sorted(set([s for s in ckpts if s <= stop_step] + [stop_step]))
    params = trainable_params(model, extra)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=T["wd"], betas=(0.9, 0.999), eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    rng = random.Random(f"{seed}:order:{split}:{world}")        # same order for every writer kind
    log = {"kind": kind, "world": world, "lr": lr, "steps_per_epoch": spe, "planned_steps": planned, "warmup": warm,
           "n_examples": len(ex), "n_trainable": sum(p.numel() for p in params), "ckpts": [], "status": "ok"}
    step = 0
    pad = tok.pad_token_id
    done = False
    for epoch in range(T["epochs"]):
        idx = list(range(len(ex)))
        rng.shuffle(idx)
        for b0 in range(0, len(idx), T["batch"]):
            bt = [ex[i] for i in idx[b0:b0 + T["batch"]]]
            lp, nt = cont_logprobs(model, [p for p, _ in bt], [a for _, a in bt], pad, grad=True)
            loss = -lp.sum() / nt.sum()
            if not torch.isfinite(loss):
                log["status"] = "nonfinite"; log["nonfinite_step"] = step
                return log
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, T["clip"])
            opt.step(); sched.step()
            step += 1
            if step in ckpts:
                path = os.path.join(out_dir, f"step{step:05d}")
                model.eval()
                save_state(kind, model, extra, path)
                verdict = on_ckpt(step, model, extra, path) if on_ckpt else None
                model.train()
                log["ckpts"].append({"step": step, "epoch": step / spe, "path": path, "loss": float(loss.detach())})
                if verdict == "stop":
                    log["status"] = "stopped_by_alarm"; done = True
            if stop_step is not None and step >= stop_step:
                done = True
            if should_stop is not None and should_stop():
                log["status"] = "time_cap"; done = True
            if done:
                break
        if done:
            break
    log["final_step"] = step
    del model, extra, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return log
