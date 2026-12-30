"""CTW Rung 1 trained arms (owner instruction v2, 30 Dec 2026, section 4).

- train_concept_lora: CTW-LoRA (LoRA r16 in blocks <= L) and CTW-F (blocks <= m, branch B3). Loss = R0.3's concept InfoNCE
  at block m, final position of the English train questions (train wrapper), through the frozen upper model, plus
  0.1 * KL_keep (the W0K background recipe of xl/liw.keep_bg). No answer loss. AdamW 2e-4, Phase 1 warm-up, batch 32,
  clip 1.0, 300 steps; under train_attention().
- translate_examples: Translate-train data (English QA + the Phase 1 DE/RU train templates with the value's DE/RU label).
"""
from __future__ import annotations

import math
import random
import time
from typing import Dict, List, Optional, Sequence

import torch

from . import config as C
from . import ctw as CT
from .data import EN_INSTRUCTION, Assets
from .modeling import _head_fp32, answer_ids, body_head, layers, prompt_ids, train_attention
from .phase1b import KL_MAXLEN, _pad
from .rpw import lora_regex
from .liw import keep_bg
from .writers import save_state, stable_seed

STEPS = 300
BATCH = 32
KEEP_W = 0.1


class _Stop(Exception):
    pass


def states_at(model, ids, am, m: int, rows: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Output of block m at (rows, pos), with grad; the forward pass stops after block m."""
    got = {}

    def hook(mod, inp, out):
        got["h"] = out[0] if isinstance(out, tuple) else out
        raise _Stop

    h = layers(model)[m].register_forward_hook(hook)
    try:
        with CT.autocast():
            body_head(model)[0](input_ids=ids, attention_mask=am)
    except _Stop:
        pass
    finally:
        h.remove()
    return got["h"][rows, pos].float()


def concept_examples(tok, facts: List[dict], world: str, rels: List[str], sem: Dict[str, List[str]]) -> List[tuple]:
    """(prompt ids, relation index, gold value index) per English train phrasing."""
    ex = []
    for f in facts:
        r = f["relation"]
        for q in f["questions_en"]:
            ex.append((prompt_ids(tok, q, EN_INSTRUCTION, "train"), rels.index(r), sem[r].index(f["answer_" + world])))
    return ex


def train_concept_lora(model_id: str, tok, facts: List[dict], world: str, split: str, m: int, lora_max: int,
                       Cm: torch.Tensor, Cvalid: torch.Tensor, mu: torch.Tensor, rels: List[str], sem: Dict,
                       kl_text: Dict[str, List[str]], out_dir: Optional[str], steps: int = STEPS,
                       seed: int = C.MASTER_SEED, should_stop=None, log_every: int = 25) -> Dict:
    """Trains one state; saves the adapter to out_dir (None: smoke test, no save). Returns the log."""
    from peft import LoraConfig, get_peft_model
    from .modeling import load_model
    t0 = time.time()
    W = C.WRITERS["lora"]
    model = load_model(model_id)
    torch.manual_seed(stable_seed(seed, "ctw-lora", lora_max))
    cfg = LoraConfig(r=W["rank"], lora_alpha=W["alpha"], lora_dropout=0.0, target_modules=lora_regex(lora_max),
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.train()
    body, head = body_head(model)
    hw, hb = _head_fp32(head)            # FP32 head for the keep KL, as LIW/RPW (bf16 head raised a dtype error on GPU)
    dev = hw.device
    ex = concept_examples(tok, facts, world, rels, sem)
    spe = math.ceil(len(ex) / BATCH)
    warm = max(1, round(C.TRAIN["warmup_frac"] * spe * C.TRAIN["epochs"]))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=W["lr"], weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm))
    rng = random.Random(f"{seed}:ctw-lora:{split}:{world}")
    krng = random.Random(f"{seed}:kl:{split}:{world}")
    ktok = {l: [tok(x, add_special_tokens=False)["input_ids"][:KL_MAXLEN] for x in v if x.strip()]
            for l, v in kl_text.items()}
    pad = tok.pad_token_id
    log = {"arm": "CTW-LoRA", "m": m, "lora_max": lora_max, "world": world, "split": split, "steps": steps,
           "n_examples": len(ex), "warmup": warm, "n_trainable": sum(p.numel() for p in params), "trace": [],
           "status": "ok"}
    order: List[int] = []
    Cm, Cvalid, mu = Cm.to(dev), Cvalid.to(dev), mu.to(dev)
    step = 0
    with train_attention():
        while step < steps:
            if not order:
                order = list(range(len(ex)))
                rng.shuffle(order)
            bt = [ex[i] for i in order[:BATCH]]
            order = order[BATCH:]
            ids, am = _pad([p for p, _, _ in bt], pad, dev)
            rows = torch.arange(len(bt), device=dev)
            last = am.sum(1) - 1
            h = states_at(model, ids, am, m, rows, last)
            rel = torch.tensor([r for _, r, _ in bt], device=dev)
            gold = torch.tensor([g for _, _, g in bt], device=dev)
            task = CT.infonce(h, mu, Cm[rel], Cvalid[rel], gold).mean()
            kl = keep_bg(model, body, hw, hb, ktok, krng, pad, dev)
            loss = task + KEEP_W * kl
            if not torch.isfinite(loss):
                log["status"] = "nonfinite"
                log["nonfinite_step"] = step
                break
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, C.TRAIN["clip"])
            opt.step()
            sched.step()
            step += 1
            if step == 1 or step % log_every == 0 or step == steps:
                log["trace"].append({"step": step, "task": round(float(task), 5), "kl_keep": round(float(kl), 6)})
            if should_stop is not None and should_stop():
                log["status"] = "time_cap"
                break
    log["final_step"] = step
    log["minutes"] = round((time.time() - t0) / 60, 2)
    log["s_per_step"] = round((time.time() - t0) / max(step, 1), 3)
    if out_dir is not None and log["status"] in ("ok", "time_cap"):
        model.eval()
        save_state("lora", model, None, out_dir)
        log["path"] = out_dir
    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return log


def translate_examples(facts: List[dict], world: str, tok, assets: Assets, langs: Sequence[str] = ("de", "ru")):
    """English QA (the W0 examples) plus each fact's DE/RU train phrasings (Phase 1 templates) with the value's
    DE/RU canonical label as the answer. Drop-in for xl.writers.build_examples."""
    ex = []
    for f in facts:
        a = answer_ids(tok, f["answer_" + world], eos=True)
        for q in f["questions_en"]:
            ex.append((prompt_ids(tok, q, EN_INSTRUCTION, "train"), a))
        for l in langs:
            tr, _ = assets.question_sets(l, f["relation"])
            lab = answer_ids(tok, assets.canonical(f["pool"], f["answer_" + world], l), eos=True)
            for q in tr:
                ex.append((prompt_ids(tok, q.format(E=f["entity"]), assets.instruction(l), "train"), lab))
    return ex
