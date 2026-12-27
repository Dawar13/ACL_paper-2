"""Write facts into the memory with Sparse Memory Finetuning (English by default) and save a World diff.

Each fact is written from its English paraphrase sentences (write_A or write_B) plus English Q/A pairs
in chat format (answer-only loss), so the fact is stored in an extractable way.
Only the top-t TF-IDF rows per batch are updated (RowAdam: Adam moments kept only for touched rows).

Usage:
  python -m wo.train.write_smf --healed runs/healed --facts data/facts.jsonl --split eval --world A \
      --out runs/worlds/eval_A.pt --t 500 --epochs 4 --lr 1e-2
  (calibration: --split calib --pair '#0' --world A ...)
"""
from __future__ import annotations

import argparse
import json
import random
from typing import Dict, List

import torch

from ..model.memory_layer import PKMemory
from ..utils.snapshot import World, capture_world, load_world, snapshot_values
from .smf import access_counts, kl_select, tfidf_select


class RowAdam:
    """Adam restricted to selected rows of mem.values; untouched rows never move."""

    def __init__(self, mems: List[PKMemory], lr: float, betas=(0.9, 0.999), eps=1e-8):
        self.mems, self.lr, self.b1, self.b2, self.eps = mems, lr, betas[0], betas[1], eps
        self.m = [torch.zeros_like(x.values) for x in mems]
        self.v = [torch.zeros_like(x.values) for x in mems]
        self.t = [torch.zeros(x.n_slots, device=x.values.device) for x in mems]

    @torch.no_grad()
    def step(self, rows_per_mem: List[torch.Tensor]) -> None:
        for i, (mem, rows) in enumerate(zip(self.mems, rows_per_mem)):
            g = mem.values.grad
            if g is None or rows.numel() == 0:
                continue
            g = g[rows]
            self.t[i][rows] += 1
            tt = self.t[i][rows].unsqueeze(1)
            self.m[i][rows] = self.b1 * self.m[i][rows] + (1 - self.b1) * g
            self.v[i][rows] = self.b2 * self.v[i][rows] + (1 - self.b2) * g * g
            mhat = self.m[i][rows] / (1 - self.b1 ** tt)
            vhat = self.v[i][rows] / (1 - self.b2 ** tt)
            mem.values[rows] -= self.lr * mhat / (vhat.sqrt() + self.eps)
            mem.values.grad = None


def build_write_items(tok, facts: List[dict], world: str, qa: bool = True) -> List[Dict]:
    items = []
    for f in facts:
        for s in f["write_" + world]:
            ids = tok(s, add_special_tokens=False)["input_ids"]
            items.append({"ids": ids, "loss_from": 0})
        if qa:
            from ..eval.evaluate import build_prompt_ids
            ans = f["answer_" + world]
            for q in f["questions_en"]:
                # same prompt format as evaluation (instruction line + question), so writes and reads match
                p = build_prompt_ids(tok, q, "Answer with only the answer, in one or two words.")
                a = tok(ans, add_special_tokens=False)["input_ids"]
                items.append({"ids": p + a, "loss_from": len(p)})
    return items


def collate(items, pad_id, dev):
    L = max(len(x["ids"]) for x in items)
    ids = torch.full((len(items), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(items), L), dtype=torch.long)
    lab = torch.full((len(items), L), -100, dtype=torch.long)
    for i, x in enumerate(items):
        n = len(x["ids"])
        ids[i, :n] = torch.tensor(x["ids"]); att[i, :n] = 1
        lab[i, x["loss_from"]:n] = torch.tensor(x["ids"][x["loss_from"]:])
    return ids.to(dev), att.to(dev), lab.to(dev)


def write_world(model, tok, mems: List[PKMemory], base_values, facts: List[dict], world: str,
                bg_counts: List[torch.Tensor], bg_total: float, t: int = 500, epochs: int = 4, lr: float = 1e-2,
                bsz: int = 32, select: str = "tfidf", seed: int = 0, name: str = "world", qa: bool = True) -> World:
    dev = mems[0].values.device
    empty = World(rows=[torch.empty(0, dtype=torch.long)] * len(mems), data=[torch.empty(0)] * len(mems))
    load_world(mems, base_values, empty)
    for p in model.parameters():
        p.requires_grad_(False)
    for m in mems:
        m.values.requires_grad_(True)
        m.record = True
    opt = RowAdam(mems, lr=lr)
    items = build_write_items(tok, facts, world, qa=qa)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    rng = random.Random(seed)
    model.train()
    for ep in range(epochs):
        rng.shuffle(items)
        for i in range(0, len(items), bsz):
            ids, att, lab = collate(items[i:i + bsz], pad_id, dev)
            loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            rows = []
            for m, bc in zip(mems, bg_counts):
                c = access_counts(m, att)
                sel = tfidf_select(c, bc.to(dev), t, bg_total) if select == "tfidf" else kl_select(c, bc.to(dev), t)
                rows.append(sel)
            loss.backward()
            opt.step(rows)
        print(f"[write {name}] epoch {ep} loss {loss.item():.4f}", flush=True)
    for m in mems:
        m.record = False
        m.last_routing = None
        m.values.requires_grad_(False)
    model.eval()
    return capture_world(mems, base_values, name=name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--healed", default="runs/healed")
    ap.add_argument("--facts", default="data/facts.jsonl")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--pair", default=None, help="calibration pair tag, e.g. '#0'")
    ap.add_argument("--world", default="A", choices=["A", "B"])
    ap.add_argument("--t", type=int, default=500)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--bsz", type=int, default=32)
    ap.add_argument("--select", default="tfidf", choices=["tfidf", "kl"])
    ap.add_argument("--no_qa", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .heal import load_memory
    from ..model.retrofit import attach_memory
    import os

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev)
    healed = torch.load(os.path.join(args.healed, "memory.pt"))
    a = healed["extra"]["args"]
    mems = attach_memory(model, [int(x) for x in a["layers"].split(",")], languages=(),
                         n_sub=a["n_sub"], topk=a["topk"], d_key=a["d_key"])
    for m in mems:
        m.float()
    extra = load_memory(mems, os.path.join(args.healed, "memory.pt"))
    base = snapshot_values(mems)
    facts = [json.loads(l) for l in open(args.facts)]
    facts = [f for f in facts if f["split"] == args.split and (args.pair is None or f["pair"] == args.pair)]
    w = write_world(model, tok, mems, base, facts, args.world, extra["background_counts"], extra["background_total"],
                    t=args.t, epochs=args.epochs, lr=args.lr, bsz=args.bsz, select=args.select,
                    name=f"{args.split}{args.pair or ''}_{args.world}", qa=not args.no_qa)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    w.save(args.out)
    print("saved", args.out, "rows per layer:", [int(r.numel()) for r in w.rows])


if __name__ == "__main__":
    main()
