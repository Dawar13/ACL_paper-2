"""CLI: evaluate reading of evaluation facts across languages, worlds and conditions.

Examples:
  # Gate 1: vanilla SMF, memory + ceiling + routing replay
  python -m wo.eval.run_eval --healed runs/healed --worlds runs/worlds --langs en,de,ru,hi \
      --conditions memory,ceiling,replay --tag vanilla --out results/gate1
  # Gate 2: with trained adapters
  python -m wo.eval.run_eval --healed runs/healed --worlds runs/worlds --langs de,ru,hi \
      --adapters runs/adapters/paired_effect.pt --conditions memory --tag paired_effect --out results/gate2
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from ..model.retrofit import add_language, attach_memory
from ..utils.snapshot import World, memories_checksum, snapshot_values
from .evaluate import evaluate, save_rows


def load_adapters(mems, path):
    st = torch.load(path)
    meta = st["meta"]
    for i, m in enumerate(mems):
        for k, d in st[f"mem{i}"].items():
            m.add_language(k)
            m.q_adapters[k].load_state_dict(d["q"])
            m.o_adapters[k].load_state_dict(d["o"])
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--healed", default="runs/healed")
    ap.add_argument("--worlds", default="runs/worlds")
    ap.add_argument("--facts", default="data/facts.jsonl")
    ap.add_argument("--data", default="data")
    ap.add_argument("--split", default="eval")
    ap.add_argument("--langs", default="en,de,ru,hi")
    ap.add_argument("--conditions", default="memory,ceiling")
    ap.add_argument("--question_set", default="questions")
    ap.add_argument("--adapters", default=None)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--generation", action="store_true")
    ap.add_argument("--ceiling_world", default=None,
                    help="world file loaded for the ceiling condition (default: base memory); measures what writing costs")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ..train.heal import load_memory
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    if args.adapters:  # build adapters at the rank they were trained with
        args.rank = torch.load(args.adapters, map_location="cpu")["meta"]["rank"]
    healed = torch.load(os.path.join(args.healed, "memory.pt"))
    a = healed["extra"]["args"]
    mems = attach_memory(model, [int(x) for x in a["layers"].split(",")], languages=(),
                         n_sub=a["n_sub"], topk=a["topk"], d_key=a["d_key"], adapter_rank=args.rank)
    for m in mems:
        m.float()
    load_memory(mems, os.path.join(args.healed, "memory.pt"))
    base = snapshot_values(mems)
    meta = load_adapters(mems, args.adapters) if args.adapters else None
    conds = args.conditions.split(",")
    needs_worlds = any(c in ("memory", "replay") for c in conds)  # ceiling reads the base memory only
    worlds = ({w: World.load(os.path.join(args.worlds, f"{args.split}_{w}.pt")).to(dev) for w in "AB"}
              if needs_worlds else {})

    facts = [json.loads(l) for l in open(args.facts, encoding="utf-8")]
    facts = [f for f in facts if f["split"] == args.split][: args.limit]
    labels = json.load(open(os.path.join(args.data, "labels.json"), encoding="utf-8"))
    tpl_en = json.load(open(os.path.join(args.data, "templates_en.json"), encoding="utf-8"))
    os.makedirs(args.out, exist_ok=True)
    integrity = {}
    for lang in args.langs.split(","):
        tpl = tpl_en if lang == "en" else json.load(open(os.path.join(args.data, f"templates_{lang}.json"), encoding="utf-8"))
        adapter_lang = None
        if meta is not None and lang != "en":
            adapter_lang = "shared" if meta.get("shared") else lang
        cw = World.load(args.ceiling_world).to(dev) if args.ceiling_world else None
        for cond in conds:
            rows = evaluate(model, tok, facts, lang, tpl, labels, worlds, base,
                            condition="ceiling" if cond == "ceiling" else "memory",
                            question_set=args.question_set, adapter_lang=adapter_lang,
                            use_generation=args.generation,
                            replay_en_templates=tpl_en if cond == "replay" else None, ceiling_world=cw)
            for r in rows:
                r["method"] = args.tag
                r["condition"] = cond
            save_rows(rows, os.path.join(args.out, f"{args.tag}_{lang}_{cond}.jsonl"))
            print(f"{args.tag} {lang} {cond}: acc_A={sum(r['correct_A'] for r in rows)/len(rows):.3f} "
                  f"acc_B={sum(r['correct_B'] for r in rows)/len(rows):.3f}", flush=True)
    # integrity: evaluation worlds on disk are unchanged by evaluation (and adapters never touched them)
    if needs_worlds:
        import hashlib
        integrity["world_files_sha256"] = {
            w: hashlib.sha256(open(os.path.join(args.worlds, f"{args.split}_{w}.pt"), "rb").read()).hexdigest()
            for w in "AB"}
    integrity["memory_checksum_after_eval"] = memories_checksum(mems)
    integrity["args"] = vars(args)
    name = f"{args.tag}_{'-'.join(args.langs.split(','))}_{'-'.join(conds)}_integrity.json"
    json.dump(integrity, open(os.path.join(args.out, name), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
