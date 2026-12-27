"""Out-of-domain perplexity check (heal check revised 27 Dec, and the cost of writing).

Measures token perplexity on FLORES-200 devtest (1,012 sentences per language) for:
  original : the pretrained model, no memory
  healed   : + healed memory (base values)
  written  : + healed memory with a world loaded (--world), i.e. after SMF writing
The heal check is one-sided: healed may be lower than original, but at most +2% higher (configs/phase1.yaml).

  python -m wo.eval.ppl_check --healed runs/healed_x --flores ~/flores200_dataset --langs en,de,ru,hi \
      [--world runs/worlds/eval_A.pt] --out reports/ppl_x.json
"""
from __future__ import annotations

import argparse
import json
import os

import torch

FLORES = {"en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn", "ru": "rus_Cyrl", "hi": "hin_Deva",
          "ar": "arb_Arab", "zh": "zho_Hans"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--healed", required=True)
    ap.add_argument("--flores", required=True, help="dir of the extracted flores200_dataset")
    ap.add_argument("--langs", default="en,de,ru,hi")
    ap.add_argument("--world", default=None)
    ap.add_argument("--max_increase", type=float, default=0.02)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from ..model.retrofit import attach_memory
    from ..train.heal import load_memory, perplexity
    from ..utils.snapshot import World, load_world, snapshot_values

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    texts = {}
    for l in args.langs.split(","):
        with open(os.path.join(args.flores, "devtest", f"{FLORES[l]}.devtest"), encoding="utf-8") as f:
            texts[l] = [x.strip() for x in f if x.strip()]
    res = {"n_sentences": {l: len(t) for l, t in texts.items()}, "source": "FLORES-200 devtest"}
    res["original"] = {l: perplexity(model, tok, t, dev) for l, t in texts.items()}
    a = torch.load(os.path.join(args.healed, "memory.pt"))["extra"]["args"]
    mems = attach_memory(model, [int(x) for x in a["layers"].split(",")], languages=(),
                         n_sub=a["n_sub"], topk=a["topk"], d_key=a["d_key"])
    for m in mems:
        m.float()
    load_memory(mems, os.path.join(args.healed, "memory.pt"))
    res["healed"] = {l: perplexity(model, tok, t, dev) for l, t in texts.items()}
    res["healed_rel_change"] = {l: res["healed"][l] / res["original"][l] - 1 for l in texts}
    res["heal_check_pass"] = all(v <= args.max_increase for v in res["healed_rel_change"].values())
    if args.world:
        base = snapshot_values(mems)
        load_world(mems, base, World.load(args.world).to(dev))
        res["world"] = args.world
        res["written"] = {l: perplexity(model, tok, t, dev) for l, t in texts.items()}
        res["written_rel_change_vs_original"] = {l: res["written"][l] / res["original"][l] - 1 for l in texts}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
