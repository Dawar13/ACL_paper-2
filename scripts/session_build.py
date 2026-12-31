"""Build the study session S for one parent model on the VM (contract: reports/study/ARCHITECTURE.md, "Session S")."""
from __future__ import annotations

import gc
import json
import os

import torch

from xl.data import load_facts
from xl.modeling import layers, load_model, load_tokenizer
from xl.study import assets as SA
from xl.study import bench as B
from xl.study.common import TimeUp

PLAIN = {"q7base", "l8base"}       # base models: plain "Question: ... Answer:" wrapper (instruction §6)


def facts_all():
    P = load_facts("data/facts_v2.jsonl")
    dev = [json.loads(l) for l in open("data_ctw/dev_facts.jsonl", encoding="utf-8")]
    return {"P1": [f for f in P if f["split"] == "P1"], "P2": [f for f in P if f["split"] == "P2"], "DEV": dev}


def build(Rn, key, path, tiny=False):
    tok = load_tokenizer(path)
    m = load_model(path)
    S = {"key": key, "mid": path, "tok": tok, "m": m, "pad": tok.pad_token_id, "nb": len(layers(m)),
         "out": Rn.dir, "log": Rn.mark, "left": Rn.left, "wrapper": "plain" if key in PLAIN else "eval",
         "dump": lambda name, rows, **t: Rn.dump(f"{key}_{name}", rows, model=key, **t), "Rn": Rn, "tiny": tiny}
    S["A"] = SA.load_assets()
    S["facts"] = facts_all()
    try:
        S["native_cands"], S["native_pools"] = B.load_native_candidates()
    except Exception as e:  # noqa: BLE001
        S["native_cands"], S["native_pools"] = [], {}
        Rn.mark(f"native candidates unavailable: {e!r}")
    S["flores"] = {}
    for split in ("dev", "devtest"):
        try:
            S["flores"][split] = B.load_flores(split=split)
        except Exception as e:  # noqa: BLE001
            Rn.mark(f"FLORES {split} unavailable: {e!r}")
    if S["A"].notes:
        Rn.mark(f"assets notes: {S['A'].notes[-1][:300]}")
    Rn.out["models"].setdefault(key, {})["n_blocks"] = S["nb"]

    def clear():
        for k in list(S):
            S.pop(k)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    S["clear"] = clear
    return S
