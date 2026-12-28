"""Layer-2 diagnosis and world-asymmetry check (owner go-ahead 29 Dec 2026, ACL27_PAPER_PLAN.md section 8.5). GPU, no
training, P1+P2, no reader, the same LoRA step-150 states as the premise (found under the first session's code hash).
  1. Cross direction: RU/HI question -> English answer candidates, and English question -> RU/HI answer candidates
     (held-out phrasings, full candidate pools), paired accuracy on changed facts with entity-clustered 95% CI,
     next to the premise's same-language closed-book numbers.
  2. The parent (no adapter) with the fact supplied, on the same P contexts: accuracy in world A vs world B, all four
     languages, next to the written states' supplied-fact accuracy from the premise.
Usage (repo root, on the VM): python scripts/xl_cross_diag.py --code 59e9d11c0a94"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xl import config as C                       # noqa: E402
from xl import metrics as M                      # noqa: E402
from xl.data import Assets, load_facts           # noqa: E402
from xl.evaluate import run_facts                # noqa: E402
from xl.modeling import load_tokenizer           # noqa: E402
from xl.reader import LoraBank                   # noqa: E402

RECIPE = {"lr": 2e-4, "step": 150}


def job(run, name, cfg, code):
    jid = hashlib.sha256(json.dumps({"name": name, "cfg": cfg, "code": code}, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return os.path.join(run, "jobs", f"{name}__{jid}")


def ci(d):
    return f"{d['est']:.1f} [{d['lo']:.1f}, {d['hi']:.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/xl_v2")
    ap.add_argument("--data", default="data")
    ap.add_argument("--code", required=True)
    a = ap.parse_args()
    t0 = time.time()
    tok, A = load_tokenizer(C.MODEL_ID), Assets.load(a.data)
    fp = os.path.join(a.data, "facts_v2.jsonl")
    splits = list(C.DECISION)
    facts = {s: load_facts(fp, s) for s in splits}
    paths = {f"{s}{w}": json.load(open(os.path.join(job(a.run, f"state_lora_{s}_{w}", RECIPE, a.code), "DONE.json")))["path"]
             for s in splits for w in "AB"}
    bank = LoraBank(paths, C.MODEL_ID)
    rows = {k: [] for k in ("ru>en", "hi>en", "en>ru", "en>hi")}
    parent = {l: [] for l in C.LANGS}
    for s in splits:
        for w in "AB":
            m = bank.use(s + w)
            for l in C.TARGETS:
                rows[f"{l}>en"] += run_facts(m, tok, facts[s], A, w, l, "en", "heldout")
                rows[f"en>{l}"] += run_facts(m, tok, facts[s], A, w, "en", l, "heldout")
        with bank.model.disable_adapter():                                   # the parent, same P contexts
            for w in "AB":
                for l in C.LANGS:
                    parent[l] += run_facts(bank.model, tok, facts[s], A, w, l, l, "heldout", "context")
    prem = json.load(open(os.path.join(a.run, "decisive_premise.json")))
    out = {"splits": splits, "recipe": RECIPE, "code_states": a.code,
           "cross": {k: {**M.summary(v), "paired_ci": M.boot_mean(M.entity_means(M.fact_values(v, True, "paired")))}
                     for k, v in rows.items()},
           "same_language_closed_premise": {l: prem["closed"][l]["paired_changed"] for l in C.LANGS},
           "parent_supplied": {l: {"acc_A": M.rate(v, None, "acc_A"), "acc_B": M.rate(v, None, "acc_B"),
                                   "paired_changed": M.rate(v, True, "paired")} for l, v in parent.items()},
           "written_supplied_premise": {l: {"acc_A": prem["supplied"][l]["acc_A"], "acc_B": prem["supplied"][l]["acc_B"]}
                                        for l in C.LANGS}}
    for l, v in parent.items():
        out["parent_supplied"][l]["A_minus_B"] = out["parent_supplied"][l]["acc_A"] - out["parent_supplied"][l]["acc_B"]
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(a.run, "cross_diag.json"), "w"), indent=1)
    with open(os.path.join(a.run, "cross_diag_predictions.jsonl"), "w") as f:
        for k, v in rows.items():
            for r in v:
                f.write(json.dumps({**r, "probe": k}) + "\n")
        for l, v in parent.items():
            for r in v:
                f.write(json.dumps({**r, "probe": "parent_supplied"}) + "\n")
    print("paired accuracy on changed facts, P1+P2, no reader (95% CI):")
    for l in C.TARGETS:
        print(f"  {l}: same language {out['same_language_closed_premise'][l]:.1f} | {l} question -> en answer "
              f"{ci(out['cross'][l + '>en']['paired_ci'])} | en question -> {l} answer {ci(out['cross']['en>' + l]['paired_ci'])}")
    print(f"  en: same language {out['same_language_closed_premise']['en']:.1f}")
    print("supplied-fact accuracy world A / B: parent vs written state")
    for l in C.LANGS:
        p, w = out["parent_supplied"][l], out["written_supplied_premise"][l]
        print(f"  {l}: parent {p['acc_A']:.1f} / {p['acc_B']:.1f} (A-B {p['A_minus_B']:+.1f}) | written {w['acc_A']:.1f} / {w['acc_B']:.1f}")
    print(f"done in {out['seconds']} s")


if __name__ == "__main__":
    main()
