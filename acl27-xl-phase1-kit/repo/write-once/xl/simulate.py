"""Synthetic decision paths (CPU). Used by tests and by `python -m xl.run simulate`; figures are watermarked
SYNTHETIC TEST and the publication exporter refuses them."""
from __future__ import annotations

import json
import os
from typing import Dict

from . import config as C
from . import gates as G


def hc(ppl=1.03, ctx_drop=0.5, qa_drop=0.5, ctx_acc=97.0):
    return {l: {"ppl_ratio": ppl, "ctx_drop": ctx_drop, "qa_drop": qa_drop, "ctx_acc": ctx_acc} for l in C.LANGS}


def writer_res(ppl=1.03, en_acc=86.0, en_pair=78.0, gap=45.0, gap_lo=38.0, gen_en=60.0, gen_t=10.0, ctx_drop=0.5,
               confirm=None, status="ok"):
    return {"train_status": status, "health": {"A": hc(ppl, ctx_drop), "B": hc(ppl, ctx_drop)}, "confirm": confirm,
            "en": {"acc_A": en_acc, "acc_B": en_acc - 1, "paired_changed": en_pair, "both_correct_unchanged": en_pair + 5},
            "gap": {l: {"est": gap, "lo": gap_lo, "hi": gap + 7, "n_entities": 100} for l in C.LANGS if l != "en"},
            "gen": {"en": gen_en, "de": gen_t, "ru": gen_t, "hi": gen_t}}


def boot(est, lo=None):
    return {"est": est, "lo": est - 6 if lo is None else lo, "hi": est + 6, "n_entities": 200}


def contrasts(gain=14.0, vs_none=30.0, ret_ok=True, gen=True, shuffle=6.0):
    return {"ours_vs_base": boot(gain), "ours_vs_base_lang": {"ru": gain + 1, "hi": gain - 1},
            "ours_vs_none": boot(vs_none), "retention": {"ok": ret_ok}, "gen_direction": gen,
            "ours_vs_shuffle": boot(shuffle), "ours_vs_const": boot(shuffle)}


SCENARIOS = {
    "damaged_A": lambda: G.gate_a({"lora": G.gate_a_writer(writer_res(ppl=3.2)), "full": G.gate_a_writer(writer_res())},
                                  G.matching(writer_res()["en"], writer_res()["en"])),
    "did_not_learn": lambda: G.gate_a({"lora": G.gate_a_writer(writer_res(en_acc=41.0, en_pair=20.0)),
                                       "full": G.gate_a_writer(writer_res())}, {"status": "PASS"}),
    "no_gap": lambda: G.gate_a({"lora": G.gate_a_writer(writer_res(gap=8.0, gap_lo=2.0)), "full": G.gate_a_writer(writer_res())},
                               {"status": "PASS"}),
    "unmatched": lambda: G.gate_a({"lora": G.gate_a_writer(writer_res()), "full": G.gate_a_writer(writer_res(en_acc=95.0, en_pair=90.0))},
                                  G.matching(writer_res()["en"], writer_res(en_acc=95.0, en_pair=90.0)["en"])),
    "borderline_unconfirmed": lambda: G.gate_a({"lora": G.gate_a_writer(writer_res(ppl=1.095)), "full": G.gate_a_writer(writer_res())},
                                               {"status": "PASS"}),
    "borderline_confirmed": lambda: G.gate_a({"lora": G.gate_a_writer(writer_res(ppl=1.095, confirm={"A": hc(1.05), "B": hc(1.05)})),
                                              "full": G.gate_a_writer(writer_res())}, {"status": "PASS"}),
    "adapter_failed": lambda: G.gate_a({"lora": G.gate_a_writer(writer_res()), "full": G.gate_a_writer(writer_res()),
                                        "adapter": G.gate_a_writer(writer_res(status="nonfinite"))}, {"status": "PASS"}, {"status": "PASS"}),
    "adapter_counterexample": lambda: G.gate_a({"lora": G.gate_a_writer(writer_res()), "full": G.gate_a_writer(writer_res()),
                                                "adapter": G.gate_a_writer(writer_res(gap=5.0, gap_lo=-1.0))}, {"status": "PASS"}, {"status": "PASS"}),
    "broad_pass": lambda: G.gate_a({"lora": G.gate_a_writer(writer_res()), "full": G.gate_a_writer(writer_res()),
                                    "adapter": G.gate_a_writer(writer_res())}, {"status": "PASS"}, {"status": "PASS"}),
    "english_gen_vanishes": lambda: G.gate_a({"lora": G.gate_a_writer(writer_res(gen_en=1.0, gen_t=0.0)), "full": G.gate_a_writer(writer_res())},
                                             {"status": "PASS"}),
    "reader_tie": lambda: G.gate_b(G.gate_b_writer(contrasts(gain=2.0)), G.gate_b_writer(contrasts(gain=2.0)), {}),
    "reader_ambiguous": lambda: G.gate_b(G.gate_b_writer(contrasts(gain=5.5)), None, {}),
    "reader_damages_language": lambda: G.gate_b(G.gate_b_writer(contrasts(ret_ok=False)), None, {}),
    "reader_lora_only": lambda: G.gate_b(G.gate_b_writer(contrasts()), G.gate_b_writer(contrasts(gain=1.0, vs_none=4.0)), {}),
    "reader_genuine_pass": lambda: G.gate_b(G.gate_b_writer(contrasts()), G.gate_b_writer(contrasts(gain=11.0)), {}),
}

EXPECTED = {"damaged_A": "INVALID", "did_not_learn": "INVALID", "no_gap": "FAIL", "unmatched": "INCOMPLETE",
            "borderline_unconfirmed": "INCOMPLETE", "borderline_confirmed": "PASS", "adapter_failed": "PASS",
            "adapter_counterexample": "PASS", "broad_pass": "PASS", "english_gen_vanishes": "INCOMPLETE",
            "reader_tie": "FAIL", "reader_ambiguous": "INCOMPLETE", "reader_damages_language": "INVALID",
            "reader_lora_only": "PASS", "reader_genuine_pass": "PASS"}


def run_all(out_dir: str) -> Dict:
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    for name, fn in SCENARIOS.items():
        r = fn()
        res[name] = {"status": r["status"], "expected": EXPECTED[name], "ok": r["status"] == EXPECTED[name],
                     "scope": r.get("scope"), "framing": r.get("framing"), "flags": r.get("flags"), "blocked": r.get("blocked")}
    json.dump(res, open(os.path.join(out_dir, "simulation.json"), "w"), indent=1)
    # mock run for the figure pipeline
    W = {k: {**writer_res(), "gate": G.gate_a_writer(writer_res()),
             "langs": {l: {"paired_changed": v} for l, v in zip(C.LANGS, (78, 40, 22, 12))},
             "attempts": [{"records": [{"en_acc_heldout": a, "health": hc(p)} for a, p in ((60, 1.01), (82, 1.03), (88, 1.05))]}]}
         for k in ("lora", "full")}
    json.dump(W, open(os.path.join(out_dir, "writers.json"), "w"))
    json.dump({"synthetic": True}, open(os.path.join(out_dir, "manifest.json"), "w"))
    from .report import fig_gate_a
    fig_gate_a(out_dir, os.path.join(out_dir, "figures"), synthetic=True)
    bad = [k for k, v in res.items() if not v["ok"]]
    print(json.dumps(res, indent=1))
    print("ALL DECISION PATHS AS EXPECTED" if not bad else f"MISMATCH: {bad}")
    return res
