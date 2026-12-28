"""Gate logic. Every check returns PASS / FAIL / INVALID / INCOMPLETE; only PASS unlocks dependent work.
Thresholds come from config and are never edited after results are seen."""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

from . import config as C

ORDER = {"INVALID": 0, "FAIL": 1, "INCOMPLETE": 2, "PASS": 3}


def chk(name, observed, threshold, ok, fail_status="FAIL", borderline=False):
    st = "PASS" if ok else fail_status
    if ok and borderline:
        st = "BORDERLINE"
    return {"check": name, "observed": observed, "threshold": threshold, "status": st}


def worst(statuses: List[str]) -> str:
    s = [("INCOMPLETE" if x == "BORDERLINE" else x) for x in statuses]
    return min(s, key=lambda x: ORDER[x]) if s else "INCOMPLETE"


def health_checks(hc: Dict, world: str, confirm: Optional[Dict] = None) -> List[dict]:
    """hc[lang] from health.compare(). confirm = same structure on the second predesignated batch."""
    G = C.GATE_A
    out = []
    for l, v in hc.items():
        bl_ppl = G["ppl_ratio_max"] - G["borderline_ppl"] < v["ppl_ratio"] <= G["ppl_ratio_max"]
        out.append(chk(f"{world}/{l}/ppl_ratio", round(v["ppl_ratio"], 4), f"<= {G['ppl_ratio_max']}",
                       v["ppl_ratio"] <= G["ppl_ratio_max"], "INVALID", bl_ppl))
        out.append(chk(f"{world}/{l}/ctx_drop", round(v["ctx_drop"], 2), f"<= {G['ctx_drop_max']}",
                       v["ctx_drop"] <= G["ctx_drop_max"], "INVALID",
                       G["ctx_drop_max"] - G["borderline_pts"] < v["ctx_drop"] <= G["ctx_drop_max"]))
        if v.get("qa_drop") is not None:
            out.append(chk(f"{world}/{l}/qa_drop", round(v["qa_drop"], 2), f"<= {G['qa_drop_max']}",
                           v["qa_drop"] <= G["qa_drop_max"], "INVALID",
                           G["qa_drop_max"] - G["borderline_pts"] < v["qa_drop"] <= G["qa_drop_max"]))
        if l in C.REQUIRED_CTX:
            out.append(chk(f"{world}/{l}/ctx_acc", round(v["ctx_acc"], 2), f">= {G['ctx_min']}",
                           v["ctx_acc"] >= G["ctx_min"], "INVALID"))
    if confirm is not None:     # borderline items re-checked on the second batch; must pass there
        for c in out:
            if c["status"] == "BORDERLINE":
                w, l, m = c["check"].split("/")
                v2 = confirm.get(l, {})
                key = {"ppl_ratio": "ppl_ratio", "ctx_drop": "ctx_drop", "qa_drop": "qa_drop"}[m]
                lim = {"ppl_ratio": G["ppl_ratio_max"], "ctx_drop": G["ctx_drop_max"], "qa_drop": G["qa_drop_max"]}[m]
                ok2 = v2.get(key) is not None and v2[key] <= lim
                c["confirm_observed"] = v2.get(key)
                c["status"] = "PASS" if ok2 else "INCOMPLETE"
    return out


def gate_a_writer(res: Dict) -> Dict:
    """res: {"train_status", "health": {"A": hc, "B": hc}, "confirm": {"A":..,"B":..} or None,
    "en": {"acc_A","acc_B","paired_changed","both_correct_unchanged"}, "gap": {lang: boot}, "gen": {lang: rate}}"""
    G = C.GATE_A
    checks = []
    if res.get("train_status") not in (None, "ok"):
        checks.append(chk("training", res.get("train_status"), "ok", False, "INVALID"))
        return {"checks": checks, "status": "INVALID", "reason": "training did not complete cleanly"}
    for w in ("A", "B"):
        checks += health_checks(res["health"][w], w, (res.get("confirm") or {}).get(w))
    en = res["en"]
    checks.append(chk("en/acc_A", round(en["acc_A"], 2), f">= {G['en_acc_min']}", en["acc_A"] >= G["en_acc_min"], "INVALID"))
    checks.append(chk("en/acc_B", round(en["acc_B"], 2), f">= {G['en_acc_min']}", en["acc_B"] >= G["en_acc_min"], "INVALID"))
    checks.append(chk("en/paired_changed", round(en["paired_changed"], 2), f">= {G['en_paired_min']}",
                      en["paired_changed"] >= G["en_paired_min"], "INVALID"))
    checks.append(chk("en/both_correct_unchanged", round(en["both_correct_unchanged"], 2), f">= {G['en_unch_min']}",
                      en["both_correct_unchanged"] >= G["en_unch_min"], "INVALID"))
    for l in C.TARGETS:
        g = res["gap"][l]
        checks.append(chk(f"gap/{l}", {k: round(v, 2) for k, v in g.items() if k != "n_entities"},
                          f"est >= {G['gap_min']} and lo > 0", g["est"] >= G["gap_min"] and g["lo"] > 0, "FAIL"))
    en_gen = res["gen"].get("en", float("nan"))
    for l in C.TARGETS:
        gg = res["gen"].get(l, float("nan"))
        ok = en_gen == en_gen and gg == gg and (en_gen - gg) > 0
        checks.append(chk(f"gen_direction/{l}", {"en": en_gen, l: gg}, "en - target > 0", ok, "INCOMPLETE"))
    if en_gen == en_gen and en_gen < 5.0:
        checks.append(chk("gen/en_nonzero", en_gen, ">= 5 (diagnose if English vanishes outside ranking)", False, "INCOMPLETE"))
    st = worst([c["status"] for c in checks])
    reason = {"INVALID": "unhealthy or did not learn English (no transfer inference)",
              "FAIL": "healthy and learned, but no sufficient transfer gap",
              "INCOMPLETE": "borderline or inconsistent evidence", "PASS": "premise holds for this writer"}[st]
    return {"checks": checks, "status": st, "reason": reason}


def matching(en_a: Dict, en_b: Dict) -> Dict:
    G = C.GATE_A
    da = abs((en_a["acc_A"] + en_a["acc_B"]) / 2 - (en_b["acc_A"] + en_b["acc_B"]) / 2)
    dp = abs(en_a["paired_changed"] - en_b["paired_changed"])
    ok = da <= G["match_acc"] and dp <= G["match_paired"]
    return {"acc_diff": round(da, 2), "paired_diff": round(dp, 2), "status": "PASS" if ok else "INCOMPLETE"}


def gate_a(writers: Dict[str, Dict], match: Dict, adapter_match: Optional[Dict] = None) -> Dict:
    """writers: {"lora": gate_a_writer(...), "full": ..., "adapter": ... (optional)}"""
    core = [writers.get("lora", {}).get("status", "INCOMPLETE"), writers.get("full", {}).get("status", "INCOMPLETE")]
    flags = []
    if "INVALID" in core:
        st, scope = "INVALID", None
    elif "FAIL" in core:
        st, scope = "FAIL", None
    elif "INCOMPLETE" in core or match.get("status") != "PASS":
        st, scope = "INCOMPLETE", None
    else:
        st = "PASS"
        ad = writers.get("adapter")
        if ad is None:
            scope = "two-writer (adapter pending)"
        elif ad["status"] == "PASS" and (adapter_match or {}).get("status") == "PASS":
            scope = "broad (three writers)"
        else:
            scope = "two-writer"
            if ad["status"] == "FAIL" and (adapter_match or {}).get("status") == "PASS":
                flags.append("COUNTEREXAMPLE: healthy adapter writer closes the gap; report its cost as a competing solution")
            if ad["status"] == "PASS" and (adapter_match or {}).get("status") != "PASS":
                flags.append("adapter writer passes but is not acquisition-matched; no three-family claim")
            if ad["status"] in ("INCOMPLETE", "INVALID"):
                scope = f"two-writer (adapter {ad['status']})"
                flags.append(f"adapter writer {ad['status']}: {ad.get('reason', '')}; no three-family claim")
    blocked = [] if st == "PASS" else ["stage3", "stage4"]
    return {"status": st, "scope": scope, "flags": flags, "matching": match, "adapter_matching": adapter_match,
            "writers": {k: {"status": v["status"], "reason": v["reason"]} for k, v in writers.items()},
            "blocked": blocked}


def gate_b_writer(con: Dict) -> Dict:
    """con: {"ours_vs_base": boot (macro), "ours_vs_base_lang": {lang: est}, "ours_vs_none": boot,
    "retention": {lang: {...}, "ok": bool}, "gen_direction": bool, "ours_vs_shuffle": boot, "ours_vs_const": boot}"""
    B = C.GATE_B
    checks = []
    g = con["ours_vs_base"]
    per = con["ours_vs_base_lang"]
    main_ok = g["est"] >= B["gain_min"] and g["lo"] > 0 and all(v > 0 for v in per.values())
    tie = g["est"] <= B["tie_band"]
    checks.append(chk("gain_vs_best_baseline", {"macro": round(g["est"], 2), "lo": round(g["lo"], 2), **{k: round(v, 2) for k, v in per.items()}},
                      f">= {B['gain_min']}, lo > 0, both languages > 0", main_ok, "FAIL" if tie else "INCOMPLETE"))
    gv = con["ours_vs_none"]
    checks.append(chk("gain_vs_no_reader", round(gv["est"], 2), f">= {B['gain_vs_vanilla']}", gv["est"] >= B["gain_vs_vanilla"], "INCOMPLETE"))
    checks.append(chk("retention", con["retention"], f"drops <= {B['retention_max_drop']} pts, PPL ratio <= {C.GATE_A['ppl_ratio_max']}",
                      con["retention"]["ok"], "INVALID"))
    checks.append(chk("generation_direction", con["gen_direction"], "same sign as ranking gain", bool(con["gen_direction"]), "INCOMPLETE"))
    st = worst([c["status"] for c in checks])
    mech = {}
    if con.get("ours_vs_shuffle") is not None:
        mech["effect_item_specific"] = con["ours_vs_shuffle"]["est"] >= B["gain_vs_shuffle"] and con["ours_vs_shuffle"]["lo"] > 0
        mech["ours_vs_shuffle"] = con["ours_vs_shuffle"]
    if con.get("ours_vs_const") is not None:
        mech["ours_vs_const"] = con["ours_vs_const"]
    for k in ("pairing_ablation_R3_vs_R1", "effect_R5_vs_R3"):      # reported, not gating
        if con.get(k) is not None:
            mech[k] = con[k]
    return {"checks": checks, "status": st, "mechanism": mech, "tie": tie}


def gate_b(lora: Dict, full: Optional[Dict], locked: Dict, pivot: Optional[Dict] = None) -> Dict:
    st = lora["status"]
    framing = None
    if st == "PASS":
        framing = "portable across update methods (LoRA-trained reader works on full fine-tuning)" if (full and full["status"] == "PASS") \
            else "writer-specific: report LoRA result; no portability claim"
    flags = []
    if lora.get("tie"):
        flags.append("method ties the best baseline within 3 points: abandon the method contribution")
    if pivot and pivot.get("pivot_beats_ours"):
        flags.append("translate-test pivot matches or beats ours: a practical claim needs latency/cost evidence")
    return {"status": st, "framing": framing, "locked": locked, "lora": lora, "full": full, "pivot": pivot,
            "flags": flags, "blocked": [] if st == "PASS" else ["stage4"]}


def write_decisions(run_dir: str, key: str, value: Dict, remaining_min: Optional[float] = None) -> Dict:
    path = os.path.join(run_dir, "decisions.json")
    d = json.load(open(path)) if os.path.exists(path) else {"protocol": C.PROTOCOL, "gates": {}}
    d["gates"][key] = value
    d["updated"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    if remaining_min is not None:
        d["remaining_authorized_minutes"] = round(remaining_min, 1)
    order = ["A", "B"]
    first_blocked = next((k for k in order if d["gates"].get(k, {}).get("status") not in (None, "PASS")), None)
    d["first_blocked_gate"] = first_blocked
    d["next_permitted"] = ("stage3 (owner may launch)" if d["gates"].get("A", {}).get("status") == "PASS" and "B" not in d["gates"] else
                           "stage4 needs owner authorization" if d["gates"].get("B", {}).get("status") == "PASS" else
                           "pause and report" if first_blocked else "continue")
    from .control import atomic_json
    atomic_json(path, d)
    return d
