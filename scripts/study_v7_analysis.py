"""v7 laptop analysis (no GPU): the B arms and the fixed decision rules, E1 against the fixed prediction, E2, the M1
last-block check, LPI, and the cap law. Definitions: reports/FOUND_BUT_NOT_SAID_V7_INSTRUCTION.md and the 1 Jan
06:05 UTC block of reports/DECISIONS_LOG.md (fixed before the B-arm results were read).

Reads the saved per-item files through study_results (xl_out/study/*/x/runs/study/*/pred). Writes
xl_out/study/v7/v7_analysis.json. study_v7_report.py turns that JSON into tables and figures.

  python scripts/study_v7_analysis.py
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
import study_results as SR  # noqa: E402
import study_data_jan1_s34 as S34  # noqa: E402
import study_data_jan1_s57 as S57  # noqa: E402
from xl.study import metrics as M  # noqa: E402

MODELS = ("q7", "l8")
SEEN = ("de", "ru")                                               # JA is trained but not a test language
HELD = ("tr", "hi", "zh", "as", "fr", "es", "ur", "zh-Hant")
T7CMP = ("hi", "zh", "as", "ur")                                  # held-out ∩ T7's paired languages
NON_EN = SEEN + HELD
B_ARMS = ("B1", "B5", "B2", "B4")
SIMPLEST = ("B5", "B1", "B2", "B4")                               # least to most machinery (DECISIONS_LOG)
E1_LANGS = ("de", "tr", "ru", "hi", "zh", "as")
E1_ARMS = ("T1", "T7", "parent-native")
OUT = os.path.join(SR.ROOT, "v7", "v7_analysis.json")


def files(m: str, arm: str):
    if arm in B_ARMS:
        return (f"{m}_bat_{arm}_P1A", f"{m}_bat_{arm}_P1B")
    if arm == "T10":
        return (f"{m}_bat_T10_P1A", f"{m}_bat_T10_P1B")
    return S34.files(m, arm)


def have(m: str, arm: str) -> bool:
    return all(n in SR.files() for n in files(m, arm))


def rows_of(m: str, arm: str) -> List[dict]:
    return SR.load(*files(m, arm))


def paired(arm: str, lang: str) -> bool:
    return S34.paired_arm(arm, lang)


def ent_table(rows: Sequence[dict], lang: str, fmt: str, pair: bool) -> Dict[str, float]:
    """Entity means of the changed-fact indicator: paired over both worlds, or world A only."""
    rs = [r for r in rows if r.get("fmt") == fmt and r.get("q_lang") == lang and r.get("condition", "closed") == "closed"]
    if not pair:
        rs = [r for r in rs if r.get("world") == "A"]
    return M.entity_means(M.fact_values(rs, kind="paired" if pair else "any"))


def pct(r: Dict) -> Dict:
    return {k: (round(100 * v, 2) if isinstance(v, float) and np.isfinite(v) and k in ("est", "lo", "hi") else v)
            for k, v in r.items() if k in ("est", "lo", "hi", "n_entities")}


# ------------------------------------------------------------------ B arms: per-language tables and pooled rules
def arm_tables(fmt: str = "F3") -> Dict:
    """{model: {arm: {lang: entity table}}} for T1, T7, the B arms and T10-all, every language."""
    out = {}
    for m in MODELS:
        out[m] = {}
        for arm in ("T1", "T7") + B_ARMS + ("T10-all",):
            if not have(m, arm):
                continue
            rs = rows_of(m, arm)
            out[m][arm] = {l: ent_table(rs, l, fmt, paired(arm, l)) for l in ("en",) + NON_EN}
    return out


def per_lang(T: Dict) -> Dict:
    return {m: {a: {l: pct(M.boot_mean(t)) for l, t in d.items() if t} for a, d in A.items()} for m, A in T.items()}


def pooled(T: Dict, m: str, arms: Sequence[str], langs: Sequence[str]) -> Dict:
    """Equal-weight mean over langs of each arm's entity mean, and every pairwise difference, on one shared draw."""
    tabs = {f"{a}/{l}": T[m][a][l] for a in arms for l in langs if a in T[m] and T[m][a].get(l)}
    ok = [a for a in arms if all(f"{a}/{l}" in tabs for l in langs)]
    st = {a: (lambda mm, a=a: float(np.mean([mm[f"{a}/{l}"] for l in langs]))) for a in ok}
    for i, a in enumerate(ok):
        for b in ok[i + 1:]:
            st[f"{a}-{b}"] = (lambda mm, a=a, b=b: float(np.mean([mm[f"{a}/{l}"] - mm[f"{b}/{l}"] for l in langs])))
    res = M.boot_stats(tabs, st, universe="union")
    return {k: pct(v) for k, v in res.items()}


def diff(P: Dict, a: str, b: str) -> Optional[Dict]:
    if f"{a}-{b}" in P:
        return P[f"{a}-{b}"]
    if f"{b}-{a}" in P:
        r = P[f"{b}-{a}"]
        return {"est": -r["est"], "lo": -r["hi"], "hi": -r["lo"], "n_entities": r.get("n_entities")}
    return None


def rules(T: Dict) -> Dict:
    out = {}
    for m in MODELS:
        out[m] = {}
        for pool, langs, t7langs in (("seen", SEEN, SEEN), ("held-out", HELD, T7CMP)):
            P = pooled(T, m, ("T1",) + B_ARMS, langs)
            Q = pooled(T, m, ("T7",) + B_ARMS, t7langs)
            d = lambda a, b: diff(P, a, b)  # noqa: E731
            r1 = d("B1", "B5"); r2a = d("B5", "B1"); b1t1 = d("B1", "T1"); b5t1 = d("B5", "T1"); b2t1 = d("B2", "T1")
            b4t7 = diff(Q, "B4", "T7")
            fire = {
                "1": bool(r1 and r1["est"] >= 15 and r1["lo"] > 0),
                "2": bool(r2a and abs(r2a["est"]) <= 5 and b1t1["est"] >= 15 and b5t1["est"] >= 15),
                "3": bool(b1t1 and b5t1 and b2t1 and b4t7 and max(abs(b1t1["est"]), abs(b5t1["est"]), abs(b2t1["est"])) <= 5
                          and abs(b4t7["est"]) <= 5),
                "4": bool(b4t7 and b4t7["est"] <= -15 and b4t7["hi"] < 0),
            }
            out[m][pool] = {"langs": list(langs), "t7_langs": list(t7langs), "pooled": P, "pooled_vs_T7": Q,
                            "B1-B5": r1, "B1-T1": b1t1, "B5-T1": b5t1, "B2-T1": b2t1, "B4-T7": b4t7, "fires": fire}
        Q = out[m]["held-out"]["pooled_vs_T7"]
        method = None
        for a in SIMPLEST:
            r = diff(Q, a, "T7")
            if r and r["hi"] >= 0:
                method = a
                break
        out[m]["method"] = {"arm": method, "vs_T7": {a: diff(Q, a, "T7") for a in SIMPLEST}}
    return out


# ------------------------------------------------------------------ LPI and M1 per arm
def lpi_table(T_rows: Dict) -> Dict:
    out = {}
    for m in MODELS:
        out[m] = {}
        for arm in ("T1", "T7") + B_ARMS:
            if not have(m, arm):
                continue
            rs = [r for r in rows_of(m, arm) if r.get("fmt") == "F3" and r.get("condition", "closed") == "closed"
                  and r.get("changed")]
            d = {}
            for pool, langs in (("seen", SEEN), ("held-out", HELD), ("t7cmp", T7CMP)):
                sel = [r for r in rs if r["q_lang"] in langs and (paired(arm, r["q_lang"]) or r["world"] == "A")]
                d[pool] = {k: (round(float(v), 3) if isinstance(v, float) else v) for k, v in M.lpi(sel).items()
                           if k in ("est", "lo", "hi", "n_entities")}
            out[m][arm] = d
    return out


M1_NAMES = {"T1": "{m}_m1_T1", "T7": "{m}_m1_T7", "B1": "{m}_m1_B1", "B5": "{m}_m1_B5", "B2": "{m}_m1_B2",
            "B4": "{m}_m1_B4"}


def m1_table() -> Dict:
    out = {}
    for m in MODELS:
        out[m] = {}
        for arm, pat in M1_NAMES.items():
            n = pat.format(m=m)
            if n not in SR.files():
                continue
            rs = SR.load(n)
            out[m][arm] = {l: S57.m1_stats(rs, l) for l in ("en",) + E1_LANGS if S57.m1_stats(rs, l)}
    return out


# ------------------------------------------------------------------ E1
def e1(m: str) -> Dict:
    """Per arm and language: F1 direct, E1a (pipeline), E1b (one prompt, last answer), found (the state's F2),
    pred_parent = found AND the parent's G5c translation of the gold is right (on items whose gold is in G5),
    pred_self = found AND this state's own translation is right. Entity-clustered, world A, template 0."""
    trans = S34.g5_translatable(m)
    res = {}
    for arm in E1_ARMS:
        n = f"{m}_e1_{arm}"
        if n not in SR.files():
            continue
        rs = SR.load(n)
        by = defaultdict(dict)
        for r in rs:
            by[(r["fact_id"], r["q_lang"])][r["fmt"]] = r
        res[arm] = {}
        for l in E1_LANGS + ("pooled",):
            langs = E1_LANGS if l == "pooled" else (l,)
            tabs = defaultdict(lambda: defaultdict(list))
            for (fid, ql), d in by.items():
                if ql not in langs or not all(k in d for k in ("F1", "E1a", "E1b")):
                    continue
                a = d["E1a"]
                e = a["entity"] if arm != "parent-native" else fid
                tr = trans.get((a["relation"], str(a["gold"]), ql))
                vals = {"F1": float(bool(d["F1"]["correct"])), "E1a": float(bool(a["correct"])),
                        "E1b": float(bool(d["E1b"]["correct"])), "found": float(bool(a.get("correct_en"))),
                        "pred_self": float(bool(a.get("pred_self")))}
                key = (ql, e)
                for k, v in vals.items():
                    tabs[k][key].append(v)
                if tr is not None:
                    for k in ("F1", "E1a", "E1b", "found"):
                        tabs[k + "|g5"][key].append(vals[k])
                    tabs["pred_parent"][key].append(float(bool(a.get("correct_en")) and tr))
            # cluster = entity; a language-pooled table averages each entity's per-language means
            T = {}
            for k, d in tabs.items():
                per = defaultdict(list)
                for (ql, e), v in d.items():
                    per[e].append(float(np.mean(v)))
                T[k] = {e: float(np.mean(v)) for e, v in per.items()}
            st = {k: (lambda mm, k=k: mm[k]) for k in T}
            if "E1a|g5" in T and "pred_parent" in T:
                st["E1a-pred_parent"] = lambda mm: mm["E1a|g5"] - mm["pred_parent"]
                st["F1-pred_parent"] = lambda mm: mm["F1|g5"] - mm["pred_parent"]
            st["E1a-F1"] = lambda mm: mm["E1a"] - mm["F1"]
            st["E1b-F1"] = lambda mm: mm["E1b"] - mm["F1"]
            st["E1a-pred_self"] = lambda mm: mm["E1a"] - mm["pred_self"]
            R = M.boot_stats(dict(T), st, universe="union")
            R = {k: pct(v) for k, v in R.items()}
            R["n_items"] = sum(len(v) for v in tabs["F1"].values())
            R["n_items_g5"] = sum(len(v) for v in tabs.get("pred_parent", {}).values())
            res[arm][l] = R
        # E1b output categories (what the one-prompt chain wrote)
        cats = defaultdict(int)
        for d in by.values():
            if "E1b" in d:
                cats[d["E1b"].get("cat")] += 1
        res[arm]["e1b_cats"] = dict(cats)
    return res


def e1_checks(E: Dict) -> Dict:
    """The fixed prediction: T1 chain within ±10 of found AND translatable, and ≥ direct F1 + 30 in DE, RU, ZH;
    T7 chain ≈ direct (within 5, the DECISIONS_LOG tolerance)."""
    out = {}
    for m, d in E.items():
        t1, t7 = d.get("T1", {}), d.get("T7", {})
        out[m] = {"T1_within10": {l: abs(t1[l]["E1a-pred_parent"]["est"]) <= 10 for l in E1_LANGS + ("pooled",)
                                  if l in t1 and "E1a-pred_parent" in t1[l]},
                  "T1_plus30": {l: t1[l]["E1a-F1"]["est"] >= 30 for l in ("de", "ru", "zh") if l in t1},
                  "T7_chain_eq_direct": {l: abs(t7[l]["E1a-F1"]["est"]) <= 5 for l in E1_LANGS + ("pooled",)
                                         if l in t7}}
    return out


# ------------------------------------------------------------------ E2
def e2() -> Dict:
    R7 = SR.results("v7")
    prev = SR.results("vl-a").get("l8:M7abl", {})
    return {"v7": R7.get("l8:E2"), "T1_reference": "DATA_FOR_METHOD_JAN1 §5.4: Llama T1 EN-off effect − random = "
            "−8.2 [−10.7, −5.9] (vl-a l8:M7abl)", "T1_raw_keys": sorted(prev)[:20] if isinstance(prev, dict) else None}


# ------------------------------------------------------------------ cap law
def cap_cells() -> List[Dict]:
    """One cell per arm × model × non-EN language: actual F1 (paired where the arm is paired, else world A) and
    predicted = share found (F4) AND the parent can translate the gold (G5c), both over items with known
    translatability; entity-clustered CIs (S34.boot_ratio). T1-chain cells: E1a vs the same prediction, world A."""
    cells = []
    for m in MODELS:
        trans = S34.g5_translatable(m)
        for arm in ("T1", "T7") + B_ARMS + ("T10", "T10-all"):
            if not have(m, arm):
                continue
            rs = rows_of(m, arm)
            for l in NON_EN:
                pr = paired(arm, l)
                its = [it for it in S34.build_items(rs, [], l, trans, paired=pr, found_fmt="F4") if it["trans"] is not None]
                if not its:
                    continue
                cells.append({"model": m, "arm": arm, "lang": l, "paired": pr, "n": len(its),
                              "group": "external" if arm.startswith("T10") else ("failure" if arm == "T1" else "self"),
                              "actual": pct(S34.boot_ratio(its, lambda it: it["f1"], lambda it: 1.0)),
                              "pred": pct(S34.predicted_two_step(its))})
        # T1 chain (E1a) on the E1 languages, world A: prediction from the same T1 battery items (F4 found, world A)
        n = f"{m}_e1_T1"
        if n in SR.files() and have(m, "T1"):
            e1r = {(r["fact_id"], r["q_lang"]): r for r in SR.load(n) if r["fmt"] == "E1a"}
            rs = rows_of(m, "T1")
            for l in E1_LANGS:
                its = []
                for it in S34.build_items(rs, [], l, trans, paired=False, found_fmt="F4"):
                    r = e1r.get((it["fact_id"], l))
                    if it["trans"] is None or r is None:
                        continue
                    its.append(dict(it, f1=float(bool(r["correct"]))))
                if its:
                    cells.append({"model": m, "arm": "T1-chain", "lang": l, "paired": False, "n": len(its),
                                  "group": "self",
                                  "actual": pct(S34.boot_ratio(its, lambda it: it["f1"], lambda it: 1.0)),
                                  "pred": pct(S34.predicted_two_step(its))})
    return cells


def fit(cells: Sequence[Dict], draws: int = M.DRAWS, seed: int = M.SEED) -> Dict:
    """OLS actual = a + b·pred over cells; a cell bootstrap (2,000 draws, seed 270129) for CIs of a, b, R², the mean
    residual and the share of cells within ±10 points."""
    x = np.array([c["pred"]["est"] for c in cells], float)
    y = np.array([c["actual"]["est"] for c in cells], float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 3:
        return {"n_cells": n}

    def one(xx, yy):
        b, a = np.polyfit(xx, yy, 1)
        r = yy - (a + b * xx)
        r2 = 1 - (r ** 2).sum() / ((yy - yy.mean()) ** 2).sum() if np.var(yy) > 0 else float("nan")
        return a, b, r2, float(np.mean(yy - xx)), float(np.mean(np.abs(yy - xx) <= 10))

    est = one(x, y)
    rng = np.random.default_rng(seed)
    S = []
    for _ in range(draws):
        i = rng.integers(0, n, n)
        if np.var(x[i]) == 0:
            continue
        S.append(one(x[i], y[i]))
    S = np.array(S)
    keys = ("intercept", "slope", "r2", "mean_actual_minus_pred", "share_within_10")
    return {"n_cells": n, **{k: {"est": round(float(est[j]), 3), "lo": round(float(np.percentile(S[:, j], 2.5)), 3),
                                 "hi": round(float(np.percentile(S[:, j], 97.5)), 3)} for j, k in enumerate(keys)}}


def item_level() -> Dict:
    """F1 among found-and-translatable vs found-and-untranslatable items, by answer class, pooled over the non-EN
    languages (items = fact × language; n given)."""
    out = {}
    for m in MODELS:
        trans = S34.g5_translatable(m)
        out[m] = {}
        for arm in ("T1", "T7") + B_ARMS + ("T10", "T10-all"):
            if not have(m, arm):
                continue
            rs = rows_of(m, arm)
            its = [it for l in NON_EN for it in S34.build_items(rs, [], l, trans, paired=paired(arm, l), found_fmt="F4")
                   if it["trans"] is not None and it["found"] == 1.0]
            d = {}
            for cls in sorted({it["cls"] for it in its}) + ["all"]:
                c = [it for it in its if cls == "all" or it["cls"] == cls]
                d[cls] = {k: {"n": len(s), "f1": round(100 * float(np.mean([it["f1"] for it in s])), 1) if s else None}
                          for k, s in (("trans", [it for it in c if it["trans"]]),
                                       ("untrans", [it for it in c if not it["trans"]]))}
            out[m][arm] = d
    return out


# ------------------------------------------------------------------ small extras
def mistral_t1() -> Dict:
    if not have("mistral", "T1"):
        return {}
    rs = rows_of("mistral", "T1")
    return {f: {l: pct(M.boot_mean(ent_table(rs, l, f, True))) for l in ("en",) + NON_EN} for f in ("F1", "F3")}


def self_translation() -> Dict:
    """The parent's G5c word translation accuracy (the earlier G run of the same prompt and parent) for the v7
    training languages. JA: not available (not in G5, and the v7 training log stayed on the deleted VM)."""
    out = {}
    for m in MODELS:
        t = S34.g5_translatable(m)
        out[m] = {l: (round(100 * float(np.mean([v for (rel, g, ll), v in t.items() if ll == l])), 1),
                      sum(1 for k in t if k[2] == l)) for l in ("de", "ru")}
        out[m]["ja"] = "not available"
    return out


def train_info() -> Dict:
    R = SR.results("v7")
    out = {}
    for k, v in R.items():
        if isinstance(v, dict) and k.count(":") == 2 and k.split(":")[1] in B_ARMS + ("T1",) and "steps" in v:
            out[k] = {x: v.get(x) for x in ("steps", "train_minutes", "en_acc", "status")}
    return out


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    T = arm_tables("F3")
    T1f = arm_tables("F1")
    J = {"F3_per_lang": per_lang(T), "F1_per_lang": per_lang(T1f), "rules": rules(T), "rules_F1": rules(T1f),
         "lpi": lpi_table(T), "m1": m1_table(), "e1": {m: e1(m) for m in MODELS}, "e2": e2(),
         "mistral_T1": mistral_t1(), "self_translation": self_translation(), "train": train_info()}
    J["e1_checks"] = e1_checks(J["e1"])
    cells = cap_cells()
    J["cap_cells"] = cells
    J["cap_fit"] = {"self": fit([c for c in cells if c["group"] == "self"]),
                    "external": fit([c for c in cells if c["group"] == "external"]),
                    "T1_direct": fit([c for c in cells if c["group"] == "failure"])}
    for m in MODELS:
        J["cap_fit"][f"self/{m}"] = fit([c for c in cells if c["group"] == "self" and c["model"] == m])
    J["item_level"] = item_level()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(J, f, ensure_ascii=False, indent=1, default=float)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
