"""Owner data request of 1 Jan 2027 (reports/DATA_REQUEST_JAN1_INSTRUCTION.md), sections 3 and 4, from the saved
per-item battery rows only (laptop, no GPU).

  §3  What the model writes when F1 fails (world A, changed facts, template 0), judge v2 fields of each row:
      EN label = cat right-English; translit = right-other-form with form translit (ICU transliteration of the EN label,
      precomputed for RU, HI, UR only); other language = right-other-form with form third; wrong pool value =
      cat wrong-value; other wrong = other-or-empty with a non-blank output; empty = blank output.
  §4  Two-hop test: found (F2, answer in English; or F4, English labels shown, as a proxy where F2 was not run) ×
      the parent can translate the gold English label into ℓ (Part G5c, per relation × value × language).

Paired = correct in both worlds (P1-A and P1-B) on the same (fact, template 0, language). Translatable for a paired
item = both worlds' gold values translatable. Entity-clustered bootstrap (2,000 draws, seed 270129) via
xl.study.metrics.draws_idx.

Run: OMP_NUM_THREADS=2 python scripts/study_data_jan1_s34.py --out <md> [--json <json>]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import study_results as SR  # noqa: E402
from xl.study import metrics as M  # noqa: E402
from xl.study.langs import ANSWER_CLASS  # noqa: E402

MODELS = {"q7": "Qwen-7B", "l8": "Llama-8B"}
LANGS11 = ["en", "de", "fr", "es", "tr", "ru", "hi", "ur", "zh", "zh-Hant", "as"]
S3_LANGS = ["tr", "ru", "hi", "ur", "zh", "as"]
TRANSLIT_LANGS = {"ru", "hi", "ur"}                  # data_study/translit.json "labels"
T7_PAIRED = {"en", "de", "ru", "hi", "zh", "as", "ur"}  # world B retrained in Part D on these only
F2_LANGS = {"en", "de", "tr", "ru", "hi", "zh", "as"}   # the Full battery (F2) ran on these only
FAIL_CATS = ["en", "translit", "third", "wrong_pool", "other_wrong", "empty"]
CLASSES = [("number", "year"), ("proper", "proper"), ("common", "common")]


def L(l: str) -> str:
    return "ZH-Hant" if l == "zh-Hant" else l.upper()


def truthy(v) -> bool:
    return v is True or v == 1 or (isinstance(v, str) and v.lower() in ("true", "1"))


def files(m: str, arm: str) -> Tuple[str, ...]:
    return {"T1": (f"{m}_bat_T1_P1A", f"{m}_bat_T1_P1B"), "T7": (f"{m}_bat_T7_P1A", f"{m}_bat_T7_P1B"),
            "T10-all": (f"{m}_bat_T10-all_P1A", f"{m}_bat_T10-all_P1B"), "teacher": (f"{m}_bat_teacher_P1",),
            "T1full": (f"{m}_full_T1_P1A", f"{m}_full_T1_P1B")}[arm]


def paired_arm(arm: str, lang: str) -> bool:
    return not (arm == "T7" and lang not in T7_PAIRED)


# ------------------------------------------------------------------ §3
def fail_category(r: dict) -> Optional[str]:
    """None for a right-target answer, else one of FAIL_CATS (judge v2 cat/form + the raw output)."""
    c, f = r.get("cat"), r.get("form")
    if c == "right-target":
        return None
    if c == "right-English":
        return "en"
    if c == "right-other-form":
        return "translit" if f == "translit" else "third"
    if c == "wrong-value":
        return "wrong_pool"
    return "other_wrong" if (r.get("out") or r.get("out16") or "").strip() else "empty"


def fail_shares(rows: Sequence[dict]) -> Dict:
    cats = [fail_category(r) for r in rows]
    fails = [c for c in cats if c is not None]
    n = len(fails)
    cnt = Counter(fails)
    return {"n_items": len(rows), "n_fail": n, "shares": {k: (cnt[k] / n if n else float("nan")) for k in FAIL_CATS}}


def f1_world_a(m: str, arm: str, lang: str) -> List[dict]:
    rows = SR.load(files(m, arm)[0])
    return [r for r in rows if r.get("fmt") == "F1" and r.get("q_lang") == lang and r.get("world") == "A"
            and truthy(r.get("changed")) and int(r.get("template") or 0) == 0]


# ------------------------------------------------------------------ §4
def g5_translatable(m: str) -> Dict[tuple, bool]:
    return {(it["relation"], str(it["value"]), it["lang"]): bool(it["translatable"])
            for it in SR.g_summary(m)["G5"]["items"]}


def build_items(rows: Sequence[dict], found_rows: Sequence[dict], lang: str, trans: Dict[tuple, bool],
                paired: bool = True, found_fmt: str = "F4") -> List[dict]:
    """One record per fact (template 0, changed): found / f1 / f3 as paired 0/1 (or world A only when not paired),
    trans = True / False / None (None: English, or a gold value missing from G5)."""
    by = defaultdict(dict)
    for r in list(rows) + list(found_rows):
        if r.get("q_lang") != lang or not truthy(r.get("changed")) or int(r.get("template") or 0) != 0:
            continue
        if r.get("fmt") not in ("F1", "F3", found_fmt):
            continue
        by[r["fact_id"]][(r["fmt"], r.get("world"))] = r
    worlds = ("A", "B") if paired else ("A",)
    out = []
    for fid, d in sorted(by.items()):
        if not all((f, w) in d for f in ("F1", "F3", found_fmt) for w in worlds):
            continue
        val = {f: float(np.prod([truthy(d[(f, w)].get("correct")) for w in worlds])) for f in ("F1", "F3", found_fmt)}
        a = d[("F1", "A")]
        if lang == "en":
            tr = None
        else:
            ts = [trans.get((a["relation"], str(d[("F1", w)]["gold"]), lang)) for w in worlds]
            tr = None if any(t is None for t in ts) else all(ts)
        out.append({"entity": a["entity"], "fact_id": fid, "cls": ANSWER_CLASS[a["relation"]],
                    "found": val[found_fmt], "f1": val["F1"], "f3": val["F3"], "trans": tr})
    return out


def two_by_two(items: Sequence[dict]) -> Dict[str, Dict]:
    """Cells (found+/-, trans/untrans): n, F1-right rate, F3-right rate. Items with trans None are left out."""
    out = {}
    for fk, fv in (("found", 1.0), ("notfound", 0.0)):
        for tk, tv in (("trans", True), ("untrans", False)):
            c = [it for it in items if it["found"] == fv and it["trans"] is tv]
            out[f"{fk}_{tk}"] = {"n": len(c), "f1": float(np.mean([it["f1"] for it in c])) if c else float("nan"),
                                 "f3": float(np.mean([it["f3"] for it in c])) if c else float("nan")}
    return out


def boot_ratio(items: Sequence[dict], num, den) -> Dict:
    """Entity-clustered ratio sum(num)/sum(den) with a 95% percentile CI (metrics.draws_idx draws)."""
    ents = sorted({it["entity"] for it in items})
    if not ents:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": 0}
    ix = {e: i for i, e in enumerate(ents)}
    s, c = np.zeros(len(ents)), np.zeros(len(ents))
    for it in items:
        s[ix[it["entity"]]] += num(it)
        c[ix[it["entity"]]] += den(it)
    est = s.sum() / c.sum() if c.sum() else float("nan")
    d = M.draws_idx(len(ents))
    S, C = s[d].sum(1), c[d].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = S / C
    r = r[np.isfinite(r)]
    lo, hi = (np.percentile(r, [2.5, 97.5]) if r.size else (float("nan"), float("nan")))
    return {"est": float(est), "lo": float(lo), "hi": float(hi), "n": int(c.sum())}


def predicted_two_step(items: Sequence[dict]) -> Dict:
    """Share of items (with known translatability) that are found AND translatable."""
    k = [it for it in items if it["trans"] is not None]
    return boot_ratio(k, lambda it: float(it["found"] == 1.0 and it["trans"]), lambda it: 1.0)


def arm_f1(m: str, arm: str, lang: str) -> float:
    rows = [r for r in SR.load(*files(m, arm)) if r.get("fmt") == "F1" and r.get("q_lang") == lang]
    return SR.acc(rows, "paired" if paired_arm(arm, lang) else "acc_A")


# ------------------------------------------------------------------ formatting
def p(x, d: int = 0) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.{d}f}"


def pci(r: Dict) -> str:
    return "–" if not np.isfinite(r.get("est", float("nan"))) else f"{p(r['est'])} [{p(r['lo'])}, {p(r['hi'])}]"


def qc(a: str, b: str) -> str:
    return f"{a} / {b}"


def md(header: List[str], rows: List[List[str]]) -> List[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]


def esc(s: str, n: int = 80) -> str:
    s = (s or "").replace("\n", " ⏎ ").replace("|", "\\|").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


# ------------------------------------------------------------------ main
def section3(J: Dict) -> List[str]:
    out = ["## 3. What the model writes when it fails (F1, world A, changed facts, template 0)", "",
           "Share (%) of F1 failures per category (judge v2 fields of each row); cells Qwen-7B / Llama-8B; **fail** = "
           "n failures (of 200 items; AS 130). translit = exact match to the ICU transliteration of the EN label, "
           "precomputed for RU, HI, UR only (– = not available). It is a lower bound: phonetic spellings that differ "
           "from ICU (e.g. येलो, چیس below) fall under \"other wrong\". T7 world A = the 31 Dec run (results.json cells).",
           ""]
    rows = []
    J["s3"] = {}
    for l in S3_LANGS:
        for arm in ("T1", "T7", "T10-all"):
            v = {m: fail_shares(f1_world_a(m, arm, l)) for m in MODELS}
            J["s3"][f"{arm}/{l}"] = v
            row = [L(l), arm, qc(*[str(v[m]["n_fail"]) for m in MODELS])]
            for k in FAIL_CATS:
                if k == "translit" and l not in TRANSLIT_LANGS:
                    row.append("–")
                else:
                    row.append(qc(*[p(v[m]["shares"][k]) for m in MODELS]))
            rows.append(row)
    out += md(["ℓ", "arm", "fail", "EN label", "translit", "other lang", "wrong pool", "other wrong", "empty"], rows)
    A = _assets()
    ex = []
    rng = random.Random(300101)
    for l in ("hi", "ur"):
        for arm in ("T1", "T7"):
            for m in MODELS:
                fl = sorted([r for r in f1_world_a(m, arm, l) if fail_category(r) is not None],
                            key=lambda r: r["fact_id"])
                for r in rng.sample(fl, min(2, len(fl))):
                    q = A.question(l, r["relation"], r["entity"], "heldout", 0) if A else "not available"
                    ex.append([L(l), arm, MODELS[m], esc(q, 70), esc(_label(A, r["pool"], r["gold"], l), 24),
                               esc(str(r["gold"]), 18), esc(r.get("out16") or r.get("out") or "", 48)])
    out += ["", "**Raw F1 failures** (world A, seed 300101; 2 per arm × model × language). Output = first 16 tokens.",
            ""]
    out += md(["ℓ", "arm", "model", "question", "gold ℓ", "gold EN", "output"], ex)
    return out


def _assets():
    try:
        from xl.study.assets import load_assets
        return load_assets()
    except Exception:  # pragma: no cover
        return None


def _label(A, pool: str, gold: str, lang: str) -> str:
    if A is None:
        return "not available"
    try:
        return A.labels[pool][gold][lang][0]
    except (KeyError, IndexError, TypeError):
        return str(gold) if pool == "years" else "(no ℓ label)"


def section4(J: Dict) -> List[str]:
    J["s4"] = {}
    T = {m: g5_translatable(m) for m in MODELS}
    items = defaultdict(dict)       # (m, key) -> lang -> items ; key in T1F2, T1F4, T7F4, T10F4
    for m in MODELS:
        t1 = SR.load(*files(m, "T1"))
        full = SR.load(*files(m, "T1full"))
        for l in LANGS11:
            if l in F2_LANGS:
                items[(m, "T1F2")][l] = build_items(t1, full, l, T[m], True, "F2")
            items[(m, "T1F4")][l] = build_items(t1, [], l, T[m], True, "F4")
            items[(m, "T7F4")][l] = build_items(SR.load(*files(m, "T7")), [], l, T[m], paired_arm("T7", l), "F4")
            items[(m, "T10F4")][l] = build_items(SR.load(*files(m, "T10-all")), [], l, T[m], True, "F4")

    out = ["## 4. Two-hop test: found in English × the parent can translate the answer (G5c)", "",
           "**4.1 T1, found = F2 (answer in English), paired.** Cell = n · F1-right % · F3-right % (Qwen-7B / "
           "Llama-8B). trans = both worlds' gold labels translatable by the parent (G5c). Not available: FR, ES, UR, "
           "ZH-Hant (F2 ran only in EN DE TR RU HI ZH AS, the Full battery); EN (G5 has no EN). AS has 130 items: "
           "the 15 values without an AS label are not asked.", ""]
    rows = []
    for l in LANGS11:
        if l == "en" or l not in F2_LANGS:
            continue
        c = {m: two_by_two(items[(m, "T1F2")][l]) for m in MODELS}
        J["s4"][f"T1F2/{l}"] = c
        cell = lambda k: qc(*[f"{c[m][k]['n']}·{p(c[m][k]['f1'])}·{p(c[m][k]['f3'])}" for m in MODELS])  # noqa: E731
        rows.append([L(l), cell("found_trans"), cell("found_untrans"), cell("notfound_trans"),
                     cell("notfound_untrans")])
    out += md(["ℓ", "F2 right, trans", "F2 right, untrans", "F2 wrong, trans", "F2 wrong, untrans"], rows)

    out += ["", "**4.2–4.3 Predicted two-step accuracy vs actual F1** (paired %, Qwen-7B / Llama-8B). **gap (words)** = "
            "F1-right rate among F2-right items, translatable − untranslatable, in points, on proper and common nouns "
            "only (years: G5c does not matter, see 4.4). **pred** = share of items found AND "
            "translatable [entity-clustered 95% CI]; found = F2 for T1, F4 (English labels shown) as the proxy for "
            "T7 and T10-all, which have no F2. † = T7 world A only. Arrow = pred → actual F1.", ""]
    rows = []
    for l in LANGS11:
        if l == "en":
            continue
        row = [L(l)]
        if l in F2_LANGS:
            g, pr = [], []
            for m in MODELS:
                it = items[(m, "T1F2")][l]
                w = [x for x in it if x["cls"] != "number"]
                a = boot_ratio([x for x in w if x["found"] == 1 and x["trans"] is True], lambda x: x["f1"],
                               lambda x: 1.0)
                b = boot_ratio([x for x in w if x["found"] == 1 and x["trans"] is False], lambda x: x["f1"],
                               lambda x: 1.0)
                J["s4"].setdefault(f"gap_words/{l}", {})[m] = {"trans": a, "untrans": b}
                g.append(f"{100 * (a['est'] - b['est']):+.0f}" if np.isfinite(a["est"] - b["est"]) else "–")
                pr.append(pci(predicted_two_step(it)))
                J["s4"].setdefault(f"pred/{l}", {})[f"{m}/T1F2"] = predicted_two_step(it)
            row += [qc(*g), qc(*pr)]
        else:
            row += ["not available (no F2)", "not available (no F2)"]
        row.append(qc(*[p(arm_f1(m, "T1", l)) for m in MODELS]))
        for key, arm in (("T1F4", "T1"), ("T7F4", "T7"), ("T10F4", "T10-all")):
            cells = []
            for m in MODELS:
                pt = predicted_two_step(items[(m, key)][l])
                J["s4"].setdefault(f"pred/{l}", {})[f"{m}/{key}"] = pt
                cells.append(f"{p(pt['est'])}→{p(arm_f1(m, arm, l))}")
            row.append(qc(*cells) + (" †" if key == "T7F4" and not paired_arm("T7", l) else ""))
        row.append(qc(*[p(arm_f1(m, "teacher", l)) for m in MODELS]))
        rows.append(row)
    out += md(["ℓ", "T1 gap (words)", "T1 pred (F2)", "T1 F1", "T1 pred (F4)→F1", "T7 pred (F4)→F1", "T10-all pred (F4)→F1",
               "teacher F1"], rows)

    out += ["", "**4.4 By answer class**, pooled over languages (paired %, Qwen-7B / Llama-8B; entity-clustered). T1 (F2): "
            "DE TR RU HI ZH AS; T1/T10-all (F4): the 10 non-EN languages; T7 (F4): DE RU HI ZH AS UR (paired only). "
            "**found** = found share; **trans** = translatable share; F1 (f,t) and F1 (f,¬t) = F1-right rate among "
            "found items that are / are not translatable.", ""]
    rows = []
    pools = {"T1F2": [l for l in F2_LANGS if l != "en"], "T1F4": [l for l in LANGS11 if l != "en"],
             "T7F4": sorted(T7_PAIRED - {"en"}), "T10F4": [l for l in LANGS11 if l != "en"]}
    for key, name in (("T1F2", "T1 (F2)"), ("T1F4", "T1 (F4)"), ("T7F4", "T7 (F4)"), ("T10F4", "T10-all (F4)")):
        for cls, cname in CLASSES:
            v = {}
            for m in MODELS:
                it = [x for l in pools[key] for x in items[(m, key)].get(l, []) if x["cls"] == cls]
                kt = [x for x in it if x["trans"] is not None]
                v[m] = {"n": len(it), "found": float(np.mean([x["found"] for x in it])) if it else float("nan"),
                        "trans": float(np.mean([x["trans"] for x in kt])) if kt else float("nan"),
                        "f1_ft": boot_ratio([x for x in kt if x["found"] == 1 and x["trans"]], lambda x: x["f1"],
                                            lambda x: 1.0)["est"],
                        "f1_fu": boot_ratio([x for x in kt if x["found"] == 1 and not x["trans"]], lambda x: x["f1"],
                                            lambda x: 1.0)["est"],
                        "pred": predicted_two_step(it), "f1": float(np.mean([x["f1"] for x in it])) if it else
                        float("nan")}
            J["s4"][f"class/{key}/{cname}"] = v
            rows.append([name, cname, qc(*[str(v[m]["n"]) for m in MODELS])] +
                        [qc(*[p(v[m][k]) for m in MODELS]) for k in ("found", "trans", "f1_ft", "f1_fu")] +
                        [qc(*[pci(v[m]["pred"]) for m in MODELS]), qc(*[p(v[m]["f1"]) for m in MODELS])])
    out += md(["arm (found)", "class", "n", "found", "trans", "F1 (f,t)", "F1 (f,¬t)", "pred", "F1"], rows)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    J: Dict = {}
    lines = section3(J) + [""] + section4(J)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(J, f, default=float, indent=1)
    print(f"{len(lines)} lines -> {a.out}")


if __name__ == "__main__":
    main()
