"""Part DX (v5 §2): the diagnosis pack for designing the method, from the saved per-item files.

Usage: python scripts/study_dx.py [--out reports/DIAGNOSIS_FOR_METHOD.md] [--json ../../xl_out/study/dx/dx_v1.json]

Reads every xl_out/study/<vm>/x/runs/study/<vm>/pred/*.jsonl.gz and the VMs' study*.json results (read only).
Accuracy is paired (world-A row from the A state, world-B row from the B state, both right) on changed facts, unless
a cell says otherwise. Aggregation and bootstrap: xl.study.metrics (entity-clustered, 2,000 draws, seed 270129).
Teacher-normalised (tn) = chance-corrected accuracy / chance-corrected teacher accuracy, same language and format
(metrics.teacher_normalised's definition; chance here is the exact expectation of a uniform scorer on the same rows).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import random
import sys
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xl.study import metrics as M  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "xl_out", "study"))
LANGS = ["en", "de", "fr", "es", "ru", "zh", "zh-Hant", "tr", "hi", "as", "ur"]
SHORT = {"zh-Hant": "ZH-T"}
MODELS = {"q7": "Qwen-7B", "l8": "Llama-8B"}
RD_LANGS = ["en", "ru", "de", "ja"]          # xl/ctw_rd.py KSETS[4]
TT_LANGS = ["en", "de", "ru"]                # xl/study/train.py tt_examples default
CATS = ["right-target", "right-English", "right-other-form", "wrong-value", "other-or-empty"]
FLORES = {"en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn", "ru": "rus_Cyrl",
          "zh": "zho_Hans", "zh-Hant": "zho_Hant", "tr": "tur_Latn", "hi": "hin_Deva", "as": "asm_Beng",
          "ur": "urd_Arab", "bn": "ben_Beng", "mr": "mar_Deva"}


def L(l: str) -> str:
    return SHORT.get(l, l.upper())


# ------------------------------------------------------------------ loading
_FILES: Dict[str, str] = {}
_CACHE: Dict[str, List[dict]] = {}


def files() -> Dict[str, str]:
    if not _FILES:
        for p in sorted(glob.glob(os.path.join(ROOT, "*", "x", "runs", "study", "*", "pred", "*.jsonl.gz"))):
            _FILES.setdefault(os.path.basename(p)[:-len(".jsonl.gz")], p)
    return _FILES


def load(*names: str) -> List[dict]:
    out = []
    for n in names:
        if n not in _CACHE:
            p = files().get(n)
            _CACHE[n] = [json.loads(x) for x in gzip.open(p, "rt", encoding="utf-8")] if p else []
        out += _CACHE[n]
    return out


def results(vm: str) -> Dict:
    R = {}
    for f in sorted(glob.glob(os.path.join(ROOT, vm, "x", "runs", "study", vm, "study*.json"))):
        R.update(json.load(open(f, encoding="utf-8")).get("results", {}))
    return R


def g_summary(m: str) -> Dict:
    vm = {"q7": "q7-core", "l8": "l8-core"}[m]
    return json.load(open(os.path.join(ROOT, vm, "x", "runs", "study", vm, m, "G", "summary.json"), encoding="utf-8"))


# ------------------------------------------------------------------ arms -> rows, kind
def arm_rows(m: str, arm: str):
    """(rows, kind, note). kind is the pairing kind the rows support."""
    if arm == "teacher":
        return load(f"{m}_bat_teacher_P1"), "paired", ""
    if arm == "T7":
        if m == "q7":
            return load("q7_bat_T7-seed2_P1A", "q7_bat_T7-seed2_P1B"), "paired", "seed 2"
        return load(f"{m}_bat_T7_P1A"), "acc_A", "world A only"
    if arm == "T7s1":
        return load(f"{m}_bat_T7_P1A"), "acc_A", "seed 1, world A only"
    if arm == "T7s2A":
        return load("q7_bat_T7-seed2_P1A"), "acc_A", "seed 2, world A only"
    rows = load(f"{m}_bat_{arm}_P1A", f"{m}_bat_{arm}_P1B")
    return rows, "paired", ""


def sel(rows, fmt, lang, **kw):
    return [r for r in rows if r.get("fmt") == fmt and r.get("q_lang") == lang
            and all(r.get(k) == v for k, v in kw.items())]


def acc(rows, kind="paired", key="correct") -> float:
    if kind == "acc_A":                      # world-A-only states: each world-A row on its own
        rows, kind = [r for r in rows if r.get("world") == "A"], "any"
    try:
        return M.accuracy(rows, key, True, kind) if rows else float("nan")
    except ValueError:
        return float("nan")


def exact_chance(rows, kind="paired") -> float:
    rr = [{**r, "_p": float(r.get("chance_p") or 0.0)} for r in rows]
    return acc(rr, kind, "_p")


def cc(a, ch):
    return (a - ch) / (1 - ch) if ch < 1 else float("nan")


def tn(m_rows, t_rows, kind="paired", t_kind="paired") -> float:
    a, t = acc(m_rows, kind), acc(t_rows, t_kind)
    ct = cc(t, exact_chance(t_rows, t_kind))
    return cc(a, exact_chance(m_rows, kind)) / ct if ct and ct > 0 else float("nan")


def boot_acc(rows, kind="paired") -> Dict:
    if kind == "acc_A":
        rows, kind = [r for r in rows if r.get("world") == "A"], "any"
    try:
        return M.boot_mean(M.table(rows, "correct", True, kind))
    except ValueError:
        return {}


def p(x, d=0) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{100 * x:.{d}f}"


def qc(xs: List) -> str:
    """'Q / L' cell."""
    return " / ".join(p(x) for x in xs)


def md_table(head: List[str], rows: List[List[str]]) -> List[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


# ------------------------------------------------------------------ DX1
def dx1(J) -> List[str]:
    out = ["## DX1. Ceiling and gap: teacher vs trained arms (synthetic facts, P1)", "",
           "Paired accuracy (%), changed facts; each cell is **Qwen-7B / Llama-8B**. Teacher = the parent with the "
           "English fact sentence in the prompt. F1 = write the answer in ℓ; F3 = choose among ℓ labels; F4 = choose "
           "among English labels. T7 = RD-K4: Qwen seed 2, paired; Llama seed 1, **world A only** (only P1-A was "
           "trained). T10 = translate-train (Qwen only).", ""]
    rows, rows2, rows3 = [], [], []
    J["dx1"] = {}
    for l in LANGS:
        cell = {}
        for m in MODELS:
            t_rows, _, _ = arm_rows(m, "teacher")
            d = {}
            for arm in ("teacher", "T1", "T7", "T10"):
                if arm == "T10" and m != "q7":
                    continue
                r, kind, _ = arm_rows(m, arm)
                for f in ("F1", "F3", "F4"):
                    mr, tr = sel(r, f, l), sel(t_rows, f, l)
                    d[f"{arm}/{f}"] = acc(mr, kind)
                    if arm != "teacher":
                        d[f"{arm}/{f}/tn"] = tn(mr, tr, kind, "acc_A" if kind == "acc_A" else "paired")
            cell[m] = d
        J["dx1"][l] = cell
        g = lambda k: [cell[m].get(k) for m in MODELS]  # noqa: E731
        rows.append([L(l)] + [qc(g(f"teacher/{f}")) for f in ("F1", "F3", "F4")]
                    + [qc(g(f"T1/{f}")) for f in ("F1", "F3", "F4")])
        rows2.append([L(l)] + [qc(g(f"T1/{f}/tn")) for f in ("F1", "F3", "F4")]
                     + [qc(g(f"T7/{f}/tn")) for f in ("F1", "F3", "F4")] + [p(cell["q7"].get("T10/F3/tn"))])
        rows3.append([L(l)] + [qc(g(f"T7/{f}")) for f in ("F1", "F3", "F4")]
                     + [p(cell["q7"].get(f"T10/{f}")) for f in ("F1", "F3", "F4")])
    out += ["**DX1a. Raw accuracy, teacher and T1 (FT-EN)**", ""]
    out += md_table(["ℓ", "Teacher F1", "Teacher F3", "Teacher F4", "T1 F1", "T1 F3", "T1 F4"], rows)
    out += ["", "**DX1b. Raw accuracy, T7 (RD-K4) and T10 (translate-train, Qwen)**", ""]
    out += md_table(["ℓ", "T7 F1", "T7 F3", "T7 F4", "T10 F1 (Q)", "T10 F3 (Q)", "T10 F4 (Q)"], rows3)
    out += ["", "**DX1c. Teacher-normalised (chance-corrected arm / chance-corrected teacher)**", ""]
    out += md_table(["ℓ", "T1 F1", "T1 F3", "T1 F4", "T7 F1", "T7 F3", "T7 F4", "T10 F3 (Q)"], rows2)
    # headline CIs
    ci = []
    for m in MODELS:
        r, _, _ = arm_rows(m, "T1")
        for l in ("ru", "hi", "zh"):
            b = boot_acc(sel(r, "F3", l))
            ci.append(f"{MODELS[m]} {L(l)} {p(b.get('est'))} [{p(b.get('lo'))}, {p(b.get('hi'))}]")
    out += ["", "T1 F3 with entity-clustered 95% CIs: " + "; ".join(ci) + "."]
    return out


# ------------------------------------------------------------------ DX2
def label_map() -> Dict[tuple, str]:
    lm = {}
    for m in MODELS:
        for it in g_summary(m)["G5"]["items"]:
            lm[(it["relation"], it["value"], it["lang"])] = it["label"]
    return lm


def dx2(J) -> List[str]:
    out = ["## DX2. What the model writes when F1 fails", "",
           "Share (%) of all F1 answers on changed facts, per judge v2 category: **tgt** = right value in ℓ; "
           "**EN** = right value, written in English; **form** = right value in another form (transliteration, "
           "other script); **wrong** = a wrong value; **empty** = no value or other text. Cells: "
           "tgt / EN / form / wrong / empty.", ""]
    arms = [("T1", "q7"), ("T1", "l8"), ("T7", "q7"), ("T7", "l8"), ("T10", "q7")]
    rows = []
    J["dx2"] = {}
    for l in LANGS:
        row = [L(l)]
        for arm, m in arms:
            r, _, _ = arm_rows(m, arm)
            sh = M.category_shares([x for x in sel(r, "F1", l) if x.get("changed")])
            J["dx2"].setdefault(f"{arm}/{m}", {})[l] = sh
            row.append("/".join(p(sh.get(c, 0.0)) for c in CATS) if sh else "–")
        rows.append(row)
    out += md_table(["ℓ", "T1 Qwen", "T1 Llama", "T7 Qwen", "T7 Llama (A)", "T10 Qwen"], rows)
    lm = label_map()
    out += ["", "**Examples: T1 F1 failures**, 10 per language (5 per model, random with seed 300101). Each cell: "
            "gold value (EN) = target label (ℓ, Part G5 label table) → the model's output (first 16 tokens), "
            "[category].", ""]
    ex = []
    rng = random.Random(300101)
    short = {"right-English": "EN", "right-target": "tgt", "right-other-form": "form", "wrong-value": "wrong",
             "other-or-empty": "empty/other"}
    for l in ("hi", "ur", "as", "ru", "zh"):
        cols = {}
        for m in MODELS:
            r, _, _ = arm_rows(m, "T1")
            fails = [x for x in sel(r, "F1", l) if x.get("changed") and not x.get("correct")]
            cols[m] = []
            for x in rng.sample(fails, min(5, len(fails))):
                tgt = lm.get((x["relation"], x["gold"], l), "?")
                o = (x.get("out16") or x.get("out") or "").replace("|", "/").replace("\n", " ")[:30]
                cols[m].append(f"{x['gold']} = {tgt} → {o} [{short.get(x.get('cat'), x.get('cat'))}]")
        for i in range(5):
            ex.append([L(l)] + [cols[m][i] if i < len(cols[m]) else "" for m in MODELS])
    out += md_table(["ℓ", "Qwen-7B", "Llama-8B"], ex)
    return out


# ------------------------------------------------------------------ DX3
def dx3(J) -> List[str]:
    out = ["## DX3. F3 by answer class", "",
           "Paired F3 (%), changed facts. Classes: **year** (founding year), **proper** (city, country), **common** "
           "(sport, colour, mascot). Cells: Qwen / Llama. Years are written the same in every language, so a gap on "
           "years is a reading gap; an extra gap on words is a saying gap.", ""]
    rows = []
    J["dx3"] = {}
    for l in LANGS:
        row = [L(l)]
        for arm in ("T1", "T7", "teacher"):
            for cls in ("number", "proper", "common"):
                v = []
                for m in MODELS:
                    r, kind, _ = arm_rows(m, arm)
                    v.append(acc([x for x in sel(r, "F3", l) if M.answer_class(x) == cls], kind))
                J["dx3"].setdefault(arm, {}).setdefault(l, {})[cls] = v
                row.append(qc(v))
        rows.append(row)
    out += md_table(["ℓ", "T1 year", "T1 proper", "T1 common", "T7 year", "T7 proper", "T7 common",
                     "Teacher year", "Teacher proper", "Teacher common"], rows)
    return out


# ------------------------------------------------------------------ DX4
def _spearman(x, y) -> float:
    if len(x) < 5 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def dx4(J) -> List[str]:
    out = ["## DX4. Can the base model produce the target word?", "",
           "From Part G5 (the parent, no training): **trans** = share of answer values the parent translates into ℓ "
           "correctly (G5c); **tok** = mean tokens per ℓ label (G5a; English labels in brackets). **r(trans)** and "
           "**r(tok)** = Spearman correlation, over (value, ℓ) items, between that property and T1's F3 accuracy on "
           "rows whose gold is that value (not paired). Cells: Qwen / Llama.", ""]
    rows = []
    J["dx4"] = {}
    for l in ("de", "tr", "ru", "hi", "zh", "as"):
        row = [L(l)]
        vals = {}
        for m in MODELS:
            G5 = g_summary(m)["G5"]
            items = {(it["relation"], it["value"]): it for it in G5["items"] if it["lang"] == l}
            r, _, _ = arm_rows(m, "T1")
            per = defaultdict(list)
            for x in sel(r, "F3", l):
                if x.get("changed") and (x["relation"], x["gold"]) in items:
                    per[(x["relation"], x["gold"])].append(float(bool(x.get("correct"))))
            ks = sorted(per)
            a = np.array([np.mean(per[k]) for k in ks])
            tr = np.array([float(bool(items[k]["translatable"])) for k in ks])
            nt = np.array([float(items[k]["n_tok"]) for k in ks])
            bl = G5["by_lang"].get(l, {})
            ent = [float(it.get("n_tok_en", np.nan)) for it in items.values()]
            vals[m] = dict(trans=bl.get("translatable"), tok=bl.get("n_tok"), tok_en=float(np.nanmean(ent)),
                           r_trans=_spearman(tr, a), r_tok=_spearman(nt, a), n=len(ks))
            for cls in ("number", "proper", "common"):
                ii = [it for it in items.values() if M.ANSWER_CLASS.get(it["relation"]) == cls]
                vals[m][f"trans_{cls}"] = float(np.mean([bool(it["translatable"]) for it in ii])) if ii else None
                vals[m][f"tok_{cls}"] = float(np.mean([it["n_tok"] for it in ii])) if ii else None
        J["dx4"][l] = vals
        g = lambda k: [vals[m].get(k) for m in MODELS]  # noqa: E731
        row += [qc(g("trans")), qc(g("trans_proper")), qc(g("trans_common")),
                " / ".join(f"{vals[m]['tok']:.1f} ({vals[m]['tok_en']:.1f})" for m in MODELS),
                " / ".join(f"{vals[m]['r_trans']:+.2f}" if np.isfinite(vals[m]['r_trans']) else "–" for m in MODELS),
                " / ".join(f"{vals[m]['r_tok']:+.2f}" if np.isfinite(vals[m]['r_tok']) else "–" for m in MODELS),
                " / ".join(str(vals[m]["n"]) for m in MODELS)]
        rows.append(row)
    out += md_table(["ℓ", "trans (all)", "trans proper", "trans common", "tok ℓ (EN)", "r(trans)", "r(tok)",
                     "items"], rows)
    return out


# ------------------------------------------------------------------ DX5
def unsaid_tables(rows, kind):
    """Per-entity mean of the unsaid indicator and of the F3-failure indicator, per (fact, template, q_lang)."""
    f3 = {(a["fact_id"], a.get("template"), a["q_lang"]): (a, b) for a, b in M.pair_rows(
        [x for x in rows if x["fmt"] == "F3"], True)} if kind == "paired" else None
    out = {}
    if kind == "paired":
        f4 = {(a["fact_id"], a.get("template"), a["q_lang"]): (a, b) for a, b in M.pair_rows(
            [x for x in rows if x["fmt"] == "F4"], True)}
        for k, (a, b) in f3.items():
            if k not in f4:
                continue
            ok3 = bool(a["correct"]) and bool(b["correct"])
            ok4 = bool(f4[k][0]["correct"]) and bool(f4[k][1]["correct"])
            out[k] = (a["entity"], k[2], float(not ok3), float((not ok3) and ok4))
    else:
        r3 = {(x["fact_id"], x.get("template"), x["q_lang"]): x for x in rows
              if x["fmt"] == "F3" and x.get("changed") and x["world"] == "A"}
        r4 = {(x["fact_id"], x.get("template"), x["q_lang"]): x for x in rows
              if x["fmt"] == "F4" and x.get("changed") and x["world"] == "A"}
        for k, x in r3.items():
            if k in r4:
                ok3, ok4 = bool(x["correct"]), bool(r4[k]["correct"])
                out[k] = (x["entity"], k[2], float(not ok3), float((not ok3) and ok4))
    return out


def unsaid_share(items, lang) -> Dict:
    fail, uns = defaultdict(list), defaultdict(list)
    for (e, l, f, u) in items.values():
        if l == lang:
            fail[e].append(f); uns[e].append(u)
    tf = {e: float(np.mean(v)) for e, v in fail.items()}
    tu = {e: float(np.mean(v)) for e, v in uns.items()}
    if not tf or sum(tf.values()) == 0:
        return {}
    return M.boot_stats({"u": tu, "f": tf}, {"share": lambda mm: mm["u"] / mm["f"] if mm["f"] > 0 else float("nan"),
                                             "fail": lambda mm: mm["f"]})


def dx5(J) -> List[str]:
    out = ["## DX5. Found but not said, behaviourally (the clean version of H1)", "",
           "Among F3 failures (paired), the share (%) where F4 is right (paired): the model finds the fact (picks "
           "the right **English** label) but cannot pick it among **ℓ** labels. Entity-clustered 95% CI in brackets. "
           "F3 fail = share of items failing F3. T7 Llama: world A only.", ""]
    rows = []
    J["dx5"] = {}
    for l in LANGS[1:]:
        row = [L(l)]
        for arm in ("T1", "T7"):
            for m in MODELS:
                r, kind, _ = arm_rows(m, arm)
                b = unsaid_share(unsaid_tables(r, kind), l)
                J["dx5"].setdefault(f"{arm}/{m}", {})[l] = b
                s = b.get("share", {})
                row.append(f"{p(s.get('est'))} [{p(s.get('lo'))}, {p(s.get('hi'))}] (F3 fail {p(b.get('fail', {}).get('est'))})"
                           if s else "–")
        rows.append(row)
    out += md_table(["ℓ", "T1 Qwen", "T1 Llama", "T7 Qwen", "T7 Llama (A)"], rows)
    return out


# ------------------------------------------------------------------ DX6
def dx6(J) -> List[str]:
    R = results("q7-core")
    mb = R.get("q7:M:T1b", {})
    out = ["## DX6. Where Qwen T1 writes the fact, and in which form", ""]
    J["dx6"] = {}
    m8 = mb.get("M8", {})
    if m8:
        J["dx6"]["M8"] = m8
        out += ["**M8 depth** (mech.m8_depth): keep T1's weight change only in blocks ≥ k (**upper**; k = 0 is the "
                "trained model, k = 28 the parent) or only in blocks < k (**lower**). Paired F3 (%) on 50 entities, "
                "world A; EN questions / non-EN questions (DE, TR, RU, HI, ZH, AS pooled).", ""]
        ks = [c["k"] for c in m8["curves"]["upper"]]
        rr = []
        for side in ("upper", "lower"):
            for part in ("en", "non_en"):
                rr.append([f"{side}, {part.replace('_', '-').upper()}"]
                          + [p(c[part]["est"]) for c in m8["curves"][side]])
        out += md_table(["k (of 28)"] + [str(k) for k in ks], rr)
        h4 = m8.get("h4", {})
        out += ["", f"H4 statistic (v4.2): {h4.get('est')} [{h4.get('lo')}, {h4.get('hi')}], supported = "
                f"{h4.get('supported')}.", ""]
    m6 = mb.get("M6", {})
    per = m6.get("per") or []
    if per:
        nb = int(m6.get("nb") or 28)
        fro = defaultdict(float)
        lens = defaultdict(lambda: defaultdict(list))
        for x in per:
            fro[x["layer"]] += x.get("fro", 0.0) ** 2
            if isinstance(x.get("lens"), dict):
                for k in ("en", "target_any", "other"):
                    lens[x["layer"]][k].append(x["lens"].get(k, 0.0))
        tot = sum(np.sqrt(v) for v in fro.values())
        J["dx6"]["M6"] = {"norm": {k: float(np.sqrt(v)) for k, v in fro.items()},
                          "lens": {k: {kk: float(np.mean(vv)) for kk, vv in v.items()} for k, v in lens.items()},
                          "by_module": m6.get("by_module")}
        out += ["**M6 weight change** (T1 LoRA, ΔW = B·A). ‖ΔW‖ = Frobenius norm over all modules of the block, as "
                "a share (%) of the sum over blocks. Delta logit lens = for the top-8 output directions of o_proj "
                "and down_proj, the share of their top-50 tokens that are English answer labels (**EN**) vs any "
                "target-language answer label (**tgt**).", ""]
        cols = list(range(0, nb, 2))
        out += md_table(["block"] + [str(i) for i in cols],
                        [["‖ΔW‖ share"] + [p(np.sqrt(fro[i]) / tot, 1) for i in cols],
                         ["lens EN"] + [p(float(np.mean(lens[i]["en"])), 1) if lens[i]["en"] else "–" for i in cols],
                         ["lens tgt"] + [p(float(np.mean(lens[i]["target_any"])), 1) if lens[i]["target_any"] else "–"
                                         for i in cols]])
        bm = m6.get("by_module") or {}
        out += ["", "By module, total ‖ΔW‖: " + ", ".join(f"{k} {v.get('fro_total', 0):.1f}" for k, v in bm.items())
                + "."]
    return out


# ------------------------------------------------------------------ DX7
def dx7(J) -> List[str]:
    out = ["## DX7. Which layers to write: T9 depth bands (Qwen)", "",
           "LoRA on the bottom (T9a), middle (T9b) or top (T9c) third of the blocks; T1 = all blocks. Paired F3 (%), "
           "teacher-normalised in brackets. Last two columns: the reruns at 2× steps that the v4.2 T9 rule triggered "
           "for T9b and T9c (world A only, so not paired; T1 world A for comparison in the EN row note).", ""]
    t_rows, _, _ = arm_rows("q7", "teacher")
    x2 = {a: load(f"q7_bat_{a}_P1A_x2") for a in ("T9b", "T9c")}
    rows = []
    J["dx7"] = {}
    for l in LANGS:
        row = [L(l)]
        for arm in ("T1", "T9a", "T9b", "T9c"):
            r, kind, _ = arm_rows("q7", arm)
            a, t = acc(sel(r, "F3", l), kind), tn(sel(r, "F3", l), sel(t_rows, "F3", l))
            J["dx7"].setdefault(arm, {})[l] = {"F3": a, "tn": t, "F4": acc(sel(r, "F4", l), kind)}
            row.append(f"{p(a)} ({p(t)})")
        for arm in ("T9b", "T9c"):
            a = acc(sel(x2[arm], "F3", l), "acc_A")
            J["dx7"].setdefault(arm + "_x2_A", {})[l] = a
            row.append(p(a))
        rows.append(row)
    out += md_table(["ℓ", "T1 all", "T9a bottom", "T9b middle", "T9c top", "T9b ×2 (A)", "T9c ×2 (A)"], rows)
    r, _, _ = arm_rows("q7", "T1")
    out += ["", f"T1 world A only, for the ×2 columns: EN {p(acc(sel(r, 'F3', 'en'), 'acc_A'))}, RU "
            f"{p(acc(sel(r, 'F3', 'ru'), 'acc_A'))}, HI {p(acc(sel(r, 'F3', 'hi'), 'acc_A'))}, ZH "
            f"{p(acc(sel(r, 'F3', 'zh'), 'acc_A'))}."]
    return out


# ------------------------------------------------------------------ DX8
def dx8(J) -> List[str]:
    out = ["## DX8. The bridge: which languages share the meaning layers", "",
           "Part G1 on the parent (300 FLORES sentences): the layers where translation retrieval passes the bridge "
           "threshold (≥ 0.5 × that language's own maximum; geometry.bridge). **entry–exit** = first and last bridge "
           "block (the bridge can be non-contiguous), **width** = share of blocks in it, **peak** = maximum "
           "retrieval, **mean** = mean retrieval over all blocks. Cells: Qwen-7B (28 blocks) / Llama-8B (32 "
           "blocks). Width is relative to each language's own peak: Chinese on Qwen has retrieval ≥ 0.69 at every "
           "block but a narrow early peak (0.95 at block 2), so its width (14%) understates its overlap; read width "
           "with the mean column.", ""]
    G = {m: g_summary(m)["G1"]["mean_raw"] for m in MODELS}
    rows = []
    J["dx8"] = {}
    for l in ("de", "fr", "es", "ru", "zh", "zh-Hant", "tr", "hi", "mr", "bn", "as", "ur"):
        code = FLORES.get(l)
        b = {m: G[m]["bridge"].get(code, {}) for m in MODELS}
        J["dx8"][l] = b
        rows.append([L(l)] + [" / ".join(f"{b[m].get('entry', '–')}–{b[m].get('exit', '–')}" for m in MODELS),
                              qc([b[m].get("width") for m in MODELS]), qc([b[m].get("max") for m in MODELS]),
                              qc([float(np.mean(G[m]["curves"]["retrieval"].get(code) or [np.nan])) for m in MODELS])])
    out += md_table(["ℓ", "entry–exit", "width", "peak", "mean"], rows)
    out += ["", "**Retrieval curves** (EN↔ℓ retrieval accuracy, %) at relative depth:", ""]
    deps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    crow = []
    for m in MODELS:
        cur = G[m]["curves"]["retrieval"]
        for l in ("de", "ru", "hi", "as", "zh"):
            c = cur.get(FLORES[l], [])
            if not c:
                continue
            n = len(c)
            crow.append([MODELS[m], L(l)] + [p(c[min(n - 1, int(round(d * (n - 1))))]) for d in deps])
    out += md_table(["model", "ℓ"] + [f"{int(d * 100)}%" for d in deps], crow)
    return out


# ------------------------------------------------------------------ DX9
def dx9(J) -> List[str]:
    out = ["## DX9. Where multilingual training stops reaching", "",
           f"T7 (RD-K4) trains on self-distilled questions in {', '.join(x.upper() for x in RD_LANGS)} "
           "(xl/ctw_rd.py KSETS[4]). T10 (translate-train) trains on EN, DE and RU. **seen** = a training language "
           "of that arm. Paired F3 (%), teacher-normalised in brackets. T7: Qwen seed 2 / Llama world A only.", ""]
    rows = []
    J["dx9"] = {}
    for l in LANGS:
        cells = [L(l)]
        cells.append("seen" if l in RD_LANGS else "held out")
        t7 = []
        for m in MODELS:
            r, kind, _ = arm_rows(m, "T7")
            t_rows, _, _ = arm_rows(m, "teacher")
            t7.append((acc(sel(r, "F3", l), kind), tn(sel(r, "F3", l), sel(t_rows, "F3", l), kind,
                                                       "acc_A" if kind == "acc_A" else "paired")))
        cells.append(" / ".join(f"{p(a)} ({p(t)})" for a, t in t7))
        cells.append("seen" if l in TT_LANGS else "held out")
        r, kind, _ = arm_rows("q7", "T10")
        t_rows, _, _ = arm_rows("q7", "teacher")
        a, t = acc(sel(r, "F3", l), kind), tn(sel(r, "F3", l), sel(t_rows, "F3", l))
        cells.append(f"{p(a)} ({p(t)})")
        J["dx9"][l] = {"T7": t7, "T10": (a, t)}
        rows.append(cells)
    out += md_table(["ℓ", "T7 status", "T7 F3 (tn)", "T10 status", "T10 F3 (tn), Qwen"], rows)
    return out


# ------------------------------------------------------------------ DX10
def dx10(J) -> List[str]:
    out = ["## DX10. Which neurons the change lands on (M7 overlap)", "",
           "Share of the arm's top-1% changed MLP neurons that are LAPE language-specific neurons of ℓ, against the "
           "share expected at random (ratio > 1 = more than chance).", ""]
    rows = []
    J["dx10"] = {}
    for vm, m in (("q7-core", "q7"), ("l8-core", "l8"), ("q7-abl", "q7"), ("l8-abl", "l8"), ("c-edit", "q7")):
        R = results(vm)
        for k, v in R.items():
            if "M7-overlap" not in k or not isinstance(v, dict):
                continue
            for arm, per in (v.get("overlap") or {}).items():
                J["dx10"][f"{k}/{arm}"] = per
                cells = []
                for l in ("en", "de", "ru", "hi", "zh", "as", "tr"):
                    x = per.get(l)
                    cells.append(f"{x.get('share', 0) / x['random_share']:.2f}" if isinstance(x, dict) and x.get("random_share") else "–")
                rows.append([MODELS[m], arm] + cells)
    seen = set()
    uniq = []
    for r in rows:
        if tuple(r) not in seen:
            seen.add(tuple(r)); uniq.append(r)
    out += md_table(["model", "arm", "EN", "DE", "RU", "HI", "ZH", "AS", "TR"], uniq)
    return out


# ------------------------------------------------------------------ DX11
def dx11(J) -> List[str]:
    out = ["## DX11. Seed-to-seed noise (Qwen)", "",
           "T1: paired F3 (%) for seed 1 and seed 2 (P1, both worlds). T7: world A only (seed 1 trained only P1-A). "
           "|Δ| is the noise floor for comparing methods.", ""]
    rows = []
    J["dx11"] = {}
    s1, _, _ = arm_rows("q7", "T1")
    s2 = load("q7_bat_T1-seed2_P1A", "q7_bat_T1-seed2_P1B")
    t1, _, _ = arm_rows("q7", "T7s1")
    t2, _, _ = arm_rows("q7", "T7s2A")
    for l in LANGS:
        a1, a2 = acc(sel(s1, "F3", l)), acc(sel(s2, "F3", l))
        b1, b2 = acc(sel(t1, "F3", l), "acc_A"), acc(sel(t2, "F3", l), "acc_A")
        f1, f2 = acc(sel(s1, "F4", l)), acc(sel(s2, "F4", l))
        J["dx11"][l] = {"T1": [a1, a2], "T1_F4": [f1, f2], "T7A": [b1, b2]}
        rows.append([L(l), p(a1), p(a2), p(abs(a1 - a2)), p(f1), p(f2), p(b1), p(b2), p(abs(b1 - b2))])
    out += md_table(["ℓ", "T1 F3 s1", "T1 F3 s2", "|Δ|", "T1 F4 s1", "T1 F4 s2", "T7 F3 s1 (A)", "T7 F3 s2 (A)",
                     "|Δ|"], rows)
    return out


SECTIONS = [dx1, dx2, dx3, dx4, dx5, dx6, dx7, dx8, dx9, dx10, dx11]


# ================================================================== v2: Part D (vq-a, vl-a, vq-b, vl-b) and Part R
DVM = {"q7": ("vq-a", "vq-b"), "l8": ("vl-a", "vl-b")}


def dres(m: str) -> Dict:
    """Merged Part D results of model m (both of its VMs)."""
    out = {}
    for vm in DVM[m]:
        out.update(results(vm))
    return out


def vm_load(vm: str, name: str) -> List[dict]:
    p = os.path.join(ROOT, vm, "x", "runs", "study", vm, "pred", name + ".jsonl.gz")
    return [json.loads(x) for x in gzip.open(p, "rt", encoding="utf-8")] if os.path.exists(p) else []


def ci(d, k="est", pct=True) -> str:
    if not isinstance(d, dict) or d.get(k) is None:
        return "–"
    f = (lambda x: f"{100 * x:.0f}") if pct else (lambda x: f"{x:+.2f}")
    if d.get("lo") is None:
        return f(d[k])
    return f"{f(d[k])} [{f(d['lo'])}, {f(d['hi'])}]"


D2_ARMS = [("T1", "T1"), ("T7", "T7"), ("T3en", "T3 (EN q.)"), ("teacher", "teacher"), ("parent", "native")]
D2_L = ["de", "ru", "hi", "zh", "as", "ur"]


def d2(J) -> List[str]:
    out = ["## D2. Found but unsaid, measured properly (replaces M2)", "",
           "**Behavioural H1** (post-hoc correction of M2, Part R3): among F3 failures (paired), the share where F4 is "
           "right (paired) = *unsaid*. Entity-clustered 95% CI. T3 (EN q.) = T3 trained in Russian, asked in "
           "English; found = the Russian label. Native = facts the parent knows (single world).", ""]
    J["d2"] = {}
    rows = []
    for a, lab in D2_ARMS:
        cells = []
        for m in MODELS:
            h = (dres(m).get(f"{m}:D2:{a}") or {}).get("h1") or {}
            J["d2"].setdefault(m, {})[a] = {"h1": h}
            cells.append(h)
        if not any(cells):
            continue
        langs = ["en"] if a == "T3en" else D2_L
        for l in langs:
            rows.append([lab, L(l)] + [ci(((c.get("by_lang") or {}).get(l) or {}).get("unsaid_share")) for c in cells])
        if a != "T3en":
            rows.append([lab, "pooled"] + [ci((c.get("pooled") or {}).get("unsaid_share")) for c in cells])
    out += md_table(["arm", "ℓ", "Qwen-7B", "Llama-8B"], rows) if rows else ["(no D2 results yet)"]
    out += ["", "**Causal tests** (world-A state, test split; layer chosen on dev as the largest rescue − flip with "
            "flip ≤ 5% on correctly answered items). **net** = rescue on unsaid items − placebo (the same patch from "
            "another entity's EN run, or a random direction of equal norm); **flip** = correct items broken. "
            "transplant = Dumas et al. 2025 final-position latent from the EN run; entity = entity-token states from "
            "the EN run, blocks 0..l; Lu = translation vector; steer = M9 language direction. ✗ = no layer met the "
            "flip limit (best layer shown).", ""]
    rows = []
    for a, lab in D2_ARMS:
        for m in MODELS:
            c = (dres(m).get(f"{m}:D2:{a}") or {}).get("causal") or {}
            J["d2"].setdefault(m, {}).setdefault(a, {})["causal"] = {t: {k: v for k, v in (x or {}).items()
                                                                          if k not in ("grid",)}
                                                                      for t, x in (c.get("tests") or {}).items()}
            for t, x in (c.get("tests") or {}).items():
                if not isinstance(x, dict) or "net_rescue" not in x:
                    if isinstance(x, dict) and x.get("status"):
                        rows.append([lab, MODELS[m], t, x["status"], "", "", "", ""])
                    continue
                ch = x.get("chosen") or {}
                where = "L" + str(ch.get("layer", "")) + (f" ×{ch['scale']}" if ch.get("scale") else "") + \
                    (f" α{ch['alpha']}" if ch.get("alpha") else "")
                rows.append([lab, MODELS[m], t, where + ("" if x.get("valid") else " ✗"), ci(x.get("net_rescue")),
                             ci(x.get("rescue")), ci(x.get("placebo")), ci(x.get("flip"))])
    out += md_table(["arm", "model", "test", "layer", "net rescue", "rescue", "placebo", "flip"], rows) if rows \
        else ["(no causal results yet)"]
    return out


def d4(J) -> List[str]:
    out = ["## D4. Inside the new fact: does it group by fact or by language?", "",
           "Final-position states of the same fact asked in EN, DE, RU, HI, ZH, AS (P1-A; native = mLAMA facts the "
           "parent knows, no AS). **diff** = silhouette grouped by fact − silhouette grouped by language (> 0: the "
           "states cluster by fact, i.e. one language-free representation). Shown at 10% depth, the bridge peak, "
           "75% and 90% depth, and the block where diff peaks.", ""]
    J["d4"] = {}
    rows = []
    for a in ("parent", "T1", "T7", "T3", "T10-all", "T7HI"):
        for m in MODELS:
            r = dres(m).get(f"{m}:D4:{a}") or {}
            cv = r.get("curves") or {}
            dif = cv.get("diff") or []
            if not dif:
                continue
            nb = int(r.get("nb") or len(dif))
            bl = r.get("bridge_layer")
            pts = [int(round(0.1 * (nb - 1))), int(bl) if bl is not None else None, int(round(0.75 * (nb - 1))),
                   int(round(0.9 * (nb - 1)))]
            k = int(np.nanargmax(np.array(dif, dtype=float)))
            J["d4"].setdefault(m, {})[a] = {"diff": dif, "s_fact": cv.get("s_fact"), "s_lang": cv.get("s_lang"),
                                            "nb": nb, "bridge": bl, "n_facts": r.get("n_facts")}
            rows.append([{"parent": "native"}.get(a, a), MODELS[m], str(r.get("n_facts"))]
                        + [f"{dif[x]:+.2f}" if x is not None and x < len(dif) and dif[x] is not None else "–"
                           for x in pts] + [f"{dif[k]:+.2f} @ {k}"])
    out += md_table(["arm", "model", "facts", "10%", "bridge", "75%", "90%", "max @ block"], rows) if rows \
        else ["(no D4 results yet)"]
    return out


def d5(J) -> List[str]:
    out = ["## D5. When does the English shortcut form? (M10, checkpoints every 20 steps, 100 facts)", "",
           "Paired F3 / F4 (%) per checkpoint step, for RU and HI; **ES** = v4.2 effect share (F4 − F3 over F4, "
           "pooled over DE, RU, HI, ZH, AS). Cells: Qwen-7B / Llama-8B.", ""]
    J["d5"] = {}
    for a in ("T1", "T7"):
        per = {m: dres(m).get(f"{m}:M10:{a}") or {} for m in MODELS}
        steps = sorted({int(s_) for m in MODELS for s_ in (per[m].get("paired_by_step") or {})})
        if not steps:
            continue
        J["d5"][a] = {m: {"paired": per[m].get("paired_by_step"), "es": per[m].get("effect_share_by_step"),
                          "h18": per[m].get("h18")} for m in MODELS}
        rows = []
        for st in steps:
            row = [str(st)]
            for l in ("ru", "hi"):
                for f in ("F3", "F4"):
                    row.append(qc([((per[m].get("paired_by_step") or {}).get(str(st)) or {}).get(f"{f}/{l}", {})
                                   .get("acc") for m in MODELS]))
            es = []
            for m in MODELS:
                e = (per[m].get("effect_share_by_step") or {}).get(str(st)) or {}
                v = [((x or {}).get("said") or {}).get("est") for x in e.values() if isinstance(x, dict)]
                v = [x for x in v if x is not None]
                es.append(float(np.mean(v)) if v else None)
            row.append(qc(es))
            rows.append(row)
        out += [f"**{a}**", ""] + md_table(["step", "RU F3", "RU F4", "HI F3", "HI F4", "ES"], rows) + [""]
        out += ["H18 (shortcut peaks before the end): " + "; ".join(
            f"{MODELS[m]} {ci(per[m].get('h18'))}, supported = {(per[m].get('h18') or {}).get('supported')}"
            for m in MODELS), ""]
    return out if J["d5"] else out + ["(no M10 results yet)"]


def d6(J) -> List[str]:
    out = ["## D6. Does training on every language close the gap?", "",
           "Paired F3 (%), teacher-normalised in brackets; **seen** = a training language. T10-all = translate-train "
           "into DE, TR, RU, HI, ZH, AS; T7+HI = RD with Hindi added (K = 5). T10 / T7 for comparison (31 Dec). Cells: "
           "Qwen-7B / Llama-8B (T10 is Qwen only).", ""]
    J["d6"] = {}
    rows = []
    for l in LANGS:
        row = [L(l)]
        for arm, vm_names in (("T10", None), ("T10-all", "T10-all"), ("T7", None), ("T7HI", "T7HI")):
            cells = []
            for m in MODELS:
                t_rows = load(f"{m}_bat_teacher_P1")
                if vm_names:
                    r = vm_load(DVM[m][1], f"{m}_bat_{vm_names}_P1A") + vm_load(DVM[m][1], f"{m}_bat_{vm_names}_P1B")
                    kind = "paired"
                else:
                    if arm == "T10" and m != "q7":
                        cells.append("–")
                        continue
                    r, kind, _ = arm_rows(m, arm)
                if not r:
                    cells.append("–")
                    continue
                a = acc(sel(r, "F3", l), kind)
                t = tn(sel(r, "F3", l), sel(t_rows, "F3", l))
                J["d6"].setdefault(arm, {}).setdefault(m, {})[l] = {"F3": a, "tn": t,
                                                                    "F1": acc(sel(r, "F1", l), kind),
                                                                    "F4": acc(sel(r, "F4", l), kind)}
                cells.append(f"{p(a)} ({p(t)})")
            row.append(" / ".join(cells))
        row.append(", ".join(x for x, langs_ in (("T10-all", ["en", "de", "tr", "ru", "hi", "zh", "as"]),
                                                 ("T7+HI", ["en", "ru", "de", "hi"])) if l in langs_) or "–")
        rows.append(row)
    out += md_table(["ℓ", "T10", "T10-all", "T7", "T7+HI", "seen by"], rows)
    return out


def d7(J) -> List[str]:
    out = ["## D7. ECLeKTic: facts the parent knows in only one language (H11)", "",
           "Per source language: **LPI** = log P(ℓ answer) − log P(EN answer) when asked in another language "
           "(< 0: the English answer is preferred); transplant = Dumas patch from the source-language question.", ""]
    J["d7"] = {}
    rows = []
    for m in ("q7", "l8"):
        r = dres(m).get(f"{m}:D7") or {}
        J["d7"][m] = {k: r.get(k) for k in ("lpi",)}
        for s_, x in sorted((r.get("d2") or {}).items()):
            t = ((x or {}).get("tests") or {}).get("transplant") or {}
            J["d7"][m].setdefault("d2", {})[s_] = {k: t.get(k) for k in ("status", "net_rescue", "flip", "chosen")}
            rows.append([MODELS[m], s_.upper(), t.get("status", (x or {}).get("status", "")), ci(t.get("net_rescue")),
                         ci(t.get("flip"))])
        for l, v in sorted((r.get("lpi") or {}).items()):
            v = (v or {}).get("lpi") if isinstance(v, dict) and "lpi" in v else v
            rows.append([MODELS[m], f"LPI asked in {l.upper()}", "", ci(v, pct=False), ""])
    out += md_table(["model", "source / ℓ", "status", "net rescue / LPI", "flip"], rows) if rows \
        else ["(D7 did not run)"]
    return out


def rr(J) -> List[str]:
    """Part R repairs: as run vs post-hoc correction, from xl_out/study/repairs/repairs.json (+ teacher rows)."""
    out = ["## R. Repairs (as run → post-hoc correction)", ""]
    pth = os.path.join(ROOT, "repairs", "repairs.json")
    R = json.load(open(pth, encoding="utf-8")) if os.path.exists(pth) else {}
    J["r"] = {k: R.get(k, {}).get("verdict") if isinstance(R.get(k), dict) else None for k in ("R1", "R2", "R4", "R5")}
    shown = {m: vm_load(DVM[m][1], f"{m}_bat_teacher_P1_shown") for m in MODELS}
    t = []
    for m in MODELS:
        rows = shown[m]
        if rows:
            f5 = acc(sel(rows, "F5", "en"), "paired")
            t.append(f"{MODELS[m]}: teacher F5 EN {p(f5)} (accept ≥ 80)")
    out += ["- " + x for x in t] or ["- Teacher shown-option / yes-no rows: not yet available."]
    return out


SECTIONS_V2 = [d2, d4, d5, d6, d7, rr]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/DIAGNOSIS_FOR_METHOD.body.md")
    ap.add_argument("--json", default=os.path.join(ROOT, "dx", "dx_v1.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--v2", action="store_true", help="add the Part D / Part R sections")
    a = ap.parse_args()
    J, lines = {}, []
    for fn in SECTIONS + (SECTIONS_V2 if a.v2 else []):
        if a.only and fn.__name__ not in a.only.split(","):
            continue
        lines += fn(J) + [""]
        print(fn.__name__, "done", file=sys.stderr)
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    json.dump(J, open(a.json, "w", encoding="utf-8"), default=float, indent=1, ensure_ascii=False)
    open(a.out, "w", encoding="utf-8", newline="\n").write("\n".join(lines))
    print(len(lines), "lines ->", a.out)


if __name__ == "__main__":
    main()
