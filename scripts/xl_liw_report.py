"""Phase 1 (rest) LIW report: reports/PHASE1_LIW_REPORT.md and figures F1-F4 from the per-job liw.json files and rows.
Usage: python scripts/xl_liw_report.py --r0q15 DIR --r1b DIR --r0big DIR [--cost r0q15=MIN ...] [--out reports]
Each DIR holds liw.json and rows/ (the extracted VM archive). Only reads saved results; a missing job or arm is reported
as "not run". G4 (LIW - BN-S2) and the LIW-EN check are computed here, because they combine the two Rung 1 VMs."""
from __future__ import annotations

import argparse
import re
import importlib.util
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from xl import config as C            # noqa: E402
from xl import metrics as M           # noqa: E402

LANGS7 = ["en", "de", "ru", "hi", "fr", "zh", "es"]
UNSEEN = ["fr", "zh", "es", "hi"]
SEEN = ["de", "ru"]
ORDER = ["W0", "OCD-S2", "FT-S2", "BN-S2", "LIW", "LIW-lam3", "LIW-noBN", "LIW-EN"]
DESC = {"W0": "plain LoRA, English answers, all blocks (Phase 1 recipe)",
        "OCD-S2": "output-level context distillation, full-vocabulary teacher KL, EN+DE+RU questions, all blocks",
        "FT-S2": "language-faithful targets (teacher's choice among target-language answers), all blocks",
        "BN-S2": "language-faithful targets, LoRA in blocks 0..24 only (bottleneck)",
        "LIW": "language-faithful targets + bottleneck + invariance penalty (the method)",
        "LIW-lam3": "LIW with 3x the invariance weight", "LIW-noBN": "LIW with LoRA in all blocks",
        "LIW-EN": "LIW trained on English questions only (invariance across EN phrasings)"}


def _ctl():
    spec = importlib.util.spec_from_file_location("xl_liw_gpu", os.path.join(ROOT, "scripts", "xl_liw_gpu.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def f1(x, nd=1):
    return "–" if x is None else (f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))


def ci_s(x):
    if not isinstance(x, dict) or x.get("est") is None:
        return "–"
    return f"{x['est']:.1f} [{f1(x.get('lo'))}, {f1(x.get('hi'))}]"


def est(x):
    return x.get("est") if isinstance(x, dict) else x


def tick(b):
    return "–" if b is None else ("PASS" if b else "fail")


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


def recovery(arm, w0, teacher):
    if arm is None or w0 is None or teacher is None or abs(teacher - w0) < 1e-9:
        return None
    return 100 * (arm - w0) / (teacher - w0)


def load_job(d):
    if not d or not os.path.exists(os.path.join(d, "liw.json")):
        return None, {}
    j = json.load(open(os.path.join(d, "liw.json"), encoding="utf-8"))
    rows = {}
    ctl = _ctl()
    for name in j.get("arms", {}):
        p = os.path.join(d, "rows", f"{name}.jsonl.gz")
        if os.path.exists(p):
            rows[name] = ctl.load_rows(p)
    return j, rows


def dci(b):
    return {"est": b["est"], "lo": b["lo"], "hi": b["hi"]}


# ---------------------------------------------------------------- numbers
def collect(a):
    jq, rq = load_job(a.r0q15)
    jb, rb = load_job(a.r1b)
    jg, _ = load_job(a.r0big)
    arms, rows = {}, {}
    for j, r in ((jq, rq), (jb, rb)):
        for k, v in (j or {}).get("arms", {}).items():
            if v.get("complete"):
                arms[k], rows[k] = v, r[k]
    fg = {}
    for j in (jq, jb):
        fg.update((j or {}).get("freegen", {}))
    return dict(jq=jq, jb=jb, jg=jg, arms=arms, rows=rows, fg=fg, teacher=_ctl().TEACHER, G=_ctl().G)


def extra_gates(d):
    """G4 = LIW - BN-S2, mean closed paired over the unseen languages; LIW-EN check."""
    rows, out = d["rows"], {}
    if "LIW" in rows and "BN-S2" in rows:
        b = dci(M.macro_diff([(rows["LIW"]["closed"][l], rows["BN-S2"]["closed"][l]) for l in UNSEEN], draws=C.BOOT_DRAWS_DEV))
        out["G4"] = {"diff": b, "pass": b["est"] >= d["G"]["g4"] and b["lo"] > 0}
    if "LIW-EN" in rows and "W0" in rows:
        b = dci(M.macro_diff([(rows["LIW-EN"]["closed"][l], rows["W0"]["closed"][l]) for l in UNSEEN], draws=C.BOOT_DRAWS_DEV))
        bl = dci(M.macro_diff([(rows["LIW"]["closed"][l], rows["LIW-EN"]["closed"][l]) for l in UNSEEN],
                              draws=C.BOOT_DRAWS_DEV)) if "LIW" in rows else None
        out["LIW_EN"] = {"minus_w0": b, "liw_minus_liw_en": bl, "language_variation_needed": b["est"] <= d["G"]["liw_en"]}
    return out


def verdict(d, xg):
    g = (d["jq"] or {}).get("gates_r1a", {})
    if "G1" not in g:
        return "NOT EVALUABLE (" + g.get("verdict_g1_g3", "r1-a gates missing") + ")", g
    go = g["G1"]["pass"] and g["G2"]["pass"] and g["G3"]["pass"]
    if not go:
        return "NO-GO", g
    if xg.get("G4", {}).get("pass"):
        return "STRONG GO", g
    return "GO", g


# ---------------------------------------------------------------- figures
def figures(d, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    out, arms, T = [], d["arms"], d["teacher"]
    # F1: closed paired per language
    show = [k for k in ("W0", "OCD-S2", "BN-S2", "LIW") if k in arms]
    if show:
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(len(LANGS7)); wd = 0.8 / (len(show) + 1)
        for i, k in enumerate(show):
            v = [est(arms[k]["summary"]["closed"][l]) or 0 for l in LANGS7]
            ax.bar(x + i * wd, v, wd, label=k)
        ax.bar(x + len(show) * wd, [T[l] for l in LANGS7], wd, label="teacher (ceiling)", color="0.75")
        ax.set_xticks(x + wd * len(show) / 2); ax.set_xticklabels([l.upper() for l in LANGS7])
        ax.set_ylabel("closed-book paired accuracy (%)"); ax.set_ylim(0, 100); ax.legend(fontsize=8, ncol=5)
        ax.set_title("F1: closed book, changed facts, P1+P2 (DE, RU seen in training; HI, FR, ZH, ES unseen)")
        fig.tight_layout(); p = os.path.join(figdir, "F1_closed.png"); fig.savefig(p, dpi=130); plt.close(fig); out.append(p)
    # F2: unseen-language gain over W0 vs number of training languages (Rung 1: LIW-EN = 1, LIW = 3)
    pts = [(k, n) for k, n in (("LIW-EN", 1), ("LIW", 3)) if k in arms]
    if pts and "W0" in arms:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        w0 = mean([est(arms["W0"]["summary"]["closed"][l]) for l in UNSEEN])
        xs = [n for _, n in pts]; ys = [mean([est(arms[k]["summary"]["closed"][l]) for l in UNSEEN]) - w0 for k, _ in pts]
        ax.plot(xs, ys, "o-", label="LIW")
        if "OCD-S2" in arms:
            ax.plot([3], [mean([est(arms["OCD-S2"]["summary"]["closed"][l]) for l in UNSEEN]) - w0], "s", label="OCD-S2")
        ax.axhline(0, color="0.6", lw=0.8); ax.set_xticks([1, 2, 3, 5])
        ax.set_xlabel("training question languages"); ax.set_ylabel("unseen mean - W0 (points)")
        ax.set_title("F2: unseen-language gain (FR, ZH, ES, HI)"); ax.legend(fontsize=8)
        fig.tight_layout(); p = os.path.join(figdir, "F2_languages.png"); fig.savefig(p, dpi=130); plt.close(fig); out.append(p)
    # F3: shared vs language-specific share of the write per arm (all 7 eval languages)
    ks = [k for k in ORDER if k in arms and arms[k]["summary"].get("mech")]
    if ks:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        sh = [arms[k]["summary"]["mech"]["split"]["all7"]["shared_pct"] or 0 for k in ks]
        ax.bar(ks, sh, label="shared across languages"); ax.bar(ks, [100 - v for v in sh], bottom=sh, label="language-specific",
                                                                 color="0.8")
        ax.set_ylabel("% of the write's energy at block 24"); ax.set_ylim(0, 100); ax.legend(fontsize=8)
        ax.set_title("F3: shared vs language-specific write (7 eval languages)")
        plt.setp(ax.get_xticklabels(), rotation=20)
        fig.tight_layout(); p = os.path.join(figdir, "F3_write_split.png"); fig.savefig(p, dpi=130); plt.close(fig); out.append(p)
    # F4: A1 positive control
    a1 = ((d["jq"] or {}).get("rung0") or {}).get("A1")
    if a1:
        conds = ["d_none", "c_english", "b_shared", "a_own", "ocd_full"]
        ls = list(a1["acc"]["a_own"])
        fig, ax = plt.subplots(figsize=(9, 4))
        x = np.arange(len(ls)); wd = 0.8 / len(conds)
        for i, c in enumerate(conds):
            ax.bar(x + i * wd, [est(a1["acc"][c][l]) or 0 for l in ls], wd, label=c)
        ax.set_xticks(x + wd * (len(conds) - 1) / 2); ax.set_xticklabels([l.upper() for l in ls])
        ax.set_ylabel("paired accuracy (%)"); ax.set_ylim(0, 100); ax.legend(fontsize=8, ncol=5)
        ax.set_title("F4: A1, OCD-S2's write at block 24 added to the parent")
        fig.tight_layout(); p = os.path.join(figdir, "F4_A1.png"); fig.savefig(p, dpi=130); plt.close(fig); out.append(p)
    return out


# ---------------------------------------------------------------- report
def render(d, xg, figs, cost, figrel):
    L, arms, T, G = [], d["arms"], d["teacher"], d["G"]
    jq, jb, jg = d["jq"] or {}, d["jb"] or {}, d["jg"] or {}
    r0 = jq.get("rung0") or {}
    v, g = verdict(d, xg)
    L.append("# Phase 1 (rest): Language-Invariant Writing (LIW), Rungs 0 and 1\n")
    L.append("Owner instruction 30 Dec 2026. Model Qwen2.5-1.5B-Instruct (rev 989aa79) for Rungs 0-1; Qwen2.5-7B and "
             "Llama-3.1-8B for the Rung 0 teacher checks. Decisions and fixed gates: reports/DECISIONS_LOG.md, 30 Dec 01:05 "
             "UTC (written before any GPU work). Numbers: P1+P2, held-out phrasings, changed facts, paired accuracy (both "
             "worlds right), entity-clustered 95% CI (2,000 draws, seed 270129). Ceiling = the English-fact teacher "
             "(B0/B6); ceiling recovery = (arm - W0) / (teacher - W0).\n")
    st = [f"{k}: {(j or {}).get('status', 'not run')}" for k, j in (("r0-qwen15 (+ r1-a)", jq), ("r1-b", jb), ("r0-big", jg))]
    L.append("Run status: " + "; ".join(st) + ".\n")

    # verdict and gates
    L.append(f"## Verdict: **{v}**\n")
    rows_g = []
    if "G1" in g:
        rows_g.append(["G1 beats OCD-S2 on unseen", f"LIW - OCD-S2, mean closed paired over FR, ZH, ES, HI >= +{G['g1']:.0f}, lower CI > 0",
                       ci_s(g["G1"]["diff"]), tick(g["G1"]["pass"])])
        fl = ", ".join(f"{l.upper()} {f1(x['value'])}" for l, x in g["G2"]["fidelity_lennorm"].items())
        sc = ", ".join(f"{l.upper()} {f1(x['value'])}" for l, x in g["G2"]["target_script"].items())
        rows_g.append(["G2 answers in the target language", f"fidelity (length-normalised union) >= {G['g2_fid']:.0f} in DE, RU, "
                       f"FR, ZH and free-generation target script >= {G['g2_script']:.0f}", f"fidelity {fl}; script {sc}",
                       tick(g["G2"]["pass"])])
        sup = ", ".join(f"{l.upper()} {f1(x['value'])} (W0 {f1(x['w0'])})" for l, x in g["G3"]["supplied"].items())
        pp = ", ".join(f"{l.upper()} ×{x['value']:.3f}" for l, x in g["G3"]["ppl"].items())
        rows_g.append(["G3 no damage", f"EN closed paired >= {G['g3_en']:.0f}; supplied-fact >= W0 - {G['g3_sup']:.0f}; "
                       f"perplexity <= ×{G['g3_ppl']:.2f}", f"EN {f1(g['G3']['en_closed']['value'])}; supplied {sup}; ppl {pp}",
                       tick(g["G3"]["pass"])])
    if "G4" in xg:
        rows_g.append(["G4 cause (invariance)", f"LIW - BN-S2 on the unseen mean >= +{G['g4']:.0f}, lower CI > 0",
                       ci_s(xg["G4"]["diff"]), tick(xg["G4"]["pass"])])
    else:
        rows_g.append(["G4 cause (invariance)", "LIW - BN-S2 on the unseen mean", "BN-S2 or LIW not run", "–"])
    if "LIW_EN" in xg:
        rows_g.append(["LIW-EN (report only)", f"language variation is needed if LIW-EN <= W0 + {G['liw_en']:.0f} (unseen mean)",
                       f"LIW-EN - W0 {ci_s(xg['LIW_EN']['minus_w0'])}; LIW - LIW-EN {ci_s(xg['LIW_EN']['liw_minus_liw_en'])}",
                       "needed" if xg["LIW_EN"]["language_variation_needed"] else "not needed"])
    L.append(table(["Gate", "Rule (fixed before results)", "Result", ""], rows_g))
    L.append("\nGO = G1 + G2 + G3; STRONG GO = GO + G4. On NO-GO Rung 2 is not run.\n")

    # Rung 0
    L.append("## Rung 0: assumptions\n")
    rr = []
    a1 = r0.get("A1")
    if a1:
        acc = a1["acc"]
        s = (f"seen (a) own write: DE {f1(est(acc['a_own']['de']))}, RU {f1(est(acc['a_own']['ru']))}; (b) shared: "
             f"DE {f1(est(acc['b_shared']['de']))}, RU {f1(est(acc['b_shared']['ru']))}. Unseen mean (a) {f1(a1['unseen_a'])} "
             f"vs (b) {f1(a1['unseen_b'])}. Fidelity (length-normalised, mean) (a) {f1(a1['fid_a'])} vs (b) {f1(a1['fid_b'])}")
        rr.append(["A1 one shared write carries the fact into every language", s, a1["decision"]])
    a2 = r0.get("A2")
    if a2:
        b = a2["base"]
        s = ", ".join(f"{l.upper()} {f1(b[l]['acc'])}" for l in b) + "; English preference (summed / norm) " + \
            ", ".join(f"{l.upper()} {f1(b[l].get('en_pref_summed'))}/{f1(b[l].get('en_pref_lennorm'))}" for l in b)
        if a2.get("answer_in"):
            s += "; with 'answer in <language>': " + ", ".join(f"{l.upper()} {f1(x['acc'])}" for l, x in a2["answer_in"].items())
        rr.append([f"A2 language-faithful targets are accurate (DE, RU >= {G['a2']:.0f})", s,
                   f"teacher instruction: {a2['teacher_instruction']}"])
    a3 = r0.get("A3")
    if a3:
        s = (f"teacher on self-translated questions DE {f1(a3['teacher_self']['de']['acc'])}, RU {f1(a3['teacher_self']['ru']['acc'])} vs "
             f"NLLB DE {f1(a3['teacher_nllb']['de']['acc'])}, RU {f1(a3['teacher_nllb']['ru']['acc'])}; kept translations "
             + ", ".join(f"{l.upper()} {sum(v.values())}" for l, v in a3.get("kept_counts", {}).items()))
        rr.append([f"A3 the model writes its own training questions (self >= NLLB - {G['a3']:.0f})", s,
                   f"question source: {a3['question_source']}"])
    a4 = r0.get("A4")
    if a4:
        parts = []
        for k in ("lam1", "lam3"):
            x = a4[k]
            parts.append(f"λ={k[3:]}: task {f1(x['task_first'], 3)} → {f1(x['task_last'], 3)}, invariance peak "
                         f"{f1(x['inv_peak_ma'], 4)} → {f1(x['inv_last'], 4)}, EN train acc {f1(x['en_train_acc'])} ({tick(x['pass'])})")
        rr.append([f"A4 LIW trains (both losses fall, EN >= {G['a4_en']:.0f})", "; ".join(parts),
                   "; ".join(r0.get("lam_why", []))])
    rg = r0.get("regen")
    if rg:
        s = "sha256 equal to PHASE1_RPW_REPORT: " + ", ".join(f"{arm} {sum(x['match'] for x in v.values())}/{len(v)}"
                                                          for arm, v in rg["sha"].items())
        cv = rg.get("closed_vs_rpw", {})
        if cv:
            s += "; closed paired regenerated vs RPW run: " + "; ".join(
                f"{arm} " + ", ".join(f"{l.upper()} {f1(x['regenerated'])}/{f1(x['rpw'])}" for l, x in v.items() if l in ("en", "de", "ru"))
                for arm, v in cv.items())
        rr.append(["Regenerated W0 and OCD-S2 match the recorded adapters", s, "regenerated adapters used"])
    if rr:
        L.append(table(["Assumption", "Result", "Decision taken"], rr))
        L.append(f"\nRung 1 settings from Rung 0: λ = {r0.get('lam')}, invariance supported: {r0.get('invariance_supported')}, "
                 f"training questions: {r0.get('question_source')}, teacher instruction: {r0.get('teacher_instruction')}.\n")
    if a1 and a1.get("variance_split"):
        vs = a1["variance_split"]
        L.append("Variance split of the write at block 24 (share of the per-fact write energy that is common to the languages):\n")
        L.append(table(["Arm", "training questions (EN, DE, RU)", "eval questions (7 languages)"],
                       [[k, f"{f1(v['train']['shared_pct'])}% shared", f"{f1(v['eval']['shared_pct'])}% shared"] for k, v in vs.items()]))
        L.append("")
    if jg.get("big"):
        L.append("### Rung 2 ceilings (r0-big, P1, both worlds)\n")
        rows_b = []
        for mk, x in jg["big"].items():
            b = x["A2"]["base"]
            rows_b.append([x["model"].split("/")[-1], "A2 teacher acc " + ", ".join(f"{l.upper()} {f1(b[l]['acc'])}" for l in b),
                           "English preference " + ", ".join(f"{l.upper()} {f1(b[l].get('en_pref_lennorm'))}" for l in b),
                           "B0 paired " + ", ".join(f"{l.upper()} {f1(est(x['B0_ceiling'][l]['paired']))}" for l in LANGS7),
                           x["A2"]["teacher_instruction"]])
        L.append(table(["Model", "A2", "English preference (length-norm.)", "B0 ceiling", "teacher instruction"], rows_b))
        L.append("")

    # main table
    L.append("## Main table: closed book, changed facts, paired accuracy\n")
    w0 = arms.get("W0", {}).get("summary")
    head = ["Arm"] + [l.upper() for l in LANGS7] + ["unseen mean"]
    mrows = [["teacher (ceiling)"] + [f1(T[l]) for l in LANGS7] + [f1(mean([T[l] for l in UNSEEN]))]]
    for k in ORDER:
        if k not in arms:
            continue
        s = arms[k]["summary"]
        mrows.append([k] + [ci_s(s["closed"][l]) for l in LANGS7] + [f1(mean([est(s["closed"][l]) for l in UNSEEN]))])
    L.append(table(head, mrows))
    L.append("\nCeiling recovery = (arm - W0) / (teacher - W0), %:\n")
    rrows = []
    for k in ORDER:
        if k not in arms or k == "W0" or not w0:
            continue
        s = arms[k]["summary"]
        rec = [recovery(est(s["closed"][l]), est(w0["closed"][l]), T[l]) for l in LANGS7]
        rrows.append([k] + [f1(x) for x in rec])
    if rrows:
        L.append(table(["Arm"] + [l.upper() for l in LANGS7], rrows))
    L.append("")
    nr = [k for k in ORDER if k not in arms]
    if nr:
        why = []
        for k in nr:
            src = ((jq.get("arms") or {}).get(k) or (jb.get("arms") or {}).get(k) or {})
            why.append(f"{k} ({src.get('skipped') or src.get('incomplete') or 'not run'})")
        L.append("Not in the table: " + "; ".join(why) + ".\n")
    L.append("Arms: " + "; ".join(f"**{k}** {DESC[k]}" for k in ORDER if k in arms) + ".\n")

    # fidelity, supplied, EN, ppl
    L.append("## Fidelity, supplied fact, English held-out, perplexity\n")
    L.append("Fidelity = on changed-fact items whose target label differs from the English label, the share whose argmax "
             "over the union candidate set (target + English labels) is a target label, by length-normalised / summed log-prob.\n")
    frows = []
    for k in ORDER:
        if k not in arms:
            continue
        s = arms[k]["summary"]
        frows.append([k] + [f"{f1(s['fid_lennorm'][l])} / {f1(s['fid_summed'][l])}" for l in ["de", "ru", "hi", "fr", "zh", "es"]])
    L.append(table(["Arm", "DE", "RU", "HI", "FR", "ZH", "ES"], frows))
    L.append("")
    srows = []
    for k in ORDER:
        if k not in arms:
            continue
        s = arms[k]["summary"]
        srows.append([k] + [ci_s(s["supplied"][l]) for l in ("en", "de", "ru", "hi")] + [f1(s["en_heldout"])] +
                     [f"×{s['ppl_ratio_max'][l]:.3f}" for l in ("en", "de", "ru", "hi")])
    L.append(table(["Arm", "supplied EN", "DE", "RU", "HI", "EN closed acc (item)", "ppl EN (max)", "DE", "RU", "HI"], srows))
    L.append("")

    # free generation
    if d["fg"]:
        L.append("## Free generation (greedy, 12 tokens, 200 changed-fact items per language)\n")
        L.append("Exact match after lowercasing and stripping punctuation (gold label and aliases) / target-script share over "
                 "outputs that contain letters (year answers have no script; the raw share over all outputs in brackets). "
                 "DE and FR are Latin script, so the script check cannot tell them from English.\n")
        grows = []
        for k in ["teacher"] + ORDER:
            if k not in d["fg"]:
                continue
            x = d["fg"][k]
            grows.append([k] + [f"{f1(x[l]['exact_match_pct'])} / {f1(x[l]['target_script_pct'])} ({f1(x[l].get('target_script_raw_pct'))})"
                                if l in x else "–" for l in ("en", "de", "ru", "hi", "fr", "zh")])
        L.append(table(["Arm", "EN", "DE", "RU", "HI", "FR", "ZH"], grows))
        L.append("")

    # mechanism
    ks = [k for k in ORDER if k in arms and arms[k]["summary"].get("mech")]
    if ks:
        L.append("## Mechanism: the write at block 24\n")
        L.append("Write = arm residual - parent residual after block 24, on the eval prompts (400-fact subset, template 0). "
                 "cos(EN, l) at the final prompt position / at the entity; shared share = ||mean over languages||² / mean ||w_l||².\n")
        mrows = []
        for k in ks:
            m = arms[k]["summary"]["mech"]
            mrows.append([k] + [f"{f1(m['cos_en']['final'][l], 2)} / {f1(m['cos_en']['entity'][l], 2)}" for l in LANGS7 if l != "en"] +
                         [f1(m["split"]["all7"]["shared_pct"]), f1(m["split"]["seen"]["shared_pct"]),
                          f1(m["split"]["unseen_plus_en"]["shared_pct"]), f1(m["norm"], 2)])
        L.append(table(["Arm"] + [f"cos EN-{l.upper()}" for l in LANGS7 if l != "en"] +
                       ["shared % (7)", "shared % (EN,DE,RU)", "shared % (EN+unseen)", "‖w‖"], mrows))
        L.append("")

    # A1 table
    if a1:
        L.append("## A1 positive control (no training): OCD-S2's write added to the parent at block 24\n")
        names = {"d_none": "(d) nothing (parent closed book)", "c_english": "(c) the English write only",
                 "b_shared": "(b) the shared write w̄_f", "a_own": "(a) OCD-S2's write on the same question",
                 "ocd_full": "OCD-S2 itself (reference)"}
        ls = list(a1["acc"]["a_own"])
        L.append(table(["Condition"] + [l.upper() for l in ls],
                       [[names[c]] + [f"{ci_s(a1['acc'][c][l])}; fid {f1(a1['fid_lennorm'][c][l])}" for l in ls]
                        for c in ("d_none", "c_english", "b_shared", "a_own", "ocd_full")]))
        L.append("")

    # training curves
    tr = []
    for k in ORDER:
        if k not in arms or k in ("W0", "OCD-S2"):
            continue
        for sw, stt in arms[k]["states"].items():
            lg = stt.get("train", {})
            c = lg.get("steps") or []
            if not c:
                continue
            tr.append([k, sw, f1(c[0].get("task"), 3), f1(c[-1].get("task"), 3), f1(max(x.get("inv", 0) for x in c), 4),
                       f1(c[-1].get("inv"), 4), f1(c[-1].get("keep"), 4), f1(lg.get("s_per_step"), 3), lg.get("status")])
    if tr:
        L.append("## Training curves (first logged step → last)\n")
        L.append(table(["Arm", "state", "task first", "task last", "invariance max", "invariance last", "keep last",
                        "s/step", "status"], tr))
        L.append("")

    # adapters
    ad = []
    for k in ORDER:
        if k not in arms:
            continue
        for sw, stt in arms[k]["states"].items():
            lg = stt.get("train", {})
            sha = (lg.get("sha256") or {}).get("adapter_model.safetensors")
            if k in ("W0", "OCD-S2"):
                sha = ((r0.get("regen") or {}).get("sha", {}).get(k, {}).get(sw) or {}).get("regenerated")
                cmd = re.sub(r"^\S*python3?\s", "python ", (r0.get("regen") or {}).get("cmd", {}).get(k, ""))  # portable
            else:
                cmd = stt.get("regen_cmd", "")
            ad.append([k, sw, f"`{sha}`" if sha else "–", f"`{cmd}`" if cmd else "–"])
    if ad:
        L.append("## Adapters and how to regenerate them\n")
        L.append("The 1.5B adapters of LIW, BN-S2 and OCD-S2 are copied to the laptop (xl_out/liw/<job>/adapter_<arm>_<state>.tar); "
                 "the others stay on the VM disk until it is deleted.\n")
        L.append(table(["arm", "state", "adapter_model.safetensors sha256", "regenerate"], ad))
        L.append("")

    if figs:
        L.append("## Figures\n")
        for p in figs:
            L.append(f"![{os.path.basename(p)}]({figrel}/{os.path.basename(p)})")
        L.append("")
    if cost:
        L.append("## Cost\n")
        tot = sum(cost.values())
        L.append(table(["VM", "billed minutes"], [[k, v] for k, v in cost.items()] + [["total", f"{tot} ({tot / 60:.2f} H200-hours)"]]))
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r0q15", default="")
    ap.add_argument("--r1b", default="")
    ap.add_argument("--r0big", default="")
    ap.add_argument("--cost", nargs="*", default=[])
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    ap.add_argument("--name", default="PHASE1_LIW_REPORT.md")
    a = ap.parse_args()
    d = collect(a)
    xg = extra_gates(d)
    figdir = os.path.join(a.out, "figures", "liw")
    figs = figures(d, figdir)
    cost = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in a.cost}
    md = render(d, xg, figs, cost, "figures/liw")
    open(os.path.join(a.out, a.name), "w", encoding="utf-8").write(md)
    v, _ = verdict(d, xg)
    json.dump({"verdict": v, "extra_gates": xg}, open(os.path.join(a.out, "liw", "extra_gates.json"), "w")
              if os.path.isdir(os.path.join(a.out, "liw")) else open(os.path.join(a.out, "liw_extra_gates.json"), "w"), indent=1)
    print("verdict:", v, "| figures:", len(figs), "|", os.path.join(a.out, a.name))


if __name__ == "__main__":
    main()
