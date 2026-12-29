"""Assemble reports/EVIDENCE_DOSSIER.md (owner request 29 Dec 2026) from
  * xl_out/dossier/partA_docs.md     (A1, A4, A8 provenance, A9, A10: from the code and the saved files)
  * xl_out/dossier/partA_results.md  (A2, A3, A5, A6, A7, A8 numbers: scripts/xl_dossier_part_a.py)
  * <partb>/dossier_b.json, <partb>/dossier_b6.json (Part B on the GPU: scripts/xl_dossier_gpu.py, xl_dossier_b6.py)
Numbers are copied, never recomputed here, except the B2 "recovered" share, defined in the table header.

Usage (repo root, laptop): python scripts/xl_dossier_render.py --partb ../../xl_out/dossier/vm_copy/dossier"""
from __future__ import annotations

import argparse
import json
import os
import re

LANGS = ["en", "de", "ru", "hi"]
TARGETS = ["de", "ru", "hi"]
UP = {"en": "EN", "de": "DE", "ru": "RU", "hi": "HI"}


def f1(x, nd=1):
    return "–" if x is None else (f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))


def ci(d, nd=1):
    if not isinstance(d, dict) or d.get("est") is None:
        return "–"
    return f"{d['est']:.{nd}f} [{d['lo']:.{nd}f}, {d['hi']:.{nd}f}]"


def tbl(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * len(head)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def ltbl(corner, layers, series):
    """series: list of (label, {layer: cell}); layers become columns."""
    return tbl([corner] + [str(L) for L in layers], [[lab] + [vals.get(L, "–") for L in layers] for lab, vals in series])


def step_line(b, name):
    st = (b.get("steps") or {}).get(name, "NOT RUN")
    t = (b.get("timing_min") or {}).get(name)
    return f"Status: **{st}**" + (f", {t:.1f} min" if t is not None else "")


# ---------------------------------------------------------------------------------------------------------- Part B
def part_b(b, b6):
    md, S = ["# Part B: diagnostics on the GPU (frozen parent unless stated)", ""], {}
    md += [f"Model `{b.get('model')}` @ `{str(b.get('revision'))[:12]}`; code hash `{b.get('code')}`; run started "
           f"{b.get('started')}; status **{b.get('status')}**; {f1(b.get('minutes'))} min on the H200. Layer L = the "
           f"residual stream after decoder block L (0-based, {b.get('n_layers')} blocks). Bootstrap: entity-clustered, "
           f"{(b.get('boot') or [2000, 270129])[0]} draws, seed {(b.get('boot') or [2000, 270129])[1]}. "
           f"Sweep subset: {(b.get('subset') or {}).get('n_entities')} entities / "
           f"{(b.get('subset') or {}).get('n_facts')} facts of P1+P2 (random.Random(270129)).", ""]
    errs = b.get("errors") or {}
    tm = b.get("timing_min") or {}
    md += ["Steps (status, minutes): " + "; ".join(
        f"{k} {v}" + (f", {tm[k]:.1f}" if k in tm else (f", {tm[k + '_first_launch']:.1f} in the first launch"
                                                         if k + "_first_launch" in tm else ""))
        for k, v in (b.get("steps") or {}).items()) + "."]
    if errs:
        md += ["", "Errors (last attempt, truncated):", ""]
        for k, v in errs.items():
            first = v[-1] if isinstance(v, list) else v
            md += [f"- {k}: `{first.splitlines()[0][:300]}`" if first else f"- {k}"]
    md += [""]

    ck = b.get("check") or {}
    if ck:
        md += ["## Scorer check (correctness of the new tail scorer)", "",
               "Tail scorer = the last prompt token and the answer run on the prompt-prefix cache (needed to block or patch at "
               "the final prompt position). The gate is the FP32 comparison (both scorers, FP32 weights, autocast off). bf16 "
               "rows are reported: bf16 rounding differs between graphs, which the Phase 1 scorer also shows between its own "
               "shared-prefix and plain paths. B1/B2 compare only against the tail scorer's own unblocked/unpatched run.", ""]
        rows = []
        for k, v in ck.items():
            if not isinstance(v, dict):
                continue
            for nm, lab in (("fp32_tail_vs_phase1", "FP32: tail vs Phase 1 (gate)"),
                            ("bf16_tail_vs_phase1", "bf16: tail vs Phase 1"),
                            ("bf16_phase1_shared_vs_plain", "bf16: Phase 1 shared-prefix vs plain"),
                            ("bf16_vs_fp32_phase1", "Phase 1 scorer: bf16 vs FP32")):
                x = v.get(nm) or {}
                rows.append([k, v.get("n"), lab, f1(x.get("agree_pct")), f"{x.get('max_abs_dlp', float('nan')):.5f}",
                             f"{x.get('mean_abs_dlp', float('nan')):.5f}"])
            rows.append([k, v.get("n"), "blocking at L = n_layers vs none", "", f"{v.get('noblock_max_abs_dlp', float('nan')):.6f}", ""])
        md += tbl(["Item set", "n", "Comparison", "Identical predictions %", "max |Δ log-prob(gold)|", "mean |Δ|"], rows)
        md += ["", f"Check passed: **{ck.get('ok')}**. Rule: {ck.get('rule', '')}", ""]

    # B0
    b0 = b.get("B0") or {}
    md += ["## B0 Teacher run", "", step_line(b, "B0"), "", b0.get("note", ""), ""]
    if b0:
        rows = []
        for l in LANGS:
            t, c, s = (b0.get(k, {}).get(l, {}) for k in ("teacher", "closed", "supplied"))
            rows.append([UP[l], ci(t.get("acc_all")), ci(t.get("changed_paired")), ci(s.get("acc_all")),
                         ci(s.get("changed_paired")), ci(c.get("acc_all")), ci(c.get("changed_paired"))])
        md += tbl(["Lang", "Teacher, all facts", "Teacher, changed paired", "Phase 1 supplied, all",
                   "Phase 1 supplied, changed paired", "Parent closed book, all", "Closed book, changed paired"], rows)
        md += ["", "All facts = item accuracy over every P1+P2 fact, both worlds, both held-out phrasings (template-averaged "
               "per fact, entity-clustered CI). Changed paired = changed facts right in both worlds.", ""]
        S["teacher"] = {l: (b0.get("teacher", {}).get(l, {}).get("acc_all") or {}).get("est") for l in LANGS}
        S["teacher_ci"] = {l: b0.get("teacher", {}).get(l, {}).get("acc_all") for l in LANGS}
        S["closed"] = {l: (b0.get("closed", {}).get(l, {}).get("acc_all") or {}).get("est") for l in LANGS}

    # B1
    b1 = b.get("B1") or {}
    md += ["## B1 Read-complete layer", "", step_line(b, "B1"), "", b1.get("definition", ""), ""]
    if b1.get("sweep_subset"):
        Ls = sorted({int(L) for l in LANGS for L in b1["sweep_subset"].get(l, {})})
        rows = [[L] + [f1(b1["sweep_subset"].get(l, {}).get(str(L), {}).get("retention_pooled")) for l in LANGS] for L in Ls]
        tt = b1.get("teacher_tail_acc", {}).get("subset", {})
        md += [f"Subset sweep (retention %, pooled over teacher-correct items). Teacher accuracy on the subset: "
               + ", ".join(f"{UP[l]} {f1(tt.get(l))}" for l in LANGS) + ".", ""]
        md += ltbl("Lang \\ block from L", Ls, [(UP[l], {L: r[1 + i] for r, L in zip(rows, Ls)}) for i, l in enumerate(LANGS)])
        if b1.get("truncated"):
            md += ["", f"Note: {b1['truncated']}"]
        md += [""]
    if b1.get("full"):
        rows = []
        for l in LANGS:
            for L, v in sorted(b1["full"].get(l, {}).items(), key=lambda x: int(x[0])):
                rows.append([UP[l], L, f1(v["retention_pooled"]), ci(v["retention_entity"]), v["n_teacher_correct"],
                             f1(v["acc_all"])])
        md += ["Full P1+P2 set at the chosen layers:", ""]
        md += tbl(["Lang", "Block from L", "Retention % (pooled)", "Retention, entity-clustered 95% CI",
                   "Teacher-correct items", "Accuracy with blocking"], rows)
        md += [""]
        notes = b1.get("t_star_note") or {}
        common = os.path.commonprefix([str(v) for v in notes.values()]) if notes else ""
        common = common[:common.rfind(";")] if ";" in common and len(set(map(str, notes.values()))) > 1 else common
        md += tbl(["Lang", "t* (full set)", "t* (subset)", "Note"],
                  [[UP[l], f1((b1.get("t_star") or {}).get(l)), f1((b1.get("t_star_subset") or {}).get(l)),
                    str(notes.get(l, ""))[len(common):].lstrip("; ") or "–"] for l in LANGS])
        if common:
            md += ["", f"Rule: {common}."]
        md += [""]
    S["t_star"] = b1.get("t_star") or {}
    S["t_star_subset"] = b1.get("t_star_subset") or {}

    # B2
    b2 = b.get("B2") or {}
    md += ["## B2 State patching into the closed-book parent run (final prompt position, one layer)", "",
           step_line(b, "B2"), ""]
    if b2.get("definition"):
        md += tbl(["Variant", "Definition"], [[k, v] for k, v in b2["definition"].items()]) + [""]
    if b2.get("sweep_subset"):
        if b2.get("truncated"):
            md += [f"Note: {b2['truncated']}", ""]
        sw = b2["sweep_subset"]
        Ls = sorted({int(nm.split("@")[1]) for l in LANGS for nm in sw.get(l, {}) if "@" in nm})
        series = []
        for v in "abcd":
            for l in LANGS:
                vals = {int(nm.split("@")[1]): f1(x.get("acc_all")) for nm, x in sw.get(l, {}).items() if nm.startswith(v + "@")}
                if vals:
                    series.append((f"({v}) {UP[l]}", vals))
        tested = {v: sorted({int(nm.split("@")[1]) for l in LANGS for nm in sw.get(l, {}) if nm.startswith(v + "@")}) for v in "abcd"}
        S["b2_tested"] = ("Best L = best of the layers actually swept on the subset: (a)-(c) " + ", ".join(map(str, tested["a"]))
                          + "; (d) " + ", ".join(map(str, tested["d"])) + ". " + (f"Sweep note: {b2['truncated']}." if b2.get("truncated") else ""))
        base = [f1(sw.get(l, {}).get("none", {}).get("acc_all")) for l in LANGS]
        md += ["### B2 subset sweep (item accuracy %, all facts, both worlds; no patch: "
               + ", ".join(f"{UP[l]} {x}" for l, x in zip(LANGS, base)) + ")", ""]
        md += ltbl("Variant, lang \\ L", Ls, series) + [""]
    if b2.get("best"):
        rows, S["b2"] = [], {}
        for v in "abcd":
            for l in LANGS:
                bb = b2["best"].get(v, {}).get(l)
                if not bb:
                    continue
                full = b2.get("full", {}).get(l, {})
                pat = full.get(f"{v}@{bb['L']}", {})
                none = full.get("none", {}).get("acc_all")
                tch = S.get("teacher", {}).get(l)
                acc = pat.get("acc_all")
                rec = (100 * (acc - none) / (tch - none)) if None not in (acc, none, tch) and abs(tch - none) > 1e-9 else None
                sm = pat.get("summary") or {}
                rows.append([f"({v})", UP[l], bb["L"], f1(acc), ci(sm.get("acc_all")), f1(none), f1(tch), f1(rec),
                             ci(sm.get("changed_paired")), f1(pat.get("switch_en_pct")) if v == "b" else "–"])
                S["b2"][(v, l)] = (bb["L"], acc, rec, pat.get("switch_en_pct"))
        md += ["### B2 best layers, rerun on the full P1+P2 set", ""]
        md += tbl(["Variant", "Lang", "Best L", "Acc % (pooled)", "Acc, 95% CI", "No patch", "Teacher (B0)",
                   "Recovered % = (patched − no patch) / (teacher − no patch)", "Changed paired, 95% CI",
                   "→ EN switch % (b)"], rows) + [""]

    # B3
    for key, title in (("B3_parent", "B3 Geometry at the final prompt position (parent)"),
                       ("B3_w0", "B3 Geometry, W0 retrained (closed book vs teacher)")):
        g = b.get(key) or {}
        md += [f"## {title}", "", step_line(b, key), ""]
        if not g:
            continue
        Ly = g.get("layers") or []
        md += [g.get("note", ""), ""]
        cols = [k for k in g if isinstance(g[k], list) and k != "layers"] + \
               [f"{k}.{kk}" for k in g if isinstance(g[k], dict) for kk in g[k] if isinstance(g[k][kk], list)]
        def get(c):
            if "." in c:
                k, kk = c.split(".", 1)
                return g[k][kk]
            return g[c]
        short = lambda c: (c.replace("delta_cos_en_", "Δcos EN–").replace("cos_parentclosed_teacher_", "cos(closed,teacher) ")
                           .replace("cos_w0closed_teacher_", "cos(W0 closed,teacher) ").replace("_centered", " centered")
                           .replace("cos_w0delta_target_vs_w0delta_en_", "cos(W0Δ tgt, W0Δ EN) ")
                           .replace("cos_w0delta_target_vs_teacherdelta_", "cos(W0Δ tgt, teacherΔ) ")
                           .replace("norm_ratio_w0delta_target_over_en_", "|W0Δ tgt|/|W0Δ EN| ")
                           .replace(".same_fact_sd", " same-fact SD").replace(".same_fact", " same fact")
                           .replace(".diff_fact_same_relation", " diff fact, same rel").replace(".diff_fact_any", " diff fact, any")
                           .replace(".en_en_diff_fact_same_relation", " EN–EN diff fact"))
        # one table per family, layers as rows (every 2nd layer + last to stay compact)
        def fam_of(c):
            if c.startswith("delta_cos_en_"):
                return "Δ = teacher − closed book of the same item; cosine of the English Δ with the target-language Δ"
            if c.startswith("cos_parentclosed_teacher"):
                return "cosine(parent closed-book state, teacher state), raw and centered"
            if c.startswith("cos_w0closed_teacher"):
                return "cosine(W0 closed-book state, teacher state), raw and centered"
            if c.startswith("cos_w0delta") or c.startswith("norm_ratio"):
                return "W0Δ = W0 closed − parent closed (what writing added); target question vs English question vs teacherΔ"
            return c
        fams = {}
        for c in cols:
            fams.setdefault(fam_of(c), []).append(c)
        rowsL = [L for L in Ly if L % 2 == 0 or L == Ly[-1]]
        for fam, cs in fams.items():
            cs = [c for c in cs if not c.endswith("same_fact_sd")]
            md += [f"**{short(fam)}** (every 2nd layer)", ""]
            md += ltbl("Metric \\ L", rowsL, [(short(c), {L: f1(get(c)[L], 2) for L in rowsL}) for c in cs]) + [""]

    # B4
    bt, b4 = b.get("B4_train") or {}, b.get("B4") or {}
    md += ["## B4 Where plain LoRA writes (W0 retrained with the frozen recipe)", "", step_line(b, "B4_train"), ""]
    if bt:
        md += [f"English held-out, mean of 4 states: **{f1(bt.get('en_heldout_mean'))}** (recorded W0: 89.6; within 2 points: "
               f"**{bt.get('reproduces_recorded_w0')}**). Per state: "
               + ", ".join(f"{k} {f1(v)}" for k, v in (bt.get("en_acc_heldout") or (bt.get("table") or {}).get("en_acc_heldout") or {}).items()) + ".", ""]
        md += premise_rows(bt.get("table"), "W0 retrained") + [""]
    md += [step_line(b, "B4a"), ""]
    if b4.get("logit_lens"):
        md += ["### B4(a) Logit lens: median rank of the correct answer's first token (0 = top-1)", "",
               b4.get("logit_lens_note", ""), ""]
        ll = b4["logit_lens"]
        Ly = range(len(next(iter(next(iter(ll.values())).values()))["median_rank_en_form"]))
        LyS = [L for L in Ly if L % 2 == 0 or L == len(Ly) - 1]
        nms = list(ll)
        lab = {"teacher": "teacher", "parent_closed": "parent", "w0_closed": "W0"}
        md += ["**Answer's first token in the question's language** (EN questions: English form; every 2nd layer)", ""] \
            + ltbl("Run, lang \\ L", LyS, [(f"{lab.get(nm, nm)} {UP[l]}", {L: ll[nm][l]["median_rank_target_form"][L] for L in LyS})
                                           for nm in nms for l in LANGS]) + [""]
        md += ["**English form of the answer's first token, for DE/RU/HI questions** (every 2nd layer)", ""] \
            + ltbl("Run, lang \\ L", LyS, [(f"{lab.get(nm, nm)} {UP[l]}", {L: ll[nm][l]["median_rank_en_form"][L] for L in LyS})
                                           for nm in nms for l in LANGS if l != "en"]) + [""]
    if b4.get("zero_above"):
        md += ["### B4(b) Zero W0's LoRA in every block > L (changed facts, held-out phrasings)", "",
               b4.get("zero_above_note", ""), ""]
        rows = []
        for L in sorted(b4["zero_above"], key=int):
            z = b4["zero_above"][L]
            rows.append([L] + [ci((z.get(c) or {}).get("paired_changed")) for c in ("en_closed", "ru_to_en", "ru_closed", "hi_closed")])
        S["b4b"] = rows
        md += tbl(["L (LoRA kept in blocks 0..L)", "EN closed, paired", "RU question → EN answer, paired",
                   "RU closed, paired", "HI closed, paired"], rows) + [""]
    if b4.get("update_norms"):
        md += ["### B4(c) Per-layer LoRA update norms", "", b4.get("update_norms_note", ""), ""]
        un = b4["update_norms"]
        typs = sorted({t for v in un.values() for t in v})
        Lb = [L for L in sorted(un, key=int) if int(L) % 2 == 0 or int(L) == max(int(x) for x in un)]
        md += ltbl("‖ΔW‖/‖W‖×1000 \\ block", Lb, [(t, {L: f1(un[L].get(t, {}).get("rel_x1000"), 2) for L in Lb}) for t in typs]) \
            + ["", "(every 2nd block shown; all blocks in dossier_b.json)", ""]

    # B5
    b5 = b.get("B5") or {}
    md += ["## B5 Structural probe: W0 recipe with LoRA only on blocks 0..t*(EN). Diagnostic, not a method result", "",
           step_line(b, "B5"), ""]
    if b5:
        md += [f"t*(EN) = {b5.get('t_star_en')} ({b5.get('t_star_source')}); LoRA blocks {b5.get('lora_blocks')}. English "
               f"held-out mean {f1(b5.get('en_heldout_mean'))} (UNDERLEARNED if < 80: **{b5.get('underlearned')}**). Per state: "
               + ", ".join(f"{k} {f1(v)}" for k, v in (b5.get("table", {}).get("en_acc_heldout") or {}).items()) + ".", ""]
        md += premise_rows(b5.get("table"), "B5 (shallow LoRA)") + [""]
        S["b5"] = b5
    a6 = b.get("A6_W2") or {}
    md += ["## A6 support: W2 retrained (frozen recipe), English held-out", "", step_line(b, "A6_W2"), ""]
    if a6:
        md += [f"Mean {f1(a6.get('en_heldout_mean'))} (recorded {a6.get('recorded_en_heldout_mean')}); per state: "
               + ", ".join(f"{k} {f1(v)}" for k, v in (a6.get("en_acc_heldout") or {}).items()) + ".", ""]

    # B6
    md += ["## B6 Extra languages on the parent (es, fr, zh, ja, ar, ko)", ""]
    if not b6:
        md += ["Not run (no dossier_b6.json).", ""]
    else:
        md += [f"Status **{b6.get('status')}**, {f1(b6.get('minutes'))} min. Asset validation errors: "
               f"{len(b6.get('validate') or [])}. Qualified = teacher item accuracy ≥ 90% in each world.", ""]
        rows = []
        for l, v in (b6.get("res") or {}).items():
            tw = (v.get("teacher") or {}).get("acc_world_items") or {}
            rows.append([l, ci((v.get("teacher") or {}).get("acc_all")), ci((v.get("teacher") or {}).get("changed_paired")),
                         f"{f1(tw.get('A'))} / {f1(tw.get('B'))}", ci((v.get("closed") or {}).get("acc_all")), v.get("qualified")])
        md += tbl(["Lang", "Teacher, all facts", "Teacher, changed paired", "Teacher world A / B items", "Parent closed book, all",
                   "Qualified"], rows)
        for l, e in (b6.get("errors") or {}).items():
            md += [f"- {l}: `{str(e).splitlines()[0][:300]}`"]
        tr = b6.get("templates") or {}
        if tr:
            md += ["", "Templates used (instruction; first held-out question per relation):", ""]
            src = lambda l: ("NLLB-200-distilled-600M, this run" if l in ("es", "ja", "ko") else
                             "data/templates_%s.json (Phase 1 build)" % l)
            md += tbl(["Lang", "Source", "Instruction", "hq_country, first held-out question"],
                      [[l, src(l), v.get("_instruction", ""), ((v.get("hq_country") or {}).get("questions_heldout") or [""])[0]]
                       for l, v in tr.items()])
        md += [""]
        S["b6"] = b6
    return md, S


def premise_rows(t, name):
    if not t:
        return []
    rows = []
    for l in LANGS:
        c, s = t["closed"][l], t["supplied"][l]
        x = (t.get("cross_to_en") or {}).get(l)
        g = (t.get("excess_gap") or {}).get(l)
        rows.append([UP[l], f1(c["acc_A"]), f1(c["acc_B"]), f1(c["paired"]), f1(s["paired"]),
                     f1(x["paired"]) if x else "–", ci(g) if g else "–"])
    out = [f"{name}: closed book, supplied fact and question → English answer (changed facts, P1+P2, %):", ""]
    out += tbl(["Lang", "Closed A", "Closed B", "Closed paired", "Supplied paired", "Question → EN answer, paired",
                "Gap beyond the evaluation's own loss (EN − target), 95% CI"], rows)
    pr = t.get("ppl_ratio") or {}
    if pr:
        out += ["", "Perplexity ratio vs the parent, max over states: "
                + ", ".join(f"{UP[l]} ×{max(v[l] for v in pr.values()):.3f}" for l in LANGS) + "."]
    return out


# ---------------------------------------------------------------------------------------------------------- summary
def summary(S, b, b6):
    md = ["# Summary (1 page)", "",
          "Information only; no method experiment. Model Qwen2.5-1.5B-Instruct (28 blocks), P1+P2 eval facts (200 "
          "invented companies × 4 facts, worlds A and B), held-out phrasings. Item accuracy %; 95% CIs are entity-clustered "
          "(2,000 draws, seed 270129). Details and definitions: Part B below.", ""]
    t, tc = S.get("teacher") or {}, S.get("teacher_ci") or {}
    md += ["**Teacher (B0): English fact line in the prompt, question and answer in the target language**", ""]
    md += tbl(["", *[UP[l] for l in LANGS]], [["Teacher accuracy", *[ci(tc.get(l)) for l in LANGS]],
                                               ["Parent closed book", *[f1((S.get("closed") or {}).get(l)) for l in LANGS]],
                                               ["t* (B1, full set)", *[f1(S.get("t_star", {}).get(l)) for l in LANGS]],
                                               ["t* (B1, subset sweep)", *[f1(S.get("t_star_subset", {}).get(l)) for l in LANGS]]])
    md += ["", "t* = the shallowest block L from which blocking attention to the fact line (final prompt position and answer "
           "positions, every block ≥ L) still keeps ≥ 90% of the teacher's correct answers.", ""]
    if S.get("b2"):
        md += ["**B2 state patching: best layer, accuracy, share of the teacher's gain recovered**", ""]
        rows = []
        for v, name in (("a", "(a) teacher's own state"), ("b", "(b) teacher state from the English question"),
                        ("c", "(c) + English delta (teacher − closed)"), ("d", "(d) Step A concept c(o)")):
            r = [name]
            for l in LANGS:
                x = S["b2"].get((v, l))
                r.append("–" if not x else f"L{x[0]}: {f1(x[1])} ({f1(x[2])}%)" + (f", EN {f1(x[3])}%" if v == "b" and l != "en" and x[3] is not None else ""))
            rows.append(r)
        md += tbl(["Variant", *[UP[l] for l in LANGS]], rows)
        md += ["", "Cell = best layer: accuracy (recovered = (patched − no patch) / (teacher − no patch)); for (b), EN % = "
               "items whose top candidate in the union set is an English label. " + S.get("b2_tested", ""), ""]
    if S.get("b4b"):
        md += ["**B4(b) Zero W0's LoRA above block L (changed facts, paired, 95% CI)**", ""]
        md += tbl(["L", "EN closed", "RU → EN answer", "RU closed", "HI closed"], S["b4b"]) + [""]
    b5 = S.get("b5")
    if b5 and b5.get("table"):
        tt = b5["table"]
        md += [f"**B5 premise row (diagnostic, not a method result): LoRA on blocks 0..{b5.get('t_star_en')} only; English "
               f"held-out {f1(b5.get('en_heldout_mean'))}{' (UNDERLEARNED)' if b5.get('underlearned') else ''}**", ""]
        md += tbl(["", *[UP[l] for l in LANGS]],
                  [["Closed book, paired", *[f1(tt["closed"][l]["paired"]) for l in LANGS]],
                   ["Supplied fact, paired", *[f1(tt["supplied"][l]["paired"]) for l in LANGS]],
                   ["Question → EN answer, paired", "–", *[f1((tt.get("cross_to_en") or {}).get(l, {}).get("paired")) for l in TARGETS]],
                   ["Gap beyond the evaluation's own loss", "–", *[ci((tt.get("excess_gap") or {}).get(l)) for l in TARGETS]]])
        md += ["", "DE question → EN answer was not run for B5 (as in Phase 1, that diagnosis covers RU and HI). "
               "Plain LoRA (W0, recorded): closed paired EN 83.8 / DE 23.8 / RU 13.6 / HI 5.0; question → EN answer RU 58.9 "
               "/ HI 24.4.", ""]
    if b6 and b6.get("res"):
        md += ["**B6 extra languages (parent): teacher accuracy, qualified if ≥ 90%**: "
               + "; ".join(f"{l} {f1(((v.get('teacher') or {}).get('acc_all') or {}).get('est'))}"
                           f"{' (qualified)' if v.get('qualified') else ''}" for l, v in b6["res"].items()) + ".", ""]
    md += [f"Part B: status **{b.get('status')}**; every step DONE or as listed at the top of Part B.", ""]
    return md


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, "..")
    dos = os.path.join(root, "..", "..", "xl_out", "dossier")
    ap.add_argument("--partb", default=os.path.join(dos, "vm_copy", "dossier"))
    ap.add_argument("--out", default=os.path.join(root, "reports", "EVIDENCE_DOSSIER.md"))
    ap.add_argument("--billing", default="", help="one line on billed minutes and VM state")
    a = ap.parse_args()
    b = json.load(open(os.path.join(a.partb, "dossier_b.json"), encoding="utf-8"))
    p6 = os.path.join(a.partb, "dossier_b6.json")
    b6 = json.load(open(p6, encoding="utf-8")) if os.path.exists(p6) else None
    mdB, S = part_b(b, b6)
    docs = open(os.path.join(dos, "partA_docs.md"), encoding="utf-8").read().strip()
    res = open(os.path.join(dos, "partA_results.md"), encoding="utf-8").read().strip()
    md = ["# Evidence dossier: new facts across languages (Qwen2.5-1.5B-Instruct), 29 Dec 2026", "",
          "Facts and measured numbers only; inferred statements are marked \"inferred\". Code and prompts are quoted "
          "verbatim. Nothing in reports/ from earlier runs was changed.", ""]
    if a.billing:
        md += [a.billing, ""]
    md += summary(S, b, b6)
    md += ["---", "", "# Part A: from the repository and the saved files (no GPU)", "",
           re.sub(r"^#", "##", docs, flags=re.M), "", re.sub(r"^#", "##", res, flags=re.M), "", "---", ""]
    md += mdB
    text = "\n".join(md).rstrip() + "\n"
    open(a.out, "w", encoding="utf-8", newline="\n").write(text)
    print(f"wrote {a.out}: {text.count(chr(10))} lines")


if __name__ == "__main__":
    main()
