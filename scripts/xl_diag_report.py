"""Phase 1 Part D report: reports/DIAGNOSIS_RSM.md and figures G1-G4 from the per-model diag.json files.
Usage: python scripts/xl_diag_report.py --in q15=path/diag.json q7=... l8=... [--cost q15=MIN ...] [--out reports]
Only reads saved results. A step a model did not reach is reported as "not run"."""
from __future__ import annotations

import argparse
import json
import os

NAMES = {"q15": "Qwen2.5-1.5B", "q7": "Qwen2.5-7B", "l8": "Llama-3.1-8B"}


def g(d, *ks, default=None):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def f1(x):
    return "–" if x is None else (f"{x:.1f}" if isinstance(x, (int, float)) else str(x))


def est(x):
    return g(x, "est") if isinstance(x, dict) else x


def ci_s(x):
    if not isinstance(x, dict) or x.get("est") is None:
        return "–"
    return f"{x['est']:.1f} [{f1(x.get('lo'))}, {f1(x.get('hi'))}]"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def win(w):
    return f"[{w[0]},{w[1]})"


def d7_drop(v):
    a, b = v.get("latin_slots_acc"), est(g(v, "slots", "acc"))
    return None if a is None or b is None else a - b


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- the §0 answers
def answers(M):
    A = {}
    # Q1
    parts, narrow = [], []
    for k, d in M.items():
        s = g(d, "steps", "D2")
        if s and "window" in s:
            parts.append(f"{NAMES[k]} [{s['window'][0]},{s['window'][1]}) of {d.get('n_layers')} "
                         f"({f1(100 * s['window_fraction_of_depth'][0])}–{f1(100 * s['window_fraction_of_depth'][1])}% of depth)")
            narrow.append(bool(s.get("narrow")))
    chk, wide = [], []
    for k, d in M.items():
        w2, cf = g(d, "steps", "D2", "window"), g(d, "steps", "D3", "configs") or {}
        if w2:
            a = cf.get(f"TRIPLE/standalone/[{w2[0]},{w2[1]})", {})
            al = cf.get(f"TRIPLE/standalone/[0,{d.get('n_layers')})", {})
            rw, ra = mean([v['recovery'] for l, v in a.items() if l != 'en']), mean([v['recovery'] for l, v in al.items() if l != 'en'])
            chk.append(f"{NAMES[k]} {f1(rw)}% in the D2 window vs {f1(ra)}% in all blocks")
            if rw is not None and ra is not None and ra - rw > 20:
                wide.append(NAMES[k])
    A["Q1"] = ("; ".join(parts) + (". Cross-check in D3 (exact slots, mean non-EN recovery): " + "; ".join(chk) if chk else "")
               or "not run",
               "not run" if not narrow else (("Yes by the D2 rule: slots only in the per-model D2 window. " +
                                              (f"The D3 cross-check disagrees for {', '.join(wide)}: slots in the D2 window alone "
                                               "recover far less than slots in all blocks" if wide else ""))
                                              if all(narrow) else "No (not narrow in every model): slots in all blocks"))
    # Q2
    parts, ok = [], []
    for k, d in M.items():
        s = g(d, "steps", "D3")
        if not s or "chosen" not in s:
            continue
        w = s["chosen"]["window"]
        cf = s["configs"]
        sa = mean([g(cf, f"TRIPLE/standalone/[{w[0]},{w[1]})", l, "recovery") for l in cf.get(f"TRIPLE/standalone/[{w[0]},{w[1]})", {}) if l != "en"])
        ip = [v for c, v in cf.items() if "/in_prompt/" in c]
        ipm = mean([v[l]["recovery"] for v in ip for l in v if l != "en"]) if ip else None
        ipw = ip and [c for c in cf if "/in_prompt/" in c][0].split("/")[-1]
        parts.append(f"{NAMES[k]}: standalone {f1(sa)}% at {win(w)}, in-prompt {f1(ipm)}% at {ipw} (mean non-EN recovery)")
        ok.append((k, sa, ipm))
    def v2(sa, ip):
        if sa is not None and sa >= 90:
            return "the core holds"
        if ip is not None and ip >= 90:
            return "use in-prompt slots"
        return "both < 90%: the method is dropped for this model"
    c2 = "; ".join(f"{NAMES[k]}: {v2(sa, ip)}" for k, sa, ip in ok) or "not run"
    A["Q2"] = ("; ".join(parts) or "not run", c2)
    # Q3
    parts = []
    for k, d in M.items():
        f = g(d, "steps", "D3", "chosen", "format"); sc = g(d, "steps", "D4", "scheme_chosen")
        if f or sc:
            parts.append(f"{NAMES[k]}: format {f or '–'}, scheme {sc or '–'}")
    flat = []
    for k, d in M.items():
        c = g(d, "steps", "D4", "configs") or {}
        r4 = [v.get("recovery") for cfg in ("bank400/SEQ", "bank400/PAR") for l, v in c.get(cfg, {}).items() if l != "en"]
        if r4 and all(x is not None and x < 10 for x in r4):
            flat.append(NAMES[k])
    note = (f". The scheme is chosen at bank 400, where SEQ and PAR are both at closed-book level for {', '.join(flat)}, "
            "so the scheme choice carries no signal" if flat else "")
    A["Q3"] = ("; ".join(parts) + note or "not run", "Fixed for Part M: " + (parts[0].split(": ", 1)[1] if parts else "–") +
               " (main model)")
    # Q4
    parts, keep = [], []
    for k, d in M.items():
        c = g(d, "steps", "D4", "configs") or {}
        one = mean([est(g(c, "bank1/SEQ", l, "acc")) for l in c.get("bank1/SEQ", {})])
        for size in (400, 1600):
            sc = g(d, "steps", "D4", "scheme_chosen") or "SEQ"
            v = mean([est(g(c, f"bank{size}/{sc}", l, "acc")) for l in c.get(f"bank{size}/{sc}", {})])
            if one and v is not None:
                r = 100 * v / one
                parts.append(f"{NAMES[k]} {size}: {f1(r)}% of single-fact accuracy")
                keep.append((size, r))
    if not keep:
        c4 = "not run"
    elif all(r >= 90 for _, r in keep):
        c4 = "Yes: train for compression only"
    else:
        c4 = "No: Part M trains with the full bank present" + (
            "; adds top-k slot selection (1,600 collapses)" if any(s == 1600 and r < 50 for s, r in keep) else "")
    A["Q4"] = ("; ".join(parts) or "not run", c4)
    # Q5
    d = M.get("q15"); s = g(d, "steps", "D5", "runs", "2_slot") if d else None
    if isinstance(s, dict) and "ru" in s:
        base = g(d, "steps", "D5", "base") or {}
        gain = {l: (est(g(base, l, "exact_bank", "paired")) or 0) - (est(g(base, l, "closed", "paired")) or 0) for l in ("ru", "zh")}
        cp = {l: est(g(s, l, "paired")) for l in ("ru", "zh")}
        if all(x < 5 for x in gain.values()):
            A["Q5"] = ("Undetermined: the exact P1 bank (400 facts) itself has no gain over closed book (paired: RU "
                       f"{f1(est(g(base, 'ru', 'exact_bank', 'paired')))}, ZH {f1(est(g(base, 'zh', 'exact_bank', 'paired')))}; "
                       "the Q4 collapse), so there is no gain to keep. 2-slot compressed slots: paired RU "
                       f"{f1(cp['ru'])}, ZH {f1(cp['zh'])}",
                       "Not decidable from this run (the pre-registered test needs a working exact bank)")
        else:
            ru, zh = g(s, "ru", "share_of_exact_gain_paired"), g(s, "zh", "share_of_exact_gain_paired")
            A["Q5"] = (f"2 slots/fact keep RU {f1(ru)}%, ZH {f1(zh)}% of the exact slots' gain (paired)",
                       "Yes: compression is in the method" if (ru or -1) >= 80 and (zh or -1) >= 80
                       else "No: exact slots plus training-free pruning of slot tokens")
    else:
        A["Q5"] = ("not run", "not run")
    # Q6
    parts, ok6 = [], []
    for k, d in M.items():
        L = g(d, "steps", "D6", "langs") or {}
        sh = [g(L, l, "slots_single", "share_of_teacher_gain") for l in L if l != "en"]
        te = [g(L, l, "teacher", "efficacy") for l in L if l != "en"]
        if sh:
            m = mean(sh); parts.append(f"{NAMES[k]}: teacher efficacy {f1(mean(te))}%, exact slots reach {f1(m)}% of the teacher's gain")
            ok6.append(m)
    names6 = [NAMES[k] for k, d in M.items() if g(d, "steps", "D6", "langs")]
    A["Q6"] = ("; ".join(parts) or "not run",
               "not run" if not ok6 else "; ".join(f"{n}: {'≥' if (m or 0) >= 90 else '<'} 90% of the real-data ceiling"
                                                   for n, m in zip(names6, ok6)))
    # Q7
    s = g(M.get("q15"), "steps", "D7")
    if s and "langs" in s:
        parts = [f"{l.upper()} {f1(d7_drop(v))}" for l, v in s["langs"].items()]
        big = any((d7_drop(v) or 0) >= 10 for v in s["langs"].values())
        A["Q7"] = ("Drop (points, Latin → transliterated name, exact slots): " + ", ".join(parts),
                   "Large drop: report as a limit, add the name's transliterations to the fact text" if big else "No large drop")
    else:
        A["Q7"] = (g(s, "status") or "not run", "not run")
    # Q8
    s = g(M.get("q15"), "steps", "D8", "langs")
    if s:
        rates = {l: g(v, "teacher", "target_script_pct") for l, v in s.items() if l != "en"}
        fid = {l: g(v, "teacher", "fidelity_summed") for l, v in s.items() if l != "en"}
        low = [l for l, r in fid.items() if r is not None and r < 90]
        A["Q8"] = ("1.5B teacher union fidelity (share whose top label over target + English labels is a target label): "
                   + ", ".join(f"{l.upper()} {f1(r)}%" for l, r in fid.items())
                   + ". Free-generation target-script rate: " + ", ".join(f"{l.upper()} {f1(r)}%" for l, r in rates.items())
                   + " (year answers are digits and never count, about 20% of the sample, so the maximum is about 80%; "
                     "for Latin-script languages the rate cannot tell English from the target language)",
                   ("< 90% in " + ", ".join(x.upper() for x in low) + ": Part M adds a target-language instruction to the teacher")
                   if low else "≥ 90% everywhere: no change")
    else:
        A["Q8"] = ("not run", "not run")
    # Q9
    d9 = g(M.get("q15"), "steps", "D9") or {}
    s, sup = d9.get("closed"), d9.get("supplied") or {}
    if s:
        dif = {l: (v["bank_acc"] - v["parent_acc"]) for l, v in s.items() if v.get("bank_acc") is not None}
        sdif = {l: (v["bank_acc"] - v["parent_acc"]) for l, v in sup.items() if v.get("bank_acc") is not None}
        chg = {l: v.get("pred_changed_pct") for l, v in s.items()}
        worst = max([abs(x) for x in list(dif.values()) + list(sdif.values())] or [0])
        A["Q9"] = ("Split D (not in the 400-fact bank), bank vs parent. Closed-book accuracy (chance level, about 9%): "
                   + ", ".join(f"{l.upper()} {x:+.1f}" for l, x in dif.items())
                   + "; predictions changed: " + ", ".join(f"{l.upper()} {f1(x)}%" for l, x in chg.items())
                   + ("; fact supplied in the prompt: " + ", ".join(f"{l.upper()} {x:+.1f}" for l, x in sdif.items()) if sdif else "")
                   + (f" ({d9['stopped']}; perplexity and the other supplied-fact languages not reached)" if d9.get("stopped") else ""),
                   "> 2 points: Part M adds a gate on slot attention" if worst > 2 else "≤ 2 points: no gate")
    else:
        A["Q9"] = ("not run", "not run")
    # Q10
    parts, holds = [], []
    for k in ("q7", "l8"):
        at = g(M.get(k), "steps", "D10", "attempts")
        if at:
            a = at[-1]
            parts.append(f"{NAMES[k]} ({a['steps']} steps, EN held-out {f1(a['en_heldout'])}): " +
                         ", ".join(f"{l.upper()} {f1(est(g(a, l, 'paired')))}" for l in ("en", "de", "ru", "hi", "fr", "zh")))
            gaps = [est(g(a, l, "gap_beyond_test_loss")) for l in ("de", "ru", "hi", "fr", "zh")]
            los = [g(a, l, "gap_beyond_test_loss", "lo") for l in ("de", "ru", "hi", "fr", "zh")]
            holds.append(all((x or 0) > 0 for x in los if x is not None))
    missing = [NAMES[k] for k in ("q7", "l8") if k in M and not g(M.get(k), "steps", "D10", "attempts")]
    if missing:
        parts.append(", ".join(missing) + ": not measured (D10 code bug, the VM was deleted before the fix)")
    A["Q10"] = ("; ".join(parts) or "not run",
                "not run" if not holds else (("Yes for the second family (Llama-3.1-8B); scale (7B) not measured" if missing
                                              else "Yes: the problem is general") if all(holds)
                                             else "No in at least one model: scope the claim by model"))
    return A


QTEXT = {"Q1": "Is a fact read only inside a narrow window of blocks, in every model?",
         "Q2": "Do exact slots reproduce reading the fact from the prompt?",
         "Q3": "Which position scheme and fact format work best?",
         "Q4": "Do 400 and 1,600 facts in one bank keep ≥ 90% of single-fact accuracy?",
         "Q5": "Do trained compressed slots keep ≥ 80% of the exact slots' gain in RU and ZH?",
         "Q6": "Does reading an English edit work on real facts (target-language questions)?",
         "Q7": "Does it still work when the question writes the name in another script?",
         "Q8": "Does the teacher itself answer in English?",
         "Q9": "Does the bank change answers about entities not in it?",
         "Q10": "Does plain LoRA fail off English on a 7B model and a second family?"}
QTEST = {"Q1": "D2", "Q2": "D3", "Q3": "D3, D4", "Q4": "D4", "Q5": "D5", "Q6": "D6", "Q7": "D7", "Q8": "D8", "Q9": "D9", "Q10": "D10"}


# ---------------------------------------------------------------- sections
def sec_T5(M):
    rows = []
    for k, d in M.items():
        s = g(d, "steps", "T5") or {}
        rows.append([NAMES[k], f1(s.get("teacher_en_acc_50")), s.get("fp32_max_abs_diff_20_items", "–"),
                     s.get("t1_gpu_max_abs_diff_5_items", "–"), "pass" if s.get("pass") else "FAIL"])
    return "## T5 scorer sanity\n\n" + table(["Model", "Teacher EN acc (50)", "Scorer vs HF (FP32 max diff)", "T1 on GPU", "Result"], rows)


def sec_D2(M):
    out = ["## D2 Where is the fact read?", "",
           "Blocking the fact from the final prompt and answer positions outside a window; retention = share of the teacher's correct answers kept."]
    for k, d in M.items():
        s = g(d, "steps", "D2")
        if not s:
            out.append(f"\n{NAMES[k]}: not run."); continue
        out.append(f"\n**{NAMES[k]}** ({d.get('n_layers')} blocks): t* = " +
                   ", ".join(f"{l.upper()} {v}" for l, v in s["t_star"].items()) +
                   f"; chosen window [{s['window'][0]},{s['window'][1]}).\n")
        ws = list(next(iter(s["windows"].values())).keys())
        out.append(table(["Window"] + [l.upper() for l in s["windows"]], [[w] + [f1(s["windows"][l][w]) for l in s["windows"]] for w in ws]))
    return "\n".join(out)


def sec_cfg(M, step, title, note):
    out = [f"## {step} {title}", "", note]
    for k, d in M.items():
        s = g(d, "steps", step)
        if not s or "configs" not in s:
            out.append(f"\n{NAMES[k]}: not run."); continue
        langs = list(next(iter(s["configs"].values())).keys())
        rows = []
        for c, v in s["configs"].items():
            rows.append([c] + [f"{f1(est(g(v, l, 'acc')))} ({f1(g(v, l, 'recovery'))}%)" for l in langs])
        if step == "D4" and s.get("reference"):
            rows.append(["reference: facts in the prompt"] + [f"{f1(est(g(s['reference'], l, 'acc')))} ({f1(g(s['reference'], l, 'recovery'))}%)" for l in langs])
        base = g(d, "base") or {}
        rows.insert(0, ["closed book → teacher"] + [f"{f1(est(g(base, l, 'closed', 'acc')))} → {f1(est(g(base, l, 'teacher', 'acc')))}" for l in langs])
        out.append(f"\n**{NAMES[k]}** (item accuracy, recovery of the teacher's gain in brackets)\n")
        out.append(table(["Config"] + [l.upper() for l in langs], rows))
        if step == "D4":
            out.append("\nInterference (share of answers that are another bank entity's value, same relation): " + "; ".join(
                f"{c} " + "/".join(f1(g(v, l, "interference_pct_all")) for l in langs) for c, v in s["configs"].items() if "bank1/" not in c))
    return "\n".join(out)


def sec_D5(M):
    s = g(M.get("q15"), "steps", "D5")
    if not s:
        return "## D5 Compressed slots\n\nNot run."
    rows = []
    for name, r in s.get("runs", {}).items():
        if not isinstance(r, dict):
            rows.append([name, r] + [""] * 4); continue
        rows.append([name] + [f"{ci_s(g(r, l, 'paired'))} ({f1(g(r, l, 'share_of_exact_gain_paired'))}%)" for l in ("en", "de", "ru", "fr", "zh")])
    base = s.get("base") or {}
    if base:
        for nm, key in (("closed book", "closed"), ("teacher", "teacher"), ("exact P1 bank", "exact_bank")):
            rows.insert(len([r for r in rows if r[0] in ("closed book", "teacher", "exact P1 bank")]),
                        [nm] + [ci_s(g(base, l, key, "paired")) for l in ("en", "de", "ru", "fr", "zh")])
    return ("## D5 Compressed slots (1.5B, P1 bank, changed facts paired; share of the exact slots' gain in brackets)\n\n" +
            table(["Slots", "EN", "DE", "RU", "FR", "ZH"], rows))


def sec_D6(M):
    out = ["## D6 Real edits (BMIKE-53 CounterFact part)", "", "Efficacy = share of queries with log P(new) > log P(old), both in the query language."]
    for k, d in M.items():
        L = g(d, "steps", "D6", "langs")
        if not L:
            out.append(f"\n{NAMES[k]}: not run."); continue
        rows = [[l.upper(), f1(g(v, "closed", "efficacy")), f1(g(v, "teacher", "efficacy")), f1(g(v, "slots_single", "efficacy")),
                 f1(g(v, "slots_bank_all", "efficacy")), f1(g(v, "slots_single", "share_of_teacher_gain")),
                 f"{f1(g(v, 'teacher', 'gen_exact_match'))} / {f1(g(v, 'slots_single', 'gen_exact_match'))}"] for l, v in L.items()]
        out.append(f"\n**{NAMES[k]}**\n")
        out.append(table(["Lang", "Closed", "Teacher", "Slots (single)", "Slots (bank 300)", "Share of teacher gain", "Gen EM teacher / slots"], rows))
    return "\n".join(out)


def sec_D7(M):
    s = g(M.get("q15"), "steps", "D7")
    if not s or "langs" not in s:
        return f"## D7 Transliterated names\n\n{g(s, 'status') or 'Not run.'}"
    rows = [[l.upper(), v.get("n_facts"), f1(v.get("latin_teacher_acc")), f1(est(g(v, "teacher", "acc"))),
             f1(v.get("latin_slots_acc")), f1(est(g(v, "slots", "acc"))), f1(d7_drop(v))] for l, v in s["langs"].items()]
    return ("## D7 Transliterated names (1.5B, item accuracy; Latin = the D3/base numbers on all facts, translit = facts "
            "whose name has a transliteration)\n\n" + table(
        ["Lang", "Facts", "Teacher Latin", "Teacher translit", "Slots Latin", "Slots translit", "Slots drop (points)"], rows))


def sec_D8(M):
    out = ["## D8 Does the teacher answer in English?"]
    for k, d in M.items():
        L = g(d, "steps", "D8", "langs")
        if not L:
            continue
        rows = [[l.upper(), f1(g(v, "teacher", "exact_match")), f1(g(v, "teacher", "target_script_pct")),
                 f1(g(v, "slots", "exact_match")), f1(g(v, "slots", "target_script_pct")),
                 f"{f1(g(v, 'teacher', 'fidelity_summed'))} / {f1(g(v, 'teacher', 'fidelity_norm'))}"] for l, v in L.items()]
        out.append(f"\n**{NAMES[k]}** (free generation, 12 tokens)\n")
        out.append(table(["Lang", "Teacher EM", "Teacher target script %", "Slots EM", "Slots target script %", "Teacher fidelity summed / norm"], rows))
    return "\n".join(out) if len(out) > 1 else out[0] + "\n\nNot run."


def sec_D9(M):
    s = g(M.get("q15"), "steps", "D9")
    if not s:
        return "## D9 Locality\n\nNot run."
    rows = [[l.upper(), f1(v.get("parent_acc")), f1(v.get("bank_acc")), f1(v.get("pred_changed_pct")),
             f1(g(s, "supplied", l, "parent_acc")), f1(g(s, "supplied", l, "bank_acc")), g(s, "ppl", l, "ratio", default="–")]
            for l, v in s["closed"].items()]
    return ("## D9 Locality (1.5B, 400-fact bank present, split D facts not in the bank)\n\n" +
            table(["Lang", "Parent acc", "With bank", "Predictions changed %", "Supplied parent", "Supplied with bank", "PPL ratio"], rows))


def sec_D10(M):
    out = ["## D10 Plain LoRA on bigger models (P1 changed facts, paired)"]
    for k in ("q7", "l8"):
        at = g(M.get(k), "steps", "D10", "attempts")
        if not at:
            out.append(f"\n{NAMES[k]}: not run."); continue
        a = at[-1]
        langs = ("en", "de", "ru", "hi", "fr", "zh")
        rows = [[l.upper(), ci_s(g(a, l, "teacher", "paired")), ci_s(g(a, l, "paired")), ci_s(g(a, l, "gap_beyond_test_loss"))] for l in langs]
        out.append(f"\n**{NAMES[k]}**: {a['steps']} steps, English held-out {f1(a['en_heldout'])}\n")
        out.append(table(["Lang", "Teacher", "LoRA closed book", "Gap beyond the test's own loss"], rows))
    return "\n".join(out)


# ---------------------------------------------------------------- figures
def figures(M, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    made = []
    # G1
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, d in M.items():
        s = g(d, "steps", "D2")
        if not s:
            continue
        n = d["n_layers"]; ws = [w for w in next(iter(s["windows"].values())) if w != f"[0,{n})"]
        xs = [int(w[1:].split(",")[0]) / n for w in ws]
        ys = [mean([s["windows"][l][w] for l in s["windows"]]) for w in ws]
        ax.plot(xs, ys, marker="o", label=NAMES[k])
    ax.axhline(90, ls="--", c="grey", lw=1); ax.set_xlabel("window start a / depth (window ends at T*)")
    ax.set_ylabel("retention, mean EN/RU/ZH (%)"); ax.legend(); ax.set_title("G1 retention vs window (D2)")
    fig.tight_layout(); p = os.path.join(out_dir, "G1_window.png"); fig.savefig(p, dpi=130); plt.close(fig); made.append(p)
    # G2
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, d in M.items():
        c = g(d, "steps", "D4", "configs")
        if not c:
            continue
        for sc in ("SEQ", "PAR"):
            pts = [(int(n[4:].split("/")[0]), mean([g(v, l, "recovery") for l in v if l != "en"])) for n, v in c.items() if n.endswith("/" + sc) or (n == "bank1/SEQ")]
            pts = sorted(p for p in pts if p[1] is not None)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"{NAMES[k]} {sc}")
    ax.set_xscale("log"); ax.set_xlabel("bank size (facts)"); ax.set_ylabel("recovery, mean non-EN (%)"); ax.legend(fontsize=8)
    ax.set_title("G2 recovery vs bank size (D4)")
    fig.tight_layout(); p = os.path.join(out_dir, "G2_bank.png"); fig.savefig(p, dpi=130); plt.close(fig); made.append(p)
    # G3
    s = g(M.get("q15"), "steps", "D5")
    if s:
        fig, ax = plt.subplots(figsize=(7, 4)); langs = ["en", "de", "ru", "fr", "zh"]
        ex = {l: v.get("exact_bank") for l, v in (s.get("base") or {}).items()}
        series = [("exact", ex)] + [(n, r) for n, r in s.get("runs", {}).items() if isinstance(r, dict)]
        for i, (n, r) in enumerate(series):
            ax.bar([j + 0.25 * i for j in range(len(langs))], [est(g(r, l, "paired")) or 0 for l in langs], width=0.25, label=n)
        ax.set_xticks([j + 0.25 for j in range(len(langs))]); ax.set_xticklabels([l.upper() for l in langs])
        ax.set_ylabel("changed paired (%)"); ax.legend(); ax.set_title("G3 exact vs compressed slots (D5, 1.5B)")
        fig.tight_layout(); p = os.path.join(out_dir, "G3_compress.png"); fig.savefig(p, dpi=130); plt.close(fig); made.append(p)
    # G4
    fig, ax = plt.subplots(figsize=(8, 4)); i = 0
    for k, d in M.items():
        L = g(d, "steps", "D6", "langs")
        if not L:
            continue
        ls = [l for l in L if l != "en"]
        ax.bar([j + 0.27 * i for j in range(len(ls))], [g(L, l, "slots_single", "efficacy") or 0 for l in ls], width=0.27, label=f"{NAMES[k]} slots")
        ax.scatter([j + 0.27 * i for j in range(len(ls))], [g(L, l, "teacher", "efficacy") or 0 for l in ls], c="k", marker="_", s=200, zorder=3)
        i += 1
        ax.set_xticks(range(len(ls))); ax.set_xticklabels([l.upper() for l in ls])
    ax.set_ylabel("efficacy (%), black = teacher"); ax.legend(fontsize=8); ax.set_title("G4 real-edit efficacy (D6)")
    fig.tight_layout(); p = os.path.join(out_dir, "G4_real_edits.png"); fig.savefig(p, dpi=130); plt.close(fig); made.append(p)
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", nargs="+", required=True)
    ap.add_argument("--cost", nargs="*", default=[])
    ap.add_argument("--out", default="reports")
    a = ap.parse_args()
    M = {}
    for x in a.inp:
        k, p = x.split("=", 1)
        M[k] = json.load(open(p, encoding="utf-8"))
    cost = dict(x.split("=", 1) for x in a.cost)
    A = answers(M)
    lines = ["# Phase 1 Part D: diagnosis for Reading-Slot Memory", "",
             "Diagnosis only (no Phase 1C, no Part M). Numbers from reports/diag/<model>.json (copies of runs/diag/<model>/diag.json; l8.json merges the D10 rerun); rules in reports/DECISIONS_LOG.md (29 Dec 20:48 UTC).", "",
             "## Pre-registered questions", "",
             table(["Q", "Question", "Test", "Result", "Consequence for the final method"],
                   [[q, QTEXT[q], QTEST[q], A[q][0], A[q][1]] for q in QTEXT]), ""]
    status = [[NAMES[k], d.get("status"), f1(d.get("minutes")), ", ".join(s for s in d.get("plan", []) if s in d.get("steps", {}))] for k, d in M.items()]
    lines += ["Run status per model:", "", table(["Model", "Status", "Controller minutes", "Steps reached"], status), ""]
    for sec in (sec_T5(M), sec_D2(M),
                sec_cfg(M, "D3", "Do exact slots work?", "Single fact in the bank (the item's own fact), SEQ."),
                sec_cfg(M, "D4", "Bank scale", "Banks of 1, 4, 100, 400 and 1,600 facts, SEQ vs PAR, at the D3 window."),
                sec_D5(M), sec_D6(M), sec_D7(M), sec_D8(M), sec_D9(M), sec_D10(M)):
        lines += [sec, ""]
    tot = sum(float(v) for v in cost.values()) if cost else 0
    lines += ["## Cost per VM", "", table(["VM", "Billed minutes"], [[k, v] for k, v in cost.items()] +
                                          [["total", f"{tot:.0f} ({tot / 60:.2f} H200-hours; cap 3.5)"]]) if cost else "Not recorded.", ""]
    figs = figures(M, os.path.join(a.out, "figures", "diag"))
    lines += ["## Figures", ""] + [f"![{os.path.basename(p)}](figures/diag/{os.path.basename(p)})" for p in figs]
    p = os.path.join(a.out, "DIAGNOSIS_RSM.md")
    open(p, "w", encoding="utf-8", newline="\n").write("\n".join(lines) + "\n")
    print("wrote", p, len(lines), "lines;", len(figs), "figures")


if __name__ == "__main__":
    main()
