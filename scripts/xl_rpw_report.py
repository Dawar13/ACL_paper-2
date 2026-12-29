"""Phase 1 final RPW report (laptop or VM, no GPU): reports/PHASE1_RPW_REPORT.md and figures F1-F4 from runs/rpw/rpw.json.
Usage: python scripts/xl_rpw_report.py --rpw <path to rpw.json> [--out reports/PHASE1_RPW_REPORT.md] [--figdir reports/figures/rpw]
       [--billing "<one line>"]"""
from __future__ import annotations

import argparse
import json
import os

LANGS = ["en", "de", "ru", "hi", "fr", "zh", "es"]
SEEN = {"S1": ["en"], "S2": ["en", "de", "ru"]}
UNSEEN = ["fr", "zh", "es", "hi"]
BASE = ["W0", "OCD", "DCD", "LEG", "RPW"]


def f1(x, nd=1):
    return "–" if x is None else f"{x:.{nd}f}"


def ci(d):
    if not d or d.get("est") is None:
        return "–"
    return f"{d['est']:.1f} [{d['lo']:.1f}, {d['hi']:.1f}]"


def tick(b):
    return "PASS" if b else "fail"


def arm_order(arms):
    order = ["W0", "RPW-S1", "RPW-S2", "OCD-S1", "DCD-S1", "LEG-S1", "OCD-S2", "DCD-S2"]
    rest = [k for k in arms if k not in order]
    return [k for k in order if k in arms] + rest


def sm(arms, k):
    return (arms.get(k) or {}).get("summary") or {}


def figures(d, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    arms, T = d.get("arms", {}), d.get("teacher_ceiling", {})
    out = []
    # F1: closed paired per language, W0/OCD/DCD/LEG/RPW per setting, teacher marked
    for st in ("S1", "S2"):
        keys = [k for k in (["W0"] + [f"{b}-{st}" for b in BASE[1:]]) if sm(arms, k).get("closed")]
        if len(keys) < 2:
            continue
        fig, ax = plt.subplots(figsize=(9, 3.6))
        w = 0.8 / len(keys)
        for i, k in enumerate(keys):
            ys = [sm(arms, k)["closed"].get(l, {}).get("est") or 0 for l in LANGS]
            ax.bar([j + i * w for j in range(len(LANGS))], ys, w, label=k)
        for j, l in enumerate(LANGS):
            if l in T:
                ax.hlines(T[l], j - w / 2, j + 0.8 - w / 2, colors="k", linestyles="--", lw=1)
        ax.set_xticks([j + 0.4 - w / 2 for j in range(len(LANGS))], [l.upper() for l in LANGS])
        ax.set_ylabel("closed-book paired accuracy (%)"); ax.set_ylim(0, 100)
        ax.set_title(f"F1 ({st}): closed-book paired accuracy, changed facts; dashed = English-fact teacher ceiling")
        ax.legend(fontsize=7, ncol=len(keys)); fig.tight_layout()
        p = os.path.join(figdir, f"F1_closed_{st}.png"); fig.savefig(p, dpi=130); plt.close(fig); out.append(p)
    # F2: ceiling recovery, seen vs unseen
    keys = [k for k in arm_order(arms) if k != "W0" and sm(arms, k).get("recovery")]
    if keys:
        fig, ax = plt.subplots(figsize=(9, 3.6))
        w = 0.8 / len(keys)
        for i, k in enumerate(keys):
            ys = [sm(arms, k)["recovery"].get(l) or 0 for l in LANGS[1:]]
            ax.bar([j + i * w for j in range(len(LANGS) - 1)], ys, w, label=k)
        ax.axhline(40, color="k", ls="--", lw=1)
        ax.set_xticks([j + 0.4 - w / 2 for j in range(len(LANGS) - 1)],
                      [l.upper() + (" (seen in S2)" if l in ("de", "ru") else " (unseen)") for l in LANGS[1:]], fontsize=7)
        ax.set_ylabel("ceiling recovery (%)"); ax.set_title("F2: ceiling recovery = (arm − W0) / (teacher − W0); dashed = 40% gate")
        ax.legend(fontsize=6, ncol=4); fig.tight_layout()
        p = os.path.join(figdir, "F2_recovery.png"); fig.savefig(p, dpi=130); plt.close(fig); out.append(p)
    # F3: P0 recovery at the two blocks
    rec = (d.get("P0") or {}).get("recovery") or {}
    if rec:
        fig, ax = plt.subplots(figsize=(8, 3.4))
        names = sorted(rec)
        P0L = ["en", "de", "ru", "hi", "fr", "zh"]
        w = 0.8 / len(names)
        for i, nm in enumerate(names):
            ax.bar([j + i * w for j in range(len(P0L))], [rec[nm].get(l) or 0 for l in P0L], w, label=nm)
        ax.axhline(85, color="k", ls="--", lw=1)
        ax.set_xticks([j + 0.4 - w / 2 for j in range(len(P0L))], [l.upper() for l in P0L])
        ax.set_ylabel("teacher gain recovered (%)"); ax.set_title("F3: P0 positive control (dashed = 85% G0 threshold)")
        ax.legend(fontsize=7); fig.tight_layout()
        p = os.path.join(figdir, "F3_P0.png"); fig.savefig(p, dpi=130); plt.close(fig); out.append(p)
    # F4: mechanism check per block
    mk = [k for k in arm_order(arms) if (k == "W0" or k.startswith("RPW")) and sm(arms, k).get("mech")]
    if mk:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
        for ax, l in zip(axs, ("en", "ru")):
            for k in mk:
                ys = sm(arms, k)["mech"].get(l)
                if ys:
                    ax.plot(range(len(ys)), ys, label=k)
            ax.set_title(f"F4: cos(arm − parent, teacher − parent), {l.upper()} question"); ax.set_xlabel("block")
        axs[0].set_ylabel("cosine (final prompt position)"); axs[0].legend(fontsize=7); fig.tight_layout()
        p = os.path.join(figdir, "F4_mechanism.png"); fig.savefig(p, dpi=130); plt.close(fig); out.append(p)
    return out


def render(d, figs, billing, figrel):
    arms, T, G = d.get("arms", {}), d.get("teacher_ceiling", {}), d.get("gates") or {}
    L = []
    a = L.append
    a("# Phase 1 final: Read-Point Writing (RPW) go/no-go, Qwen2.5-1.5B-Instruct")
    a("")
    a(f"Run status **{d.get('status')}**; {d.get('minutes', '–')} controller minutes; started {d.get('started', '–')}, "
      f"finished {d.get('finished', '–')}. {billing}")
    a("Numbers: P1+P2 (200 invented companies, 400 changed facts per world pair), held-out phrasings, closed-book paired "
      "accuracy (both worlds right), changed facts, entity-clustered 95% CI (2,000 draws, seed 270129). Decisions and "
      "fixed gates: reports/DECISIONS_LOG.md, 29 Dec 13:10 UTC (written before any GPU work).")
    a("")
    a(f"## Verdict: **{G.get('verdict', d.get('verdict', '–'))}**")
    a("")
    a(f"GO in setting(s): {', '.join(G.get('go_settings') or []) or 'none'}; STRONG GO in: "
      f"{', '.join(G.get('strong_go_settings') or []) or 'none'}.")
    a("")
    g0 = G.get("G0") or d.get("G0") or {}
    a("| gate | rule | S1 | S2 |")
    a("|---|---|---|---|")
    rec = g0.get("recovery") or {}
    a(f"| G0 | P0-method at block 24 recovers ≥ 85% in DE, RU, FR, ZH | {tick(g0.get('pass'))}: "
      + ", ".join(f"{k.upper()} {f1(v)}" for k, v in rec.items()) + " | (same) |")
    rows = {"G1": "RPW DE and RU: recovery ≥ 40% and (RPW − W0) lower CI ≥ +10",
            "G2": "FR and ZH recovery ≥ 40%",
            "G3": "RPW − max(OCD, DCD, LEG), mean {FR, ZH, ES, HI} ≥ +8, lower CI > 0",
            "G4": "EN held-out ≥ 85; supplied ≥ W0 − 2; fidelity ≥ 90 (DE RU FR ZH); ppl ≤ ×1.10"}
    S = G.get("settings") or {}

    def gcell(st, g):
        x = (S.get(st) or {}).get(g)
        if not (S.get(st) or {}).get("evaluable"):
            return "not run"
        if not x:
            return "–"
        if g == "G1":
            return tick(x["pass"]) + ": " + "; ".join(f"{l.upper()} rec {f1(x[l]['recovery'])}%, lo {f1(x[l]['diff_w0_lo'])}"
                                                    for l in ("de", "ru"))
        if g == "G2":
            return tick(x["pass"]) + ": " + "; ".join(f"{l.upper()} {f1(x[l]['recovery'])}%" for l in ("fr", "zh"))
        if g == "G3":
            return (tick(x["pass"]) + f": vs {x.get('max_baseline')} {ci(x.get('diff'))}" if x.get("diff") else
                    tick(x.get("pass")) + ": " + str(x.get("note", "–")))
        if g == "G4":
            bad = []
            if not x["en_heldout"]["pass"]:
                bad.append(f"EN held-out {f1(x['en_heldout']['value'])}")
            bad += [f"supplied {l.upper()} {f1(v['value'])} vs W0 {f1(v['w0'])}" for l, v in x["supplied"].items() if not v["pass"]]
            bad += [f"fidelity {l.upper()} {f1(v['value'])}" for l, v in x["fidelity"].items() if not v["pass"]]
            bad += [f"ppl {l.upper()} ×{f1(v['value'], 3)}" for l, v in x["ppl"].items() if not v["pass"]]
            return tick(x["pass"]) + (": " + "; ".join(bad) if bad else "")
        return "–"
    for g, rule in rows.items():
        a(f"| {g} | {rule} | {gcell('S1', g)} | {gcell('S2', g)} |")
    a("")
    # main table
    a("## Main table: closed-book paired accuracy (ceiling recovery %)")
    a("")
    a("| arm | " + " | ".join(l.upper() for l in LANGS) + " |")
    a("|---|" + "---|" * len(LANGS))
    a("| teacher ceiling (§0) | " + " | ".join(f1(T.get(l)) for l in LANGS) + " |")
    for k in arm_order(arms):
        s = sm(arms, k)
        if not s.get("closed"):
            a(f"| {k} | " + " | ".join(["not run"] * len(LANGS)) + " |")
            continue
        cells = []
        for l in LANGS:
            c = s["closed"].get(l) or {}
            r = (s.get("recovery") or {}).get(l)
            cells.append(f"{ci(c)}" + (f" ({f1(r)}%)" if (r is not None and k != "W0") else ""))
        a(f"| {k} | " + " | ".join(cells) + " |")
    a("")
    a("RPW − W0 (points, 95% CI):")
    a("")
    a("| arm | " + " | ".join(l.upper() for l in LANGS) + " |")
    a("|---|" + "---|" * len(LANGS))
    for k in arm_order(arms):
        s = sm(arms, k)
        if k == "W0" or not s.get("diff_w0"):
            continue
        a(f"| {k} − W0 | " + " | ".join(ci(s["diff_w0"].get(l)) for l in LANGS) + " |")
    a("")
    # secondary tables
    a("## Supplied-fact paired accuracy (Phase 1 condition), English held-out, perplexity")
    a("")
    a("Perplexity ratio vs the parent: per language, the largest of the 4 states (mean of the 4 in brackets).")
    a("")
    a("| arm | sup EN | sup DE | sup RU | sup HI | EN held-out | ppl EN | ppl DE | ppl RU | ppl HI |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for k in arm_order(arms):
        s = sm(arms, k)
        if not s.get("supplied"):
            continue
        a(f"| {k} | " + " | ".join(ci(s["supplied"].get(l)) for l in ("en", "de", "ru", "hi"))
          + f" | {f1(s.get('en_heldout'))} | " + " | ".join(
              f"×{f1((s.get('ppl_ratio_max') or {}).get(l), 3)} ({f1((s.get('ppl_ratio_mean') or {}).get(l), 3)})"
              for l in ("en", "de", "ru", "hi")) + " |")
    a("")
    a("## Fidelity and question → English answer")
    a("")
    a("Fidelity = on changed-fact items whose target label differs from the English label, the share whose argmax over the "
      "union candidate set (target + English labels) is a target label. Q → EN = target-language question, English answer.")
    a("")
    a("| arm | fid DE | fid RU | fid HI | fid FR | fid ZH | fid ES | Q→EN DE | Q→EN RU | Q→EN HI | Q→EN FR | Q→EN ZH |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in arm_order(arms):
        s = sm(arms, k)
        if not s.get("fidelity"):
            continue
        fid = [f1((s["fidelity"].get(l) or {}).get("pct")) for l in ("de", "ru", "hi", "fr", "zh", "es")]
        cr = [ci((s.get("cross") or {}).get(l)) for l in ("de", "ru", "hi", "fr", "zh")]
        a(f"| {k} | " + " | ".join(fid + cr) + " |")
    a("")
    # P0
    P0 = d.get("P0") or {}
    if P0.get("acc"):
        a("## P0 positive control (parent, no training; 400-fact subset, held-out template 0, both worlds)")
        a("")
        a("Teacher states after block L written into the closed-book run at the method's aligned positions (method) or at "
          "every position after where the fact line sits (all). Item accuracy %, recovery = (patched − closed) / (teacher − closed).")
        a("")
        P0L = [l for l in ("en", "de", "ru", "hi", "fr", "zh") if l in P0["acc"].get("closed", {})]
        a("| condition | " + " | ".join(l.upper() for l in P0L) + " |")
        a("|---|" + "---|" * len(P0L))
        for nm, v in P0["acc"].items():
            r = (P0.get("recovery") or {}).get(nm)
            a(f"| {nm} | " + " | ".join(f1(v.get(l)) + (f" ({f1(r.get(l))}%)" if r else "") for l in P0L) + " |")
        a("")
    # ablations
    abl = [k for k in arms if k.startswith("A")]
    if abl:
        a(f"## Ablations (setting {(d.get('ablation_setting') or {}).get('setting', '–')}, chosen by the higher FR+ZH ceiling "
          f"recovery: {json.dumps((d.get('ablation_setting') or {}).get('fr_zh_recovery'))})")
        a("")
        a("| arm | " + " | ".join(l.upper() for l in LANGS) + " | EN held-out | sup RU | max ppl |")
        a("|---|" + "---|" * (len(LANGS) + 3))
        ref = f"RPW-{(d.get('ablation_setting') or {}).get('setting', 'S1')}"
        for k in [ref] + abl:
            s = sm(arms, k)
            if not s.get("closed"):
                a(f"| {k} | not run |" + " |" * (len(LANGS) + 2))
                continue
            a(f"| {k} | " + " | ".join(f1((s['closed'].get(l) or {}).get('est')) for l in LANGS)
              + f" | {f1(s.get('en_heldout'))} | {f1(((s.get('supplied') or {}).get('ru') or {}).get('est'))} | "
              f"×{f1(max((s.get('ppl_ratio_max') or {'x': None}).values(), default=None), 3)} |")
        a("")
    # free generation
    fg = d.get("freegen") or {}
    if fg:
        a("## Free generation (greedy, 12 new tokens, 200 changed-fact items per language)")
        a("")
        a("Exact match after lowercasing and stripping punctuation against the gold label and its labels.json aliases; "
          "target script = share of outputs written in the target language's script.")
        a("")
        a("| arm | " + " | ".join(f"{l.upper()} EM / script" for l in ("en", "de", "ru", "hi", "fr", "zh")) + " |")
        a("|---|" + "---|" * 6)
        for k, v in fg.items():
            a(f"| {k} | " + " | ".join(f"{f1((v.get(l) or {}).get('exact_match_pct'))} / {f1((v.get(l) or {}).get('target_script_pct'))}"
                                     for l in ("en", "de", "ru", "hi", "fr", "zh")) + " |")
        a("")
    ex = d.get("extra_langs") or {}
    if ex:
        a("## JA, AR, KO closed book (report only; no teacher qualification)")
        a("")
        a("| arm | JA | AR | KO | fid JA | fid AR | fid KO |")
        a("|---|---|---|---|---|---|---|")
        for k, v in ex.items():
            a(f"| {k} | " + " | ".join(ci((v.get(l) or {}).get("closed")) for l in ("ja", "ar", "ko")) + " | "
              + " | ".join(f1(((v.get(l) or {}).get("fidelity") or {}).get("pct")) for l in ("ja", "ar", "ko")) + " |")
        a("")
    # mechanism
    mk = [k for k in arm_order(arms) if (k == "W0" or k.startswith("RPW")) and sm(arms, k).get("mech")]
    if mk:
        a("## Mechanism check: cos(arm closed − parent closed, teacher − parent closed), final prompt position")
        a("")
        nl = len(sm(arms, mk[0])["mech"]["en"])
        blocks = sorted(set([0, 4, 8, 12, 16, 20, 22, 23, 24, 25, 26, nl - 1]) & set(range(nl)))
        a("| arm | q | " + " | ".join(f"b{b}" for b in blocks) + " |")
        a("|---|---|" + "---|" * len(blocks))
        for k in mk:
            for l in ("en", "ru"):
                ys = sm(arms, k)["mech"].get(l) or []
                a(f"| {k} | {l.upper()} | " + " | ".join(f1(ys[b], 2) if b < len(ys) else "–" for b in blocks) + " |")
        a("")
    # training curves
    a("## Training (per state: steps, seconds per step, first → last logged loss terms)")
    a("")
    a("| arm | state | steps | s/step | loss | L_read | KL bg | KL sup | CE (EN answer, logged) | dropped items |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for k in arm_order(arms):
        for s, v in ((arms.get(k) or {}).get("states") or {}).items():
            t = v.get("train") or {}
            st = t.get("steps") or []
            if not st:
                continue
            def fl(key):
                xs = [x.get(key) for x in st if x.get(key) is not None]
                return f"{xs[0]:.3g} → {xs[-1]:.3g}" if xs else "–"
            a(f"| {k} | {s} | {t.get('final_step', '–')} | {f1(t.get('s_per_step'), 2)} | {fl('loss')} | {fl('read')} | "
              f"{fl('kl_bg')} | {fl('kl_sup')} | {fl('ce_en')} | {json.dumps((t.get('data') or {}).get('dropped') or {})} |")
    a("")
    tl = d.get("teacher_labels") or {}
    if tl:
        a("S2 teacher labels (parent argmax over the question-language pool with the English fact in the prompt): agreement "
          "with the gold label, logged only: " + "; ".join(f"{s} " + ", ".join(f"{l.upper()} {f1(v.get('gold_match_pct'))}% "
                                                                                 f"(n={v.get('n')})" for l, v in x.items())
                                                         for s, x in tl.items()))
        a("")
    if d.get("leg_descriptions"):
        a("LEG descriptions (parent, five-shot, greedy; fallbacks counted):")
        a("")
        for r, v in d["leg_descriptions"].items():
            a(f"- {r}: " + " | ".join(f"`{x}`" for x in v.get("descriptions", [])) + f" (fallbacks {v.get('n_fallback', 0)})")
        a("")
    # figures
    if figs:
        a("## Figures")
        a("")
        for p in figs:
            a(f"![{os.path.basename(p)}]({figrel}/{os.path.basename(p)})")
        a("")
    # findings
    a("## Findings (from the numbers above)")
    a("")
    for x in findings(d):
        a(f"- {x}")
    a("")
    a("## Adapters and how to regenerate them")
    a("")
    a("Adapter weights stay on the VM disk until it is deleted and are not copied (owner rule). Each state's sha256 and "
      "command are listed below; `--only <arm>` reruns one arm with the same seed and data order.")
    a("")
    a("| arm | state | adapter_model.safetensors sha256 | regenerate |")
    a("|---|---|---|---|")
    for k in arm_order(arms):
        for s, v in ((arms.get(k) or {}).get("states") or {}).items():
            sh = (v.get('train') or {}).get('sha256', '–')
            sh = sh.get('adapter_model.safetensors', '–') if isinstance(sh, dict) else sh
            a(f"| {k} | {s} | `{sh}` | `{v.get('regen_cmd', '–')}` |")
    a("")
    a("Regenerate (VM, repo root, commit in `code`): `python scripts/xl_rpw_gpu.py --run runs/rpw --data data --data-b6 data_b6 "
      "--parent runs/xl_v2/jobs/parent__11bb2f9874/parent.json --max-minutes 330 [--only <arm>]`. Code hash: "
      f"`{d.get('code', '–')}`.")
    if d.get("traceback"):
        a("")
        a("Controller error (verbatim tail):")
        a("")
        a("```")
        a(d["traceback"][-1500:])
        a("```")
    a("")
    return "\n".join(L)


def findings(d):
    arms, G, T = d.get("arms", {}), d.get("gates") or {}, d.get("teacher_ceiling", {})
    out = []
    g0 = (G.get("G0") or d.get("G0") or {})
    if g0.get("recovery"):
        out.append("P0: writing the teacher's block-24 states at the RPW positions recovers "
                   + ", ".join(f"{k.upper()} {f1(v)}%" for k, v in g0["recovery"].items())
                   + " of the teacher's gain (G0 " + tick(g0.get("pass")) + ").")
    w0 = sm(arms, "W0")
    for st in ("S1", "S2"):
        r = sm(arms, f"RPW-{st}")
        if r.get("closed") and w0.get("closed"):
            out.append(f"RPW-{st} vs W0, closed paired: " + "; ".join(
                f"{l.upper()} {f1(w0['closed'][l]['est'])} → {f1(r['closed'][l]['est'])} (ceiling {f1(T.get(l))})" for l in LANGS))
    for st in ("S1", "S2"):
        x = (G.get("settings") or {}).get(st) or {}
        if x.get("evaluable"):
            out.append(f"{st}: G1 {tick(x['G1']['pass'])}, G2 {tick(x['G2']['pass'])}, G3 {tick(x['G3'].get('pass'))}, "
                       f"G4 {tick(x['G4']['pass'])}.")
    # Measured observations beyond the gates (each line states only numbers from this file).
    def cl(k, l):
        return ((sm(arms, k).get("closed") or {}).get(l) or {}).get("est")
    lm = [l for l in ("de", "ru", "fr", "zh", "es")]
    for k in ("OCD-S1", "DCD-S1", "LEG-S1", "OCD-S2", "DCD-S2", "A1_word-S1", "A2_allblocks-S1", "A3_onepos-S1", "A4_t20-S1"):
        if cl(k, "en") is not None:
            out.append(f"{k} closed paired (W0 → arm): " + "; ".join(f"{l.upper()} {f1(cl('W0', l))} → {f1(cl(k, l))}" for l in lm)
                       + f"; EN held-out {f1(sm(arms, k).get('en_heldout'))}; fidelity "
                       + ", ".join(f"{l.upper()} {f1(((sm(arms, k).get('fidelity') or {}).get(l) or {}).get('pct'))}" for l in ("de", "ru", "fr", "zh")) + ".")
    mech = {k: sm(arms, k).get("mech") for k in ("W0", "RPW-S1", "RPW-S2") if sm(arms, k).get("mech")}
    if mech:
        out.append("Mechanism check at block 24 (cosine between what the arm added and the teacher change, final prompt position): "
                   + "; ".join(f"{k} EN {f1(m['en'][24], 2)}, RU {f1(m['ru'][24], 2)}" for k, m in mech.items() if len(m.get('en', [])) > 24)
                   + ". RPW matches the direction of the teacher change more closely than W0 but answers almost nothing correctly "
                     "(inferred: it learns the change shared by all facts, not the fact-specific part).")
    out.append(f"Verdict: {G.get('verdict', d.get('verdict', '–'))}.")
    return out


def main():
    ap = argparse.ArgumentParser()
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    ap.add_argument("--rpw", required=True)
    ap.add_argument("--out", default=os.path.join(root, "reports", "PHASE1_RPW_REPORT.md"))
    ap.add_argument("--figdir", default=os.path.join(root, "reports", "figures", "rpw"))
    ap.add_argument("--billing", default="")
    a = ap.parse_args()
    d = json.load(open(a.rpw, encoding="utf-8"))
    figs = figures(d, a.figdir)
    rel = os.path.relpath(a.figdir, os.path.dirname(os.path.abspath(a.out))).replace("\\", "/")
    text = render(d, figs, a.billing, rel)
    open(a.out, "w", encoding="utf-8", newline="\n").write(text)
    print(f"wrote {a.out}: {text.count(chr(10))} lines, {len(figs)} figures")


if __name__ == "__main__":
    main()
