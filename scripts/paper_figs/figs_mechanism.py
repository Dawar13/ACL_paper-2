"""Master draft, "inside the model" and "training dynamics" figures (paper/master/figures).

Laptop only, read-only on saved data: the per-item rows (study_results.files()), xl_out/study/results/results.json,
the VM study.json files, the Part G / D3 summaries, reports/v7_analysis.json. Statistics come from
xl.study.metrics (entity-clustered percentile bootstrap, 2,000 draws, seed 270129) and the helpers of
scripts/study_data_jan1_s57.py; nothing is re-estimated by hand.

    python figs_mechanism.py            # all figures + MANIFEST_mechanism.md
    python figs_mechanism.py lpi_steps  # one figure (name without the fig_ prefix); manifest not rewritten

Run with OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUTF8=1 (the laptop overheats).
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
REPO = os.path.dirname(SCRIPTS)
for p in (HERE, SCRIPTS, REPO):
    if p not in sys.path:
        sys.path.insert(0, p)

import style  # noqa: E402
style.setup()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import study_results as SR  # noqa: E402
import study_data_jan1_s57 as S57  # noqa: E402
from xl.study import metrics as M  # noqa: E402

ROOT = SR.ROOT
R = S57.jload(os.path.join(ROOT, "results", "results.json"))
V7 = S57.jload(os.path.join(REPO, "reports", "v7_analysis.json"))
MODELS = ("q7", "l8")
MN = style.MODEL_NAME
LN = style.LANG_NAME
MAN = {}            # figure name -> manifest markdown lines

# depth-third greys, shared by fig_depth (a) and (b): the same grey always means the same third of the blocks
THIRD = {"bottom": "#D9D1C9", "middle": style.CONTEXT, "top": style.INK_2}


def _f(x, d=1, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{100 * x:.{d}f}" if pct else f"{x:+.{d}f}" if d is not None else str(x)


def _ci(e, d=1, pct=False):
    if not e:
        return "–"
    if pct:
        return f"{100 * e['est']:.{d}f} [{100 * e['lo']:.{d}f}, {100 * e['hi']:.{d}f}]"
    return f"{e['est']:+.{d}f} [{e['lo']:+.{d}f}, {e['hi']:+.{d}f}]"


def _band(ax, x, lo, hi, color):
    ax.fill_between(x, lo, hi, color=color, alpha=0.18, lw=0)


def _int_ticks(ax, nb, step=4):
    ax.set_xticks(list(range(0, nb + 1, step)))
    ax.set_xlim(-0.5, nb - 0.5)


# ============================================================================ 1. LPI over training steps (M10)
M10_LANGS = ("de", "ru", "hi", "zh", "as")


def m10_series(m, arm):
    """Per checkpoint: LPI = mean over DE RU HI ZH AS of the per-language entity-clustered LPI (the D5 / DATA §5.6
    definition), CI from one shared entity bootstrap (metrics.boot_stats, union universe); the pooled metrics.lpi
    over the same rows (cross-check); paired F3 accuracy, EN and the non-EN mean, same bootstrap."""
    rows = [r for r in SR.load(f"{m}_m10_{arm}") if r.get("fmt") == "F3"]
    by = defaultdict(list)
    for r in rows:
        by[r["step"]].append(r)
    mean5 = {"mean": lambda t: float(np.mean([t[lg] for lg in M10_LANGS]))}
    out = []
    for s in sorted(by):
        rs = by[s]
        per = {lg: [r for r in rs if r["q_lang"] == lg] for lg in M10_LANGS}
        lt = {lg: M._mean_by_cluster(M.lpi_values(per[lg])) for lg in M10_LANGS}
        at = {lg: M.table(per[lg], "correct", True, "paired") for lg in M10_LANGS}
        out.append({
            "step": s,
            "lpi": M.boot_stats(lt, mean5, universe="union")["mean"],
            "lpi_lang": {lg: (float(np.mean(list(lt[lg].values()))) if lt[lg] else None) for lg in M10_LANGS},
            "lpi_pooled": M.lpi([r for r in rs if r["q_lang"] in M10_LANGS]),
            "acc_non_en": M.boot_stats(at, mean5, universe="union")["mean"],
            "acc_en": M.boot_mean(M.table([r for r in rs if r["q_lang"] == "en"], "correct", True, "paired")),
        })
    return out


def fig_lpi_steps():
    D5 = R["part_d"]["d5"]["models"]
    S = {(m, a): m10_series(m, a) for m in MODELS for a in ("T1", "T7")}
    fig, axs = plt.subplots(2, 2, figsize=(style.FULL_W, 3.2), sharex="col",
                            gridspec_kw={"height_ratios": [1.65, 1], "hspace": 0.12, "wspace": 0.22})
    for j, m in enumerate(MODELS):
        ax, bx = axs[0, j], axs[1, j]
        for a in ("T1", "T7"):
            c = style.ROLE[a]
            x = [p["step"] for p in S[(m, a)]]
            ax.plot(x, [p["lpi"]["est"] for p in S[(m, a)]], color=c, lw=1.5, marker="o", ms=2.6, label=a)
            _band(ax, x, [p["lpi"]["lo"] for p in S[(m, a)]], [p["lpi"]["hi"] for p in S[(m, a)]], c)
            bx.plot(x, [100 * p["acc_non_en"]["est"] for p in S[(m, a)]], color=c, lw=1.4)
            _band(bx, x, [100 * p["acc_non_en"]["lo"] for p in S[(m, a)]],
                  [100 * p["acc_non_en"]["hi"] for p in S[(m, a)]], c)
            bx.plot(x, [100 * p["acc_en"]["est"] for p in S[(m, a)]], color=c, lw=1.0, ls=(0, (3, 2)))
        ax.axhline(0, color=style.INK_2, lw=0.8, zorder=1)
        ax.set_title(MN[m])
        bx.set_xlabel("training step")
        bx.set_ylim(0, 100)
        bx.set_yticks([0, 50, 100])
        ax.set_xlim(0, 310)
        bx.set_xticks([0, 50, 100, 150, 200, 250, 300])
    lo = min(min(p["lpi"]["lo"] for p in v) for v in S.values())
    hi = max(max(p["lpi"]["hi"] for p in v) for v in S.values())
    for j in range(2):
        axs[0, j].set_ylim(np.floor(lo) - 0.5, np.ceil(hi) + 0.5)
    axs[0, 0].text(305, -0.35, "prefers English below", ha="right", va="top", fontsize=7, color=style.INK_2)
    axs[0, 0].set_ylabel("LPI (nats)\nlog P(ℓ) − log P(EN)")
    axs[1, 0].set_ylabel("F3 paired (%)")
    h = [Line2D([], [], color=style.ROLE["T1"], lw=1.5, marker="o", ms=2.6, label="T1 (English fine-tuning)"),
         Line2D([], [], color=style.ROLE["T7"], lw=1.5, marker="o", ms=2.6, label="T7 (self-distillation)"),
         Line2D([], [], color=style.INK_2, lw=1.4, label="accuracy, non-EN mean"),
         Line2D([], [], color=style.INK_2, lw=1.0, ls=(0, (3, 2)), label="accuracy, EN")]
    fig.legend(handles=h, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.045), handlelength=2.2,
               columnspacing=1.4)
    style.save(fig, "fig_lpi_steps")

    # ---- manifest
    L = ["| model | arm | step | LPI mean of 5 [95% CI] | LPI pooled (metrics.lpi) | D5 stored (mean of 5) | "
         "F3 non-EN % | F3 EN % |", "|---|---|---|---|---|---|---|---|"]
    chk = []
    for (m, a), ser in S.items():
        st = D5[m][a]["lpi_by_step"]
        first_neg = next((p["step"] for p in ser if p["lpi"]["est"] < 0), None)
        for p in ser:
            d5v = [z["est"] for z in (st.get(str(p["step"])) or {}).values() if isinstance(z, dict)]
            d5m = float(np.mean(d5v)) if d5v else None
            if d5m is not None:
                chk.append(abs(d5m - p["lpi"]["est"]))
            if p is ser[0] or p is ser[-1] or p["step"] in (60, 100, 150):
                L.append(f"| {MN[m]} | {a} | {p['step']} | {_ci(p['lpi'])} | {_ci(p['lpi_pooled'])} | "
                         f"{_f(d5m)} | {_ci(p['acc_non_en'], 0, True)} | {_ci(p['acc_en'], 0, True)} |")
        L.append(f"| {MN[m]} | {a} | first step with LPI < 0 | {first_neg if first_neg else 'never'} | | | | |")
    q1, l1, q7_, l7 = (S[("q7", "T1")][-1], S[("l8", "T1")][-1], S[("q7", "T7")][-1], S[("l8", "T7")][-1])
    MAN["fig_lpi_steps"] = [
        "Source: per-item M10 rows `q7_m10_T1`, `q7_m10_T7`, `l8_m10_T1`, `l8_m10_T7` (VMs vq-a, vl-a; checkpoints "
        "every 20 steps, 100 facts / 50 entities, both worlds, F3 rows). LPI per language = "
        "`metrics._mean_by_cluster(metrics.lpi_values(rows))` (gold labels that differ between ℓ and EN only); the "
        "plotted value is the mean of the five language means (DE RU HI ZH AS) with one shared entity bootstrap "
        "(`metrics.boot_stats`, union universe, 2,000 draws, seed 270129). Accuracy = `metrics.table(..., 'paired')`. "
        "Cross-check: stored D5 `lpi_by_step` (results.json part_d.d5) vs recomputed, max |difference| = "
        f"{max(chk):.4f} nats over {len(chk)} checkpoints.", "", *L, "",
        "**Draft caption.** *Training dynamics of the language preference.* LPI is the log-probability of the gold "
        "answer's target-language label minus that of its English label (F3, mean over DE, RU, HI, ZH, AS; below 0 "
        "the model prefers to say the English word). Under plain English fine-tuning (T1) the preference drifts "
        "toward English from the first checkpoints, while the English answers are still being learned, and ends at "
        f"{q1['lpi']['est']:.1f} (Qwen) and "
        f"{l1['lpi']['est']:.1f} (Llama) nats, while self-distillation (T7) stays above zero throughout "
        f"({q7_['lpi']['est']:+.1f} and {l7['lpi']['est']:+.1f} at its last checkpoint). Bottom: paired F3 accuracy; "
        "dashed = English questions, solid = mean of the five other languages. Bands: 95% entity-clustered CIs.",
        "",
        "Caveats: T7's checkpoints run to step 300 and T1's to 150 (the arms' own schedules), so the two "
        "curves are not matched in compute. Before EN has learned the facts (EN F3 ≈ 0 at steps 20–40) the LPI describes an untrained "
        "preference. The pooled `metrics.lpi` (all five languages in one table, which weights languages by their "
        "items and entities; AS has 35 of 50 entities) is listed next to the plotted mean-of-languages for "
        "transparency. AS items exist for fewer entities, so some bootstrap draws carry few AS values."]


# ============================================================================ 2. final LPI per arm (v7)
ARMS_LPI = ("T1", "B5", "B2", "T7", "B1", "B4")


def fig_lpi_arms():
    L = V7["lpi"]
    fig, axs = plt.subplots(1, 2, figsize=(style.HALF_W, 2.35), sharey=True, gridspec_kw={"wspace": 0.12})
    y = {a: i for i, a in enumerate(reversed(ARMS_LPI))}
    for ax, pool, title in ((axs[0], "seen", "Seen (DE, RU)"), (axs[1], "held-out", "Held-out (8)")):
        ax.axvline(0, color=style.INK_2, lw=0.8, zorder=1)
        for m, dy in (("q7", 0.15), ("l8", -0.15)):
            for a in ARMS_LPI:
                e = L[m][a][pool]
                ax.errorbar(e["est"], y[a] + dy, xerr=style.ci_err(e["est"], e["lo"], e["hi"]), fmt="o", ms=2.8,
                            color=style.ROLE[m], ecolor=style.ROLE[m], elinewidth=0.9, capsize=0, zorder=3)
        ax.set_title(title, fontsize=8, fontweight="bold")
        ax.set_xlim(-31, 13)
        ax.set_xticks([-30, -20, -10, 0, 10])
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("LPI (nats)")
    axs[0].axhspan(2.5, 5.5, color=style.GRID, alpha=0.45, lw=0, zorder=0)
    axs[1].axhspan(2.5, 5.5, color=style.GRID, alpha=0.45, lw=0, zorder=0)
    axs[0].set_yticks(list(y.values()))
    axs[0].set_yticklabels(list(y.keys()))
    axs[0].set_ylim(-0.6, len(ARMS_LPI) - 0.4)
    axs[0].text(-30, 4.5, "facts answered\nin English", fontsize=6.3, color=style.INK_2, va="center", linespacing=1.1)
    axs[0].text(-30, 1.0, "facts answered\nin ℓ", fontsize=6.3, color=style.INK_2, va="center", linespacing=1.1)
    h = [Line2D([], [], color=style.ROLE[m], marker="o", ms=3.2, lw=0, label=MN[m]) for m in MODELS]
    fig.legend(handles=h, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.07), handletextpad=0.3)
    style.save(fig, "fig_lpi_arms")
    rows = ["| arm | Qwen seen | Qwen held-out | Llama seen | Llama held-out |", "|---|---|---|---|---|"]
    for a in ARMS_LPI:
        rows.append(f"| {a} | " + " | ".join(_ci(L[m][a][p]) for m in MODELS for p in ("seen", "held-out")) + " |")
    MAN["fig_lpi_arms"] = [
        "Source: `reports/v7_analysis.json` key `lpi` (written by scripts/study_v7_analysis.py `lpi_table`: F3, "
        "closed, changed facts, paired worlds where the arm has them else world A; `metrics.lpi`, 100 entities). "
        "Seen = DE, RU; held-out = TR HI ZH AS FR ES UR ZH-Hant (all arms, incl. T7).", "", *rows, "",
        "Cross-check with PAPER_FACTS §5 (rounded seen/held-out): Qwen T1 −5/−6, B5 −4/−9, B2 −27/−28, T7 +5/+1, "
        "B1 +10/−0, B4 +6/+1; Llama T1 −3/−4, B5 −6/−7, B2 −21/−20, T7 +6/+3, B1 +10/+3, B4 +6/+2: all agree.", "",
        "**Draft caption.** *Which training data keeps the target word preferred.* Final LPI per arm (dots, 95% "
        "entity-clustered CIs, mostly narrower than the dots; Qwen terracotta, Llama teal). Arms whose training "
        "answers to the fact questions are English only (T1; B5, which adds separate word-translation practice; B2, "
        "which adds self-translated questions) prefer the English label, B2 most strongly "
        f"({L['q7']['B2']['held-out']['est']:.1f} | {L['l8']['B2']['held-out']['est']:.1f} nats held-out); arms that "
        "train on fact answers written in ℓ (T7, B1, B4) keep a positive preference on the seen languages "
        f"(+{L['q7']['B1']['seen']['est']:.1f} | +{L['l8']['B1']['seen']['est']:.1f} for B1) and stay near or above "
        "zero on held-out ones.", "",
        "Caveats: the held-out pool mixes 8 languages; B1 Qwen held-out is ≈ 0 "
        f"({_ci(L['q7']['B1']['held-out'])}). The t7cmp pool (HI ZH AS UR) in the same key is not shown. B arms "
        "train 600 steps, T1 150."]


# ============================================================================ 3. logit lens (M1)
M1_LANGS = ("de", "tr", "ru", "hi", "zh", "as")


def m1_curves(rows):
    """Per block: share of items whose gold is top-1 among the pool in its target-language form / its EN form.
    Non-EN rows whose two labels start with different first tokens (first_same False); entity-clustered CI at the
    last block (fact means, then entity means, metrics.boot_mean)."""
    rs = [r for r in rows if r.get("q_lang") in M1_LANGS and not r.get("first_same")]
    T = np.array([S57._arr(r["rank_l"]) for r in rs]) == 0
    E = np.array([S57._arr(r["rank_en"]) for r in rs]) == 0

    def last_ci(X):
        fv = defaultdict(list); ent = {}
        for r, v in zip(rs, X[:, -1]):
            fv[r["fact_id"]].append(float(v)); ent[r["fact_id"]] = r.get("entity") or r["fact_id"]
        return M.boot_mean(M.entity_means({f: (ent[f], float(np.mean(v))) for f, v in fv.items()}))
    return {"n": len(rs), "n_ent": len({r.get("entity") for r in rs}), "tgt": T.mean(0), "en": E.mean(0),
            "tgt_last": last_ci(T), "en_last": last_ci(E)}


def fig_logit_lens():
    C = {}
    for m in MODELS:
        for a, (vm, name) in S57.M1_FILES[m].items():
            rows = S57.pred(vm, name)
            if rows:
                C[(m, a)] = (m1_curves(rows), rows)
    fig, axs = plt.subplots(1, 2, figsize=(style.FULL_W, 2.45), gridspec_kw={"wspace": 0.24,
                                                                              "width_ratios": [28, 32]})
    col = {"native": style.ROLE["parent"], "T1": style.ROLE["T1"], "T7": style.ROLE["T7"]}
    for ax, m in zip(axs, MODELS):
        nb = None
        for a in ("native", "T7", "T1"):
            if (m, a) not in C:
                continue
            c = C[(m, a)][0]
            nb = len(c["tgt"])
            x = np.arange(nb)
            lw = 1.6 if a == "T1" else 1.15 if a == "native" else 1.3
            ax.plot(x, 100 * c["tgt"], color=col[a], lw=lw)
            ax.plot(x, 100 * c["en"], color=col[a], lw=lw, ls=(0, (3.5, 1.8)))
        c = C[(m, "T1")][0]
        ax.fill_between(np.arange(nb), 100 * c["tgt"], 100 * c["en"], where=c["en"] >= c["tgt"],
                        color=style.ROLE["T1"], alpha=0.12, lw=0)
        for key, txt in (("en", "EN"), ("tgt", "ℓ")):
            ax.annotate(f"{txt} {100 * c[key][-1]:.0f}", (nb - 0.5, 100 * c[key][-1]), xytext=(2.5, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=6.8, color=style.INK,
                        annotation_clip=False)
        _int_ticks(ax, nb)
        ax.set_xlim(-0.5, nb - 0.5)
        ax.set_ylim(0, 100)
        ax.set_title(f"{MN[m]} ({nb} blocks)")
        ax.set_xlabel("block")
    axs[0].set_ylabel("items with the form top-1 (%)")
    h = [Line2D([], [], color=style.ROLE["T1"], lw=1.6, label="T1"),
         Line2D([], [], color=style.ROLE["T7"], lw=1.3, label="T7"),
         Line2D([], [], color=style.ROLE["parent"], lw=1.3, label="parent, native facts"),
         Line2D([], [], color=style.INK_2, lw=1.3, label="target-language form"),
         Line2D([], [], color=style.INK_2, lw=1.3, ls=(0, (3.5, 1.8)), label="English form")]
    fig.legend(handles=h, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.06), handlelength=2.3,
               columnspacing=1.3)
    style.save(fig, "fig_logit_lens")

    # ---- manifest
    rows = ["| model | arm | n items (entities) | block | target form top-1 % | EN form top-1 % |", "|---|---|---|---|---|---|",
            "| | | | | item share (plotted); at the last block also the entity mean [95% CI] | |"]
    for (m, a), (c, _) in C.items():
        nb = len(c["tgt"])
        for b in (nb // 4, nb // 2, (3 * nb) // 4, nb - 2):
            rows.append(f"| {MN[m]} | {a} | {c['n']} ({c['n_ent']}) | {b} | {100 * c['tgt'][b]:.0f} | {100 * c['en'][b]:.0f} |")
        rows.append(f"| {MN[m]} | {a} | {c['n']} ({c['n_ent']}) | {nb - 1} (last) | {100 * c['tgt'][-1]:.0f}; "
                    f"{_ci(c['tgt_last'], 0, True)} | {100 * c['en'][-1]:.0f}; {_ci(c['en_last'], 0, True)} |")
    chk = ["| ℓ | Qwen T1 tgt vs EN (recomputed, all items) | Llama T1 tgt vs EN |", "|---|---|---|"]
    for lg in ("de", "tr", "ru", "hi", "zh", "as"):
        v = []
        for m in MODELS:
            s = S57.m1_stats(C[(m, "T1")][1], lg)
            v.append(f"{100 * s['t_last']:.0f} vs {100 * s['e_last']:.0f}")
        chk.append(f"| {LN[lg]} | " + " | ".join(v) + " |")
    q, l = C[("q7", "T1")][0], C[("l8", "T1")][0]
    q7t7, l8t7 = C[("q7", "T7")][0], C[("l8", "T7")][0]
    qn = C.get(("q7", "native"), (None,))[0]
    MAN["fig_logit_lens"] = [
        "Source: per-item M1 rows (`S57.M1_FILES`: q7-core `q7_m1_T1`, `q7_m1_T7`, `q7_q7_parent_m1`; l8-core "
        "`l8_m1_T1`, `l8_m1_T7`). Pool-restricted logit lens at the final position, world A, F3 items: `rank_l` / "
        "`rank_en` = rank of the gold among the pool values decoded by the first token of their target / English "
        "label (0 = top-1). Plotted: share of items with rank 0, per block, pooled over DE TR RU HI ZH AS, only items "
        "whose two labels start with different first tokens (`first_same` False; where they are the same the two "
        "curves are identical by construction). Native = the parent on mLAMA facts it knows (DE TR RU HI ZH; no AS). "
        "Last-block CIs: fact means → entity means → `metrics.boot_mean`.", "", *rows, "",
        "Cross-check with DATA §5.2 last column (T1, all items incl. same-first-token ones), recomputed with "
        "`S57.m1_stats`:", "", *chk, "",
        "DATA §5.2 says HI 44 vs 83 | 58 vs 90, RU 65 vs 88 | 77 vs 93, DE 66 vs 82 | 74 vs 94, TR 46 vs 61 | 72 vs 83, "
        "ZH 79 vs 93 | 75 vs 95, AS 52 vs 79 | 98 vs 92.", "",
        "**Draft caption.** *The taught fact ends on the English word.* Pool-restricted logit lens at the answer "
        "position: share of items whose gold answer is the top-ranked pool value when read through its "
        "target-language form (solid) or its English form (dashed), per block, pooled over six non-English question "
        "languages. After T1 both forms sit at a low floor through the early and middle blocks; the English form "
        "starts to climb first (from about block 21 in Qwen and block 15 in Llama), the target form later and less, "
        f"and the English form wins at the last block ({100 * q['en'][-1]:.0f} vs {100 * q['tgt'][-1]:.0f}% for Qwen, {100 * l['en'][-1]:.0f} vs "
        f"{100 * l['tgt'][-1]:.0f}% for Llama, as shares of items; shaded gap). T7 raises the target form to {100 * q7t7['tgt'][-1]:.0f} "
        f"| {100 * l8t7['tgt'][-1]:.0f}%"
        + (f", and for facts the parent knows natively the target form is level with the English one "
           f"({100 * qn['tgt'][-1]:.0f} vs {100 * qn['en'][-1]:.0f}%)." if qn else "."), "",
        "Caveats: (1) the two readings are separate rankings, so an item can be top-1 in both forms; the shares do "
        "not sum to 100. (2) In the first two thirds of the blocks the shares sit at a 10–20% floor that is close "
        "to what a pool of 6–16 candidates gives by chance; the 'target form rises in the middle' reading in "
        "PAPER_FACTS §8 rests on 'ever top-1 at some block' (76–100%), which is not separated from that floor in "
        "these pooled curves: the target form does not rise in the middle blocks here, it rises late, together "
        "with (and below) the English form. (3) Llama native: not run (l8-core did not run M1 on the parent). "
        "(4) Native items are mLAMA facts, not the taught entities, and have no AS."]


# ============================================================================ 4. translation retrieval heatmap
HEAT_LANGS = ("de", "fr", "es", "tr", "ru", "hi", "ur", "zh", "zh-Hant", "as")


def g1_summary(m):
    return S57.jload(R["part_g"]["sources"][m]["summary"])


def geo_npz(m):
    """The laptop copy of the G1 curves: geo2 for Qwen (attention-sink fix, DECISIONS_LOG 09:10 UTC), geo for Llama."""
    run = "geo2" if m.startswith("q") else "geo"
    return np.load(os.path.join(ROOT, run, "x", "runs", "study", run, "G_" + m, "G", "g1_curves.npz"))


def fig_geometry():
    d3 = R["part_d"]["d3"]["models"]
    fig = plt.figure(figsize=(style.FULL_W, 2.55))
    gs = fig.add_gridspec(1, 3, width_ratios=[28, 32, 1.1], wspace=0.08)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    cax = fig.add_subplot(gs[0, 2])
    info, xchk = {}, {}
    for j, (ax, m) in enumerate(zip(axs, MODELS)):
        G = g1_summary(m)
        cv = G["G1"]["mean_raw"]["curves"]["retrieval"]
        z = geo_npz(m)
        zl = [str(x) for x in z["langs"]]
        xchk[m] = max(float(np.max(np.abs(np.array(cv[k]) - z["mean_raw_retrieval"][zl.index(k)]))) for k in cv)
        codes = [S57.FL[lg] for lg in HEAT_LANGS]
        mat = [cv[c] for c in codes]
        mean34 = np.array(G["G1"]["mean_retrieval"])
        mat = np.array(mat + [list(np.full(len(mean34), np.nan))] + [list(mean34)])
        nb = mat.shape[1]
        im = ax.imshow(mat, aspect="auto", cmap=style.SEQ, vmin=0, vmax=1, interpolation="nearest")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        labels = [LN.get(lg.lower(), lg) for lg in HEAT_LANGS] + ["", "mean (34)"]
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels if j == 0 else [])
        ax.tick_params(axis="y", length=0)
        ax.set_xticks(list(range(0, nb, 4)))
        ax.set_xlabel("block")
        b = d3[m]["bridge"]
        yb = -1.05
        ax.plot([b["entry"] - 0.45, b["exit"] + 0.45], [yb, yb], color=style.INK, lw=1.0, clip_on=False,
                solid_capstyle="butt")
        for xe in (b["entry"] - 0.45, b["exit"] + 0.45):
            ax.plot([xe, xe], [yb, yb + 0.35], color=style.INK, lw=1.0, clip_on=False)
        ax.plot([b["peak"]], [yb], marker="v", ms=4.2, color=style.INK, clip_on=False)
        ax.text((b["entry"] + b["exit"]) / 2, yb - 0.35, f"bridge {b['entry']}–{b['exit']}, peak {b['peak']}",
                ha="center", va="bottom", fontsize=7, color=style.INK)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_title(MN[m], pad=24)
        info[m] = {"codes": codes, "cv": cv, "mean34": mean34, "bridge": b,
                   "lang_bridge": {c: G["G1"]["mean_raw"]["bridge"][c] for c in codes}}
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_label("translation retrieval", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    style.save(fig, "fig_geometry")
    rows = ["| ℓ | Qwen max @block | Qwen at block 14 | Qwen bridge (0.8 × own max) | Llama max @block | "
            "Llama at block 10 | Llama bridge |", "|---|---|---|---|---|---|---|"]
    for lg, c in zip(HEAT_LANGS, info["q7"]["codes"]):
        cells = []
        for m, pk in (("q7", 14), ("l8", 10)):
            v = np.array(info[m]["cv"][c]); lb = info[m]["lang_bridge"][c]
            cells += [f"{v.max():.2f} @{int(v.argmax())}", f"{v[pk]:.2f}",
                      f"{lb['entry']}–{lb['exit']} ({100 * lb['width']:.0f}%)"]
        rows.append(f"| {LN.get(lg.lower(), lg)} | " + " | ".join(cells) + " |")
    for m in MODELS:
        v = info[m]["mean34"]
        rows.append(f"| mean (34), {MN[m]} | max {v.max():.2f} @{int(v.argmax())} | D3 bridge {info[m]['bridge']['entry']}–"
                    f"{info[m]['bridge']['exit']}, peak {info[m]['bridge']['peak']}, width "
                    f"{100 * info[m]['bridge']['width']:.0f}% | | | | |")
    q, l = info["q7"], info["l8"]
    MAN["fig_geometry"] = [
        "Source: Part G1 summaries of the parent (instruct) models, as referenced by results.json "
        "`part_g.sources[m].summary` (q7-core/q7/G/summary.json, l8-core/l8/G/summary.json): "
        "`G1.mean_raw.curves.retrieval` (per language: mean of X→EN and EN→X top-1 retrieval of 300 parallel FLORES "
        "sentences, mean-pooled raw block outputs) and `G1.mean_retrieval` (mean over the 34 non-EN languages). "
        "Bridge markers = results.json `part_d.d3.models[m].bridge` (blocks where the 34-language mean ≥ 0.8 × its "
        "max). Cross-check with the g1_curves.npz copies (geo2/G_q7 for Qwen, geo/G_l8 for Llama): max |difference| "
        f"{xchk['q7']:.1e} (Qwen), {xchk['l8']:.1e} (Llama).", "", *rows, "",
        "**Draft caption.** *Where languages meet English.* Translation retrieval between each language's FLORES "
        "sentences and their English versions, per block (darker = more sentences retrieved). Both models route "
        f"through a shared middle band, the bridge (Qwen blocks {q['bridge']['entry']}–{q['bridge']['exit']}, Llama "
        f"{l['bridge']['entry']}–{l['bridge']['exit']}), but Llama's is much stronger (34-language mean peaks at "
        f"{l['mean34'].max():.2f} vs {q['mean34'].max():.2f}) and Qwen's is narrow for HI, UR and AS.", "",
        "Per-language bridge widths are relative to each language's own maximum: Qwen ZH's 14% reflects an "
        "early-block maximum (0.95 at block 2), not weak retrieval (0.71 at block 14). "
        "Caveats / disagreements: (1) The Qwen g1_curves.npz in `geo/G_q7` (the path named in the task) is the "
        "superseded pre-fix run (attention-sink bug, DECISIONS_LOG 09:10 UTC; retrieval 0.07–0.2); the figure uses "
        "the fixed curves (geo2, identical to the q7-core summary). (2) DATA §7's header says the per-language "
        "bridge is 'retrieval ≥ 0.5 × that language's own max', but the code (`xl.study.geometry.BRIDGE_FRAC = 0.8`) "
        "and the stored bridges use 0.8 (e.g. Qwen HI: max 0.52, bridge blocks 10, 13–16 = 5/28 = 18%, which "
        "matches DATA's width column); the width numbers are right, the stated fraction is not. (3) DATA §7 calls "
        "these 'base models'; the summaries' model ids are the Instruct parents (the true base-model runs are "
        "G_q7base / G_l8base, not shown). (4) EN is the retrieval reference, so it has no row."]


# ============================================================================ 5. meaning vs language silhouette
def fig_meaning_language():
    d3 = R["part_d"]["d3"]["models"]
    fig, axs = plt.subplots(1, 2, figsize=(style.FULL_W, 2.1), gridspec_kw={"wspace": 0.2, "width_ratios": [28, 32]})
    info = {}
    for ax, m in zip(axs, MODELS):
        vm = d3[m]["vm"]
        D = S57.jload(os.path.join(ROOT, vm, "x", "runs", "study", vm, m, "D3", "d3_summary.json"))
        s = D["flores"]["silhouette"]["mean"]
        mean_, lang_ = np.array(s["meaning"]), np.array(s["language"])
        nb = len(mean_)
        x = np.arange(nb)
        cr = d3[m]["crossover"]["mean"]
        ml = cr["meaning_layers"]
        ax.axvspan(min(ml) - 0.5, max(ml) + 0.5, color="#F1D9B8", alpha=0.55, lw=0, zorder=0)
        ax.plot(x, lang_, color=style.INK_2, lw=1.4, ls=(0, (3.5, 1.8)), label="grouped by language")
        ax.plot(x, mean_, color=style.INK, lw=1.6, label="grouped by meaning")
        ax.axhline(0, color=style.GRID, lw=0.8)
        ax.text((min(ml) + max(ml)) / 2, 0.41, f"meaning >\nlanguage\nblocks {min(ml)}–{max(ml)}", ha="center",
                va="center", fontsize=6.8, color=style.INK, linespacing=1.15)
        pk = d3[m]["bridge"]["peak"]
        ax.plot([pk], [-0.09], marker="^", ms=4, color=style.INK, clip_on=False)
        ax.text(pk + 0.6, -0.09, "bridge peak", fontsize=6.3, color=style.INK_2, va="center")
        _int_ticks(ax, nb)
        ax.set_ylim(-0.11, 0.72)
        ax.set_title(MN[m])
        ax.set_xlabel("block")
        info[m] = {"meaning": mean_, "language": lang_, "cr": cr, "last": d3[m]["crossover"]["last"]}
    axs[0].set_ylabel("silhouette")
    axs[0].legend(loc="upper left", bbox_to_anchor=(0.0, 1.03), handlelength=2.4)
    style.save(fig, "fig_meaning_language")
    rows = ["| model | block | s(meaning) | s(language) |", "|---|---|---|---|"]
    for m in MODELS:
        v = info[m]; nb = len(v["meaning"])
        for b in sorted({0, v["cr"]["meaning_over"], d3[m]["bridge"]["peak"], v["cr"]["language_back"], nb - 1}):
            rows.append(f"| {MN[m]} | {b} | {v['meaning'][b]:.3f} | {v['language'][b]:.3f} |")
    q, l = info["q7"]["cr"], info["l8"]["cr"]
    MAN["fig_meaning_language"] = [
        "Source: D3 summaries (`vq-b/q7/D3/d3_summary.json`, `vl-b/l8/D3/d3_summary.json`) key "
        "`flores.silhouette.mean` (sentence-mean states of the parent models, 35 languages × 300 FLORES sentences; "
        "silhouette with cosine distance on centred states: grouped by language = 35 clusters, grouped by meaning = "
        "300 parallel-sentence clusters). Crossover = results.json `part_d.d3.models[m].crossover.mean`.", "", *rows, "",
        f"Crossover (sentence mean): Qwen meaning_over {q['meaning_over']}, language_back {q['language_back']}; Llama "
        f"{l['meaning_over']}, {l['language_back']}. Last-token states: Qwen {info['q7']['last']['meaning_over']}–"
        f"{info['q7']['last']['language_back']}, Llama {info['l8']['last']['meaning_over']}–"
        f"{info['l8']['last']['language_back']} (DATA §7: 13–18 | 5–16 and 8–20 | 4–20: agrees).", "",
        "**Draft caption.** *Meaning overtakes language only in the middle.* Silhouette of the sentence "
        "representations when grouped by language (dashed) or by meaning (solid, parallel sentences). Early and late "
        "blocks organise the states by language; only in the shaded middle band does meaning win (Qwen blocks "
        f"{min(q['meaning_layers'])}–{max(q['meaning_layers'])}, Llama {min(l['meaning_layers'])}–"
        f"{max(l['meaning_layers'])}), which is where the translation bridge peaks (triangle).", "",
        "Caveats: model-level curves; a per-language crossover is not available. Qwen's meaning silhouette never "
        f"exceeds {info['q7']['meaning'].max():.2f}, so its 'meaning' band is a narrow margin. The arrays "
        "`mean_raw_s_meaning` / `mean_raw_s_language` in g1_curves.npz are not silhouettes (they are G1's mean "
        "cosine with the parallel EN sentence and mean within-language cosine, `xl.study.geometry.g1_metrics`), so "
        "they are not used here and do not match the D3 values."]


# ============================================================================ 6. depth: T9 bands, ΔW, M8
M_SRC = {("q7", "T1"): ("q7-core", "q7:M:T1b"), ("q7", "T7"): ("vq-a", "q7:M:T7"),
         ("l8", "T1"): ("vl-a", "l8:M:T1"), ("l8", "T7"): ("vl-a", "l8:M:T7")}   # = S57.s55's src


def fig_depth():
    ev = R["why_chain"][0]["evidence"]["T9_bands_qwen_F3_P1"]
    cell = R["cells"]["q7"]
    T9 = {}
    for lg in ("en", "ru", "hi", "zh"):
        for a in ("T1", "T9a", "T9b", "T9c"):
            e = (ev.get(lg) or {}).get(a)
            if e:
                T9[(lg, a)] = {"est": e["est"], "lo": e["lo"], "hi": e["hi"], "src": "why_chain"}
            else:
                f = cell[a]["P1"]["formats"]["F3"][lg]
                T9[(lg, a)] = {"est": f["acc"], "lo": f["lo"], "hi": f["hi"], "src": "cells"}
    VR = {vm: S57.vm_results(vm) for vm in {v[0] for v in M_SRC.values()}}
    MV = {k: VR[vm].get(key) or {} for k, (vm, key) in M_SRC.items()}
    DW = {k: S57.dw_thirds(v.get("M6")) for k, v in MV.items()}
    M8 = {k: v.get("M8") for k, v in MV.items()}

    fig = plt.figure(figsize=(style.FULL_W, 3.35))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], hspace=0.62, wspace=0.42, width_ratios=[1.05, 1, 1])
    ax = fig.add_subplot(gs[0, :])
    arms = [("T1", "T1: LoRA on all blocks", style.ROLE["T1"]), ("T9a", "T9a: bottom third only", THIRD["bottom"]),
            ("T9b", "T9b: middle third only", THIRD["middle"]), ("T9c", "T9c: top third only", THIRD["top"])]
    w = 0.19
    for i, lg in enumerate(("en", "ru", "hi", "zh")):
        for k, (a, lab, c) in enumerate(arms):
            e = T9[(lg, a)]
            xx = i + (k - 1.5) * (w + 0.02)
            ax.bar(xx, 100 * e["est"], width=w, color=c, label=lab if i == 0 else None, zorder=2)
            ax.errorbar(xx, 100 * e["est"], yerr=[[100 * (e["est"] - e["lo"])], [100 * (e["hi"] - e["est"])]],
                        fmt="none", ecolor=style.INK, elinewidth=0.7, capsize=0, zorder=3)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["EN", "RU", "HI", "ZH"])
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 100)
    ax.set_ylabel("F3 paired (%)")
    ax.set_title("a  Qwen2.5-7B: LoRA restricted to one third of the blocks")
    ax.legend(loc="upper right", ncol=2, fontsize=7, handlelength=1.2, columnspacing=1.0)

    bx = fig.add_subplot(gs[1, 0])
    keys = [("q7", "T1"), ("q7", "T7"), ("l8", "T1"), ("l8", "T7")]
    labs = ["Qwen T1", "Qwen T7", "Llama T1", "Llama T7"]
    for i, k in enumerate(keys):
        left = 0.0
        for t, name in enumerate(("bottom", "middle", "top")):
            v = DW[k][t]
            bx.barh(i, 100 * v, left=100 * left, color=THIRD[name], height=0.66, zorder=2,
                    edgecolor=style.SURFACE, linewidth=0.8)
            bx.text(100 * (left + v / 2), i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.8,
                    color=style.INK if name == "bottom" else style.SURFACE)
            left += v
    bx.set_yticks(range(4))
    bx.set_yticklabels(labs)
    bx.set_ylim(3.6, -0.6)
    bx.set_xlim(0, 100)
    bx.set_xticks([0, 50, 100])
    bx.grid(False)
    bx.set_xlabel("share of ‖ΔW‖² (%)")
    bx.set_title("b  ΔW by depth third", fontsize=8.5)

    for j, m in enumerate(MODELS):
        cx = fig.add_subplot(gs[1, 1 + j])
        nb = None
        for a in ("T1", "T7"):
            c = M8[(m, a)]
            if not c:
                continue
            nb = c["nb"]
            pts = c["curves"]["upper"]
            x = [p["k"] for p in pts]
            cx.plot(x, [100 * p["en"]["est"] for p in pts], color=style.ROLE[a], lw=1.4, marker="o", ms=2.6, label=a)
            _band(cx, x, [100 * p["en"]["lo"] for p in pts], [100 * p["en"]["hi"] for p in pts], style.ROLE[a])
        cx.set_ylim(0, 105)
        cx.set_xlim(-0.8, nb + 0.8)
        cx.set_xticks(M8[(m, "T1")]["ks"][::2])
        cx.set_xlabel("first kept block, k")
        cx.set_title(f"{'cd'[j]}  {MN[m]}", fontsize=8.5)
        if j == 0:
            cx.set_ylabel("EN F3 (%)")
        if j == 0:
            cx.legend(loc="upper right", handlelength=1.6)
    style.save(fig, "fig_depth")

    # ---- manifest
    rows = ["| ℓ | T1 | T9a bottom | T9b middle | T9c top | source |", "|---|---|---|---|---|---|"]
    for lg in ("en", "ru", "hi", "zh"):
        rows.append(f"| {LN[lg]} | " + " | ".join(_ci(T9[(lg, a)], 0, True) for a in ("T1", "T9a", "T9b", "T9c"))
                    + f" | {T9[(lg, 'T1')]['src']} |")
    dw = ["| arm | bottom / middle / top (%) | M6 source |", "|---|---|---|"]
    for k, lab in zip(keys, labs):
        dw.append(f"| {lab} | " + " / ".join(f"{100 * x:.1f}" for x in DW[k]) + f" | {M_SRC[k][0]} `{M_SRC[k][1]}` |")
    m8 = ["| model | arm | k: EN F3 % [95% CI] (upper curve) | k90 / lower (S57.m8_summary) |", "|---|---|---|---|"]
    for k in keys:
        c = M8[k]
        s = S57.m8_summary(c)
        m8.append(f"| {MN[k[0]]} | {k[1]} | " + "; ".join(
            f"{p['k']}: {100 * p['en']['est']:.0f} [{100 * p['en']['lo']:.0f}, {100 * p['en']['hi']:.0f}]"
            for p in c["curves"]["upper"]) + f" | {s['k90']}/{s['nb']} / lower {s['lower']} |")
    t1q = M8[("q7", "T1")]["curves"]["upper"]
    MAN["fig_depth"] = [
        "Sources: (a) results.json `why_chain[0].evidence.T9_bands_qwen_F3_P1` (EN, RU) and, where that key has no "
        "entry, `cells.q7.<arm>.P1.formats.F3.<ℓ>` (HI, ZH; same table as DATA §5.5's T9 line): paired F3 "
        "accuracy, 100 entities, entity-clustered 95% CI. (b) M6 of each arm's study.json (VM/key as "
        "`S57.s55`'s src), `S57.dw_thirds` = share of Σ‖ΔW‖²_F per depth third (blocks split nb//3: Qwen 0–8 / "
        "9–17 / 18–27, Llama 0–9 / 10–20 / 21–31). (c, d) M8 `curves.upper` (ΔW kept only in blocks ≥ k, rest "
        "reset to the parent), EN F3, 100 items / 50 entities (as stored).", "", *rows, "", *dw, "", *m8, "",
        "Cross-check with DATA §5.5: T9 EN 91/77/64/68, RU 39/28/14/7, HI 20/12/3/6, ZH 62/48/26/16 (agrees, rounded); "
        "ΔW T1 42/23/35 | 34/30/36, T7 48/24/28 | 32/35/33 (agrees); k90 T1 0/28 (lower 28) | 0/32 (lower 23), T7 "
        "4/28 (lower 24) | 0/32 (lower 23) (agrees).", "",
        "**Draft caption.** *The fact is written low, not at the top.* (a) Confining Qwen's LoRA to one third of "
        "the blocks: the bottom third keeps the most accuracy in every language (EN "
        f"{100 * T9[('en', 'T9a')]['est']:.0f}% vs {100 * T9[('en', 'T1')]['est']:.0f}% with all blocks; RU "
        f"{100 * T9[('ru', 'T9a')]['est']:.0f}% vs {100 * T9[('ru', 'T1')]['est']:.0f}%); with only the middle or top "
        f"third, RU, HI and ZH fall much further (RU {100 * T9[('ru', 'T9b')]['est']:.0f} / "
        f"{100 * T9[('ru', 'T9c')]['est']:.0f}%, HI {100 * T9[('hi', 'T9b')]['est']:.0f} / "
        f"{100 * T9[('hi', 'T9c')]['est']:.0f}%). (b) Where full LoRA training puts its weight change: the largest "
        "share is in the bottom third for Qwen, spread evenly for Llama. (c, d) Keeping the trained weights only "
        "from block k upward: EN accuracy collapses once the first few blocks are reset (Qwen T1 "
        f"{100 * t1q[0]['en']['est']:.0f}% → {100 * t1q[2]['en']['est']:.0f}% at k = {t1q[2]['k']}), so no "
        "top-only slice of the update carries the fact (k90 = 0 in every case but Qwen T7, k90 = 4).", "",
        "Caveats: T9 bands were run on Qwen only (Llama T9 cut for budget, 31 Dec). ΔW shares come from one trained "
        "state (no CI). M8 is on 100 EN items from 50 entities. T9 arms train the same number of steps as T1 but on fewer "
        "parameters, so lower accuracy also reflects capacity."]


# ============================================================================ 7. fact clustering (D4)
def fig_fact_cluster():
    d4 = R["part_d"]["d4"]["models"]
    fig, axs = plt.subplots(2, 1, figsize=(style.HALF_W, 3.15), gridspec_kw={"hspace": 0.55})
    col = {"parent": style.ROLE["parent"], "T1": style.ROLE["T1"], "T7": style.ROLE["T7"]}
    lab = {"parent": "parent (native)", "T1": "T1 (taught)", "T7": "T7 (taught)"}
    for ax, m in zip(axs, MODELS):
        nb = None
        for a in ("parent", "T7", "T1"):
            dc = np.array(d4[m]["arms"][a]["diff_curve"])
            nb = len(dc)
            ax.plot(np.arange(nb), dc, color=col[a], lw=1.5 if a == "T1" else 1.3, label=lab[a])
        ax.axhline(0, color=style.INK_2, lw=0.8, zorder=1)
        bp = d4[m]["bridge_layer"]
        ax.axvline(bp, color=style.INK_2, lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
        ax.text(bp + 0.5, 0.75, "bridge peak", fontsize=6.3, color=style.INK_2, va="top")
        _int_ticks(ax, nb)
        ax.set_ylim(-1.1, 0.9)
        ax.set_title(MN[m], fontsize=8.5)
        ax.set_ylabel("fact − language\nsimilarity")
    axs[1].set_xlabel("block")
    h, lb = axs[0].get_legend_handles_labels()
    order = [lb.index(lab[a]) for a in ("parent", "T1", "T7")]
    fig.legend([h[i] for i in order], [lb[i] for i in order], loc="upper center", ncol=3,
               bbox_to_anchor=(0.53, 1.045), fontsize=6.8, handlelength=1.5, columnspacing=0.9, handletextpad=0.4)
    axs[0].text(0.2, 0.82, "groups by fact above 0", fontsize=6.3, color=style.INK_2, va="top")
    style.save(fig, "fig_fact_cluster")
    rows = ["| model | arm | VM | facts / items | peak diff @block | diff at bridge peak [95% CI] | diff at last block |",
            "|---|---|---|---|---|---|---|"]
    for m in MODELS:
        for a in ("parent", "T1", "T7"):
            x = d4[m]["arms"][a]; dc = np.array(x["diff_curve"])
            rows.append(f"| {MN[m]} | {a} | {x['vm']} | {x['n_facts']} / {x['n_items']} | {dc.max():+.2f} @{int(dc.argmax())} | "
                        f"{_ci(x['at_bridge']['diff'], 2)} (block {d4[m]['bridge_layer']}) | {dc[-1]:+.2f} |")
    MAN["fig_fact_cluster"] = [
        "Source: results.json `part_d.d4.models[m].arms[a].diff_curve` (final-position states; per item and block "
        "s_fact = mean cosine to the same fact asked in the other languages, s_lang = mean cosine to other facts in "
        "the same language; diff = s_fact − s_lang, entity mean) and `at_bridge` (CI). Taught arms: EN DE RU HI ZH "
        "AS; parent: native mLAMA facts, EN DE RU HI ZH.", "", *rows, "",
        "Cross-check with DATA §5.3: native −0.22 @13 | −0.21 @22, T1 +0.57 @23 | +0.79 @23, T7 +0.50 @23 | +0.43 @23; "
        "at bridge native −0.24 | −0.23, T1 −0.51 | −0.86, T7 −0.80 | −0.87 (agrees).", "",
        "**Draft caption.** *Taught facts group by fact only after the bridge.* Difference between a state's "
        "similarity to the same fact in other languages and to other facts in its own language, per block. For "
        "taught facts (T1, T7) the states are organised by language through the bridge and only group by fact in "
        f"late blocks (peak at block 23 in both models); for native facts of the parent the curve stays below zero.",
        "",
        "Caveats: parent and taught arms are different item sets (200 mLAMA facts vs 62 taught facts / 43 "
        "entities), so the levels are not directly comparable; only the shape across blocks is. No per-block CI "
        "is drawn (the stored per-block CIs are for arm differences)."]


# ============================================================================ main
FIGS = {"lpi_steps": fig_lpi_steps, "lpi_arms": fig_lpi_arms, "logit_lens": fig_logit_lens,
        "geometry": fig_geometry, "meaning_language": fig_meaning_language, "depth": fig_depth,
        "fact_cluster": fig_fact_cluster}

TITLES = {"fig_lpi_steps": "LPI over training steps (M10)", "fig_lpi_arms": "Final LPI per arm (v7)",
          "fig_logit_lens": "Logit lens: which form is top-1 (M1)", "fig_geometry": "Translation retrieval per block "
          "(Part G1, D3 bridge)", "fig_meaning_language": "Meaning vs language silhouette (D3)",
          "fig_depth": "Where the weights change (T9, M6, M8)", "fig_fact_cluster": "Fact vs language clustering (D4)"}


def write_manifest():
    out = ["# Mechanism and training-dynamics figures: manifest", "",
           "Generated by `scripts/paper_figs/figs_mechanism.py` (laptop, read-only on saved data). Every number "
           "below is read or recomputed from the files named; CIs are entity-clustered percentile bootstraps "
           "(2,000 draws, seed 270129) unless stated. Cells: Qwen2.5-7B-Instruct (28 blocks) and "
           "Llama-3.1-8B-Instruct (32 blocks); blocks are 0-based.", ""]
    for k in FIGS:
        name = "fig_" + k
        if name not in MAN:
            continue
        out += [f"## {name}: {TITLES[name]}", "", f"Files: `{name}.pdf` (vector), `{name}.png` (preview).", "",
                *MAN[name], ""]
    with open(os.path.join(style.OUT, "MANIFEST_mechanism.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    which = sys.argv[1:] or list(FIGS)
    for k in which:
        FIGS[k]()
        print("done", k, flush=True)
    if not sys.argv[1:]:
        write_manifest()
        print("manifest ->", os.path.join(style.OUT, "MANIFEST_mechanism.md"))
