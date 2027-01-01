"""Behavioural figures for the master draft of "Found but not said" (paper/master).

Run:  python figs_behaviour.py            regenerates every figure below and MANIFEST_behaviour.md
      python figs_behaviour.py fig_e1     regenerates one figure (the manifest is then not rewritten)

Reads only:
  R = xl_out/study/results/results.json                  (fractions 0-1)
  V = repo/write-once/reports/v7_analysis.json           (percent)
  D = repo/write-once/reports/DATA_FOR_METHOD_JAN1.md    (markdown tables; cells "Qwen / Llama")
  P = repo/write-once/reports/PAPER_FACTS.md             (only for the cross-check written to the manifest)
Every plotted number comes from these files; nothing is estimated here. Rounding uses Python's round(), as the
reports do.
"""
import os
import re
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import style  # noqa: E402

style.setup()
import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams["hatch.linewidth"] = 0.5
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

R_PATH = os.path.join(style.STUDY, "results", "results.json")
V_PATH = os.path.join(style.REPO, "reports", "v7_analysis.json")
D_PATH = os.path.join(style.REPO, "reports", "DATA_FOR_METHOD_JAN1.md")
P_PATH = os.path.join(style.REPO, "reports", "PAPER_FACTS.md")
MANIFEST = os.path.join(style.OUT, "MANIFEST_behaviour.md")

MODELS = ["q7", "l8"]
NON_EN = [l for l in style.LANG_ORDER if l != "en"]
MAN = []  # manifest entries, one per figure


# ------------------------------------------------------------------ helpers
def load():
    with open(R_PATH, encoding="utf-8") as f:
        R = json.load(f)
    with open(V_PATH, encoding="utf-8") as f:
        V = json.load(f)
    with open(D_PATH, encoding="utf-8") as f:
        D = f.read()
    return R, V, D


def lget(d, l):
    """Language lookup that tolerates 'zh-Hant' / 'zh-hant'."""
    for k in (l, l.replace("zh-hant", "zh-Hant"), l.replace("zh-Hant", "zh-hant")):
        if k in d:
            return d[k]
    return None


def lname(l):
    return style.LANG_NAME.get(l.lower(), l)


def r0(x):
    return "–" if x is None else str(int(round(x)))


def r1(x):
    return "–" if x is None else f"{round(x, 1):.1f}"


def ci(e, lo, hi, d=0):
    f = r0 if d == 0 else r1
    return f"{f(e)} [{f(lo)}, {f(hi)}]"


def md_table(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
    for row in rows:
        s += "| " + " | ".join(str(x) for x in row) + " |\n"
    return s


def add_manifest(name, width, source, table, caption, caveat):
    MAN.append(dict(name=name, width=width, source=source, table=table, caption=caption, caveat=caveat))


def md_section(D, start_pat, stop_pat=r"^## "):
    """Lines of D from the line matching start_pat up to (not including) the next line matching stop_pat."""
    lines = D.splitlines()
    i0 = next(i for i, s in enumerate(lines) if re.search(start_pat, s))
    out = []
    for s in lines[i0 + 1:]:
        if re.search(stop_pat, s):
            break
        out.append(s)
    return out


def md_rows(lines, first_col_pat=None):
    """Rows of the first markdown table in lines (list of cell lists, header and rule dropped)."""
    rows, started = [], False
    for s in lines:
        if s.startswith("|"):
            started = True
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", s.strip())[1:-1]]
            if set("".join(cells)) <= set("-: "):
                continue
            rows.append(cells)
        elif started:
            break
    return rows[1:]  # drop header


def mk_legend_handle(marker, color, fill=True, ms=4.5, ls="none", lw=1.0, label=""):
    return Line2D([0], [0], marker=marker, color=color, ls=ls, lw=lw, ms=ms, mec=color,
                  mfc=color if fill else "white", mew=0.9, label=label)


def panel_off_grid(ax, axis="x"):
    ax.grid(axis=axis, visible=False)


# ------------------------------------------------------------------ 1. format ladder
def fig_ladder(R, V, D):
    fmts = [("F4", "Picks the English label (F4)", style.INK_2, "o", False),
            ("F3", "Picks the ℓ-language label (F3)", style.OCHRE, "D", True),
            ("F1", "Writes the answer in ℓ (F1)", style.TERRACOTTA, "o", True)]
    langs = style.LANG_ORDER
    xs = {"en": 0.0}
    for i, l in enumerate(NON_EN):
        xs[l] = 1.35 + i
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 2.6), sharey=True)
    rows = []
    for ax, m in zip(axes, MODELS):
        f = R["cells"][m]["T1"]["P1"]["formats"]
        for l in langs:
            x = xs[l]
            v = {F: lget(f[F], l) for F, *_ in fmts}
            a4, a1 = 100 * v["F4"]["acc"], 100 * v["F1"]["acc"]
            ax.add_patch(Rectangle((x - 0.34, min(a1, a4)), 0.68, abs(a4 - a1), facecolor=style.TERRACOTTA,
                                   alpha=0.10, lw=0, zorder=1))
            for j, (F, lab, c, mk, fill) in enumerate(fmts):
                e, lo, hi = (100 * v[F][k] for k in ("acc", "lo", "hi"))
                ax.errorbar(x + (j - 1) * 0.21, e, yerr=[[e - lo], [hi - e]], fmt=mk, ms=3.6 if mk == "D" else 4.0,
                            mfc=c if fill else "white", mec=c, color=c, elinewidth=0.6, capsize=0, mew=0.9, zorder=3)
            rows.append([style.MODEL_NAME[m], lname(l)] + [ci(*(100 * v[F][k] for k in ("acc", "lo", "hi")))
                                                          for F, *_ in fmts] + [v["F1"]["n_entities"]])
        ax.axvline(0.68, color="#CFC6BD", lw=0.6, zorder=0)
        ax.set_xticks([xs[l] for l in langs])
        ax.set_xticklabels([lname(l) for l in langs], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.55, xs[NON_EN[-1]] + 0.55)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(style.MODEL_NAME[m])
        panel_off_grid(ax, "x")
    axes[0].set_ylabel("Paired accuracy, T1 (%)")
    handles = [mk_legend_handle(mk, c, fill, ms=4.0 if mk == "o" else 3.6, label=lab) for F, lab, c, mk, fill in fmts]
    handles.append(Patch(facecolor=style.TERRACOTTA, alpha=0.10, lw=0, label="found-but-not-said gap (F4 − F1)"))
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), handletextpad=0.3,
               columnspacing=1.0, fontsize=7)
    fig.tight_layout(w_pad=1.0)
    style.save(fig, "fig_ladder")
    add_manifest(
        "fig_ladder", "FULL_W",
        "R `cells[m]['T1']['P1']['formats'][F][lang]` {acc, lo, hi}, F ∈ {F4, F3, F1}, m ∈ {q7, l8}; paired, P1.",
        md_table(["model", "lang", "F4 [95% CI]", "F3 [95% CI]", "F1 [95% CI]", "n entities"], rows),
        "After plain English fine-tuning (T1), both models still pick the right answer among English labels in "
        "every language (F4: 58–88 for Qwen, 70–86 for Llama), yet they rarely write it in that language "
        "(F1: 12–48 and 15–43). Russian shows the gap most sharply: 83 → 16 (Qwen) and 86 → 23 (Llama). In English "
        "the three formats agree (91–93), so the fact itself is learned; what fails is saying it in another language.",
        "One training seed (Qwen T1 has a second seed, not shown). AS has 87 entities (no AS label for the rest). "
        "Shaded band = F4 − F1 per language.")


# ------------------------------------------------------------------ 2. arms heatmap (F3)
ARMS_HM = [("parent", "Parent (untouched)"), ("T1", "T1  EN fine-tune"), ("T3", "T3  RU fine-tune"),
           ("T4", "T4  ZH fine-tune"), ("T5", "T5  HI fine-tune"), ("T7", "T7  self-distillation"),
           ("T7HI", "T7+HI"), ("T10-all", "T10-all  ext. translation"), ("teacher", "Teacher (fact in prompt)")]


def fig_arms_heatmap(R, V, D):
    langs = style.LANG_ORDER
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 2.75), sharey=True)
    rows = []
    worldA = []
    for ax, m in zip(axes, MODELS):
        arms = [(a, lab) for a, lab in ARMS_HM if a in R["cells"][m]]
        M = np.full((len(arms), len(langs)), np.nan)
        flag = np.zeros_like(M, dtype=bool)
        for i, (a, lab) in enumerate(arms):
            f = R["cells"][m][a]["P1"]["formats"].get("F3", {})
            row = [style.MODEL_NAME[m], a]
            for j, l in enumerate(langs):
                c = lget(f, l)
                if c is None:
                    row.append("–")
                    continue
                M[i, j] = 100 * c["acc"]
                flag[i, j] = c.get("kind") == "acc_A"
                if flag[i, j]:
                    worldA.append(f"{style.MODEL_NAME[m]} {a} {lname(l)}")
                row.append(r0(M[i, j]) + ("†" if flag[i, j] else ""))
            rows.append(row)
        mesh = ax.pcolormesh(np.ma.masked_invalid(M), cmap=style.SEQ, vmin=0, vmax=100, edgecolors="white",
                             linewidth=0.8)
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isnan(M[i, j]):
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor="white", hatch="////", edgecolor=style.GRID, lw=0))
                    ax.text(j + 0.5, i + 0.5, "–", ha="center", va="center", fontsize=6, color=style.INK_2)
                    continue
                val = M[i, j]
                ax.text(j + 0.5, i + 0.52, r0(val) + ("†" if flag[i, j] else ""), ha="center", va="center",
                        fontsize=5.6, color="white" if val >= 58 else style.INK)
        ax.set_xticks(np.arange(len(langs)) + 0.5)
        ax.set_xticklabels([lname(l) for l in langs], rotation=45, ha="right", rotation_mode="anchor")
        ax.set_yticks(np.arange(len(arms)) + 0.5)
        ax.set_yticklabels([lab for a, lab in arms])
        ax.set_ylim(len(arms), 0)  # first arm on top (set, not inverted: the axes share y)
        ax.set_title(style.MODEL_NAME[m])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
    fig.tight_layout(w_pad=0.6)
    fig.subplots_adjust(right=0.9)
    cax = fig.add_axes([0.925, 0.30, 0.012, 0.52])
    cb = fig.colorbar(mesh, cax=cax)
    cb.outline.set_visible(False)
    cb.set_ticks([0, 50, 100])
    cb.ax.tick_params(labelsize=6.5, length=2)
    cb.set_label("F3 paired accuracy (%)", fontsize=7)
    fig.text(0.925, 0.2, "† world A only", fontsize=6, color=style.INK_2, ha="left", va="top")
    style.save(fig, "fig_arms_heatmap")
    add_manifest(
        "fig_arms_heatmap", "FULL_W",
        "R `cells[m][arm]['P1']['formats']['F3'][lang]['acc']`; arms present among parent, T1, T3, T4, T5, T7, "
        "T7HI, T10-all, teacher (all nine exist for both models). † = cell kind `acc_A` (world A only).",
        md_table(["model", "arm"] + [lname(l) for l in langs], rows),
        "Picking the right answer among target-language labels (F3) depends on which language the fact was taught "
        "in. Each single-language fine-tune (T1 EN, T3 RU, T4 ZH, T5 HI) is strong only in its own language "
        "(86–96) and transfers weakly elsewhere, while self-distillation (T7) lifts every language toward the "
        "teacher (e.g., Llama DE 95, RU 93 against teacher 99, 100). External translated data (T10-all) reaches "
        "or passes the teacher except in Urdu for Qwen (28).",
        "Parent is 0 everywhere because paired accuracy needs both counterfactual worlds right and the untouched "
        "model does not know either invented value. † cells (T7 TR, FR, ES, ZH-Hant) are world A only, scored on "
        "that world. One seed per arm. No cell is missing for these arms.")


# ------------------------------------------------------------------ 3. answer class
def fig_answer_class(R, V, D):
    arms = [("T1", "T1  plain EN fine-tune"), ("T7", "T7  self-distillation"), ("B1", "B1  co-occurring chain")]
    classes = [("number", "Year"), ("proper", "Proper\nnoun"), ("common", "Common\nnoun")]
    fig, axes = plt.subplots(1, 3, figsize=(style.FULL_W, 2.4), sharey=True)
    w = 0.19
    rows = []
    for ax, (a, title) in zip(axes, arms):
        for ci_, (cls, clab) in enumerate(classes):
            k = 0
            for m in MODELS:
                d = V["item_level"][m][a][cls]
                col = style.ROLE[m]
                for t in ("trans", "untrans"):
                    val = d[t]["f1"]
                    x = ci_ + (k - 1.5) * (w + 0.02)
                    if t == "trans":
                        ax.bar(x, val, width=w, color=col, lw=0, zorder=2)
                    else:
                        ax.bar(x, val, width=w, facecolor="white", edgecolor=col, hatch="//////", lw=0.7, zorder=2)
                    k += 1
                rows.append([a, clab.replace("\n", " "), style.MODEL_NAME[m], r1(d["trans"]["f1"]), d["trans"]["n"],
                             r1(d["untrans"]["f1"]), d["untrans"]["n"]])
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels([c for _, c in classes])
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(title)
        panel_off_grid(ax, "x")
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("Written correctly in ℓ (F1, %)\namong found items")
    handles = [Patch(facecolor=style.ROLE["q7"], lw=0, label="Qwen, word translatable"),
               Patch(facecolor="white", edgecolor=style.ROLE["q7"], hatch="//////", lw=0.7,
                     label="Qwen, not translatable"),
               Patch(facecolor=style.ROLE["l8"], lw=0, label="Llama, word translatable"),
               Patch(facecolor="white", edgecolor=style.ROLE["l8"], hatch="//////", lw=0.7,
                     label="Llama, not translatable")]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07), fontsize=7,
               handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(w_pad=0.8)
    style.save(fig, "fig_answer_class")
    add_manifest(
        "fig_answer_class", "FULL_W",
        "V `item_level[m][arm][cls][trans|untrans]` {n, f1} for arm ∈ {T1, T7, B1}, cls ∈ {number (= years), "
        "proper, common}. Items = fact × language over the 10 non-EN languages, restricted to found items "
        "(found = F4 right); translatable = the parent's G5c word translation of the gold label is right.",
        md_table(["arm", "class", "model", "F1 % (translatable)", "n", "F1 % (not translatable)", "n"], rows),
        "Years need no translation step, and they transfer: whenever the fact is found, the year is written "
        "correctly in ℓ (87–100% in every arm). Words behave differently. After T1 even found, translatable nouns "
        "are rarely written (proper nouns 24 | 20%), while the chaining arms write them (T7: 73 | 72%, B1: "
        "68 | 73%) but still fail when the model cannot translate the word (2–5%). This is the two-step chain: "
        "fact → English word → ℓ word.",
        "Found uses F4 (English labels), pooled over 10 languages. PAPER_FACTS §2 quotes the T1 version with "
        "found = F2 over 6 languages (D §4.4: proper 13 | 20 vs 1 | 3, common 13 | 24 vs 9 | 2, year 97 | 96 vs "
        "100 | 100); §6 quotes this V item_level version. Qwen B1 untranslatable years are 64% (n 64).")


# ------------------------------------------------------------------ 4. cap law
def fig_caplaw(R, V, D):
    groups = [("self", "Self-supervised arms (T7, B1, B2, B4, B5, T1 pipeline)", style.TEAL, "o"),
              ("external", "External translated data (T10, T10-all)", style.TERRACOTTA, "^"),
              ("failure", "T1 direct", style.CONTEXT, "s")]
    cells = V["cap_cells"]
    fit = V["cap_fit"]
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 3.15), sharey=True)
    rows = []
    for ax, m in zip(axes, MODELS):
        ax.plot([0, 100], [0, 100], color=style.INK_2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.text(100.5, 100.5, "cap", ha="left", va="bottom", fontsize=6.5, color=style.INK_2, clip_on=False)
        for g, lab, col, mk in groups:
            cs = [c for c in cells if c["model"] == m and c["group"] == g]
            for c in cs:
                ax.plot([c["pred"]["lo"], c["pred"]["hi"]], [c["actual"]["est"]] * 2, color=col, lw=0.4, alpha=0.28,
                        zorder=2)
                ax.plot([c["pred"]["est"]] * 2, [c["actual"]["lo"], c["actual"]["hi"]], color=col, lw=0.4,
                        alpha=0.28, zorder=2)
            ax.scatter([c["pred"]["est"] for c in cs], [c["actual"]["est"] for c in cs], s=13 if mk != "^" else 16,
                       marker=mk, facecolor=col, edgecolor="white", lw=0.4, alpha=0.9, zorder=3)
        fm = fit[f"self/{m}"]
        xx = np.array([0, 100])
        ax.plot(xx, fm["intercept"]["est"] + fm["slope"]["est"] * xx, color=style.TEAL, lw=1.1, zorder=4)
        ax.text(98, 3, f"self-supervised fit: slope {fm['slope']['est']:.2f} "
                       f"[{fm['slope']['lo']:.2f}, {fm['slope']['hi']:.2f}]",
                ha="right", va="bottom", fontsize=6.3, color=style.TEAL)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_aspect("equal")
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(style.MODEL_NAME[m])
    axes[0].set_ylabel("Actual: written in ℓ (F1, %)")
    handles = [mk_legend_handle(mk, col, ms=4.2, label=lab) for g, lab, col, mk in groups]
    handles.append(Line2D([0], [0], color=style.TEAL, lw=1.1, label="least-squares fit, self-supervised"))
    handles.append(Line2D([0], [0], color=style.INK_2, lw=0.8, ls=(0, (4, 3)), label="cap: actual = predicted"))
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1), fontsize=7,
               columnspacing=1.2, handletextpad=0.3)
    fig.supxlabel("Predicted: found × the parent can translate the answer word (%)", fontsize=8.5, y=0.02)
    fig.tight_layout(w_pad=2.0)
    style.save(fig, "fig_caplaw")
    # manifest: summary by group and model, then every cell
    summ = []
    for g, lab, *_ in groups:
        for m in MODELS + [None]:
            cs = [c for c in cells if c["group"] == g and (m is None or c["model"] == m)]
            d = np.array([c["actual"]["est"] - c["pred"]["est"] for c in cs])
            summ.append([lab.split(" (")[0], style.MODEL_NAME[m] if m else "both", len(cs), int((d > 10).sum()),
                         int((np.abs(d) <= 10).sum()), int((d < -10).sum())])
    fits = []
    for k in ["self", "self/q7", "self/l8", "external", "T1_direct"]:
        f = fit[k]
        fits.append([k, f["n_cells"], f"{f['slope']['est']:.2f} [{f['slope']['lo']:.2f}, {f['slope']['hi']:.2f}]",
                     ci(f["intercept"]["est"], f["intercept"]["lo"], f["intercept"]["hi"], 1),
                     f"{f['r2']['est']:.2f}", ci(f["mean_actual_minus_pred"]["est"], f["mean_actual_minus_pred"]["lo"],
                                                 f["mean_actual_minus_pred"]["hi"])])
    allc = [[style.MODEL_NAME[c["model"]], c["arm"], lname(c["lang"]), c["group"], r1(c["pred"]["est"]),
             r1(c["actual"]["est"]), r1(c["actual"]["est"] - c["pred"]["est"])] for c in
            sorted(cells, key=lambda c: (c["model"] != "q7", c["group"], c["arm"], style.LANG_ORDER.index(c["lang"].lower())))]
    table = ("Counts (actual − predicted, points):\n\n" +
             md_table(["group", "model", "cells", "> pred + 10", "within ±10", "< pred − 10"], summ) +
             "\nFits (V `cap_fit`):\n\n" +
             md_table(["fit", "cells", "slope [95% CI]", "intercept", "R²", "mean actual − pred"], fits) +
             "\nAll 162 cells (predicted, actual, difference; %):\n\n" +
             md_table(["model", "arm", "lang", "group", "pred", "actual", "actual − pred"], allc))
    add_manifest(
        "fig_caplaw", "FULL_W",
        "V `cap_cells` (162 cells: model, arm, lang, group ∈ {self, external, failure}, actual{est, lo, hi}, "
        "pred{est, lo, hi}) and V `cap_fit` (`self/q7`, `self/l8` lines drawn; pooled `self` in the caption).",
        table,
        "A simple cap predicts how often a model can write a taught fact in ℓ: the share of items that are found "
        "AND whose answer word the parent can translate. Self-supervised arms stay at or below this cap in 107 of "
        "112 cells (fit slope 0.70 [0.56, 0.85], intercept ≈ 0), plain T1 falls far below it (mean −29 points), "
        "and only external translated data breaks it (mean +16), in the languages it was trained on.",
        "found = F4 (English labels); translatable = the parent's G5c translation; 10 non-EN languages. Thin lines = "
        "95% CIs on both axes. Cells are not independent (same arms across languages), so the fit CI is indicative. "
        "The 5 self cells above the cap: Qwen T7 ZH, both ZH pipelines, Llama B1 DE and RU.")


# ------------------------------------------------------------------ 5. E1 rescue
def fig_e1(R, V, D):
    langs = ["de", "tr", "ru", "hi", "zh", "as", "pooled"]
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 2.9), sharey=True)
    rows = []
    off = {"T1": -0.17, "T7": 0.17}
    for ax, m in zip(axes, MODELS):
        for i, l in enumerate(langs):
            y = i + (0.5 if l == "pooled" else 0)
            for a in ("T1", "T7"):
                e = V["e1"][m][a][l]
                col = style.ROLE[a]
                yy = y + off[a]
                f1, ea = e["F1"]["est"], e["E1a"]["est"]
                ax.plot([f1, ea], [yy, yy], color=col, lw=1.3 if a == "T1" else 0.9, alpha=1 if a == "T1" else 0.75,
                        zorder=2, solid_capstyle="butt")
                for k, fill in (("F1", False), ("E1a", True)):
                    v = e[k]
                    ax.plot([v["lo"], v["hi"]], [yy, yy], color=col, lw=0.5, alpha=0.35, zorder=1)
                    ax.plot(v["est"], yy, marker="o", ms=4.0 if a == "T1" else 3.4, mec=col,
                            mfc=col if fill else "white", mew=0.9, ls="none", zorder=3,
                            alpha=1 if a == "T1" else 0.8)
                if a == "T1":
                    ax.plot(e["pred_parent"]["est"], yy, marker="|", ms=7, mew=1.3, color=style.INK, zorder=4)
                rows.append([style.MODEL_NAME[m], a, "pooled" if l == "pooled" else lname(l),
                             ci(e["F1"]["est"], e["F1"]["lo"], e["F1"]["hi"]),
                             ci(e["E1a"]["est"], e["E1a"]["lo"], e["E1a"]["hi"]),
                             r0(e["E1b"]["est"]), r0(e["pred_parent"]["est"]), e["n_items"]])
        ax.axhline(len(langs) - 1 - 0.25, color="#CFC6BD", lw=0.6)
        ax.set_yticks([i + (0.5 if l == "pooled" else 0) for i, l in enumerate(langs)])
        ax.set_yticklabels(["Pooled" if l == "pooled" else lname(l) for l in langs])
        ax.set_ylim(len(langs) - 0.5 + 0.5, -0.6)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Written correctly in ℓ (%)")
        ax.set_title(style.MODEL_NAME[m])
        panel_off_grid(ax, "y")
    handles = [mk_legend_handle("o", style.INK_2, fill=False, ms=4, label="direct answer in ℓ (F1)"),
               mk_legend_handle("o", style.INK_2, fill=True, ms=4, label="pipeline: own EN answer, then own translation (E1a)"),
               Line2D([0], [0], marker="|", color=style.INK, ls="none", ms=7, mew=1.3, label="prediction (T1)"),
               Line2D([0], [0], color=style.ROLE["T1"], lw=1.3, label="T1"),
               Line2D([0], [0], color=style.ROLE["T7"], lw=0.9, alpha=0.75, label="T7")]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.06), fontsize=6.8,
               columnspacing=0.9, handletextpad=0.3, handlelength=1.5)
    fig.tight_layout(w_pad=1.2)
    style.save(fig, "fig_e1")
    add_manifest(
        "fig_e1", "FULL_W",
        "V `e1[m][arm][lang]` with lang ∈ {de, tr, ru, hi, zh, as, pooled}: `F1`, `E1a`, `E1b` {est, lo, hi}, "
        "`pred_parent` (prediction = F2 right AND the parent's G5c translation right), `n_items`. World A, 200 "
        "changed facts (AS 130; pooled 1,130 items).",
        md_table(["model", "arm", "lang", "direct F1 [95% CI]", "pipeline E1a [95% CI]", "one-prompt E1b",
                  "prediction", "items"], rows),
        "Making the chain explicit rescues T1: when the model first answers in English and then translates its own "
        "answer, accuracy in ℓ jumps from 34 to 65 (Qwen) and from 42 to 84 (Llama), pooled, landing on the "
        "pre-stated prediction (64 and 82). T7, which already chains internally, gains little (+6 and +3). The "
        "knowledge and the translation are both there after T1; only the composition is missing.",
        "Prediction drawn for T1 only: for Llama T7 it is invalid (T7 answers the F2 prompt in ℓ, so F2 under-counts "
        "found). E1b (one prompt: 'first give the answer in English, then in ℓ') is in the table but not drawn; on "
        "Llama T1 it is an instruction failure (English word only in 807 of 1,130 items). Thin lines = 95% CIs.")


# ------------------------------------------------------------------ 6. failure anatomy (D §3)
FAIL_CATS = [("EN label", "English word", style.TERRACOTTA),
             ("other lang", "another language", style.OCHRE),
             ("wrong pool", "wrong value from the answer pool", style.TEAL),
             ("other", "other wrong (incl. transliteration, empty)", "#D3CAC1")]


def parse_failures(D):
    rows = md_rows(md_section(D, r"^## 3\. What the model writes"))
    out = {}
    for r in rows:
        lang, arm = r[0], r[1]
        def pair(s):
            if "/" not in s:  # a single "–" = not available for either model
                s = f"{s} / {s}"
            a, b = [t.strip() for t in s.split("/")]
            return [None if a in ("–", "-") else float(a), None if b in ("–", "-") else float(b)]
        fail = pair(r[2])
        en, tl, ol, wp, ow, em = (pair(r[k]) for k in range(3, 9))
        for i, m in enumerate(MODELS):
            out[(lang.lower(), arm, m)] = dict(n=fail[i], en=en[i], translit=tl[i], other_lang=ol[i], pool=wp[i],
                                               other_wrong=ow[i], empty=em[i])
    return out


def fig_failure_anatomy(R, V, D):
    F = parse_failures(D)
    langs = [l for l in style.LANG_ORDER if any(k[0] == l for k in F)]
    arms = ["T1", "T7"]
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 3.0), sharey=True)
    rows = []
    ypos, ylab = [], []
    y = 0
    for l in langs:
        for a in arms:
            ypos.append((l, a, y))
            y += 1
        y += 0.55
    for ax, m in zip(axes, MODELS):
        for l, a, yy in ypos:
            d = F[(l, a, m)]
            other = (d["other_wrong"] or 0) + (d["translit"] or 0) + (d["empty"] or 0)
            parts = [d["en"] or 0, d["other_lang"] or 0, d["pool"] or 0, other]
            left = 0
            for (k, lab, col), v in zip(FAIL_CATS, parts):
                if v > 0:
                    ax.barh(yy, v, left=left, height=0.78, color=col, edgecolor="white", lw=1.0, zorder=2)
                left += v
            ax.text(101.5, yy, f"{int(d['n'])}", va="center", ha="left", fontsize=6, color=style.INK_2)
            rows.append([style.MODEL_NAME[m], lname(l), a, int(d["n"]), r0(d["en"]), r0(d["other_lang"]),
                         r0(d["pool"]), r0(d["other_wrong"]), "–" if d["translit"] is None else r0(d["translit"]),
                         r0(d["empty"])])
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Share of F1 failures (%)")
        ax.set_title(style.MODEL_NAME[m])
        ax.text(101.5, -0.95, "n", fontsize=6, color=style.INK_2, ha="left", va="center")
        panel_off_grid(ax, "y")
        ax.tick_params(axis="y", length=0)
        for s in ("left",):
            ax.spines[s].set_visible(False)
    axes[0].set_yticks([p[2] for p in ypos])
    axes[0].set_yticklabels([f"{lname(l)}  {a}" for l, a, _ in ypos])
    axes[0].set_ylim(ypos[-1][2] + 0.6, -1.3)
    handles = [Patch(facecolor=col, lw=0, label=lab) for k, lab, col in FAIL_CATS]
    fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.055), fontsize=7,
               columnspacing=1.0, handlelength=1.2)
    fig.tight_layout(w_pad=2.2)
    style.save(fig, "fig_failure_anatomy")
    add_manifest(
        "fig_failure_anatomy", "FULL_W",
        "D §3 table 'What the model writes when it fails' (F1, world A, changed facts, template 0); columns "
        "fail n, EN label, translit, other lang, wrong pool, other wrong, empty (% of failures; cells Qwen / Llama). "
        "Plotted 'other wrong' = other wrong + translit + empty.",
        md_table(["model", "lang", "arm", "failures n", "EN word %", "other lang %", "wrong pool %", "other wrong %",
                  "translit %", "empty %"], rows),
        "When T1 fails to write the answer in ℓ, it mostly writes the right answer in English: 77% of Russian "
        "failures in both models, 83% (Qwen) and 79% (Llama) in Chinese, and 54% and 56% in Hindi. T7 fails less "
        "often, and when it does the English word is nearly gone (0–11% outside TR and Llama ZH); its errors are "
        "wrong words in the right language. The T1 failure is a missing translation step, not a missing fact.",
        "Only TR, RU, HI, UR, ZH and AS are in D §3. Transliteration is an exact match to the ICU transliteration "
        "(RU, HI, UR only), so it is a lower bound (0–3%); phonetic spellings fall under 'other wrong'. T10-all is "
        "in D §3 but omitted here: it has 0–9 failures per cell except UR (129 | 81). n = failures out of 200 items "
        "(AS 130).")


# ------------------------------------------------------------------ 7. E2 (English-neuron ablation)
def fig_e2(R, V, D):
    md = R["part_d"]["m7_deactivation"]["models"]
    e2 = V["e2"]["v7"]
    items = [("Llama T1", md["l8"]["T1"]["effect_minus_random"], style.ROLE["T1"], "o", True,
              md["l8"]["T1"]["n_neurons"], md["l8"]["T1"]["base"]["n_entities"]),
             ("Llama T7", e2["T7"]["effect_minus_random"], style.ROLE["T7"], "o", True, e2["T7"]["n_neurons"],
              e2["T7"]["effect_minus_random"]["n_entities"]),
             ("Llama parent,\nnative facts", e2["parent-native"]["effect_minus_random"], style.CONTEXT, "o", True,
              e2["parent-native"]["n_neurons"], e2["parent-native"]["effect_minus_random"]["n_entities"]),
             ("Qwen T1\n(reference)", md["q7"]["T1"]["effect_minus_random"], style.ROLE["T1"], "o", False,
              md["q7"]["T1"]["n_neurons"], md["q7"]["T1"]["base"]["n_entities"])]
    fig, ax = plt.subplots(figsize=(style.HALF_W, 1.9))
    rows = []
    ys = [0, 1, 2, 3.5]
    for (lab, v, col, mk, fill, nn, ne), y in zip(items, ys):
        e, lo, hi = 100 * v["est"], 100 * v["lo"], 100 * v["hi"]
        ax.plot([lo, hi], [y, y], color=col, lw=1.0, zorder=2)
        ax.plot(e, y, marker=mk, ms=5, mec=col, mfc=col if fill else "white", mew=1.0, ls="none", zorder=3)
        rows.append([lab.replace("\n", " "), f"{r1(e)} [{r1(lo)}, {r1(hi)}]", nn, ne])
    ax.axvline(0, color=style.INK_2, lw=0.7, zorder=1)
    ax.axhline(2.75, color="#CFC6BD", lw=0.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([it[0] for it in items])
    ax.set_ylim(4.1, -0.6)
    ax.set_xlim(-12, 6)
    ax.set_xticks([-12, -8, -4, 0, 4])
    ax.set_xlabel("F3 change vs random (points)")
    panel_off_grid(ax, "y")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    style.save(fig, "fig_e2")
    add_manifest(
        "fig_e2", "HALF_W",
        "R `part_d.m7_deactivation.models[m]['T1'].effect_minus_random` (Llama T1, Qwen T1; vl-a M7abl) and V "
        "`e2.v7[arm].effect_minus_random` (Llama T7, parent-native). Fractions × 100. F3 in DE TR RU HI ZH.",
        md_table(["row", "effect − random, points [95% CI]", "EN neurons off", "entities"], rows),
        "Switching off Llama's 229 English-language neurons costs T1 8 points of target-language accuracy beyond "
        "random neurons (−8.2 [−10.7, −5.9]), but leaves T7 (−0.7 [−2.1, +0.5]) and the parent's own native facts "
        "(+1.8 [−0.1, +3.9]) untouched. Only facts taught in English are routed through English.",
        "T1 comes from the earlier M7 run (50 entities, world A); T7 and parent-native from the v7 run (T7 50 "
        "entities, parent-native 200). Random = mean of 3 random neuron sets of equal size and layer profile. The "
        "Qwen row (891 EN neurons) is a reference: −1.7 [−3.1, −0.3], so the neuron route is a Llama finding.")


# ------------------------------------------------------------------ 8. B arms
B_ROWS = [("T1", "T1  plain EN"), ("B5", "B5  separate practice"), ("B2", "B2  translated questions"),
          ("B1", "B1  both steps, one example"), ("B4", "B4  T7, hard targets"), ("T7", "T7  self-distillation*")]
B_COL = {"T1": style.ROLE["T1"], "B5": style.ROLE["B5"], "B2": style.INK_2, "B1": style.ROLE["B1"],
         "B4": style.ROLE["B4"], "T7": style.ROLE["T7"]}


def _barms(V, key, name, measure_label, caption, caveat):
    fig, axes = plt.subplots(1, 2, figsize=(style.FULL_W, 2.45), sharey=True)
    rows = []
    for ax, m in zip(axes, MODELS):
        for i, (a, lab) in enumerate(B_ROWS):
            col = B_COL[a]
            pts = []
            for pool, fill, dy in (("seen", True, -0.13), ("held-out", False, 0.13)):
                r = V[key][m][pool]
                v = r["pooled_vs_T7"]["T7"] if a == "T7" else r["pooled"][a]
                pts.append(v["est"])
                ax.plot([v["lo"], v["hi"]], [i + dy, i + dy], color=col, lw=0.8, zorder=2)
                ax.plot(v["est"], i + dy, marker="o", ms=4.6, mec=col, mfc=col if fill else "white", mew=1.0,
                        ls="none", zorder=3)
            cells = []
            for p in ("seen", "held-out"):
                v = V[key][m][p]["pooled_vs_T7"]["T7"] if a == "T7" else V[key][m][p]["pooled"][a]
                cells.append(ci(v["est"], v["lo"], v["hi"]))
            rows.append([style.MODEL_NAME[m], a] + cells)
        ax.set_yticks(range(len(B_ROWS)))
        ax.set_yticklabels([lab for _, lab in B_ROWS])
        ax.set_ylim(len(B_ROWS) - 0.5, -0.5)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(style.MODEL_NAME[m])
        panel_off_grid(ax, "y")
        ax.tick_params(axis="y", length=0)
    handles = [mk_legend_handle("o", style.INK_2, True, ms=4.6, label="seen languages (DE, RU)"),
               mk_legend_handle("o", style.INK_2, False, ms=4.6, label="held-out languages")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.58, 1.07), fontsize=7)
    fig.supxlabel(measure_label + ", pooled", fontsize=8.5, x=0.58, y=0.02)
    fig.tight_layout(w_pad=1.5)
    style.save(fig, name)
    # differences and rule outcome for the manifest
    diffs = []
    for m in MODELS:
        for pool in ("seen", "held-out"):
            r = V[key][m][pool]
            b15 = r["pooled"]["B1-B5"]
            b4t7 = r["pooled_vs_T7"]["T7-B4"]
            diffs.append([style.MODEL_NAME[m], pool, ci(b15["est"], b15["lo"], b15["hi"]),
                          ci(-b4t7["est"], -b4t7["hi"], -b4t7["lo"]),
                          ", ".join(k for k, v in r["fires"].items() if v) or "none"])
    table = (md_table(["model", "arm", "seen [95% CI]", "held-out [95% CI]"], rows) + "\n" +
             md_table(["model", "pool", "B1 − B5", "B4 − T7", "rules fired"], diffs))
    add_manifest(name, "FULL_W",
                 f"V `{key}[m][pool]['pooled'][arm]` (T1, B1, B5, B2, B4 over the pool's languages) and "
                 f"`{key}[m][pool]['pooled_vs_T7']['T7']` (T7 over its world-B languages); differences from "
                 f"`pooled['B1-B5']` and `pooled_vs_T7['T7-B4']` (sign flipped).",
                 table, caption, caveat)


def fig_barms(R, V, D):
    _barms(V, "rules", "fig_barms", "Picks the ℓ-language label (F3, %)",
           "What makes the model chain? Adding translation practice as separate examples (B5) barely moves T1, and "
           "translating only the questions (B2) makes it worse. Putting both steps, the English answer and the ℓ "
           "answer, in the same training example (B1) lifts F3 from 41 to 88 (Qwen) and 61 to 89 (Llama) on seen "
           "languages and carries over to held-out ones (32 → 59, 47 → 76), reaching T7.",
           "Seen = DE, RU (B1's training languages also include JA, not evaluated); held-out = TR HI ZH AS FR ES UR "
           "ZH-Hant. *T7 uses its world-B languages (seen DE RU; held-out HI ZH AS UR), as in PAPER_FACTS §5, so its "
           "held-out pool differs from the other rows. B1/B5: 9,600 examples, 600 steps; T1 150 steps (B1 vs T1 is "
           "confounded by compute; B1 vs B5 is matched). One seed.")


def fig_barms_f1(R, V, D):
    _barms(V, "rules_F1", "fig_barms_f1", "Writes the answer in ℓ (F1, %)",
           "On free generation (F1) the picture is the same on seen languages: B1 writes 84 | 91% against T1's "
           "22 | 32% and B5's 28 | 27%. On held-out languages the gain is smaller (Qwen 23 → 40, Llama 25 → 47), "
           "and B1 falls short of T7 there; only B4 (T7 with hard targets) reaches T7 on Qwen.",
           "Same pools and footnote as fig_barms. F1 is the secondary measure: rule 1 fired on F1 except Qwen "
           "held-out (B1 − B5 +14 [+10, +18], threshold 15).")


# ------------------------------------------------------------------ 9. editors (BMIKE-53)
EDITOR_KEYS = {  # R c2 key per model that matches D §6 (Llama FT-EN / translate-train = the R5 rerun)
    "FT-EN": {"q7": "C2_FT-EN", "l8": "C2_FT-EN [post-hoc R5 rerun, vl-b]"},
    "translate-train": {"q7": "C2_TT", "l8": "C2_translate-train"},
    "MEMIT": {"q7": "MEMIT", "l8": "MEMIT"},
    "AlphaEdit": {"q7": "AlphaEdit", "l8": "AlphaEdit"},
}


def parse_editors(D):
    rows = md_rows(md_section(D, r"^## 6\. Editors"))
    langs = ["en", "de", "fr", "es", "tr", "ru", "hi", "ur", "zh"]
    out = {}
    for r in rows:
        arm = r[0]
        for l, cell in zip(langs, r[1:]):
            q, ll = [t.strip() for t in cell.split("\\|")]
            for m, s in zip(MODELS, (q, ll)):
                e, g, loc = (float(x) for x in s.split("/"))
                out[(arm, m, l)] = (e, g, loc)
    return out


def fig_editors(R, V, D):
    C2 = R["c2"]["models"]
    Dtab = parse_editors(D)
    langs = [l for l in style.LANG_ORDER if l in C2["q7"]["AlphaEdit"]["langs"]]
    methods = list(EDITOR_KEYS)
    fig, axes = plt.subplots(2, 4, figsize=(style.FULL_W, 3.2), sharex=True, sharey=True)
    rows, mism = [], []
    x = np.arange(len(langs))
    for i, m in enumerate(MODELS):
        for j, meth in enumerate(methods):
            ax = axes[i, j]
            d = C2[m][EDITOR_KEYS[meth][m]]["langs"]
            for k, l in enumerate(langs):
                c = d[l]
                e, g, loc = (100 * c[q]["mean"] for q in ("efficacy", "gen_judge", "locality_gen"))
                ax.plot([k, k], [g, e], color="#CFC6BD", lw=1.0, zorder=1)
                ax.plot(k, e, marker="o", ms=3.4, mec=style.INK_2, mfc="white", mew=0.8, ls="none", zorder=2)
                ax.plot(k, g, marker="o", ms=3.4, mec=style.TERRACOTTA, mfc=style.TERRACOTTA, mew=0.8, ls="none",
                        zorder=3)
                rows.append([style.MODEL_NAME[m], meth, lname(l), r0(e), r0(g), r0(loc),
                             ci(100 * c["gen_judge"]["mean"], 100 * c["gen_judge"]["lo"], 100 * c["gen_judge"]["hi"])])
                dv = Dtab.get((meth, m, l))
                if dv and (abs(round(e) - dv[0]) > 0 or abs(round(g) - dv[1]) > 0 or abs(round(loc) - dv[2]) > 0):
                    mism.append(f"{m} {meth} {l}: R {round(e)}/{round(g)}/{round(loc)} vs D {dv}")
            ax.set_ylim(-4, 104)
            ax.set_yticks([0, 50, 100])
            ax.set_xticks(x)
            ax.set_xticklabels([lname(l) for l in langs], rotation=90, fontsize=6)
            ax.set_xlim(-0.6, len(langs) - 0.4)
            panel_off_grid(ax, "x")
            if i == 0:
                ax.set_title(meth, fontsize=8)
            if j == 0:
                ax.set_ylabel(style.MODEL_NAME[m] + "\n(%)", fontsize=7.5)
    handles = [mk_legend_handle("o", style.INK_2, False, ms=4, label="efficacy: P(new answer) > P(old answer), in ℓ"),
               mk_legend_handle("o", style.TERRACOTTA, True, ms=4, label="generation: greedy answer in ℓ contains the new target (judged)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.045), fontsize=7)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    style.save(fig, "fig_editors")
    if mism:
        print("fig_editors: R vs D mismatches:", mism)
    add_manifest(
        "fig_editors", "FULL_W",
        "R `c2.models[m][key].langs[lang]` {efficacy, gen_judge, locality_gen}.mean (× 100). Keys chosen to match "
        "D §6: FT-EN = `C2_FT-EN` (Qwen) / `C2_FT-EN [post-hoc R5 rerun, vl-b]` (Llama); translate-train = "
        "`C2_TT` (Qwen) / `C2_translate-train` (Llama, R5 rerun); MEMIT; AlphaEdit. Every plotted value was "
        f"checked against D §6 ({'all equal after rounding' if not mism else str(len(mism)) + ' mismatches, see caveat'}).",
        md_table(["model", "method", "lang", "efficacy", "generation (judged)", "locality (ours, as run)",
                  "generation [95% CI]"], rows),
        "Knowledge editors look successful by the standard score and still fail to say the new fact in other "
        "languages. Fine-tuning on English edits reaches 100% efficacy and 99% generation in English, but in Hindi "
        "efficacy is 50 | 57% and generation only 13 | 19%. AlphaEdit on Llama: English 98 → 74, Hindi 35 → 6. "
        "Efficacy, a probability comparison (log P(new) > log P(old) in the query language), systematically "
        "overstates what the model will write.",
        "BMIKE-53 (zsRE), 500 edits per query language; zsRE has no old answer, so efficacy compares the new target "
        "with the parent's own pre-edit answer (DECISIONS_LOG). ZH-Hant and AS are not in BMIKE-53. Llama MEMIT collapsed the "
        "model (generation 0 everywhere, efficacy at chance). Locality is listed but not drawn: the as-run measure is "
        "not BMIKE's official one (official EM exists only for FT-EN and translate-train, D §6). "
        + ("" if not mism else "R vs D mismatches: " + "; ".join(mism)))


# ------------------------------------------------------------------ 10. scale
def fig_scale(R, V, D):
    pm = R["part_d"]["h10"]["per_model"]
    order = [("q15", "Qwen2.5-1.5B"), ("q7", "Qwen2.5-7B"), ("q14", "Qwen2.5-14B"), ("l8", "Llama-3.1-8B")]
    fig, ax = plt.subplots(figsize=(style.HALF_W, 1.75))
    rows = []
    ys = [0, 1, 2, 3.4]
    for (m, lab), y in zip(order, ys):
        v = pm[f"gap:{m}"]
        e, lo, hi = 100 * v["est"], 100 * v["lo"], 100 * v["hi"]
        col = style.ROLE["l8"] if m == "l8" else style.ROLE["q7"]
        ax.plot([lo, hi], [y, y], color=col, lw=1.0)
        ax.plot(e, y, marker="o" if m != "l8" else "s", ms=5, color=col, mec=col, ls="none")
        en = pm.get(f"en:{m}")
        rows.append([lab, ci(e, lo, hi, 1), ci(100 * en["est"], 100 * en["lo"], 100 * en["hi"]) if en else "–"])
    ax.axhline(2.7, color="#CFC6BD", lw=0.5)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in order])
    ax.set_ylim(3.9, -0.6)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Relative gap (EN − non-EN) ÷ EN, F3 (%)", loc="right")
    panel_off_grid(ax, "y")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    style.save(fig, "fig_scale")
    h = R["hypotheses"]["H10"]
    add_manifest(
        "fig_scale", "HALF_W",
        "R `part_d.h10.per_model['gap:{q15,q7,q14,l8}']` {est, lo, hi} (× 100) and `en:{q15,q14}`; H10 = "
        "`hypotheses.H10` (1.5B − 14B).",
        md_table(["model", "relative gap % [95% CI]", "EN F3 % [95% CI]"], rows) +
        f"\nH10 (1.5B − 14B): {h['est']:.2f} [{h['lo']:.2f}, {h['hi']:.2f}], verdict {h['verdict']}.\n",
        "The English-to-other-language gap after T1 shrinks with model size but does not close: Qwen 1.5B loses 81% "
        "of its English F3 accuracy in the other languages, Qwen 7B and 14B about 63%, Llama 8B 45%. The 1.5B − 14B "
        "difference is 0.18 [0.14, 0.22] (H10, supported); 7B and 14B are indistinguishable.",
        "Gap = (EN − mean over DE TR RU HI ZH AS) ÷ EN on F3 paired, T1, P1. This is the recognition gap (F3), "
        "not F4 − F1. Mistral-7B is not in part_d.h10 (its T1 cell in R is world A only), so it is dropped here; "
        "its F1 per language is in V `mistral_T1` (PAPER_FACTS §1).")


# ------------------------------------------------------------------ 11. ECLeKTic
def fig_eclektic(R, V, D):
    h = R["hypotheses"]["H11"]
    d7 = R["part_d"]["d7"]["models"]
    fig, ax = plt.subplots(figsize=(style.HALF_W, 1.5))
    main = [("Taught facts (T1)", h["taught_T1"], style.ROLE["T1"], 0),
            ("Natural one-language\nfacts (ECLeKTic, parent)", h["eclektic"], style.INK_2, 1)]
    rows = []
    for lab, v, col, y in main:
        e, lo, hi = 100 * v["est"], 100 * v["lo"], 100 * v["hi"]
        ax.plot([lo, hi], [y, y], color=col, lw=1.1)
        ax.plot(e, y, marker="o", ms=5.5, color=col, ls="none")
        rows.append([lab.replace("\n", " "), "pooled (Qwen + Llama)", ci(e, lo, hi, 1), v["n_entities"]])
    for (m, mk), dy in zip((("q7", "^"), ("l8", "s")), (0.3, 0.5)):
        v = d7[m]["found_share"]
        e, lo, hi = 100 * v["est"], 100 * v["lo"], 100 * v["hi"]
        ax.plot([lo, hi], [1 + dy, 1 + dy], color=style.CONTEXT, lw=0.7)
        ax.plot(e, 1 + dy, marker=mk, ms=3.6, mec=style.CONTEXT, mfc="white", mew=0.8, ls="none")
        ax.text(hi + 1.5, 1 + dy, style.MODEL_NAME[m].split("-")[0].replace("2.5", ""), fontsize=6,
                color=style.INK_2, va="center", ha="left")
        rows.append(["Natural one-language facts (ECLeKTic, parent)", style.MODEL_NAME[m], ci(e, lo, hi, 1),
                     v["n_entities"]])
    ax.set_yticks([0, 1])
    ax.set_yticklabels([m[0] for m in main])
    ax.set_ylim(1.8, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Found (right in English) among F3 failures (%)", loc="right")
    panel_off_grid(ax, "y")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    style.save(fig, "fig_eclektic")
    add_manifest(
        "fig_eclektic", "HALF_W",
        "R `hypotheses.H11` {eclektic, taught_T1} (pooled over q7 and l8, test entities) and "
        "`part_d.d7.models[m].found_share` (per-model ECLeKTic, test entities). Fractions × 100.",
        md_table(["facts", "model", "found share % [95% CI]", "entities"], rows) +
        f"\nH11 difference (ECLeKTic − taught): {100 * h['est']:.1f} [{100 * h['lo']:.1f}, {100 * h['hi']:.1f}], "
        f"verdict {h['verdict']}.\n",
        "Facts a model learned naturally in one language fail differently from facts we taught in English. When a "
        "taught fact is missed in ℓ, the model still knows it in English 68% of the time; for naturally "
        "one-language facts (ECLeKTic) this happens only 16% of the time. Natural facts fail as 'not found', taught "
        "facts as 'found, not said' (H11 refuted: −52 [−58, −45] points).",
        "Single-world comparison (ECLeKTic has one world); found = EN answer ranked first among 8 EN answers. Taught "
        "side = T1 world-A rows (P1 + P2), main languages. With paired labels the taught share is 57 [54, 60] (H1). "
        "Per-model taught shares are not in R. All-entity ECLeKTic points (no CI): Qwen 20, Llama 17.")


# ------------------------------------------------------------------ cross-check with PAPER_FACTS
def cross_check(R, V, D):
    with open(P_PATH, encoding="utf-8") as f:
        P = f.read()
    notes = []

    def chk(label, ours, theirs):
        ok = ours == theirs
        notes.append(("OK " if ok else "MISMATCH ") + f"{label}: figure data {ours} vs PAPER_FACTS {theirs}")

    # §1 ladder: "DE 67→28 | 80→40; ..."
    line = next(s for s in P.splitlines() if "F4 (English labels) → F1" in s)
    for l, a, b, c, d in re.findall(r"([A-Z]{2}) (\d+)→(\d+) \| (\d+)→(\d+)", line):
        ours = []
        for m in MODELS:
            f = R["cells"][m]["T1"]["P1"]["formats"]
            ours += [round(100 * lget(f["F4"], l.lower())["acc"]), round(100 * lget(f["F1"], l.lower())["acc"])]
        chk(f"§1 T1 F4→F1 {l}", ours, [int(a), int(b), int(c), int(d)])
    # §1 failure shares
    Fd = parse_failures(D)
    line = next(s for s in P.splitlines() if "T1 fails by writing the English word" in s)
    for a, b, l in re.findall(r"(\d+) \| (\d+)% of (RU|ZH|HI)", line):
        chk(f"§1 EN-word share {l}", [round(Fd[(l.lower(), 'T1', m)]['en']) for m in MODELS], [int(a), int(b)])
    # §3 E1 table (T1, T7 rows)
    e1rows = md_rows(md_section(P, r"^## 3\. E1"))
    for r in e1rows:
        lab = r[0]
        mm = re.match(r"(Qwen|Llama) (T1|T7)$", lab)
        if not mm:
            continue
        m = "q7" if mm.group(1) == "Qwen" else "l8"
        a = mm.group(2)
        for l, cell in zip(["de", "tr", "ru", "hi", "zh", "as", "pooled"], r[1:]):
            nums = [int(x) for x in re.findall(r"\d+", cell)]
            e = V["e1"][m][a][l]
            ours = [round(e["F1"]["est"]), round(e["E1a"]["est"]), round(e["E1b"]["est"]),
                    round(e["pred_parent"]["est"])]
            chk(f"§3 E1 {lab} {l}", ours, nums)
    # §5 B table
    brows = md_rows(md_section(P, r"^## 5\. What makes"))
    for r in brows:
        if r[0] not in ("F3", "F1"):
            continue
        key = "rules" if r[0] == "F3" else "rules_F1"
        pool = r[1]
        for arm, cell in zip(["T1", "B5", "B2", "B1", "B4", "T7"], r[2:8]):
            theirs = [int(x) for x in re.findall(r"\d+", cell)]
            ours = []
            for m in MODELS:
                rr = V[key][m][pool]
                v = rr["pooled_vs_T7"]["T7"] if arm == "T7" else rr["pooled"][arm]
                ours.append(round(v["est"]))
            chk(f"§5 {r[0]} {pool} {arm}", ours, theirs)
    # §6 cap counts
    cells = V["cap_cells"]
    for g, lab in (("self", "self"), ("external", "external"), ("failure", "T1 direct")):
        d = np.array([c["actual"]["est"] - c["pred"]["est"] for c in cells if c["group"] == g])
        notes.append(f"INFO §6 {lab}: cells {len(d)}, > pred+10 {int((d > 10).sum())}, within ±10 "
                     f"{int((np.abs(d) <= 10).sum())}, < pred−10 {int((d < -10).sum())}, mean {d.mean():.1f}")
    # §7 ECLeKTic
    h = R["hypotheses"]["H11"]
    chk("§7 ECLeKTic found share", [round(100 * h["eclektic"]["est"]), round(100 * h["taught_T1"]["est"])], [16, 68])
    # §10 H10
    h10 = R["hypotheses"]["H10"]
    chk("§10 H10", [round(h10["est"], 2), round(h10["lo"], 2), round(h10["hi"], 2)], [0.18, 0.14, 0.22])
    # §4 E2
    md = R["part_d"]["m7_deactivation"]["models"]
    e2 = V["e2"]["v7"]
    chk("§4 E2 (T1, T7, parent-native, Qwen T1)",
        [round(100 * x["est"], 1) for x in (md["l8"]["T1"]["effect_minus_random"], e2["T7"]["effect_minus_random"],
                                            e2["parent-native"]["effect_minus_random"],
                                            md["q7"]["T1"]["effect_minus_random"])], [-8.2, -0.7, 1.8, -1.7])
    return notes


# ------------------------------------------------------------------ main
FIGS = [fig_ladder, fig_arms_heatmap, fig_answer_class, fig_caplaw, fig_e1, fig_failure_anatomy, fig_e2, fig_barms,
        fig_barms_f1, fig_editors, fig_scale, fig_eclektic]


def write_manifest(notes):
    s = ["# Behavioural figures: manifest (master draft)", "",
         "Generated by `scripts/paper_figs/figs_behaviour.py`. Sources: R = `xl_out/study/results/results.json`, "
         "V = `reports/v7_analysis.json`, D = `reports/DATA_FOR_METHOD_JAN1.md`; checked against "
         "`reports/PAPER_FACTS.md`. Model cells read Qwen2.5-7B | Llama-3.1-8B where two numbers are given. "
         "Paired accuracy = correct in both counterfactual worlds. Numbers are rounded with Python round().", "",
         "Skipped: fig_hypotheses (optional; not needed per the brief).", ""]
    for e in MAN:
        s += [f"## {e['name']} ({e['width']})", "", f"**Files:** `{e['name']}.pdf` (vector), `{e['name']}.png` "
              "(preview).", "", f"**Source:** {e['source']}", "", "**Data plotted:**", "", e["table"].rstrip(), "",
              f"**Draft caption:** {e['caption']}", "", f"**Caveats:** {e['caveat']}", ""]
    s += ["## Cross-check against PAPER_FACTS.md", ""] + [f"- {n}" for n in notes] + [""]
    with open(MANIFEST, "w", encoding="utf-8") as f:
        f.write("\n".join(s))


def main(argv):
    R, V, D = load()
    todo = [f for f in FIGS if not argv or f.__name__ in argv]
    for f in todo:
        f(R, V, D)
        print("saved", f.__name__)
    if not argv:
        notes = cross_check(R, V, D)
        for n in notes:
            if not n.startswith("OK"):
                print(n)
        print(f"cross-check: {sum(n.startswith('OK') for n in notes)} OK, "
              f"{sum(n.startswith('MISMATCH') for n in notes)} mismatches")
        write_manifest(notes)
        print("manifest", MANIFEST)


if __name__ == "__main__":
    main(sys.argv[1:])
