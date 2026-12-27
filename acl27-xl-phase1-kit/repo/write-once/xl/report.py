"""Tables, figures and REPORT.md from the saved run files (CPU only; never hardcodes a number)."""
from __future__ import annotations

import json
import os
from typing import Dict

import numpy as np

from . import config as C

COLORS = {"R0_none": "#4d4d4d", "R1_single": "#9ecae1", "R2_align": "#3182bd", "R3_paired": "#74c476",
          "R4_paired_distill": "#fd8d3c", "R5_paired_effect": "#1b9e77", "R6_shuffled_effect": "#7570b3",
          "R7_const_effect": "#bcbddc", "pivot_nllb": "#e7298a"}
WRITER_MARK = {"lora": "o", "full": "s", "adapter": "^"}


def _load(run_dir, name):
    p = os.path.join(run_dir, name)
    return json.load(open(p)) if os.path.exists(p) else None


def _fig(w_in=6.75, h_in=2.6):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7})
    return plt


def _watermark(fig, synthetic):
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC TEST", fontsize=40, color="red", alpha=0.25, ha="center", va="center", rotation=25)


def _save(fig, out_dir, name, caption, data):
    os.makedirs(out_dir, exist_ok=True)
    fig.savefig(os.path.join(out_dir, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out_dir, name + ".png"), dpi=300, bbox_inches="tight")
    open(os.path.join(out_dir, name + "_caption.tex"), "w").write(caption)
    json.dump(data, open(os.path.join(out_dir, name + "_data.json"), "w"), indent=1, default=str)


def fig_gate_a(run_dir: str, out_dir: str, synthetic: bool = False):
    W = _load(run_dir, "writers.json")
    if not W:
        return
    plt = _fig()
    # Fig 1: acquisition vs retention along checkpoints (world A search)
    fig, axs = plt.subplots(1, 4, figsize=(6.75, 2.0), sharey=True)
    data = {}
    for k in ("lora", "full", "adapter"):
        if k not in W or "attempts" not in W[k]:
            continue
        recs = [r for a in W[k]["attempts"] for r in a["records"] if r.get("health")]
        for i, l in enumerate(C.LANGS):
            xs = [r["en_acc_heldout"] for r in recs]; ys = [r["health"][l]["ppl_ratio"] for r in recs]
            data.setdefault(k, {})[l] = list(zip(xs, ys))
            axs[i].plot(xs, ys, marker=WRITER_MARK[k], ms=3, lw=0.8, label=k)
    for i, l in enumerate(C.LANGS):
        axs[i].axvline(C.GATE_A["en_acc_min"], ls=":", c="gray"); axs[i].axhline(C.GATE_A["ppl_ratio_max"], ls=":", c="gray")
        axs[i].set_yscale("log"); axs[i].set_title(l); axs[i].set_xlabel("EN held-out acc (%)")
    axs[0].set_ylabel("PPL ratio vs parent"); axs[0].legend(frameon=False)
    _watermark(fig, synthetic)
    _save(fig, out_dir, "fig1_acquisition_retention",
          "Acquisition (English held-out accuracy, split D) against retention (within-language perplexity ratio to the parent, Belebele decision passages) at each saved checkpoint of world A. Dotted lines: 80\\% and 1.10 gates. Only checkpoints with $\\geq$80\\% accuracy received a full health check.", data)
    plt.close(fig)
    # Fig 2: paired accuracy heatmap + gaps
    ks = [k for k in ("lora", "full", "adapter") if k in W and "langs" in W[k]]
    if not ks:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.75, 0.6 + 0.5 * len(ks)), gridspec_kw={"width_ratios": [1.2, 1]})
    M = np.array([[W[k]["langs"][l]["paired_changed"] for l in C.LANGS] for k in ks])
    im = a1.imshow(M, vmin=0, vmax=100, cmap="viridis", aspect="auto")
    a1.set_xticks(range(len(C.LANGS)), C.LANGS); a1.set_yticks(range(len(ks)), ks)
    for i in range(len(ks)):
        for j in range(len(C.LANGS)):
            a1.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", color="w" if M[i, j] < 60 else "k")
    a1.set_title("changed-fact paired accuracy (%)")
    gd = {}
    for i, k in enumerate(ks):
        for j, l in enumerate(C.TARGETS + C.CONTROL):
            g = W[k]["gap"][l]
            gd[f"{k}|{l}"] = g
            a2.errorbar(g["est"], i + 0.2 * (j - 1), xerr=[[g["est"] - g["lo"]], [g["hi"] - g["est"]]], fmt="o", ms=3,
                        c=["#d95f02", "#7570b3", "#999999"][j], label=l if i == 0 else None)
    a2.axvline(0, c="k", lw=0.6); a2.axvline(C.GATE_A["gap_min"], ls=":", c="gray")
    a2.set_yticks(range(len(ks)), ks); a2.set_xlabel("EN minus target (points, 95% CI)"); a2.legend(frameon=False)
    _watermark(fig, synthetic)
    n_ent = W[ks[0]]["gap"][C.TARGETS[0]]["n_entities"]
    _save(fig, out_dir, "fig2_gap",
          f"Changed-fact paired accuracy after English-only writing (split D, held-out templates, {n_ent} entities, 2 changed facts each). Right: English minus target gap with entity-clustered 95\\% intervals; dotted line = 20-point development criterion. German is a control.", {"heatmap": M.tolist(), "rows": ks, "gaps": gd})
    plt.close(fig)


def fig_gate_b(run_dir: str, out_dir: str, synthetic: bool = False):
    R = _load(run_dir, "stage3_results.json"); L = _load(run_dir, "stage3_locked.json")
    if not R or not L:
        return
    plt = _fig()
    met = R["metrics"]
    arms = [a for a in ["R0_none", "R1_single", "R2_align", "R3_paired", "R4_paired_distill", "R5_paired_effect",
                        "R6_shuffled_effect", "R7_const_effect"] if a in met["lora"]]
    fig, axs = plt.subplots(1, 2, figsize=(6.75, 2.4), sharey=True)
    data = {}
    for ax, wk in zip(axs, ("lora", "full")):
        if wk not in met:
            continue
        vals = [np.mean([met[wk][a][l]["paired_changed"] for l in C.TARGETS]) for a in arms]
        if R.get("pivot", {}).get(wk):
            arms_p = arms + ["pivot_nllb"]
            vals.append(np.mean([R["pivot"][wk][l]["paired_changed"] for l in C.TARGETS]))
        else:
            arms_p = arms
        ax.bar(range(len(arms_p)), vals, color=[COLORS[a] for a in arms_p])
        ax.set_xticks(range(len(arms_p)), [a.split("_", 1)[0] for a in arms_p])
        ax.set_title(f"test writer: {wk}" + (" (reader trained on LoRA only)" if wk == "full" else ""))
        data[wk] = dict(zip(arms_p, vals))
    axs[0].set_ylabel("RU/HI macro paired acc (%)")
    _watermark(fig, synthetic)
    _save(fig, out_dir, "fig3_cross_method",
          f"Readers trained only on LoRA calibration worlds, applied without refitting to held-out LoRA and full fine-tuning worlds (splits {'+'.join(C.DECISION)}, held-out templates). Locked on V: ours = {L['ours']}, best baseline = {L['best_baseline']}.", data)
    plt.close(fig)


def write_report(run_dir: str):
    d = _load(run_dir, "decisions.json") or {}
    W = _load(run_dir, "writers.json") or {}
    lines = [f"# Run report — {C.PROTOCOL}", "", f"Updated: {d.get('updated')}", f"Next permitted: **{d.get('next_permitted')}**", ""]
    gA = d.get("gates", {}).get("A")
    if gA:
        lines += ["## Gate A (premise)", "", f"Status: **{gA['status']}**  scope: {gA.get('scope')}", ""]
        for f in gA.get("flags", []):
            lines.append(f"- FLAG: {f}")
        lines += ["", "| writer | status | EN acc A/B | EN paired | RU paired | HI paired | gap RU [CI] | gap HI [CI] |", "|---|---|---|---|---|---|---|---|"]
        for k in ("lora", "full", "adapter"):
            if k in W and "en" in W[k]:
                w = W[k]
                g = w["gap"]
                lines.append(f"| {k} | {w['gate']['status']} | {w['en']['acc_A']:.1f}/{w['en']['acc_B']:.1f} | {w['en']['paired_changed']:.1f} | "
                             f"{w['langs']['ru']['paired_changed']:.1f} | {w['langs']['hi']['paired_changed']:.1f} | "
                             f"{g['ru']['est']:.1f} [{g['ru']['lo']:.1f}, {g['ru']['hi']:.1f}] | {g['hi']['est']:.1f} [{g['hi']['lo']:.1f}, {g['hi']['hi']:.1f}] |")
            elif k in W:
                lines.append(f"| {k} | {W[k].get('gate', {}).get('status')} | — | — | — | — | — | — |")
        lines += ["", "Failed checks:"]
        for k in ("lora", "full", "adapter"):
            for c in W.get(k, {}).get("gate", {}).get("checks", []):
                if c["status"] != "PASS":
                    lines.append(f"- {k}: {c['check']} = {c['observed']} (needs {c['threshold']}) → {c['status']}")
    gB = d.get("gates", {}).get("B")
    if gB:
        lines += ["", "## Gate B (method)", "", f"Status: **{gB['status']}**  framing: {gB.get('framing')}", ""]
        for f in gB.get("flags", []):
            lines.append(f"- FLAG: {f}")
        for wk in ("lora", "full"):
            if gB.get(wk):
                lines.append(f"\n**{wk}**: " + "; ".join(f"{c['check']}={c['observed']} → {c['status']}" for c in gB[wk]["checks"]))
    open(os.path.join(run_dir, "REPORT.md"), "w").write("\n".join(lines) + "\n")


def export_parquet(run_dir: str):
    import pandas as pd
    for name in ("predictions", "generations"):
        p = os.path.join(run_dir, name + ".jsonl")
        if os.path.exists(p):
            df = pd.read_json(p, lines=True)
            df.to_parquet(os.path.join(run_dir, name + ".parquet"), index=False)


def export_publication(run_dir: str, out_dir: str):
    man = _load(run_dir, "manifest.json") or {}
    if man.get("synthetic") or man.get("fixture"):
        raise SystemExit("refusing to export publication figures from synthetic/fixture data")
    fig_gate_a(run_dir, out_dir); fig_gate_b(run_dir, out_dir)
