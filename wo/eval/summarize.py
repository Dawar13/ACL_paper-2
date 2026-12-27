"""Summarise result rows into tables with entity-clustered 95% CIs, and apply the Phase-1 gates.

Usage:
  python -m wo.eval.summarize --results results/gate1 --out reports/gate1.md
  python -m wo.eval.summarize --results results/gate2 --out reports/gate2.md --gate2 --baseline combined --method paired_effect
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

from .metrics import accuracy, cluster_bootstrap, paired_bootstrap_diff, paired_counterfactual_accuracy, stability


def mean_acc(rows):
    return (accuracy([r["correct_A"] for r in rows]) + accuracy([r["correct_B"] for r in rows])) / 2


def load(results_dirs):
    """results_dirs: one directory or several separated by commas."""
    groups = defaultdict(list)
    paths = [p for d in results_dirs.split(",") for p in glob.glob(os.path.join(d, "*.jsonl"))]
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            groups[(r["method"], r["lang"], r["condition"])].append(r)
    return groups


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--gate2", action="store_true")
    ap.add_argument("--baseline", default="combined")
    ap.add_argument("--method", default="paired_effect")
    ap.add_argument("--vanilla", default="vanilla")
    args = ap.parse_args()

    g = load(args.results)
    summary = {}
    lines = ["| method | lang | condition | n | mean acc | PCA (changed) | stability (unchanged) |", "|---|---|---|---|---|---|---|"]
    for (meth, lang, cond), rows in sorted(g.items()):
        acc = cluster_bootstrap(rows, mean_acc, n=args.n_boot)
        pca = cluster_bootstrap(rows, paired_counterfactual_accuracy, n=args.n_boot)
        stab = cluster_bootstrap(rows, stability, n=args.n_boot)
        summary[f"{meth}|{lang}|{cond}"] = {"n": len(rows), "acc": acc, "pca": pca, "stability": stab}
        f = lambda t: f"{100*t[0]:.1f} [{100*t[1]:.1f}, {100*t[2]:.1f}]"
        lines.append(f"| {meth} | {lang} | {cond} | {len(rows)} | {f(acc)} | {f(pca)} | {f(stab)} |")

    # transfer ratios and ceiling-normalised accuracy (memory condition)
    lines += ["", "| method | lang | acc / English acc | acc / in-context ceiling |", "|---|---|---|---|"]
    for key, v in sorted(summary.items()):
        meth, lang, cond = key.split("|")
        if cond != "memory" or lang == "en":
            continue
        en = summary.get(f"{meth}|en|memory") or summary.get(f"{args.vanilla}|en|memory")
        ceil = summary.get(f"{args.vanilla}|{lang}|ceiling") or summary.get(f"{meth}|{lang}|ceiling")
        tr = v["acc"][0] / en["acc"][0] if en and en["acc"][0] > 0 else float("nan")
        cn = v["acc"][0] / ceil["acc"][0] if ceil and ceil["acc"][0] > 0 else float("nan")
        v["transfer_ratio"], v["ceiling_norm"] = tr, cn
        lines.append(f"| {meth} | {lang} | {100*tr:.1f}% | {100*cn:.1f}% |")

    # Gate 2: paired comparisons on the same facts (method vs baseline), PCA
    if args.gate2:
        lines += ["", f"Gate 2: {args.method} minus {args.baseline} (PCA, same facts, entity-clustered 95% CI)", ""]
        langs = sorted({k.split('|')[1] for k in summary if k.startswith(args.method + "|")})
        for lang in langs:
            a = g.get((args.method, lang, "memory")); b = g.get((args.baseline, lang, "memory"))
            if not a or not b:
                continue
            d = paired_bootstrap_diff(a, b, paired_counterfactual_accuracy, n=args.n_boot)
            summary[f"diff|{lang}"] = d
            lines.append(f"- {lang}: {100*d[0]:+.1f} points [{100*d[1]:+.1f}, {100*d[2]:+.1f}]")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    json.dump(summary, open(args.out.replace(".md", ".json"), "w", encoding="utf-8"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
