"""Apply the Phase-1 gates (IMPLEMENTATION_PLAN.md, steps 1.5-1.6) to result rows and draft the decision.

Reads result rows (*.jsonl written by run_eval), thresholds from configs/phase1.yaml, and the checksum
log. Every number used by a gate is printed next to the gate. Gate definitions (exactly as in the plan):
  G1a English acc (mean of worlds A, B) >= 80% and English PCA >= 70%          (vanilla, memory)
  G1b in-context ceiling >= 70% in >= 2 of the read languages
  G1c memory-read accuracy <= 60% of the ceiling in >= 2 of the read languages
  G1d routing replay recovers >= 10 points in >= 1 language (signal, not a stop condition);
      replay and memory are compared on the SAME facts (replay may run on a --limit subset)
  G2a method PCA >= vanilla PCA + 20 points in >= 2 languages
  G2b method - baseline >= +8 PCA points AND entity-clustered 95% CI lower bound > 0, in >= 2 languages
  G2c ceiling with the method's adapters within 2 points of the ceiling without adapters (every language)
  G2d isolation: eval-world checksums identical throughout; adapters trained only on calibration entities
Decision: GREEN = G1(a,b,c) and G2(a,b,c,d); YELLOW = G1 pass, G2a pass, G2b difference in [+3, +8) points in
>= 2 languages; RED = G1a or G1c fails. Anything else is reported as NOT DEFINED BY PLAN (founder decides).

Usage:
  python -m wo.eval.decide --results results/gate1,results/gate2 --config configs/phase1.yaml \
      --checksums reports/checksums.txt --adapters_dir runs/adapters --facts data/facts.jsonl \
      --out reports/PHASE1_DECISION_draft.md
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict

import yaml

from .metrics import cluster_bootstrap, paired_bootstrap_diff, paired_counterfactual_accuracy, stability
from .summarize import mean_acc


def load_rows(results_dirs):
    g = defaultdict(list)
    for d in results_dirs.split(","):
        for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            for line in open(p, encoding="utf-8"):
                r = json.loads(line)
                g[(r["method"], r["lang"], r["condition"])].append(r)
    return g


def pct(x):
    return f"{100 * x:.1f}"


def ci(t):
    return f"{pct(t[0])} [{pct(t[1])}, {pct(t[2])}]"


def checksum_blocks(path):
    """reports/checksums.txt: blocks of `<date>` followed by `<sha>  <file>` lines."""
    sums = defaultdict(set)
    if not os.path.exists(path):
        return sums
    for line in open(path, encoding="utf-8"):
        parts = line.split()
        if len(parts) == 2 and len(parts[0]) == 64:
            sums[os.path.basename(parts[1].lstrip("*"))].add(parts[0])
    return sums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--config", default="configs/phase1.yaml")
    ap.add_argument("--checksums", default="reports/checksums.txt")
    ap.add_argument("--adapters_dir", default="runs/adapters")
    ap.add_argument("--facts", default="data/facts.jsonl")
    ap.add_argument("--vanilla", default="vanilla")
    ap.add_argument("--method", default="paired_effect")
    ap.add_argument("--baseline", default="combined")
    ap.add_argument("--method_ceiling_tag", default="paired_effect_ceiling")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    G = cfg["gates"]
    langs = cfg["data"]["read_langs"]
    need = G["min_languages"]
    g = load_rows(args.results)
    L, res = [], {}

    def rows(meth, lang, cond):
        return g.get((meth, lang, cond), [])

    def stat(meth, lang, cond, fn):
        r = rows(meth, lang, cond)
        return cluster_bootstrap(r, fn, n=args.n_boot) if r else None

    L.append("# Phase 1 decision (draft computed by wo.eval.decide; check every number before signing off)\n")
    L.append(f"Results: `{args.results}`. Thresholds: `{args.config}`. Bootstrap: entity-clustered, {args.n_boot} resamples.\n")

    # ---------------- Gate 1
    L.append("## Gate 1: is the problem real?\n")
    en_acc = stat(args.vanilla, "en", "memory", mean_acc)
    en_pca = stat(args.vanilla, "en", "memory", paired_counterfactual_accuracy)
    g1a_strict = bool(en_acc and en_pca and en_acc[0] >= G["G1a_english_acc"] and en_pca[0] >= G["G1a_english_pca"])
    floor = G.get("G1a_deviation_floor")
    # founder decision 27 Dec: English acc in [floor, 0.80) -> continue to both gates, logged as a deviation
    g1a_dev = bool(not g1a_strict and floor is not None and en_acc and en_acc[0] >= floor)
    g1a = g1a_strict or g1a_dev
    verdict = "PASS" if g1a_strict else ("DEVIATION (acc in the 70-80% band; 80% stays the bar for Phase 2)" if g1a_dev else "FAIL")
    L.append(f"- **G1a** English acc {ci(en_acc) if en_acc else 'MISSING'} (need >= {pct(G['G1a_english_acc'])}), "
             f"English PCA {ci(en_pca) if en_pca else 'MISSING'} (need >= {pct(G['G1a_english_pca'])}) -> **{verdict}**")
    res["G1a"], res["G1a_deviation"] = g1a, g1a_dev

    L.append("\n| lang | memory acc | ceiling acc | memory / ceiling | memory PCA | replay acc (same facts) | memory acc (same facts) | replay gain (points) |")
    L.append("|---|---|---|---|---|---|---|---|")
    n_b = n_c = n_d = 0
    per_lang = {}
    for lang in langs:
        m = stat(args.vanilla, lang, "memory", mean_acc)
        c = stat(args.vanilla, lang, "ceiling", mean_acc)
        p = stat(args.vanilla, lang, "memory", paired_counterfactual_accuracy)
        rep = rows(args.vanilla, lang, "replay")
        gain, rep_acc, mem_same = None, None, None
        if rep:
            ids = {r["fact_id"] for r in rep}
            mem_sub = [r for r in rows(args.vanilla, lang, "memory") if r["fact_id"] in ids]
            if mem_sub:
                d = paired_bootstrap_diff(rep, mem_sub, mean_acc, n=args.n_boot)
                rep_acc, mem_same, gain = mean_acc(rep), mean_acc(mem_sub), d
        ratio = m[0] / c[0] if (m and c and c[0] > 0) else None
        b_ok = bool(c and c[0] >= G["G1b_ceiling"])
        c_ok = bool(ratio is not None and ratio <= G["G1c_max_ceiling_norm"])
        d_ok = bool(gain and 100 * gain[0] >= G["G1d_replay_gain_points"])
        n_b += b_ok; n_c += c_ok; n_d += d_ok
        per_lang[lang] = {"memory_acc": m, "ceiling_acc": c, "ratio": ratio, "memory_pca": p,
                          "replay_gain": gain, "G1b": b_ok, "G1c": c_ok, "G1d": d_ok}
        L.append(f"| {lang} | {ci(m) if m else '-'} | {ci(c) if c else '-'} | {pct(ratio) + '%' if ratio is not None else '-'} | "
                 f"{ci(p) if p else '-'} | {pct(rep_acc) if rep_acc is not None else '-'} | "
                 f"{pct(mem_same) if mem_same is not None else '-'} | "
                 f"{f'{100*gain[0]:+.1f} [{100*gain[1]:+.1f}, {100*gain[2]:+.1f}]' if gain else '-'} |")
    g1b, g1c, g1d = n_b >= need, n_c >= need, n_d >= 1
    L.append(f"\n- **G1b** ceiling >= {pct(G['G1b_ceiling'])}% in {n_b}/{len(langs)} languages (need {need}) -> **{'PASS' if g1b else 'FAIL'}**")
    L.append(f"- **G1c** memory <= {pct(G['G1c_max_ceiling_norm'])}% of ceiling in {n_c}/{len(langs)} languages (need {need}) -> **{'PASS' if g1c else 'FAIL'}**")
    L.append(f"- **G1d** (signal) replay gain >= {G['G1d_replay_gain_points']} points in {n_d} languages (need 1) -> "
             f"**{'PASS' if g1d else 'LOW (plan: points to the value side; caveat: replay forces English routing only at the last prompt position, so it cannot rule out addressing at entity tokens)'}**")
    res.update(G1b=g1b, G1c=g1c, G1d=g1d, gate1_per_lang=per_lang)
    gate1 = g1a and g1b and g1c

    # ---------------- Gate 2
    L.append("\n## Gate 2: does the method work, and is it new?\n")
    methods = sorted({k[0] for k in g if k[2] == "memory" and k[0] != args.vanilla})
    L.append("| method | " + " | ".join(f"{l} PCA" for l in langs) + " | " + " | ".join(f"{l} stability" for l in langs) + " |")
    L.append("|---|" + "---|" * (2 * len(langs)))
    for meth in [args.vanilla] + methods:
        cells = [ci(s) if (s := stat(meth, l, "memory", paired_counterfactual_accuracy)) else "-" for l in langs]
        cells += [ci(s) if (s := stat(meth, l, "memory", stability)) else "-" for l in langs]
        L.append(f"| {meth} | " + " | ".join(cells) + " |")

    n_a = n_b2 = n_y = 0
    g2_lang = {}
    has_method = any(rows(args.method, l, "memory") for l in langs)
    L.append(f"\n| lang | {args.method} PCA - vanilla PCA (points) | {args.method} - {args.baseline} PCA (points, 95% CI) | "
             f"ceiling with adapters | ceiling without | drop (points) |")
    L.append("|---|---|---|---|---|---|")
    n_c2_ok, n_c2_total = 0, 0
    for lang in langs:
        a, v, b = rows(args.method, lang, "memory"), rows(args.vanilla, lang, "memory"), rows(args.baseline, lang, "memory")
        d_v = paired_bootstrap_diff(a, v, paired_counterfactual_accuracy, n=args.n_boot) if a and v else None
        d_b = paired_bootstrap_diff(a, b, paired_counterfactual_accuracy, n=args.n_boot) if a and b else None
        ca = rows(args.method_ceiling_tag, lang, "ceiling")
        c0 = rows(args.vanilla, lang, "ceiling")
        drop = None
        if ca and c0:
            ids = {r["fact_id"] for r in ca}
            c0s = [r for r in c0 if r["fact_id"] in ids]
            drop = mean_acc(c0s) - mean_acc(ca)
            n_c2_total += 1
            n_c2_ok += 100 * abs(drop) <= G["G2c_max_ceiling_drop_points"]  # "within 2 points": two-sided
        a_ok = bool(d_v and 100 * d_v[0] >= G["G2a_gain_over_vanilla_pca_points"])
        b_ok = bool(d_b and 100 * d_b[0] >= G["G2b_gain_over_combined_pca_points"] and d_b[1] > 0)
        y_ok = bool(d_b and 3 <= 100 * d_b[0] < G["G2b_gain_over_combined_pca_points"])
        n_a += a_ok; n_b2 += b_ok; n_y += y_ok
        g2_lang[lang] = {"vs_vanilla": d_v, "vs_baseline": d_b, "ceiling_drop": drop}
        L.append(f"| {lang} | {f'{100*d_v[0]:+.1f}' if d_v else '-'} | "
                 f"{f'{100*d_b[0]:+.1f} [{100*d_b[1]:+.1f}, {100*d_b[2]:+.1f}]' if d_b else '-'} | "
                 f"{pct(mean_acc(ca)) if ca else '-'} | {pct(mean_acc(c0s)) if ca and c0 else '-'} | "
                 f"{f'{100*drop:+.1f}' if drop is not None else '-'} |")
    g2a, g2b = n_a >= need, n_b2 >= need
    g2c = n_c2_total == len(langs) and n_c2_ok == n_c2_total

    # G2d isolation
    sums = checksum_blocks(args.checksums)
    eval_files = ["eval_A.pt", "eval_B.pt"]
    cs_ok = all(len(sums.get(f, set())) == 1 for f in eval_files)
    integ_ok = True
    for d in args.results.split(","):
        for p in glob.glob(os.path.join(d, "*_integrity.json")):
            ws = json.load(open(p, encoding="utf-8")).get("world_files_sha256", {})
            for w, h in ws.items():
                if json.load(open(p, encoding="utf-8")).get("args", {}).get("split", "eval") == "eval":
                    integ_ok &= h in sums.get(f"eval_{w}.pt", set())
    eval_ents = {json.loads(l)["entity"] for l in open(args.facts, encoding="utf-8") if json.loads(l)["split"] == "eval"}
    leak = []
    import torch
    for p in sorted(glob.glob(os.path.join(args.adapters_dir, "*.pt"))):
        meta = torch.load(p, map_location="cpu").get("meta", {})
        ents = set(meta.get("calib_entities", []))
        if not ents or ents & eval_ents:
            leak.append(os.path.basename(p))
    g2d = cs_ok and integ_ok and not leak
    L.append(f"\n- **G2a** {args.method} >= vanilla + {G['G2a_gain_over_vanilla_pca_points']} PCA points in {n_a}/{len(langs)} (need {need}) -> **{'PASS' if g2a else 'FAIL'}**")
    L.append(f"- **G2b** {args.method} - {args.baseline} >= +{G['G2b_gain_over_combined_pca_points']} points with CI > 0 in {n_b2}/{len(langs)} (need {need}) -> **{'PASS' if g2b else 'FAIL'}**")
    L.append(f"- **G2c** |ceiling with adapters - ceiling without| <= {G['G2c_max_ceiling_drop_points']} points in {n_c2_ok}/{n_c2_total} languages measured (all {len(langs)} required) -> **{'PASS' if g2c else 'FAIL'}**")
    L.append(f"- **G2d** eval-world checksums constant across all logged checks: {cs_ok}; eval runs read the checksummed files: {integ_ok}; "
             f"adapters with missing/eval-overlapping training entities: {leak or 'none'} -> **{'PASS' if g2d else 'FAIL'}**")
    res.update(G2a=g2a, G2b=g2b, G2c=g2c, G2d=g2d, gate2_per_lang=g2_lang)

    # ---------------- decision
    if gate1 and g2a and g2b and g2c and g2d:
        decision = "GREEN"
    elif gate1 and g2a and n_y + n_b2 >= need and not g2b:
        decision = "YELLOW"
    elif not g1a or not g1c:
        decision = "RED" + (" (G1a: fix writing first)" if not g1a else " (G1c: no gap -> stop this paper)")
    elif not has_method:
        decision = "GATE 1 ONLY (Gate 2 results missing)"
    else:
        decision = "NOT DEFINED BY PLAN (founder decision; see failing gates above)"
    if g1a_dev and not decision.startswith("RED"):
        decision += " (with G1a deviation: English accuracy below 80%)"
    res["decision"] = decision
    L.append(f"\n## Decision: **{decision}**\n")
    L.append("Before -> after, in plain words: fill in after reading the tables (draft only).")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    open(args.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(res, open(args.out.replace(".md", ".json"), "w", encoding="utf-8"), indent=1, default=str)
    print("\n".join(L))


if __name__ == "__main__":
    main()
