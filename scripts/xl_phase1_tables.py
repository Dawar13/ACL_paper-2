"""Builds the result tables of reports/PHASE1_REPORT.md from the recorded JSON (laptop, no GPU).
Usage: python scripts/xl_phase1_tables.py <decisive_dir> <final_dir>  -> prints markdown."""
import json
import os
import sys

dec, fin = sys.argv[1], sys.argv[2]
J = lambda d, f: json.load(open(os.path.join(d, f), encoding="utf-8"))
ci = lambda x: f"{x['est']:+.1f} [{x['lo']:+.1f}, {x['hi']:+.1f}]"
L = []

# ---- premise
p = J(dec, "decisive_premise.json")
L += ["### Premise (P1+P2, 200 entities, LoRA step 150, no reader; changed facts)", "",
      "| | English | German | Russian | Hindi |", "|---|---|---|---|---|"]
for k, name in (("closed", "Closed book, paired"), ("supplied", "Fact supplied, paired")):
    L.append(f"| {name} | " + " | ".join(f"{p[k][l]['paired_changed']:.1f}%" for l in ("en", "de", "ru", "hi")) + " |")
for k, name in (("closed", "Closed book, world A / B"), ("supplied", "Fact supplied, world A / B")):
    L.append(f"| {name} | " + " | ".join(f"{p[k][l]['acc_A']:.1f} / {p[k][l]['acc_B']:.1f}" for l in ("en", "de", "ru", "hi")) + " |")
for k, name in (("closed_gap", "Closed-book gap, EN − target"), ("supplied_gap", "Supplied-fact gap, EN − target"),
                ("excess_gap", "Gap beyond the evaluation's own loss")):
    L.append(f"| {name} (95% CI) | — | " + " | ".join(ci(p[k][l]) for l in ("de", "ru", "hi")) + " |")
L.append("")

# ---- readers
d = J(dec, "decisive_method.json")
mm, ret, mv = d["method_metrics"], d["retention"], d["method"]
L += ["### Readers (P1+P2, RU / HI paired accuracy on changed facts)", "",
      "| Arm | Russian | Hindi | Fact supplied, reader on (RU / HI) | Perplexity vs parent (RU / HI) |", "|---|---|---|---|---|"]
for a in ("R0_none", "R1_single", "R2_align", "R3_paired", "R5_paired_effect"):
    r = ret.get(a, {})
    sp = " / ".join(f"{r[l]['ctx_acc']:.1f}" if "ctx_acc" in r.get(l, {}) else "—" for l in ("ru", "hi"))
    pp = " / ".join(f"x{r[l]['ppl_ratio_vs_parent']:.3f}" if "ppl_ratio_vs_parent" in r.get(l, {}) else "—" for l in ("ru", "hi"))
    L.append(f"| {a} | {mm[a]['ru']['paired_changed']:.1f}% | {mm[a]['hi']['paired_changed']:.1f}% | {sp} | {pp} |")
L += ["", "| Contrast | RU/HI average (95% CI) |", "|---|---|"]
for k, v in mv["contrasts"].items():
    if "macro" in v or "est" in v:
        L.append(f"| {k} | {ci(v.get('macro', v))} |")
L += ["", f"Locked on V: ours = {d['locked']['ours']}, baseline = {d['locked']['best_baseline']}. Verdict: {mv['verdict']}.", ""]

# ---- Step B
f = J(fin, "phase1b_final.json")
T, V = f["table"], f["verdict"]
arms = [a for a in ("W0_plain", "W0K_keep", "W1_concept4", "W2_concept_en", "W3_multiling_u") if a in T]
name = {"W0_plain": "W0 plain LoRA", "W0K_keep": "W0K plain + keep (control)", "W1_concept4": "W1 concept, 4 languages (ours)",
        "W2_concept_en": "W2 concept, English only", "W3_multiling_u": "W3 multilingual answers"}
mean = lambda xs: sum(xs) / len(xs)
L += ["### Step B (P1+P2, 200 entities, changed facts; paired = right in both worlds)", "",
      "| Arm | EN held-out (mean of 4 states) | Closed paired EN / DE / RU / HI | RU world A / B | HI world A / B | "
      "Supplied paired EN / RU / HI | Gap beyond eval RU / HI | RU / HI question → EN answer | Max perplexity vs parent |",
      "|---|---|---|---|---|---|---|---|---|"]
for a in arms:
    t = T[a]
    c, s = t["closed"], t["supplied"]
    mx = max(v for st in t["ppl_ratio"].values() for v in st.values())
    L.append(f"| {name[a]} | {mean(list(t['en_acc_heldout'].values())):.1f} | "
             + " / ".join(f"{c[l]['paired']:.1f}" for l in ("en", "de", "ru", "hi")) + " | "
             + f"{c['ru']['acc_A']:.1f} / {c['ru']['acc_B']:.1f} | {c['hi']['acc_A']:.1f} / {c['hi']['acc_B']:.1f} | "
             + " / ".join(f"{s[l]['paired']:.1f}" for l in ("en", "ru", "hi")) + " | "
             + " / ".join(f"{t['excess_gap'][l]['est']:.1f}" for l in ("ru", "hi")) + " | "
             + " / ".join(f"{t['cross_to_en'][l]['paired']:.1f}" for l in ("ru", "hi")) + f" | x{mx:.3f} |")
L += ["", "| Contrast (points) | RU/HI average (95% CI) | Russian | Hindi | Russian world A / B | Hindi world A / B |",
      "|---|---|---|---|---|---|"]
for k, v in V["contrasts"].items():
    pw = v["per_world"]
    L.append(f"| {k} | {ci(v['macro'])} | {ci(v['ru'])} | {ci(v['hi'])} | "
             f"{pw['acc_A']['ru']['est']:+.1f} / {pw['acc_B']['ru']['est']:+.1f} | {pw['acc_A']['hi']['est']:+.1f} / {pw['acc_B']['hi']['est']:+.1f} |")
L += ["", f"Verdict: **{V['verdict']}**" + (f" ({V.get('reason')})" if V.get("reason") else ""),
      f"Checks: {json.dumps(V.get('checks'))}", f"Supplied-fact drop vs W0K: {json.dumps({k: round(x, 1) for k, x in (V.get('supplied_drop_vs_W0K') or {}).items()})}",
      f"UNDERLEARNED arms: {V['underlearned'] or 'none'}", f"Arms skipped: {f.get('arms_skipped') or 'none'}", ""]
L += ["Anchor manipulation check (1 − cos at the first / last logged training step):", ""]
sb = os.path.join(fin, "phase1b_stepb.json")
logs = dict(J(fin, "phase1b_stepb.json")["step_b"]["logs"]) if os.path.exists(sb) else {}
logs.update(f.get("logs", {}))
for k, v in logs.items():
    if v.get("first") and "cos" in v["first"]:
        L.append(f"- {k}: {v['first']['cos']:.3f} → {v['last']['cos']:.3f}")
print("\n".join(L))
