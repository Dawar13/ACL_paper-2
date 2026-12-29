"""Laptop: compact plain-number summary of the decisive run (premise and, when present, method).
   python scripts/xl_decisive_summary.py <dir holding decisive_premise.json [and decisive.json]>"""
import json
import os
import sys

d = sys.argv[1]
f = lambda x: "n/a" if x is None else f"{x:.1f}"
ci = lambda c: f"{c['est']:.1f} [{c['lo']:.1f}, {c['hi']:.1f}]"
p = json.load(open(os.path.join(d, "decisive_premise.json"), encoding="utf-8"))
print("PREMISE (P1+P2, LoRA step 150, no reader)")
print("lang | closed-book paired (changed) | closed acc A/B | supplied paired (changed) | supplied acc A/B")
for l in ("en", "de", "ru", "hi"):
    c, s = p["closed"][l], p["supplied"][l]
    print(f"{l} | {f(c['paired_changed'])} | {f(c['acc_A'])}/{f(c['acc_B'])} | {f(s['paired_changed'])} | {f(s['acc_A'])}/{f(s['acc_B'])}")
print("lang | closed gap EN-target | supplied gap EN-target | excess gap (closed - supplied), 95% CI")
for l in ("de", "ru", "hi"):
    print(f"{l} | {ci(p['closed_gap'][l])} | {ci(p['supplied_gap'][l])} | {ci(p['excess_gap'][l])}")
print("checks:", json.dumps(p["checks"]), "| PREMISE:", p["verdict"])
dp = os.path.join(d, "decisive.json")
if os.path.exists(dp):
    o = json.load(open(dp, encoding="utf-8"))
    print("\nrun status:", o.get("status"), o.get("reason", ""), "| minutes", o.get("minutes"))
    if o.get("locked"):
        L = o["locked"]
        print("locked:", L["ours"], "vs", L["best_baseline"], "| V (RU/HI avg):", {a: round(v, 1) for a, v in L["v_macro"].items()})
    m = o.get("method")
    if m:
        print("METHOD (P1+P2, paired accuracy on changed facts)")
        for a, per in o["method_metrics"].items():
            r = o["retention"][a]
            print(a, " | ".join(f"{l}: {f(per[l]['paired_changed'])} (supplied {f(r[l]['ctx_acc'])}, drop {f(r[l]['ctx_drop_vs_no_reader'])}, "
                                f"ppl x{r[l]['ppl_ratio_vs_parent']:.3f}, QA drop {f(r[l]['qa_drop_vs_parent']['est'])})" for l in per))
        c = m["contrasts"]
        print("ours - baseline:", ci(c["ours_vs_base"]), {l: ci(c["ours_vs_base_lang"][l]) for l in c["ours_vs_base_lang"]})
        print("ours - no reader:", ci(c["ours_vs_none"]), "| R3-R1:", ci(c["pairing_R3_vs_R1"]), "| R5-R3:", ci(c["effect_R5_vs_R3"]))
        print("checks:", json.dumps(m["checks"]), "| METHOD:", m["verdict"])
