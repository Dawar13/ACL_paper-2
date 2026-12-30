"""CTW branch decision (owner instruction v2, section 3 "Decisions"; reading fixed in DECISIONS_LOG 30 Dec 14:20 UTC).
Reads the three Rung 0 JSON files and writes branch.json: the branch, the method, and per model the Rung 1 settings
(band, L, m, delta type, alpha) taken from that model's own Rung 0 dev choices.

Usage (laptop): python scripts/xl_ctw_branch.py --r0 q7=PATH --r0 l8=PATH --r0 q15=PATH --out PATH"""
from __future__ import annotations

import argparse
import json

BIG = ("q7", "l8")


def gate(r0, name):
    st = r0.get("steps", {})
    if name == "T":
        g = st.get("r02", {}).get("gate_T")
    else:
        g = st.get("r03", {}).get("gate_R")
    return g or {}


def settings(r0):
    """Per-model Rung 1 settings from R0.3's dev ranking: the best entry overall and the best concept entry."""
    r3 = r0.get("steps", {}).get("r03", {})
    dev = r3.get("dev", {})
    bands = r3.get("bands", {})
    mfb = r3.get("m_for_band", {})
    out = {"bands": bands, "memit_band_i": r0.get("band_i")}
    for k in r3.get("dev_rank", []):
        e = dev.get(k, {})
        if e and "best" not in out:
            out["best"] = {"kind": e["kind"], "band": e["band"], "alpha": e["alpha"], "layers": bands[e["band"]],
                           "L": bands[e["band"]][-1], "m": mfb.get(e["band"]), "dev_mean6": e.get("mean6")}
        if e and e.get("kind") not in out.setdefault("by_kind", {}):   # best dev entry of each delta type
            out["by_kind"][e["kind"]] = {"kind": e["kind"], "band": e["band"], "alpha": e["alpha"],
                                         "layers": bands[e["band"]], "L": bands[e["band"]][-1],
                                         "m": mfb.get(e["band"]), "dev_mean6": e.get("mean6")}
    out["concept"] = out.get("by_kind", {}).get("concept")
    r2 = r0.get("steps", {}).get("r02", {}).get("best")
    if r2:
        out["r02_best"] = r2
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r0", action="append", required=True, help="model=path")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = {}
    for x in a.r0:
        k, p = x.split("=", 1)
        R[k] = json.load(open(p, encoding="utf-8"))
    per = {}
    for k, r0 in R.items():
        gR, gT = gate(r0, "R"), gate(r0, "T")
        per[k] = {"gate_R_pass": bool(gR.get("pass")), "gate_R_delta": gR.get("delta"),
                  "gate_R_measured": bool(gR), "gate_T_pass": bool(gT.get("pass")), "gate_T_measured": bool(gT),
                  "gate_C": r0.get("steps", {}).get("r03", {}).get("gate_C"), "settings": settings(r0)}
    big = [k for k in BIG if k in per]
    conc = [k for k in big if per[k]["gate_R_pass"] and per[k]["gate_R_delta"] == "concept"]
    other = [k for k in big if per[k]["gate_R_pass"] and per[k]["gate_R_delta"] in ("ctx", "rel")]
    if len(conc) == 2:
        branch, method, delta = "B1", "CTW", "concept"
    elif len(conc) == 1:
        branch, method, delta = "B1'", "CTW", "concept"
    elif other:
        best = max(other, key=lambda k: per[k]["settings"]["best"]["dev_mean6"] or -1)
        branch, method, delta = "B2", f"closed-form writer with delta_{per[best]['gate_R_delta']}", per[best]["gate_R_delta"]
    elif any(per[k]["gate_T_pass"] for k in big):
        branch, method, delta = "B3", "CTW-F", "concept"
    else:
        branch, method, delta = "B4", "Reader Distillation (RD)", None
    # Rung 1 settings (DECISIONS_LOG 14:20): per model, the best dev entry of the branch's delta type (B3 CTW-F: concept)
    # B4 (no delta passed): CTW arms still run as ablations with each model's best concept entry
    run = {k: per[k]["settings"].get("by_kind", {}).get(delta or "concept") for k in per}
    out = {"branch": branch, "method": method, "delta": delta, "models": per,
           "settings": {k: v for k, v in run.items() if v},
           "r1_q15": bool(per.get("q15", {}).get("gate_R_pass")),
           "rule": "DECISIONS_LOG 30 Dec 2026 14:20 UTC"}
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: out[k] for k in ("branch", "method", "delta", "r1_q15")}))
    for k, v in per.items():
        print(k, {x: v[x] for x in ("gate_R_pass", "gate_R_delta", "gate_T_pass")})


if __name__ == "__main__":
    main()
