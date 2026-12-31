"""Part G post-hoc on the laptop (no GPU): trees, Mantel and partial Mantel against lang2vec, natural-experiment pair
percentiles (G2), and the H12, H14 and H17 statistics, from the per-model outputs that xl.study.geometry.run_G saved on
the VMs (<out>/G/summary.json and <out>/G/g2_distances.npz; both small, copied to the laptop).

Usage:
  python scripts/study_geometry_laptop.py --g q7=runs/study/q7/G --g l8=runs/study/l8/G [--g mis=... --g q14=...]
         [--lang2vec data_study/ext/lang2vec_distances.json] [--perms 10000]
         [--t1 path/to/t1_teacher_norm.json]   # {model_key: {lang: teacher-normalised T1 accuracy}} for H17
         [--out reports/study/geometry_posthoc.json]

H12 needs the keys q7 (Qwen) and l8 (Llama); H14 runs on q7 and l8 (Holm over the two); H17 uses every model with
both a G directory and a --t1 entry. Every number is written to --out; a short table is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xl.study import geometry as G  # noqa: E402


def _fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--g", action="append", default=[], metavar="KEY=DIR",
                    help="model key and its saved G directory (repeat)")
    ap.add_argument("--lang2vec", default=os.path.join("data_study", "ext", "lang2vec_distances.json"))
    ap.add_argument("--perms", type=int, default=G.PERMS)
    ap.add_argument("--seed", type=int, default=G.G_SEED)
    ap.add_argument("--t1", default=None, help="JSON {model_key: {lang: teacher-normalised T1 accuracy}} (H17)")
    ap.add_argument("--h14-metric", default="cka_mean", choices=("cka_mean", "cen_mean", "cka_last", "cen_last"))
    ap.add_argument("--out", default=os.path.join("reports", "study", "geometry_posthoc.json"))
    a = ap.parse_args(argv)
    if not a.g:
        ap.error("give at least one --g KEY=DIR")
    t0 = time.time()
    with open(a.lang2vec, encoding="utf-8") as f:
        l2v = json.load(f)
    gs, post = {}, {}
    for kv in a.g:
        key, d = kv.split("=", 1)
        gs[key] = G.load_g(d)
        if "dist" not in gs[key]:
            print(f"{key}: no g2_distances.npz in {d}; G2 post-hoc skipped")
            continue
        t = time.time()
        post[key] = G.posthoc_model(gs[key], l2v, perms=a.perms, seed=a.seed)
        print(f"{key}: G2 post-hoc ({a.perms} permutations) in {time.time() - t:.1f} s")
    res = {"perms": a.perms, "seed": a.seed, "lang2vec": a.lang2vec, "models": sorted(gs), "g2": post,
           "h14": G.h14(post, metric=a.h14_metric) if post else {"not_run": "no G2 distances"}}
    if "q7" in gs and "l8" in gs:
        res["h12"] = G.h12(gs["q7"], gs["l8"])
    else:
        res["h12"] = {"not_run": "needs q7 and l8"}
    if a.t1:
        with open(a.t1, encoding="utf-8") as f:
            res["h17"] = G.h17(gs, json.load(f))
    else:
        res["h17"] = {"not_run": "no --t1 file (T1 teacher-normalised accuracy per model and language)"}
    # bridge table (G1): per model, per language: entry, exit, width, peak (mean states, raw)
    res["bridge"] = {k: g["summary"].get("G1", {}).get("mean_raw", {}).get("bridge", {}) for k, g in gs.items()}
    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)
    # short printout
    for k, p in post.items():
        tl = p["tree_layers"]
        m = p["mantel"].get(a.h14_metric, {})
        line = ", ".join(f"{ref} r={_fmt(m[ref][tl['peak']]['r'])} p={_fmt(m[ref][tl['peak']]['p'], 4)}"
                         for ref in ("genetic", "syntactic", "phonological", "geographic", "script") if ref in m)
        print(f"{k}: bridge peak layer {tl['peak']} / {p['nb']}: {line}")
    h = res["h14"]
    for k, v in h.get("models", {}).items():
        print(f"H14 {k}: r={_fmt(v['r'])} p={_fmt(v['p'], 4)} p_holm={_fmt(v['p_holm'], 4)} supported={v['supported']}")
    for name in ("h12", "h17"):
        v = res[name]
        if "not_run" in v:
            print(f"{name.upper()}: not run ({v['not_run']})")
        else:
            pt = v.get("diff", v.get("rho"))
            print(f"{name.upper()}: {_fmt(pt, 4)} CI [{_fmt(v['ci'][0], 4)}, {_fmt(v['ci'][1], 4)}] "
                  f"supported={v['supported']}")
    print(f"wrote {a.out} ({res['seconds']} s)")
    return res


if __name__ == "__main__":
    main()
