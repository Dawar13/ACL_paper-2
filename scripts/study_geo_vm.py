"""VM job "geo" (study v4.2 Part G, run apart so the GPU starts before the job lists are ready; DECISIONS_LOG 31 Dec):
G1-G5 and the LAPE neuron sets for every model, one model at a time, coverage per §5:
  q7, l8: G1-G5 + LAPE (G6 stays with the mechanism VMs); mistral: G1-G5 + LAPE; q14: G1-G3 + LAPE; q15: G1, G2;
  q7base, l8base: G1, G3 (instruction-tuning control).
Outputs per model in <run>/G_<key>/G/ (summary.json, lda.pt, flores_centroids.pt, centroids_g5e.pt, lape_sets.json ...),
shipped later to the VMs that train that model. Usage (VM): python scripts/study_geo_vm.py --run runs/study/geo --max-minutes 90"""
import argparse
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import study_vm as V  # noqa: E402

from xl.study import geometry as G  # noqa: E402
from xl.study.common import TimeUp  # noqa: E402

PLAN = [("q7", ("G1", "G2", "G3", "G4", "G5"), True), ("l8", ("G1", "G2", "G3", "G4", "G5"), True),
        ("mistral", ("G1", "G2", "G3", "G4", "G5"), True), ("q14", ("G1", "G2", "G3"), True),
        ("q15", ("G1", "G2"), False), ("q7base", ("G1", "G3"), False), ("l8base", ("G1", "G3"), False)]

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--max-minutes", type=float, required=True)
ap.add_argument("--tiny", default=None)
ap.add_argument("--n-sent", type=int, default=300)
ap.add_argument("--langs", default=None, help="comma list (dry runs)")
ap.add_argument("--plan", default=None, help="key:G1,G2;key:... (rerun subset, no LAPE)")
a = ap.parse_args()
a.vm = "geo"
if a.plan:
    PLAN = [(kp.split(":")[0], tuple(kp.split(":")[1].split(",")), False) for kp in a.plan.split(";")]
Rn = V.Run(a)
sess = V.Sessions(Rn, tiny=a.tiny)
langs = tuple(a.langs.split(",")) if a.langs else tuple(G.LG.MAP35)
status = "DONE"
for key, parts, lape in PLAN:
    if Rn.left() < 4:
        Rn.out["steps"][f"G_{key}"] = {"status": "not run: time"}
        continue
    t = time.time()
    Rn.mark(f"START G_{key} {parts}")
    try:
        S = sess.get(key)
        S["out"] = os.path.join(Rn.dir, f"G_{key}")
        os.makedirs(S["out"], exist_ok=True)
        res = G.run_G(S, parts=parts, langs=langs, n_sent=a.n_sent, g3_dirs=("data_study/ext/wendler",))
        Rn.put([f"G_{key}"], {k: res.get(k) for k in ("bridge", "bridge_peak", "timing", "files", "not_run") if k in res})
        if lape:
            L = G.lape_sets(S)
            Rn.put([f"LAPE_{key}"], {k: L.get(k) for k in ("hist", "overlap", "sizes", "n_sent") if k in L})
        Rn.out["steps"][f"G_{key}"] = {"status": "done", "minutes": round((time.time() - t) / 60, 2)}
    except TimeUp as e:
        Rn.out["steps"][f"G_{key}"] = {"status": f"not run: time ({e})", "minutes": round((time.time() - t) / 60, 2)}
    except Exception as e:  # noqa: BLE001
        Rn.out["steps"][f"G_{key}"] = {"status": f"error: {e!r}"[:400], "traceback": traceback.format_exc()[-4000:],
                                       "minutes": round((time.time() - t) / 60, 2)}
    big = os.path.join(Rn.dir, "big", f"G_{key}")       # large tensors stay on the VM (copy cap 250 MB); sha256 kept
    gd = os.path.join(Rn.dir, f"G_{key}", "G")
    if os.path.isdir(gd):
        os.makedirs(big, exist_ok=True)
        for fn in os.listdir(gd):
            fp = os.path.join(gd, fn)
            if os.path.isfile(fp) and (fn.endswith(".pt") or fn == "lape_probs.npz"):
                Rn.out["sha256"][f"G_{key}/{fn}"] = V.sha_file(fp)
                os.replace(fp, os.path.join(big, fn))
    Rn.mark(f"END G_{key}: {Rn.out['steps'][f'G_{key}']['status'][:200]}")
    sess.drop()
Rn.out["status"] = status
Rn.out["minutes"] = round((time.time() - Rn.t0) / 60, 2)
Rn.save()
open(os.path.join(Rn.dir, "status.txt"), "w").write(status + "\n")
