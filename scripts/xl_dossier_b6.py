"""Evidence dossier B6 (owner request 29 Dec 2026): extra languages es, fr, zh, ja, ar, ko on the frozen parent.

Same pipeline as RU/HI:
  * answer labels from Wikidata with wo/data/fetch_labels.py (laptop run, xl_out/dossier/b6/labels_b6.json; its fr/ar/zh
    labels are identical to data/labels.json);
  * question templates and the instruction from wo/data/translate_templates.py (NLLB-200-distilled-600M, back-translation
    chrF >= 45). fr/ar/zh templates already exist in data/ (same script, original build); es/ja/ko are translated here.
    No manual fixes exist for these six languages (wo/data/fix_templates.py has de/ru/hi only), and none of them had
    the Gear 0b phrasing repair that Russian had;
  * entity names stay in Latin script (translate_templates.py: "Entities are always inserted in Latin script").
Runs, on P1+P2, both worlds, held-out phrasings: B0 teacher (English fact line, target instruction/question/candidates)
and closed book. A language is "qualified" iff teacher item accuracy >= 90% in both worlds.

Usage (repo root, VM): python scripts/xl_dossier_b6.py --run runs/xl_v2/dossier --max-minutes 30"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from xl import config as C                                    # noqa: E402
from xl import dossier as D                                   # noqa: E402
from xl.control import Ctx, Lock                              # noqa: E402
from xl.data import Assets, en_templates, load_facts          # noqa: E402
from xl.evaluate import items_for, score_items                # noqa: E402
from xl.modeling import load_model, load_tokenizer            # noqa: E402

NEW = ["es", "fr", "zh", "ja", "ar", "ko"]
TRANSLATE = ["es", "ja", "ko"]                                # fr/ar/zh: data/templates_<l>.json (original build)
QUAL_MIN = 90.0


def r2(x):
    return None if x is None else round(float(x), 2)


def ci(b):
    return {"est": r2(b["est"]), "lo": r2(b["lo"]), "hi": r2(b["hi"]), "n_entities": b["n_entities"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--labels", default="data_b6/labels_b6.json")
    ap.add_argument("--max-minutes", type=float, required=True)
    ap.add_argument("--model", default=C.MODEL_ID)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.run, exist_ok=True)
    root = os.path.dirname(HERE)
    ctx = Ctx(a.run, a.data, "dossier_b6", a.max_minutes, True, root)
    ctx.start_watchdog()
    out = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "langs": NEW, "qual_min": QUAL_MIN, "errors": {}}
    tdir = os.path.join(a.run, "b6_templates")
    os.makedirs(tdir, exist_ok=True)
    with Lock(os.path.join(a.run, "LOCK")):
        try:
            # 1. templates for es/ja/ko with the original pipeline (English source = data/templates_en.json)
            todo = [l for l in TRANSLATE if not os.path.exists(os.path.join(tdir, f"templates_{l}.json"))]
            if todo:
                t0 = time.time()
                from huggingface_hub import snapshot_download
                from xl.pivot import NLLB_ID, NLLB_REV           # the snapshot used for the Phase 1 translation
                nllb = snapshot_download(NLLB_ID, revision=NLLB_REV)
                out["nllb"] = {"id": NLLB_ID, "revision": NLLB_REV, "min_chrf": 45.0}
                cmd = [sys.executable, "-m", "wo.data.translate_templates", "--templates",
                       os.path.join(a.data, "templates_en.json"), "--langs", ",".join(todo), "--out", tdir,
                       "--model", nllb]
                r = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=15 * 60)
                out["translate_log"] = (r.stdout[-3000:] + "\n" + r.stderr[-1500:]).strip()
                out["translate_min"] = round((time.time() - t0) / 60, 2)
                if r.returncode != 0:
                    raise RuntimeError(f"translate_templates failed (rc {r.returncode})")
            labels = json.load(open(os.path.join(a.data, "labels.json"), encoding="utf-8"))
            extra = json.load(open(a.labels, encoding="utf-8"))
            for p in labels:
                for k in labels[p]:
                    for l in NEW:
                        if l not in labels[p][k] or not labels[p][k][l]:
                            labels[p][k][l] = extra[p][k][l]
            tpl = {"en": en_templates()}
            for l in NEW:
                src = os.path.join(tdir if l in TRANSLATE else a.data, f"templates_{l}.json")
                tpl[l] = json.load(open(src, encoding="utf-8"))
            A = Assets(labels, tpl)
            errs = A.validate(langs=NEW)
            out["validate"] = errs
            out["asset_notes"] = A.notes
            out["templates"] = {l: {"_instruction": tpl[l].get("_instruction"),
                                    **{r: tpl[l][r] for r in tpl[l] if not r.startswith("_")}} for l in NEW}
            out["label_examples"] = {l: {p: [A.canonical(p, o, l) for o in A.pool_labels(p)[:3]]
                                         for p in ("countries", "cities", "sports", "colors", "animals")} for l in NEW}
            if errs:
                raise RuntimeError(f"asset validation failed: {errs[:5]}")

            # 2. B0 teacher and closed book on the parent
            tok = load_tokenizer(a.model)
            facts = load_facts(os.path.join(a.data, "facts_v2.jsonl"), ["P1", "P2"])
            if a.quick:
                ents = sorted({f["entity"] for f in facts})[:6]
                facts = [f for f in facts if f["entity"] in ents]
            pm = load_model(a.model); pm.eval()
            out["res"] = {}
            pred_path = "dossier_b6_predictions.jsonl"
            for l in NEW:
                if ctx.should_stop():
                    out["errors"][l] = "SKIPPED (time cap)"
                    break
                try:
                    t0 = time.time()
                    res = {}
                    for nm in ("teacher", "closed"):
                        its = []
                        for w in ("A", "B"):
                            its += D.teacher_items(facts, A, tok, w, l) if nm == "teacher" else \
                                items_for(facts, A, tok, w, l, l, "heldout", "closed")
                        rows = score_items(pm, tok, its)
                        bad = [r for r in rows if not np.isfinite(r["lp_gold"])]
                        if bad:
                            raise RuntimeError(f"non-finite log-prob in {l}/{nm}")
                        ctx.append_rows(pred_path, rows, {"step": "B6", "cond": nm})
                        s = D.lang_summary(rows)
                        res[nm] = {"n_rows": s["n_rows"],
                                   **{k: ci(v) for k, v in s.items() if isinstance(v, dict)},
                                   "acc_world_items": {w: r2(100 * np.mean([r["correct"] for r in rows if r["world"] == w]))
                                                       for w in ("A", "B")}}
                    tw = res["teacher"]["acc_world_items"]
                    res["qualified"] = bool(min(tw.values()) >= QUAL_MIN)
                    res["minutes"] = round((time.time() - t0) / 60, 2)
                    out["res"][l] = res
                except Exception as e:  # noqa: BLE001
                    out["errors"][l] = f"{type(e).__name__}: {e}\n" + traceback.format_exc()[-1200:]
                ctx.save("dossier_b6.json", out)
            out["status"] = "DONE"
        except Exception as e:  # noqa: BLE001
            out["status"] = "FAILED"
            out["errors"]["_main"] = f"{type(e).__name__}: {e}\n" + traceback.format_exc()[-2000:]
        out["minutes"] = round(ctx.minutes(), 2)
        out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        ctx.save("dossier_b6.json", out)
        open(os.path.join(a.run, "b6_status.txt"), "w").write(out["status"] + "\n")
    print(out["status"])


if __name__ == "__main__":
    main()
