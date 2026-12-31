"""VM job "assets" (study v4.2, §11 asset step): NLLB-200 3.3B templates/frames/anchoring texts for the study
languages (xl.study.assets.build_nllb_assets, chrF >= 50 back-translation filter), then the Chua et al. mixed-language
WikiText corpus for T11 (xl.study.train.build_chua_corpus, same NLLB model, same chrF filter), then finalize.
Usage (VM, repo root): python scripts/study_assets_vm.py --run runs/study/assets --max-minutes 40
Outputs: data_study/ updated in place, and copies under <run>/data_study (small) and <run>/chua (corpus)."""
import argparse
import json
import os
import shutil
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--max-minutes", type=float, required=True)
ap.add_argument("--chua-docs", type=int, default=None)
ap.add_argument("--device", default="cuda")
ap.add_argument("--dry", action="store_true", help="laptop check: 1 item per kind, tr only, into a scratch data_study copy")
ap.add_argument("--data-study", default="data_study")
a = ap.parse_args()
t0 = time.time()
os.makedirs(a.run, exist_ok=True)
out = {"vm": "assets", "status": "RUNNING", "timeline": [], "steps": {}}


def mark(w):
    out["timeline"].append({"t_min": round((time.time() - t0) / 60, 2), "what": str(w)[:400]})
    print(out["timeline"][-1], flush=True)
    json.dump(out, open(os.path.join(a.run, "study.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)


def left():
    return a.max_minutes - (time.time() - t0) / 60


import torch  # noqa: E402

from xl.study import assets as SA  # noqa: E402
from xl.study import train as T  # noqa: E402

p = json.load(open("runs/study/models/nllb.done"))
if not p.get("ok"):
    raise SystemExit("NLLB download failed")
mark(f"NLLB at {p['path']}")
tr = SA.NLLBTranslator(p["path"], device=a.device, bsz=64)
status = "DONE"
try:
    t = time.time()
    kw = dict(langs=["tr"], limit_per_kind=1) if a.dry else {}
    m = SA.build_nllb_assets(out_dir=a.data_study, device=a.device, translator=tr, log=mark, **kw)
    out["steps"]["nllb_assets"] = {"status": "done", "minutes": round((time.time() - t) / 60, 2),
                                  "summary": {k: m.get(k) for k in ("model", "commit", "partial", "kept", "dropped")}}
    mark("NLLB assets done")
except Exception as e:  # noqa: BLE001
    out["steps"]["nllb_assets"] = {"status": f"error: {e!r}", "traceback": traceback.format_exc()[-3000:]}
    status = f"ERROR nllb: {e!r}"
    mark(status)
try:
    SA.finalize(a.data_study, log=mark)
except Exception as e:  # noqa: BLE001
    out["steps"]["finalize"] = {"status": f"error: {e!r}", "traceback": traceback.format_exc()[-3000:]}
shutil.copytree(a.data_study, os.path.join(a.run, "data_study"), dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("ext", "raw", "dryrun"))
mark("data_study copied into the run dir")
if left() > (0 if a.dry else 12):
    try:
        t = time.time()
        tr.bsz = 128
        fwd = T.nllb_chunk_translator(tr)
        tok, model = tr.tok, tr.model

        def back(texts, lang):
            res = []
            tok.src_lang = T.CHUA_NLLB[lang]
            with torch.no_grad():
                for i in range(0, len(texts), tr.bsz):
                    enc = tok(texts[i:i + tr.bsz], return_tensors="pt", padding=True).to(a.device)
                    g = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(T.CHUA_NLLB["en"]),
                                       max_length=128, num_beams=4)
                    res += tok.batch_decode(g, skip_special_tokens=True)
            return res
        docs = T.chua_paragraphs(n=a.chua_docs) if a.chua_docs else None
        st = T.build_chua_corpus(os.path.join(a.run, "chua"), fwd, docs=docs, backtranslate=back)
        out["steps"]["chua_corpus"] = {"status": "done", "minutes": round((time.time() - t) / 60, 2), "stats": st}
        mark("Chua corpus done")
    except Exception as e:  # noqa: BLE001
        out["steps"]["chua_corpus"] = {"status": f"error: {e!r}", "traceback": traceback.format_exc()[-3000:]}
        mark(f"Chua corpus error: {e!r}")
else:
    out["steps"]["chua_corpus"] = {"status": "not run: time"}
out["status"] = status
out["minutes"] = round((time.time() - t0) / 60, 2)
mark("end")
open(os.path.join(a.run, "status.txt"), "w").write(status + "\n")
