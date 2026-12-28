"""Gear 0b on the GPU (no training): select held-out phrasings on SEL, confirm on CONF, by the rules logged in
reports/DECISIONS_LOG.md ("Gear 0a and Gear 0b rules") BEFORE this script ever ran.
  python scripts/xl_gear0b_gpu.py --max-minutes 12                  # selection + confirmation, writes data/templates_ru.json
  python scripts/xl_gear0b_gpu.py --max-minutes 10 --model Qwen/Qwen2.5-1.5B-Instruct --confirm-only   # failure follow-up
Writes runs/xl_v2/gear0b[_<tag>].json (status PASS / FAIL / INCOMPLETE) and the per-record rows."""
import argparse, hashlib, json, os, shutil, sys, threading, time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xl import config as C  # noqa: E402
from xl import metrics as M  # noqa: E402
from xl.data import Assets, load_facts, sha256_file  # noqa: E402
from xl.evaluate import items_for, score_items  # noqa: E402
from xl.modeling import load_model, load_tokenizer  # noqa: E402

LANGS, GATED, RELS = ["en", "de", "ru", "hi"], ["en", "ru", "hi"], ["hq_country", "founding_city", "founding_year",
                                                                    "sport", "logo_color", "mascot"]
ACC_MIN, GAP_MAX, KEEP = 90.0, 10.0, 2
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--run", default="runs/xl_v2")
ap.add_argument("--max-minutes", type=float, required=True)
ap.add_argument("--model", default=C.MODEL_ID)
ap.add_argument("--confirm-only", action="store_true", help="use the templates already in data/ (no selection)")
ap.add_argument("--limit", type=int, default=0, help="smoke test only: first N facts of each split")
a = ap.parse_args()
assert 0 < a.max_minutes <= 12
T0 = time.time()
tag = "" if a.model == C.MODEL_ID else "_" + a.model.split("/")[-1]
os.makedirs(a.run, exist_ok=True)
OUT = os.path.join(a.run, f"gear0b{tag}.json")


def save(obj):
    tmp = OUT + ".tmp"
    json.dump(obj, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    os.replace(tmp, OUT)


def watchdog():
    while True:
        time.sleep(5)
        if time.time() - T0 > 60 * a.max_minutes:
            save({"status": "INCOMPLETE", "reason": f"time cap {a.max_minutes} min reached", "model": a.model})
            print("WATCHDOG: time cap reached", flush=True)
            os._exit(3)


threading.Thread(target=watchdog, daemon=True).start()
if a.model == C.MODEL_ID:
    rev = C.MODEL_REV                                     # pinned; bf16 body + FP32 head (as in Gate A)
elif os.path.isdir(a.model):
    rev = "local"                                         # smoke tests
else:
    from huggingface_hub import snapshot_download
    rev = os.path.basename(snapshot_download(a.model))
tok = load_tokenizer(a.model, revision=None if rev == "local" else rev)
model = load_model(a.model, revision=None if rev == "local" else rev).eval()
CUDA = torch.cuda.is_available()
facts_path = os.path.join(a.data, "facts_v2.jsonl")
SEL, CONF = load_facts(facts_path, "SEL"), load_facts(facts_path, "CONF")
assert len(SEL) == 400 and len(CONF) == 600, (len(SEL), len(CONF))
if a.limit:
    SEL, CONF = SEL[:a.limit], CONF[:a.limit]
    print("SMOKE TEST: limited facts; the result is not a Gear 0b decision", flush=True)
res = {"model": a.model, "model_rev": rev, "rules": "reports/DECISIONS_LOG.md, 28 Dec 2026, Gear 0a and Gear 0b rules",
       "n_SEL_facts": len(SEL), "n_CONF_facts": len(CONF)}
rows_out = open(os.path.join(a.run, f"gear0b{tag}_rows.jsonl"), "w", encoding="utf-8")


def score(assets, facts, lang, cond="context", label=""):
    rows = []
    for w in "AB":
        its = items_for(facts, assets, tok, w, lang, lang, "heldout", cond)
        with torch.no_grad():
            rows += score_items(model, tok, its)
    for r in rows:
        rows_out.write(json.dumps(dict(r, phase=label), ensure_ascii=False) + "\n")
    return rows


def acc(rows, world=None):
    rs = [r for r in rows if world is None or r["world"] == world]
    return 100 * sum(r["correct"] for r in rs) / max(1, len(rs))


# ---- selection on SEL (Russian only: EN, DE and HI pools hold exactly 2 phrasings, kept without scoring) ----
tpl_path = os.path.join(a.data, "templates_ru.json")
if not a.confirm_only:
    t_sel = time.time()
    orig = json.load(open(tpl_path, encoding="utf-8"))
    pool = json.load(open(os.path.join(a.data, "templates_ru_pool_g0b.json"), encoding="utf-8"))
    sel_rep, new_tpl = {}, json.loads(json.dumps(orig))
    for l in ("en", "de", "hi"):
        t = json.load(open(os.path.join(a.data, f"templates_{l}.json"), encoding="utf-8")) if l != "en" else None
        if t is not None:
            assert all(len(t[r]["questions_heldout"]) == KEEP for r in RELS), l
    for rel in RELS:
        cands = pool[rel]["old"] + pool[rel]["new"]
        assert cands[:len(orig[rel]["questions_heldout"])] == orig[rel]["questions_heldout"]
        A = Assets.load(a.data)
        A.templates["ru"][rel]["questions_heldout"] = list(cands)
        A._split_cache.clear()
        fr = [f for f in SEL if f["relation"] == rel]
        rows = score(A, fr, "ru", label=f"SEL:{rel}")
        per = []
        for i, q in enumerate(cands):
            rs = [r for r in rows if r["template"] == i]
            per.append({"pos": i, "q": q, "source": "old" if i < len(pool[rel]["old"]) else "new",
                        "acc": round(acc(rs), 2), "acc_A": round(acc(rs, "A"), 2), "acc_B": round(acc(rs, "B"), 2),
                        "n_rows": len(rs)})
        ranked = sorted(per, key=lambda p: (-p["acc"], p["pos"]))          # ties -> earlier pool position
        keep = sorted(p["pos"] for p in ranked[:KEEP])
        new_tpl[rel]["questions_heldout"] = [cands[i] for i in keep]
        new_tpl[rel]["questions_robust"] = [q for i, q in enumerate(cands) if i not in keep and per[i]["source"] == "old"]
        sel_rep[rel] = {"n_facts": len(fr), "candidates": per, "selected": [cands[i] for i in keep],
                        "robust": new_tpl[rel]["questions_robust"]}
    shutil.copy(tpl_path, os.path.join(a.data, "templates_ru_pre_g0b.json"))
    json.dump(new_tpl, open(tpl_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    res["selection"] = sel_rep
    res["selection_minutes"] = round((time.time() - t_sel) / 60, 2)
    res["templates_ru_sha256"] = {"before": sha256_file(os.path.join(a.data, "templates_ru_pre_g0b.json")),
                                  "after": sha256_file(tpl_path)}
    man_p = os.path.join(a.data, "manifest.json")
    man = json.load(open(man_p))
    man["files"]["templates_ru.json"] = res["templates_ru_sha256"]["after"]
    man["gear0b"] = {"templates_ru_before": res["templates_ru_sha256"]["before"], "selected": {r: sel_rep[r]["selected"] for r in RELS}}
    json.dump(man, open(man_p, "w"), indent=1)
    save(dict(res, status="RUNNING"))

# ---- confirmation on CONF with the selected phrasings (fresh asset load from disk) ----
A = Assets.load(a.data)
errs = A.validate()
assert not errs, errs
t_conf = time.time()
rows = {l: score(A, CONF, l, label="CONF") for l in LANGS}
checks, conf = [], {}
for l in LANGS:
    r = rows[l]
    ea = M.boot_mean(M.entity_means(M.fact_values(r, None, "acc_A")), C.BOOT_DRAWS_DEV)
    eb = M.boot_mean(M.entity_means(M.fact_values(r, None, "acc_B")), C.BOOT_DRAWS_DEV)
    pc = M.boot_mean(M.entity_means(M.fact_values(r, True, "paired")), C.BOOT_DRAWS_DEV)
    conf[l] = {"acc_A": ea, "acc_B": eb, "acc_A_rows": round(acc(r, "A"), 2), "acc_B_rows": round(acc(r, "B"), 2),
               "paired_changed": pc, "both_correct_unchanged": M.rate(r, False, "paired"),
               "per_relation": {rel: {w: round(acc([x for x in r if x["relation"] == rel], w), 2) for w in "AB"} for rel in RELS},
               "per_template": {f"{rel}#{t}": round(acc([x for x in r if x["relation"] == rel and x["template"] == t]), 2)
                                for rel in RELS for t in range(KEEP)},
               "n_rows": len(r)}
    if l in GATED:
        for w, e in (("A", ea), ("B", eb)):
            ok, solid = e["est"] >= ACC_MIN, e["lo"] >= ACC_MIN
            checks.append({"check": f"{l}/supplied_acc_{w}", "est": round(e["est"], 2), "ci": [round(e["lo"], 2), round(e["hi"], 2)],
                           "threshold": f">= {ACC_MIN}", "status": "PASS" if solid else ("INCOMPLETE" if ok else "FAIL")})
for l in ("ru", "hi"):
    g = M.paired_diff(rows["en"], rows[l])
    conf[l]["gap_en_minus_this_paired_changed"] = g
    ok, solid = g["est"] <= GAP_MAX, g["hi"] <= GAP_MAX
    checks.append({"check": f"{l}/en_minus_{l}_paired_supplied_gap", "est": round(g["est"], 2), "ci": [round(g["lo"], 2), round(g["hi"], 2)],
                   "threshold": f"<= {GAP_MAX}", "status": "PASS" if solid else ("INCOMPLETE" if ok else "FAIL")})
g = M.paired_diff(rows["en"], rows["de"])
conf["de"]["gap_en_minus_this_paired_changed"] = g                      # reported, never gated
# robustness suite: the old weak Russian phrasings that were not selected (reported only)
tpl = json.load(open(tpl_path, encoding="utf-8"))
if any(tpl[r].get("questions_robust") for r in RELS):
    B = Assets.load(a.data)
    for rel in RELS:
        if tpl[rel].get("questions_robust"):
            B.templates["ru"][rel]["questions_heldout"] = list(tpl[rel]["questions_robust"])
    B._split_cache.clear()
    fr = [f for f in CONF if tpl[f["relation"]].get("questions_robust")]
    rr = score(B, fr, "ru", label="CONF:robust")
    conf["ru_robust"] = {"acc_A": round(acc(rr, "A"), 2), "acc_B": round(acc(rr, "B"), 2),
                         "per_phrasing": {tpl[rel]["questions_robust"][t]: round(acc([x for x in rr if x["relation"] == rel and x["template"] == t]), 2)
                                          for rel in RELS for t in range(len(tpl[rel].get("questions_robust", [])))}}
res["confirmation"] = conf
res["checks"] = checks
res["confirmation_minutes"] = round((time.time() - t_conf) / 60, 2)
st = [c["status"] for c in checks]
res["status"] = "FAIL" if "FAIL" in st else ("INCOMPLETE" if "INCOMPLETE" in st else "PASS")
# cost probe for a model change (reported; the 1.5B follow-up compares this against the 0.5B number)
x = torch.randint(100, 1000, (32, 96) if CUDA else (2, 16), device=next(model.parameters()).device)
for p in model.parameters():
    p.requires_grad_(True)
sync = torch.cuda.synchronize if CUDA else (lambda: None)
for i in range(4):                                       # first step is warm-up
    if i == 1:
        sync(); t = time.time()
    out = model(input_ids=x, labels=x)
    out.loss.backward()
sync()
res["train_step_s_batch32_len96"] = round((time.time() - t) / 3, 4)
model.zero_grad(set_to_none=True)
for p in model.parameters():
    p.requires_grad_(False)
res["n_params_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
res["scoring_seconds_conf"] = round(time.time() - t_conf, 1)
res["minutes_total"] = round((time.time() - T0) / 60, 2)
if a.limit:
    res["status"] = "SMOKE_" + res["status"]
save(res)
rows_out.close()
print(json.dumps({"status": res["status"], "checks": checks, "minutes": res["minutes_total"]}, indent=1, ensure_ascii=False))
sys.exit(0 if res["status"] == "PASS" else 2)
