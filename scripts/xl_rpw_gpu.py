"""Phase 1 final: Read-Point Writing (RPW) go/no-go (owner instruction 29 Dec 2026; DECISIONS_LOG 13:10 UTC). One GPU job.

Order (instruction section 5): P0 positive control -> W0 -> RPW-S1, RPW-S2 -> OCD-S1, DCD-S1, LEG-S1, OCD-S2, DCD-S2 ->
ablations A1..A4 (in the RPW setting with the higher FR+ZH ceiling recovery) -> free generation (W0, best RPW) -> JA/AR/KO.
Usage (repo root, VM):  python scripts/xl_rpw_gpu.py --max-minutes 320 [--resume] [--only RPW-S1]
Outputs (runs/rpw): rpw.json (all numbers), rows/<arm>.jsonl.gz (prediction rows), status.txt. Adapters: runs/rpw/states."""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import sys
import time
import traceback
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xl import config as C                                    # noqa: E402
from xl import dossier as D                                   # noqa: E402
from xl import metrics as M                                   # noqa: E402
from xl import phase1b as P                                   # noqa: E402
from xl import rpw as R                                       # noqa: E402
from xl.control import Ctx, Lock                              # noqa: E402
from xl.data import Assets, en_templates, load_facts          # noqa: E402
from xl.evaluate import items_for, run_facts                  # noqa: E402
from xl.health import belebele_sets, ppl                      # noqa: E402
from xl.modeling import greedy_batch, load_model, load_tokenizer, train_attention   # noqa: E402
from xl.writers import load_state, train_writer               # noqa: E402

LANGS7 = ["en", "de", "ru", "hi", "fr", "zh", "es"]
P0_LANGS = ["en", "de", "ru", "hi", "fr", "zh"]
CROSS = ["de", "ru", "hi", "fr", "zh"]
GEN_LANGS = ["en", "de", "ru", "hi", "fr", "zh"]
EXTRA = ["ja", "ar", "ko"]
PPL_LANGS = ["en", "de", "ru", "hi"]
B6_TPL = ["es", "ja", "ko"]                                    # templates from dossier B6 (NLLB); others from data/
TEACHER = {"en": 99.9, "de": 85.5, "ru": 74.5, "hi": 25.6, "fr": 84.6, "zh": 96.6, "es": 76.1}   # section 0, fixed
STATES = [("P1", "A"), ("P1", "B"), ("P2", "A"), ("P2", "B")]
MAIN_PLAN = [("W0", "S1"), ("RPW", "S1"), ("RPW", "S2"), ("OCD", "S1"), ("DCD", "S1"), ("LEG", "S1"),
             ("OCD", "S2"), ("DCD", "S2")]
ABL = ["A1_word", "A2_allblocks", "A3_onepos", "A4_t20"]
G3_LANGS = ["fr", "zh", "es", "hi"]
G = dict(p0=85.0, rec=40.0, diff_lo=10.0, g3=8.0, en=85.0, sup=2.0, fid=90.0, ppl=1.10, ppl_stop=2.0)
RESERVE = 15.0                                                 # minutes kept for free generation, gates and the copy
N_GEN = 50                                                     # changed facts per state for free generation


class HardStop(Exception):
    pass


def r1(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), 1)


def ci(rows, kind="paired"):
    b = M.boot_mean(M.entity_means(M.fact_values(rows, True, kind)), C.BOOT_DRAWS_DEV)
    return {"est": r1(b["est"]), "lo": r1(b["lo"]), "hi": r1(b["hi"]), "n_entities": b["n_entities"]}


def dci(b):
    return {"est": r1(b["est"]), "lo": r1(b["lo"]), "hi": r1(b["hi"])}


def load_assets(data: str, data_b6: str):
    labels = json.load(open(os.path.join(data, "labels.json"), encoding="utf-8"))
    extra = json.load(open(os.path.join(data_b6, "labels_b6.json"), encoding="utf-8"))
    for p in labels:
        for k in labels[p]:
            for l in ("es", "fr", "zh", "ja", "ar", "ko"):
                if not labels[p][k].get(l):
                    labels[p][k][l] = extra[p][k][l]
    tpl = {"en": en_templates()}
    for l in LANGS7[1:] + EXTRA:
        tpl[l] = json.load(open(os.path.join(data_b6 if l in B6_TPL else data, f"templates_{l}.json"), encoding="utf-8"))
    A = Assets(labels, tpl)
    return A, A.validate(langs=LANGS7 + EXTRA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/rpw")
    ap.add_argument("--data", default="data")
    ap.add_argument("--data-b6", default="data_b6")
    ap.add_argument("--parent", default="runs/xl_v2/jobs/parent__11bb2f9874/parent.json")
    ap.add_argument("--max-minutes", type=float, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--only", default="", help="regenerate one arm, e.g. RPW-S1 (no P0, no gates)")
    ap.add_argument("--model", default=C.MODEL_ID, help="engineering dry runs only (tiny CPU model)")
    ap.add_argument("--quick", type=int, default=0, help="dry run: entities per split")
    ap.add_argument("--steps", type=int, default=0, help="dry run: training steps per state")
    ap.add_argument("--t-star", type=int, default=R.T_STAR)
    ap.add_argument("--t-early", type=int, default=R.T_EARLY)
    ap.add_argument("--p0-layers", default="22,24")
    a = ap.parse_args()
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.join(a.run, "rows"), exist_ok=True)
    ctx = Ctx(a.run, a.data, "rpw", a.max_minutes, True, root)
    jpath = os.path.join(a.run, "rpw.json")
    out = json.load(open(jpath)) if a.resume and os.path.exists(jpath) else {}
    out.setdefault("arms", {})
    out.update(status="RUNNING", code=ctx.code, model=a.model, max_minutes=a.max_minutes, teacher_ceiling=TEACHER,
               gates_fixed=G, protocol="Phase 1 final RPW (owner instruction 29 Dec 2026)")
    out.setdefault("started", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
    out.setdefault("timeline", [])

    def save():
        tmp = jpath + ".tmp"
        json.dump(out, open(tmp, "w"), indent=1, default=float)
        os.replace(tmp, jpath)

    def status(s):
        open(os.path.join(a.run, "status.txt"), "w").write(s + "\n")

    def mark(what):
        out["timeline"].append({"t_min": round(ctx.minutes(), 2), "what": what})
        print(f"[{time.strftime('%H:%M:%S')}] {ctx.minutes():6.1f} min  {what}", flush=True)
        save()

    with Lock(os.path.join(a.run, "LOCK")):
        status("RUNNING")
        try:
            run(a, ctx, out, save, mark)
            if out.get("status") == "RUNNING":
                out["status"] = "DONE"
        except HardStop as e:
            out["status"] = f"HARDSTOP {e}"
        except Exception as e:                                  # noqa: BLE001
            out["status"] = f"ERROR {type(e).__name__}: {e}"
            out["traceback"] = traceback.format_exc()[-4000:]
        out["minutes"] = round(ctx.minutes(), 2)
        out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
        save()
        status(out["status"].split("\n")[0][:300])
        print("FINAL", out["status"][:300], flush=True)


def run(a, ctx, out, save, mark):
    tok = load_tokenizer(a.model)
    A, errs = load_assets(a.data, a.data_b6)
    out["asset_validate"] = errs[:20]
    if errs:
        raise RuntimeError(f"asset validation failed: {errs[:5]}")
    fpath = os.path.join(a.data, "facts_v2.jsonl")
    facts = {s: load_facts(fpath, s) for s in ("P1", "P2", "V")}
    if a.quick:
        for s in ("P1", "P2"):                                  # V (LEG descriptions and keep entities only) stays whole
            ents = sorted({f["entity"] for f in facts[s]})[:a.quick]
            facts[s] = [f for f in facts[s] if f["entity"] in ents]
    byid = {f["fact_id"]: f for s in facts for f in facts[s]}
    bsets = belebele_sets(a.data)
    kl = P.kl_texts(a.data)
    pm = load_model(a.model); pm.eval()
    if a.quick:                                                 # dry run: tiny random model, its own perplexity reference
        for l in bsets:
            bsets[l]["dec_docs"] = bsets[l]["dec_docs"][:4]
        parent_ref = {"dec": {w: {l: {"ppl": ppl(pm, tok, bsets[l]["dec_docs"])["ppl"]} for l in PPL_LANGS} for w in "AB"}}
    else:
        parent_ref = json.load(open(a.parent))
    nl = pm.config.num_hidden_layers
    out["n_layers"] = nl
    rows_all = {}                                               # arm key -> {"closed"|"supplied"|"cross"|"extra": {lang: rows}}
    mark("setup done")

    # ------------------------------------------------------------ P0 positive control
    if not a.only and "P0" not in out:
        out["P0"] = p0(a, tok, A, facts, byid, pm)
        mark("P0 done")
    if not a.only:
        top = f"method@{max(out['P0']['layers'])}"                  # block 24 in the real run
        g0 = {l: out["P0"]["recovery"][top][l] for l in ("de", "ru", "fr", "zh")}
        out["G0"] = {"variant": top, "recovery": g0, "pass": all(v is not None and v >= G["p0"] for v in g0.values())}
        save()
        if not out["G0"]["pass"] and not a.quick:                # dry runs (tiny random model) continue past G0
            out["verdict"] = "INVALID"
            out["status"] = "INVALID (G0 failed)"
            return

    # ------------------------------------------------------------ shared preparation (parent)
    prep = {}

    def tlabels(s, w):
        k = f"{s}{w}"
        if k not in prep.setdefault("tl", {}):
            prep["tl"][k] = {l: R.teacher_labels(pm, tok, facts[s], A, w, l) for l in ("de", "ru")}
            out.setdefault("teacher_labels", {})[k] = {
                l: {"n": len(v), "gold_match_pct": r1(100 * np.mean([x["gold_match"] for x in v.values()]))}
                for l, v in prep["tl"][k].items()}
        return prep["tl"][k]

    def leg_prep():
        if "leg" not in prep:
            by_rel = {}
            for f in facts["V"]:
                by_rel.setdefault(f["relation"], []).append(f)
            one = {r: v[0] for r, v in by_rel.items()}
            desc = R.leg_descriptions(pm, tok, one)
            t = a.t_star
            pools = sorted({f["pool"] for f in byid.values()})
            conc = P.concept_vectors(pm, tok, A, pools, [t], langs=["en"])
            prep["leg"] = {"desc": desc, "conc": {k: v["en"] for k, v in conc[t].items()},
                           "others": {r: [f for f in v[1:]] for r, v in by_rel.items()}}
            out["leg_descriptions"] = desc
            save()
        return prep["leg"]

    def mech_ref(s, w):
        k = f"{s}{w}"
        if k not in prep.setdefault("mech", {}):
            Fc = [f for f in facts[s] if f["changed"]]
            d = {}
            for l in ("en", "ru"):
                cl = [it for it in items_for(Fc, A, tok, w, l, l, "heldout", "closed") if it["template"] == 0]
                te = [it for it in D.teacher_items(Fc, A, tok, w, l, "heldout") if it["template"] == 0]
                d[l] = {"items": cl, "parent": D.capture_final(pm, tok, cl, range(nl)).float().cpu(),
                        "teacher": D.capture_final(pm, tok, te, range(nl)).float().cpu()}
            prep["mech"][k] = d
        return prep["mech"][k]

    # ------------------------------------------------------------ arms
    def est_minutes(setting):
        done = [v.get("minutes") for k, v in out["arms"].items() if v.get("setting") == setting and v.get("minutes")]
        if done:
            return max(done)
        s1 = [v.get("minutes") for v in out["arms"].values() if v.get("setting") == "S1" and v.get("minutes")]
        return (max(s1) * 1.7 if setting == "S2" and s1 else 25.0)

    def arm(base, setting):
        key = "W0" if base == "W0" else f"{base}-{setting}"
        rec = out["arms"].setdefault(key, {"setting": setting, "states": {}})
        rows = rows_all.setdefault(key, load_rows(a.run, key) if a.resume else empty_rows())
        if rec.get("complete"):
            return key
        if not a.only and ctx.remaining() < est_minutes(setting) + RESERVE:
            rec["skipped"] = f"time ({ctx.remaining():.1f} min left < estimate {est_minutes(setting):.1f} + reserve {RESERVE})"
            mark(f"{key} SKIPPED (time)")
            return None
        t0 = time.time()
        spec = None if base == "W0" else R.arm_spec(base, nl, a.t_star, a.t_early)
        rec["spec"] = spec
        steps = a.steps or (150 if base == "W0" else R.STEPS[setting])
        leg = leg_prep() if base == "LEG" else None
        if base != "W0" and "smoke" not in rec:
            s, w = STATES[0]
            lg = R.train_arm(base, spec, setting, facts[s], w, s, tok, A, None, kl,
                             tlabels=tlabels(s, w) if setting == "S2" else None, leg=leg, steps=min(20, steps),
                             model_id=a.model)
            rec["smoke"] = {"status": lg["status"], "s_per_step": lg.get("s_per_step"), "last": lg["steps"][-1:],
                            "data": lg.get("data")}
            if lg["status"] == "nonfinite":
                raise HardStop(f"non-finite loss in the 20-step smoke test of {key}: {lg.get('nonfinite')}")
            mark(f"{key} smoke ok ({lg.get('s_per_step')} s/step)")
        for s, w in STATES:
            sw = f"{s}{w}"
            if sw in rec["states"] and rec["states"][sw].get("eval"):
                continue
            path = os.path.join(a.run, "states", key, sw)
            if base == "W0":
                with train_attention():
                    lg = train_writer("lora", C.WRITERS["lora"], facts[s], w, tok, os.path.join(a.run, "states", key, sw + "_tw"),
                                      R.LR, s, stop_step=steps, should_stop=ctx.should_stop, model_id=a.model, only_final=True)
                if lg["status"] == "ok":
                    path = os.path.join(a.run, "states", key, sw + "_tw", f"step{steps:05d}")
                    lg["path"] = path
                    lg["sha256"] = {n: R.sha256_file(os.path.join(path, n)) for n in sorted(os.listdir(path))
                                    if os.path.isfile(os.path.join(path, n))}
                lg.pop("ckpts", None)
            else:
                lg = R.train_arm(base, spec, setting, facts[s], w, s, tok, A, path, kl,
                                 tlabels=tlabels(s, w) if setting == "S2" else None, leg=leg, steps=steps,
                                 model_id=a.model, should_stop=ctx.should_stop)
                ex_tot = sum(lg["data"]["total"].values())
                ex_drop = sum(lg["data"]["dropped"].values())
                lg["dropped_pct"] = r1(100 * ex_drop / max(1, ex_tot))
                if ex_drop >= 0.01 * ex_tot:
                    raise RuntimeError(f"{key} {sw}: {ex_drop}/{ex_tot} aligned items mismatch (>= 1%)")
            if lg["status"] == "nonfinite":
                raise HardStop(f"non-finite {key} {sw}: {lg.get('nonfinite') or lg.get('nonfinite_step')}")
            rec["states"][sw] = {"train": lg,
                                 "regen_cmd": f"python scripts/xl_rpw_gpu.py --run runs/rpw_regen --max-minutes 90 --only {key}"}
            if lg["status"] != "ok":
                rec["incomplete"] = f"{sw}: {lg['status']}"
                mark(f"{key} {sw} stopped: {lg['status']}")
                return None
            m, _ = load_state("lora", lg["path"], a.model)
            m.eval()
            ev, er = eval_state(m, tok, A, facts[s], w, bsets, parent_ref, LANGS7)
            for c in er:
                for l, rr in er[c].items():
                    rows[c].setdefault(l, []).extend(rr)
            ref = mech_ref(s, w)
            ev["mech"] = {}
            for l in ("en", "ru"):
                st = D.capture_final(m, tok, ref[l]["items"], range(nl)).float().cpu()
                ev["mech"][l] = [round(float(x), 3) for x in
                                 D.cosine(st - ref[l]["parent"], ref[l]["teacher"] - ref[l]["parent"]).mean(0).tolist()]
            rec["states"][sw]["eval"] = ev
            del m
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
            save_rows(a.run, key, rows)
            bad = {l: v for l, v in ev["ppl_ratio"].items() if not math.isfinite(v) or v > G["ppl_stop"]}
            mark(f"{key} {sw} done: EN held-out {ev['en_heldout']}, ppl {ev['ppl_ratio']}")
            if bad:
                raise HardStop(f"perplexity above x{G['ppl_stop']} in {key} {sw}: {bad}")
        rec["summary"] = summarize(rows, rows_all.get("W0"), out["arms"].get("W0", {}).get("summary"), rec)
        rec["minutes"] = round((time.time() - t0) / 60, 2)
        rec["complete"] = True
        mark(f"{key} complete ({rec['minutes']} min)")
        return key

    if a.only:
        base, setting = (a.only.split("-") + ["S1"])[:2] if a.only != "W0" else ("W0", "S1")
        arm(base, setting)
        return

    done = {}
    for base, setting in MAIN_PLAN:
        done[(base, setting)] = arm(base, setting)
    rp = {st: out["arms"].get(f"RPW-{st}", {}) for st in ("S1", "S2")}

    def frzh(st):
        s = rp[st].get("summary", {}).get("recovery", {})
        v = [s.get(l) for l in ("fr", "zh")]
        return float(np.mean(v)) if all(x is not None for x in v) else -1e9
    abl_set = "S2" if frzh("S2") > frzh("S1") else "S1"
    out["ablation_setting"] = {"setting": abl_set, "fr_zh_recovery": {st: r1(frzh(st)) for st in ("S1", "S2")}}
    save()
    for ab in ABL:
        arm(ab, abl_set)
    best = f"RPW-{abl_set}"
    out["best_rpw"] = best

    # ------------------------------------------------------------ free generation, extra languages
    for key in ("W0", best):
        if not out["arms"].get(key, {}).get("complete"):
            continue
        if ctx.remaining() < 6:
            out.setdefault("skipped", []).append(f"free generation {key} (time)")
            continue
        out.setdefault("freegen", {})[key] = freegen(out["arms"][key], tok, A, facts, a.model)
        mark(f"free generation {key} done")
    for key in ("W0", best):
        if not out["arms"].get(key, {}).get("complete"):
            continue
        if ctx.remaining() < 6:
            out.setdefault("skipped", []).append(f"JA/AR/KO {key} (time)")
            continue
        out.setdefault("extra_langs", {})[key] = extra_langs(out["arms"][key], tok, A, facts, a.model)
        mark(f"JA/AR/KO {key} done")

    # ------------------------------------------------------------ gates
    out["gates"] = gates(out, rows_all)
    out["verdict"] = out["gates"]["verdict"]
    mark(f"gates: {out['verdict']}")


# ---------------------------------------------------------------- pieces
def empty_rows():
    return {"closed": {}, "supplied": {}, "cross": {}}


def save_rows(run, key, rows):
    p = os.path.join(run, "rows", f"{key}.jsonl.gz")
    with gzip.open(p + ".tmp", "wt", encoding="utf-8") as fh:
        for c, d in rows.items():
            for l, rr in d.items():
                for r in rr:
                    fh.write(json.dumps({"cond": c, "lang": l, **r}) + "\n")
    os.replace(p + ".tmp", p)


def load_rows(run, key):
    rows = empty_rows()
    p = os.path.join(run, "rows", f"{key}.jsonl.gz")
    if os.path.exists(p):
        for line in gzip.open(p, "rt", encoding="utf-8"):
            r = json.loads(line)
            rows[r.pop("cond")].setdefault(r.pop("lang"), []).append(r)
    return rows


SLIM = ("fact_id", "entity", "relation", "changed", "world", "template", "gold", "pred", "correct")


def slim(rows, extra=()):
    return [{k: r[k] for k in SLIM + tuple(extra) if k in r} for r in rows]


def eval_state(m, tok, A, F, w, bsets, parent_ref, langs):
    rows = {"closed": {}, "supplied": {}, "cross": {}}
    for l in langs:
        items = items_for(F, A, tok, w, l, l, "heldout", "closed")
        rows["closed"][l] = slim(R.score_union(m, tok, D.add_en_cands(items, A, tok, F)), ("is_target", "differs"))
    for l in R.SUP_LANGS:
        rows["supplied"][l] = slim(run_facts(m, tok, F, A, w, l, l, "heldout", "context"))
    for l in CROSS:
        rows["cross"][l] = slim(run_facts(m, tok, F, A, w, l, "en", "heldout"))
    ev = {"en_heldout": r1(100 * float(np.mean([r["correct"] for r in rows["closed"]["en"]]))),
          "ppl_ratio": {l: round(ppl(m, tok, bsets[l]["dec_docs"])["ppl"] / parent_ref["dec"][w][l]["ppl"], 4)
                        for l in PPL_LANGS}}
    return ev, rows


def fidelity(rows):
    v = [r["is_target"] for r in rows if r["changed"] and r.get("differs")]
    return {"pct": r1(100 * float(np.mean(v))) if v else None, "n": len(v)}


def summarize(rows, w0_rows, w0_sum, rec):
    s = {"closed": {}, "acc_A": {}, "acc_B": {}, "fidelity": {}, "supplied": {}, "cross": {}, "recovery": {}, "diff_w0": {}}
    for l, rr in rows["closed"].items():
        s["closed"][l] = ci(rr)
        s["acc_A"][l] = r1(M.rate(rr, True, "acc_A"))
        s["acc_B"][l] = r1(M.rate(rr, True, "acc_B"))
        s["fidelity"][l] = fidelity(rr)
        if w0_sum is not None and l in TEACHER and w0_rows is not None:
            s["recovery"][l] = r1(R.recovery(s["closed"][l]["est"], w0_sum["closed"][l]["est"], TEACHER[l]))
            s["diff_w0"][l] = dci(M.paired_diff(rr, w0_rows["closed"][l], draws=C.BOOT_DRAWS_DEV))
    for l, rr in rows["supplied"].items():
        s["supplied"][l] = ci(rr)
    for l, rr in rows["cross"].items():
        s["cross"][l] = ci(rr)
    evs = [v["eval"] for v in rec["states"].values() if v.get("eval")]
    s["en_heldout"] = r1(np.mean([e["en_heldout"] for e in evs]))
    s["ppl_ratio_max"] = {l: max(e["ppl_ratio"][l] for e in evs) for l in PPL_LANGS}
    s["ppl_ratio_mean"] = {l: round(float(np.mean([e["ppl_ratio"][l] for e in evs])), 4) for l in PPL_LANGS}
    s["mech"] = {l: [round(float(np.mean([e["mech"][l][b] for e in evs])), 3) for b in range(len(evs[0]["mech"][l]))]
                 for l in ("en", "ru")}
    return s


def p0(a, tok, A, facts, byid, pm):
    Ls = [int(x) for x in a.p0_layers.split(",")]
    Fall = facts["P1"] + facts["P2"]
    sub = D.subset_entities(Fall) if not a.quick else {f["entity"] for f in Fall}
    Fs = [f for f in Fall if f["entity"] in sub]
    recs, items, dropped = [], [], Counter()
    for l in P0_LANGS:
        for w in ("A", "B"):
            cl = items_for(Fs, A, tok, w, l, l, "heldout", "closed")
            te = D.teacher_items(Fs, A, tok, w, l, "heldout")
            for itc, itt in zip(cl, te):
                if itc["template"] != 0:
                    continue
                assert itc["fact_id"] == itt["fact_id"] and itc["template"] == itt["template"] and itc["world"] == itt["world"]
                f = byid[itc["fact_id"]]
                q = R.questions(f, A, l, "heldout")[0]
                q0, e = R.anchors(tok, q, A.instruction(l), "eval", f["entity"], itc["prompt"])
                d = len(itt["prompt"]) - len(itc["prompt"])
                if itt["prompt"][q0 + d:] != itc["prompt"][q0:]:
                    dropped[l] += 1
                    continue
                k = len(items)
                items.append(itc)
                for c in itc["cands"]:
                    recs.append(dict(S=itc["prompt"], T=itt["prompt"], cand=c, e=e, q0=q0, d=d, item=k))
    t0 = time.time()
    sc = R.p0_scores(pm, tok, recs, Ls)
    res = {"layers": Ls, "n_items": len(items), "dropped": dict(dropped), "minutes": round((time.time() - t0) / 60, 2),
           "acc": {}, "paired": {}, "recovery": {}}
    by_item = {}
    for i, r in enumerate(recs):
        by_item.setdefault(r["item"], []).append(i)
    for name, v in sc.items():
        rows = {}
        for k, it in enumerate(items):
            idx = by_item[k]
            pred = it["sem"][int(torch.argmax(v[idx]))]
            rows.setdefault(it["q_lang"], []).append({"fact_id": it["fact_id"], "entity": it["entity"],
                                                      "changed": it["changed"], "world": it["world"],
                                                      "template": it["template"], "correct": pred == it["gold"]})
        res["acc"][name] = {l: r1(100 * float(np.mean([x["correct"] for x in rr]))) for l, rr in rows.items()}
        res["paired"][name] = {l: r1(M.rate(rr, True, "paired")) for l, rr in rows.items()}
    for name in sc:
        if name in ("closed", "teacher"):
            continue
        res["recovery"][name] = {l: r1(R.recovery(res["acc"][name][l], res["acc"]["closed"][l], res["acc"]["teacher"][l]))
                                 for l in res["acc"]["closed"]}
    return res


def freegen(rec, tok, A, facts, model_id):
    res = {}
    for sw, st in rec["states"].items():
        s, w = sw[:2], sw[2]
        Fc = sorted([f for f in facts[s] if f["changed"]], key=lambda f: f["fact_id"])[:N_GEN]
        m, _ = load_state("lora", st["train"]["path"], model_id); m.eval()
        for l in GEN_LANGS:
            items = [it for it in items_for(Fc, A, tok, w, l, l, "heldout", "closed") if it["template"] == 0]
            outs = greedy_batch(m, tok, [it["prompt"] for it in items], max_new_tokens=12)
            byf = {f["fact_id"]: f for f in Fc}
            for it, o in zip(items, outs):
                f = byf[it["fact_id"]]
                gold = {R.norm_text(x) for x in [A.canonical(f["pool"], it["gold"], l)] + A.aliases(f["pool"], it["gold"], l)}
                res.setdefault(l, []).append({"fact_id": it["fact_id"], "world": w, "out": o,
                                              "em": R.norm_text(o) in gold, "script": R.in_target_script(o, l)})
        del m
    return {l: {"n": len(v), "exact_match_pct": r1(100 * np.mean([x["em"] for x in v])),
                "target_script_pct": r1(100 * np.mean([x["script"] for x in v])), "examples": v[:6]}
            for l, v in res.items()}


def extra_langs(rec, tok, A, facts, model_id):
    rows = {}
    for sw, st in rec["states"].items():
        s, w = sw[:2], sw[2]
        m, _ = load_state("lora", st["train"]["path"], model_id); m.eval()
        for l in EXTRA:
            items = items_for(facts[s], A, tok, w, l, l, "heldout", "closed")
            rows.setdefault(l, []).extend(slim(R.score_union(m, tok, D.add_en_cands(items, A, tok, facts[s])),
                                               ("is_target", "differs")))
        del m
    return {l: {"closed": ci(rr), "fidelity": fidelity(rr)} for l, rr in rows.items()}


def gates(out, rows_all):
    arms = out["arms"]
    w0 = arms.get("W0", {}).get("summary")
    res = {"G0": out.get("G0"), "settings": {}}
    for st in ("S1", "S2"):
        key = f"RPW-{st}"
        rp = arms.get(key, {})
        if not rp.get("complete") or w0 is None:
            res["settings"][st] = {"evaluable": False}
            continue
        s = rp["summary"]
        g1 = {l: {"recovery": s["recovery"][l], "diff_w0_lo": s["diff_w0"][l]["lo"],
                  "pass": s["recovery"][l] is not None and s["recovery"][l] >= G["rec"] and s["diff_w0"][l]["lo"] >= G["diff_lo"]}
              for l in ("de", "ru")}
        g2 = {l: {"recovery": s["recovery"][l], "pass": s["recovery"][l] is not None and s["recovery"][l] >= G["rec"]}
              for l in ("fr", "zh")}
        bases = [b for b in (f"OCD-{st}", f"DCD-{st}", "LEG-S1" if st == "S1" else None)
                 if b and arms.get(b, {}).get("complete")]
        if bases:
            means = {b: float(np.mean([arms[b]["summary"]["closed"][l]["est"] for l in G3_LANGS])) for b in bases}
            bmax = max(means, key=means.get)
            md = dci(M.macro_diff([(rows_all[key]["closed"][l], rows_all[bmax]["closed"][l]) for l in G3_LANGS],
                                  draws=C.BOOT_DRAWS_DEV))
            g3 = {"baselines": {b: r1(v) for b, v in means.items()}, "max_baseline": bmax, "diff": md,
                  "pass": md["est"] >= G["g3"] and md["lo"] > 0}
        else:
            g3 = {"pass": False, "note": "no baseline completed in this setting"}
        g4 = {"en_heldout": {"value": s["en_heldout"], "pass": s["en_heldout"] >= G["en"]},
              "supplied": {l: {"value": s["supplied"][l]["est"], "w0": w0["supplied"][l]["est"],
                               "pass": s["supplied"][l]["est"] >= w0["supplied"][l]["est"] - G["sup"]} for l in R.SUP_LANGS},
              "fidelity": {l: {"value": s["fidelity"][l]["pct"],
                               "pass": s["fidelity"][l]["pct"] is not None and s["fidelity"][l]["pct"] >= G["fid"]}
                           for l in ("de", "ru", "fr", "zh")},
              "ppl": {l: {"value": s["ppl_ratio_max"][l], "pass": s["ppl_ratio_max"][l] <= G["ppl"]} for l in PPL_LANGS}}
        p1 = all(x["pass"] for x in g1.values())
        p2 = all(x["pass"] for x in g2.values())
        p4 = g4["en_heldout"]["pass"] and all(x["pass"] for k in ("supplied", "fidelity", "ppl") for x in g4[k].values())
        res["settings"][st] = {"evaluable": True, "G1": {"pass": p1, **g1}, "G2": {"pass": p2, **g2},
                               "G3": g3, "G4": {"pass": p4, **g4}}
    ok = [st for st, v in res["settings"].items() if v.get("evaluable")]
    go = [st for st in ok if res["settings"][st]["G1"]["pass"] and res["settings"][st]["G4"]["pass"]]
    strong = [st for st in go if res["settings"][st]["G2"]["pass"] and res["settings"][st]["G3"]["pass"]]
    if not (out.get("G0") or {}).get("pass"):
        v = "INVALID"
    elif strong:
        v = "STRONG GO"
    elif go:
        v = "GO"
    else:
        v = "NO-GO"
    res.update(verdict=v, go_settings=go, strong_go_settings=strong)
    return res


if __name__ == "__main__":
    main()
