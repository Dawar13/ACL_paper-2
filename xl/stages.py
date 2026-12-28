"""Stage 1 (LoRA + full FT premise), Stage 2 (adapter writer), Stage 3 (readers + cross-method)."""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from . import config as C
from . import gates as G
from . import metrics as M
from .control import Ctx
from .data import Assets, load_facts
from .evaluate import run_facts, run_generation
from .health import belebele_sets, compare, health, mcq, ppl
from .modeling import load_model, load_tokenizer
from .writers import load_state, train_writer


class Env:
    def __init__(self, ctx: Ctx, assets: Optional[Assets] = None, tok=None, model_id: str = C.MODEL_ID):
        self.ctx = ctx
        self.model_id = model_id
        self.tok = tok or load_tokenizer(model_id)
        self.assets = assets or Assets.load(ctx.data_dir)
        self.facts_path = os.path.join(ctx.data_dir, "facts_v2.jsonl")
        self.bsets = belebele_sets(ctx.data_dir)
        fc = os.path.join(ctx.run_dir, "forecast.json")      # scoring path chosen by profile (both give the same numbers)
        if os.path.exists(fc):
            import xl.modeling as XM
            XM.SHARE_PREFIX = bool(json.load(open(fc)).get("share_prefix", True))

    def facts(self, split):
        return load_facts(self.facts_path, split)

    def gen_subset(self, split):
        fs = sorted([f for f in self.facts(split) if f["changed"]], key=lambda f: f["fact_id"])
        return fs[:C.GEN_SUBSET]


def _free():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _timed(ctx, name):
    class T:
        def __enter__(s):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            s.t = time.time(); return s

        def __exit__(s, *a):
            ctx.cost(name, (time.time() - s.t) / 60)
    return T()


# ---------------- parent ----------------
def parent_eval(env: Env) -> Dict:
    ctx, tok, A = env.ctx, env.tok, env.assets
    d = ctx.job_dir("parent", {"model": env.model_id, "split": "D"})
    if Ctx.done(d):
        return json.load(open(os.path.join(d, "parent.json")))
    with _timed(ctx, "parent"):
        model = load_model(env.model_id)
        D = env.facts("D")
        out = {"dec": {}, "dec2": {}, "alarm": {}, "alarm_verify": {}, "facts": {}, "conflict": {}}
        for w in ("A", "B"):
            out["dec"][w] = health(model, tok, A, env.bsets, D[:200], w, "dec")       # context controls: facts 0-199
            out["dec2"][w] = health(model, tok, A, env.bsets, D[200:], w, "dec2")     # second batch: facts 200-399
            out["alarm"][w] = health(model, tok, A, env.bsets, D[:32], w, "alarm")
            out["alarm_verify"][w] = _alarm_verify_health(model, env, D, w)
        rows = []
        for l in C.LANGS:
            for w in ("A", "B"):
                rows += run_facts(model, tok, D, A, w, l, l, "heldout")
        out["facts"] = {l: M.summary([r for r in rows if r["q_lang"] == l]) for l in C.LANGS}
        ctx.append_rows("predictions.jsonl", rows, {"writer": "parent", "split": "D", "reader": "none"})
        for l in ["en"] + C.TARGETS:
            cr = []
            for w in ("A", "B"):
                cr += run_facts(model, tok, D[:100], A, w, l, l, "heldout", "conflict")
            out["conflict"][l] = {"follows_context_pct": 100 * float(np.mean([r["pred"] == r_other for r, r_other in
                                                                               zip(cr, [x for x in _others(D[:100], cr)])]))}
        del model; _free()
    json.dump(out, open(os.path.join(d, "parent.json"), "w"), default=str)
    Ctx.mark_done(d, {"ok": True})
    return out


def _others(facts, rows):
    fmap = {f["fact_id"]: f for f in facts}
    for r in rows:
        f = fmap[r["fact_id"]]
        yield f["answer_B"] if r["world"] == "A" else f["answer_A"]


def _alarm_verify_health(model, env, D, w):
    """Disjoint batch used to confirm an alarm: 32 spare passages + context facts 32..63."""
    out = {}
    for l in C.LANGS:
        docs = env.bsets[l]["dec2_docs"][:32]
        p = ppl(model, env.tok, docs)
        vf = D[32:64] if len(D) >= 64 else D[len(D) // 2:]      # disjoint from the 32 alarm facts in full-size runs
        rows = run_facts(model, env.tok, vf, env.assets, w, l, l, "heldout", "context")
        out[l] = {**p, "ctx": [r["correct"] for r in rows], "ctx_acc": 100 * float(np.mean([r["correct"] for r in rows]))}
    return out


def _alarm(model, env, parent, w, which="alarm"):
    D = env.facts("D")
    if which == "alarm":
        cur = health(model, env.tok, env.assets, env.bsets, D[:32], w, "alarm")
        ref = parent["alarm"][w]
    else:
        cur = _alarm_verify_health(model, env, D, w)
        ref = parent["alarm_verify"][w]
    trig = []
    for l in C.LANGS:
        if not np.isfinite(cur[l]["ppl"]) or cur[l]["ppl"] > C.ALARM["ppl_factor"] * ref[l]["ppl"]:
            trig.append(f"{l}:ppl {cur[l]['ppl']:.2f} vs {ref[l]['ppl']:.2f}")
        if ref[l]["ctx_acc"] - cur[l]["ctx_acc"] > C.ALARM["ctx_drop"]:
            trig.append(f"{l}:ctx {cur[l]['ctx_acc']:.1f} vs {ref[l]['ctx_acc']:.1f}")
    return trig


def _healthy(hc: Dict, world: str) -> bool:
    return all(c["status"] in ("PASS", "BORDERLINE") for c in G.health_checks(hc, world))


# ---------------- one writer (world A search, world B replay, full evaluation) ----------------
def run_writer(env: Env, kind: str, parent: Dict, split: str = "D") -> Dict:
    ctx = env.ctx
    spec = C.WRITERS[kind]
    attempts = []
    lr = spec["lr"]
    for attempt in range(2):
        rec = _search_A(env, kind, spec, lr, parent, split)
        attempts.append({"lr": lr, "status": rec["status"], "selected": rec.get("selected"), "records": rec["records"]})
        if rec["status"] == "ok":
            break
        if rec["status"] == "time_cap":
            return {"kind": kind, "status": "INCOMPLETE", "reason": "time cap during world A", "attempts": attempts,
                    "gate": {"status": "INCOMPLETE", "reason": "time cap during world A", "checks": []}}
        if attempt == 0:
            lr = lr * (C.TRAIN["retry_up"] if rec["status"] == "underlearned" else C.TRAIN["retry_down"])
            ctx.log_event("retry", {"writer": kind, "why": rec["status"], "new_lr": lr})
    sel = attempts[-1]["selected"]
    if attempts[-1]["status"] != "ok":
        res = {"kind": kind, "train_status": attempts[-1]["status"], "attempts": attempts}
        res["gate"] = G.gate_a_writer({"train_status": attempts[-1]["status"]})
        return res
    dB = ctx.job_dir(f"writer_{kind}_{split}_B", {"lr": lr, "step": sel["step"]})
    if not Ctx.done(dB):
        with _timed(ctx, f"train_{kind}_B"):
            logB = train_writer(kind, spec, env.facts(split), "B", env.tok, dB, lr, split, stop_step=sel["step"],
                                should_stop=ctx.should_stop, model_id=env.model_id, only_final=True)
        if logB["status"] not in ("ok",):
            return {"kind": kind, "status": "INCOMPLETE", "reason": f"world B: {logB['status']}", "attempts": attempts,
                    "gate": {"status": "INCOMPLETE", "reason": f"world B: {logB['status']}", "checks": []}}
        Ctx.mark_done(dB, logB)
    pathB = os.path.join(dB, f"step{sel['step']:05d}")
    res = evaluate_writer(env, kind, sel["path"], pathB, parent, split)
    res.update({"kind": kind, "lr": lr, "step": sel["step"], "attempts": attempts, "train_status": "ok",
                "recipe": {"lr": lr, "step": sel["step"]}})
    res["gate"] = G.gate_a_writer(res)
    return res


def _search_A(env, kind, spec, lr, parent, split):
    ctx = env.ctx
    dA = ctx.job_dir(f"writer_{kind}_{split}_A", {"lr": lr})
    done = Ctx.done(dA)
    if done:
        return done
    D = env.facts(split)
    records = []

    def on_ckpt(step, model, extra, path):
        rows = run_facts(model, env.tok, D, env.assets, "A", "en", "en", "heldout")
        acc = 100 * float(np.mean([r["correct"] for r in rows]))
        r = {"step": step, "path": path, "en_acc_heldout": acc}
        trig = _alarm(model, env, parent, "A")
        if trig:
            r["alarm"] = trig
            conf = _alarm(model, env, parent, "A", which="verify")
            r["alarm_confirmed"] = bool(conf)
            if conf:
                records.append(r)
                ctx.log_event("alarm_confirmed", {"writer": kind, "step": step, "trig": conf})
                return "stop"
        if acc >= C.GATE_A["en_acc_min"]:
            h = health(model, env.tok, env.assets, env.bsets, D[:200], "A", "dec")
            r["health"] = compare(parent["dec"]["A"], h)
            r["healthy"] = _healthy(r["health"], "A")
        records.append(r)
        ctx.log_event("ckpt", {"writer": kind, "step": step, "en_acc": round(acc, 1), "healthy": r.get("healthy")})
        return None

    with _timed(ctx, f"train_{kind}_A_lr{lr}"):
        log = train_writer(kind, spec, D, "A", env.tok, dA, lr, split, on_ckpt=on_ckpt, should_stop=ctx.should_stop,
                           model_id=env.model_id)
    if log["status"] == "time_cap":
        return {"status": "time_cap", "records": records}
    elig = [r for r in records if r.get("healthy") and r["en_acc_heldout"] >= C.GATE_A["en_acc_min"]]
    if log["status"] == "nonfinite":
        status, sel = "damaged", None
    elif elig:
        sel = min(elig, key=lambda r: (abs(r["en_acc_heldout"] - C.GATE_A["target_acc"]), r["step"]))
        status = "ok"
    else:
        damaged = any(r.get("alarm_confirmed") or (("healthy" in r) and not r["healthy"]) for r in records)
        status, sel = ("damaged" if damaged else "underlearned"), None
    out = {"status": status, "selected": sel, "records": records, "log": log}
    Ctx.mark_done(dA, out)
    return out


def evaluate_writer(env: Env, kind: str, pathA: str, pathB: str, parent: Dict, split: str = "D") -> Dict:
    ctx, tok, A = env.ctx, env.tok, env.assets
    d = ctx.job_dir(f"eval_{kind}_{split}", {"A": pathA, "B": pathB})
    done = Ctx.done(d)
    if done:
        return done
    facts = env.facts(split)
    gen_f = env.gen_subset(split)
    rows, gen_rows, diag_rows, sup_rows = [], [], [], []
    hc, conf = {}, {}
    with _timed(ctx, f"eval_{kind}"):
        for w, path in (("A", pathA), ("B", pathB)):
            model, extra = load_state(kind, path, env.model_id)
            for l in C.LANGS:
                rows += run_facts(model, tok, facts, A, w, l, l, "heldout")
            rows += [dict(r, tset="train") for r in run_facts(model, tok, facts, A, w, "en", "en", "train")]
            for q, a in (("ru", "en"), ("hi", "en"), ("en", "ru"), ("en", "hi")):
                diag_rows += run_facts(model, tok, facts, A, w, q, a, "heldout")
            h = health(model, tok, A, env.bsets, facts[:200], w, "dec")
            hc[w] = compare(parent["dec"][w], h)
            h2 = health(model, tok, A, env.bsets, facts[200:], w, "dec2")
            conf[w] = compare(parent["dec2"][w], h2)
            sup_rows += [dict(r, q_lang=l) for hh in (h, h2) for l in C.LANGS for r in hh[l]["ctx_rows"]]
            for l in C.LANGS:
                gen_rows += run_generation(model, tok, gen_f, A, w, l)
            del model, extra; _free()
    tag = {"writer": kind, "split": split, "reader": "none"}
    ctx.append_rows("predictions.jsonl", rows + diag_rows, tag)
    ctx.append_rows("generations.jsonl", gen_rows, tag)
    held = lambda l: [r for r in rows if r["q_lang"] == l and r["a_lang"] == l and r["tset"] == "heldout"]
    sup = lambda l: [r for r in sup_rows if r["q_lang"] == l]
    res = {"health": hc, "confirm": conf,
           "en": M.summary(held("en")), "en_seen": M.summary([r for r in rows if r["tset"] == "train"]),
           "langs": {l: M.summary(held(l)) for l in C.LANGS},
           "gap": {l: M.paired_diff(held("en"), held(l)) for l in C.LANGS if l != "en"},
           "cond_miss": {l: M.conditional_miss(held("en"), held(l)) for l in C.LANGS if l != "en"},
           # reporting only (owner decision 28 Dec): supplied-fact paired accuracy and gap, and the closed-book
           # gap beyond it, on the same facts and held-out phrasings
           "supplied": {l: M.summary(sup(l)) for l in C.LANGS},
           "supplied_gap": {l: M.paired_diff(sup("en"), sup(l)) for l in C.LANGS if l != "en"},
           "gap_beyond_supplied": {l: M.gap_beyond_supplied(held("en"), held(l), sup("en"), sup(l))
                                   for l in C.LANGS if l != "en"},
           "gen": {l: M.gen_rate([g for g in gen_rows if g["lang"] == l]) for l in C.LANGS},
           "gen_verdicts": {l: dict(_count([g["verdict"] for g in gen_rows if g["lang"] == l])) for l in C.LANGS},
           "diag": {f"{q}->{a}": M.summary([r for r in diag_rows if r["q_lang"] == q and r["a_lang"] == a])
                    for q, a in (("ru", "en"), ("hi", "en"), ("en", "ru"), ("en", "hi"))}}
    Ctx.mark_done(d, res)
    return res


def _count(xs):
    out = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return out


def stage_writers(env: Env, kinds: List[str]) -> Dict:
    ctx = env.ctx
    parent = parent_eval(env)
    path = os.path.join(ctx.run_dir, "writers.json")
    allres = json.load(open(path)) if os.path.exists(path) else {}
    allres["parent"] = {"facts": parent["facts"], "conflict": parent["conflict"]}
    for k in kinds:
        if ctx.should_stop():
            allres[k] = {"kind": k, "gate": {"status": "INCOMPLETE", "reason": "time cap", "checks": []}}
            break
        allres[k] = run_writer(env, k, parent)
        ctx.save("writers.json", allres)
        ctx.log_event("writer_done", {"writer": k, "status": allres[k]["gate"]["status"]})
    gw = {k: allres[k]["gate"] for k in ("lora", "full", "adapter") if k in allres}
    ok = lambda k: k in allres and "en" in allres[k]
    match = G.matching(allres["lora"]["en"], allres["full"]["en"]) if ok("lora") and ok("full") else {"status": "INCOMPLETE"}
    amatch = None
    if ok("adapter") and ok("lora") and ok("full"):
        m1, m2 = G.matching(allres["adapter"]["en"], allres["lora"]["en"]), G.matching(allres["adapter"]["en"], allres["full"]["en"])
        amatch = {"vs_lora": m1, "vs_full": m2, "status": "PASS" if m1["status"] == m2["status"] == "PASS" else "INCOMPLETE"}
    gA = G.gate_a(gw, match, amatch)
    recipes = {k: allres[k].get("recipe") for k in ("lora", "full", "adapter") if k in allres and allres[k].get("recipe")}
    ctx.save("recipes.json", recipes)
    ctx.save("writers.json", allres)
    G.write_decisions(ctx.run_dir, "A", gA, ctx.remaining())
    return {"gate_A": gA, "writers": allres}


# ---------------- Stage 3 ----------------
def verify_state(env: Env, kind: str, model, split: str, w: str, parent: Dict) -> Dict:
    facts = env.facts(split)
    rows = run_facts(model, env.tok, facts, env.assets, w, "en", "en", "heldout")
    acc = 100 * float(np.mean([r["correct"] for r in rows]))
    out = {"en_acc_heldout": acc}
    bad = []
    for l in C.LANGS:
        p = ppl(model, env.tok, env.bsets[l]["dec_docs"])
        ratio = p["ppl"] / parent["dec"][w][l]["ppl"]
        cr = run_facts(model, env.tok, facts[:100], env.assets, w, l, l, "heldout", "context")
        ca = 100 * float(np.mean([r["correct"] for r in cr]))
        out[l] = {"ppl_ratio": ratio, "ctx_acc": ca}
        if ratio > C.GATE_A["ppl_ratio_max"]:
            bad.append(f"{l} ppl {ratio:.3f}")
        if l in C.REQUIRED_CTX and ca < C.GATE_A["ctx_min"]:
            bad.append(f"{l} ctx {ca:.1f}")
    if acc < C.GATE_A["en_acc_min"]:
        bad.append(f"en acc {acc:.1f}")
    out["ok"] = not bad
    out["problems"] = bad
    return out


def build_states(env: Env, kind: str, splits: List[str], recipe: Dict, parent: Dict) -> Dict:
    ctx = env.ctx
    spec = C.WRITERS[kind]
    out = {}
    for s in splits:
        for w in ("A", "B"):
            d = ctx.job_dir(f"state_{kind}_{s}_{w}", recipe)
            done = Ctx.done(d)
            if not done:
                if ctx.should_stop():
                    return out
                with _timed(ctx, f"state_{kind}_{s}_{w}"):
                    log = train_writer(kind, spec, env.facts(s), w, env.tok, d, recipe["lr"], s, stop_step=recipe["step"],
                                       should_stop=ctx.should_stop, model_id=env.model_id, only_final=True)
                    path = os.path.join(d, f"step{recipe['step']:05d}")
                    if log["status"] == "time_cap":
                        return out                                   # not DONE: Stage 3 reports INCOMPLETE
                    if log["status"] != "ok" or not os.path.isdir(path):
                        v = {"ok": False, "problems": [f"writer status {log['status']}"]}
                    else:
                        model, extra = load_state(kind, path, env.model_id)
                        v = verify_state(env, kind, model, s, w, parent)
                        del model, extra; _free()
                done = {"path": path, "verify": v, "log_status": log["status"]}
                Ctx.mark_done(d, done)
            out[f"{s}{w}"] = done
            ctx.log_event("state", {"kind": kind, "state": f"{s}{w}", "ok": done["verify"]["ok"], "problems": done["verify"]["problems"]})
    return out


def stage3(env: Env, calib=C.CALIB, val="V", decision=C.DECISION, seed: int = C.MASTER_SEED, langs=C.TARGETS,
           arms: Optional[List[str]] = None) -> Dict:
    from .reader import LoraBank, ModelBank, load_reader, sigma_scales, teacher_cache, train_reader
    from .pivot import pivot_eval
    ctx, tok, A = env.ctx, env.tok, env.assets
    dec = json.load(open(os.path.join(ctx.run_dir, "decisions.json")))
    if dec["gates"].get("A", {}).get("status") != "PASS":
        raise SystemExit("Gate A is not PASS: Stage 3 is blocked.")
    recipes = json.load(open(os.path.join(ctx.run_dir, "recipes.json")))
    parent = parent_eval(env)
    arms = arms or [a for a in C.ARMS if a != "R0_none"]
    # 1) writer states
    lora_states = build_states(env, "lora", list(calib) + [val] + list(decision), recipes["lora"], parent)
    full_states = build_states(env, "full", list(decision), recipes["full"], parent)
    calib_ok = [c for c in calib if lora_states.get(c + "A", {}).get("verify", {}).get("ok") and lora_states.get(c + "B", {}).get("verify", {}).get("ok")]
    need = [f"{s}{w}" for s in [val] + list(decision) for w in "AB"]
    bad_need = [n for n in need if not lora_states.get(n, {}).get("verify", {}).get("ok")]
    bad_full = [f"{s}{w}" for s in decision for w in "AB" if not full_states.get(f"{s}{w}", {}).get("verify", {}).get("ok")]
    ctx.save("stage3_states.json", {"lora": lora_states, "full": full_states, "calib_ok": calib_ok})
    if len(calib_ok) < 3 or bad_need:
        gb = {"status": "INCOMPLETE", "reason": f"state verification failed: calib_ok={calib_ok}, bad={bad_need}"}
        G.write_decisions(ctx.run_dir, "B", gb, ctx.remaining())
        return gb
    if ctx.should_stop():
        gb = {"status": "INCOMPLETE", "reason": "time cap after states"}
        G.write_decisions(ctx.run_dir, "B", gb, ctx.remaining())
        return gb
    bank = LoraBank({n: lora_states[n]["path"] for n in lora_states}, env.model_id)
    calib_f = {c: env.facts(c) for c in calib_ok}
    teacher = teacher_cache(bank, calib_f, A, tok, seed)
    scales = {l: sigma_scales(bank, calib_f, A, tok, l, teacher, seed) for l in langs}
    ctx.save("stage3_scales.json", scales)
    parent_model = load_model(env.model_id)
    par = _parallel(env.ctx.data_dir)
    bg = _background(env.ctx.data_dir)
    # 2) debug overfit (RU, answer loss only, 32 changed + 32 unchanged, <= 200 updates)
    dbg = _debug_overfit(env, bank, calib_f, langs[0], seed)
    ctx.save("stage3_debug.json", dbg)
    if dbg["status"] != "PASS":
        gb = {"status": "FAIL", "reason": "debug overfit failed: reader cannot fit 32 paired facts (fix plumbing once, then rerun)", "debug": dbg}
        G.write_decisions(ctx.run_dir, "B", gb, ctx.remaining())
        return gb
    # 3) train arms, select checkpoints on V
    vsel = {}
    for l in langs:
        for arm in arms:
            if ctx.should_stop():
                break
            d = ctx.job_dir(f"reader_{arm}_{l}", {"seed": seed, "calib": calib_ok})
            if not Ctx.done(d):
                with _timed(ctx, f"reader_{arm}_{l}"):
                    log = train_reader(arm, l, bank, calib_f, A, tok, d, teacher=teacher, scales=scales[l],
                                       parent=parent_model if arm == "R2_align" else None,
                                       parallel=par.get(l), background=bg.get(l), seed=seed, should_stop=ctx.should_stop)
                    if log.get("status") == "time_cap":
                        break
                    sel = _select_on_V(env, bank, log, l, val)
                Ctx.mark_done(d, {"log": log, "selection": sel})
            vsel[(arm, l)] = Ctx.done(d)["selection"]
    ctx.save("stage3_vselect.json", {f"{a}|{l}": v for (a, l), v in vsel.items()})
    if ctx.should_stop() or len(vsel) < len(langs) * len(arms):
        gb = {"status": "INCOMPLETE", "reason": "time cap during reader training"}
        G.write_decisions(ctx.run_dir, "B", gb, ctx.remaining())
        return gb
    macro = lambda a: float(np.mean([vsel[(a, l)]["best_v"] for l in langs]))
    healthy = lambda a: all(vsel[(a, l)]["any_healthy"] for l in langs)
    ours_ok = [a for a in C.OURS if healthy(a)]
    if not ours_ok:
        gb = {"status": "INVALID", "reason": "no counterfactual arm (R3/R4/R5) has a checkpoint with supplied-context drop "
                                             f"<= {C.GATE_B['retention_max_drop']} on V in every target language"}
        G.write_decisions(ctx.run_dir, "B", gb, ctx.remaining())
        return gb
    base_ok = [a for a in C.BASELINES if healthy(a)]
    ours = max(ours_ok, key=macro)
    base = max(base_ok or C.BASELINES, key=macro)   # no healthy baseline: compare with the best one anyway (conservative)
    locked = {"ours": ours, "best_baseline": base, "v_macro": {a: macro(a) for a in arms},
              "v_healthy": {a: healthy(a) for a in arms}, "baseline_unhealthy": not base_ok,
              "ckpt": {f"{a}|{l}": vsel[(a, l)]["path"] for a in arms for l in langs},
              "checksums": {f"{a}|{l}": vsel[(a, l)]["checksum"] for a in arms for l in langs},
              "locked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    ctx.save("stage3_locked.json", locked)       # locked BEFORE any decision-split evaluation
    # 4) evaluation on decision splits, LoRA and full fine-tuning
    if ctx.should_stop():
        gb = {"status": "INCOMPLETE", "reason": "time cap before decision-split evaluation"}
        G.write_decisions(ctx.run_dir, "B", gb, ctx.remaining())
        return gb
    d_model = parent_model.config.hidden_size
    results, gbw = {}, {}
    save_res = lambda piv: ctx.save("stage3_results.json", {
        "metrics": {wk: results[wk]["metrics"] for wk in results}, "retention": {wk: results[wk]["retention"] for wk in results},
        "gen": {wk: results[wk]["gen"] for wk in results}, "bad_full": bad_full, "pivot": piv})
    # 5) Gate B is decided on the LoRA writer: written as soon as the LoRA evaluation exists
    results["lora"] = _eval_arms(env, "lora", bank, decision, langs, arms, locked, d_model, parent)
    gbw["lora"] = G.gate_b_writer(_contrasts(results["lora"], ours, base, langs))
    save_res("pending")
    gB = G.gate_b(gbw["lora"], None, locked, None)
    gB["framing_note"] = "full-FT framing pending"
    G.write_decisions(ctx.run_dir, "B", gB, ctx.remaining())
    # framing (portable vs writer-specific): full-FT states, only if all of them passed verification
    full_bank, note = None, None
    if bad_full:
        note = f"full-FT states failed verification ({bad_full}): no portability claim"
    elif ctx.should_stop():
        note = "full-FT evaluation not run (time cap): no portability claim"
    else:
        full_bank = ModelBank({n: load_state("full", full_states[n]["path"], env.model_id)[0] for n in full_states})
        results["full"] = _eval_arms(env, "full", full_bank, decision, langs, arms, locked, d_model, parent)
        gbw["full"] = G.gate_b_writer(_contrasts(results["full"], ours, base, langs))
        save_res("pending")
    # translate-test pivot (reported, never gating)
    piv, pivot_info = {}, None
    if not ctx.should_stop():
        try:
            piv = pivot_eval(env, {"lora": bank, **({"full": full_bank} if full_bank else {})}, decision, langs)
            ours_pair = np.mean([results["lora"]["metrics"][ours][l]["paired_changed"] for l in langs])
            piv_pair = np.mean([piv["lora"][l]["paired_changed"] for l in langs]) if piv.get("lora") else float("nan")
            pivot_info = {"pivot_macro": piv_pair, "ours_macro": float(ours_pair), "pivot_beats_ours": bool(piv_pair >= ours_pair),
                          "latency": piv.get("latency")}
        except Exception as e:                       # the pivot never gates; record and continue
            piv = {"error": f"{type(e).__name__}: {e}"}
    else:
        piv = {"error": "not run (time cap)"}
    save_res(piv)
    gB = G.gate_b(gbw["lora"], gbw.get("full"), locked, pivot_info)
    if note:
        gB["flags"].append(note)
    if locked.get("baseline_unhealthy"):
        gB["flags"].append("no baseline arm had a healthy V checkpoint; compared with the best baseline anyway")
    if "error" in piv:
        gB["flags"].append(f"pivot: {piv['error']}")
    G.write_decisions(ctx.run_dir, "B", gB, ctx.remaining())
    return gB


def _parallel(data_dir) -> Dict[str, List[tuple]]:
    p = os.path.join(data_dir, "parallel.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def _background(data_dir) -> Dict[str, List[str]]:
    p = os.path.join(data_dir, "background.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def _debug_overfit(env, bank, calib_f, lang, seed) -> Dict:
    from .reader import load_reader, train_reader
    c0 = sorted(calib_f)[0]
    fs = calib_f[c0]
    ch = [f for f in fs if f["changed"]][:C.READER["debug_items"]]
    un = [f for f in fs if not f["changed"]][:C.READER["debug_items"]]
    sub = {c0: ch + un}
    d = env.ctx.job_dir(f"reader_debug_{lang}", {"seed": seed})
    log = train_reader("R3_paired", lang, bank, sub, env.assets, env.tok, d, steps=C.READER["debug_steps"],
                       save_steps=[C.READER["debug_steps"]], seed=seed, answer_only=True, log_grads=True)
    r = load_reader(log["saved"][-1]["path"], body_d(bank, c0), lang, seed)
    r.attach(bank.use(c0 + "A"))
    r.active = lang
    rows = []
    for w in ("A", "B"):
        rows += run_facts(bank.use(c0 + w), env.tok, ch + un, env.assets, w, lang, lang, "train")
    r.active = None; r.detach()
    pc = M.rate(rows, True, "paired")
    g = log["steps"][:3]
    grads_ok = bool(g) and g[0].get("gU", 0) > 0 and any(x.get("gV", 0) > 0 for x in g[1:])
    first, last = log["steps"][0]["loss"], log["steps"][-1]["loss"]
    st = "PASS" if (pc >= C.READER["debug_min_paired"] and grads_ok and last < first) else "FAIL"
    return {"status": st, "paired_train": pc, "grads": g, "loss_first": first, "loss_last": last}


def body_d(bank, c0):
    from .modeling import body_head
    return body_head(bank.use(c0 + "A"))[1].in_features


def _select_on_V(env, bank, log, lang, val) -> Dict:
    from .reader import load_reader
    facts = env.facts(val)
    d_model = body_d(bank, val)
    best = None
    memo = env.__dict__.setdefault("_v_base_ctx", {})
    if (lang, val) not in memo:
        base_ctx = []
        for w in ("A", "B"):
            base_ctx += run_facts(bank.use(val + w), env.tok, facts[:100], env.assets, w, lang, lang, "heldout", "context")
        memo[(lang, val)] = 100 * float(np.mean([r["correct"] for r in base_ctx]))
    base_ctx_acc = memo[(lang, val)]
    cands = []
    for s in log["saved"]:
        r = load_reader(s["path"], d_model, lang)
        r.attach(bank.use(val + "A"))
        r.active = lang
        rows, cr = [], []
        for w in ("A", "B"):
            m = bank.use(val + w)
            rows += run_facts(m, env.tok, facts, env.assets, w, lang, lang, "heldout")
            cr += run_facts(m, env.tok, facts[:100], env.assets, w, lang, lang, "heldout", "context")
        r.active = None; r.detach()
        pv = M.rate(rows, True, "paired")
        ctx_drop = base_ctx_acc - 100 * float(np.mean([x["correct"] for x in cr]))
        cands.append({"step": s["step"], "path": s["path"], "checksum": s["checksum"], "v_paired": pv, "v_ctx_drop": ctx_drop,
                      "healthy": ctx_drop <= C.GATE_B["retention_max_drop"]})
    healthy = [c for c in cands if c["healthy"]] or cands
    best = max(healthy, key=lambda c: (c["v_paired"], -c["step"]))
    return {"candidates": cands, "path": best["path"], "checksum": best["checksum"], "best_v": best["v_paired"], "step": best["step"],
            "any_healthy": any(c["healthy"] for c in cands)}


def _eval_arms(env, wk, bank, decision, langs, arms, locked, d_model, parent) -> Dict:
    from .reader import load_reader
    ctx, tok, A = env.ctx, env.tok, env.assets
    rows = {"R0_none": {l: [] for l in langs}}
    gen = {}
    ret = {}
    facts = {s: env.facts(s) for s in decision}
    gen_f = env.gen_subset(decision[0])
    for l in langs:
        ctxrows0 = []
        for s in decision:
            for w in ("A", "B"):
                m = bank.use(s + w)
                rows["R0_none"][l] += run_facts(m, tok, facts[s], A, w, l, l, "heldout")
                ctxrows0 += run_facts(m, tok, facts[s][:100], A, w, l, l, "heldout", "context")
        gen.setdefault("R0_none", {})[l] = sum((run_generation(bank.use(decision[0] + w), tok, gen_f, A, w, l) for w in "AB"), [])
        for arm in arms:
            path = locked["ckpt"][f"{arm}|{l}"]
            r = load_reader(path, d_model, l)
            assert r.checksum() == locked["checksums"][f"{arm}|{l}"], "reader weights changed after locking"
            attached = set()
            for s in decision:
                for w in ("A", "B"):
                    m = bank.use(s + w)
                    if id(m) not in attached:
                        r.attach(m); attached.add(id(m))
            r.active = l
            rr, cr = [], []
            need_ctx = arm in (locked["ours"], locked["best_baseline"])
            for s in decision:
                for w in ("A", "B"):
                    m = bank.use(s + w)
                    rr += run_facts(m, tok, facts[s], A, w, l, l, "heldout")
                    if need_ctx:
                        cr += run_facts(m, tok, facts[s][:100], A, w, l, l, "heldout", "context")
            rows.setdefault(arm, {})[l] = rr
            if arm in (locked["ours"], locked["best_baseline"], "R5_paired_effect", "R6_shuffled_effect"):
                gen.setdefault(arm, {})[l] = sum((run_generation(bank.use(decision[0] + w), tok, gen_f, A, w, l) for w in "AB"), [])
            if arm in (locked["ours"], locked["best_baseline"]):
                m = bank.use(decision[0] + "A")
                p = ppl(m, tok, env.bsets[l]["dec_docs"])
                qa = mcq(m, tok, env.bsets[l]["dec_qa"])
                ret.setdefault(arm, {})[l] = {
                    "ppl_ratio_vs_parent": p["ppl"] / parent["dec"]["A"][l]["ppl"],
                    "qa_drop_vs_parent": 100 * (sum(parent["dec"]["A"][l]["qa"]) - sum(qa)) / len(qa),
                    "ctx_drop_vs_no_reader": 100 * (np.mean([x["correct"] for x in ctxrows0]) - np.mean([x["correct"] for x in cr])),
                    "unch_drop_vs_no_reader": M.rate(rows["R0_none"][l], False, "paired") - M.rate(rr, False, "paired")}
            r.active = None; r.detach()
            assert r.checksum() == locked["checksums"][f"{arm}|{l}"]
            ctx.append_rows("predictions.jsonl", rr, {"writer": wk, "split": "+".join(decision), "reader": arm})
    ctx.append_rows("predictions.jsonl", sum(rows["R0_none"].values(), []), {"writer": wk, "split": "+".join(decision), "reader": "R0_none"})
    for arm, per in gen.items():
        ctx.append_rows("generations.jsonl", sum(per.values(), []), {"writer": wk, "split": decision[0], "reader": arm})
    metrics = {arm: {l: M.summary(rows[arm][l]) for l in langs} for arm in rows}
    gen_m = {arm: {l: M.gen_rate(gen[arm][l]) for l in langs} for arm in gen}
    return {"rows": rows, "metrics": metrics, "gen": gen_m, "retention": ret}


def _contrasts(res, ours, base, langs) -> Dict:
    rows = res["rows"]
    pair = lambda x, y: [(rows[x][l], rows[y][l]) for l in langs]
    ret = res["retention"].get(ours, {})
    B, GA = C.GATE_B, C.GATE_A
    ok = all(v["ppl_ratio_vs_parent"] <= GA["ppl_ratio_max"] and v["qa_drop_vs_parent"] <= B["retention_max_drop"]
             and v["ctx_drop_vs_no_reader"] <= B["retention_max_drop"] and v["unch_drop_vs_no_reader"] <= B["retention_max_drop"]
             for v in ret.values()) and len(ret) == len(langs)
    g = res["gen"]
    gen_dir = all((g.get(ours, {}).get(l, np.nan) - g.get(base, {}).get(l, np.nan)) > 0 for l in langs)
    con = {"ours_vs_base": M.macro_diff(pair(ours, base)),
           "ours_vs_base_lang": {l: M.paired_diff(rows[ours][l], rows[base][l])["est"] for l in langs},
           "ours_vs_none": M.macro_diff(pair(ours, "R0_none")),
           "retention": {**{l: {k: round(float(v), 3) for k, v in ret.get(l, {}).items()} for l in langs}, "ok": bool(ok)},
           "gen_direction": bool(gen_dir)}
    if "R5_paired_effect" in rows and "R6_shuffled_effect" in rows:
        con["ours_vs_shuffle"] = M.macro_diff(pair("R5_paired_effect", "R6_shuffled_effect"))
    if "R5_paired_effect" in rows and "R7_const_effect" in rows:
        con["ours_vs_const"] = M.macro_diff(pair("R5_paired_effect", "R7_const_effect"))
    if "R3_paired" in rows and "R1_single" in rows:
        con["pairing_ablation_R3_vs_R1"] = M.macro_diff(pair("R3_paired", "R1_single"))
    if "R5_paired_effect" in rows and "R3_paired" in rows:
        con["effect_R5_vs_R3"] = M.macro_diff(pair("R5_paired_effect", "R3_paired"))
    return con
