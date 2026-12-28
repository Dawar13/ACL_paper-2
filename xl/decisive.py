"""Decisive run (final owner decision, 28 Dec 2026 23:15 IST; reports/DECISIONS_LOG.md). LoRA writer only, one run,
two answers: PREMISE (does new English knowledge reach RU/HI beyond what the evaluation itself loses?) and METHOD
(does a counterfactually trained reader beat the non-counterfactual baselines?).

Health is measured in the same run and judged at the end. The only stops are the time cap and the hard stops:
a non-finite loss (writer or reader) or a perplexity ratio above x2 (any language, any state, reader on or off).
Verdicts are pre-declared (GO / no verdict) and computed only from what this run measures."""
from __future__ import annotations

import hashlib
import json
import os
import time
from typing import Dict, List

import numpy as np

from . import config as C
from . import metrics as M
from .control import Ctx
from .evaluate import run_facts
from .health import mcq, ppl
from .modeling import load_model
from .stages import Env, _background, _debug_overfit, _free, _parallel, _select_on_V, _timed, body_d, parent_eval, verify_state
from .writers import load_state, train_writer

RECIPE = {"lr": 2e-4, "step": 150}          # chosen from the recorded lr 2e-4 LoRA run (DECISIONS_LOG, 28 Dec 23:15 IST)
OURS = ["R3_paired", "R5_paired_effect"]    # list order = preference on an exact V tie
BASE = ["R1_single", "R2_align"]
ARMS = BASE + OURS
HARD_PPL = C.ALARM["ppl_factor"]            # 2.0
SMOKE_STEPS = 20                            # safeguard (29 Dec): every arm first runs 20 steps that must all be finite
PREMISE = dict(excess_min=20.0, floor=C.GATE_A["ctx_min"])                       # 20 points, 90%
METHOD = dict(gain_min=C.GATE_B["gain_min"], gain_vs_none=C.GATE_B["gain_vs_vanilla"],
              ctx_drop_max=C.GATE_B["retention_max_drop"], ppl_ratio_max=C.GATE_A["ppl_ratio_max"])   # 8, 15, 2, 1.10


class HardStop(Exception):
    pass


class TimeCap(Exception):
    pass


def lock_choice(score) -> tuple:
    """ours = the better of R3/R5, baseline = the better of R1/R2 by V score (RU/HI average); max() keeps the first
    listed on an exact tie, so ties go to R3 and R1."""
    return max(OURS, key=score), max(BASE, key=score)


def _bad_ppl(r: float) -> bool:
    return not np.isfinite(r) or r > HARD_PPL


def _parent(env: Env, parent_job: str, out: Dict) -> Dict:
    """The 1.5B parent evaluation from Stage 1 (same model, data and scoring code) is reused when given."""
    if parent_job:
        p = os.path.join(parent_job, "parent.json")
        out["parent_source"] = {"path": p, "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
        return json.load(open(p))
    out["parent_source"] = {"path": "computed in this run"}
    return parent_eval(env)


def _states(env: Env, splits: List[str], parent: Dict, reuse: str = "") -> Dict:
    """reuse: code hash of the session that wrote the states; they are looked up there and never retrained."""
    ctx, spec = env.ctx, C.WRITERS["lora"]
    out = {}
    for s in splits:
        for w in ("A", "B"):
            d = ctx.job_dir(f"state_lora_{s}_{w}", RECIPE, code=reuse or None)
            done = Ctx.done(d)
            if not done and reuse:
                raise RuntimeError(f"state {s}{w} not found under code {reuse} ({d}); a method-only rerun never retrains")
            if not done:
                if ctx.should_stop():
                    raise TimeCap(f"before state {s}{w}")
                with _timed(ctx, f"state_lora_{s}_{w}"):
                    log = train_writer("lora", spec, env.facts(s), w, env.tok, d, RECIPE["lr"], s, stop_step=RECIPE["step"],
                                       should_stop=ctx.should_stop, model_id=env.model_id, only_final=True)
                    path = os.path.join(d, f"step{RECIPE['step']:05d}")
                    if log["status"] == "time_cap":
                        raise TimeCap(f"during state {s}{w}")
                    if log["status"] == "nonfinite":
                        raise HardStop(f"non-finite writer loss: state {s}{w}, step {log.get('nonfinite_step')}")
                    if log["status"] != "ok" or not os.path.isdir(path):
                        raise RuntimeError(f"writer state {s}{w}: status {log['status']}, checkpoint present {os.path.isdir(path)}")
                    model, extra = load_state("lora", path, env.model_id)
                    v = verify_state(env, "lora", model, s, w, parent)      # recorded only (health judged at the end)
                    del model, extra; _free()
                done = {"path": path, "verify": v, "log_status": log["status"]}
                Ctx.mark_done(d, done)
            out[f"{s}{w}"] = done
            v = done["verify"]
            ctx.log_event("state", {"state": f"{s}{w}", "en_acc_heldout": round(v["en_acc_heldout"], 1),
                                    **{l: {"ctx": round(v[l]["ctx_acc"], 1), "ppl": round(v[l]["ppl_ratio"], 3)} for l in C.LANGS}})
            bad = [f"{l} x{v[l]['ppl_ratio']:.3f}" for l in C.LANGS if _bad_ppl(v[l]["ppl_ratio"])]
            if bad:
                raise HardStop(f"perplexity ratio above x{HARD_PPL} on state {s}{w}: {bad}")
    return out


def premise(env: Env, bank, decision: List[str]) -> Dict:
    """No reader, P1+P2: closed-book and supplied-fact rows in all four languages on the same written states."""
    tok, A = env.tok, env.assets
    closed = {l: [] for l in C.LANGS}
    sup = {l: [] for l in C.LANGS}
    for s in decision:
        F = env.facts(s)
        for w in ("A", "B"):
            m = bank.use(s + w)
            for l in C.LANGS:
                closed[l] += run_facts(m, tok, F, A, w, l, l, "heldout")
                sup[l] += run_facts(m, tok, F, A, w, l, l, "heldout", "context")
    return {"closed": closed, "supplied": sup}


def recorded_premise(run_dir: str, decision: List[str]) -> Dict:
    """The premise rows written by the first decisive session (reader R0_none in decisive_predictions.jsonl)."""
    closed, sup = {l: [] for l in C.LANGS}, {l: [] for l in C.LANGS}
    meta = {"writer", "split", "reader"}
    with open(os.path.join(run_dir, "decisive_predictions.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("reader") != "R0_none" or r.get("split") != "+".join(decision):
                continue
            r = {k: v for k, v in r.items() if k not in meta}
            (closed if r["condition"] == "closed" else sup)[r["q_lang"]].append(r)
    return {"closed": closed, "supplied": sup}


def premise_verdict(rows: Dict) -> Dict:
    closed, sup = rows["closed"], rows["supplied"]
    res = {"closed": {l: M.summary(closed[l]) for l in C.LANGS},
           "supplied": {l: M.summary(sup[l]) for l in C.LANGS},
           "closed_gap": {l: M.paired_diff(closed["en"], closed[l]) for l in C.LANGS if l != "en"},
           "supplied_gap": {l: M.paired_diff(sup["en"], sup[l]) for l in C.LANGS if l != "en"},
           "excess_gap": {l: M.gap_beyond_supplied(closed["en"], closed[l], sup["en"], sup[l]) for l in C.LANGS if l != "en"}}
    ex = {l: res["excess_gap"][l]["est"] >= PREMISE["excess_min"] and res["excess_gap"][l]["lo"] > 0 for l in C.TARGETS}
    fl = {f"{l}/{k}": res["supplied"][l][k] >= PREMISE["floor"] for l in C.REQUIRED_CTX for k in ("acc_A", "acc_B")}
    res["checks"] = {"excess_gap": ex, "supplied_floor": fl}
    res["verdict"] = "GO" if all(ex.values()) and all(fl.values()) else "no verdict"
    res["rule"] = (f"GO iff, for RU and HI, (closed-book paired gap EN-target) - (supplied-fact paired gap EN-target) >= "
                   f"{PREMISE['excess_min']} with entity-clustered 95% lower bound > 0, AND supplied-fact accuracy >= "
                   f"{PREMISE['floor']} in world A and world B for EN, RU, HI (P1+P2, no reader)")
    return res


def _qa_drop(parent_qa: List[bool], qa: List[bool], draws: int = C.BOOT_DRAWS_DEV) -> Dict:
    """Belebele QA drop vs the parent (points), paired bootstrap over questions. Reported only."""
    p, q = np.array(parent_qa, float), np.array(qa, float)
    assert len(p) == len(q), "Belebele QA: parent and state answered different question sets"
    rng = np.random.default_rng(C.BOOT_SEED)
    idx = rng.integers(0, len(p), size=(draws, len(p)))
    d = 100 * (p[idx].mean(1) - q[idx].mean(1))
    return {"est": 100 * float(p.mean() - q.mean()), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "n": int(len(p))}


def _retention(env, m, l, parent, ctx_rows) -> Dict:
    p = ppl(m, env.tok, env.bsets[l]["dec_docs"])
    qa = mcq(m, env.tok, env.bsets[l]["dec_qa"])
    return {"ppl_ratio_vs_parent": p["ppl"] / parent["dec"]["A"][l]["ppl"],
            "qa_drop_vs_parent": _qa_drop(parent["dec"]["A"][l]["qa"], qa),
            "ctx_acc": 100 * float(np.mean([x["correct"] for x in ctx_rows])),
            "ctx_acc_A": 100 * float(np.mean([x["correct"] for x in ctx_rows if x["world"] == "A"])),
            "ctx_acc_B": 100 * float(np.mean([x["correct"] for x in ctx_rows if x["world"] == "B"]))}


def evaluate_arms(env: Env, bank, decision: List[str], langs: List[str], locked: Dict, parent: Dict, prem_rows: Dict,
                  pred_file: str = "decisive_predictions.jsonl") -> Dict:
    """Every arm on P1+P2 (held-out phrasings, full candidate pools); with the reader on: supplied-fact accuracy (first
    100 facts of each P split, both worlds), perplexity ratio and Belebele QA on state P1A. R0 = no reader (reuses the
    premise rows: identical items, deterministic scoring)."""
    from .reader import load_reader
    ctx, tok, A = env.ctx, env.tok, env.assets
    facts = {s: env.facts(s) for s in decision}
    first100 = {f["fact_id"] for s in decision for f in facts[s][:100]}
    d_model = body_d(bank, decision[0])
    rows, ret = {"R0_none": {}}, {"R0_none": {}}
    for l in langs:
        rows["R0_none"][l] = prem_rows["closed"][l]
        ret["R0_none"][l] = _retention(env, bank.use(decision[0] + "A"), l, parent,
                                       [r for r in prem_rows["supplied"][l] if r["fact_id"] in first100])
        for arm in ARMS:
            key = f"{arm}|{l}"
            r = load_reader(locked["ckpt"][key], d_model, l)
            assert r.checksum() == locked["checksums"][key], "reader weights changed after locking"
            r.attach(bank.use(decision[0] + "A"))           # one PEFT model serves every state (LoraBank)
            r.active = l
            rr, cr = [], []
            for s in decision:
                for w in ("A", "B"):
                    m = bank.use(s + w)
                    rr += run_facts(m, tok, facts[s], A, w, l, l, "heldout")
                    cr += run_facts(m, tok, facts[s][:100], A, w, l, l, "heldout", "context")
            rows.setdefault(arm, {})[l] = rr
            ret.setdefault(arm, {})[l] = _retention(env, bank.use(decision[0] + "A"), l, parent, cr)
            r.active = None; r.detach()
            assert r.checksum() == locked["checksums"][key]
            ctx.append_rows(pred_file, rr + cr, {"writer": "lora", "split": "+".join(decision), "reader": arm})
            ctx.log_event("arm_eval", {"arm": arm, "lang": l, "paired": round(M.rate(rr, True, "paired"), 1),
                                       "ppl": round(ret[arm][l]["ppl_ratio_vs_parent"], 3), "ctx": round(ret[arm][l]["ctx_acc"], 1)})
            if _bad_ppl(ret[arm][l]["ppl_ratio_vs_parent"]):
                raise HardStop(f"perplexity ratio above x{HARD_PPL} with reader {arm} on ({l}): "
                               f"x{ret[arm][l]['ppl_ratio_vs_parent']:.3f}")
    for arm in rows:
        for l in langs:
            ret[arm][l]["ctx_drop_vs_no_reader"] = ret["R0_none"][l]["ctx_acc"] - ret[arm][l]["ctx_acc"]
            ret[arm][l]["unch_drop_vs_no_reader"] = (M.rate(rows["R0_none"][l], False, "paired") - M.rate(rows[arm][l], False, "paired"))
    return {"rows": rows, "retention": ret, "metrics": {a: {l: M.summary(rows[a][l]) for l in langs} for a in rows}}


def method_verdict(res: Dict, ours: str, base: str, langs: List[str]) -> Dict:
    rows, ret = res["rows"], res["retention"]
    pair = lambda x, y: [(rows[x][l], rows[y][l]) for l in langs]
    con = {"ours_vs_base": M.macro_diff(pair(ours, base)),
           "ours_vs_base_lang": {l: M.paired_diff(rows[ours][l], rows[base][l]) for l in langs},
           "ours_vs_none": M.macro_diff(pair(ours, "R0_none")),
           "ours_vs_none_lang": {l: M.paired_diff(rows[ours][l], rows["R0_none"][l]) for l in langs},
           # reported ablations (not verdict inputs)
           "pairing_R3_vs_R1": M.macro_diff(pair("R3_paired", "R1_single")),
           "effect_R5_vs_R3": M.macro_diff(pair("R5_paired_effect", "R3_paired")),
           "align_R2_vs_none": M.macro_diff(pair("R2_align", "R0_none"))}
    ob = con["ours_vs_base"]
    checks = {"ours_vs_base": ob["est"] >= METHOD["gain_min"] and ob["lo"] > 0,
              "ours_vs_base_positive_each_lang": all(con["ours_vs_base_lang"][l]["est"] > 0 for l in langs),
              "ours_vs_none": con["ours_vs_none"]["est"] >= METHOD["gain_vs_none"],
              "supplied_drop": all(ret[ours][l]["ctx_drop_vs_no_reader"] <= METHOD["ctx_drop_max"] for l in langs),
              "perplexity": all(ret[ours][l]["ppl_ratio_vs_parent"] <= METHOD["ppl_ratio_max"] for l in langs)}
    return {"ours": ours, "baseline": base, "contrasts": con, "checks": checks,
            "verdict": "GO" if all(checks.values()) else "no verdict",
            "rule": (f"GO iff ours - baseline >= {METHOD['gain_min']} (RU/HI average) with 95% lower bound > 0 and positive "
                     f"in both languages; ours - no reader >= {METHOD['gain_vs_none']}; with ours on, supplied-fact drop <= "
                     f"{METHOD['ctx_drop_max']} vs no reader and perplexity ratio <= {METHOD['ppl_ratio_max']} vs the parent, "
                     f"in RU and in HI")}


def decisive(env: Env, calib=C.CALIB, val: str = "V", decision=C.DECISION, parent_job: str = "",
             seed: int = C.MASTER_SEED, langs=C.TARGETS, reuse: str = "") -> Dict:
    """reuse = code hash of the first decisive session: method-only rerun (owner go-ahead 29 Dec). The 14 LoRA states,
    the premise rows and the debug-overfit result are taken from that session; nothing of it is recomputed or
    overwritten. Outputs go to decisive_method*.json, decisive_method_predictions.jsonl, DECISIVE_METHOD_REPORT.md."""
    from .reader import LoraBank, sigma_scales, teacher_cache, train_reader
    ctx, tok, A = env.ctx, env.tok, env.assets
    calib, decision = list(calib), list(decision)
    tag = "decisive_method" if reuse else "decisive"
    pred_file = f"{tag}_predictions.jsonl"
    out = {"status": "RUNNING", "recipe": RECIPE, "arms": ARMS, "calib": calib, "val": val, "decision": decision,
           "langs": langs, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "reuse_code": reuse or None}
    save = lambda: ctx.save(f"{tag}.json", out)
    try:
        parent = _parent(env, parent_job, out)
        # 1) decision-split states first, so the premise exists as early as possible
        states = _states(env, decision, parent, reuse)
        out["states"] = {n: v["verify"] for n, v in states.items()}; save()
        bank = LoraBank({n: states[n]["path"] for n in states}, env.model_id)
        if reuse:
            prem_rows = recorded_premise(ctx.run_dir, decision)
            out["premise"] = premise_verdict(prem_rows)
            first = json.load(open(os.path.join(ctx.run_dir, "decisive_premise.json")))
            same = all(abs(out["premise"]["excess_gap"][l]["est"] - first["excess_gap"][l]["est"]) < 1e-9 for l in C.TARGETS)
            if not same or out["premise"]["verdict"] != first["verdict"]:
                raise RuntimeError("recorded premise rows do not reproduce decisive_premise.json")
            out["premise_source"] = "first decisive session (decisive_predictions.jsonl, R0_none), reproduced exactly"
            save()
        else:
            with _timed(ctx, "premise"):
                prem_rows = premise(env, bank, decision)
            for kind in ("closed", "supplied"):
                ctx.append_rows("decisive_predictions.jsonl", sum(prem_rows[kind].values(), []),
                                {"writer": "lora", "split": "+".join(decision), "reader": "R0_none"})
            out["premise"] = premise_verdict(prem_rows)
            ctx.save("decisive_premise.json", out["premise"]); save()
        ctx.log_event("premise", {"verdict": out["premise"]["verdict"],
                                  "excess": {l: round(v["est"], 1) for l, v in out["premise"]["excess_gap"].items()}})
        del bank; _free()
        # 2) validation and calibration states (all four calibration pairs; health recorded, not used to drop pairs)
        states.update(_states(env, [val] + calib, parent, reuse))
        out["states"] = {n: v["verify"] for n, v in states.items()}; save()
        bank = LoraBank({n: states[n]["path"] for n in states}, env.model_id)
        calib_f = {c: env.facts(c) for c in calib}
        with _timed(ctx, "teacher"):
            teacher = teacher_cache(bank, calib_f, A, tok, seed)
            scales = {l: sigma_scales(bank, calib_f, A, tok, l, teacher, seed) for l in langs}
        parent_model = load_model(env.model_id)
        par, bg = _parallel(ctx.data_dir), _background(ctx.data_dir)
        # 3) plumbing check (protocol v2): the reader must fit 32 paired calibration facts
        if reuse:      # answer-only check, no locality term: unaffected by the 29 Dec cause; smoke tests below cover each arm
            dbg = dict(json.load(open(os.path.join(ctx.run_dir, "decisive.json")))["debug"], source="first decisive session")
        else:
            dbg = _debug_overfit(env, bank, calib_f, langs[0], seed)
        out["debug"] = dbg; save()
        if dbg["status"] != "PASS":
            out["status"] = "FAIL"
            out["reason"] = "debug overfit failed: reader plumbing cannot fit 32 paired facts; no reader results"
            return out
        # 4) arms R1, R2, R3, R5 x RU, HI; 400 steps, saves 100/200/400; checkpoint chosen on V
        vsel = {}
        for l in langs:
            for arm in ARMS:
                if ctx.should_stop():
                    raise TimeCap(f"before reader {arm} {l}")
                d = ctx.job_dir(f"reader_{arm}_{l}", {"seed": seed, "calib": calib, "recipe": RECIPE})
                if not Ctx.done(d):
                    with _timed(ctx, f"smoke_{arm}_{l}"):       # safeguard (29 Dec): 20 steps, all finite, before the arm
                        sm = train_reader(arm, l, bank, calib_f, A, tok, d + "_smoke", teacher=teacher, scales=scales[l],
                                          parent=parent_model if arm == "R2_align" else None, parallel=par.get(l),
                                          background=bg.get(l), seed=seed, steps=SMOKE_STEPS, save_steps=[])
                    out.setdefault("smoke", {})[f"{arm}|{l}"] = {"status": sm["status"], "nonfinite": sm.get("nonfinite"),
                                                                 "loss_first": sm["steps"][0]["loss"] if sm["steps"] else None,
                                                                 "loss_last": sm["steps"][-1]["loss"] if sm["steps"] else None}
                    save()
                    if sm["status"] != "ok":
                        raise HardStop(f"smoke test non-finite: {arm} {l}: {sm.get('nonfinite')}")
                    with _timed(ctx, f"reader_{arm}_{l}"):
                        log = train_reader(arm, l, bank, calib_f, A, tok, d, teacher=teacher, scales=scales[l],
                                           parent=parent_model if arm == "R2_align" else None,
                                           parallel=par.get(l), background=bg.get(l), seed=seed, should_stop=ctx.should_stop)
                        if log.get("status") == "time_cap":
                            raise TimeCap(f"during reader {arm} {l}")
                        if log.get("nonfinite_steps"):
                            raise HardStop(f"non-finite reader loss or gradient: {arm} {l}: {log.get('nonfinite')}")
                        sel = _select_on_V(env, bank, log, l, val)
                    Ctx.mark_done(d, {"log": log, "selection": sel})
                vsel[(arm, l)] = Ctx.done(d)["selection"]
                ctx.log_event("reader", {"arm": arm, "lang": l, "v_paired": round(vsel[(arm, l)]["best_v"], 1),
                                         "step": vsel[(arm, l)]["step"]})
        out["vselect"] = {f"{a}|{l}": v for (a, l), v in vsel.items()}
        del parent_model; _free()
        # 5) lock BEFORE any reader touches P: ours = better of R3/R5, baseline = better of R1/R2 (V, RU/HI average)
        macro = lambda a: float(np.mean([vsel[(a, l)]["best_v"] for l in langs]))
        ours, base = lock_choice(macro)
        locked = {"ours": ours, "best_baseline": base, "v_macro": {a: macro(a) for a in ARMS},
                  "v_any_healthy": {a: all(vsel[(a, l)]["any_healthy"] for l in langs) for a in ARMS},
                  "ckpt": {f"{a}|{l}": vsel[(a, l)]["path"] for a in ARMS for l in langs},
                  "checksums": {f"{a}|{l}": vsel[(a, l)]["checksum"] for a in ARMS for l in langs},
                  "locked_at": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
        ctx.save(f"{tag}_locked.json", locked)
        out["locked"] = locked; save()
        ctx.log_event("locked", {"ours": ours, "baseline": base, "v_macro": {a: round(v, 1) for a, v in locked["v_macro"].items()}})
        # 6) P1+P2 evaluation of every arm, then the method verdict
        with _timed(ctx, "p_eval"):
            res = evaluate_arms(env, bank, decision, langs, locked, parent, prem_rows, pred_file)
        out["method_metrics"] = res["metrics"]
        out["retention"] = res["retention"]
        out["evaluated_at"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        out["method"] = method_verdict(res, ours, base, langs)
        out["status"] = "DONE"
    except HardStop as e:
        out["status"], out["reason"] = "HARD_STOP", str(e)
    except TimeCap as e:
        out["status"], out["reason"] = "INCOMPLETE", f"time cap: {e}"
    except Exception as e:
        out["status"], out["reason"] = "ERROR", repr(e)
        raise
    finally:
        out["minutes"] = round(ctx.minutes(), 1)
        out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        save()
        try:
            write_report(ctx.run_dir, out, "DECISIVE_METHOD_REPORT.md" if reuse else "DECISIVE_REPORT.md")
        except Exception as e:                                   # the report never hides the run's own outcome
            print(f"decisive report failed: {e!r}", flush=True)
    return out


def _f(x, nd=1):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _ci(d):
    return f"{_f(d['est'])} [{_f(d['lo'])}, {_f(d['hi'])}]"


def write_report(run_dir: str, out: Dict, name: str = "DECISIVE_REPORT.md") -> None:
    L = [f"# Decisive run (LoRA lr {RECIPE['lr']}, step {RECIPE['step']}): {out.get('status')}", ""]
    if out.get("reason"):
        L += [f"Reason: {out['reason']}", ""]
    st = out.get("states", {})
    if st:
        L += ["## Written states (recorded; health judged at the end)", "",
              "| state | EN held-out | supplied EN / DE / RU / HI | perplexity ratio EN / DE / RU / HI |", "|---|---|---|---|"]
        for n, v in st.items():
            L.append(f"| {n} | {_f(v['en_acc_heldout'])} | " + " / ".join(_f(v[l]['ctx_acc']) for l in C.LANGS) + " | "
                     + " / ".join(_f(v[l]['ppl_ratio'], 3) for l in C.LANGS) + " |")
        L.append("")
    p = out.get("premise")
    if p:
        L += [f"## Premise (P1+P2, no reader): {p['verdict']}", "", p["rule"], "",
              "| language | closed-book paired | supplied-fact paired | supplied acc world A / B | closed gap EN-l | "
              "supplied gap EN-l | excess gap (closed - supplied) |", "|---|---|---|---|---|---|---|"]
        for l in C.LANGS:
            g = (lambda k: _ci(p[k][l]) if l in p[k] else "-")
            L.append(f"| {l.upper()} | {_f(p['closed'][l]['paired_changed'])} | {_f(p['supplied'][l]['paired_changed'])} | "
                     f"{_f(p['supplied'][l]['acc_A'])} / {_f(p['supplied'][l]['acc_B'])} | {g('closed_gap')} | "
                     f"{g('supplied_gap')} | {g('excess_gap')} |")
        L += ["", f"Checks: {json.dumps(p['checks'])}", ""]
    m = out.get("method")
    if m:
        lk = out["locked"]
        L += [f"## Method (RU, HI): {m['verdict']}", "", m["rule"], "",
              f"Locked on V before P: ours = {lk['ours']}, baseline = {lk['best_baseline']}; V paired (RU/HI average): "
              + ", ".join(f"{a} {_f(v)}" for a, v in lk["v_macro"].items()), "",
              "| arm | RU paired | HI paired | RU supplied acc / drop vs none | HI supplied acc / drop vs none | "
              "perplexity ratio RU / HI | Belebele QA drop RU / HI (95% CI) |", "|---|---|---|---|---|---|---|"]
        mm, rt = out["method_metrics"], out["retention"]
        for a in mm:
            L.append(f"| {a} | {_f(mm[a]['ru']['paired_changed'])} | {_f(mm[a]['hi']['paired_changed'])} | "
                     f"{_f(rt[a]['ru']['ctx_acc'])} / {_f(rt[a]['ru']['ctx_drop_vs_no_reader'])} | "
                     f"{_f(rt[a]['hi']['ctx_acc'])} / {_f(rt[a]['hi']['ctx_drop_vs_no_reader'])} | "
                     f"{_f(rt[a]['ru']['ppl_ratio_vs_parent'], 3)} / {_f(rt[a]['hi']['ppl_ratio_vs_parent'], 3)} | "
                     f"{_ci(rt[a]['ru']['qa_drop_vs_parent'])} / {_ci(rt[a]['hi']['qa_drop_vs_parent'])} |")
        c = m["contrasts"]
        L += ["", "| contrast (points, entity-clustered 95% CI) | RU/HI average | RU | HI |", "|---|---|---|---|",
              f"| ours - baseline | {_ci(c['ours_vs_base'])} | {_ci(c['ours_vs_base_lang']['ru'])} | {_ci(c['ours_vs_base_lang']['hi'])} |",
              f"| ours - no reader | {_ci(c['ours_vs_none'])} | {_ci(c['ours_vs_none_lang']['ru'])} | {_ci(c['ours_vs_none_lang']['hi'])} |",
              f"| R3 - R1 (pairing ablation) | {_ci(c['pairing_R3_vs_R1'])} | | |",
              f"| R5 - R3 (effect term) | {_ci(c['effect_R5_vs_R3'])} | | |",
              f"| R2 - no reader | {_ci(c['align_R2_vs_none'])} | | |", "",
              f"Checks: {json.dumps(m['checks'])}", ""]
    if out.get("debug"):
        L += [f"Debug overfit (RU): {out['debug'].get('status')}, paired train {_f(out['debug'].get('paired_train'))}", ""]
    L.append(f"Minutes in this run: {out.get('minutes')}")
    open(os.path.join(run_dir, name), "w", encoding="utf-8").write("\n".join(L) + "\n")
