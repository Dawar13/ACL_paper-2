"""Phase 1b controller (owner decision 29 Dec 2026 morning). One GPU job; profile -> Step A -> Step B only on Step A GO.
Everything is measured and judged at the end; hard stop only for non-finite values or perplexity above x2.
W0 (plain LoRA) is the recorded decisive session: states (code 59e9d11c0a94), premise rows, cross-diagnosis rows.
Usage (repo root, VM): python scripts/xl_phase1b.py --max-minutes 52
Outputs (runs/xl_v2): phase1b.json, phase1b_predictions.jsonl, PHASE1B_REPORT.md, phase1b_status.txt."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xl import config as C                                    # noqa: E402
from xl import metrics as M                                   # noqa: E402
from xl import phase1b as P                                   # noqa: E402
from xl.control import Ctx, Lock                              # noqa: E402
from xl.evaluate import run_facts                             # noqa: E402
from xl.health import ppl                                     # noqa: E402
from xl.reader import LoraBank                                # noqa: E402
from xl.stages import Env                                     # noqa: E402

CODE_W0 = "59e9d11c0a94"
DECISION = ["P1", "P2"]


def job(run, name, cfg, code):
    jid = hashlib.sha256(json.dumps({"name": name, "cfg": cfg, "code": code}, sort_keys=True, default=str).encode()).hexdigest()[:10]
    return os.path.join(run, "jobs", f"{name}__{jid}")


def recorded_w0(run):
    """W0 rows from the decisive session: closed/supplied (R0_none) and the cross diagnosis (ru>en, hi>en)."""
    closed, sup, cross = ({l: [] for l in C.LANGS} for _ in range(3))
    drop = {"writer", "split", "reader", "probe"}
    for line in open(os.path.join(run, "decisive_predictions.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r.get("reader") == "R0_none" and r.get("split") == "P1+P2":
            (closed if r["condition"] == "closed" else sup)[r["q_lang"]].append({k: v for k, v in r.items() if k not in drop})
    for line in open(os.path.join(run, "cross_diag_predictions.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r["probe"] in ("ru>en", "hi>en"):
            cross[r["q_lang"]].append({k: v for k, v in r.items() if k not in drop})
    states = json.load(open(os.path.join(run, "decisive.json")))["states"]
    return closed, sup, {l: cross[l] for l in P.TARGETS}, {s: states[s] for s in ("P1A", "P1B", "P2A", "P2B")}


def evaluate_state(env, m, s, w, parent):
    """Closed-book and supplied-fact rows in 4 languages, RU/HI question -> English answer, perplexity vs the parent."""
    F = env.facts(s)
    rows = {"closed": {}, "supplied": {}, "cross": {}}
    for l in C.LANGS:
        rows["closed"][l] = run_facts(m, env.tok, F, env.assets, w, l, l, "heldout")
        rows["supplied"][l] = run_facts(m, env.tok, F, env.assets, w, l, l, "heldout", "context")
    for l in P.TARGETS:
        rows["cross"][l] = run_facts(m, env.tok, F, env.assets, w, l, "en", "heldout")
    v = {"en_acc_heldout": 100 * float(np.mean([r["correct"] for r in rows["closed"]["en"]]))}
    for l in C.LANGS:
        v[l] = {"ppl_ratio": ppl(m, env.tok, env.bsets[l]["dec_docs"])["ppl"] / parent["dec"][w][l]["ppl"],
                "sup_acc": 100 * float(np.mean([r["correct"] for r in rows["supplied"][l]]))}
    return rows, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/xl_v2")
    ap.add_argument("--data", default="data")
    ap.add_argument("--max-minutes", type=float, required=True)
    ap.add_argument("--step-b-layer", type=int, default=None,
                    help="owner go-ahead 29 Dec 05:30 IST: Step A recorded INVALID (no manipulation effect); "
                         "run Step B only, at this layer fixed in advance")
    a = ap.parse_args()
    only_b = a.step_b_layer is not None
    tag = "phase1b_stepb" if only_b else "phase1b"          # the Step A record (phase1b*.json) is never overwritten
    ctx = Ctx(a.run, a.data, tag, a.max_minutes, True, ".")
    status_file = os.path.join(a.run, f"{tag}_status.txt")
    out = {"status": "RUNNING", "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "code": ctx.code, "code_w0": CODE_W0,
           "layers": P.LAYERS, "lambda": P.LAMBDA, "w_kl": P.W_KL, "recipe": P.RECIPE, "concept_text": P.CONCEPT_TEXT}
    if only_b:
        out.update(layer=a.step_b_layer, step_a={"status": "INVALID", "reason": "no manipulation effect (owner go-ahead "
                   "29 Dec 05:30 IST); layer fixed in advance at the middle of 28 layers"})
    save = lambda: ctx.save(f"{tag}.json", out)
    pred = lambda rows, extra: ctx.append_rows(f"{tag}_predictions.jsonl", rows, extra)
    with Lock(os.path.join(a.run, "LOCK")):
        try:
            env = Env(ctx)
            tok, A = env.tok, env.assets
            parent = json.load(open(os.path.join(a.run, "jobs", "parent__11bb2f9874", "parent.json")))
            paths = {f"{s}{w}": Ctx.done(job(a.run, f"state_lora_{s}_{w}", P.RECIPE, CODE_W0))["path"]
                     for s in ["V"] + DECISION for w in "AB"}
            bank = LoraBank(paths, env.model_id)
            facts = {s: env.facts(s) for s in ["V"] + DECISION}
            pools = sorted({f["pool"] for fs in facts.values() for f in fs})
            with bank.model.disable_adapter():
                conc = P.concept_vectors(bank.model, tok, A, pools, [a.step_b_layer] if only_b else P.LAYERS)
            out["profile"] = {}
            if not only_b:
                # ---- profile: patched scoring rate
                t = time.time()
                m = bank.use("VA")
                P.oracle_rows(m, tok, A, facts["V"][:20], "A", "hi", conc, [14], with_o0=False)
                n_it = sum(1 for f in facts["V"][:20] if f["changed"]) * 2 * 2
                out["profile"]["patched_items_per_s"] = round(n_it / (time.time() - t), 1)
            # ---- profile: anchored-writer step time (5 steps, also a finite-values smoke test)
            t = time.time()
            kl = P.kl_texts(a.data)
            lg = P.train_anchored("W1_concept4", facts["P1"], "A", "P1", tok, A, os.path.join(a.run, f"{tag}_profile"),
                                  a.step_b_layer if only_b else 14, conc, kl, stop_step=5, model_id=env.model_id)
            out["profile"]["anchored_step_s"] = round((time.time() - t) / 5, 2)
            out["profile"]["profile_log_status"] = lg["status"]
            if lg["status"] != "ok":
                raise P.HardStop(f"profile writer: {lg.get('nonfinite')}")
            ctx.log_event("profile", out["profile"]); save()
            if only_b:
                layer = a.step_b_layer
            if not only_b:
                # ---- Step A: layer on V (O2, RU/HI average), every layer reported; then P1+P2 at that layer
                v_rows = {l: {} for l in P.TARGETS}
                for w in "AB":
                    m = bank.use("V" + w)
                    for l in P.TARGETS:
                        r = P.oracle_rows(m, tok, A, facts["V"], w, l, conc, P.LAYERS)
                        for k, v in r.items():
                            v_rows[l].setdefault(k, []).extend(v)
                            pred(v, {"phase": "A", "split": "V", "cond": k})
                out["step_a_V"] = {l: {k: M.rate(v, True, "paired") for k, v in v_rows[l].items()} for l in P.TARGETS}
                layer = P.choose_layer(v_rows)
                out["layer"] = layer
                ctx.log_event("layer", {"layer": layer, "V_O2": {l: {L: round(out["step_a_V"][g][f"O2@{L}"], 1) for g in P.TARGETS}
                                                                for l, L in enumerate(P.LAYERS)}}); save()
                p_rows = {l: {"O0": [], "O1": [], "O2": []} for l in P.TARGETS}
                for s in DECISION:
                    for w in "AB":
                        m = bank.use(s + w)
                        for l in P.TARGETS:
                            r = P.oracle_rows(m, tok, A, facts[s], w, l, conc, [layer])
                            for k, key in (("O0", "O0"), (f"O1@{layer}", "O1"), (f"O2@{layer}", "O2")):
                                p_rows[l][key] += r[k]
                                pred(r[k], {"phase": "A", "split": s, "cond": key, "layer": layer})
                rec = json.load(open(os.path.join(a.run, "decisive_premise.json")))
                out["step_a"] = P.step_a_verdict(p_rows, {l: rec["closed"][l]["paired_changed"] for l in P.TARGETS}, layer)
                ctx.log_event("step_a", {"status": out["step_a"]["status"], "reason": out["step_a"]["reason"],
                                         **{l: {k: round(out["step_a"]["lang"][l][k], 1) for k in ("O0", "O1", "O2")} for l in P.TARGETS}})
                out["minutes_step_a"] = round(ctx.minutes(), 1); save()
                if out["step_a"]["status"] != "GO":
                    out["status"] = "STEP_A_" + out["step_a"]["status"]
                    return
            # ---- Step B: W1, W3, W2 (verdict arms first); W0 = recorded decisive session
            c0, s0, x0, v0 = recorded_w0(a.run)
            closed, sup, cross, states = {"W0_plain": c0}, {"W0_plain": s0}, {"W0_plain": x0}, {"W0_plain": v0}
            have = ["W0_plain"]
            out["step_b"] = {"arms_done": [], "arms_skipped": [], "logs": {}}
            for arm in P.ARMS_B:
                t_arm = time.time()
                last = out.get("arm_minutes", 0)
                if last and ctx.remaining() < 1.1 * last + C.SHUTDOWN_RESERVE_MIN:
                    out["step_b"]["arms_skipped"].append({"arm": arm, "reason": f"{ctx.remaining():.1f} min left < 1.1 x {last:.1f}"})
                    save(); continue
                closed[arm], sup[arm], cross[arm], states[arm] = ({l: [] for l in C.LANGS}, {l: [] for l in C.LANGS},
                                                                 {l: [] for l in P.TARGETS}, {})
                ok = True
                for s in DECISION:
                    for w in "AB":
                        d = os.path.join(a.run, "phase1b_states", f"{arm}_{s}_{w}")
                        lg = P.train_anchored(arm, facts[s], w, s, tok, A, d, layer, conc, kl, model_id=env.model_id,
                                              should_stop=ctx.should_stop)
                        out["step_b"]["logs"][f"{arm}|{s}{w}"] = {k: lg.get(k) for k in ("status", "final_step", "nonfinite", "path")}
                        out["step_b"]["logs"][f"{arm}|{s}{w}"]["last"] = lg["steps"][-1] if lg["steps"] else None
                        out["step_b"]["logs"][f"{arm}|{s}{w}"]["first"] = lg["steps"][0] if lg["steps"] else None
                        save()
                        if lg["status"] == "nonfinite":
                            raise P.HardStop(f"non-finite writer {arm} {s}{w}: {lg['nonfinite']}")
                        if lg["status"] != "ok":
                            ok = False; break
                        from xl.writers import load_state
                        m, _ = load_state("lora", lg["path"], env.model_id)
                        rows, v = evaluate_state(env, m, s, w, parent)
                        del m; torch.cuda.empty_cache()
                        states[arm][s + w] = v
                        ctx.log_event("state", {"arm": arm, "state": s + w, "en": round(v["en_acc_heldout"], 1),
                                                **{l: round(v[l]["ppl_ratio"], 3) for l in C.LANGS}})
                        bad = [l for l in C.LANGS if not np.isfinite(v[l]["ppl_ratio"]) or v[l]["ppl_ratio"] > 2.0]
                        if bad:
                            raise P.HardStop(f"perplexity above x2 or non-finite: {arm} {s}{w} {bad}")
                        for k in ("closed", "supplied"):
                            for l in C.LANGS:
                                (closed if k == "closed" else sup)[arm][l] += rows[k][l]
                                pred(rows[k][l], {"phase": "B", "arm": arm, "split": s, "cond": k})
                        for l in P.TARGETS:
                            cross[arm][l] += rows["cross"][l]
                            pred(rows["cross"][l], {"phase": "B", "arm": arm, "split": s, "cond": "cross"})
                    if not ok:
                        break
                if not ok:
                    out["step_b"]["arms_skipped"].append({"arm": arm, "reason": "time cap during training"})
                    save(); break
                have.append(arm); out["step_b"]["arms_done"].append(arm)
                out["arm_minutes"] = (time.time() - t_arm) / 60
                save()
            tab = {}
            for arm in have:
                tab[arm] = {"closed_paired": {l: M.rate(closed[arm][l], True, "paired") for l in C.LANGS},
                            "supplied_paired": {l: M.rate(sup[arm][l], True, "paired") for l in C.LANGS},
                            "excess_gap": {l: M.gap_beyond_supplied(closed[arm]["en"], closed[arm][l], sup[arm]["en"], sup[arm][l])
                                           for l in C.LANGS if l != "en"},
                            "cross_to_en_paired": {l: M.rate(cross[arm][l], True, "paired") for l in P.TARGETS},
                            "en_acc_heldout": {s: v["en_acc_heldout"] for s, v in states[arm].items()},
                            "ppl_ratio": {s: {l: v[l]["ppl_ratio"] for l in C.LANGS} for s, v in states[arm].items()}}
            out["step_b"]["table"] = tab
            out["step_b"]["verdict"] = P.step_b_verdict(closed, sup, states, have)
            out["status"] = "DONE"
        except P.HardStop as e:
            out["status"], out["reason"] = "HARD_STOP", str(e)
        except Exception as e:
            import traceback
            out["status"], out["reason"] = "ERROR", repr(e)[:500]
            out["traceback"] = traceback.format_exc()[-3000:]
            raise
        finally:
            out["minutes"] = round(ctx.minutes(), 1)
            out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
            save()
            open(status_file, "w").write(out["status"] + "\n")
            print("phase1b finished:", out["status"], out.get("reason", ""), flush=True)


if __name__ == "__main__":
    main()
