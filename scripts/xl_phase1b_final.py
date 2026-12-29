"""Phase 1b Step B, final owner instruction (29 Dec 2026 05:30 IST). One GPU job, after the 05:30 Step B controller (tag
phase1b_stepb) has trained and evaluated W1 and been stopped. Runs W0K (matched control), W3 (uniform answer language), then
W2 if time allows; each arm: 20-step smoke test, then P1/P2 x A/B, each state evaluated right after training.
W0 = recorded plain LoRA (decisive session); W1 = read from phase1b_stepb outputs (identical specification).
Usage (repo root, VM): python scripts/xl_phase1b_final.py --max-minutes N
Outputs (runs/xl_v2): phase1b_final.json, phase1b_final_predictions.jsonl, phase1b_concepts_l14.npz, phase1b_final_status.txt."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from xl import config as C                                    # noqa: E402
from xl import metrics as M                                   # noqa: E402
from xl import phase1b as P                                   # noqa: E402
from xl.control import Ctx, Lock                              # noqa: E402
from xl.health import ppl                                     # noqa: E402
from xl.modeling import load_model                            # noqa: E402
from xl.stages import Env                                     # noqa: E402
from xl.writers import load_state                             # noqa: E402

_spec = importlib.util.spec_from_file_location("xl_phase1b_ctl", os.path.join(ROOT, "scripts", "xl_phase1b.py"))
CTL = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(CTL)
DECISION, LAYER, SMOKE_STEPS = ["P1", "P2"], 14, 20
META = {"phase", "arm", "split", "cond", "writer", "reader", "probe", "layer"}


def strip(r):
    return {k: v for k, v in r.items() if k not in META}


def recorded_w1(run, env, parent, recompute_near=0.001):
    """W1 from the phase1b_stepb controller: rows, per-state English held-out (from rows) and perplexity ratios (state
    events, 3 decimals; recomputed exactly if within `recompute_near` of x1.10 or x2)."""
    d = json.load(open(os.path.join(run, "phase1b_stepb.json")))
    assert "W1_concept4" in d["step_b"]["arms_done"], "W1 not complete in phase1b_stepb"
    closed, sup, cross = ({l: [] for l in C.LANGS} for _ in range(3))
    by_state = {}
    for line in open(os.path.join(run, "phase1b_stepb_predictions.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        if r.get("phase") != "B" or r.get("arm") != "W1_concept4":
            continue
        k = r["cond"]
        (closed if k == "closed" else sup if k == "supplied" else cross)[r["q_lang"]].append(strip(r))
        if k == "closed" and r["q_lang"] == "en":
            by_state.setdefault(r["split"] + r["world"], []).append(r["correct"])
    ev = {}
    for line in open(os.path.join(run, "events.jsonl"), encoding="utf-8"):
        e = json.loads(line)
        if e.get("stage") == "phase1b_stepb" and e.get("kind") == "state" and e.get("arm") == "W1_concept4":
            ev[e["state"]] = e
    states, recomputed = {}, []
    for st, cs in by_state.items():
        v = {"en_acc_heldout": 100 * float(np.mean(cs)), "ppl_source": "state event (3 decimals)"}
        for l in C.LANGS:
            v[l] = {"ppl_ratio": float(ev[st][l])}
        if any(min(abs(v[l]["ppl_ratio"] - 1.10), abs(v[l]["ppl_ratio"] - 2.0)) <= recompute_near for l in C.LANGS):
            m, _ = load_state("lora", d["step_b"]["logs"][f"W1_concept4|{st}"]["path"], env.model_id)
            for l in C.LANGS:
                v[l]["ppl_ratio"] = ppl(m, env.tok, env.bsets[l]["dec_docs"])["ppl"] / parent["dec"][st[-1]][l]["ppl"]
            v["ppl_source"] = "recomputed (near a threshold)"; recomputed.append(st)
            del m; torch.cuda.empty_cache()
        states[st] = v
    assert sorted(states) == ["P1A", "P1B", "P2A", "P2B"], sorted(states)
    logs = {k.split("|")[1]: v for k, v in d["step_b"]["logs"].items() if k.startswith("W1_concept4|")}
    return closed, sup, {l: cross[l] for l in P.TARGETS}, states, logs, recomputed


def table(closed, sup, cross, states, arm):
    kinds = ("acc_A", "acc_B", "paired")
    return {"closed": {l: {k: M.rate(closed[arm][l], True, k) for k in kinds} for l in C.LANGS},
            "closed_unchanged_paired": {l: M.rate(closed[arm][l], False, "paired") for l in C.LANGS},
            "supplied": {l: {k: M.rate(sup[arm][l], True, k) for k in kinds} for l in C.LANGS},
            "excess_gap": {l: M.gap_beyond_supplied(closed[arm]["en"], closed[arm][l], sup[arm]["en"], sup[arm][l])
                           for l in C.LANGS if l != "en"},
            "cross_to_en": {l: {k: M.rate(cross[arm][l], True, k) for k in kinds} for l in P.TARGETS},
            "en_acc_heldout": {s: v["en_acc_heldout"] for s, v in states[arm].items()},
            "ppl_ratio": {s: {l: v[l]["ppl_ratio"] for l in C.LANGS} for s, v in states[arm].items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/xl_v2")
    ap.add_argument("--data", default="data")
    ap.add_argument("--max-minutes", type=float, required=True)
    a = ap.parse_args()
    tag = "phase1b_final"
    ctx = Ctx(a.run, a.data, tag, a.max_minutes, True, ".")
    status_file = os.path.join(a.run, f"{tag}_status.txt")
    out = {"status": "RUNNING", "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "code": ctx.code, "layer": LAYER,
           "lambda": P.LAMBDA, "w_kl": P.W_KL, "recipe": P.RECIPE, "concept_text": P.CONCEPT_TEXT, "arms": P.ARMS_FINAL,
           "smoke_steps": SMOKE_STEPS}
    save = lambda: ctx.save(f"{tag}.json", out)
    pred = lambda rows, extra: ctx.append_rows(f"{tag}_predictions.jsonl", rows, extra)
    with Lock(os.path.join(a.run, "LOCK")):
        try:
            env = Env(ctx)
            tok, A = env.tok, env.assets
            parent = json.load(open(os.path.join(a.run, "jobs", "parent__11bb2f9874", "parent.json")))
            facts = {s: env.facts(s) for s in DECISION}
            pools = sorted({f["pool"] for fs in [env.facts(s) for s in ["V"] + DECISION] for f in fs})   # same as phase1b_stepb
            pm = load_model(env.model_id)
            pm.eval()
            with torch.no_grad():
                conc = P.concept_vectors(pm, tok, A, pools, [LAYER])
            del pm; torch.cuda.empty_cache()
            keys = sorted(conc[LAYER])
            np.savez_compressed(os.path.join(a.run, "phase1b_concepts_l14.npz"),
                                keys=np.array([f"{p}|{o}" for p, o in keys]),
                                avg=np.stack([conc[LAYER][k]["avg"].cpu().numpy() for k in keys]),
                                en=np.stack([conc[LAYER][k]["en"].cpu().numpy() for k in keys]))
            kl = P.kl_texts(a.data)
            c0, s0, x0, v0 = CTL.recorded_w0(a.run)
            c1, s1, x1, v1, logs1, rec1 = recorded_w1(a.run, env, parent)
            closed = {"W0_plain": c0, "W1_concept4": c1}
            sup = {"W0_plain": s0, "W1_concept4": s1}
            cross = {"W0_plain": x0, "W1_concept4": x1}
            states = {"W0_plain": v0, "W1_concept4": v1}
            have = ["W0_plain", "W1_concept4"]
            out["w1"] = {"source": "phase1b_stepb controller (identical specification)", "ppl_recomputed": rec1,
                         "logs": logs1, "n_rows": {l: len(c1[l]) for l in C.LANGS}}
            out["arms_done"], out["arms_skipped"], out["logs"], out["smoke"] = [], [], {}, {}
            save()
            for arm in P.ARMS_FINAL:
                t_arm = time.time()
                last = out.get("arm_minutes", 0)
                if last and ctx.remaining() < 1.1 * last + C.SHUTDOWN_RESERVE_MIN:
                    out["arms_skipped"].append({"arm": arm, "reason": f"{ctx.remaining():.1f} min left < 1.1 x {last:.1f} + reserve"})
                    save(); continue
                sm = P.train_anchored(arm, facts["P1"], "A", "P1", tok, A, os.path.join(a.run, f"{tag}_smoke", arm), LAYER,
                                      conc, kl, stop_step=SMOKE_STEPS, model_id=env.model_id)
                out["smoke"][arm] = {"status": sm["status"], "final_step": sm.get("final_step"), "nonfinite": sm.get("nonfinite"),
                                     "first": sm["steps"][0] if sm["steps"] else None, "last": sm["steps"][-1] if sm["steps"] else None}
                save()
                if sm["status"] == "nonfinite":
                    raise P.HardStop(f"smoke test non-finite: {arm}: {sm.get('nonfinite')}")
                if sm["status"] != "ok":
                    out["arms_skipped"].append({"arm": arm, "reason": "time cap during smoke test"}); save(); break
                closed[arm], sup[arm], cross[arm], states[arm] = ({l: [] for l in C.LANGS}, {l: [] for l in C.LANGS},
                                                                 {l: [] for l in P.TARGETS}, {})
                complete = True
                for s in DECISION:
                    for w in "AB":
                        d = os.path.join(a.run, "phase1b_states", f"{arm}_{s}_{w}")
                        lg = P.train_anchored(arm, facts[s], w, s, tok, A, d, LAYER, conc, kl, model_id=env.model_id,
                                              should_stop=ctx.should_stop)
                        out["logs"][f"{arm}|{s}{w}"] = {k: lg.get(k) for k in ("status", "final_step", "nonfinite", "path")}
                        out["logs"][f"{arm}|{s}{w}"].update(first=lg["steps"][0] if lg["steps"] else None,
                                                            last=lg["steps"][-1] if lg["steps"] else None)
                        save()
                        if lg["status"] == "nonfinite":
                            raise P.HardStop(f"non-finite writer {arm} {s}{w}: {lg['nonfinite']}")
                        if lg["status"] != "ok":
                            complete = False; break
                        m, _ = load_state("lora", lg["path"], env.model_id)
                        rows, v = CTL.evaluate_state(env, m, s, w, parent)
                        del m; torch.cuda.empty_cache()
                        states[arm][s + w] = v
                        ctx.log_event("state", {"arm": arm, "state": s + w, "en_acc": round(v["en_acc_heldout"], 1),
                                                **{f"ppl_{l}": round(v[l]["ppl_ratio"], 3) for l in C.LANGS}})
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
                    if not complete:
                        break
                if not complete:
                    out["arms_skipped"].append({"arm": arm, "reason": "time cap during training",
                                                "states_evaluated": sorted(states[arm])})
                    out.setdefault("partial", {})[arm] = sorted(states[arm])
                    del closed[arm], sup[arm], cross[arm], states[arm]
                    save(); break
                have.append(arm); out["arms_done"].append(arm)
                out["arm_minutes"] = (time.time() - t_arm) / 60
                save()
            out["table"] = {arm: table(closed, sup, cross, states, arm) for arm in have}
            out["verdict"] = P.step_b_final_verdict(closed, sup, states, have)
            out["status"] = "DONE"
        except P.HardStop as e:
            out["status"], out["reason"] = "HARD_STOP", str(e)
        except Exception as e:
            import traceback
            out["status"], out["reason"] = "ERROR", repr(e)[:500]
            out["traceback"] = traceback.format_exc()[-3000:]
        finally:
            out["minutes"] = round(ctx.minutes(), 1)
            out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
            save()
            open(status_file, "w").write(out["status"] + "\n")
            print("phase1b_final finished:", out["status"], out.get("reason", ""), flush=True)


if __name__ == "__main__":
    main()
