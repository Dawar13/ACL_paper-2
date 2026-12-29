"""Evidence dossier, Part B controller (owner request 29 Dec 2026). One GPU job, information only.
Steps: check (tail scorer == Phase 1 scorer) -> B0 teacher -> B1 read-complete layer -> B2 state patching ->
B3 geometry (parent part) -> B4 plain LoRA (retrained, frozen recipe) -> B3 (W0 part) -> B5 structural probe.
Hard stop only for non-finite values. A step that fails twice is recorded and skipped. Time cap checked between steps.
Usage (repo root, VM): python scripts/xl_dossier_gpu.py --max-minutes 80
Outputs (runs/dossier): dossier_b.json, dossier_b_predictions.jsonl, status.txt."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import re
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xl import config as C                                    # noqa: E402
from xl import dossier as D                                   # noqa: E402
from xl import metrics as M                                   # noqa: E402
from xl import phase1b as P                                   # noqa: E402
from xl.control import Ctx, Lock                              # noqa: E402
from xl.evaluate import items_for, run_facts, score_items     # noqa: E402
from xl.modeling import answer_ids, layers, load_model        # noqa: E402
from xl.stages import Env                                     # noqa: E402
from xl.writers import load_state, train_writer               # noqa: E402

DECISION = ["P1", "P2"]
LANGS = C.LANGS
TARGETS = ["de", "ru", "hi"]
EVEN = list(range(0, D.N_LAYERS, 2))                    # 0, 2, ..., 26 (1.5B); the run uses the model's block count
ZERO_LS = [7, 11, 14, 17, 20, 23]
RESERVE_B45 = 33.0                                             # minutes kept for B4/B5: B1/B2 sweeps stop refining below it
W0_EN_RECORDED = 89.6                                          # mean EN held-out of the recorded W0 states (PHASE1_REPORT)
RECIPE = {"lr": 2e-4, "step": 150}


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


HERE = os.path.dirname(os.path.abspath(__file__))
CTL = _load("xl_phase1b_ctl", os.path.join(HERE, "xl_phase1b.py"))        # evaluate_state (Phase 1b, unchanged)
FIN = _load("xl_phase1b_fin", os.path.join(HERE, "xl_phase1b_final.py"))  # table() (Phase 1b, unchanged)


class HardStop(Exception):
    pass


def finite(rows, where):
    bad = [r for r in rows if not np.isfinite(r["lp_gold"])]
    if bad:
        raise HardStop(f"non-finite log-probability in {where} ({len(bad)} rows)")


def key(it):
    return (it["q_lang"], it["world"], it["fact_id"], it["template"])


def r1(x):
    return None if x is None else round(float(x), 2)


def ci(b):
    return {"est": r1(b["est"]), "lo": r1(b["lo"]), "hi": r1(b["hi"]), "n_entities": b["n_entities"]}


def summ(rows):
    s = D.lang_summary(rows)
    return {k: (ci(v) if isinstance(v, dict) else v) for k, v in s.items()}


def pooled(rows):
    return 100 * float(np.mean([r["correct"] for r in rows])) if rows else float("nan")


def lora_layers_regex(maxl: int) -> str:
    ls = "|".join(str(i) for i in range(maxl + 1))
    return rf".*\.layers\.({ls})\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/dossier")
    ap.add_argument("--data", default="data")
    ap.add_argument("--parent", default="runs/xl_v2/jobs/parent__11bb2f9874/parent.json")
    ap.add_argument("--max-minutes", type=float, required=True)
    ap.add_argument("--quick", action="store_true", help="engineering dry run: few facts, few layers")
    ap.add_argument("--reuse", default=None, help="dossier_b.json of an earlier launch: reuse its check and B0")
    ap.add_argument("--model", default=C.MODEL_ID, help="engineering dry runs only (tiny CPU model)")
    a = ap.parse_args()
    ctx = Ctx(a.run, a.data, "dossier", a.max_minutes, True, ".")
    ctx.start_watchdog()                               # hard exit at the cap (the soft stop is checked between steps)
    out = {"status": "RUNNING", "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "code": ctx.code,
           "model": C.MODEL_ID, "revision": C.MODEL_REV, "subset_seed": D.SUBSET_SEED, "boot": [C.BOOT_DRAWS_DEV, C.BOOT_SEED],
           "steps": {}, "timing_min": {}, "errors": {}}
    save = lambda: ctx.save("dossier_b.json", out)
    status = lambda s: open(os.path.join(a.run, "status.txt"), "w").write(s + "\n")
    pred = lambda rows, extra: ctx.append_rows("dossier_b_predictions.jsonl", rows, extra)
    status("RUNNING")
    with Lock(os.path.join(a.run, "LOCK")):
        env = Env(ctx, model_id=a.model)
        tok, A = env.tok, env.assets
        parent_ref = json.load(open(a.parent))
        facts = [f for s in DECISION for f in env.facts(s)]
        if a.quick:
            ents = sorted({f["entity"] for f in facts})[:12]
            facts = [f for f in facts if f["entity"] in ents]
        sub = D.subset_entities(facts, 100 if not a.quick else 6)
        out["subset"] = {"n_entities": len(sub), "n_facts": sum(f["entity"] in sub for f in facts)}
        pm = load_model(env.model_id); pm.eval()
        NL = len(layers(pm))
        even = list(range(0, NL, 2)) if not a.quick else [0, NL // 3, 2 * NL // 3, NL - 2]
        zero_ls = ZERO_LS if not a.quick else [NL // 3, 2 * NL // 3]
        out["n_layers"] = NL
        rstep = RECIPE["step"] if not a.quick else 10
        dev = next(pm.parameters()).device
        S = {}                                         # shared state between steps

        def step(name, fn, retry=True):
            if ctx.should_stop():
                out["steps"][name] = "SKIPPED (time cap)"; save(); return None
            for attempt in (1, 2):
                t0 = time.time()
                try:
                    res = fn()
                    out["steps"][name] = "DONE"
                    out["timing_min"][name] = round((time.time() - t0) / 60, 2)
                    ctx.log_event("dossier_step", {"step": name, "min": out["timing_min"][name]})
                    save()
                    return res
                except HardStop:
                    raise
                except Exception as e:  # noqa: BLE001
                    out["errors"].setdefault(name, []).append(f"attempt {attempt}: {type(e).__name__}: {e}\n"
                                                              + traceback.format_exc()[-1500:])
                    torch.cuda.empty_cache(); save()
                    if attempt == 2 or not retry:
                        out["steps"][name] = "FAILED (twice)" if attempt == 2 else "FAILED"
                        save(); return None
            return None

        # ------------------------------------------------------------ item sets (fixed order)
        def build_items():
            closed, teacher, supplied = [], [], []
            for l in LANGS:
                for w in ("A", "B"):
                    closed += items_for(facts, A, tok, w, l, l, "heldout", "closed")
                    teacher += D.teacher_items(facts, A, tok, w, l)
                    supplied += items_for(facts, A, tok, w, l, l, "heldout", "context")
            assert [key(x) for x in closed] == [key(x) for x in teacher]
            S.update(closed=closed, teacher=teacher, supplied=supplied,
                     idx={key(x): k for k, x in enumerate(closed)},
                     sub_idx=[k for k, x in enumerate(closed) if x["entity"] in sub])
            ex = [x for x in teacher if x["q_lang"] == "ru"][:2] + [x for x in teacher if x["q_lang"] == "hi"][:1]
            out["teacher_examples"] = [{"q_lang": x["q_lang"], "text": tok.decode(x["prompt"]),
                                        "fact_tokens": tok.decode([x["prompt"][k] for k in x["fact_pos"]])} for x in ex]
            return {"n_closed": len(closed), "n_teacher": len(teacher), "n_subset_items": len(S["sub_idx"])}
        out["items"] = step("items", build_items, retry=False)

        # ------------------------------------------------------------ check: tail scorer reproduces Phase 1 scoring
        # Revised before any B1/B2 result (DECISIONS_LOG 29 Dec, dossier): on the H200 in bf16 the tail scorer (last prompt
        # token run on the prefix cache) and the Phase 1 scorer (whole prompt in one pass) are different graphs, so bf16
        # rounding differs (GPU dry run: 96.9% identical predictions, max |dlp| 0.70). Correctness is checked in FP32 on the
        # GPU (FP32 weights, autocast off), where both compute the same quantity; the bf16 differences are recorded next to
        # the Phase 1 scorer's own bf16 difference between its two batching paths. B1/B2 always compare against the tail
        # scorer's own unblocked / unpatched run.
        def check():
            import xl.dossier as XDm
            import xl.modeling as XMm
            res = {}
            sets = (("closed_ru", [x for x in S["closed"] if x["q_lang"] == "ru"][:400]),
                    ("teacher_hi", [x for x in S["teacher"] if x["q_lang"] == "hi"][:400]))

            def cmp(x, y):
                d = np.array([abs(a["lp_gold"] - b["lp_gold"]) for a, b in zip(x, y)])
                return {"agree_pct": round(100 * float(np.mean([a["pred"] == b["pred"] for a, b in zip(x, y)])), 2),
                        "max_abs_dlp": round(float(d.max()), 5), "p99_abs_dlp": round(float(np.percentile(d, 99)), 5),
                        "mean_abs_dlp": round(float(d.mean()), 5)}
            m32 = load_model(env.model_id, dtype=torch.float32); m32.eval()
            for nm, its in sets:
                ref = score_items(pm, tok, its)
                XMm.SHARE_PREFIX = False
                try:
                    ref_plain = score_items(pm, tok, its)
                finally:
                    XMm.SHARE_PREFIX = True
                got = D.tail_score(pm, tok, its, [D.Cond()])["none"]
                fm = D.fact_mask_tensor(its, dev) if nm.startswith("teacher") else None
                nb = D.tail_score(pm, tok, its, [D.Block(NL, fm)])[f"block{NL}"] if fm is not None else got
                saved = (XMm.autocast, XDm.autocast)
                XMm.autocast = XDm.autocast = contextlib.nullcontext
                try:
                    ref32 = score_items(m32, tok, its)
                    got32 = D.tail_score(m32, tok, its, [D.Cond()])["none"]
                finally:
                    XMm.autocast, XDm.autocast = saved
                res[nm] = {"n": len(its), "fp32_tail_vs_phase1": cmp(ref32, got32),
                           "bf16_tail_vs_phase1": cmp(ref, got), "bf16_phase1_shared_vs_plain": cmp(ref, ref_plain),
                           "bf16_vs_fp32_phase1": cmp(ref, ref32),
                           "noblock_max_abs_dlp": round(float(max(abs(x["lp_gold"] - y["lp_gold"]) for x, y in zip(got, nb))), 6)}
            del m32; torch.cuda.empty_cache()
            ok = all(v["fp32_tail_vs_phase1"]["agree_pct"] >= 99.0 and v["fp32_tail_vs_phase1"]["max_abs_dlp"] < 0.01
                     and v["noblock_max_abs_dlp"] < 0.05 for v in res.values())
            res["ok"] = ok
            res["rule"] = ("pass iff, on both item sets, FP32 tail scorer vs FP32 Phase 1 scorer: >= 99% identical predictions "
                           "and max |d log-prob(gold)| < 0.01, and blocking from L = n_layers changes nothing (< 0.05); bf16 "
                           "numbers are reported, not gating")
            S["tail_ok"] = ok
            return res
        old = json.load(open(a.reuse, encoding="utf-8")) if a.reuse else None
        if old and old.get("steps", {}).get("check") == "DONE" and old.get("steps", {}).get("B0") == "DONE":
            out["check"] = dict(old["check"], reused_from=a.reuse)
            out["steps"]["check"] = "DONE (reused from the first full launch, same code for this step)"
            S["tail_ok"] = bool(old["check"].get("ok"))
        else:
            out["check"] = step("check", check)
        tail_ok = bool(S.get("tail_ok"))

        # ------------------------------------------------------------ B0 teacher + parent closed + Phase 1 supplied
        def b0():
            res = {}
            for nm in ("closed", "teacher", "supplied"):
                rows = score_items(pm, tok, S[nm])
                finite(rows, f"B0 {nm}")
                S[f"rows_{nm}"] = rows
                pred(rows, {"step": "B0", "model": "parent", "cond": nm})
                res[nm] = {l: summ(v) for l, v in D.by_lang(rows).items()}
            res["note"] = ("teacher = English fact line '<entity> — <English relation name>: <English value>' + target-"
                           "language instruction, question and candidates; supplied = Phase 1 supplied-fact condition "
                           "(fact line in the question language); closed = no fact line")
            return res
        if old and old.get("steps", {}).get("B0") == "DONE":
            out["B0"] = dict(old["B0"], reused_from=a.reuse)       # its rows are already in dossier_b_predictions.jsonl
            out["steps"]["B0"] = "DONE (reused from the first full launch, same code for this step)"
            out["timing_min"]["B0_first_launch"] = old.get("timing_min", {}).get("B0")
        else:
            out["B0"] = step("B0", b0)

        # ------------------------------------------------------------ B1 read-complete layer
        def b1():
            T = S["teacher"]
            fm = D.fact_mask_tensor(T, dev)
            res = {"sweep_subset": {}, "full": {}, "t_star": {}}

            def run(idx, Ls, tag):
                its = [T[k] for k in idx]
                sub_fm = fm[idx]
                got = D.tail_score(pm, tok, its, [D.Cond()] + [D.Block(L, sub_fm) for L in Ls])
                tr = got["none"]                      # teacher reference from the same scorer and batch layout
                res.setdefault("teacher_tail_acc", {})[tag] = {l: r1(pooled(v)) for l, v in D.by_lang(tr).items()}
                for L in Ls:
                    rows = got[f"block{L}"]
                    finite(rows, f"B1 block{L}")
                    pred(rows, {"step": "B1", "set": tag, "L": L})
                    for l, rl in D.by_lang(rows).items():
                        trl = [r for r in tr if r["q_lang"] == l]
                        rt = D.retention(trl, rl)
                        res["sweep_subset" if tag == "subset" else "full"].setdefault(l, {})[str(L)] = {
                            "retention_pooled": r1(rt["pooled"]), "retention_entity": ci(rt),
                            "n_teacher_correct": rt["n_teacher_correct"], "acc_all": r1(pooled(rl))}
            run(S["sub_idx"], even, "subset")
            tstar = {}
            for l in LANGS:
                sw = res["sweep_subset"][l]
                ok = [int(L) for L, v in sw.items() if v["retention_pooled"] >= 90.0]
                tstar[l] = min(ok) if ok else NL
            near = sorted({L for l in LANGS for L in range(max(0, tstar[l] - 3), min(NL, tstar[l] + 4))} - set(even))
            if near and ctx.remaining() < RESERVE_B45 + 12:
                res["truncated"] = f"+-3 refinement skipped ({ctx.remaining():.1f} min left < reserve {RESERVE_B45})"
            elif near:
                run(S["sub_idx"], near, "subset")
            for l in LANGS:
                sw = res["sweep_subset"][l]
                ok = [int(L) for L, v in sw.items() if v["retention_pooled"] >= 90.0]
                tstar[l] = min(ok) if ok else NL
            res["t_star_subset"] = dict(tstar)
            full_L = sorted({L for l in LANGS for L in (tstar[l] - 2, tstar[l] - 1, tstar[l]) if 0 <= L < NL})
            run(list(range(len(T))), full_L, "full")
            for l in LANGS:
                fl = res["full"][l]
                ok = [int(L) for L, v in fl.items() if v["retention_pooled"] >= 90.0]
                res["t_star"][l] = min(ok) if ok else None
                res.setdefault("t_star_note", {})[l] = (
                    "full set at L in {t*_subset-2, t*_subset-1, t*_subset}; t* = shallowest of those with pooled "
                    "retention >= 90%" + ("" if ok else "; none met the bar on the full set"))
            res["definition"] = ("block attention from the final prompt position and all answer positions to the fact-line "
                                 "tokens in every block >= L (0-based); retention = share of the teacher's correct items "
                                 "(fact, world, template) still correct; t* = shallowest L with retention >= 90%")
            S["t_star"] = res["t_star"]
            return res
        if old and str(old.get("steps", {}).get("B1", "")).startswith("DONE") and old.get("B1"):
            out["B1"] = dict(old["B1"], reused_from=a.reuse)       # its rows are already in dossier_b_predictions.jsonl
            out["steps"]["B1"] = "DONE (reused from the first full launch, same code for this step)"
            out["timing_min"]["B1_first_launch"] = old.get("timing_min", {}).get("B1")
            S["t_star"] = old["B1"].get("t_star")
        else:
            out["B1"] = step("B1", b1) if tail_ok else None
        if not tail_ok:
            out["steps"]["B1"] = "SKIPPED (tail scorer check failed)"

        # ------------------------------------------------------------ states (parent) for B2/B3/B4a
        def states():
            S["st_teacher"] = D.capture_final(pm, tok, S["teacher"], range(NL))
            S["st_closed"] = D.capture_final(pm, tok, S["closed"], range(NL))
            pools = sorted({f["pool"] for f in facts})
            S["conc"] = P.concept_vectors(pm, tok, A, pools, list(range(NL)))
            return {"shape": list(S["st_teacher"].shape)}
        out["states"] = step("states", states)

        # ------------------------------------------------------------ B2 state patching
        def b2():
            Cl = S["closed"]
            union = D.add_en_cands(Cl, A, tok, facts)
            en_of = np.array([S["idx"][("en", x["world"], x["fact_id"], x["template"])] for x in Cl])
            pool_of = {f["fact_id"]: f["pool"] for f in facts}
            res = {"sweep_subset": {}, "full": {}, "best": {}}
            stT, stC = S["st_teacher"], S["st_closed"]

            def vec(var, L, idx):
                idx_t = torch.tensor(idx, device=dev)
                if var == "a":
                    return stT[idx_t, L].float(), "replace"
                if var == "b":
                    return stT[torch.tensor(en_of[idx], device=dev), L].float(), "replace"
                if var == "c":
                    e = torch.tensor(en_of[idx], device=dev)
                    return (stT[e, L].float() - stC[e, L].float()), "add"
                vs = torch.stack([S["conc"][L][(pool_of[Cl[k]["fact_id"]], Cl[k]["gold"])]["avg"] for k in idx])
                return vs.to(dev), "replace"

            def run(idx, pairs, tag, base=False, use_union=False):
                its = [union[k] for k in idx] if use_union else [Cl[k] for k in idx]   # union only for (b) on the full set
                conds = [D.Cond()] if base else []
                for var, L in pairs:
                    v, mode = vec(var, L, idx)
                    conds.append(D.Patch(L, v, mode, f"{var}@{L}"))
                got = D.tail_score(pm, tok, its, conds)
                for nm, rows in got.items():
                    finite(rows, f"B2 {nm}")
                    pred(rows, {"step": "B2", "set": tag, "cond": nm})
                    for l, rl in D.by_lang(rows).items():
                        res["sweep_subset" if tag == "subset" else "full"].setdefault(l, {})[nm] = {
                            "acc_all": r1(pooled(rl)),
                            "switch_en_pct": r1(D.switch_rate(rl)[0]) if D.switch_rate(rl) else None,
                            "switch_en_n": D.switch_rate(rl)[1] if D.switch_rate(rl) else 0,
                            **({"summary": summ(rl)} if tag != "subset" else {})}
            # Subset sweep (DECISIONS_LOG 29 Dec 03:05 UTC, before any B2 result): held-out template 0 only; English runs
            # only a and d (b, c equal a there by construction); even layers in coarse-to-fine order so a time-truncated
            # sweep still spans the depth. Full-set reruns use both templates, the union candidates and all variants.
            sidx = [k for k in S["sub_idx"] if Cl[k]["template"] == 0]
            groups = [([k for k in sidx if Cl[k]["q_lang"] == "en"], "ad"), ([k for k in sidx if Cl[k]["q_lang"] != "en"], "abcd")]
            order = [L for L in (0, 8, 16, 24, 4, 12, 20, 2, 6, 10, 14, 18, 22, 26) if L in even] + \
                    [L for L in even if L not in (0, 8, 16, 24, 4, 12, 20, 2, 6, 10, 14, 18, 22, 26)]
            done_L = []
            for L in order:
                if done_L and ctx.remaining() < RESERVE_B45 + 5:
                    res["truncated"] = f"even sweep stopped after {len(done_L)} layers ({ctx.remaining():.1f} min left)"
                    break
                for gi, vs in groups:
                    if gi:
                        run(gi, [(v, L) for v in vs], "subset", base=not done_L)
                done_L.append(L)
            res["even_layers_run"] = sorted(done_L)
            best = {}

            def pick(v, l):
                sw = {nm: x["acc_all"] for nm, x in res["sweep_subset"].get(l, {}).items() if nm.startswith(v + "@")}
                return int(max(sw, key=lambda nm: (sw[nm], -int(nm.split("@")[1]))).split("@")[1]) if sw else None
            for v in "abcd":
                for l in LANGS:
                    b_ = pick(v, l)
                    if b_ is not None:
                        best[(v, l)] = b_
            need = sorted({(v, L) for (v, l), b in best.items() for L in range(max(0, b - 3), min(NL, b + 4))
                           if L not in done_L})
            for L in sorted({L for _, L in need}):
                if ctx.remaining() < RESERVE_B45 + 4:
                    res["truncated"] = (res.get("truncated", "") + f"; +-3 refinement stopped before L={L} "
                                        f"({ctx.remaining():.1f} min left)").lstrip("; ")
                    break
                for gi, vs in groups:
                    pr = [(v, LL) for v, LL in need if LL == L and v in vs]
                    if gi and pr:
                        run(gi, pr, "subset")
            for v in "abcd":
                for l in LANGS:
                    b_ = pick(v, l)
                    if b_ is not None:
                        best[(v, l)] = b_
            for l in LANGS:
                idx = [k for k, x in enumerate(Cl) if x["q_lang"] == l]
                pairs = sorted({(v, best[(v, l)]) for v in "acd" if (v, l) in best})
                run(idx, pairs, "full", base=True)
                if ("b", l) in best:
                    run(idx, [("b", best[("b", l)])], "full", use_union=True)
            for (v, l), L in best.items():
                res["best"].setdefault(v, {})[l] = {"L": L, "acc_all_full": res["full"][l][f"{v}@{L}"]["acc_all"]}
            res["definition"] = {
                "a": "replace the closed-book state after block L (final prompt position) by the teacher's own state (same language)",
                "b": "replace it by the teacher's state from the English question (English fact + English question)",
                "c": "add (teacher_EN - closedbook_EN) at block L",
                "d": "replace it by Step A's concept vector c(o) = mean over EN/DE/RU/HI of the parent's state after block L "
                     "at the label's last token in 'This is about {o}.' (correct answer)",
                "note_en": "for English, b and c equal a by construction",
                "switch": "(b) on the full set only: share of items whose best candidate in the union set (target labels + "
                          "English labels that differ from the target label) is an English label; accuracy always on the "
                          "target labels only",
                "selection": "best L per (variant, language) = highest pooled item accuracy on the 400-fact subset, held-out "
                             "template 0 only (even layers coarse-to-fine, then every layer within +-3 of the best, as time "
                             "allows); ties -> shallower; rerun on the full set (both templates, union candidates)"}
            return res
        out["B2"] = step("B2", b2) if tail_ok else None
        if not tail_ok:
            out["steps"]["B2"] = "SKIPPED (tail scorer check failed)"

        # ------------------------------------------------------------ B3 geometry (parent part)
        def geometry(st_w0=None):
            Cl = S["closed"]
            stT, stC = S["st_teacher"], S["st_closed"]
            res = {}
            en_rows = [k for k, x in enumerate(Cl) if x["q_lang"] == "en"]
            rng = np.random.default_rng(C.BOOT_SEED)
            fact_of = {f["fact_id"]: f for f in facts}
            T_ = lambda x: torch.as_tensor(np.asarray(x), device=dev)
            if st_w0 is None:
                delta = stT.float() - stC.float()          # (n, Ly, d)
                en = np.array(en_rows)
                fid = np.array([Cl[k]["fact_id"] for k in en])
                rel = np.array([Cl[k]["relation"] for k in en]); gold = np.array([Cl[k]["gold"] for k in en])
                # baselines: (i) a different fact of the same relation with a different answer, (ii) any different fact
                perm_rel, perm_any = np.empty(len(en), int), np.empty(len(en), int)
                for i in range(len(en)):
                    c1 = np.where((rel == rel[i]) & (gold != gold[i]) & (fid != fid[i]))[0]
                    c2 = np.where(fid != fid[i])[0]
                    perm_rel[i] = rng.choice(c1) if len(c1) else rng.choice(c2)
                    perm_any[i] = rng.choice(c2)
                for l in TARGETS:
                    tgt = np.array([S["idx"][(l, Cl[k]["world"], Cl[k]["fact_id"], Cl[k]["template"])] for k in en_rows])
                    same = D.cosine(delta[T_(en)], delta[T_(tgt)])                # (n_en, Ly)
                    diff_rel = D.cosine(delta[T_(en)], delta[T_(tgt[perm_rel])])
                    diff_any = D.cosine(delta[T_(en)], delta[T_(tgt[perm_any])])
                    en_en = D.cosine(delta[T_(en)], delta[T_(en[perm_rel])])
                    res[f"delta_cos_en_{l}"] = {
                        "same_fact": [r1(x) for x in same.mean(0).tolist()],
                        "diff_fact_same_relation": [r1(x) for x in diff_rel.mean(0).tolist()],
                        "diff_fact_any": [r1(x) for x in diff_any.mean(0).tolist()],
                        "en_en_diff_fact_same_relation": [r1(x) for x in en_en.mean(0).tolist()],
                        "same_fact_sd": [r1(x) for x in same.std(0).tolist()]}
                for l in LANGS:
                    ix = T_([k for k, x in enumerate(Cl) if x["q_lang"] == l])
                    t, c = stT[ix].float(), stC[ix].float()
                    res[f"cos_parentclosed_teacher_{l}"] = [r1(x) for x in D.cosine(c, t).mean(0).tolist()]
                    tc, cc = t - t.mean(0, keepdim=True), c - c.mean(0, keepdim=True)
                    res[f"cos_parentclosed_teacher_centered_{l}"] = [r1(x) for x in D.cosine(cc, tc).mean(0).tolist()]
                    del t, c, tc, cc
                del delta
            else:
                for l in LANGS:
                    ix = T_([k for k, x in enumerate(Cl) if x["q_lang"] == l])
                    t, w = stT[ix].float(), st_w0[ix].float()
                    res[f"cos_w0closed_teacher_{l}"] = [r1(x) for x in D.cosine(w, t).mean(0).tolist()]
                    tc, wc = t - t.mean(0, keepdim=True), w - w.mean(0, keepdim=True)
                    res[f"cos_w0closed_teacher_centered_{l}"] = [r1(x) for x in D.cosine(wc, tc).mean(0).tolist()]
                    if l != "en":
                        e = torch.tensor([S["idx"][("en", Cl[k]["world"], Cl[k]["fact_id"], Cl[k]["template"])]
                                          for k in ix.tolist()], device=dev)
                        dw = st_w0[ix].float() - stC[ix].float()            # what writing added, target question
                        de = st_w0[e].float() - stC[e].float()              # what writing added, English question
                        dt = stT[ix].float() - stC[ix].float()              # what the supplied English fact adds
                        res[f"cos_w0delta_target_vs_w0delta_en_{l}"] = [r1(x) for x in D.cosine(dw, de).mean(0).tolist()]
                        res[f"cos_w0delta_target_vs_teacherdelta_{l}"] = [r1(x) for x in D.cosine(dw, dt).mean(0).tolist()]
                        res[f"norm_ratio_w0delta_target_over_en_{l}"] = [
                            r1(x) for x in (dw.norm(dim=-1).mean(0) / de.norm(dim=-1).mean(0)).tolist()]
                        del dw, de, dt
                    del t, w, tc, wc
            res["layers"] = list(range(NL))
            res["note"] = ("final prompt position, residual after each block; means over (fact, world, template) items; "
                           "delta = teacher state - closed-book state of the same item; cross-language pairs share "
                           "(fact, world, template index); centered = minus the mean over that language's items")
            _ = fact_of
            return res

        # ------------------------------------------------------------ A6 support: full score vectors and DE -> EN
        def extra_scores(m, F, w, state, arm):
            """Closed-book DE/RU/HI with every candidate's summed log-prob (A6c rank and margin), DE question -> English
            answer (A6a for German; not in the Phase 1 prediction files) and RU/HI -> EN with scores. One batched call."""
            conds = [(f"closed_scores_{l}", l, l) for l in TARGETS] + [("cross_de_scores", "de", "en")] + \
                    [(f"cross_{l}_scores", l, "en") for l in ("ru", "hi")]
            its, tags = [], []
            for cname, ql, al in conds:
                x = items_for(F, A, tok, w, ql, al, "heldout", "closed")
                its += x; tags += [cname] * len(x)
            allr = score_items(m, tok, its, keep_scores=True)
            finite(allr, f"{arm} A6 scores {state}")
            for cname in dict.fromkeys(tags):
                pred([r for r, t in zip(allr, tags) if t == cname], {"step": "A6", "arm": arm, "state": state, "cond": cname})

        # ------------------------------------------------------------ B4 plain LoRA, retrained with the frozen recipe
        # One pass per state with the model loaded once: train, English held-out (reproduction check), A6 score vectors,
        # (b) LoRA zeroed above L, capture of the closed-book states, (c) update norms. (b) and A6 use changed facts only
        # (the only facts they report). (a) logit lens and B3 for W0 run after B5 (summary items first).
        def b4_train():
            res = {"en_acc_heldout": {}, "zero_above": {}, "update_norms": {}}
            S["w0_paths"] = {}
            spec = C.WRITERS["lora"]
            Cl = S["closed"]
            st_w0 = torch.zeros_like(S["st_closed"]) if "st_closed" in S else None
            norms = {}
            for s in DECISION:
                for w in ("A", "B"):
                    sw = f"{s}{w}"
                    d = os.path.join(a.run, "w0", f"{s}_{w}")
                    F = env.facts(s) if not a.quick else [f for f in env.facts(s) if f in facts]
                    Fc = [f for f in F if f["changed"]]
                    log = train_writer("lora", spec, F, w, tok, d, RECIPE["lr"], s, stop_step=rstep,
                                       should_stop=ctx.should_stop, model_id=env.model_id, only_final=True)
                    if log["status"] == "nonfinite":
                        raise HardStop(f"non-finite W0 loss {s}{w} step {log.get('nonfinite_step')}")
                    if log["status"] != "ok":
                        raise RuntimeError(f"W0 {s}{w}: {log['status']}")
                    path = os.path.join(d, f"step{rstep:05d}")
                    S["w0_paths"][sw] = path
                    m, _ = load_state("lora", path, env.model_id); m.eval()
                    en = run_facts(m, tok, F, A, w, "en", "en", "heldout")
                    finite(en, f"B4 en {sw}")
                    pred(en, {"step": "B4", "arm": "W0_retrained", "state": sw, "cond": "closed_en_all"})
                    res["en_acc_heldout"][sw] = r1(100 * float(np.mean([r["correct"] for r in en])))
                    extra_scores(m, Fc, w, sw, "W0_retrained")
                    # (c) per-layer LoRA update norms
                    for name, mod in m.named_modules():
                        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
                            li = int(re.search(r"\.layers\.(\d+)\.", name).group(1))
                            typ = name.split(".")[-1]
                            Bw, Aw = mod.lora_B["default"].weight.float(), mod.lora_A["default"].weight.float()
                            dW = mod.scaling["default"] * (Bw @ Aw)
                            W = mod.base_layer.weight.float()
                            norms.setdefault((li, typ), []).append((float(dW.norm()), float(dW.norm() / W.norm())))
                    # closed-book states of this state's items, for (a) and B3
                    if st_w0 is not None:
                        fs = {f["fact_id"] for f in F}
                        ix = [k for k, x in enumerate(Cl) if x["fact_id"] in fs and x["world"] == w]
                        st_w0[torch.tensor(ix, device=dev)] = D.capture_final(m, tok, [Cl[k] for k in ix], range(NL))
                    # (b) LoRA zeroed in every block > L (L = NL-1: nothing zeroed = W0 itself)
                    for L in zero_ls:
                        saved = []
                        for name, mod in m.named_modules():
                            if hasattr(mod, "scaling") and isinstance(getattr(mod, "scaling"), dict) and "default" in mod.scaling:
                                g = re.search(r"\.layers\.(\d+)\.", name)
                                if g and int(g.group(1)) > L:
                                    saved.append((mod, mod.scaling["default"])); mod.scaling["default"] = 0.0
                        try:
                            its, tags = [], []
                            for cname, ql, al in (("en_closed", "en", "en"), ("ru_to_en", "ru", "en"),
                                                  ("ru_closed", "ru", "ru"), ("hi_closed", "hi", "hi")):
                                x = items_for(Fc, A, tok, w, ql, al, "heldout", "closed")
                                its += x; tags += [cname] * len(x)
                            allr = score_items(m, tok, its)              # one batched call (same scorer as run_facts)
                            finite(allr, f"B4b {sw} L{L}")
                            for cname in dict.fromkeys(tags):
                                rows = [r for r, t in zip(allr, tags) if t == cname]
                                pred(rows, {"step": "B4b", "state": sw, "L": L, "cond": cname})
                                S.setdefault("zero_rows", {}).setdefault((L, cname), []).extend(rows)
                        finally:
                            for mod, v in saved:
                                mod.scaling["default"] = v
                    res.setdefault("train_logs", {})[sw] = {k: log[k] for k in ("n_examples", "n_trainable",
                                                                                "steps_per_epoch", "status")}
                    del m; torch.cuda.empty_cache()
                    save()
            en_mean = float(np.mean(list(res["en_acc_heldout"].values())))
            res["en_heldout_mean"] = r1(en_mean)
            res["reproduces_recorded_w0"] = abs(en_mean - W0_EN_RECORDED) <= 2.0
            for (L, cname), rows in sorted(S["zero_rows"].items()):
                res["zero_above"].setdefault(str(L), {})[cname] = {
                    "paired_changed": ci(M.boot_mean(M.entity_means(M.fact_values(rows, True, "paired")))),
                    "acc_A": r1(M.rate(rows, True, "acc_A")), "acc_B": r1(M.rate(rows, True, "acc_B"))}
            res["zero_above_note"] = ("LoRA scaling set to 0 in every block with index > L (0-based); nothing zeroed = W0 (recorded Phase 1 W0 and "
                                      "en_acc_heldout here), all zeroed = the parent (B0 closed rows); changed facts, held-out phrasings")
            for (li, typ), v in sorted(norms.items()):
                res["update_norms"].setdefault(str(li), {})[typ] = {"fro": r1(np.mean([x[0] for x in v]) * 100),
                                                                     "rel_x1000": r1(np.mean([x[1] for x in v]) * 1000)}
            res["update_norms_note"] = "||scaling * B A||_F x100 and ||dW||_F / ||W||_F x1000, mean over the 4 states"
            if st_w0 is not None:
                S["st_w0"] = st_w0
            return res
        out["B4_train"] = step("B4_train", b4_train, retry=False)
        out["B4"] = {k: (out.get("B4_train") or {}).get(k) for k in ("zero_above", "zero_above_note", "update_norms",
                                                                    "update_norms_note")} if out.get("B4_train") else None

        # ------------------------------------------------------------ B5 structural probe (diagnostic, not a method result)
        def b5():
            t = (S.get("t_star") or {}).get("en")
            src = "full set"
            if t is None and (out.get("B1") or {}).get("t_star_subset", {}).get("en") is not None:
                t, src = out["B1"]["t_star_subset"]["en"], "subset (no full-set layer met the bar)"
            if t is None:
                raise RuntimeError("t*(EN) not available from B1")
            spec = dict(C.WRITERS["lora"], targets=lora_layers_regex(t))
            res = {"label": "diagnostic, not a method result", "t_star_en": t, "t_star_source": src, "lora_blocks": f"0..{t}",
                   "targets_regex": spec["targets"]}
            arm = "W0_shallow"
            closed, sup, cross, stv = {arm: {l: [] for l in LANGS}}, {arm: {l: [] for l in LANGS}}, \
                {arm: {l: [] for l in P.TARGETS}}, {arm: {}}
            for s in DECISION:
                for w in ("A", "B"):
                    d = os.path.join(a.run, "b5", f"{s}_{w}")
                    F = env.facts(s) if not a.quick else [f for f in env.facts(s) if f in facts]
                    log = train_writer("lora", spec, F, w, tok, d, RECIPE["lr"], s, stop_step=rstep,
                                       should_stop=ctx.should_stop, model_id=env.model_id, only_final=True)
                    if log["status"] == "nonfinite":
                        raise HardStop(f"non-finite B5 loss {s}{w} step {log.get('nonfinite_step')}")
                    if log["status"] != "ok":
                        raise RuntimeError(f"B5 {s}{w}: {log['status']}")
                    m, _ = load_state("lora", os.path.join(d, f"step{rstep:05d}"), env.model_id); m.eval()
                    rows, v = CTL.evaluate_state(env, m, s, w, parent_ref) if not a.quick else _quick_eval(env, m, F, w)
                    for c in ("closed", "supplied", "cross"):
                        for l, rl in rows[c].items():
                            finite(rl, f"B5 {c} {s}{w}")
                            pred(rl, {"step": "B5", "arm": arm, "state": f"{s}{w}", "cond": c})
                            {"closed": closed, "supplied": sup, "cross": cross}[c][arm][l] += rl
                    stv[arm][f"{s}{w}"] = v
                    res.setdefault("train_logs", {})[f"{s}{w}"] = {k: log[k] for k in ("n_examples", "n_trainable", "status")}
                    del m; torch.cuda.empty_cache()
            res["table"] = FIN.table(closed, sup, cross, stv, arm)
            res["en_heldout_mean"] = r1(np.mean(list(res["table"]["en_acc_heldout"].values())))
            res["underlearned"] = res["en_heldout_mean"] < 80.0
            return res
        out["B5"] = step("B5", b5, retry=False)

        # ------------------------------------------------------------ B4(a) logit lens (after B5)
        def b4_lens():
            Cl = S["closed"]
            res = {}
            pool_of = {f["fact_id"]: f["pool"] for f in facts}

            def first(it, lang):
                return answer_ids(tok, A.canonical(pool_of[it["fact_id"]], it["gold"], lang))[0]
            tg = torch.tensor([[first(x, "en"), first(x, x["q_lang"])] for x in Cl])
            for nm, st in (("teacher", S["st_teacher"]), ("parent_closed", S["st_closed"]), ("w0_closed", S["st_w0"])):
                rk = D.logit_lens_ranks(pm, st, tg)                    # (n, Ly, 2)
                for l in LANGS:
                    ix = [k for k, x in enumerate(Cl) if x["q_lang"] == l]
                    res.setdefault(nm, {})[l] = {
                        "median_rank_en_form": [int(x) for x in rk[ix, :, 0].float().median(0).values.tolist()],
                        "median_rank_target_form": [int(x) for x in rk[ix, :, 1].float().median(0).values.tolist()]}
            return res
        if "st_w0" in S:
            ll = step("B4a", b4_lens)
            if ll and out.get("B4") is not None:
                out["B4"]["logit_lens"] = ll
                out["B4"]["logit_lens_note"] = ("final prompt position, residual after block l -> final RMSNorm -> unembedding "
                                                "(FP32); rank 0 = top-1 of 151,936; all P1+P2 items, both worlds")
        out["B3_parent"] = step("B3_parent", geometry) if "st_teacher" in S else None
        if "st_w0" in S:
            out["B3_w0"] = step("B3_w0", lambda: geometry(S["st_w0"]))


        # ------------------------------------------------------------ A6c support: W2 retrained (frozen recipe)
        def w2():
            if ctx.remaining() < 12:
                raise RuntimeError(f"skipped: {ctx.remaining():.1f} min left < 12")
            kl = P.kl_texts(a.data)
            conc = {14: S["conc"][14]} if "conc" in S else P.concept_vectors(pm, tok, A, sorted({f["pool"] for f in facts}), [14])
            res = {"arm": "W2_concept_en", "layer": 14, "en_acc_heldout": {}}
            for s in DECISION:
                for w in ("A", "B"):
                    F = env.facts(s) if not a.quick else [f for f in env.facts(s) if f in facts]
                    lg = P.train_anchored("W2_concept_en", F, w, s, tok, A, os.path.join(a.run, "w2", f"{s}_{w}"), 14,
                                          conc, kl, model_id=env.model_id, stop_step=rstep, should_stop=ctx.should_stop)
                    if lg["status"] == "nonfinite":
                        raise HardStop(f"non-finite W2 {s}{w}: {lg.get('nonfinite')}")
                    if lg["status"] != "ok":
                        raise RuntimeError(f"W2 {s}{w}: {lg['status']}")
                    m, _ = load_state("lora", lg["path"], env.model_id); m.eval()
                    en = run_facts(m, tok, F, A, w, "en", "en", "heldout")
                    pred(en, {"step": "A6", "arm": "W2_retrained", "state": f"{s}{w}", "cond": "closed_en"})
                    res["en_acc_heldout"][f"{s}{w}"] = r1(100 * float(np.mean([r["correct"] for r in en])))
                    extra_scores(m, [f for f in F if f["changed"]], w, f"{s}{w}", "W2_retrained")
                    del m; torch.cuda.empty_cache()
            res["en_heldout_mean"] = r1(np.mean(list(res["en_acc_heldout"].values())))
            res["recorded_en_heldout_mean"] = 86.1
            return res
        out["A6_W2"] = step("A6_W2", w2, retry=False)

        out["status"] = "DONE"
        out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        out["minutes"] = round(ctx.minutes(), 2)
        save()
        status("DONE")


def _quick_eval(env, m, F, w):
    rows = {"closed": {}, "supplied": {}, "cross": {}}
    for l in C.LANGS:
        rows["closed"][l] = run_facts(m, env.tok, F, env.assets, w, l, l, "heldout")
        rows["supplied"][l] = run_facts(m, env.tok, F, env.assets, w, l, l, "heldout", "context")
    for l in P.TARGETS:
        rows["cross"][l] = run_facts(m, env.tok, F, env.assets, w, l, "en", "heldout")
    v = {"en_acc_heldout": 100 * float(np.mean([r["correct"] for r in rows["closed"]["en"]]))}
    for l in C.LANGS:
        v[l] = {"ppl_ratio": float("nan"), "sup_acc": 100 * float(np.mean([r["correct"] for r in rows["supplied"][l]]))}
    return rows, v


if __name__ == "__main__":
    try:
        main()
    except HardStop as e:
        ap = argparse.ArgumentParser(add_help=False)
        ap.add_argument("--run", default="runs/dossier")
        run = ap.parse_known_args()[0].run
        os.makedirs(run, exist_ok=True)
        open(os.path.join(run, "status.txt"), "w").write(f"HARDSTOP {e}\n")
        raise
