"""Controller. Default is a dry run; GPU work needs --execute and an explicit --max-minutes within the cap.

  python -m xl.run prepare  --data data            # CPU, once: splits, Belebele, OPUS-100, asset checks, manifest
  python -m xl.run test                              # CPU unit tests
  python -m xl.run simulate                          # CPU: every gate path + SYNTHETIC mock figures
  python -m xl.run profile  --max-minutes 10 --execute
  python -m xl.run stage1   --max-minutes 75 --execute   # LoRA + full FT premise  -> pauses at Gate A (two-writer)
  python -m xl.run stage2   --max-minutes 30 --execute   # adapter writer           -> Gate A (broad/two-writer)
  python -m xl.run stage3   --max-minutes 105 --execute  # readers, cross-method    -> pauses at Gate B
  python -m xl.run report                            # CPU: REPORT.md, figures, parquet
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time

from . import config as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _versions():
    out = {"python": platform.python_version()}
    for m in ("torch", "transformers", "peft", "datasets", "numpy"):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            out[m] = None
    try:
        import torch
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0); out["cuda"] = torch.version.cuda
            out["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    return out


def _snapshot_rev(model_id):
    try:
        from huggingface_hub import snapshot_download
        p = snapshot_download(model_id, allow_patterns=["config.json"])
        return os.path.basename(p)
    except Exception as e:
        return f"unknown ({e})"


def prepare(args):
    from .data import Assets, build_splits, leakage_report, en_templates, sha256_file
    from .health import cache_belebele
    from .modeling import boundary_ok, load_tokenizer, prompt_ids
    os.makedirs(args.data, exist_ok=True)
    man = {"protocol": C.PROTOCOL, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "versions": _versions()}
    man["splits"] = build_splits(args.data)
    cache_belebele(args.data)
    _cache_opus(args.data)
    assets = Assets.load(args.data)
    errs = assets.validate()
    tok = load_tokenizer(args.model)
    bad = []
    for l in C.LANGS:
        p = prompt_ids(tok, "Q?", assets.instruction(l), "eval")
        for pool in ("countries", "cities", "sports", "colors", "animals", "years"):
            for s in assets.pool_labels(pool):
                lab = assets.canonical(pool, s, l)
                if not boundary_ok(tok, p, lab):
                    bad.append(f"{l}/{pool}/{lab}")
    rev = _snapshot_rev(args.model)
    man.update({"model": args.model, "model_snapshot": rev, "model_rev_expected": C.MODEL_REV,
                "model_rev_match": rev == C.MODEL_REV, "asset_errors": errs, "asset_notes": assets.notes,
                "boundary_failures": bad, "leakage": leakage_report(en_templates()),
                "files": {f: sha256_file(os.path.join(args.data, f)) for f in sorted(os.listdir(args.data))
                          if f.endswith((".json", ".jsonl"))}, "synthetic": False})
    json.dump(man, open(os.path.join(args.data, "manifest.json"), "w"), indent=1)
    print(json.dumps({k: man[k] for k in ("model_rev_match", "asset_errors", "asset_notes", "boundary_failures", "leakage")}, indent=1, ensure_ascii=False))
    if errs or bad:
        sys.exit("PREPARE FAILED: fix asset errors / boundary failures before any GPU stage")
    print("prepare OK")


def _cache_opus(data_dir):
    """Parallel pairs for the alignment baseline (OPUS-100 validation+test) and target-language background text
    for the locality term (OPUS-100 train, first sentences). Disjoint from Belebele/FLORES."""
    pp, bp = os.path.join(data_dir, "parallel.json"), os.path.join(data_dir, "background.json")
    if os.path.exists(pp) and os.path.exists(bp):
        return
    from datasets import load_dataset
    par, bg = {}, {}
    for l in ("de", "ru", "hi"):
        cfg = "de-en" if l == "de" else f"en-{l}"
        pairs = []
        for sp in ("validation", "test"):
            for x in load_dataset("Helsinki-NLP/opus-100", cfg, split=sp):
                e, t = x["translation"]["en"], x["translation"][l]
                if 20 <= len(e) <= 300 and 10 <= len(t) <= 400:
                    pairs.append([e, t])
        par[l] = pairs[:C.READER["n_parallel"]]
        tr = load_dataset("Helsinki-NLP/opus-100", cfg, split="train[:3000]")
        bg[l] = [x["translation"][l] for x in tr if 30 <= len(x["translation"][l]) <= 400][:1000]
    json.dump(par, open(pp, "w"), ensure_ascii=False)
    json.dump(bg, open(bp, "w"), ensure_ascii=False)


def _stage(args, name):
    cap = C.CAPS[name]
    if args.max_minutes is None:
        sys.exit("--max-minutes is required for GPU stages")
    if not 0 < args.max_minutes <= cap:
        sys.exit(f"--max-minutes {args.max_minutes} must be > 0 and <= the protocol cap for {name} ({cap})")
    man_p = os.path.join(args.data, "manifest.json")
    if not os.path.exists(man_p):
        sys.exit("run `python -m xl.run prepare` first")
    man = json.load(open(man_p))
    if man.get("asset_errors") or man.get("boundary_failures"):
        sys.exit("manifest has asset errors; fix them first")
    from .control import Ctx, Lock
    ctx = Ctx(args.run, args.data, name, args.max_minutes, args.execute, ROOT)
    dec_p = os.path.join(args.run, "decisions.json")
    dec = json.load(open(dec_p)) if os.path.exists(dec_p) else {"gates": {}}
    if name == "stage3" and dec["gates"].get("A", {}).get("status") != "PASS":
        sys.exit(f"Stage 3 blocked: Gate A = {dec['gates'].get('A', {}).get('status')}")
    if name == "stage2" and dec["gates"].get("A", {}).get("status") != "PASS":
        sys.exit(f"Stage 2 blocked: Gate A = {dec['gates'].get('A', {}).get('status')} (Stage 2 runs only after Gate A PASS)")
    if name == "stage4":
        if dec["gates"].get("B", {}).get("status") != "PASS" or not args.owner_authorized:
            sys.exit("Stage 4 needs Gate B PASS and --owner-authorized")
    plan = {"stage1": ["parent eval", "LoRA world A search (ckpts 10/50/ep1/2/4/8) + retry rule", "LoRA world B replay",
                       "LoRA full eval", "full FT same", "matching + Gate A"],
            "stage2": ["adapter writer: search, replay, eval", "Gate A (broad / two-writer)"],
            "stage3": ["LoRA states C1-C4, V, P1, P2 (A/B) + verify", "full FT states P1, P2 (A/B) + verify",
                       "teacher cache + scales", "debug overfit (RU)", "7 reader arms x RU/HI, select on V",
                       "lock ours/baseline", "evaluate on P1+P2 with LoRA and full FT", "NLLB pivot", "Gate B"],
            "decisive": ["LoRA states P1, P2 (A/B), step 150", "PREMISE: closed-book + supplied-fact, no reader",
                         "LoRA states V, C1-C4 (A/B)", "teacher + scales", "debug overfit (RU)",
                         "R1/R2/R3/R5 x RU/HI, select on V", "lock ours/baseline", "P1+P2 evaluation", "verdicts"]}[name]
    jobs_dir = os.path.join(args.run, "jobs")
    done = sorted(os.listdir(jobs_dir)) if os.path.isdir(jobs_dir) else []
    print(json.dumps({"stage": name, "cap_min": args.max_minutes, "execute": args.execute, "plan": plan,
                      "completed_jobs": [d for d in done if os.path.exists(os.path.join(jobs_dir, d, "DONE.json"))],
                      "gates": {k: v.get("status") for k, v in dec["gates"].items()}}, indent=1))
    if not args.execute:
        print("DRY RUN (add --execute to run on the GPU)")
        return
    import torch
    if not torch.cuda.is_available() and not args.allow_cpu:
        sys.exit("no GPU visible; refusing to run a GPU stage on CPU")
    os.makedirs(args.run, exist_ok=True)
    with Lock(os.path.join(args.run, "LOCK")):
        ctx.save(f"env_{name}.json", {"versions": _versions(), "code": ctx.code, "cap": args.max_minutes})
        ctx.shutdown_after = args.shutdown_after
        ctx.start_watchdog()
        from .stages import Env, stage3, stage_writers
        from .decisive import decisive
        env = Env(ctx, model_id=args.model)
        t0 = time.time()
        try:
            if name == "stage1":
                out = stage_writers(env, ["lora", "full"])
                status = out["gate_A"]["status"]
            elif name == "stage2":
                out = stage_writers(env, ["adapter"])
                status = out["gate_A"]["status"]
            elif name == "stage3":
                out = stage3(env)
                status = out.get("status")
            elif name == "decisive":
                out = decisive(env, calib=args.calib.split(","), parent_job=args.parent_job, reuse=args.reuse)
                status = "PASS" if out["status"] == "DONE" else out["status"]   # PASS = the run completed cleanly
            else:
                sys.exit("stage4 is run from the Stage 4 plan after owner authorization (see PROTOCOL_v2.md)")
        finally:
            ctx.cost(f"{name}_total", (time.time() - t0) / 60)
            if name != "decisive":                 # the decisive run writes DECISIVE_REPORT.md itself
                from .report import write_report
                write_report(args.run)
        ctx.log_event("stage_end", {"status": status, "minutes": round(ctx.minutes(), 1)})
        print(f"\n{name} finished: {status}. PAUSE: report to the owner before any further GPU work.")
    if args.shutdown_after and status != "PASS":
        ctx.shutdown()
    sys.exit(0 if status == "PASS" else 2)      # 0 = this stage's gate is PASS; 2 = any other gate status


def profile(args):
    """Measures unit costs on the GPU and writes forecast.json (25% headroom)."""
    if args.max_minutes is None or not 0 < args.max_minutes <= C.CAPS["profile"]:
        sys.exit(f"profile needs 0 < --max-minutes <= {C.CAPS['profile']}")
    if not args.execute:
        print("DRY RUN: would time 20 LoRA steps, 5 full-FT steps, 20 scoring batches, 1 checkpoint round trip")
        return
    import shutil
    import torch
    from .control import Ctx
    _sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    pctx = Ctx(args.run, args.data, "profile", args.max_minutes, True, ROOT)
    pctx.start_watchdog()
    from .data import Assets, load_facts
    from .evaluate import items_for, score_items
    from .modeling import load_tokenizer, cont_logprobs
    from .writers import build_examples, make_trainable, save_state, load_state, trainable_params
    tok = load_tokenizer(args.model)
    assets = Assets.load(args.data)
    D = load_facts(os.path.join(args.data, "facts_v2.jsonl"), "D")
    ex = build_examples(D, "A", tok)
    out = {}
    for kind, n in (("lora", 20), ("full", 5)):
        m, extra = make_trainable(kind, C.WRITERS[kind], 0, args.model)
        opt = torch.optim.AdamW(trainable_params(m, extra), lr=1e-5)
        for i in range(n + 3):
            if i == 3:
                _sync(); t = time.time()
            bt = ex[i * 32:(i + 1) * 32]
            lp, nt = cont_logprobs(m, [p for p, _ in bt], [a for _, a in bt], tok.pad_token_id, grad=True)
            (-lp.sum() / nt.sum()).backward(); opt.step(); opt.zero_grad()
        _sync(); out[f"{kind}_step_s"] = (time.time() - t) / n
        t = time.time(); save_state(kind, m, extra, os.path.join(args.run, f"_profile_{kind}")); load_state(kind, os.path.join(args.run, f"_profile_{kind}"), args.model)
        out[f"{kind}_ckpt_roundtrip_s"] = time.time() - t
        shutil.rmtree(os.path.join(args.run, f"_profile_{kind}"), ignore_errors=True)
        del m, extra, opt; torch.cuda.empty_cache()
    # unit costs on the real scoring path (shared-prefix closed-set scoring), per language, with the LoRA model
    from .evaluate import run_generation
    from .health import belebele_sets, mcq, ppl
    from .reader import Reader
    m, extra = make_trainable("lora", C.WRITERS["lora"], 0, args.model)
    m.eval()
    bsets = belebele_sets(args.data)
    sync = _sync
    import xl.modeling as XM
    its_hi = items_for(D[:100], assets, tok, "A", "hi", "hi", "heldout")
    share_s = {}
    for flag in (False, True):                                    # which scoring path is faster on this GPU
        XM.SHARE_PREFIX = flag
        score_items(m, tok, its_hi[:20])
        sync(); t = time.time(); score_items(m, tok, its_hi); sync()
        share_s[flag] = time.time() - t
    XM.SHARE_PREFIX = share_s[True] <= share_s[False]
    out["share_prefix"] = XM.SHARE_PREFIX
    out["scoring_hi_200_items_s"] = {"plain": round(share_s[False], 2), "shared": round(share_s[True], 2)}
    rate = {}
    for l in ("en", "ru", "hi"):
        its = items_for(D[:100], assets, tok, "A", l, l, "heldout")
        score_items(m, tok, its[:20])                              # warm-up
        sync(); t = time.time(); score_items(m, tok, its); sync()
        rate[l] = len(its) / (time.time() - t)
    out["score_items_per_s"] = {k: round(v, 1) for k, v in rate.items()}
    slow = min(rate.values())
    sync(); t = time.time(); ppl(m, tok, bsets["hi"]["dec_docs"]); sync(); ppl_s = time.time() - t
    sync(); t = time.time(); mcq(m, tok, bsets["hi"]["dec_qa"]); sync(); qa_s = time.time() - t
    sync(); t = time.time(); run_generation(m, tok, D[:C.GEN_SUBSET], assets, "A", "hi"); sync(); gen_s = time.time() - t
    out.update(ppl_hi_s=round(ppl_s, 1), qa_hi_s=round(qa_s, 1), gen100_hi_s=round(gen_s, 1))
    # one reader step: 16 paired items x 2 worlds x 8 candidates, Hindi (longest prompts), reader attached, backward
    rd = Reader(m.config.hidden_size, C.READER["sites"], C.READER["rank"], ["hi"], 0).to(next(m.parameters()).device)
    rd.attach(m); rd.active = "hi"
    its = items_for(D[:32], assets, tok, "A", "hi", "hi", "train", template_ids=[0])
    P_ = [it["prompt"] for it in its for _ in range(8)]
    Cn_ = [c for it in its for c in it["cands"][:8]]
    for i in range(8):
        if i == 3:
            sync(); t = time.time()
        lp, nt = cont_logprobs(m, P_, Cn_, tok.pad_token_id, grad=True)
        (-(lp / nt).mean()).backward(); rd.zero_grad()
    sync(); out["reader_step_s"] = round((time.time() - t) / 5 * 1.25, 3)   # +25% for locality KL and auxiliary terms
    rd.detach(); del m, extra, rd; torch.cuda.empty_cache()

    unit = lambda l: 800 / rate.get(l, slow)                # one language x one world: 400 facts x 2 held-out templates
    health = 4 * (ppl_s + qa_s) + 4 * 200 / slow            # ppl, QA and 100 supplied-context facts in 4 languages
    spe = -(-len(ex) // C.TRAIN["batch"])                   # steps per epoch for 400 facts
    ep = C.TRAIN["epochs"]

    def writer_min(step_s, rt_s):
        search = ep * spe * step_s + 6 * (unit("en") + 0.2 * health + rt_s) + 4 * health      # world A, 6 checkpoints
        replay = ep * spe * step_s + rt_s                                                    # world B (worst case: last epoch)
        full_eval = 3 * unit("en") + unit("en") + 3 * unit("hi") + 6 * unit("hi") + 2 * health + 4 * gen_s
        return (search + replay + 2 * full_eval + 60) / 60

    lora_w = writer_min(out["lora_step_s"], out["lora_ckpt_roundtrip_s"])
    full_w = writer_min(out["full_step_s"], out["full_ckpt_roundtrip_s"])
    parent = (2 * health + 4 * unit("hi") + 60) / 60
    f1 = parent + lora_w + full_w + 2
    f2 = writer_min(out["lora_step_s"] * 1.1, out["lora_ckpt_roundtrip_s"]) + 2
    rstep = out["reader_step_s"]
    verify = unit("en") + 4 * ppl_s + 4 * 200 / slow
    states = (14 * (ep * spe * out["lora_step_s"] + verify + out["lora_ckpt_roundtrip_s"])
              + 4 * (ep * spe * out["full_step_s"] + verify + out["full_ckpt_roundtrip_s"]))
    teacher = 4 * 400 * 6 * 2 / rate["en"]
    debug = 200 * 2 * rstep
    readers = 7 * 2 * C.READER["steps"] * rstep
    vsel = sum(7 * 3 * (2 * unit(l) + 2 * 200 / rate[l]) + 2 * 200 / rate[l] for l in ("ru", "hi"))
    p_eval_writer = sum(8 * 4 * unit(l) + 3 * 4 * 200 / rate[l] + 2 * (ppl_s + qa_s) + 5 * 2 * gen_s for l in ("ru", "hi"))
    pivot = 2 * 2 * 4 * unit("en") + 120
    f3 = (states + teacher + debug + readers + vsel + 2 * p_eval_writer + pivot + 120) / 60
    out["stage3_parts_min"] = {k: round(v / 60, 1) for k, v in dict(states=states, teacher=teacher, debug=debug, readers=readers,
                                                                     vsel=vsel, p_eval=2 * p_eval_writer, pivot=pivot).items()}
    out["forecast_min"] = {"stage1": round(1.25 * f1, 1), "stage2": round(1.25 * f2, 1), "stage3": round(1.25 * f3, 1)}
    out["stage1_worst_case_with_retry_min"] = round(1.25 * (f1 + (ep * spe * (out["lora_step_s"] + out["full_step_s"])) / 60), 1)
    # decisive run (final owner decision 28 Dec 23:15 IST): 2*(nc+3) LoRA states at step 150, premise (4 states x 4
    # languages, closed + supplied on all 400 facts), teacher, debug, 4 arms x RU/HI, V selection, P evaluation
    def decisive_min(nc):
        st = 2 * (nc + 3) * (150 * out["lora_step_s"] + verify + out["lora_ckpt_roundtrip_s"] + 15)
        prem = 4 * sum(800 / rate.get(l, rate["en"]) for l in ("en", "de", "ru", "hi")) + 4 * 4 * 800 / slow
        rd = 4 * 2 * C.READER["steps"] * rstep
        vs = sum(4 * 3 * (2 * unit(l) + 2 * 200 / rate[l]) + 2 * 200 / rate[l] for l in ("ru", "hi"))
        pe = sum(5 * (4 * unit(l) + 4 * 200 / rate[l] + ppl_s + qa_s) for l in ("ru", "hi"))
        return 1.25 * (st + prem + nc * 400 * 6 * 2 / rate["en"] + debug + rd + vs + pe + 240) / 60
    out["decisive_forecast_min"] = {"C1-C4": round(decisive_min(4), 1), "C1-C3": round(decisive_min(3), 1)}
    out["caps"] = C.CAPS
    out["fits"] = {k: out["forecast_min"][k] <= C.CAPS[k] for k in out["forecast_min"]}
    os.makedirs(args.run, exist_ok=True)
    pctx.save("forecast.json", out)
    print(json.dumps(out, indent=1))
    pctx.cost("profile_total", pctx.minutes())
    if not all(out["fits"].values()):
        sys.exit("FORECAST EXCEEDS A STAGE CAP: report and stop (do not cut replications, arms or baselines)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "test", "simulate", "profile", "stage1", "stage2", "stage3", "stage4", "report",
                                    "decisive"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--run", default="runs/xl_v2")
    ap.add_argument("--model", default=C.MODEL_ID)
    ap.add_argument("--max-minutes", dest="max_minutes", type=float)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="tests only")
    ap.add_argument("--owner-authorized", action="store_true")
    ap.add_argument("--shutdown-after", action="store_true", help="run $XL_SHUTDOWN_CMD when the stage ends")
    ap.add_argument("--parent-job", dest="parent_job", default="", help="decisive: reuse this parent evaluation job dir")
    ap.add_argument("--calib", default=",".join(C.CALIB), help="decisive: calibration splits (owner cut: C1,C2,C3)")
    ap.add_argument("--reuse", default="", help="decisive: method-only rerun; code hash of the session that wrote the states")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "test":
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-q", os.path.join(ROOT, "tests", "test_xl.py")]))
    elif args.cmd == "simulate":
        from .simulate import run_all
        run_all(os.path.join(args.run + "_SYNTHETIC"))
    elif args.cmd == "profile":
        profile(args)
    elif args.cmd == "report":
        from .report import export_parquet, fig_gate_a, fig_gate_b, write_report
        write_report(args.run); export_parquet(args.run)
        man = json.load(open(os.path.join(args.data, "manifest.json"))) if os.path.exists(os.path.join(args.data, "manifest.json")) else {}
        fig_gate_a(args.run, os.path.join(args.run, "figures"), man.get("synthetic", False))
        fig_gate_b(args.run, os.path.join(args.run, "figures"), man.get("synthetic", False))
        print(open(os.path.join(args.run, "REPORT.md")).read())
    else:
        _stage(args, args.cmd)


if __name__ == "__main__":
    main()
