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
                       "lock ours/baseline", "evaluate on P1+P2 with LoRA and full FT", "NLLB pivot", "Gate B"]}[name]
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
            else:
                sys.exit("stage4 is run from the Stage 4 plan after owner authorization (see PROTOCOL_v2.md)")
        finally:
            ctx.cost(f"{name}_total", (time.time() - t0) / 60)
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
                torch.cuda.synchronize(); t = time.time()
            bt = ex[i * 32:(i + 1) * 32]
            lp, nt = cont_logprobs(m, [p for p, _ in bt], [a for _, a in bt], tok.pad_token_id, grad=True)
            (-lp.sum() / nt.sum()).backward(); opt.step(); opt.zero_grad()
        torch.cuda.synchronize(); out[f"{kind}_step_s"] = (time.time() - t) / n
        t = time.time(); save_state(kind, m, extra, os.path.join(args.run, f"_profile_{kind}")); load_state(kind, os.path.join(args.run, f"_profile_{kind}"), args.model)
        out[f"{kind}_ckpt_roundtrip_s"] = time.time() - t
        shutil.rmtree(os.path.join(args.run, f"_profile_{kind}"), ignore_errors=True)
        if kind == "lora":
            m.eval()
            its = items_for(D[:100], assets, tok, "A", "en", "en", "heldout")
            nseq = sum(len(i["cands"]) for i in its)
            torch.cuda.synchronize(); t = time.time(); score_items(m, tok, its); torch.cuda.synchronize()
            out["score_seq_per_s"] = nseq / (time.time() - t)
        del m, extra, opt; torch.cuda.empty_cache()
    spe = len(ex) // 32 + 1
    seq_eval = 400 * 2 * 21                      # one language, one world, held-out templates
    s = out["score_seq_per_s"]
    w1 = lambda step_s: (8 * spe * step_s + 6 * seq_eval / s + 4 * 9 * seq_eval / s     # A search + ckpt evals + health
                         + 5 * spe * step_s + 2 * 16 * seq_eval / s + 2 * 60) / 60     # B + full eval + gen/IO
    f1 = w1(out["lora_step_s"]) + w1(out["full_step_s"]) + 4
    f3 = (14 * (5 * spe * out["lora_step_s"] + 3 * seq_eval / s + 20) + 4 * (5 * spe * out["full_step_s"] + 3 * seq_eval / s + 40)) / 60 \
        + 7 * 2 * 400 * 0.35 / 60 + 8 * 2 * 2 * 4 * seq_eval / s / 60 + 10
    out["forecast_min"] = {"stage1": round(1.25 * f1, 1), "stage2": round(1.25 * w1(out["lora_step_s"] * 1.1), 1), "stage3": round(1.25 * f3, 1)}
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
    ap.add_argument("cmd", choices=["prepare", "test", "simulate", "profile", "stage1", "stage2", "stage3", "stage4", "report"])
    ap.add_argument("--data", default="data")
    ap.add_argument("--run", default="runs/xl_v2")
    ap.add_argument("--model", default=C.MODEL_ID)
    ap.add_argument("--max-minutes", dest="max_minutes", type=float)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--allow-cpu", action="store_true", help="tests only")
    ap.add_argument("--owner-authorized", action="store_true")
    ap.add_argument("--shutdown-after", action="store_true", help="run $XL_SHUTDOWN_CMD when the stage ends")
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
