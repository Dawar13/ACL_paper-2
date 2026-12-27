"""Phase 1 on one GPU, end to end, with independent jobs run concurrently (IMPLEMENTATION_PLAN.md 1.2-1.6).

    python scripts/phase1_gpu.py                 # full run on the GPU machine (resumable: rerun to continue)
    python scripts/phase1_gpu.py --profile smoke # tiny random model on CPU: checks the whole orchestration

Stages (a stage starts when the jobs it needs are done; independent jobs share the GPU):
  1  heal (+ held-out perplexity vs the original model)                                   [step 1.2]
  2  SMF grid on the dev split (8 settings, concurrent) + in-context ceilings (base memory)  [step 1.3, G1b]
  3  pick the setting by the pre-registered rule; automatic fallbacks if none reaches 80%   [step 1.3]
  4  eval worlds A/B -> SHA-256 logged the moment both exist -> calibration worlds #0..#3   [step 1.4]
  5  Gate 1 evals (memory, routing replay) || Gate 2 interface training (5 methods)         [steps 1.5, 1.6]
  6  Gate 2 evals, checksum re-verification, summaries, decision draft                      [step 1.6]
  7  only if YELLOW: one tuning round, variants selected on the DEV split, then one eval     [plan: YELLOW]

Every job: own log in runs/logs/, a done-marker in runs/done/ (command, seconds, git hash) and a line in
reports/runlog.md. A failed job stops its dependents; rerun the script after fixing to resume.
Pre-registered SMF selection rule (logged before any result is seen): candidates in the order
  epochs 4 -> 8, then t 256 -> 1000, then lr 1e-2 -> 3e-2 (cheapest first); choose the first with English dev
  acc >= 80% AND dev PCA >= 70% (both G1a criteria); if none, the first with acc >= 80%; if none, fallbacks:
  F1 16 paraphrases; F2 topk 64 (re-heal); F3 layers 12,16,20 (re-heal), each with the same grid.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
GRID = [(t, lr, ep) for ep in (4, 8) for t in (256, 1000) for lr in (1e-2, 3e-2)]
METHODS = ["align2", "writeread", "combined", "paired", "paired_effect"]


def now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "nogit"


class Runner:
    """Runs jobs (name, argv, deps) concurrently up to max_par; resumable through done-markers."""

    def __init__(self, P, max_par):
        self.P, self.max_par = P, max_par
        for d in ("logs", "done"):
            os.makedirs(os.path.join(P["runs"], d), exist_ok=True)
        self.git = git_hash()
        self.on_done = {}

    def marker(self, name):
        return os.path.join(self.P["runs"], "done", name.replace("/", "_").replace("#", "k") + ".json")

    def done(self, name):
        return os.path.exists(self.marker(name))

    def log(self, text):
        with open(os.path.join(self.P["reports"], "runlog.md"), "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def run(self, jobs):
        """jobs: list of dict(name, argv, deps=[]). Returns True if all jobs finished OK."""
        pending = [j for j in jobs if not self.done(j["name"])]
        for j in jobs:
            if self.done(j["name"]):
                print(f"[skip] {j['name']} (done)", flush=True)
        running, failed = {}, set()
        names_all = {j["name"] for j in jobs}
        while pending or running:
            for j in list(pending):
                deps = j.get("deps", [])
                if any(d in failed for d in deps):
                    pending.remove(j); failed.add(j["name"])
                    print(f"[blocked] {j['name']} (dependency failed)", flush=True)
                    continue
                ready = all(self.done(d) for d in deps)
                if ready and len(running) < self.max_par:
                    pending.remove(j)
                    logf = open(os.path.join(self.P["runs"], "logs", j["name"].replace("/", "_").replace("#", "k") + ".log"), "w",
                                encoding="utf-8")
                    env = dict(os.environ, OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"),
                               TOKENIZERS_PARALLELISM="false", PYTHONIOENCODING="utf-8")
                    argv = [PY, "-m"] + j["argv"]
                    logf.write("+ " + " ".join(argv) + "\n"); logf.flush()
                    p = subprocess.Popen(argv, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, env=env)
                    running[j["name"]] = (p, time.time(), logf, j)
                    print(f"[start {now()}] {j['name']}", flush=True)
            for name, (p, t0, logf, j) in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                logf.close(); del running[name]
                sec = time.time() - t0
                if rc == 0:
                    json.dump({"name": name, "argv": j["argv"], "seconds": sec, "git": self.git, "finished": now()},
                              open(self.marker(name), "w", encoding="utf-8"), indent=1)
                    self.log(f"- {now()} | `{name}` | {sec/60:.1f} min | git {self.git} | `python -m {' '.join(j['argv'])}`")
                    print(f"[done  {now()}] {name} ({sec/60:.1f} min)", flush=True)
                    if name in self.on_done:
                        self.on_done.pop(name)()
                else:
                    failed.add(name)
                    self.log(f"- {now()} | `{name}` | FAILED rc={rc} | see runs/logs/")
                    print(f"[FAIL  {now()}] {name} rc={rc} -> runs/logs/{name}.log", flush=True)
            if not running and pending and not any(all(self.done(d) for d in j.get("deps", [])) for j in pending):
                for j in pending:  # nothing can ever start: a dependency is neither done nor scheduled
                    print(f"[blocked] {j['name']} (unmet dependencies {j.get('deps')})", flush=True)
                    failed.add(j["name"])
                pending = []
            time.sleep(2)
        return not failed


def profile(name):
    if name == "full":
        return dict(model="Qwen/Qwen2.5-0.5B-Instruct", data="data", runs="runs", results="results", reports="reports",
                    config="configs/phase1.yaml", heal=["--n_sub", "256", "--topk", "32", "--steps", "3000"],
                    layers="8,12,16", d_key=None, write_bsz=None, epochs_scale=1, if_steps=1500, if_bsz=None, rank=16,
                    replay_limit=600, n_boot=2000, eval_limit=None)
    if name == "smoke":
        S = "/tmp/wo_p1smoke"
        return dict(model=f"{S}/model", data=f"{S}/data", runs=f"{S}/runs", results=f"{S}/results", reports=f"{S}/reports",
                    config="configs/phase1.yaml", heal=["--n_sub", "8", "--topk", "4", "--d_key", "16", "--steps", "3", "--bsz", "4"],
                    layers="1,2", d_key="16", write_bsz="8", epochs_scale=0, if_steps=2, if_bsz="4", rank=4,
                    replay_limit=4, n_boot=50, eval_limit=None, smoke_root=S)
    raise ValueError(name)


def make_smoke_inputs(P):
    """Tiny random Qwen2 + tiny facts; real labels/templates/text from data/ (must exist)."""
    S = P["smoke_root"]
    shutil.rmtree(S, ignore_errors=True)
    os.makedirs(P["data"])
    from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    cfg = Qwen2Config(vocab_size=151936, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=512, tie_word_embeddings=True)
    Qwen2ForCausalLM(cfg).save_pretrained(P["model"]); tok.save_pretrained(P["model"])
    subprocess.check_call([PY, "-m", "wo.data.make_facts", "--out", P["data"], "--n_eval_entities", "6", "--rels_per_entity", "2",
                           "--n_calib_entities", "8", "--calib_pairs", "8", "--n_dev_entities", "4"], cwd=ROOT)
    for f in os.listdir(os.path.join(ROOT, "data")):
        if f.startswith("templates_") and not f.endswith("_report.json") and f != "templates_en.json" or f == "labels.json":
            shutil.copy(os.path.join(ROOT, "data", f), os.path.join(P["data"], f))
    for f in ("heal_text.jsonl", "background_text.jsonl", "heldout_text.jsonl"):
        src = os.path.join(ROOT, "data", f)
        with open(src, encoding="utf-8") as fi, open(os.path.join(P["data"], f), "w", encoding="utf-8") as fo:
            lines = fi.readlines()
            keep = [l for l in lines if json.loads(l).get("lang") in ("en", "hi")][:16] if f == "heldout_text.jsonl" else lines[:64]
            fo.writelines(keep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="full", choices=["full", "smoke"])
    ap.add_argument("--max_par", type=int, default=10, help="concurrent GPU jobs (0.5B model: ~3-6 GB each)")
    ap.add_argument("--no_yellow_round", action="store_true")
    args = ap.parse_args()
    P = profile(args.profile)
    if args.profile == "smoke":
        make_smoke_inputs(P)
    for k in ("runs", "results", "reports"):
        os.makedirs(P[k], exist_ok=True)
    cfg = yaml.safe_load(open(os.path.join(ROOT, P["config"]), encoding="utf-8"))
    langs = cfg["data"]["read_langs"]
    R = Runner(P, args.max_par)
    D, M = P["data"], P["model"]
    facts = f"{D}/facts.jsonl"
    t_start = time.time()
    R.log(f"\n## Phase 1 GPU run ({args.profile}) started {now()} | git {R.git} | max_par {args.max_par}")

    # ------------------------------------------------------------------ preflight
    for f in ("facts.jsonl", "labels.json", "templates_en.json", "heal_text.jsonl", "background_text.jsonl", "heldout_text.jsonl"):
        assert os.path.exists(os.path.join(D, f)), f"missing {D}/{f}"
    for l in langs:
        t = json.load(open(os.path.join(D, f"templates_{l}.json"), encoding="utf-8"))
        bad = [r for r, v in t.items() if not r.startswith("_") and len(v["questions"]) < 2]
        assert not bad, f"templates_{l}: < 2 questions for {bad}"
    if args.profile == "full":
        import torch
        assert torch.cuda.is_available(), "no CUDA device"
        R.log(f"- GPU: {torch.cuda.get_device_name(0)}; torch {torch.__version__}; data sha256 facts={sha256(facts)[:16]}")

    def heal_job(tag, layers, extra):
        out = f"{P['runs']}/healed_{tag}"
        argv = ["wo.train.heal", "--model", M, "--layers", layers, "--text", f"{D}/heal_text.jsonl",
                "--background", f"{D}/background_text.jsonl", "--heldout", f"{D}/heldout_text.jsonl", "--out", out] + extra
        return {"name": f"heal_{tag}", "argv": argv}, out

    def write_job(name, healed, split, world, t, lr, ep, n_para, out, pair=None, deps=()):
        argv = ["wo.train.write_smf", "--model", M, "--healed", healed, "--facts", facts, "--split", split, "--world", world,
                "--t", str(t), "--lr", str(lr), "--epochs", str(max(1, ep * P["epochs_scale"]) if P["epochs_scale"] else 1),
                "--n_para", str(n_para), "--out", out]
        if pair:
            argv += ["--pair", pair]
        if P["write_bsz"]:
            argv += ["--bsz", P["write_bsz"]]
        return {"name": name, "argv": argv, "deps": list(deps)}

    def eval_job(name, healed, worlds, langs_, conds, tag, out, split="eval", adapters=None, limit=None, deps=()):
        argv = ["wo.eval.run_eval", "--model", M, "--healed", healed, "--worlds", worlds, "--facts", facts, "--data", D,
                "--split", split, "--langs", langs_, "--conditions", conds, "--tag", tag, "--out", out]
        if adapters:
            argv += ["--adapters", adapters]
        if limit:
            argv += ["--limit", str(limit)]
        return {"name": name, "argv": argv, "deps": list(deps)}

    def score_dev(path):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        acc = (sum(r["correct_A"] for r in rows) + sum(r["correct_B"] for r in rows)) / (2 * len(rows))
        ch = [r for r in rows if r["changed"]]
        pca = sum(r["correct_A"] and r["correct_B"] for r in ch) / max(1, len(ch))
        return acc, pca

    # ------------------------------------------------------------------ stages 1-3: heal, grid, selection
    attempts = [("main", P["layers"], [], 8), ("F1_para16", P["layers"], [], 16)]
    if args.profile == "full":
        attempts += [("F2_topk64", "8,12,16", ["--topk", "64"], 16), ("F3_layers12-16-20", "12,16,20", [], 16)]
    R.log("- pre-registered SMF selection order: " + ", ".join(f"(t={t}, lr={lr}, ep={ep})" for t, lr, ep in GRID)
          + "; rule: first with dev acc>=0.80 and PCA>=0.70, else first with acc>=0.80, else next fallback")
    chosen = None
    heal_tag_of = {"main": "main", "F1_para16": "main", "F2_topk64": "topk64", "F3_layers12-16-20": "layers12-16-20"}
    for att, layers, heal_extra, n_para in attempts:
        htag = heal_tag_of[att]
        hj, healed = heal_job(htag, layers, P["heal"] + heal_extra)  # later flags win in argparse (topk 64)
        jobs = [hj]
        cdir = f"{P['results']}/ceiling_{htag}"
        for l in ["en"] + langs:
            jobs.append(eval_job(f"ceiling_{htag}_{l}", healed, "-", l, "ceiling", "vanilla", cdir, deps=[hj["name"]]))
        grid_dirs = {}
        for t, lr, ep in GRID:
            key = f"{att}_t{t}_lr{lr}_ep{ep}"
            wdir = f"{P['runs']}/grid/{key}"
            grid_dirs[(t, lr, ep)] = (key, wdir)
            jA = write_job(f"grid_{key}_A", healed, "dev", "A", t, lr, ep, n_para, f"{wdir}/dev_A.pt", deps=[hj["name"]])
            jB = write_job(f"grid_{key}_B", healed, "dev", "B", t, lr, ep, n_para, f"{wdir}/dev_B.pt", deps=[hj["name"]])
            jE = eval_job(f"grid_{key}_eval", healed, wdir, "en", "memory", "devcheck", f"{P['results']}/dev/{key}",
                          split="dev", deps=[jA["name"], jB["name"]])
            jobs += [jA, jB, jE]
        ok = R.run(jobs)
        hr = json.load(open(f"{healed}/heal_report.json", encoding="utf-8")) if os.path.exists(f"{healed}/heal_report.json") else {}
        if hr.get("perplexity"):
            rc = hr["perplexity"]["rel_change"]
            flag = all(abs(rc.get(l, 0)) <= 0.02 for l in ("en", "hi"))
            R.log(f"- heal {htag}: gates {[round(g, 4) for g in hr.get('gates', [])]}; "
                  f"loss {hr['loss_first100_mean']:.3f} -> {hr['loss_last100_mean']:.3f}; perplexity relative change "
                  + ", ".join(f"{l} {100*v:+.2f}%" for l, v in rc.items()) + f"; en & hi within 2%: {flag}")
        table = []
        for (t, lr, ep) in GRID:
            key, wdir = grid_dirs[(t, lr, ep)]
            p = f"{P['results']}/dev/{key}/devcheck_en_memory.jsonl"
            if os.path.exists(p):
                acc, pca = score_dev(p)
                table.append(((t, lr, ep), acc, pca, key, wdir))
                R.log(f"  - dev grid {key}: English acc {100*acc:.1f}%, PCA {100*pca:.1f}%")
        pick = next((x for x in table if x[1] >= 0.80 and x[2] >= 0.70), None) or next((x for x in table if x[1] >= 0.80), None)
        if args.profile == "smoke" and pick is None and table:
            pick = table[0]  # random tiny model: exercise the downstream path
        if pick:
            chosen = dict(attempt=att, heal_tag=htag, healed=healed, layers=layers, n_para=n_para, t=pick[0][0], lr=pick[0][1],
                          epochs=pick[0][2], dev_acc=pick[1], dev_pca=pick[2], grid_dir=pick[4], ceiling_dir=cdir,
                          heal_extra=heal_extra)
            break
        R.log(f"- attempt {att}: no setting reached English dev acc >= 80%" + ("" if ok else " (some jobs failed)"))
    if not chosen:
        R.log("- **RED (G1a)**: no SMF setting reached 80% English on dev after all fallbacks. Stop and fix writing.")
        print("RED: writing never reached 80% on dev; see reports/runlog.md"); sys.exit(2)
    R.log(f"- **chosen SMF setting** {json.dumps({k: v for k, v in chosen.items() if k not in ('grid_dir',)})}")
    json.dump(chosen, open(f"{P['reports']}/smf_choice.json", "w", encoding="utf-8"), indent=1)
    if args.profile == "full":  # record in the config (plan: "Record it in configs/phase1.yaml")
        import re
        cp = os.path.join(ROOT, P["config"])
        txt = open(cp, encoding="utf-8").read()
        smf = (f"smf:                          # chosen by scripts/phase1_gpu.py {now()} (attempt {chosen['attempt']}, "
               f"dev acc {100*chosen['dev_acc']:.1f}%, dev PCA {100*chosen['dev_pca']:.1f}%)\n"
               f"  t: {chosen['t']}\n  lr: {chosen['lr']}\n  epochs: {chosen['epochs']}\n  n_paraphrases: {chosen['n_para']}\n")
        txt = re.sub(r"smf:.*?\n  t: .*?\n  lr: .*?\n  epochs: .*?\n(  n_paraphrases: .*?\n)?", smf, txt, flags=re.S)
        txt = re.sub(r"\n  layers: \[.*?\]", "\n  layers: [" + ", ".join(chosen["layers"].split(",")) + "]", txt)
        if "--topk" in chosen["heal_extra"]:
            txt = re.sub(r"\n  topk: \d+", "\n  topk: 64", txt)
        open(cp, "w", encoding="utf-8").write(txt)

    healed, t, lr, ep, n_para = chosen["healed"], chosen["t"], chosen["lr"], chosen["epochs"], chosen["n_para"]
    W = f"{P['runs']}/worlds"
    os.makedirs(W, exist_ok=True)
    for w in "AB":  # dev worlds of the chosen setting (used only for YELLOW-round selection)
        shutil.copy(f"{chosen['grid_dir']}/dev_{w}.pt", f"{W}/dev_{w}.pt")
    g1 = f"{P['results']}/gate1"; g2 = f"{P['results']}/gate2"
    os.makedirs(g1, exist_ok=True)
    for f in os.listdir(chosen["ceiling_dir"]):  # ceilings measured on the chosen healed memory
        shutil.copy(os.path.join(chosen["ceiling_dir"], f), os.path.join(g1, f))

    # ------------------------------------------------------------------ stage 4-6: worlds, gates
    cks = f"{P['reports']}/checksums.txt"

    def log_checksums(label):
        if not all(os.path.exists(f"{W}/eval_{w}.pt") for w in "AB"):
            R.log(f"- checksum '{label}' skipped: eval worlds missing")
            return
        with open(cks, "a", encoding="utf-8") as f:
            f.write(f"{now()} {label}\n")
            for w in "AB":
                f.write(f"{sha256(f'{W}/eval_{w}.pt')}  {W}/eval_{w}.pt\n")

    eA = write_job("world_eval_A", healed, "eval", "A", t, lr, ep, n_para, f"{W}/eval_A.pt")
    eB = write_job("world_eval_B", healed, "eval", "B", t, lr, ep, n_para, f"{W}/eval_B.pt")
    ck = "checksum_eval_worlds"

    def after_eval_world():
        if R.done("world_eval_A") and R.done("world_eval_B") and not R.done(ck):
            log_checksums("eval worlds written")
            json.dump({"name": ck, "finished": now()}, open(R.marker(ck), "w"))
    R.on_done["world_eval_A"] = after_eval_world
    R.on_done["world_eval_B"] = after_eval_world
    jobs = [eA, eB]
    calib = []
    for k in range(4):
        for w in "AB":
            j = write_job(f"world_calib#{k}_{w}", healed, "calib", w, t, lr, ep, n_para, f"{W}/calib#{k}_{w}.pt", pair=f"#{k}")
            calib.append(j["name"]); jobs.append(j)
    after_eval_world()
    # Gate 1: memory + routing replay (needs eval worlds AND their checksum)
    for l in ["en"] + langs:
        jobs.append(eval_job(f"gate1_{l}_memory", healed, W, l, "memory", "vanilla", g1, deps=[eA["name"], eB["name"], ck]))
    for l in langs:
        jobs.append(eval_job(f"gate1_{l}_replay", healed, W, l, "replay", "vanilla", g1, limit=P["replay_limit"],
                             deps=[eA["name"], eB["name"], ck]))
    # Gate 2: interfaces on calibration worlds only, then evaluation on the frozen eval worlds
    AD = f"{P['runs']}/adapters"
    for m in METHODS:
        argv = ["wo.train.train_interfaces", "--model", M, "--healed", healed, "--worlds", W, "--facts", facts, "--data", D,
                "--langs", ",".join(langs), "--method", m, "--steps", str(P["if_steps"]), "--rank", str(P["rank"]),
                "--pairs", "#0,#1,#2,#3", "--seed", "0", "--out", f"{AD}/{m}.pt"]
        if P["if_bsz"]:
            argv += ["--bsz", P["if_bsz"]]
        # trained strictly after the eval worlds are frozen and checksummed (retrospective protocol, G2d)
        jobs.append({"name": f"train_{m}", "argv": argv, "deps": calib + [ck]})
        for l in langs:
            jobs.append(eval_job(f"gate2_{m}_{l}", healed, W, l, "memory", m, g2, adapters=f"{AD}/{m}.pt",
                                 deps=[f"train_{m}", eA["name"], eB["name"], ck]))
    for l in langs:
        jobs.append(eval_job(f"gate2_paired_effect_ceiling_{l}", healed, W, l, "ceiling", "paired_effect_ceiling", g2,
                             adapters=f"{AD}/paired_effect.pt", deps=["train_paired_effect"]))
    ok = R.run(jobs)
    log_checksums("after Gate 1 and Gate 2 evaluation (must equal the first block)")
    import torch
    for m in METHODS:
        if os.path.exists(f"{AD}/{m}.pt"):
            meta = torch.load(f"{AD}/{m}.pt", map_location="cpu")["meta"]
            R.log(f"  - {m}: mean loss terms " + ", ".join(f"{k} {v:.4f}" for k, v in meta.get("mean_loss_terms", {}).items()))
    nb = ["--n_boot", str(P["n_boot"])]
    subprocess.call([PY, "-m", "wo.eval.summarize", "--results", g1, "--out", f"{P['reports']}/gate1.md"] + nb, cwd=ROOT)
    subprocess.call([PY, "-m", "wo.eval.summarize", "--results", f"{g1},{g2}", "--out", f"{P['reports']}/gate2.md", "--gate2",
                     "--baseline", "combined", "--method", "paired_effect"] + nb, cwd=ROOT)
    dec_args = ["--results", f"{g1},{g2}", "--config", P["config"], "--checksums", cks, "--adapters_dir", AD, "--facts", facts] + nb
    subprocess.call([PY, "-m", "wo.eval.decide"] + dec_args + ["--out", f"{P['reports']}/PHASE1_DECISION_draft.md"], cwd=ROOT)
    dec = json.load(open(f"{P['reports']}/PHASE1_DECISION_draft.json", encoding="utf-8"))["decision"]
    R.log(f"- Gates done {now()}: decision draft **{dec}** (all jobs ok: {ok})")

    # ------------------------------------------------------------------ stage 7: YELLOW tuning round
    if (dec == "YELLOW" or args.profile == "smoke") and not args.no_yellow_round:
        R.log("- YELLOW round: variants (effect 0.5 / 2, rank 32, steps 3000, K=8) selected on DEV PCA, then evaluated once on eval")
        jobs = []
        for k in range(4, 8):
            for w in "AB":
                jobs.append(write_job(f"world_calib#{k}_{w}", healed, "calib", w, t, lr, ep, n_para, f"{W}/calib#{k}_{w}.pt", pair=f"#{k}"))
        k8 = [j["name"] for j in jobs]
        steps = P["if_steps"]
        variants = {"pe_eff0.5": ["--effect_weight", "0.5"], "pe_eff2": ["--effect_weight", "2"],
                    "pe_rank32": ["--rank", "32" if args.profile == "full" else "8"],
                    "pe_steps3000": ["--steps", str(2 * steps)], "pe_K8": ["--pairs", ",".join(f"#{k}" for k in range(8))]}
        dev = f"{P['results']}/yellow_dev"
        for v, extra in variants.items():
            argv = ["wo.train.train_interfaces", "--model", M, "--healed", healed, "--worlds", W, "--facts", facts, "--data", D,
                    "--langs", ",".join(langs), "--method", "paired_effect", "--steps", str(steps), "--rank", str(P["rank"]),
                    "--pairs", "#0,#1,#2,#3", "--seed", "0", "--out", f"{AD}/{v}.pt"]
            if P["if_bsz"]:
                argv += ["--bsz", P["if_bsz"]]
            argv += extra  # later flags override
            jobs.append({"name": f"train_{v}", "argv": argv, "deps": k8 if v == "pe_K8" else calib})
            jobs.append(eval_job(f"yellowdev_{v}", healed, W, ",".join(langs), "memory", v, dev, split="dev",
                                 adapters=f"{AD}/{v}.pt", deps=[f"train_{v}"]))
        R.run(jobs)
        best, best_pca = None, -1
        for v in variants:
            ps = [f"{dev}/{v}_{l}_memory.jsonl" for l in langs]
            if all(os.path.exists(p) for p in ps):
                pca = sum(score_dev(p)[1] for p in ps) / len(ps)
                R.log(f"  - YELLOW variant {v}: mean dev PCA {100*pca:.1f}%")
                if pca > best_pca:
                    best, best_pca = v, pca
        if best:
            R.log(f"- YELLOW: selected {best} on dev; evaluating once on eval")
            jobs = [eval_job(f"gate2_tuned_{l}", healed, W, l, "memory", "paired_effect_tuned", g2, adapters=f"{AD}/{best}.pt",
                             deps=[eA["name"], eB["name"], ck]) for l in langs]
            jobs += [eval_job(f"gate2_tuned_ceiling_{l}", healed, W, l, "ceiling", "paired_effect_tuned_ceiling", g2,
                              adapters=f"{AD}/{best}.pt") for l in langs]
            R.run(jobs)
            log_checksums("after YELLOW round (must equal the first block)")
            subprocess.call([PY, "-m", "wo.eval.decide"] + dec_args + ["--method", "paired_effect_tuned",
                            "--method_ceiling_tag", "paired_effect_tuned_ceiling",
                            "--out", f"{P['reports']}/PHASE1_DECISION_after_yellow_draft.md"], cwd=ROOT)

    hours = (time.time() - t_start) / 3600
    R.log(f"- Phase 1 GPU run finished {now()}: wall-clock {hours:.2f} h on one GPU (= GPU-hours used this session)")
    print(f"PHASE 1 RUN FINISHED in {hours:.2f} h. Read {P['reports']}/PHASE1_DECISION_draft.md and reports/runlog.md")


if __name__ == "__main__":
    main()
