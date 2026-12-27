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
                    replay_limit=600, n_boot=2000, eval_limit=None,
                    flores=os.path.expanduser("~/flores200_dataset"), s13_cap_min=90, s13_used_min=50)
    if name == "smoke":
        S = "/tmp/wo_p1smoke"
        return dict(model=f"{S}/model", data=f"{S}/data", runs=f"{S}/runs", results=f"{S}/results", reports=f"{S}/reports",
                    config="configs/phase1.yaml", heal=["--n_sub", "8", "--topk", "4", "--d_key", "16", "--steps", "3", "--bsz", "4"],
                    layers="1,2", d_key="16", write_bsz="8", epochs_scale=0, if_steps=2, if_bsz="4", rank=4,
                    replay_limit=4, n_boot=50, eval_limit=None, smoke_root=S, flores=f"{S}/flores",
                    s13_cap_min=90, s13_used_min=0)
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
    os.makedirs(f"{S}/flores/devtest")
    for code in ("eng_Latn", "deu_Latn", "rus_Cyrl", "hin_Deva"):
        with open(f"{S}/flores/devtest/{code}.devtest", "w", encoding="utf-8") as fo:
            fo.write("This is a short test sentence.\nAnother one follows here.\n")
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
    ap.add_argument("--ladder", action="store_true",
                    help="also train/evaluate align2, writeread, paired (not used by any gate; Phase 2 baseline table)")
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

    # ------------------------------------------------------------------ stages 1-3 (revised 27 Dec, founder decisions)
    # Q/A writes now use exactly the evaluation prompt (instruction line included); all earlier dev-grid results were
    # written with the old prompt and are kept only as history. Order: push working settings on the original memory
    # (top-k 32) -> top-k 64 (already healed) -> layers 12,16,20 (re-heal, last resort). Step 1.3 cap: 1.5 GPU-h.
    if not R.done("founder_decisions_27dec"):
        R.log("\n### Founder decisions, 27 Dec 2026 (logged before any new result)\n"
              "1. Heal check is one-sided: lower perplexity is fine, more than 2% higher is not. Counted as passed only if "
              "(a) held-out and heal text share no documents and (b) FLORES-200 devtest perplexity (en, de, ru, hi) is at "
              "most 2% above the original model. No re-heal.\n"
              "2. Q/A write prompts now equal the evaluation prompt (instruction line included). Eval and calibration "
              "worlds written 11:01-11:40 UTC with the old prompt were stopped/discarded (moved to runs/invalid_oldprompt/).\n"
              "3. Fallback order: epochs 12-16, lr 5e-2 / 1e-1, rows t 2,000-4,000 (16 paraphrases, since 16 beat 8: "
              "57.9% -> 75.0% at the same setting) -> top-k 64 -> layers 12,16,20 (re-heal, last resort). Step 1.3 capped "
              f"at {P['s13_cap_min']} GPU-min in total ({P['s13_used_min']} min already used by the old-prompt grids).\n"
              "4. Bar: 80% English dev accuracy. 70-80%: continue to both gates at the best setting, logged as a deviation "
              "(80% stays the bar for Phase 2). Below 70% after all options: stop and report.\n"
              "5. For the chosen setting, record (not a gate) the English in-context ceiling and FLORES perplexity with the "
              "written eval memory loaded.")
        json.dump({"name": "founder_decisions_27dec", "finished": now()}, open(R.marker("founder_decisions_27dec"), "w"))

    # (1a) held-out vs heal text: no shared documents, no shared paragraphs
    def docs(path):
        out = [json.loads(l) for l in open(path, encoding="utf-8")]
        return {(r.get("lang"), r.get("doc_id")) for r in out}, {r["text"] for r in out}
    hd, ht = docs(f"{D}/heldout_text.jsonl"); td, tt = docs(f"{D}/heal_text.jsonl")
    overlap_docs, overlap_text = len(hd & td), len(ht & tt)
    R.log(f"- heal check (a): held-out vs heal text share {overlap_docs} documents and {overlap_text} identical paragraphs")
    assert overlap_docs == 0 and overlap_text == 0, "held-out text overlaps heal text"

    PRI = [(8, 1000, 3e-2), (12, 2000, 5e-2), (12, 2000, 1e-1), (12, 4000, 5e-2), (16, 2000, 5e-2), (16, 4000, 1e-1)]
    if args.profile == "smoke":
        PRI = [(8, 1000, 3e-2), (12, 2000, 5e-2)]
    N_PARA = 16
    arms = [("main", P["layers"], [], PRI), ("topk64", P["layers"], ["--topk", "64"], [(8, 1000, 3e-2)])]
    last = ("layers12-16-20", "12,16,20", [], [(8, 1000, 3e-2), (12, 2000, 5e-2)])
    order = [(h, e, t, lr) for h, _, _, pri in arms for (e, t, lr) in pri]
    R.log("- pre-registered v2 selection order (16 paraphrases): "
          + ", ".join(f"{h}(ep{e}, t{t}, lr{lr})" for h, e, t, lr in order)
          + f", then (budget permitting) {last[0]}; rule: first with dev acc>=0.80 and PCA>=0.70, else first with "
            "acc>=0.80; else best acc in [0.70, 0.80) as a logged deviation; else stop")

    def arm_jobs(htag, layers, heal_extra, pri):
        hj, healed = heal_job(htag, layers, P["heal"] + heal_extra)
        jobs = [hj]
        cdir = f"{P['results']}/ceiling_{htag}"
        for l in ["en"] + langs:
            jobs.append(eval_job(f"ceiling_{htag}_{l}", healed, "-", l, "ceiling", "vanilla", cdir, deps=[hj["name"]]))
        jobs.append({"name": f"ppl_heal_{htag}", "deps": [hj["name"]],
                     "argv": ["wo.eval.ppl_check", "--model", M, "--healed", healed, "--flores", P["flores"],
                              "--langs", "en,de,ru,hi", "--out", f"{P['reports']}/ppl_heal_{htag}.json"]})
        cells = []
        for e, t, lr in sorted(pri, key=lambda x: -x[0]):  # longest writes start first
            key = f"v2_{htag}_t{t}_lr{lr}_ep{e}"
            wdir = f"{P['runs']}/grid/{key}"
            jA = write_job(f"grid_{key}_A", healed, "dev", "A", t, lr, e, N_PARA, f"{wdir}/dev_A.pt", deps=[hj["name"]])
            jB = write_job(f"grid_{key}_B", healed, "dev", "B", t, lr, e, N_PARA, f"{wdir}/dev_B.pt", deps=[hj["name"]])
            jE = eval_job(f"grid_{key}_eval", healed, wdir, "en", "memory", "devcheck", f"{P['results']}/dev/{key}",
                          split="dev", deps=[jA["name"], jB["name"]])
            jobs += [jA, jB, jE]
            cells.append((e, t, lr, key, wdir))
        return jobs, healed, cdir, cells

    def collect(htag, layers, heal_extra, healed, cdir, cells):
        out = []
        for e, t, lr, key, wdir in cells:
            pth = f"{P['results']}/dev/{key}/devcheck_en_memory.jsonl"
            if os.path.exists(pth):
                acc, pca = score_dev(pth)
                R.log(f"  - dev grid {key}: English acc {100*acc:.1f}%, PCA {100*pca:.1f}%")
                out.append(dict(attempt=f"v2_{htag}", heal_tag=htag, healed=healed, layers=layers, n_para=N_PARA, t=t, lr=lr,
                                epochs=e, dev_acc=acc, dev_pca=pca, grid_dir=wdir, ceiling_dir=cdir, heal_extra=heal_extra))
        return out

    def heal_ppl_ok(htag):
        pth = f"{P['reports']}/ppl_heal_{htag}.json"
        if not os.path.exists(pth):
            return False
        r = json.load(open(pth, encoding="utf-8"))
        R.log(f"- heal check (b) {htag}: FLORES-200 devtest perplexity original -> healed: "
              + ", ".join(f"{l} {r['original'][l]:.2f} -> {r['healed'][l]:.2f} ({100*r['healed_rel_change'][l]:+.2f}%)"
                          for l in r["original"]) + f"; one-sided 2% check: {'PASS' if r['heal_check_pass'] else 'FAIL'}")
        return bool(r["heal_check_pass"])

    t13 = time.time()
    all_jobs, meta = [], []
    for htag, layers, heal_extra, pri in arms:
        jobs, healed, cdir, cells = arm_jobs(htag, layers, heal_extra, pri)
        all_jobs += jobs; meta.append((htag, layers, heal_extra, healed, cdir, cells))
    R.run(all_jobs)
    table = []
    for htag, layers, heal_extra, healed, cdir, cells in meta:
        heal_ppl_ok(htag)
        table += collect(htag, layers, heal_extra, healed, cdir, cells)
    rank = {(h, e, t, lr): i for i, (h, e, t, lr) in enumerate(order)}
    table.sort(key=lambda c: rank.get((c["heal_tag"], c["epochs"], c["t"], c["lr"]), 99))

    def pick(tab):
        return (next((c for c in tab if c["dev_acc"] >= 0.80 and c["dev_pca"] >= 0.70), None)
                or next((c for c in tab if c["dev_acc"] >= 0.80), None))
    chosen = pick(table)
    used = P["s13_used_min"] + (time.time() - t13) / 60
    if not chosen and args.profile == "full" and used + 30 <= P["s13_cap_min"]:
        R.log(f"- no v2 setting reached 80%; step 1.3 budget used {used:.0f}/{P['s13_cap_min']} min -> last resort {last[0]}")
        jobs, healed, cdir, cells = arm_jobs(*last)
        R.run(jobs)
        heal_ppl_ok(last[0])
        table += collect(last[0], last[1], last[2], healed, cdir, cells)
        chosen = pick(table)
    elif not chosen:
        R.log(f"- no v2 setting reached 80%; step 1.3 budget used {used:.0f}/{P['s13_cap_min']} min: {last[0]} not run (cap)")
    deviation = False
    if not chosen:
        band = [c for c in table if 0.70 <= c["dev_acc"] < 0.80]
        if band:
            chosen, deviation = max(band, key=lambda c: (c["dev_acc"], c["dev_pca"])), True
            R.log(f"- **DEVIATION (founder rule 4)**: best English dev acc {100*chosen['dev_acc']:.1f}% is in the 70-80% band; "
                  "continuing to both gates at this setting; 80% stays the bar for Phase 2")
    if args.profile == "smoke" and not chosen and table:
        chosen = table[0]  # random tiny model: exercise the downstream path
    used = P["s13_used_min"] + (time.time() - t13) / 60
    R.log(f"- step 1.3 GPU time: {used:.0f} min of the {P['s13_cap_min']} min cap")
    if not chosen:
        best = max(table, key=lambda c: c["dev_acc"]) if table else None
        R.log("- **STOP (founder rule 4)**: English dev accuracy below 70% after all options"
              + (f" (best {best['attempt']} ep{best['epochs']} t{best['t']} lr{best['lr']}: {100*best['dev_acc']:.1f}%)" if best else ""))
        print("STOP: English dev accuracy < 70% after all options; see reports/runlog.md"); sys.exit(2)
    if args.profile == "full" and not heal_ppl_ok(chosen["heal_tag"]):
        R.log(f"- **STOP (founder rule 1)**: FLORES perplexity of healed memory {chosen['heal_tag']} is more than 2% above "
              "the original model (or missing)")
        print("STOP: heal check (FLORES) failed; see reports/runlog.md"); sys.exit(3)
    chosen["deviation"] = deviation
    R.log(f"- **chosen SMF setting** {json.dumps({k: v for k, v in chosen.items() if k not in ('grid_dir',)})}")
    json.dump(chosen, open(f"{P['reports']}/smf_choice.json", "w", encoding="utf-8"), indent=1)
    if args.profile == "full":  # record in the config (plan: "Record it in configs/phase1.yaml")
        import re
        cp = os.path.join(ROOT, P["config"])
        txt = open(cp, encoding="utf-8").read()
        smf = (f"smf:                          # chosen by scripts/phase1_gpu.py {now()} (attempt {chosen['attempt']}, "
               f"dev acc {100*chosen['dev_acc']:.1f}%, dev PCA {100*chosen['dev_pca']:.1f}%"
               f"{', G1a DEVIATION band' if chosen.get('deviation') else ''})\n"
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
    # Job order = start priority. Verdict-critical first: the gates use only paired_effect, combined and vanilla
    # (G2a-G2d), so those trainings start first; the ladder methods are optional (--ladder) and start last.
    AD = f"{P['runs']}/adapters"
    gate_methods = ["paired_effect", "combined"] + (["align2", "writeread", "paired"] if args.ladder else [])

    def train_job(m):
        argv = ["wo.train.train_interfaces", "--model", M, "--healed", healed, "--worlds", W, "--facts", facts, "--data", D,
                "--langs", ",".join(langs), "--method", m, "--steps", str(P["if_steps"]), "--rank", str(P["rank"]),
                "--pairs", "#0,#1,#2,#3", "--seed", "0", "--out", f"{AD}/{m}.pt"]
        if P["if_bsz"]:
            argv += ["--bsz", P["if_bsz"]]
        # trained strictly after the eval worlds are frozen and checksummed (retrospective protocol, G2d)
        return {"name": f"train_{m}", "argv": argv, "deps": calib + [ck]}
    jobs += [train_job("paired_effect"), train_job("combined")]
    for l in ["en"] + langs:  # Gate 1 memory reads (needs eval worlds AND their checksum)
        jobs.append(eval_job(f"gate1_{l}_memory", healed, W, l, "memory", "vanilla", g1, deps=[eA["name"], eB["name"], ck]))
    for m in ["paired_effect", "combined"]:
        for l in langs:
            jobs.append(eval_job(f"gate2_{m}_{l}", healed, W, l, "memory", m, g2, adapters=f"{AD}/{m}.pt",
                                 deps=[f"train_{m}", eA["name"], eB["name"], ck]))
    for l in langs:
        jobs.append(eval_job(f"gate2_paired_effect_ceiling_{l}", healed, W, l, "ceiling", "paired_effect_ceiling", g2,
                             adapters=f"{AD}/paired_effect.pt", deps=["train_paired_effect"]))
    for l in langs:  # G1d (signal, not a stop condition)
        jobs.append(eval_job(f"gate1_{l}_replay", healed, W, l, "replay", "vanilla", g1, limit=P["replay_limit"],
                             deps=[eA["name"], eB["name"], ck]))
    # founder rule 5 (record only, not a gate): what writing costs, with the written eval memory (world A) loaded
    cj = eval_job("cost_ceiling_written_en", healed, W, "en", "ceiling", "written_ceiling", f"{P['results']}/cost",
                  deps=[eA["name"], eB["name"], ck])
    cj["argv"] += ["--ceiling_world", f"{W}/eval_A.pt"]
    jobs.append(cj)
    jobs.append({"name": "ppl_written_eval_A", "deps": [eA["name"], eB["name"], ck],
                 "argv": ["wo.eval.ppl_check", "--model", M, "--healed", healed, "--flores", P["flores"], "--langs",
                          "en,de,ru,hi", "--world", f"{W}/eval_A.pt", "--out", f"{P['reports']}/ppl_written_eval_A.json"]})
    for m in gate_methods[2:]:
        jobs.append(train_job(m))
        for l in langs:
            jobs.append(eval_job(f"gate2_{m}_{l}", healed, W, l, "memory", m, g2, adapters=f"{AD}/{m}.pt",
                                 deps=[f"train_{m}", eA["name"], eB["name"], ck]))
    ok = R.run(jobs)
    log_checksums("after Gate 1 and Gate 2 evaluation (must equal the first block)")
    import torch
    for m in gate_methods:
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
    cp = f"{P['results']}/cost/written_ceiling_en_ceiling.jsonl"
    if os.path.exists(cp):
        acc, _ = score_dev(cp)
        base_c = f"{g1}/vanilla_en_ceiling.jsonl"
        b_acc = score_dev(base_c)[0] if os.path.exists(base_c) else float("nan")
        R.log(f"- cost of writing (record only): English in-context ceiling {100*b_acc:.1f}% (base memory) -> "
              f"{100*acc:.1f}% (written eval memory A loaded)")
    pw = f"{P['reports']}/ppl_written_eval_A.json"
    if os.path.exists(pw):
        r = json.load(open(pw, encoding="utf-8"))
        R.log("- cost of writing (record only): FLORES perplexity original / healed / written: "
              + ", ".join(f"{l} {r['original'][l]:.2f} / {r['healed'][l]:.2f} / {r['written'][l]:.2f} "
                          f"({100*r['written_rel_change_vs_original'][l]:+.2f}% vs original)" for l in r["original"]))
    R.log(f"- Phase 1 verdict jobs finished {now()}; total wall time this launch {(time.time() - t_start)/60:.0f} min")
    json.dump({"decision": dec, "finished": now(), "all_jobs_ok": ok},
              open(os.path.join(P["runs"], "PHASE1_DONE.json"), "w", encoding="utf-8"))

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
