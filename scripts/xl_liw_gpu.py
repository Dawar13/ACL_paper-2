"""Phase 1 (rest): Language-Invariant Writing (LIW), Rungs 0-1 (owner instruction 30 Dec 2026; DECISIONS_LOG).

Jobs (one per VM):
  r0q15  Rung 0 on Qwen2.5-1.5B: regenerate W0 and OCD-S2 with the recorded commands (two subprocesses), A2, A3,
         A1, A4 -> rung0.json (pre-registered rules), then the r1-a arms on the same VM (W0, OCD-S2 from the regenerated
         adapters; LIW; LIW-EN), then free generation (W0, OCD-S2, LIW, the teacher) and the r1-a gates G1-G3.
  r0big  A2 for Qwen2.5-7B and Llama-3.1-8B (DE, RU, FR, ZH) plus their B0 teacher ceilings (Rung 2's ceilings).
  r1b    the r1-b arms (BN-S2, FT-S2, LIW-noBN, LIW-lam3) with --rung0 <rung0.json from r0q15>, free generation BN-S2.
Usage (repo root, VM): python scripts/xl_liw_gpu.py --job r0q15 --max-minutes 100 [--rung0 runs/liw/rung0.json]
Outputs (runs/liw/<job>): liw.json (all numbers), rows/<arm>.jsonl.gz, status.txt, rung0.json; adapters in states/."""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xl import config as C                                    # noqa: E402
from xl import dossier as D                                   # noqa: E402
from xl import liw as L                                       # noqa: E402
from xl import metrics as M                                   # noqa: E402
from xl import phase1b as P                                   # noqa: E402
from xl import rpw as R                                       # noqa: E402
from xl.control import Ctx, Lock                              # noqa: E402
from xl.data import load_facts                                # noqa: E402
from xl.evaluate import items_for, run_facts                  # noqa: E402
from xl.health import belebele_sets, ppl                      # noqa: E402
from xl.modeling import cont_logprobs, greedy_batch, load_model, load_tokenizer   # noqa: E402
from xl.writers import load_state                             # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("xl_rpw_gpu", os.path.join(ROOT, "scripts", "xl_rpw_gpu.py"))
RG = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(RG)

LANGS7 = ["en", "de", "ru", "hi", "fr", "zh", "es"]
SEEN, UNSEEN = ["de", "ru"], ["fr", "zh", "es", "hi"]
A1_LANGS = ["de", "ru", "fr", "zh", "es", "hi"]
GEN_LANGS = ["en", "de", "ru", "hi", "fr", "zh"]
FID_LANGS = ["de", "ru", "fr", "zh"]
PPL_LANGS = ["en", "de", "ru", "hi"]
SUP_LANGS = ["en", "de", "ru", "hi"]
TRANS_LANGS = ["de", "ru", "ja", "ar"]
TEACHER = RG.TEACHER                                           # B0/B6 ceiling of the 1.5B, fixed in the RPW instruction
STATES = RG.STATES
T_STAR = 24
BIG = {"q7": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
       "l8": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659")}
ARMS = {"FT-S2": dict(mult=0, bn=False, slots="EDR"), "BN-S2": dict(mult=0, bn=True, slots="EDR"),
        "LIW": dict(mult=1, bn=True, slots="EDR"), "LIW-lam3": dict(mult=3, bn=True, slots="EDR"),
        "LIW-noBN": dict(mult=1, bn=False, slots="EDR"), "LIW-EN": dict(mult=1, bn=True, slots="EN")}
JOB_ARMS = {"r0q15": ["W0", "OCD-S2", "LIW", "LIW-EN"], "r1b": ["BN-S2", "FT-S2", "LIW-noBN", "LIW-lam3"]}
FREEGEN = {"r0q15": ["W0", "OCD-S2", "LIW", "teacher"], "r1b": ["BN-S2"]}
INV_ARMS = {"LIW", "LIW-lam3", "LIW-noBN", "LIW-EN"}           # arms 5-8 (dropped if A1 says invariance is unsupported)
G = dict(g1=10.0, g2_fid=85.0, g2_script=90.0, g3_en=90.0, g3_sup=2.0, g3_ppl=1.10, g4=5.0, liw_en=5.0,
         a1_seen=3.0, a2=80.0, a3=3.0, a4_en=70.0)            # fixed in the owner instruction (30 Dec)
N_GEN = 50                                                     # changed facts per state -> 200 per language
EVAL_MIN0 = 1.6                                                # minutes per state evaluation before one is measured
RESERVE = 6.0
REPORT_SHA = os.path.join(ROOT, "reports", "PHASE1_RPW_REPORT.md")


class HardStop(Exception):
    pass


r1 = RG.r1
ci = RG.ci
dci = RG.dci


def mean(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(xs)) if xs else None


# ---------------------------------------------------------------- scoring helpers
@torch.no_grad()
def score_union2(model, tok, items):
    """Union scoring with the Phase 1 scorer (cont_logprobs): rows with correct, is_target (summed) and is_target_ln
    (length-normalised) and differs (see liw.union_row)."""
    prompts, conts = [], []
    for it in items:
        for c in it["cands"]:
            prompts.append(it["prompt"]); conts.append(c)
    lp, nt = cont_logprobs(model, prompts, conts, tok.pad_token_id)
    lp, nt = lp.float().cpu(), nt.float().cpu()
    rows, pos = [], 0
    for it in items:
        K = len(it["cands"])
        rows.append(L.union_row(it, lp[pos:pos + K], nt[pos:pos + K]))
        pos += K
    return rows


SLIM = RG.SLIM + ("is_target", "is_target_ln", "differs")


def slim(rows):
    return [{k: r[k] for k in SLIM if k in r} for r in rows]


def fid(rows, key="is_target"):
    v = [r[key] for r in rows if r["changed"] and r.get("differs")]
    return r1(100 * float(np.mean(v))) if v else None


def acc(rows):
    return r1(100 * float(np.mean([r["correct"] for r in rows]))) if rows else None


def teacher_train_items(tok, F, qa, ta, world, lang):
    """LIW teacher prompts as items (training wrapper, training phrasings of qa, English fact line, ta's instruction),
    with union candidates (target first, then English labels)."""
    base = items_for(F, qa, tok, world, lang, lang, "train", "closed", wrapper="train")
    byid = {f["fact_id"]: f for f in F}
    out = []
    for it in base:
        f = byid[it["fact_id"]]
        q = R.questions(f, qa, lang, "train")[it["template"]]
        p = L.prompt_ids(tok, q, R.instruction(ta, lang), "train", R.en_fact_line(f, qa, world))
        out.append({**it, "prompt": p, "condition": "teacher_train"})
    return D.add_en_cands(out, qa, tok, F)


def teacher_check(pm, tok, F, qa, ta, langs):
    """A2/A3 numbers on the teacher training prompts, both worlds: item accuracy (argmax over the target labels) and
    the English preference (union argmax is an English label; changed facts whose target label differs)."""
    res = {}
    for l in langs:
        rows = []
        for w in "AB":
            rows += score_union2(pm, tok, teacher_train_items(tok, F, qa, ta, w, l))
        f_s, f_n = fid(rows, "is_target"), fid(rows, "is_target_ln")
        res[l] = {"acc": acc(rows), "acc_changed": acc([r for r in rows if r["changed"]]), "n": len(rows),
                  "en_pref_summed": None if f_s is None else r1(100 - f_s),
                  "en_pref_lennorm": None if f_n is None else r1(100 - f_n)}
    return res


def b0_ceiling(pm, tok, F, A, langs):
    """B0 teacher (English fact line in the eval prompt, held-out phrasings), changed-fact paired accuracy with CIs and
    union fidelity."""
    res = {}
    for l in langs:
        rows = []
        for w in "AB":
            rows += score_union2(pm, tok, D.add_en_cands(D.teacher_items(F, A, tok, w, l, "heldout"), A, tok, F))
        res[l] = {"paired": ci(rows), "fid_summed": fid(rows), "fid_lennorm": fid(rows, "is_target_ln")}
    return res


# ---------------------------------------------------------------- report sha256 table (regenerated adapters)
def report_sha(path=REPORT_SHA):
    """(arm, state) -> adapter_model.safetensors sha256 from the PHASE1_RPW_REPORT adapter table."""
    out = {}
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\|\s*([A-Za-z0-9_\-]+)\s*\|\s*(P[12][AB])\s*\|\s*`([0-9a-f]{64})`", line)
        if m:
            out[(m.group(1), m.group(2))] = m.group(3)
    return out


# ---------------------------------------------------------------- rows on disk
def save_rows(run, key, rows):
    os.makedirs(os.path.join(run, "rows"), exist_ok=True)
    with gzip.open(os.path.join(run, "rows", f"{key}.jsonl.gz"), "wt", encoding="utf-8") as fh:
        for c, d in rows.items():
            for l, rr in d.items():
                for r in rr:
                    fh.write(json.dumps({"c": c, "l": l, **r}, ensure_ascii=False) + "\n")


def load_rows(path):
    rows = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            c, l = r.pop("c"), r.pop("l")
            rows.setdefault(c, {}).setdefault(l, []).append(r)
    return rows


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=["r0q15", "r0big", "r1b"])
    ap.add_argument("--run", default="")
    ap.add_argument("--data", default="data")
    ap.add_argument("--data-b6", default="data_b6")
    ap.add_argument("--parent", default="runs/xl_v2/jobs/parent__11bb2f9874/parent.json")
    ap.add_argument("--rung0", default="", help="r1b: rung0.json written by r0q15")
    ap.add_argument("--max-minutes", type=float, default=100)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quick", type=int, default=0, help="dry run: entities per split")
    ap.add_argument("--steps", type=int, default=0, help="dry run: training steps per state")
    ap.add_argument("--model", default=C.MODEL_ID, help="engineering dry runs only (tiny CPU model)")
    ap.add_argument("--t-star", type=int, default=T_STAR, help="read point of the 1.5B (dry runs: a smaller model)")
    a = ap.parse_args()
    a.run = a.run or os.path.join("runs", "liw", a.job)
    os.makedirs(a.run, exist_ok=True)
    ctx = Ctx(a.run, a.data, "liw", a.max_minutes, True, ROOT)
    jpath = os.path.join(a.run, "liw.json")
    out = json.load(open(jpath, encoding="utf-8")) if a.resume and os.path.exists(jpath) else {}
    out.setdefault("arms", {})
    out.setdefault("timeline", [])
    out.update(status="RUNNING", job=a.job, code=ctx.code, model=a.model, max_minutes=a.max_minutes, gates_fixed=G,
               protocol="Phase 1 (rest): LIW 3-rung ladder (owner instruction 30 Dec 2026)")
    out.setdefault("started", time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))

    def save():
        tmp = jpath + ".tmp"
        json.dump(out, open(tmp, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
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
            {"r0q15": run_r0q15, "r0big": run_r0big, "r1b": run_r1b}[a.job](a, ctx, out, save, mark)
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


class S:
    """Shared state of one job."""


def setup(a, out, mark, model_id=None, revision=None, splits=("P1", "P2")):
    s = S()
    s.model_id = model_id or a.model
    s.tok = load_tokenizer(s.model_id, revision=revision)
    s.A, errs = RG.load_assets(a.data, a.data_b6)
    out["asset_validate"] = errs[:20]
    if errs:
        raise RuntimeError(f"asset validation failed: {errs[:5]}")
    fpath = os.path.join(a.data, "facts_v2.jsonl")
    s.facts = {sp: load_facts(fpath, sp) for sp in splits}
    if a.quick:
        for sp in splits:
            ents = sorted({f["entity"] for f in s.facts[sp]})[:a.quick]
            s.facts[sp] = [f for f in s.facts[sp] if f["entity"] in ents]
    s.byid = {f["fact_id"]: f for sp in s.facts for f in s.facts[sp]}
    allf = [f for sp in splits for f in s.facts[sp]]
    s.sub = D.subset_entities(allf) if not a.quick and len(splits) == 2 else {f["entity"] for f in allf}
    s.subf = {sp: [f for f in s.facts[sp] if f["entity"] in s.sub] for sp in splits}
    s.pm = load_model(s.model_id, revision=revision)
    s.pm.eval()
    s.nl = s.pm.config.num_hidden_layers
    s.t = a.t_star
    out["n_layers"] = s.nl
    return s


def eval_setup(a, s):
    s.bsets = belebele_sets(a.data)
    s.kl = P.kl_texts(a.data)
    if a.quick:
        for l in s.bsets:
            s.bsets[l]["dec_docs"] = s.bsets[l]["dec_docs"][:4]
        s.parent_ref = {"dec": {w: {l: {"ppl": ppl(s.pm, s.tok, s.bsets[l]["dec_docs"])["ppl"]} for l in PPL_LANGS}
                                for w in "AB"}}
    else:
        s.parent_ref = json.load(open(a.parent))


# ---------------------------------------------------------------- Rung 0 (1.5B)
def heldout_map(A, langs):
    out = {}
    for l in langs:
        for rel in R.RELATIONS:
            out.setdefault(l, {})[rel] = A.question_sets(l, rel)[1]
    return out


def apply_rung0(s, r0):
    """qa (question source for arms 3-8) and ta (teacher instruction) from the Rung 0 decisions."""
    s.qa = L.with_questions(s.A, r0["self_templates"], heldout_map(s.A, list(r0["self_templates"]))) \
        if r0["question_source"] == "self" else s.A
    s.ta = L.with_instruction(s.qa, {l: L.ANSWER_IN[l] for l in ("de", "ru")}) if r0["teacher_instruction"] == "answer_in" \
        else s.qa
    s.lam = r0["lam"]
    s.inv_ok = r0["invariance_supported"]


def run_r0q15(a, ctx, out, save, mark):
    regen = start_regen(a, out) if "regen" not in out.get("rung0", {}) else None
    s = setup(a, out, mark)
    eval_setup(a, s)
    mark("setup done; regeneration of W0 and OCD-S2 running in two subprocesses")
    r0 = out.setdefault("rung0", {})
    F = s.subf["P1"] + s.subf["P2"]

    # A2: language-faithful targets
    if "A2" not in r0:
        base = teacher_check(s.pm, s.tok, F, s.A, s.A, ["de", "ru", "fr", "zh"])
        a2 = {"base": base, "rule": f"DE and RU teacher accuracy >= {G['a2']} on the LIW teacher prompts"}
        ok = all(base[l]["acc"] >= G["a2"] for l in ("de", "ru"))
        a2["pass_base"] = ok
        a2["teacher_instruction"] = "base"
        if not ok:
            ta = L.with_instruction(s.A, {l: L.ANSWER_IN[l] for l in ("de", "ru")})
            a2["answer_in"] = teacher_check(s.pm, s.tok, F, s.A, ta, ["de", "ru"])
            better = mean([a2["answer_in"][l]["acc"] for l in ("de", "ru")]) > mean([base[l]["acc"] for l in ("de", "ru")])
            a2["teacher_instruction"] = "answer_in" if better else "base"
        r0["A2"] = a2
        mark(f"A2 done: DE {base['de']['acc']}, RU {base['ru']['acc']} -> teacher {a2['teacher_instruction']}")
    ta_base = L.with_instruction(s.A, {l: L.ANSWER_IN[l] for l in ("de", "ru")}) \
        if r0["A2"]["teacher_instruction"] == "answer_in" else s.A

    # A3: self-translated training questions
    if "A3" not in r0:
        tr = L.self_translate(s.pm, s.tok, TRANS_LANGS, heldout_map(s.A, TRANS_LANGS))
        kept = {l: {rel: d["kept"] for rel, d in v.items()} for l, v in tr.items()}
        qs = L.with_questions(s.A, kept, heldout_map(s.A, TRANS_LANGS))
        ts = L.with_instruction(qs, {l: L.ANSWER_IN[l] for l in ("de", "ru")}) \
            if r0["A2"]["teacher_instruction"] == "answer_in" else qs
        nllb = teacher_check(s.pm, s.tok, F, s.A, ta_base, ["de", "ru"])
        selft = teacher_check(s.pm, s.tok, F, qs, ts, ["de", "ru"])
        ok = all(selft[l]["acc"] >= nllb[l]["acc"] - G["a3"] for l in ("de", "ru"))
        r0["A3"] = {"teacher_nllb": nllb, "teacher_self": selft, "question_source": "self" if ok else "nllb",
                    "kept_counts": {l: {rel: len(x) for rel, x in v.items()} for l, v in kept.items()},
                    "fallback_to_nllb": {l: [rel for rel, x in v.items() if not x] for l, v in kept.items()},
                    "chrf_min": L.CHRF_MIN, "prompt": L.TRANS_PROMPT, "stand_in": L.STAND_IN}
        r0["self_templates"] = kept
        r0["translations"] = tr
        mark(f"A3 done: teacher self DE {selft['de']['acc']} RU {selft['ru']['acc']} vs NLLB DE {nllb['de']['acc']} "
             f"RU {nllb['ru']['acc']} -> {r0['A3']['question_source']}")

    # regenerated W0 and OCD-S2
    if "regen" not in r0:
        r0["regen"] = wait_regen(regen, ctx, a)
        mark(f"regeneration done: sha256 match {r0['regen']['sha_match']}")
    adapters = r0["regen"]["paths"]

    # A1: one shared write (positive control)
    if "A1" not in r0:
        r0["A1"] = a1_control(s, adapters, mark)
        mark(f"A1 done: {r0['A1']['decision']}")

    # A4: can LIW train?
    if "A4" not in r0:
        r0["question_source"] = r0["A3"]["question_source"]
        r0["teacher_instruction"] = r0["A2"]["teacher_instruction"]
        r0["lam"], r0["invariance_supported"] = 1.0, True
        apply_rung0(s, r0)
        r0["A4"] = a4_train(a, s, mark)
        mark(f"A4 done: lam1 {r0['A4']['lam1']['pass']}, lam3 {r0['A4']['lam3']['pass']}")

    lam = 1.0
    why = ["pre-registered lambda = 1"]
    if r0["A1"]["lam"] == 0.3:
        lam = 0.3; why.append("A1: (b) < (a) on seen but >= (a) on unseen -> 0.3")
    if not r0["A4"]["lam1"]["pass"]:
        lam = 0.3; why.append("A4: lambda = 1 failed -> 0.3")
    r0.update(lam=lam, lam_why=why, invariance_supported=r0["A1"]["invariance_supported"],
              question_source=r0["A3"]["question_source"], teacher_instruction=r0["A2"]["teacher_instruction"])
    json.dump(r0, open(os.path.join(a.run, "rung0.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    save()
    with open(os.path.join(a.run, "chain.log"), "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S', time.gmtime())} RUNG0_DONE\n")
    mark(f"Rung 0 done: lambda {lam}, invariance supported {r0['invariance_supported']}, questions "
         f"{r0['question_source']}, teacher {r0['teacher_instruction']}")

    apply_rung0(s, r0)
    run_rung1(a, ctx, out, save, mark, s, "r0q15", adapters)


def start_regen(a, out):
    """The recorded regenerate commands (PHASE1_RPW_REPORT), one --run directory per arm so both can run at once."""
    procs = {}
    for arm in ("W0", "OCD-S2"):
        run = os.path.join(a.run, "rpw_regen", arm)
        cmd = [sys.executable, "scripts/xl_rpw_gpu.py", "--run", run, "--max-minutes", "90", "--only", arm,
               "--data", a.data, "--data-b6", a.data_b6, "--parent", a.parent]
        if a.quick:
            cmd += ["--quick", str(a.quick), "--steps", str(a.steps or 2), "--model", a.model]
        os.makedirs(run, exist_ok=True)
        procs[arm] = (subprocess.Popen(cmd, cwd=ROOT, stdout=open(os.path.join(run, "stdout.log"), "w"),
                                       stderr=subprocess.STDOUT), run, " ".join(cmd))
    out["regen_cmds"] = {k: v[2] for k, v in procs.items()}
    return procs


def wait_regen(procs, ctx, a):
    res = {"paths": {}, "sha": {}, "sha_match": True, "rc": {}, "cmd": {}, "closed_vs_rpw": {}}
    ref = report_sha()
    orig = json.load(open(os.path.join(ROOT, "reports", "rpw", "rpw.json"), encoding="utf-8"))["arms"]
    for arm, (p, run, cmd) in procs.items():
        while p.poll() is None:
            if ctx.remaining() < RESERVE:
                p.kill()
                raise RuntimeError(f"regeneration of {arm} did not finish in time")
            time.sleep(10)
        res["rc"][arm], res["cmd"][arm] = p.returncode, cmd
        rj = json.load(open(os.path.join(run, "rpw.json"), encoding="utf-8"))
        rec = rj["arms"].get(arm, {})
        if p.returncode != 0 or not rec.get("states"):
            raise RuntimeError(f"regeneration of {arm} failed: {rj.get('status')}")
        for sw, st in rec["states"].items():
            tr = st["train"]
            res["paths"].setdefault(arm, {})[sw] = tr["path"]
            got = tr.get("sha256", {}).get("adapter_model.safetensors")
            want = ref.get((arm, sw))
            ok = got == want
            res["sha"].setdefault(arm, {})[sw] = {"regenerated": got, "report": want, "match": ok}
            res["sha_match"] = res["sha_match"] and ok
        if not a.quick:
            res["closed_vs_rpw"][arm] = {l: {"regenerated": rec["summary"]["closed"][l]["est"],
                                             "rpw": orig[arm]["summary"]["closed"][l]["est"]} for l in LANGS7}
    return res


def a1_control(s, adapters, mark):
    """A1 positive control on the 400-fact subset, held-out template 0, both worlds. Writes at t* (both positions)."""
    t = s.t
    tok, A = s.tok, s.A
    conds = ("a_own", "b_shared", "c_english", "d_none", "ocd_full")
    rows = {c: {l: [] for l in A1_LANGS} for c in conds}
    vs = {"OCD-S2": {"train": [], "eval": []}, "W0": {"train": [], "eval": []}}
    for sp, w in STATES:
        sw = f"{sp}{w}"
        Fs = s.subf[sp]
        for arm in ("OCD-S2", "W0"):
            m, _ = load_state("lora", adapters[arm][sw], s.model_id)
            m.eval()
            Wtr = train_writes(m, tok, Fs, A, w, t)                       # [F, 3, 2, H] (en, de, ru)
            vs[arm]["train"].append(L.variance_split(Wtr.reshape(len(Fs), 3, -1)))
            We = eval_writes(m, tok, Fs, A, w, t, LANGS7)                 # [F, 7, 2, H]
            vs[arm]["eval"].append(L.variance_split(We.reshape(len(Fs), len(LANGS7), -1)))
            if arm == "OCD-S2":
                wbar = Wtr.mean(1)                                        # equal weight per language
                wen = Wtr[:, 0]
                fidx = {f["fact_id"]: i for i, f in enumerate(Fs)}
                for l in A1_LANGS:
                    items = D.add_en_cands(items_for(Fs, A, tok, w, l, l, "heldout", "closed", template_ids=[0]), A, tok, Fs)
                    pos = L.eval_positions(tok, A, items, s.byid)
                    own = L.writes(m, tok, [it["prompt"] for it in items], pos, t)
                    ix = torch.tensor([fidx[it["fact_id"]] for it in items])
                    with m.disable_adapter():
                        rows["a_own"][l] += L.score_patched(m, tok, items, pos, t, own)
                        rows["b_shared"][l] += L.score_patched(m, tok, items, pos, t, wbar[ix])
                        rows["c_english"][l] += L.score_patched(m, tok, items, pos, t, wen[ix])
                        rows["d_none"][l] += L.score_patched(m, tok, items, pos, t, None)
                    rows["ocd_full"][l] += L.score_patched(m, tok, items, pos, None, None)
            del m
        mark(f"A1 {sw} done")
    res = {"t": t, "conditions": {"a_own": "OCD-S2's own write on the eval question", "b_shared": "mean over the "
           "fact's EN, DE, RU training questions (each language weighted equally)", "c_english": "mean over the fact's "
           "EN training questions", "d_none": "parent closed book", "ocd_full": "OCD-S2 itself (reference)"},
           "acc": {}, "fid_lennorm": {}, "fid_summed": {}}
    for c in conds:
        res["acc"][c] = {l: ci(rows[c][l]) for l in A1_LANGS}
        res["fid_lennorm"][c] = {l: fid(rows[c][l], "is_target_ln") for l in A1_LANGS}
        res["fid_summed"][c] = {l: fid(rows[c][l]) for l in A1_LANGS}
    res["variance_split"] = {arm: {k: {"shared_pct": r1(mean([x["shared_pct"] for x in v])),
                                       "specific_pct": r1(mean([x["specific_pct"] for x in v]))} for k, v in d.items()}
                             for arm, d in vs.items()}
    av = {c: {l: res["acc"][c][l]["est"] for l in A1_LANGS} for c in conds}
    seen_ok = all(av["b_shared"][l] >= av["a_own"][l] - G["a1_seen"] for l in SEEN)
    unseen_b, unseen_a = mean([av["b_shared"][l] for l in UNSEEN]), mean([av["a_own"][l] for l in UNSEEN])
    unseen_ok = unseen_b >= unseen_a
    fb, fa = mean(res["fid_lennorm"]["b_shared"].values()), mean(res["fid_lennorm"]["a_own"].values())
    fid_ok = fb is not None and fa is not None and fb >= fa
    res.update(seen_ok=seen_ok, unseen_b=r1(unseen_b), unseen_a=r1(unseen_a), unseen_ok=unseen_ok, fid_b=r1(fb),
               fid_a=r1(fa), fid_ok=fid_ok, lam=1.0, invariance_supported=True)
    if seen_ok and unseen_ok and fid_ok:
        res["decision"] = "PASS (lambda 1)"
    elif not seen_ok and unseen_ok:
        res.update(lam=0.3, decision="(b) < (a) on seen, >= (a) on unseen -> lambda 0.3")
    elif not seen_ok and not unseen_ok:
        res.update(invariance_supported=False, decision="(b) < (a) on both -> invariance not supported: Rung 1 arms 1-4")
    else:
        res["decision"] = ("not PASS (seen within 3 points but " + ("unseen " if not unseen_ok else "") +
                           ("fidelity " if not fid_ok else "") + "failed); no consequence listed: lambda 1 kept")
    return res


def train_writes(m, tok, Fs, A, w, t):
    """Per fact and language (en, de, ru; NLLB training templates, training wrapper): the mean write over the training
    phrasings at (last entity token, final prompt position) -> [F, 3, 2, H]."""
    per_lang = []
    for l in ("en", "de", "ru"):
        prompts, pos, owner = [], [], []
        for i, f in enumerate(Fs):
            for q in R.questions(f, A, l, "train"):
                instr = R.instruction(A, l)
                S = L.prompt_ids(tok, q, instr, "train")
                _, e = R.anchors(tok, q, instr, "train", f["entity"], S)
                prompts.append(S); pos.append([e, len(S) - 1]); owner.append(i)
        W = L.writes(m, tok, prompts, pos, t)                           # [N, 2, H]
        o = torch.tensor(owner)
        tot = torch.zeros(len(Fs), *W.shape[1:]).index_add(0, o, W)
        cnt = torch.zeros(len(Fs)).index_add(0, o, torch.ones(len(owner)))
        per_lang.append(tot / cnt[:, None, None])
    return torch.stack(per_lang, 1)


def eval_writes(m, tok, Fs, A, w, t, langs):
    """Writes on the held-out template 0 eval prompts, per language -> [F, len(langs), 2, H]."""
    res = []
    for l in langs:
        items = items_for(Fs, A, tok, w, l, l, "heldout", "closed", template_ids=[0])
        assert [it["fact_id"] for it in items] == [f["fact_id"] for f in Fs]
        res.append(L.writes(m, tok, [it["prompt"] for it in items], L.eval_positions(tok, A, items, {f["fact_id"]: f for f in Fs}), t))
    return torch.stack(res, 1)


def examples_for(s, sp, w, slots):
    key = (sp, w, slots)
    s.ex_cache = getattr(s, "ex_cache", {})
    if key not in s.ex_cache:
        langs = sorted(set(L.SLOTS[slots]))
        ex = L.build_examples(s.tok, s.facts[sp], s.qa, s.ta, w, langs)
        L.teacher_dists(s.pm, s.tok, ex)
        s.ex_cache = {k: v for k, v in s.ex_cache.items() if k[:2] == (sp, w)}   # keep one state in memory
        s.ex_cache[key] = ex
    return s.ex_cache[key]


def arm_spec(name, s):
    d = ARMS[name]
    return {"lam": d["mult"] * s.lam, "lora_max": s.t if d["bn"] else s.nl - 1, "t": s.t, "slots": d["slots"]}


def a4_train(a, s, mark):
    """100 LIW steps on P1-A at lambda 1 and 3: both losses fall, EN accuracy on P1-A's training questions >= 70."""
    res = {"definition": "task falls: mean of the last 10 steps < mean of the first 10; invariance falls: mean of the "
                         "last 10 steps < the peak of its 10-step moving average (it is 0 at step 1, LoRA B = 0)"}
    ex = examples_for(s, "P1", "A", "EDR")
    for lam, key in ((1.0, "lam1"), (3.0, "lam3")):
        spec = {"lam": lam, "lora_max": s.t, "t": s.t, "slots": "EDR"}
        lg, m = L.train_liw(f"A4-{key}", spec, ex, s.facts["P1"], "A", "P1", s.tok, None, s.kl,
                            steps=a.steps or 100, model_id=s.model_id, return_model=True, log_every=1)
        if lg["status"] == "nonfinite":
            raise HardStop(f"non-finite loss in A4 {key}: {lg['nonfinite']}")
        task = [x["task"] for x in lg["steps"]]
        inv = [x["inv"] for x in lg["steps"]]
        k = min(10, max(1, len(task) // 3))
        ma = [float(np.mean(inv[i:i + k])) for i in range(0, len(inv) - k + 1)]
        task_falls = float(np.mean(task[-k:])) < float(np.mean(task[:k]))
        inv_falls = float(np.mean(inv[-k:])) < max(ma) if ma else False
        rows = run_facts(m, s.tok, s.facts["P1"], s.A, "A", "en", "en", "train")
        en = acc(rows)
        res[key] = {"task_first": round(float(np.mean(task[:k])), 4), "task_last": round(float(np.mean(task[-k:])), 4),
                    "inv_peak_ma": round(max(ma), 4) if ma else None, "inv_last": round(float(np.mean(inv[-k:])), 4),
                    "task_falls": task_falls, "inv_falls": inv_falls, "en_train_acc": en,
                    "pass": bool(task_falls and inv_falls and en is not None and en >= G["a4_en"]),
                    "s_per_step": lg["s_per_step"], "curve": lg["steps"][::5]}
        del m
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        mark(f"A4 {key}: task {res[key]['task_first']} -> {res[key]['task_last']}, inv peak {res[key]['inv_peak_ma']} -> "
             f"{res[key]['inv_last']}, EN train acc {en}")
    return res


# ---------------------------------------------------------------- Rung 1
def run_r1b(a, ctx, out, save, mark):
    s = setup(a, out, mark)
    eval_setup(a, s)
    r0 = json.load(open(a.rung0, encoding="utf-8"))
    out["rung0_used"] = {k: r0[k] for k in ("lam", "lam_why", "invariance_supported", "question_source",
                                            "teacher_instruction")}
    apply_rung0(s, r0)
    mark(f"setup done; rung0: lambda {s.lam}, questions {r0['question_source']}, teacher {r0['teacher_instruction']}")
    run_rung1(a, ctx, out, save, mark, s, "r1b", None)


def run_rung1(a, ctx, out, save, mark, s, job, adapters):
    arms = [x for x in JOB_ARMS[job] if s.inv_ok or x not in INV_ARMS]
    out["rung1_plan"] = arms
    rows_all = {}
    for name in arms:
        rec = out["arms"].setdefault(name, {"states": {}})
        if rec.get("complete"):
            rows_all[name] = load_rows(os.path.join(a.run, "rows", f"{name}.jsonl.gz"))
            continue
        res = rung1_arm(a, ctx, mark, save, s, name, rec, adapters)
        if res is None:
            continue
        rows_all[name] = res
        save_rows(a.run, name, res)
        rec["complete"] = True
        rec["summary"] = summarize(res, rec)
        mark(f"{name} complete: closed paired " + ", ".join(f"{l} {rec['summary']['closed'][l]['est']}" for l in LANGS7))
    for name in FREEGEN[job]:
        if name != "teacher" and not out["arms"].get(name, {}).get("complete"):
            continue
        if ctx.remaining() < 4:
            out.setdefault("skipped", []).append(f"free generation {name} (time)")
            continue
        if name not in out.setdefault("freegen", {}):
            out["freegen"][name] = freegen(s, out["arms"].get(name), name)
            mark(f"free generation {name} done")
    if job == "r0q15":
        out["gates_r1a"] = gates_r1a(out, rows_all)
        mark(f"r1-a gates: {out['gates_r1a']['verdict_g1_g3']}")


def est_arm(name, s, smoke, steps=L.STEPS):
    if name in ("W0", "OCD-S2"):
        return 4 * getattr(s, "eval_min", EVAL_MIN0)
    return 4 * (smoke * steps / 60 + 0.4 + getattr(s, "eval_min", EVAL_MIN0))


def rung1_arm(a, ctx, mark, save, s, name, rec, adapters):
    steps = a.steps or L.STEPS
    if name in ARMS:
        spec = arm_spec(name, s)
        rec["spec"] = spec
        if "smoke" not in rec:
            ex = examples_for(s, "P1", "A", spec["slots"])
            lg = L.train_liw(name, spec, ex, s.facts["P1"], "A", "P1", s.tok, None, s.kl, steps=min(20, steps),
                             model_id=s.model_id, log_every=5)
            rec["smoke"] = {"status": lg["status"], "s_per_step": lg["s_per_step"], "last": lg["steps"][-1:]}
            if lg["status"] == "nonfinite":
                raise HardStop(f"non-finite loss in the 20-step smoke test of {name}: {lg['nonfinite']}")
            mark(f"{name} smoke ok ({lg['s_per_step']} s/step)")
        need = est_arm(name, s, rec["smoke"]["s_per_step"], steps)
    else:
        need = est_arm(name, s, 0)
    if ctx.remaining() < need + RESERVE:
        rec["skipped"] = f"time: needs about {need:.0f} min, {ctx.remaining():.0f} left"
        mark(f"{name} skipped ({rec['skipped']})")
        return None
    rows = {"closed": {}, "supplied": {}}
    for sp, w in STATES:
        sw = f"{sp}{w}"
        st = rec["states"].setdefault(sw, {})
        if name in ARMS:
            path = os.path.join(a.run, "states", name, sw)
            ex = examples_for(s, sp, w, rec["spec"]["slots"])
            lg = L.train_liw(name, rec["spec"], ex, s.facts[sp], w, sp, s.tok, path, s.kl, steps=steps,
                             model_id=s.model_id, should_stop=ctx.should_stop)
            st["train"] = lg
            if lg["status"] == "nonfinite":
                raise HardStop(f"non-finite {name} {sw}: {lg['nonfinite']}")
            if lg["status"] != "ok":
                rec["incomplete"] = f"{sw}: {lg['status']}"
                mark(f"{name} {sw} stopped: {lg['status']}")
                return None
            st["regen_cmd"] = (f"python scripts/xl_liw_gpu.py --job {'r0q15' if name in JOB_ARMS['r0q15'] else 'r1b'} "
                               f"--rung0 <rung0.json> (arm {name}, state {sw}; seed {C.MASTER_SEED})")
        else:
            st["train"] = {"path": adapters[name][sw], "regenerated": True}
        t0 = time.time()
        m, _ = load_state("lora", st["train"]["path"], s.model_id)
        m.eval()
        ev, er = eval_state(s, m, sp, w)
        st["eval"] = ev
        for c in er:
            for l, rr in er[c].items():
                rows[c].setdefault(l, []).extend(rr)
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        s.eval_min = (time.time() - t0) / 60
        mark(f"{name} {sw} done: EN closed acc {ev['en_heldout']}, ppl {ev['ppl_ratio']}")
        save()
    return rows


def eval_state(s, m, sp, w):
    tok, A, F = s.tok, s.A, s.facts[sp]
    rows = {"closed": {}, "supplied": {}}
    for l in LANGS7:
        items = items_for(F, A, tok, w, l, l, "heldout", "closed")
        rows["closed"][l] = slim(score_union2(m, tok, D.add_en_cands(items, A, tok, F)))
    for l in SUP_LANGS:
        rows["supplied"][l] = slim(run_facts(m, tok, F, A, w, l, l, "heldout", "context"))
    ev = {"en_heldout": acc(rows["closed"]["en"]),
          "ppl_ratio": {l: round(ppl(m, tok, s.bsets[l]["dec_docs"])["ppl"] / s.parent_ref["dec"][w][l]["ppl"], 4)
                        for l in PPL_LANGS}}
    Fs = s.subf[sp]
    We = eval_writes(m, tok, Fs, A, w, s.t, LANGS7)                     # [F, 7, 2, H]
    ev["mech"] = mech(We)
    return ev, rows


def mech(We):
    """Cross-language cosine of the write at t* (EN vs each language, per position) and the variance split."""
    out = {"cos_en": {}, "split": {}}
    for pi, pn in enumerate(("entity", "final")):
        out["cos_en"][pn] = L.cross_cos(We[:, :, pi], LANGS7)
    flat = We.reshape(We.shape[0], We.shape[1], -1)
    ix = {l: i for i, l in enumerate(LANGS7)}
    for k, ls in (("all7", LANGS7), ("seen", ["en", "de", "ru"]), ("unseen_plus_en", ["en"] + UNSEEN)):
        out["split"][k] = L.variance_split(flat[:, [ix[l] for l in ls]])
    out["norm"] = round(float(flat.norm(dim=-1).mean()), 3)
    return out


def summarize(rows, rec):
    s = {"closed": {}, "fid_summed": {}, "fid_lennorm": {}, "supplied": {}}
    for l, rr in rows["closed"].items():
        s["closed"][l] = ci(rr)
        s["fid_summed"][l] = fid(rr)
        s["fid_lennorm"][l] = fid(rr, "is_target_ln")
    for l, rr in rows["supplied"].items():
        s["supplied"][l] = ci(rr)
    evs = [v["eval"] for v in rec["states"].values() if v.get("eval")]
    s["en_heldout"] = r1(mean([e["en_heldout"] for e in evs]))
    s["ppl_ratio_max"] = {l: max(e["ppl_ratio"][l] for e in evs) for l in PPL_LANGS}
    s["ppl_ratio_mean"] = {l: round(float(np.mean([e["ppl_ratio"][l] for e in evs])), 4) for l in PPL_LANGS}
    m = [e["mech"] for e in evs]
    s["mech"] = {"cos_en": {p: {l: round(float(np.mean([x["cos_en"][p][l] for x in m])), 3) for l in LANGS7 if l != "en"}
                            for p in ("entity", "final")},
                 "split": {k: {"shared_pct": r1(mean([x["split"][k]["shared_pct"] for x in m]))} for k in m[0]["split"]},
                 "norm": round(float(np.mean([x["norm"] for x in m])), 3)}
    return s


def freegen(s, rec, name):
    res = {}
    for sp, w in STATES:
        sw = f"{sp}{w}"
        Fc = sorted([f for f in s.facts[sp] if f["changed"]], key=lambda f: f["fact_id"])[:N_GEN]
        if name == "teacher":
            m = s.pm
        else:
            m, _ = load_state("lora", rec["states"][sw]["train"]["path"], s.model_id)
            m.eval()
        for l in GEN_LANGS:
            if name == "teacher":
                items = [it for it in D.teacher_items(Fc, s.A, s.tok, w, l, "heldout") if it["template"] == 0]
            else:
                items = [it for it in items_for(Fc, s.A, s.tok, w, l, l, "heldout", "closed") if it["template"] == 0]
            outs = greedy_batch(m, s.tok, [it["prompt"] for it in items], max_new_tokens=12)
            byf = {f["fact_id"]: f for f in Fc}
            for it, o in zip(items, outs):
                f = byf[it["fact_id"]]
                gold = {R.norm_text(x) for x in [s.A.canonical(f["pool"], it["gold"], l)] + s.A.aliases(f["pool"], it["gold"], l)}
                has_letters = any(ch.isalpha() for ch in o)
                res.setdefault(l, []).append({"fact_id": it["fact_id"], "world": w, "out": o,
                                              "em": R.norm_text(o) in gold, "script": R.in_target_script(o, l),
                                              "letters": has_letters})
        if name != "teacher":
            del m

    def share(v):
        lv = [x["script"] for x in v if x["letters"]]                 # outputs with no letters (years) have no script
        return r1(100 * np.mean(lv)) if lv else None
    return {l: {"n": len(v), "exact_match_pct": r1(100 * np.mean([x["em"] for x in v])),
                "target_script_pct": share(v), "n_with_letters": sum(x["letters"] for x in v),
                "target_script_raw_pct": r1(100 * np.mean([x["script"] for x in v])), "examples": v[:6]}
            for l, v in res.items()}


def gates_r1a(out, rows_all):
    """G1-G3 (all three need only r1-a's arms); G4 needs r1-b and is computed in the report."""
    arms = out["arms"]
    need = ("LIW", "OCD-S2", "W0")
    if not all(arms.get(k, {}).get("complete") for k in need):
        return {"verdict_g1_g3": "not evaluable (LIW, OCD-S2 or W0 incomplete)",
                "complete": {k: bool(arms.get(k, {}).get("complete")) for k in need}}
    return gates(arms, rows_all, out.get("freegen", {}))


def gates(arms, rows_all, fg):
    sL, sO, sW = arms["LIW"]["summary"], arms["OCD-S2"]["summary"], arms["W0"]["summary"]
    g1d = dci(M.macro_diff([(rows_all["LIW"]["closed"][l], rows_all["OCD-S2"]["closed"][l]) for l in UNSEEN],
                           draws=C.BOOT_DRAWS_DEV))
    g1 = {"diff": g1d, "pass": g1d["est"] >= G["g1"] and g1d["lo"] > 0}
    scr = fg.get("LIW", {})
    g2 = {"fidelity_lennorm": {l: {"value": sL["fid_lennorm"][l], "pass": sL["fid_lennorm"][l] is not None and
                                   sL["fid_lennorm"][l] >= G["g2_fid"]} for l in FID_LANGS},
          "target_script": {l: {"value": scr.get(l, {}).get("target_script_pct"),
                                "pass": scr.get(l, {}).get("target_script_pct") is not None and
                                scr[l]["target_script_pct"] >= G["g2_script"]} for l in FID_LANGS}}
    g2["pass"] = all(x["pass"] for k in ("fidelity_lennorm", "target_script") for x in g2[k].values())
    g3 = {"en_closed": {"value": sL["closed"]["en"]["est"], "pass": sL["closed"]["en"]["est"] >= G["g3_en"]},
          "supplied": {l: {"value": sL["supplied"][l]["est"], "w0": sW["supplied"][l]["est"],
                           "pass": sL["supplied"][l]["est"] >= sW["supplied"][l]["est"] - G["g3_sup"]} for l in SUP_LANGS},
          "ppl": {l: {"value": sL["ppl_ratio_max"][l], "pass": sL["ppl_ratio_max"][l] <= G["g3_ppl"]} for l in PPL_LANGS}}
    g3["pass"] = g3["en_closed"]["pass"] and all(x["pass"] for k in ("supplied", "ppl") for x in g3[k].values())
    res = {"G1": g1, "G2": g2, "G3": g3}
    go = g1["pass"] and g2["pass"] and g3["pass"]
    res["verdict_g1_g3"] = "GO (G1+G2+G3)" if go else "NO-GO"
    res["go"] = go
    return res


# ---------------------------------------------------------------- r0big
def run_r0big(a, ctx, out, save, mark):
    for mk in ("q7", "l8"):
        if mk in out.setdefault("big", {}):
            continue
        mid, rev = BIG[mk] if not a.quick else (a.model, None)
        s = setup(a, out, mark, model_id=mid, revision=rev, splits=("P1",))
        F = s.facts["P1"]
        res = {"model": mid, "revision": rev, "n_layers": s.nl}
        base = teacher_check(s.pm, s.tok, F, s.A, s.A, ["de", "ru", "fr", "zh"])
        res["A2"] = {"base": base, "pass_base": all(base[l]["acc"] >= G["a2"] for l in ("de", "ru"))}
        if not res["A2"]["pass_base"]:
            ta = L.with_instruction(s.A, {l: L.ANSWER_IN[l] for l in ("de", "ru", "fr", "zh")})
            res["A2"]["answer_in"] = teacher_check(s.pm, s.tok, F, s.A, ta, ["de", "ru", "fr", "zh"])
            better = mean([res["A2"]["answer_in"][l]["acc"] for l in ("de", "ru")]) > mean([base[l]["acc"] for l in ("de", "ru")])
            res["A2"]["teacher_instruction"] = "answer_in" if better else "base"
        else:
            res["A2"]["teacher_instruction"] = "base"
        mark(f"{mk} A2 done: DE {base['de']['acc']} RU {base['ru']['acc']} FR {base['fr']['acc']} ZH {base['zh']['acc']}")
        res["B0_ceiling"] = b0_ceiling(s.pm, s.tok, F, s.A, LANGS7)
        mark(f"{mk} B0 ceiling done: " + ", ".join(f"{l} {res['B0_ceiling'][l]['paired']['est']}" for l in LANGS7))
        out["big"][mk] = res
        save()
        del s
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
