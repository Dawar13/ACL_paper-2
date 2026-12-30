"""CTW Rung 1 controller (owner instruction v2, 30 Dec 2026, section 4): the headline table. One job per VM.

Jobs: r1_<q7|l8|q15>_base  arms FT, CTW-LoRA (or CTW-F under B3), OCD-S2, Translate-train (in that order)
      r1_<q7|l8|q15>_edit  parent/teacher references, MEMIT, CTW-closed (+ storage check), AlphaEdit, GRACE,
                           dose-response, CTW-closed ML-keys, CTW-closed c-all (in that order)
Every arm: states P1/P2 x worlds A/B, all of a state's facts written at once; evaluation of section 6 (xl/ctw_eval.py).
Settings per model (band, L, m, alpha, delta type, branch) come from runs/ctw/branch.json (scripts/xl_ctw_branch.py).
Usage (VM): python scripts/xl_ctw_r1.py --job r1_q7_edit --run runs/ctw/r1_q7_edit --max-minutes 80
Outputs: r1.json (all numbers, delta sha256), predictions.jsonl.gz, states/ (adapters), deltas/ (weight deltas)."""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from xl import config as C                                    # noqa: E402
from xl import ctw as CT                                      # noqa: E402
from xl import ctw_data as CD                                 # noqa: E402
from xl import ctw_eval as CE                                 # noqa: E402
from xl import ctw_rd as RD                                   # noqa: E402
from xl import ctw_train as CTT                               # noqa: E402
from xl import editors as E                                   # noqa: E402
from xl import rpw as R                                       # noqa: E402
from xl.data import load_facts                                # noqa: E402
from xl.modeling import answer_ids, layers, load_model, load_tokenizer, prompt_ids, train_attention   # noqa: E402
from xl.phase1b import kl_texts                               # noqa: E402

_spec = importlib.util.spec_from_file_location("xl_ctw_r0", os.path.join(HERE, "xl_ctw_r0.py"))
R0 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R0)

STATES = [("P1", "A"), ("P1", "B"), ("P2", "A"), ("P2", "B")]
SIDE_STATES = {"P1A", "P2B"}             # native facts, unrelated entities and prose (DECISIONS_LOG 30 Dec, Rung 1)
N_GEN = 50                               # changed facts per state -> 200 per language
DOSES = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
ML_PREFIX = {"de": ["Der", "Die", "Das", "Ich", "Wir"], "ru": ["Это", "Мы", "Я", "Когда", "Потому"]}
ML_PER_LANG = 10                         # 10 DE + 10 RU prefixes = 20 per entity
STEPS_FT = 150                           # the W0 recipe (Phase 1)
STEPS_TT = 300                           # Translate-train: three times the examples, about the same epochs
BASE_ARMS = ["FT", "CTW-LoRA", "OCD-S2", "TT"]
RD_ARMS = ["RD-K4", "RD-K2", "RD-K8"]                   # branch B4 (job r1_<model>_rd)
EDIT_ARMS_B4 = ["refs", "MEMIT", "AlphaEdit", "GRACE", "CTW-closed", "dose", "ML-keys", "c-all"]
EDIT_ARMS = ["refs", "MEMIT", "CTW-closed", "AlphaEdit", "GRACE", "dose", "ML-keys", "c-all"]
SEED = R0.SEED
LANGS, NON_EN = R0.LANGS, R0.NON_EN


class Run(R0.Run):
    def save(self):
        tmp = os.path.join(self.dir, "r1.json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.out, fh, indent=1, ensure_ascii=False, default=lambda o: f"<{type(o).__name__}>")
        os.replace(tmp, os.path.join(self.dir, "r1.json"))

    def dump_gen(self, tag, rows):
        for r in rows:
            self.pred.write(json.dumps({"tag": tag, **r}, ensure_ascii=False) + "\n")


def facts_of(S, split):
    return [f for f in S["P"] if f["split"] == split]


# ---------------------------------------------------------------- one state's evaluation
def eval_state(Rn, S, model, off, arm, split, world):
    """Section 6 evaluation of one (split, world) state. Returns the per-state record; rows go to predictions."""
    F = facts_of(S, split)
    sw = split + world
    rec = {}
    rows = CE.closed_union(model, S, F, world)
    Rn.dump(f"{arm}/{sw}/closed", rows)
    S["rows"].setdefault(arm, {}).setdefault("closed", []).extend(rows)
    sup = CE.supplied(model, S, F, world)
    Rn.dump(f"{arm}/{sw}/supplied", sup)
    S["rows"][arm].setdefault("supplied", []).extend(sup)
    gen = CE.freegen(model, S, F, world, S["gen_pairs"])
    S["rows"][arm].setdefault("gen", []).extend(gen)
    Rn.dump_gen(f"{arm}/{sw}/gen", gen)
    if sw in SIDE_STATES:
        rec["native"] = CE.native(model, S)
        rec["unrelated"] = CE.unrelated(model, S)
        rec["prose"] = CE.prose(model, S, off)
    en = [float(r["correct"]) for r in rows if r["q_lang"] == "en"]
    rec["en_acc"] = R0.r1(100 * float(np.mean(en))) if en else None     # one world per state: plain item accuracy
    return rec


def summarize_arm(S, arm):
    rw = S["rows"].get(arm, {})
    if not rw.get("closed"):
        return {}
    out = {"closed": R0.summ(rw["closed"]), "supplied": R0.summ(rw.get("supplied", [])),
           "gen": CE.gen_summary(rw.get("gen", []))}
    out["mean6"] = R0.mean6(out["closed"])
    out["en"] = R0.est(out["closed"], "en")
    out["fidelity_ln"] = {l: CE.fidelity([r for r in rw["closed"] if r["q_lang"] == l]) for l in CE.NON_EN}
    out["fidelity_sum"] = {l: CE.fidelity([r for r in rw["closed"] if r["q_lang"] == l], "is_target")
                           for l in CE.NON_EN}
    g = out["gen"]
    out["gen_mean6"] = R0.r1(float(np.mean([g[l]["exact_match_pct"] for l in CE.NON_EN if l in g]))) if g else None
    return out


def run_arm(Rn, S, arm, make_state, need_min, states=STATES):
    """make_state(split, world) -> context manager yielding (model, off, info). Stops cleanly at the time cap."""
    rec = Rn.out["arms"].setdefault(arm, {"states": {}})
    for split, world in states:
        sw = split + world
        if rec["states"].get(sw, {}).get("eval"):
            continue
        Rn.chk(need_min())
        t0 = time.time()
        with make_state(split, world) as (model, off, info):
            ev = eval_state(Rn, S, model, off, arm, split, world)
        rec["states"][sw] = {"info": {k: v for k, v in info.items() if isinstance(v, (str, int, float, bool, type(None)))},
                             "eval": ev, "minutes": round((time.time() - t0) / 60, 2)}
        S["state_min"][arm] = (time.time() - t0) / 60
        Rn.mark(f"{arm} {sw} done ({rec['states'][sw]['minutes']} min): EN acc {ev['en_acc']}")
    rec["summary"] = summarize_arm(S, arm)
    rec["status"] = "done"
    sm = rec["summary"]
    Rn.mark(f"{arm} complete: 6-lang closed paired {sm.get('mean6')}, EN {sm.get('en')}, gen 6-lang {sm.get('gen_mean6')}")
    return rec


def native_split(kept):
    """Native facts in R0.6's kept order -> {"dev", "test"}: 100 / 200 at the 300 cap; below it 1/3 dev, 2/3 test
    (DECISIONS_LOG 30 Dec 15:10: R0.6 filled dev to 100 first, which left Qwen-7B's test split empty)."""
    nd = 100 if len(kept) >= 300 else len(kept) // 3
    return {"dev": kept[:nd], "test": kept[nd:nd + 200]}


def arm_failed(Rn, S, arm, e):
    """Record an arm that raised (not time, not a hard stop), free its memory and go on with the next arm."""
    Rn.out["arms"].setdefault(arm, {})["status"] = f"error: {e!r}"
    Rn.out["arms"][arm]["traceback"] = traceback.format_exc()[-3000:]
    try:
        Rn.out["arms"][arm]["summary"] = summarize_arm(S, arm)
    except Exception:                                            # noqa: BLE001
        pass
    Rn.mark(f"{arm} ERROR {e!r}")
    Rn.save()
    torch.cuda.empty_cache()


def need(S, arm, default):
    return lambda: 1.0 + 1.15 * S["state_min"].get(arm, default)


# ---------------------------------------------------------------- LoRA arms (base VM)
def lora_state(Rn, S, arm, train_fn):
    """Context manager factory: train (or reuse) the adapter for the state, load it on a fresh parent, evaluate."""
    from xl.writers import load_state

    @contextlib.contextmanager
    def make(split, world):
        sw = split + world
        path = os.path.join(Rn.dir, "states", arm, sw)
        info = Rn.out["arms"].setdefault(arm, {"states": {}}).setdefault("train", {})
        if not os.path.exists(os.path.join(path, "adapter_model.safetensors")):
            lg = train_fn(split, world, path)
            if lg.get("status") == "nonfinite":
                raise R0.HardStop(f"non-finite loss in {arm} {sw} at step {lg.get('nonfinite_step')}")
            if not os.path.exists(os.path.join(path, "adapter_model.safetensors")):
                info[sw] = {k: v for k, v in lg.items() if k not in ("ckpts", "trace_full")}
                if lg.get("status") == "time_cap":
                    raise R0.TimeUp(f"{arm} {sw} training stopped at the time cap")
                raise RuntimeError(f"{arm} {sw}: no adapter saved (status {lg.get('status')})")
            lg.pop("trace_full", None)
            info[sw] = {k: v for k, v in lg.items() if k not in ("ckpts",)}
            sha = R0.sha_file(os.path.join(path, "adapter_model.safetensors"))
            Rn.out.setdefault("adapter_sha256", {})[f"{arm}_{sw}"] = sha
        m, _ = load_state("lora", path, S["mid"])
        m.eval()
        try:
            yield m, m.disable_adapter, {"adapter": path, "sha256": Rn.out.get("adapter_sha256", {}).get(f"{arm}_{sw}")}
        finally:
            del m
            torch.cuda.empty_cache()
    return make


def ft_train(Rn, S, steps, examples=None):
    """The W0 recipe (xl/writers.train_writer, LoRA r16 on all blocks, English QA CE, 150 steps); examples overrides
    xl.writers.build_examples (Translate-train)."""
    import xl.writers as W

    def fn(split, world, path):
        F = facts_of(S, split)
        orig = W.build_examples
        if examples is not None:
            W.build_examples = lambda facts, w, tok: examples(facts, w, tok, S["A"])
        try:
            with train_attention():              # the cuDNN-NaN fix, as the W0 regeneration (scripts/xl_rpw_gpu.py)
                lg = W.train_writer("lora", C.WRITERS["lora"], F, world, S["tok"], path + "_tw", C.WRITERS["lora"]["lr"],
                                    split, stop_step=S["dry_steps"] or steps, only_final=True, model_id=S["mid"],
                                    should_stop=lambda: Rn.left() < 3)
        finally:
            W.build_examples = orig
        if lg.get("status") == "nonfinite":
            return lg
        src = os.path.join(path + "_tw", f"step{lg['final_step']:05d}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        os.replace(src, path)
        return {k: lg[k] for k in ("final_step", "n_examples", "steps_per_epoch", "warmup", "status") if k in lg}
    return fn


def ctw_lora_train(Rn, S, lora_max, tag):
    def fn(split, world, path):
        F = facts_of(S, split)
        m = S["set"]["m"]
        Cm, valid = R0.concept_C(S, m)
        lg = CTT.train_concept_lora(S["mid"], S["tok"], F, world, split, m, lora_max, Cm, valid, R0.mu_at(S, m),
                                    S["rels"], S["sem"], S["kl"], path, steps=S["dry_steps"] or CTT.STEPS,
                                    should_stop=lambda: Rn.left() < 3)
        Rn.out.setdefault("train_traces", {})[f"{tag}_{split}{world}"] = lg.get("trace")
        return lg
    return fn


def ocd_train(Rn, S):
    def fn(split, world, path):
        F = facts_of(S, split)
        tl = {l: R.teacher_labels(S["m"], S["tok"], F, S["A"], world, l) for l in ("de", "ru")}
        Rn.out.setdefault("teacher_label_gold_match", {})[split + world] = {
            l: R0.r1(100 * float(np.mean([v["gold_match"] for v in tl[l].values()]))) for l in tl}
        spec = R.arm_spec("OCD", S["nb"])               # the OCD-S2 recipe = loss "ocd" in setting S2
        lg = R.train_arm("OCD", spec, "S2", F, world, split, S["tok"], S["A"], path, S["kl"], tlabels=tl,
                         model_id=S["mid"], steps=S["dry_steps"], should_stop=lambda: Rn.left() < 3)
        return lg
    return fn


def rd_train(Rn, S, K):
    """Reader Distillation (branch B4): the OCD-S2 recipe on the parent's own answers to the English-fact teacher with
    "Answer in {language}", over self-translated questions in the K languages of xl/ctw_rd.KSETS."""
    langs = RD.KSETS[K]
    if "rd_tr" not in S:
        S["rd_tr"] = RD.translations(S["m"], S["tok"], S["A"], RD.KSETS[8])
        Rn.out["rd_translations"] = {l: {r: {"kept": len(v["kept"]), "all": len(v["all"])} for r, v in d.items()}
                                     for l, d in S["rd_tr"].items()}
        Rn.dump("RD/translations", [dict(lang=l, rel=r, **x) for l, d in S["rd_tr"].items() for r, v in d.items()
                                    for x in v["all"]])
        Rn.mark("RD self-translations: " + ", ".join(
            f"{l} {sum(len(v['kept']) for v in d.values())}" for l, d in S["rd_tr"].items()))

    def fn(split, world, path):
        F = facts_of(S, split)
        ex, log = RD.build_examples(S["m"], S["tok"], F, S["A"], world, langs, S["rd_tr"],
                                    keep_unfinished=S["dry_steps"] is not None)   # dry runs: random model never stops
        if not ex:
            raise ValueError(f"RD-K{K} {split}{world}: no training examples ({log['dropped']})")
        Rn.out.setdefault("rd_data", {})[f"K{K}_{split}{world}"] = {k: v for k, v in log.items() if k != "samples"}
        Rn.out.setdefault("rd_samples", {})[f"K{K}_{split}{world}"] = log["samples"]
        lg = R.train_arm(f"RD-K{K}", RD.spec_for(S["nb"]), "S2", F, world, split, S["tok"], S["A"], path, S["kl"],
                         model_id=S["mid"], steps=S["dry_steps"], should_stop=lambda: Rn.left() < 3, examples=(ex, log))
        return lg
    return fn


def run_base(Rn, S):
    arms = S["base_arms"]
    for arm in arms:
        try:
            if arm == "FT":
                run_arm(Rn, S, arm, lora_state(Rn, S, arm, ft_train(Rn, S, STEPS_FT)), need(S, arm, 6))
            elif arm == "CTW-LoRA":
                run_arm(Rn, S, arm, lora_state(Rn, S, arm, ctw_lora_train(Rn, S, S["set"]["L"], arm)), need(S, arm, 7))
            elif arm == "CTW-F":
                run_arm(Rn, S, arm, lora_state(Rn, S, arm, ctw_lora_train(Rn, S, S["set"]["m"], arm)), need(S, arm, 7))
            elif arm == "OCD-S2":
                run_arm(Rn, S, arm, lora_state(Rn, S, arm, ocd_train(Rn, S)), need(S, arm, 9))
            elif arm.startswith("RD-K"):
                run_arm(Rn, S, arm, lora_state(Rn, S, arm, rd_train(Rn, S, int(arm[4:]))), need(S, arm, 10))
            elif arm == "TT":
                run_arm(Rn, S, arm, lora_state(Rn, S, arm, ft_train(Rn, S, STEPS_TT, CTT.translate_examples)),
                        need(S, arm, 8))
        except R0.TimeUp as e:
            Rn.out["arms"].setdefault(arm, {})["status"] = f"stopped: time ({e})"
            Rn.out["arms"][arm]["summary"] = summarize_arm(S, arm)
            Rn.mark(f"{arm} stopped: time")
            break
        except R0.HardStop:
            raise
        except Exception as e:                                   # noqa: BLE001 (one arm's bug must not end the VM)
            arm_failed(Rn, S, arm, e)


# ---------------------------------------------------------------- editor arms (edit VM)
def key_specs(S, F, unit="record"):
    """MEMIT KeySpecs per entity: every English train phrasing of the entity's facts, each with the 6 context
    templates' prefixes (bare = group 0, generated = group 1); zp = the bare prompt of the first fact's first phrasing."""
    tok, A = S["tok"], S["A"]
    instr = A.instruction("en")
    by = {}
    for f in sorted(F, key=lambda f: f["fact_id"]):
        by.setdefault(f["entity"], []).append(f)
    keys, specs = sorted(by), []
    for e in keys:
        P, pos, grp = [], [], []
        for f in by[e]:
            for q in f["questions_en"][:6]:
                for gi, pre in enumerate(S["prefixes"]):
                    p = prompt_ids(tok, pre + q, instr, "train")
                    P.append(p); pos.append(CD.entity_last_token(tok, p, q, instr, "train", e, None, pre))
                    grp.append(0 if gi == 0 else 1)
        specs.append(E.KeySpec(prompts=P, pos=pos, group=grp, zp=0))
    return keys, specs


def target_zs(Rn, S, F, world, kind, tag):
    """z = h_L + delta at the entity's last token of each entity's bare request prompt (MEMIT compute_z target)."""
    L = S["set"]["L"]
    keys, specs = key_specs(S, F)
    dl = R0.opt_deltas(Rn, S, F, kind, L, S["set"]["m"] if kind == "concept" else None, "record", tag) \
        if kind in ("concept", "word") else None
    if dl is None:                                            # B2 delta types (ctx / rel), alpha from R0.3
        fn = R0.delta_ctx if kind == "ctx" else R0.delta_rel
        dl = {k: v * S["set"]["alpha"] for k, v in fn(Rn, S, F, [L], "record", tag)[L].items()}
    zp = [sp.prompts[sp.zp] for sp in specs]
    zpos = [[sp.pos[sp.zp]] for sp in specs]
    h = CT.capture(S["m"], zp, S["pad"], zpos, [L])[:, 0, 0]
    d = torch.stack([dl[(k, world)] for k in keys])
    return keys, specs, (h + d.to(h.dtype)), d


WIKI = os.path.join("runs", "ctw", "wiki100k.jsonl")


def wiki_texts(Rn, n):
    """The materialised MEMIT Wikipedia sample (scripts/xl_ctw_wiki_sample.py, started by the chain during setup);
    waits for it, within the time cap. Falls back to streaming in-process if no background job exists."""
    if not os.path.exists(WIKI + ".done") and not os.path.exists(WIKI + ".tmp"):
        Rn.mark("Wikipedia sample: no background file, streaming in-process")
        return None
    t0 = time.time()
    while not os.path.exists(WIKI + ".done"):
        Rn.chk(20)
        time.sleep(10)
    Rn.out["wiki_sample"] = {**json.load(open(WIKI + ".done")), "waited_min": R0.r1((time.time() - t0) / 60, 2)}

    def it():
        with open(WIKI, encoding="utf-8") as fh:
            for k, line in enumerate(fh):
                if k >= n:
                    return
                yield json.loads(line)
    return it()


COV_MAXLEN_CAP = 4096


def cov_maxlen(model) -> int:
    """Document truncation for the MEMIT covariance: EasyEdit's rule (E.stats_maxlen) capped at 4096 tokens, the
    value EasyEdit itself uses for Qwen and Mistral. Without the cap Llama-3.1 keeps documents up to 131,072 tokens,
    and one long Wikipedia document forms its own batch: r1-l8-edit ran out of GPU memory (136 GB) in the
    covariance pass (DECISIONS_LOG 30 Dec 17:50). Qwen (already 4096) is unchanged."""
    return min(E.stats_maxlen(E.base_lm(model).config), COV_MAXLEN_CAP)


def covs(Rn, S, layers_):
    """MEMIT second moments, computed once per model for the union of every band this job uses (S["cov_layers"]),
    so a later arm on another band never finds its layers missing."""
    if "cov" in S and not set(layers_) <= set(S["cov"]):
        raise KeyError(f"covariance missing for layers {sorted(set(layers_) - set(S['cov']))}")
    layers_ = sorted(set(layers_) | set(S.get("cov_layers", ())))
    if "cov" not in S:
        path = os.path.join(Rn.dir, "cov", f"{Rn.a.job.split('_')[1]}.pt")
        if os.path.exists(path):
            S["cov"] = E.load_stats(path)
        else:
            t0 = time.time()
            info = {}
            S["cov"] = E.layer_stats(S["m"], S["tok"], sorted(set(layers_)), n_samples=S["cov_n"], info=info,
                                     log=lambda *x: None, texts=wiki_texts(Rn, S["cov_n"]),
                                     maxlen=cov_maxlen(S["m"]))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            E.save_stats(S["cov"], path, info)
            Rn.out["cov"] = {"layers": sorted(S["cov"]), "minutes": R0.r1((time.time() - t0) / 60, 2), **info,
                             "sha256": {str(k): R0.sha_t(v) for k, v in S["cov"].items()}}
            Rn.mark(f"MEMIT covariance: {len(S['cov'])} layers, {Rn.out['cov']['minutes']} min")
    return S["cov"]


def editor_state(Rn, S, arm, kind, band, alpha_edit=False, ml_keys=False):
    hp = S["hp_alpha"] if alpha_edit else S["hp"]

    @contextlib.contextmanager
    def make(split, world):
        sw = split + world
        F = facts_of(S, split)
        keys, specs, zs, d = target_zs(Rn, S, F, world, kind, f"{arm}_{sw}")
        if ml_keys:
            specs = [E.KeySpec(prompts=sp.prompts + S["ml_prefix"][k], pos=sp.pos + S["ml_pos"][k],
                               group=sp.group + [1] * len(S["ml_prefix"][k]), zp=sp.zp) for sp, k in zip(specs, keys)]
        C = covs(Rn, S, band)
        al = None
        if alpha_edit:
            proj = S.setdefault("alpha_proj", {})                # S["P"] is the fact list: never reuse that key
            for l in band:
                if l not in proj:
                    proj[l] = E.alphaedit_projection(C[l].to(S["device"]), float(hp["nullspace_threshold"]), "eigh").cpu()
            al = dict(P={l: proj[l] for l in band}, L2=float(hp["L2"]))
        deltas = E.memit_deltas(S["m"], specs, zs, band, {l: C[l] for l in band}, float(hp["mom2_update_weight"]),
                                S["pad"], alpha=al, log=lambda *x: None, factored=True)
        sha = hashlib.sha256(b"".join(R0.sha_t(a).encode() + R0.sha_t(b).encode() for _, (a, b) in sorted(deltas.items()))
                             ).hexdigest()
        Rn.out.setdefault("delta_sha256", {})[f"{arm}_{sw}"] = sha
        dose = E.Dose(S["m"], deltas).set(1.0)
        # storage check (dev only, done once per arm): stored change vs delta at the entity, block L
        try:
            yield S["m"], (lambda: _dose_off(dose)), {"delta_sha256": sha, "dose": dose, "d": d, "specs": specs,
                                                      "keys": keys, "band": band, "zs": zs}
        finally:
            dose.restore()
    return make


@contextlib.contextmanager
def _dose_off(dose):
    s = dose.s
    dose.set(0.0)
    try:
        yield
    finally:
        dose.set(s)


@contextlib.contextmanager
def _grace_off(g):
    g.detach()
    try:
        yield
    finally:
        g.attach()


def grace_state(Rn, S):
    @contextlib.contextmanager
    def make(split, world):
        F = facts_of(S, split)
        tok, A = S["tok"], S["A"]
        instr = A.instruction("en")
        ps, ts = [], []
        for f in sorted(F, key=lambda f: f["fact_id"]):
            q = f["questions_en"][0]
            ps.append(prompt_ids(tok, q, instr, "train"))
            ts.append(answer_ids(tok, A.canonical(f["pool"], f["answer_" + world], "en")))
        g = E.Grace(S["m"], S["hp_grace"], tok)
        t0 = time.time()
        g.edit(ps, ts, log=lambda *x: None)
        Rn.out.setdefault("grace_edit_min", {})[split + world] = R0.r1((time.time() - t0) / 60, 2)
        g.attach()
        try:
            yield S["m"], (lambda: _grace_off(g)), {"n_edits": len(ps)}
        finally:
            g.detach()
    return make


def storage_check(Rn, S, arm, kind, band):
    """CTW-closed on dev vs the R0.3 oracle with the same delta (6-language mean, held-out template 0, both worlds)."""
    dev = S["dev_facts"]
    rows_o, rows_s = [], []
    for w in "AB":
        Rn.chk(4)
        keys, specs, zs, d = target_zs(Rn, S, dev, w, kind, f"storage_{w}")
        dl = {(k, w): d[i].cpu() for i, k in enumerate(keys)}
        rows_o += [r for r in R0.eval_delta(S, dev, band[-1], dl, "record", [0], worlds=w)]
        C = covs(Rn, S, band)
        deltas = E.memit_deltas(S["m"], specs, zs, band, {l: C[l] for l in band}, float(S["hp"]["mom2_update_weight"]),
                                S["pad"], log=lambda *x: None, factored=True)
        dose = E.Dose(S["m"], deltas).set(1.0)
        try:
            its = R0.items_all(S, dev, "closed", [0], worlds=w)
            rows_s += R0.run_score(S, its)
            hs = CT.capture(S["m"], [sp.prompts[sp.zp] for sp in specs], S["pad"], [[sp.pos[sp.zp]] for sp in specs],
                            [band[-1]])[:, 0, 0]
        finally:
            dose.restore()
        h0 = CT.capture(S["m"], [sp.prompts[sp.zp] for sp in specs], S["pad"], [[sp.pos[sp.zp]] for sp in specs],
                        [band[-1]])[:, 0, 0]
        cos = F.cosine_similarity((hs - h0).float(), d.cpu().float(), dim=-1)
        Rn.out.setdefault("storage_cos", {})[w] = R0.r1(float(cos.mean()), 3)
    so, ss = R0.summ(rows_o), R0.summ(rows_s)
    gap = None if R0.mean6(so) is None or R0.mean6(ss) is None else R0.r1(R0.mean6(so) - R0.mean6(ss))
    res = {"oracle_mean6": R0.mean6(so), "stored_mean6": R0.mean6(ss), "gap": gap, "cos": Rn.out.get("storage_cos")}
    return res


def run_edit(Rn, S):
    st = S["set"]
    plan = S["edit_arms"]
    for arm in plan:
        try:
            if arm == "MEMIT":
                run_arm(Rn, S, arm, editor_state(Rn, S, arm, "word", st["band"]), need(S, arm, 8))
                if st["band"] != S["band1"]:
                    run_arm(Rn, S, "MEMIT-std", editor_state(Rn, S, "MEMIT-std", "word", S["band1"]), need(S, arm, 8))
            elif arm == "CTW-closed":
                if "storage" not in Rn.out:
                    Rn.out["storage"] = storage_check(Rn, S, arm, st["kind"], st["band"])
                    Rn.mark(f"storage check: {Rn.out['storage']}")
                run_arm(Rn, S, arm, editor_state(Rn, S, arm, st["kind"], st["band"]), need(S, arm, 8))
            elif arm == "AlphaEdit":
                run_arm(Rn, S, arm, editor_state(Rn, S, arm, "word", S["band_alpha"], alpha_edit=True), need(S, arm, 8))
            elif arm == "GRACE":
                run_arm(Rn, S, arm, grace_state(Rn, S), need(S, arm, 8))
            elif arm == "dose":
                run_dose(Rn, S)
            elif arm == "CTW-ML":
                run_arm(Rn, S, arm, editor_state(Rn, S, arm, st["kind"], st["band"], ml_keys=True), need(S, arm, 8),
                        states=(("P1", "A"), ("P1", "B")))
            elif arm == "CTW-call":
                S["c_saved"] = S["c"]
                S["c"] = S["c_all"]
                try:
                    run_arm(Rn, S, arm, editor_state(Rn, S, arm, "concept", st["band"]), need(S, arm, 8),
                            states=(("P1", "A"), ("P1", "B")))
                finally:
                    S["c"] = S.pop("c_saved")
        except R0.TimeUp as e:
            Rn.out["arms"].setdefault(arm, {})["status"] = f"stopped: time ({e})"
            Rn.out["arms"][arm]["summary"] = summarize_arm(S, arm)
            Rn.mark(f"{arm} stopped: time")
            break
        except R0.HardStop:
            raise
        except Exception as e:                                   # noqa: BLE001 (one arm's bug must not end the VM)
            arm_failed(Rn, S, arm, e)


DOSES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)


def run_dose(Rn, S):
    st = S["set"]
    out = Rn.out.setdefault("dose", {})
    FP1 = facts_of(S, "P1")
    S["dose_pairs"] = {p for p in CE.gen_pairs(FP1, 200, "dose") if p[1] == "A"}
    for arm, kind in (("MEMIT", "word"), ("CTW-closed", st["kind"])):
        Rn.chk(6)
        with editor_state(Rn, S, f"dose_{arm}", kind, st["band"])("P1", "A") as (m, off, info):
            dose = info["dose"]
            rec = {}
            for s in DOSES:
                Rn.chk(2)
                dose.set(s)
                rows = []
                rows = CE.closed_union(m, S, FP1, "A")
                gen = CE.freegen(m, S, FP1, "A", S["dose_pairs"])
                g = CE.gen_summary(gen)
                sm = R0.summ(rows)
                rec[str(s)] = {"acc": {l: R0.est(sm, l, "acc") for l in LANGS},
                               "gen_em": {l: g.get(l, {}).get("exact_match_pct") for l in LANGS}}
                acc6 = [rec[str(s)]["acc"][l] for l in NON_EN]
                rec[str(s)]["spread_en_minus_mean6"] = None if None in acc6 or rec[str(s)]["acc"]["en"] is None else \
                    R0.r1(rec[str(s)]["acc"]["en"] - float(np.mean(acc6)))
            out[arm] = rec
            Rn.mark(f"dose {arm}: " + ", ".join(f"s{s} EN {v['acc']['en']} spread {v['spread_en_minus_mean6']}"
                                                for s, v in rec.items()))


# ---------------------------------------------------------------- references and ML-keys prefixes
def run_refs(Rn, S):
    """Arm 12: the parent (floor) with the same evaluation; the teacher ceiling is Step 0 of Rung 0 (same items)."""
    @contextlib.contextmanager
    def make(split, world):
        yield S["m"], contextlib.nullcontext, {}
    run_arm(Rn, S, "parent", make, need(S, "parent", 5))


@torch.no_grad()
def ml_prefixes(Rn, S, keys):
    """ML-keys: per entity 20 parent-generated random prefixes (10 DE, 10 RU; 10 tokens, top-k 5, seeded), not
    fact-related, each followed by the entity's first English train phrasing (MEMIT key position = entity last token)."""
    tok, m, A = S["tok"], S["m"], S["A"]
    instr = A.instruction("en")
    dev = S["device"]
    g = torch.Generator().manual_seed(SEED + 7)
    pool = []
    for l, seeds in ML_PREFIX.items():
        for k in range(ML_PER_LANG * 4):
            w = seeds[k % len(seeds)]
            ids = tok(w)["input_ids"]
            n0 = len(ids) - len(tok(w, add_special_tokens=False)["input_ids"])
            while len(ids) - n0 < 10:
                lg = m(input_ids=torch.tensor([ids], device=dev)).logits[0, -1].float().cpu()
                top = torch.topk(torch.softmax(lg, -1), 5)
                ids.append(int(top.indices[torch.multinomial(top.values / top.values.sum(), 1, generator=g)]))
            pool.append((l, tok.decode(ids[n0:], skip_special_tokens=True).replace("{", " ").replace("}", " ") + ". "))
    by_l = {l: [p for ll, p in pool if ll == l] for l in ML_PREFIX}
    first_q = {}
    for f in sorted(S["P"], key=lambda f: f["fact_id"]):
        first_q.setdefault(f["entity"], f["questions_en"][0])
    S["ml_prefix"], S["ml_pos"] = {}, {}
    for e in keys:
        rng = random.Random(f"{SEED}:ml:{e}")
        pres = [p for l in ML_PREFIX for p in rng.sample(by_l[l], ML_PER_LANG)]
        q = first_q[e]
        ps = [prompt_ids(tok, pre + q, instr, "train") for pre in pres]
        S["ml_prefix"][e] = ps
        S["ml_pos"][e] = [CD.entity_last_token(tok, p, q, instr, "train", e, None, pre) for p, pre in zip(ps, pres)]
    Rn.out["ml_prefix_examples"] = [p for _, p in pool[:4]] + [p for _, p in pool[-4:]]


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--run", default="")
    ap.add_argument("--data", default="data")
    ap.add_argument("--data-b6", default="data_b6")
    ap.add_argument("--data-ctw", default="data_ctw")
    ap.add_argument("--branch", default="runs/ctw/branch.json")
    ap.add_argument("--r0", default="", help="r0.json of this model (native-fact split, MEMIT prefixes)")
    ap.add_argument("--max-minutes", type=float, default=80.0)
    ap.add_argument("--arms", default="")
    ap.add_argument("--quick", type=int, default=0)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--cov-n", type=int, default=100_000)
    a = ap.parse_args()
    model, role = a.job.split("_")[1], a.job.split("_")[2]
    a.model = model
    a.run = a.run or os.path.join("runs", "ctw", a.job)
    a.r0 = a.r0 or os.path.join("runs", "ctw", f"r0_{model}.json")
    os.makedirs(a.run, exist_ok=True)
    Rn = Run(a)
    Rn.out.setdefault("arms", {})
    status = "DONE"
    try:
        torch.manual_seed(SEED)
        br = json.load(open(a.branch, encoding="utf-8"))
        st = dict(br["settings"][model])
        st["band_name"], st["band"] = st["band"], list(st["layers"])   # band = layer list from here on
        r0 = json.load(open(a.r0, encoding="utf-8"))
        mid = a.model_path or R0.MODELS[model][0]
        rev = None if a.model_path else R0.MODELS[model][1]
        tok = load_tokenizer(mid, revision=rev)
        m = load_model(mid, revision=rev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        A, errs = CD.load_assets(a.data, a.data_b6)
        fp = os.path.join(a.data, "facts_v2.jsonl")
        P = load_facts(fp, "P1") + load_facts(fp, "P2")
        dev = CD.load_dev(a.data_ctw)
        Dsplit = load_facts(fp, "D")
        if a.quick:
            keep = lambda fs: [f for f in fs if f["entity"] in sorted({x["entity"] for x in fs})[:a.quick]]
            P = keep([f for f in P if f["split"] == "P1"]) + keep([f for f in P if f["split"] == "P2"])
            dev, Dsplit = keep(dev), keep(Dsplit)
        hp = E.HP[model]
        cands, pools = CD.load_mlama(a.data_ctw, R0.MLAMA_VARIANT)
        byu = {c["uuid"]: c for c in cands}
        r06 = r0["steps"].get("r06", {})
        S = {"dry_steps": 2 if a.quick else None,                 # laptop dry runs only; never set on a VM
             "m": m, "tok": tok, "A": A, "pad": tok.pad_token_id, "nb": len(layers(m)), "P": P, "dev": dev,
             "dev_facts": dev, "D": Dsplit, "mid": mid, "data_ctw": a.data_ctw, "cache": {}, "ref": {},
             "device": next(m.parameters()).device, "rows": {}, "state_min": {}, "cov_n": a.cov_n,
             "hp": hp["memit"], "hp_alpha": hp["alphaedit"], "hp_grace": hp["grace"],
             "band1": list(hp["memit"]["layers"]), "band_alpha": list(hp["alphaedit"]["layers"]),
             "set": st, "kl": kl_texts(a.data), "flores": CD.load_flores(a.data_ctw, "devtest200"),
             "native": dict(native_split([byu[u] for u in r06.get("dev_uuids", []) + r06.get("test_uuids", [])
                                          if u in byu]), pools=pools)}
        S["teacher_prompt"] = lambda f, l, w: R0.build(S, [f], l, "teacher", w, [0])[0]["prompt"]
        S["cov_layers"] = sorted(set(S["band1"]) | set(S["band_alpha"]) | set(st["band"]))
        S["gen_pairs"] = set(CE.gen_pairs(P, 4 * N_GEN))
        S["prefixes"] = r0["steps"].get("r03", {}).get("prefixes") or R0.memit_prefixes(S)
        R0.concept_setup(S)
        S["D_parent"] = CE.unrelated_preds(m, S)
        Rn.out.update({"model": mid, "revision": rev, "settings": st, "branch": br.get("branch"), "asset_errors": errs[:20],
                       "memit_hp": hp, "n_native_test": len(S["native"]["test"]), "prefixes": S["prefixes"]})
        Rn.mark(f"setup: {mid}, branch {br.get('branch')}, settings {st}")
        if role in ("base", "rd"):
            S["base_arms"] = [x for x in (a.arms.split(",") if a.arms else (BASE_ARMS if role == "base" else RD_ARMS)) if x]
            if br.get("branch") == "B3":
                S["base_arms"] = ["CTW-F" if x == "CTW-LoRA" else x for x in S["base_arms"]]
            run_base(Rn, S)
        else:
            dflt = EDIT_ARMS_B4 if br.get("branch") == "B4" else EDIT_ARMS     # DECISIONS_LOG 30 Dec 14:58
            arms = [x for x in (a.arms.split(",") if a.arms else dflt) if x]
            if "refs" in arms:
                run_refs(Rn, S)
            if "ML-keys" in arms:
                ml_prefixes(Rn, S, sorted({f["entity"] for f in P if f["split"] == "P1"}))
            S["edit_arms"] = [{"ML-keys": "CTW-ML", "c-all": "CTW-call"}.get(x, x) for x in arms if x != "refs"]
            if st.get("kind") not in ("concept",):
                S["edit_arms"] = [x for x in S["edit_arms"] if x != "CTW-call"]
            run_edit(Rn, S)
    except R0.HardStop as e:
        status = f"HARD_STOP: {e}"
    except R0.TimeUp as e:
        status = f"DONE_TIME_CAP ({e})"
    except Exception as e:                                       # noqa: BLE001
        Rn.out["fatal"] = traceback.format_exc()[-4000:]
        status = f"ERROR: {e!r}"
    Rn.out["status"] = status
    Rn.out["minutes"] = round((time.time() - Rn.t0) / 60, 2)
    Rn.save()
    Rn.pred.close()
    with open(os.path.join(a.run, "status.txt"), "w") as fh:
        fh.write(status + "\n")
    print("STATUS", status, flush=True)


if __name__ == "__main__":
    main()
