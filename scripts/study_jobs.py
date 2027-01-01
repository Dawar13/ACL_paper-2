"""Study v4.2 per-VM job lists for scripts/study_vm.py: plan(vm, Rn, tiny) -> [Step] (instruction §11 order).

VMs: q7-core, q7-abl, l8-core, l8-abl, c-edit, breadth (the NLLB asset job is scripts/study_assets_vm.py, VM `assets`).
Every step function is fn(Rn, S) -> JSON-able dict; rows go to S["dump"] (pred/<model>_<name>.jsonl.gz); arrays of a
model go to <run>/<model>/ (G/, mech/) so that the models of one VM never collide.

Deviations from the instruction (recorded here; see the integrator report):
- Part G (G1-G5) and the LAPE sets of every model run on the separate VM "geo" (scripts/study_geo_vm.py); no VM here
  runs Part G. Their outputs reach the VMs as runs/study/in/G_<model>/G/ (summary.json with the bridge peak layer,
  lape_sets.json, g1/g2/g3/g5 arrays) - this replaces the instruction's "push the LAPE sets to study-v4" (VMs cannot
  push to GitHub). The large tensors are not shipped (copy cap), so step <model>:G-in recomputes here, right before
  their first use, the G4 LDA directions (M6 language-subspace energy; "G4 is recomputed wherever M6 needs it") and the
  G5e centroids (M4). Fallback when runs/study/in/G_<model> is missing: the LAPE sets (and the bridge peak, via G1)
  are computed here with the same code (logged as such).
- Adapters are not copied: a 7B LoRA state is ~161 MB (> the 50 MB copy limit), so keep/ stays empty; every state's
  sha256 is in study.json (Rn.out["sha256"]) and big/ stays on the VM.
- The T9 rule needs T1's EN accuracy, which is trained on the other VM of the model: the abl VMs use
  runs/study/t1_en_<model>.json when shipped, else the recorded Phase 1 supplied-fact paired EN 0.958 (logged).
- The M2 configuration (Find layer, Lu Say vector/block/scale) is chosen on T1 (ru dev) where T1 is on the VM; on the
  abl VMs on their first mechanism arm (T4), logged in Rn.out["m2cfg"].
- Mechanism analyses use the P1-A state (M10: P1-A and P1-B checkpoints); M5's attention knockout is part of
  mech.m5_tracing, so the whole M5 step carries cut rank 4.
- Full battery extras (F2, F5-F10 in EN + main) run on the P1 states of the Full arms; P2 states get Core.
- c-edit: editors via xl.editors (EasyEdit compute_z re-implemented here, batched over requests; MEMIT update batches
  of 100, 25 on OOM; AlphaEdit without the cross-batch key cache). Self-translate runs on the MEMIT C2 state of each
  model. C2 training arms: FT-EN and translate-train (T1 recipe on EN, resp. EN+DE+RU BMIKE prompts, 300 steps);
  OCD-S2, RD-K4 and Chua have no zsRE adapter (they need relation templates) -> "not run: no C2 adapter".
  C3 (CLKTX) is "not run: data unavailable" (DECISIONS_LOG 31 Dec).
- Mistral-7B replaces Gemma (DECISIONS_LOG 31 Dec)."""
from __future__ import annotations

import contextlib
import gc
import json
import math
import os
import random
import shutil
import time
from collections import defaultdict
from typing import Dict, List, Optional, Sequence

import torch

from study_vm import Step, sha_dir   # noqa: E402  (study_vm is the controller; it imports this module in main())
from xl.study import battery as B
from xl.study import bench as BE
from xl.study import langs as LG
from xl.study import metrics as MT
from xl.study import train as T
from xl.study.common import HardStop, TimeUp, check_time

TINY = False
OFF_LIST = 9   # cut rank for items on neither §11 list (not never-cut, not ranked): cut only after ranks 1-8
SEED = 270129
N_MECH = 100                     # changed P1 facts per mechanism analysis (template 0)
T1_EN_FALLBACK = 0.958           # Phase 1 supplied-fact paired EN (DECISIONS_LOG), T9 rule reference fallback
WIKI = os.path.join("runs", "study", "wiki20k.jsonl")
EDIT_CAP_MIN = 40.0              # §8: per model per editor
LANG_NAME = {"en": "English", "de": "German", "tr": "Turkish", "ru": "Russian", "hi": "Hindi", "zh": "Chinese",
             "fr": "French", "es": "Spanish", "ur": "Urdu", "as": "Assamese", "zh-Hant": "Traditional Chinese"}
TR_Q = "Translate the following question into {lang}. Output only the translation.\n\n{text}"
TR_A = "Translate the following text into {lang}. Output only the translation.\n\n{text}"
NATURAL = {"T1": ("ur", "zh-Hant"), "T5": ("ur",), "T4": ("zh-Hant",)}
FULL_ARMS = {"T1", "T3", "T4", "T5", "T6", "T7", "T12a", "T12b"}
CKPT_ARMS = ("T1", "T3", "T7")

_CACHE: Dict = {"rowsA": {}, "parent": {}, "cmaps": {}, "m2cfg": {}, "c2pre": {}, "editors": {}, "native": {}}


# ---------------------------------------------------------------------------------------------- small helpers
def _js(x):
    """JSON-able copy: numpy/tensor scalars -> float, small arrays -> lists, NaN -> None, tuple keys -> str."""
    try:
        import numpy as np
    except Exception:  # pragma: no cover
        np = None
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else str(k)): _js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_js(v) for v in x]
    if isinstance(x, torch.Tensor):
        return _js(x.tolist()) if x.numel() <= 64 else f"<tensor {tuple(x.shape)}>"
    if np is not None and isinstance(x, np.ndarray):
        return _js(x.tolist()) if x.size <= 64 else f"<array {x.shape}>"
    if np is not None and isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if x is None or isinstance(x, (bool, int, float, str)):
        return x
    return f"<{type(x).__name__}>"


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main_langs() -> List[str]:
    return ["ru", "tr"] if TINY else list(LG.MAIN)


def test_langs() -> List[str]:
    return ["ru", "tr"] if TINY else list(LG.TEST)


def core_langs() -> List[str]:
    return ["en"] + test_langs()


def full_langs() -> List[str]:
    return ["en"] + main_langs()


def _nm() -> int:
    return 2 if TINY else N_MECH


def _state_dir(Rn, key, tag, split, world):
    return os.path.join(Rn.dir, "big", key, tag, f"{split}{world}")


def _reg(Rn, key, tag, st, **kv):
    d = Rn.out.setdefault("states", {}).setdefault(key, {}).setdefault(tag, {}).setdefault(st, {})
    d.update(_js(kv))
    return d


def _get(Rn, key, tag, st) -> Dict:
    return Rn.out.get("states", {}).get(key, {}).get(tag, {}).get(st, {})


def _path(Rn, key, tag, st) -> str:
    p = _get(Rn, key, tag, st).get("path")
    if not p or not os.path.exists(p):
        raise FileNotFoundError(f"{key}/{tag}/{st}: no trained state on this VM ({_get(Rn, key, tag, st).get('status')})")
    return p


def _rm(Rn, path, label):
    """Record the sha256 of a big artifact, then delete it (disk < 140 GB)."""
    if path and os.path.exists(path):
        Rn.out["sha256"][label] = sha_dir(path) if os.path.isdir(path) else None
        shutil.rmtree(path, ignore_errors=True) if os.path.isdir(path) else os.remove(path)
        Rn.mark(f"deleted {label} ({path}) after its last use")


def _disk(Rn):
    try:
        u = shutil.disk_usage(Rn.dir)
        return round(u.free / 2 ** 30, 1)
    except Exception:
        return None


def _prep(Rn, S):
    """Per-model output folder, the committed Chua corpus, and the tiny-mode shrinking (dry runs)."""
    if S.get("_jobs_ready"):
        return S
    S["out"] = os.path.join(Rn.dir, S["key"])
    os.makedirs(S["out"], exist_ok=True)
    S["chua_corpus"] = os.path.join("data_study", "chua", "chua_mixed.jsonl")
    S["chua_corpus_en"] = os.path.join("data_study", "chua", "chua_en.jsonl")
    if TINY:
        S["dry_steps"] = 2
        S["chua_steps"] = 2
        anch = set((getattr(S["A"], "anchors", None) or {}).get("anchored", []))
        fx = {}
        for k, F in S["facts"].items():
            ch = [f for f in F if f.get("changed", True)] or list(F)
            pick = []
            for rel in dict.fromkeys(f["relation"] for f in ch):   # two facts of one relation (Lu's 5-shot groups);
                a = [f for f in ch if f["relation"] == rel and f["entity"] in anch][:1]   # P1: one anchored entity
                u = [f for f in ch if f["relation"] == rel and f["entity"] not in anch][:1]
                r2 = [f for f in ch if f["relation"] == rel][:2]
                pick = (a + u) if (k == "P1" and a and u) else (r2 if k != "P1" and len(r2) == 2 else pick)
                if len(pick) == 2:
                    break
            fx[k] = pick or ch[:2]
        S["facts"] = fx
        S["flores"] = {sp: {k: list(v)[:5] for k, v in d.items()} for sp, d in (S.get("flores") or {}).items()}
        nc = list(S.get("native_cands") or [])
        r0 = nc[0]["relation"] if nc else None                   # one relation (Lu's ICL demos need 2+ per relation)
        S["native_cands"] = ([c for c in nc if c["relation"] == r0] or nc)[:6]
        S["kl"] = {l: list(v)[:3] for l, v in T._kl(S).items()}
        for k in ("chua_corpus", "chua_corpus_en"):
            with open(S[k], encoding="utf-8") as fh:
                S[k] = [json.loads(next(fh))["text"][:400] for _ in range(3)]
    S["_jobs_ready"] = True
    return S


@contextlib.contextmanager
def _use(S, path, kind=None):
    """S["m"] = the trained state at path (train.load_arm) for the block; the parent is restored afterwards."""
    if path is None:
        yield S["m"]
        return
    m = T.load_arm(S, path, kind)
    old = S["m"]
    S["m"] = m
    try:
        yield m
    finally:
        S["m"] = old
        del m
        _free()


def _instr(S, lang):
    try:
        return S["A"].instruction(lang)
    except Exception:
        return T.EN_INSTRUCTION


# ---------------------------------------------------------------------------------------------- summaries
def _cell(rows, kind="paired"):
    if not rows:
        return None
    try:
        em = MT.table(rows, kind=kind)
        b = MT.boot_mean(em)
        out = {"acc": b.get("est"), "lo": b.get("lo"), "hi": b.get("hi"), "n_clusters": len(em)}
        try:
            out["chance"] = MT.chance(rows, kind=kind)
        except Exception:
            pass
        return out
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:160]}


def _summary(rows, langs, kind="paired", fmts=("F3", "F4", "F1")) -> Dict:
    out = {}
    for f in fmts:
        for l in langs:
            c = _cell([r for r in rows if r.get("fmt") == f and r.get("q_lang") == l], kind)
            if c is not None:
                out[f"{f}/{l}"] = c
    return out


def _shares(rows, langs) -> Dict:
    out = {}
    for l in langs:
        if l == "en":
            continue
        try:
            out[l] = MT.effect_shares(rows, l, fmt="F3")
        except Exception as e:  # noqa: BLE001
            out[l] = {"error": repr(e)[:160]}
    return out


def _lpi(rows, parent=None) -> Dict:
    out = {}
    f3 = [r for r in rows if r.get("fmt") == "F3"]
    try:
        out["lpi"] = MT.lpi(f3)
    except Exception as e:  # noqa: BLE001
        out["lpi"] = {"error": repr(e)[:160]}
    if parent:
        try:
            out["delta_lpi"] = MT.delta_lpi(f3, [r for r in parent if r.get("fmt") == "F3"])
        except Exception as e:  # noqa: BLE001
            out["delta_lpi"] = {"error": repr(e)[:160]}
    return out


def _en_acc(rows) -> Optional[float]:
    rr = [r for r in rows if r.get("fmt") == "F3" and r.get("q_lang") == "en"]
    try:
        return float(MT.accuracy(rr, changed=None, kind="any")) if rr else None
    except Exception:
        return None


# ---------------------------------------------------------------------------------------------- battery
def s_teacher_shown(key):
    """Part R1/R2 acceptance (v5): the teacher on the shown-option and yes/no formats, P1, worlds AB, EN + main."""
    def fn(Rn, S):
        _prep(Rn, S)
        fm = ["F5", "F6", "F7", "F8", "F9"]
        rows = B.run_battery(S, S["facts"]["P1"], worlds="AB", langs=full_langs(), formats=fm, teacher=True)
        S["dump"]("bat_teacher_P1_shown", rows, arm="teacher", state="P1")
        return {"paired": _summary(rows, full_langs(), fmts=tuple(fm))}
    return fn


def s_keep(key, tags=("T1", "T7"), states=("P1A", "P1B")):
    """v5 'Adapters': copy the final LoRA adapters into keep/ (the guard tars and copies keep/*, sha256-checked)."""
    def fn(Rn, S):
        import shutil
        res = {}
        for t in tags:
            for st in states:
                p = _get(Rn, key, t, st).get("path")
                if not p or not os.path.isdir(p):
                    res[f"{t}/{st}"] = "no state"
                    continue
                dst = os.path.join(Rn.dir, "keep", f"{key}_{t}_{st}")
                shutil.rmtree(dst, ignore_errors=True)
                shutil.copytree(p, dst, ignore=shutil.ignore_patterns("ckpt_step*", "optimizer*"))
                res[f"{t}/{st}"] = {"mb": round(sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(dst)
                                                    for f in fs) / 2 ** 20, 1)}
        return res
    return fn


def _bat(S, tag, split, world, path, formats, langs, teacher=False, kind=None, name=None) -> List[dict]:
    facts = S["facts"][split]
    with _use(S, path, kind):
        rows = B.run_battery(S, facts, worlds=world, langs=langs, formats=formats, teacher=teacher)
    S["dump"](name or f"bat_{tag}_{split}{world}", rows, arm=tag, state=f"{split}{world}")
    return rows


def _pair_up(Rn, S, tag, split, world, rows, langs) -> Dict:
    """World A rows wait in memory; with the B rows: paired accuracy per language (CI, chance), effect shares, LPI."""
    key = (S["key"], tag, split)
    if world == "A":
        _CACHE["rowsA"][key] = rows
        return {"acc_A": _summary(rows, langs, kind="any")}       # one world: plain accuracy (pairing needs B)
    ra = _CACHE["rowsA"].pop(key, None)
    if ra is None:
        return {"acc_B": _summary(rows, langs, kind="any"), "note": "world A rows missing: not paired"}
    both = ra + rows
    return {"acc_B": _summary(rows, langs, kind="any"), "paired": _summary(both, langs),
            "effect_shares": _shares(both, langs),
            **_lpi(both, _CACHE["parent"].get(S["key"]) if split == "P1" else None)}


def _unit(Rn, name, minutes):
    if Rn.out.get("unit_minutes") is None:
        Rn.out["unit_minutes"] = round(minutes, 2)
        Rn.mark(f"unit measured on {name}: {minutes:.2f} min (train one LoRA state + Core battery)")
    Rn.out.setdefault("timing_rule", []).append({"step": name, "minutes": round(minutes, 2)})


def _t1_ref(Rn, key):
    st = _get(Rn, key, "T1", "P1A")
    if st.get("en_acc") is not None:
        return st["en_acc"], "T1 P1-A on this VM"
    p = os.path.join("runs", "study", f"t1_en_{key}.json")
    if os.path.exists(p):
        return float(json.load(open(p))["en_acc"]), p
    return T1_EN_FALLBACK, "fallback: Phase 1 supplied-fact paired EN (no T1 on this VM)"


# ---------------------------------------------------------------------------------------------- training states
def s_state(key, arm, split, world, natural=(), seed_offset=0, tag=None, ckpt_every=None, mech_t9=False,
            bat_langs=None):
    """Train one state (arm x split x world) and run the Core battery (every test language, or bat_langs) + natural
    extras."""
    tag = tag or arm

    def fn(Rn, S):
        _prep(Rn, S)
        t0 = time.time()
        st = f"{split}{world}"
        out_dir = _state_dir(Rn, key, tag, split, world)
        factor = Rn.out.setdefault("t9_factor", {}).get(f"{key}/{tag}", 1.0)
        r = T.train_arm(S, arm, split, world, out_dir, seed_offset=seed_offset,
                        ckpt_every=(1 if TINY and ckpt_every else ckpt_every),
                        steps_factor=factor)
        _free()
        res = {"status": r["status"], "path": r["path"], "train_minutes": round((time.time() - t0) / 60, 2),
               "s_per_step": r["log"].get("s_per_step"), "steps": len(r["log"].get("loss", [])), "disk_free_gb": _disk(Rn)}
        sha = r["log"].get("sha256")
        if sha:
            Rn.out["sha256"][f"{key}/{tag}/{st}"] = sha
        _reg(Rn, key, tag, st, path=r["path"], status=r["status"], kind=T.arm_spec(arm)[1]["kind"])
        if r["path"] is None:
            res["error"] = r["log"].get("status")
            return res
        bl = [l for l in core_langs() if l in bat_langs] if bat_langs else core_langs()
        rows = _bat(S, tag, split, world, r["path"], "core", bl)
        _CACHE.setdefault("bat", {})[(key, tag, st)] = [x for x in rows if x.get("fmt") in ("F3", "F4")
                                                         and x.get("template") in (0, "0")]
        for l in natural:
            rows += _bat(S, tag, split, world, r["path"], ["F5"], [l], name=f"bat_{tag}_{st}_natural_{l}")
        en = _en_acc(rows)
        _reg(Rn, key, tag, st, en_acc=en)
        res["en_acc"] = en
        res.update(_pair_up(Rn, S, tag, split, world, rows, bl + list(natural)))
        mins = (time.time() - t0) / 60
        res["minutes"] = round(mins, 2)
        if T.arm_spec(arm)[1]["kind"] == "lora" and arm not in ("T6", "T7", "T10", "T11", "T12a", "T12b"):
            _unit(Rn, f"{key}:{tag}:{st}", mins)
        if mech_t9 and st == "P1A" and en is not None:
            ref, src = _t1_ref(Rn, key)
            res["t9_rule"] = {"en_acc": en, "t1_en_acc": ref, "source": src, "rerun": T.t9_rerun_needed(en, ref)}
            if res["t9_rule"]["rerun"] and factor == 1.0:
                Rn.out["t9_factor"][f"{key}/{tag}"] = 2.0
                Rn.mark(f"T9 rule: {tag} EN {en:.3f} < 0.8 x {ref:.3f} -> steps x2 (P1-A retrained, later states x2)")
                _rm(Rn, out_dir, f"{key}/{tag}/{st}/first_run")
                r2 = T.train_arm(S, arm, split, world, out_dir, steps_factor=2.0)
                _free()
                _reg(Rn, key, tag, st, path=r2["path"], status=r2["status"])
                if r2["path"]:
                    rows = _bat(S, tag, split, world, r2["path"], "core", core_langs(), name=f"bat_{tag}_{st}_x2")
                    _reg(Rn, key, tag, st, en_acc=_en_acc(rows))
                    res["rerun"] = {"en_acc": _en_acc(rows), **_pair_up(Rn, S, tag, split, world, rows, core_langs())}
        return res
    return fn


def s_full(key, tag, kind=None, formats=None):
    """Full-battery extras (F2, F5-F10 in EN + main languages; or `formats`) on the P1 states of a Full arm, paired."""
    def fn(Rn, S):
        _prep(Rn, S)
        extra = list(formats) if formats else [f for f in B.FULL if f not in B.CORE]
        rows = []
        for w in "AB":
            rows += _bat(S, tag, "P1", w, _path(Rn, key, tag, f"P1{w}"), extra, full_langs(), kind=kind,
                         name=f"full_{tag}_P1{w}")
        return {"paired": _summary(rows, full_langs(), fmts=extra)}
    return fn


def s_parent(key, full=True):
    """Parent: battery on P1 + P2 (worlds AB) - Full in EN + main, Core in the other test languages - and native rows."""
    def fn(Rn, S):
        _prep(Rn, S)
        res = {}
        other = [l for l in test_langs() if l not in main_langs()]
        for split in ("P1", "P2"):
            rows = B.run_battery(S, S["facts"][split], worlds="AB", langs=full_langs(), formats="full" if full else "core")
            if other:
                rows += B.run_battery(S, S["facts"][split], worlds="AB", langs=other, formats="core")
            S["dump"](f"bat_parent_{split}", rows, arm="parent", state=split)
            if split == "P1":
                _CACHE["parent"][S["key"]] = [r for r in rows if r.get("fmt") == "F3"]
            res[split] = {"acc": _summary(rows, core_langs(), kind="acc"), **_lpi(rows)}
        nat = _nat(S)
        if nat and nat.get("test"):
            langs = [l for l in BE.MLAMA_MAIN_LANGS]
            nrows = B.native_rows(S, nat["test"], S["native_pools"], langs)
            S["dump"]("native_parent", nrows, arm="parent")
            res["native"] = {"acc": _summary(nrows, langs, kind="any", fmts=("native",)), **_lpi(nrows)}
            try:
                g = B.native_gen_rows(S, nat["test"], S["native_pools"], langs)
                S["dump"]("native_gen_parent", g, arm="parent")
                res["native_gen_n"] = len(g)
            except Exception as e:  # noqa: BLE001
                res["native_gen"] = f"error: {e!r}"[:200]
        return res
    return fn


def s_teacher(key, formats="teacher"):
    """Teacher (fact in context): P1 + P2, worlds AB, teacher formats (or `formats`, e.g. "core") in EN + main, Core in
    the other test languages."""
    def fn(Rn, S):
        _prep(Rn, S)
        res = {}
        other = [l for l in test_langs() if l not in main_langs()]
        for split in ("P1", "P2"):
            rows = B.run_battery(S, S["facts"][split], worlds="AB", langs=full_langs(), formats=formats, teacher=True)
            if other:
                rows += B.run_battery(S, S["facts"][split], worlds="AB", langs=other, formats="core", teacher=True)
            S["dump"](f"bat_teacher_{split}", rows, arm="teacher", state=split)
            res[split] = {"paired": _summary(rows, core_langs()), "effect_shares": _shares(rows, core_langs())}
        return res
    return fn


def _nat(S):
    """The native selection of this model: in memory, or reloaded from <run>/<model>/native_selection.json (resume)."""
    nat = _CACHE["native"].get(S["key"])
    if nat is None:
        f = os.path.join(S["out"], "native_selection.json")
        if os.path.exists(f):
            sel = json.load(open(f, encoding="utf-8"))
            by = {c["uuid"]: c for c in (S.get("native_cands") or [])}
            nat = dict(sel, dev=[by[u] for u in sel.get("dev", []) if u in by],
                       test=[by[u] for u in sel.get("test", []) if u in by])
            _CACHE["native"][S["key"]] = nat
    return nat or None


def s_native_en(key):
    """Native-fact selection, rule v2 (DECISIONS_LOG 31 Dec 12:15): the rule "correct in every main mLAMA language"
    kept 0 test facts on Qwen-7B (46 in all; hi wrong on 1,127 of 1,404). v2: walk the candidates in file order and
    keep those the parent answers correctly in ENGLISH (same scoring), cap 300: dev = first 100, test = next 200.
    Per-language restriction to facts the parent also knows in that language is applied in the analysis, from the
    parent's native rows on the test set (all main mLAMA languages)."""
    def fn(Rn, S):
        _prep(Rn, S)
        cands = S.get("native_cands") or []
        if not cands:
            return {"status": "native candidates unavailable"}
        rows = B.native_rows(S, cands, S["native_pools"], ["en"])
        S["dump"]("native_select_en_parent", rows, arm="parent")
        correct = {r["fact_id"]: {"en": bool(r["correct"])} for r in rows}
        sel = BE.select_native(cands, correct, langs=("en",), cap=4 if TINY else BE.NATIVE_CAP,
                               n_dev=2 if TINY else BE.NATIVE_DEV)
        if TINY and (len(sel["dev"]) < 2 or len(sel["test"]) < 2):
            sel = dict(sel, dev=cands[:3], test=cands[3:6], tiny_override=True)
        sel["rule_v2"] = "parent correct in English (closed-set, full-sentence candidates); per-language subsets post hoc"
        _CACHE["native"][S["key"]] = sel
        with open(os.path.join(S["out"], "native_selection.json"), "w", encoding="utf-8") as fh:
            json.dump({k: ([c["uuid"] for c in v] if k in ("dev", "test") else v) for k, v in sel.items()}, fh,
                      default=str)
        return {"n_dev": len(sel["dev"]), "n_test": len(sel["test"]), "short": sel.get("short"),
                "en_correct": sum(1 for r in rows if r["correct"]), "n_scored": len(rows)}
    return fn


def s_native_h2(key, arms=(("T1", "P1A"), ("T1", "P1B"))):
    """The control that decides H2 (§3 L): native-fact rows (LPI: lp_gold_l, lp_gold_en per language) and free answers
    (output-language share, F1 analogue) on the native test set, for the parent and the given trained states.
    ΔLPI(native) = LPI(state) - LPI(parent) on the same items; computed post hoc from the dumped rows."""
    def fn(Rn, S):
        _prep(Rn, S)
        nat = _nat(S)
        if not nat or not nat.get("test"):
            return {"status": "no native test set"}
        langs = list(BE.MLAMA_MAIN_LANGS)
        res = {}
        for tag, st in (("parent", None),) + tuple(arms):
            path = None if tag == "parent" else _path(Rn, key, tag, st)
            name = "parent" if tag == "parent" else f"{tag}_{st}"
            with _use(S, path):
                nrows = B.native_rows(S, nat["test"], S["native_pools"], langs)
                S["dump"](f"native_{name}", nrows, arm=tag, state=st or "")
                try:
                    g = B.native_gen_rows(S, nat["test"], S["native_pools"], langs)
                    S["dump"](f"native_gen_{name}", g, arm=tag, state=st or "")
                except Exception as e:  # noqa: BLE001
                    S["log"](f"native gen {name}: {e!r}"[:200])
            res[name] = {"acc": _summary(nrows, langs, kind="any", fmts=("native",)), **_lpi(nrows)}
        return res
    return fn


def s_native(key):
    """Score the mLAMA candidates with the parent in every main mLAMA language and apply the native-fact rule."""
    def fn(Rn, S):
        _prep(Rn, S)
        cands = S.get("native_cands") or []
        if not cands:
            return {"status": "native candidates unavailable"}
        langs = list(BE.MLAMA_MAIN_LANGS)
        rows = B.native_rows(S, cands, S["native_pools"], langs)
        correct: Dict[str, Dict[str, bool]] = {}
        for r in rows:
            correct.setdefault(r["fact_id"], {})[r["q_lang"]] = bool(r["correct"])
        sel = BE.select_native(cands, correct, cap=4 if TINY else BE.NATIVE_CAP, n_dev=2 if TINY else BE.NATIVE_DEV)
        if TINY and (len(sel["dev"]) < 2 or len(sel["test"]) < 2):     # a random tiny model knows no facts
            sel = dict(sel, dev=cands[:3], test=cands[3:6], tiny_override=True)
        _CACHE["native"][S["key"]] = sel
        with open(os.path.join(S["out"], "native_selection.json"), "w", encoding="utf-8") as fh:
            json.dump({k: ([c["uuid"] for c in v] if k in ("dev", "test") else v) for k, v in sel.items()}, fh,
                      default=str)
        return {"n_dev": len(sel["dev"]), "n_test": len(sel["test"]), "short": sel.get("short"),
                "fail_by_lang": sel.get("fail_by_lang")}
    return fn


# ---------------------------------------------------------------------------------------------- Part G, LAPE
GIN = os.environ.get("STUDY_GIN") or os.path.join("runs", "study", "in")   # geo outputs: GIN/G_<model>/G/ (env: dry runs)


def s_gin(key, lape=True, lda=True, cents=False, bridge=False):
    """Part G inputs for the mechanism steps of one model (deviation note in the module docstring). Copies the geo VM's
    summary.json and lape_sets.json into <run>/<model>/G/, then recomputes what is not shipped: lda=True -> G4 (LDA
    language directions, geometry.run_G parts G4), cents=True -> G5e centroids (run_G parts G5 on EN + main languages).
    Fallback if the geo outputs are missing: lape=True -> geometry.lape_sets here; bridge=True -> G1 here (bridge peak)."""
    def fn(Rn, S):
        from xl.study import geometry as G
        _prep(Rn, S)
        gd = os.path.join(S["out"], "G")
        os.makedirs(gd, exist_ok=True)
        src = os.path.join(GIN, f"G_{S['key']}", "G")
        res = {"source": src, "shipped": os.path.isdir(src), "copied": [], "recomputed": []}
        if res["shipped"]:
            for f in ("summary.json", "lape_sets.json"):
                if os.path.exists(os.path.join(src, f)):
                    shutil.copyfile(os.path.join(src, f), os.path.join(gd, f))
                    res["copied"].append(f)
        else:
            S["log"](f"G-in: {src} missing; LAPE / bridge computed on this VM (fallback)")
        peak = None
        try:
            peak = json.load(open(os.path.join(gd, "summary.json"), encoding="utf-8"))["G1"]["bridge_peak_layer"]
        except Exception:  # noqa: BLE001 (no shipped summary or no G1 in it)
            pass
        parts = (["G1"] if (bridge and peak is None) else []) + (["G4"] if lda else []) + (["G5"] if cents else [])
        if parts:
            check_time(S, 3.0, "G-in recompute")
            kw = {}
            if TINY:
                kw = dict(langs=("eng_Latn", "rus_Cyrl", "tur_Latn", "deu_Latn"), n_sent=5, g5_langs=("en", "ru"))
            else:
                kw = dict(g5_langs=("en",) + tuple(LG.MAIN))
            S2 = dict(S, out=os.path.join(S["out"], "Gre"))          # do not overwrite the shipped summary.json
            r = G.run_G(S2, parts=tuple(parts), **kw)
            gre = os.path.join(S2["out"], "G")
            for f in ("lda.pt", "centroids_g5e.pt"):
                if os.path.exists(os.path.join(gre, f)):
                    shutil.copyfile(os.path.join(gre, f), os.path.join(gd, f))
                    res["recomputed"].append(f)
            if "G1" in parts:
                peak = (r.get("G1") or {}).get("bridge_peak_layer")
                res["recomputed"].append("G1 (bridge peak)")
            res["timing_s"] = r.get("timing")
        if lape and not os.path.exists(os.path.join(gd, "lape_sets.json")):
            kw = dict(langs=("en", "ru", "tr"), n_sent=5) if TINY else {}
            res["lape"] = G.lape_sets(S, **kw)                       # writes <run>/<model>/G/lape_sets.json
            res["recomputed"].append("lape_sets.json")
        if os.path.exists(os.path.join(gd, "lape_sets.json")):
            from study_vm import sha_file
            Rn.out["sha256"][f"{S['key']}/lape_sets.json"] = sha_file(os.path.join(gd, "lape_sets.json"))
        if peak is not None:
            S["bridge_layer"] = int(peak)
            Rn.out.setdefault("bridge_layer", {})[S["key"]] = int(peak)
        res["bridge_peak_layer"] = peak
        return res
    return fn


def _lape(S):
    from xl.study import mech as M
    p = os.path.join(S["out"], "G", "lape_sets.json")
    return M.load_lape(p, S["nb"]) if os.path.exists(p) else None


def _lda(S):
    p = os.path.join(S["out"], "G", "lda.pt")
    if not os.path.exists(p):
        return None
    d = torch.load(p, map_location="cpu", weights_only=False)
    return d.get("dirs", d) if isinstance(d, dict) else d


# ---------------------------------------------------------------------------------------------- mechanism
def _items(S, split, world, langs, teacher=False, n=None, facts=None) -> Dict[str, List[dict]]:
    F = facts if facts is not None else [f for f in S["facts"][split] if f.get("changed", True)]
    F = F[: (n or _nm())]
    out = {}
    for l in langs:
        try:
            out[l] = B.rank_items(S, F, world, l, teacher=teacher, templates=[0], fmt="F3")
        except (KeyError, FileNotFoundError) as e:
            S["log"](f"mech items skipped for {l}: {e!r}"[:300])
    return out


def _native_items(S, which="test", langs=None) -> Dict[str, List[dict]]:
    nat = _nat(S)
    if not nat:
        return {}
    langs = langs or ["en"] + [l for l in main_langs() if l in BE.MLAMA_MAIN_LANGS]
    langs = ["en"] + [l for l in langs if l != "en"]
    out = {}
    for l in langs:
        cs = nat[which][: _nm() if TINY else None]
        sub = {c["uuid"]: c["langs"][l]["sub"] for c in cs if l in c.get("langs", {})}
        its = B.native_items(S, cs, S["native_pools"], l)
        for it in its:
            it["cands"] = it["cands"][: it["n_pool"]]          # the extra EN-label candidate is not a pool value
            if it.get("fact_id") in sub:
                it["ent_surface"] = sub[it["fact_id"]]          # the subject as written (M2 Read, M5 noise/tracing)
            # mLAMA cloze prompts have no chat wrapper: Lu's ICL demos (G6/M3) take the cloze text as the user turn
            it["user"] = S["tok"].decode(list(it["prompt"]), skip_special_tokens=True).strip()
        out[l] = [it for it in its]
    en = {it["fact_id"]: it for it in out.get("en", [])}
    for l, its in out.items():                                 # mLAMA items need explicit EN candidates (mech.view)
        for it in its:
            if l != "en" and it["fact_id"] in en and en[it["fact_id"]]["sem"] == it["sem"]:
                it["cands_en"] = [list(c) for c in en[it["fact_id"]]["cands"]]
    return out


def _m2cfg(Rn, S, model, arm):
    from xl.study import mech as M
    key = S["key"]
    if key in _CACHE["m2cfg"]:
        return _CACHE["m2cfg"][key]
    nb = S["nb"]
    dev = _items(S, "DEV", "A", ["en"] + main_langs(), n=2 if TINY else 60)
    fl = M.choose_find_layer(S, model, dev.get("ru", []), dev.get("en", []))
    train = _items(S, "P1", "A", ["en"] + main_langs())
    tv = M.lu_translation_vectors(S, model, [it for v in train.values() for it in v], per_lang=True)
    say = M.choose_say(S, model, [it for l, v in dev.items() if l != "en" for it in v], tv)
    cfg = {"find_layer": fl["layer"], "say_layer": say["say_layer"], "say_scale": say.get("say_scale", 1.0),
           "say_vecs": say["say_vecs"], "read_upto": M.depth_layer(nb, 0.5)}
    _CACHE["m2cfg"][key] = cfg
    Rn.out.setdefault("m2cfg", {})[key] = {"arm": arm, "find_layer": cfg["find_layer"], "say_layer": cfg["say_layer"],
                                         "say_scale": cfg["say_scale"], "find_grid": _js(fl.get("grid"))}
    return cfg


def s_mech(key, tag, parts, kind=None):
    """Mechanism on one subject (P1-A): parent (native facts), teacher, or a trained arm. parts subset of
    M1 M2 M4 M6 M8 (M6/M7-overlap map from the arm's ΔW; M8 with the LoRA / dense-ΔW setter)."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        res, nb = {}, S["nb"]
        parts_ = tuple(parts)
        if tag == "parent":
            its = _native_items(S)
            path = None
        else:
            its = _items(S, "P1", "A", ["en"] + main_langs(), teacher=(tag == "teacher"))
            path = None if tag == "teacher" else _path(Rn, key, tag, "P1A")
        en = its.get("en", [])
        L = [it for l, v in its.items() if l != "en" for it in v]
        nm = f"{S['key']}_{tag}"
        if not en or not L:                                    # e.g. no native facts selected
            S["log"](f"mech {tag}: no items (EN {len(en)}, other {len(L)}); M1/M2/M4/M8 skipped")
            res["items"] = {"en": len(en), "other": len(L), "status": "no items: M1/M2/M4/M8 skipped"}
            parts_ = tuple(p for p in parts_ if p not in ("M1", "M2", "M4", "M8"))
        if any(p in parts_ for p in ("M1", "M2", "M4", "M8")):
            with _use(S, path, kind) as m:
                m1 = None
                if "M1" in parts_:
                    m1 = M.m1_conversion(S, m, en + L, name=f"{nm}_m1")
                    S["dump"](f"m1_{tag}", m1["rows"], arm=tag, state="P1A")
                    res["M1"] = m1["summary"]
                if "M2" in parts_:
                    cfg = _m2cfg(Rn, S, m, tag)
                    r = M.m2_decompose(S, m, L, en, cfg, m1_rows=[r for r in (m1 or {}).get("rows", [])
                                                                if r.get("q_lang") != "en"] or None, name=f"{nm}_m2")
                    S["dump"](f"m2_{tag}", r["rows"], arm=tag, state="P1A")
                    res["M2"] = {"summary": r["summary"], "read_skipped": r.get("read_skipped")}
                    _CACHE.setdefault("m2rows", {})[(S["key"], tag)] = r["rows"]
                if "M4" in parts_:
                    cp = os.path.join(S["out"], "G", "centroids_g5e.pt")
                    cents = M.load_centroids(cp) if os.path.exists(cp) else None
                    res["M4"] = M.m4_geometry(S, m, en, L, centroids=cents, bridge_layer=S.get("bridge_layer"),
                                              arm=tag, name=f"{nm}_m4")
                if "M8" in parts_ and path is not None:
                    if (kind or T.read_meta(path).get("kind", "lora")) == "lora":
                        setter = M.LoraSetter(m)
                        res["M8"] = M.m8_depth(S, m, setter, en, L, ks=M.depth_ks(nb), name=f"{nm}_m8")
        if "M6" in parts_ and path is not None:
            check_time(S, 2.0, f"M6 {tag}")
            delta = T.delta_weights(S, path, kind)
            lab = M.label_token_sets(S, en + L)
            res["M6"] = M.m6_weights(S, S["m"], delta, label_sets=lab, lda=_lda(S), name=f"{nm}_m6")
            _CACHE["cmaps"].setdefault(S["key"], {})[tag] = M.neuron_change_map(delta, nb)
            if "M8" in parts_ and T.read_meta(path).get("kind") == "full":
                from xl.modeling import load_model
                pm = load_model(S["mid"], dtype=torch.float32)
                pm.eval()
                setter = M.DeltaSetter(pm, delta)
                res["M8"] = M.m8_depth(S, pm, setter, en, L, ks=M.depth_ks(nb), name=f"{nm}_m8")
                del pm, setter
            del delta
            _free()
        return res
    return fn


def s_m7(key):
    """M7 overlap matrix of every arm mapped on this VM vs the model's LAPE sets (+ H8 for T1 where present)."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        maps = _CACHE["cmaps"].get(S["key"], {})
        lape = _lape(S)
        if not maps or lape is None:
            return {"status": "nothing to compare", "arms": list(maps), "lape": lape is not None}
        langs = [l for l in ("en", "de", "tr", "ru", "hi", "zh", "as") if l in lape]
        res = {"overlap": M.m7_overlap(maps, lape, langs=langs), "arms": list(maps)}
        if "T1" in maps and "en" in lape:
            dff = maps["T1"].shape[1]
            res["h8_T1"] = M.h8_statistic(maps["T1"], M.lape_mask(lape["en"], S["nb"], dff),
                                          draws=50 if TINY else 2000)
        return res
    return fn


class _CkptLoader:
    """One PeftModel for all checkpoints of a state: the adapter weights are swapped in place (load_arm once)."""

    def __init__(self, S, first):
        self.m = T.load_arm(S, first)

    def __call__(self, S, path):
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(self.m, load_file(os.path.join(path, "adapter_model.safetensors")))
        self.m.eval()
        return self.m


def s_m10(key, tag):
    """M10 on the P1-A and P1-B checkpoints (every 10 steps); paired effect share per checkpoint and H18; the
    checkpoints are deleted afterwards (sha256 first)."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        lape = _lape(S)
        cfg = _CACHE["m2cfg"].get(S["key"])
        items = _items(S, "P1", "A", ["en"] + main_langs())
        ruzh = [it for l in ("ru", "zh") for it in items.get(l, [])]
        res, by_step = {}, {}
        langs3 = [l for l in ("ru", "zh", "hi") if l in main_langs()] or main_langs()[:1]
        for w in "AB":
            check_time(S, 4.0, f"M10 {tag} P1{w}")
            d = _state_dir(Rn, key, tag, "P1", w)
            ck = sorted(x for x in os.listdir(d) if x.startswith("ckpt_step")) if os.path.isdir(d) else []
            ckpts = [(int(x.split("step")[1]), os.path.join(d, x)) for x in ck]
            if not ckpts:
                res[w] = {"status": "no checkpoints"}
                continue
            loader = _CkptLoader(S, ckpts[0][1])
            facts = [f for f in S["facts"]["P1"] if f.get("changed", True)][: _nm()]

            def bat(S_, model, step, path, w=w, facts=facts):
                old = S_["m"]
                S_["m"] = model
                try:
                    rows = B.run_battery(S_, facts, worlds=w, langs=main_langs() + ["en"], formats=["F3", "F4"],
                                         templates=[0])
                    rows += B.run_battery(S_, facts, worlds=w, langs=langs3, formats=["F9"], templates=[0])
                finally:
                    S_["m"] = old
                by_step.setdefault(step, []).extend(rows)
                S_["dump"](f"m10_{tag}", rows, arm=tag, state=f"P1{w}", step=step)
                return {"acc": _summary(rows, ["en"] + main_langs(), kind="any", fmts=("F3", "F4", "F9"))}

            m2 = (lambda S_, model, step: M.m2_decompose(S_, model, ruzh, items.get("en", []), cfg)["summary"]) \
                if (cfg and ruzh) else None
            r = M.m10_dynamics(S, ckpts, loader, battery=bat, delta=lambda S_, p, k: T.delta_weights(S_, p, k),
                               kind="lora", m1_items=ruzh or None, lape=lape, m2=m2 if w == "A" else None)
            res[w] = r
            del loader
            _free()
        shares, rows_by = {}, []
        for step in sorted(by_step):
            rows_by.append(by_step[step])
            shares[step] = _shares(by_step[step], main_langs())
        res["effect_share_by_step"] = shares
        try:
            res["h18"] = M.h18_statistic(rows_by)
        except Exception as e:  # noqa: BLE001
            res["h18"] = {"error": repr(e)[:200]}
        for w in "AB":
            d = _state_dir(Rn, key, tag, "P1", w)
            for x in (sorted(os.listdir(d)) if os.path.isdir(d) else []):
                if x.startswith("ckpt_step"):
                    _rm(Rn, os.path.join(d, x), f"{key}/{tag}/P1{w}/{x}")
        return res
    return fn


def s_mech_extra(key):
    """M3 (Lu interventions on T1, T6, T7 + native), M9 (steering on T1), M7 ablation (T1 EN off, T3 RU off),
    Lu vectors + Wang shortcut on T1 (G6-style reference), ECLeKTic on the parent."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        res = {}
        nat = _native_items(S)
        tr = _items(S, "P1", "A", ["en"] + main_langs())
        dev = _items(S, "DEV", "A", ["en"] + main_langs(), n=2 if TINY else 60)
        train = [it for v in tr.values() for it in v]
        devL = [it for l, v in dev.items() if l != "en" for it in v]
        testL = [it for l, v in tr.items() if l != "en" for it in v]
        for arm in ("T1", "T6", "T7"):
            try:
                check_time(S, 4.0, f"M3 {arm}")
                with _use(S, _path(Rn, key, arm, "P1A")) as m:
                    sel = M.lu_select(S, m, train, devL)
                    sets = {"taught": testL}
                    natL = [it for l, v in nat.items() if l != "en" for it in v]
                    if natL:
                        sets["native"] = natL
                    res[f"M3_{arm}"] = M.m3_lu_interventions(S, m, sets, sel, name=f"{S['key']}_{arm}_m3")
                    if arm == "T1":
                        res["Lu_T1"] = {"analysis_layer": sel.get("analysis_layer"),
                                        "split": M.lu_split(S, m, testL, dev_items=devL)}
                        res["Wang_T1"] = M.wang_shortcut(S, m, train, devL, testL, name=f"{S['key']}_T1_wang",
                                                         **(dict(m_grid=(1,), betas=[1.0]) if TINY else {}))
                        dirs = M.language_directions(S, m, main_langs())
                        say = [r for r in _CACHE.get("m2rows", {}).get((S["key"], "T1"), []) if r.get("cls") == "say"]
                        by = lambda d: {l: [it for it in d.get(l, [])] for l in main_langs()}
                        res["M9_T1"] = M.m9_steering(S, m, dirs, by(dev), by(tr), say,
                                                     native_items={l: v for l, v in nat.items() if l != "en"} or None,
                                                     en_items=tr.get("en"), alphas=(1, 2) if TINY else (1, 2, 4, 8))
            except (TimeUp, HardStop):
                raise
            except Exception as e:  # noqa: BLE001
                res[f"M3_{arm}"] = {"error": repr(e)[:300]}
        lape = _lape(S)
        for arm, lang in (("T1", "en"), ("T3", "ru")):
            try:
                check_time(S, 3.0, f"M7 ablation {arm}")
                if lape is None or lang not in lape:
                    res[f"M7abl_{arm}"] = {"status": "no LAPE set"}
                    continue
                with _use(S, _path(Rn, key, arm, "P1A")) as m:
                    dff = m.config.intermediate_size if hasattr(m, "config") else None
                    mask = M.lape_mask(lape[lang], S["nb"], dff)
                    res[f"M7abl_{arm}"] = M.m7_ablation(S, m, [it for v in tr.values() for it in v], mask,
                                                        seeds=(0,) if TINY else (0, 1, 2),
                                                        name=f"{S['key']}_{arm}_m7abl")
            except (TimeUp, HardStop):
                raise
            except Exception as e:  # noqa: BLE001
                res[f"M7abl_{arm}"] = {"error": repr(e)[:300]}
        try:
            check_time(S, 3.0, "ECLeKTic")
            items, src = _eclektic_items(S)
            cfg = _CACHE["m2cfg"].get(S["key"])
            if items and cfg:
                res["ECLeKTic"] = M.eclektic_analysis(S, S["m"], items, src, cfg, name=f"{S['key']}_eclektic")
            else:
                res["ECLeKTic"] = {"status": "no items or no M2 config"}
        except (TimeUp, HardStop):
            raise
        except Exception as e:  # noqa: BLE001
            res["ECLeKTic"] = {"error": repr(e)[:300]}
        return res
    return fn


def _eclektic_items(S):
    """ECLeKTic as M1/M2 items: the target-language question, its answer among 8 answers of other questions in that
    language (seeded), EN-label candidates from the English answers; patch source = the source-language question."""
    langs = ["en"] + [l for l in main_langs() + ["fr", "es"] if l in BE.ECLEKTIC_LANGS]
    recs = BE.load_eclektic(".", langs=langs)
    if TINY:
        recs = recs[:4]
    recs = [dict(r, q_id=f"ecl{r['q_id']}") for r in recs]      # string ids (mech joins on str fact ids)
    rng = random.Random(SEED)
    by_lang = {}
    for r in recs:
        for l, a in r["answer"].items():
            by_lang.setdefault(l, []).append((r["q_id"], a))
    en_ans = {r["q_id"]: r["answer"].get("en") for r in recs}
    items, src = [], []

    def item(r, l, sem):
        cands = [B.label_ids(S, dict(by_lang[l])[q], l) for q in sem]
        ce = [B.label_ids(S, en_ans[q], "en") for q in sem] if all(en_ans[q] for q in sem) else None
        it = {"fact_id": r["q_id"], "entity": r["q_id"], "relation": "eclektic", "changed": True, "world": "A",
              "q_lang": l, "a_lang": l, "template": 0, "fmt": "F3", "condition": "closed", "gold": r["q_id"],
              "prompt": B.build_prompt(S, r["question"][l], _instr(S, l)), "cands": cands, "sem": list(sem)}
        if ce:
            it["cands_en"], it["sem_en"] = ce, list(sem)
        return it

    for r in recs:
        s = r["source_lang"]
        for l in r["target_langs"]:
            if l == s or l not in r["question"] or l not in r["answer"]:
                continue
            others = [q for q, _ in by_lang.get(l, []) if q != r["q_id"]]
            sem = [r["q_id"]] + rng.sample(others, min(7, len(others)))
            rng.shuffle(sem)
            if s not in r["question"] or any(q not in dict(by_lang.get(s, [])) for q in sem):
                continue
            items.append(item(r, l, sem))
            src.append(item(r, s, sem))
    return items, src


def s_m5(key):
    """M5 causal tracing + attention knockout (one function in mech) on T1, T3, T6, T7, teacher and native facts."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        res = {}
        kw = dict(n_facts=2, samples=2, window=3) if TINY else {}
        for tag in ("T1", "T3", "T6", "T7", "teacher", "parent"):
            check_time(S, 4.0, f"M5 {tag}")
            if tag == "parent":
                its = _native_items(S)
            else:
                its = _items(S, "P1", "A", ["en"] + main_langs(), teacher=(tag == "teacher"))
            path = None if tag in ("teacher", "parent") else _path(Rn, key, tag, "P1A")
            flat = [it for v in its.values() for it in v]
            if not flat:
                res[tag] = {"status": "no items"}
                continue
            with _use(S, path) as m:
                res[tag] = M.m5_tracing(S, m, flat, name=f"{S['key']}_{tag}_m5", **kw)
        return res
    return fn


def s_g6(key):
    """G6: Lu et al.'s reference on native facts (parent): train/dev = the native dev set halves, test = native test."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        dv = _native_items(S, "dev")
        te = _native_items(S, "test")
        if not dv or not te:
            return {"status": "no native facts"}
        tr_, dv_ = [], []
        for l, v in dv.items():
            h = len(v) if TINY else max(1, len(v) // 2)     # tiny: too few items to split (train = dev, flagged)
            tr_ += v[:h]
            dv_ += v[h:] or v[:h]
        return M.g6_lu_reference(S, S["m"], tr_, dv_, [it for l, v in te.items() if l != "en" for it in v],
                                 name=f"{S['key']}_g6")
    return fn


def s_cleanup(key, tag, states=("P1A", "P1B", "P2A", "P2B"), what="state"):
    def fn(Rn, S):
        for st in states:
            p = _get(Rn, key, tag, st).get("path")
            if p:
                _rm(Rn, os.path.dirname(p), f"{key}/{tag}/{st}/{what}")
        if tag == "T11":
            for d in [x for x in os.listdir(os.path.join(Rn.dir, "big", key, "T11"))
                      if x.startswith("_chua_stage1")] if os.path.isdir(os.path.join(Rn.dir, "big", key, "T11")) else []:
                _rm(Rn, os.path.join(Rn.dir, "big", key, "T11", d), f"{key}/T11/{d}")
        return {"disk_free_gb": _disk(Rn)}
    return fn


# ---------------------------------------------------------------------------------------------- C1/C2 editors
def _prefixes(S):
    """MEMIT context templates: "" plus one 10-token top-k-5 sample from each of The/Therefore/Because/I/You."""
    if "prefixes" in S:
        return S["prefixes"]
    tok, m = S["tok"], S["m"]
    dev = next(m.parameters()).device
    torch.manual_seed(SEED)
    out = [""]
    for w in ("The", "Therefore", "Because", "I", "You"):
        ids = torch.tensor([tok(w, add_special_tokens=False)["input_ids"]], device=dev)
        with torch.no_grad():
            g = m.generate(ids, max_new_tokens=2 if TINY else 10, do_sample=True, top_k=5,
                           pad_token_id=S["pad"] if S["pad"] is not None else 0)
        out.append(tok.decode(g[0], skip_special_tokens=True).replace("{", "").replace("}", "") + ". ")
    S["prefixes"] = out
    return out


def _requests(S, recs):
    """recs: [(subject, question_en, target_en)] -> KeySpecs + compute_z inputs (chat 'train' wrapper as CTW r1)."""
    import xl.ctw_data as CD
    import xl.editors as E
    from xl.modeling import answer_ids, prompt_ids
    tok, instr = S["tok"], T.EN_INSTRUCTION
    specs, reqs = [], []
    for subj, q, tgt in recs:
        P, pos, grp = [], [], []
        for k, pre in enumerate(_prefixes(S)):
            p = prompt_ids(tok, pre + q, instr, "train")
            try:
                i = CD.entity_last_token(tok, p, q, instr, "train", subj, None, pre)
            except Exception:
                i = len(p) - 1                       # subject not in the question: last prompt token
            P.append(p)
            pos.append(i)
            grp.append(0 if k == 0 else 1)
        kl = list(tok(f"{subj} is a")["input_ids"])
        kp = max(0, len(tok(subj)["input_ids"]) - 1)
        specs.append(E.KeySpec(P, pos, grp, 0))
        reqs.append({"prompts": P, "pos": pos, "tgt": list(answer_ids(tok, tgt, eos=True)), "kl": kl, "kl_pos": kp})
    return specs, reqs


def _compute_zs(S, reqs, z_layer, hp, chunk=25):
    """EasyEdit/MEMIT compute_z, batched over independent requests: one δ per request added to block z_layer's
    output at the subject's last token of every rewriting prompt (and of the '{subject} is a' KL prompt); loss = NLL of
    the target + kl_factor * KL + v_weight_decay * ||δ|| / ||z0||^2; ||δ|| clamped to clamp_norm_factor * ||z0||;
    Adam(v_lr), v_num_grad_steps steps, early stop at loss < 5e-2. Returns z = z0 + δ [N, d] FP32 CPU."""
    from xl.modeling import body_head, layers
    m = S["m"]
    body, head = body_head(m)
    dev = next(m.parameters()).device
    blk = layers(m)[z_layer]
    pad = S["pad"] if S["pad"] is not None else 0
    out = []
    i = 0
    while i < len(reqs):
        R = reqs[i:i + chunk]
        try:
            out.append(_zs_chunk(m, body, head, blk, dev, pad, R, hp))
            i += len(R)
        except torch.cuda.OutOfMemoryError:
            _free()
            if chunk == 1:
                raise
            chunk = max(1, chunk // 2)
            S["log"](f"compute_z OOM -> chunk {chunk}")
    return torch.cat(out, 0)


def _zs_chunk(m, body, head, blk, dev, pad, R, hp):
    seqs, inj, owner, spans, klrow = [], [], [], [], []
    for r_i, r in enumerate(R):
        for p, ps in zip(r["prompts"], r["pos"]):
            seqs.append(list(p) + r["tgt"][:-1])
            inj.append(ps)
            owner.append(r_i)
            spans.append((len(p) - 1, r["tgt"]))
        seqs.append(list(r["kl"]))
        inj.append(r["kl_pos"])
        owner.append(r_i)
        spans.append(None)
        klrow.append(len(seqs) - 1)
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad, dtype=torch.long)
    am = torch.zeros((len(seqs), L), dtype=torch.long)
    for k, s in enumerate(seqs):
        ids[k, :len(s)] = torch.tensor(s)
        am[k, :len(s)] = 1
    ids, am = ids.to(dev), am.to(dev)
    own = torch.tensor(owner, device=dev)
    rows = torch.arange(len(seqs), device=dev)
    pos = torch.tensor(inj, device=dev)
    d = blk.mlp.down_proj.out_features if hasattr(blk, "mlp") else m.config.hidden_size
    delta = torch.zeros(len(R), d, device=dev, dtype=torch.float32, requires_grad=True)
    z0 = {}

    def hook(_mod, _inp, o):
        h = o[0] if isinstance(o, tuple) else o
        if "z" not in z0:
            first = [k for k in range(len(seqs)) if spans[k] is not None and (k == 0 or owner[k - 1] != owner[k])]
            z0["z"] = h[torch.tensor(first, device=dev), pos[first]].detach().float()
        h = h.clone()
        h[rows, pos] = (h[rows, pos].float() + delta[own]).to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

    tr_r, tr_p, tr_t, tr_o = [], [], [], []
    for k, sp in enumerate(spans):
        if sp is None:
            continue
        st, tgt = sp
        for j, t in enumerate(tgt):
            tr_r.append(k)
            tr_p.append(st + j)
            tr_t.append(t)
            tr_o.append(owner[k])
    tr_r, tr_p, tr_t, tr_o = (torch.tensor(x, device=dev) for x in (tr_r, tr_p, tr_t, tr_o))
    n_tok = torch.zeros(len(seqs), device=dev).index_add_(0, tr_r, torch.ones_like(tr_r, dtype=torch.float))
    n_pr = torch.tensor([sum(1 for k in range(len(seqs)) if spans[k] is not None and owner[k] == r)
                         for r in range(len(R))], device=dev, dtype=torch.float)
    klr = torch.tensor(klrow, device=dev)
    opt = torch.optim.Adam([delta], lr=hp["v_lr"])
    kl0 = None
    hd = blk.register_forward_hook(hook)
    try:
        for step in range(int(hp["v_num_grad_steps"])):
            opt.zero_grad()
            hs = body(input_ids=ids, attention_mask=am).last_hidden_state
            lp = torch.log_softmax(head(hs[tr_r, tr_p]).float(), -1)
            tok_nll = -lp.gather(1, tr_t[:, None])[:, 0]
            seq_nll = torch.zeros(len(seqs), device=dev).index_add_(0, tr_r, tok_nll) / n_tok.clamp(min=1)
            nll = torch.zeros(len(R), device=dev).index_add_(0, own, seq_nll) / n_pr
            kll = torch.log_softmax(head(hs[klr, pos[klr]]).float(), -1)
            if kl0 is None:
                kl0 = kll.detach()
            kl = (kl0.exp() * (kl0 - kll)).sum(-1)
            zn = z0["z"].norm(dim=1)
            wd = hp["v_weight_decay"] * delta.norm(dim=1) / zn ** 2
            loss = nll + hp["kl_factor"] * kl + wd
            if float(loss.max()) < 5e-2:
                break
            loss.sum().backward()
            opt.step()
            with torch.no_grad():
                mx = hp["clamp_norm_factor"] * zn
                nn_ = delta.norm(dim=1)
                delta.mul_(torch.where(nn_ > mx, mx / nn_.clamp(min=1e-12), torch.ones_like(nn_))[:, None])
    finally:
        hd.remove()
    return (z0["z"] + delta.detach()).cpu()


def _covs(Rn, S, layers_):
    """MEMIT covariance at the editor layers: 20,000 Wikipedia samples (runs/study/wiki20k.jsonl, written in the
    background by scripts/xl_ctw_wiki_sample.py), fp16 forward, cached once per model in big/cov_<model>.pt."""
    import xl.editors as E
    path = os.path.join(Rn.dir, "big", f"cov_{S['key']}.pt")
    if os.path.exists(path):
        c = E.load_stats(path)
        if all(l in c for l in layers_):
            return c
    if TINY:
        texts = [s for v in list((S.get("flores") or {}).get("dev", {}).values())[:2] for s in v][:8]
        n = len(texts)
    else:
        t0 = time.time()
        while not os.path.exists(WIKI + ".done"):
            check_time(S, 30.0, "waiting for wiki20k")
            if time.time() - t0 > 20 * 60:
                raise RuntimeError("wiki20k sample not ready after 20 minutes")
            time.sleep(15)
        texts, n = [], 20000
        with open(WIKI, encoding="utf-8") as fh:
            for line in fh:
                t = json.loads(line)
                if isinstance(t, str):
                    texts.append(t)
                if len(texts) >= n:
                    break
    t0 = time.time()
    m = S["m"]
    maxlen = min(E.stats_maxlen(E.base_lm(m).config), 4096)
    c = E.layer_stats(m, S["tok"], layers_, n_samples=n, log=S["log"], texts=texts, maxlen=maxlen)
    E.save_stats(c, path, meta={"n": len(texts), "maxlen": maxlen})
    Rn.out.setdefault("cov", {})[S["key"]] = {"layers": list(layers_), "n": len(texts),
                                             "minutes": round((time.time() - t0) / 60, 2)}
    return c


def _hp(S, editor):
    import xl.editors as E
    base = {"q7": "q7", "l8": "l8", "q14": "q14", "q15": "q15", "mistral": "mistral"}.get(S["key"], "q7")
    hp = dict(E.HP[base]["memit" if editor == "MEMIT" else "alphaedit"])
    if TINY:
        nb = S["nb"]
        hp["layers"] = [l for l in hp["layers"] if l < nb - 1][:2] or [1, 2]
        hp["v_num_grad_steps"] = 2
    return hp


def _edit(Rn, S, editor, recs, label):
    """Apply editor to the parent for recs [(subject, question, target)] in update batches of 100 (25 on OOM),
    each batch's z on the model edited by the previous ones. Returns the list of active Dose objects."""
    import xl.editors as E
    hp = _hp(S, editor)
    lay = list(hp["layers"])
    covs = _covs(Rn, S, lay)
    alpha = None
    if editor == "AlphaEdit":
        P = _CACHE["editors"].setdefault(("P", S["key"]), {})
        for l in lay:
            if l not in P:
                P[l] = E.alphaedit_projection(covs[l], float(hp.get("nullspace_threshold", 2e-2)), "eigh")
        alpha = dict(P={l: P[l] for l in lay}, L2=float(hp.get("L2", 1)))
    doses, bs, i = [], 100, 0
    t_cap = _CACHE["editors"].setdefault(("t", S["key"], editor), time.time())
    while i < len(recs):
        if (time.time() - t_cap) / 60 > EDIT_CAP_MIN:
            for d in doses:
                d.restore()
            raise TimeUp(f"{editor} on {S['key']}: 40-minute cap per model per editor ({label})")
        check_time(S, 3.0, f"{editor} {label}")
        chunk = recs[i:i + bs]
        try:
            specs, reqs = _requests(S, chunk)
            zs = _compute_zs(S, reqs, lay[-1], hp)
            dl = E.memit_deltas(S["m"], specs, zs, lay, {l: covs[l] for l in lay}, float(hp["mom2_update_weight"]),
                                S["pad"] if S["pad"] is not None else 0, alpha=alpha, log=S["log"], factored=True)
        except torch.cuda.OutOfMemoryError:
            _free()
            if bs == 25:
                raise
            bs = 25
            S["log"](f"{editor}: OOM at batch 100 -> batches of 25")
            continue
        d = E.Dose(S["m"], dl)
        d.set(1.0)
        d.study_deltas = dl
        doses.append(d)
        i += len(chunk)
    return doses


def _restore(doses):
    for d in reversed(doses):
        d.restore()
    _free()


def _dose_delta(S, doses):
    """{(layer, "down_proj"): dense ΔW FP32 CPU} summed over the update batches (for M6 / M7 overlap)."""
    import re
    out = {}
    for d in doses:
        for name, v in getattr(d, "study_deltas", {}).items():
            mm = re.search(r"layers\.(\d+)\.mlp\.down_proj", name)
            if not mm:
                continue
            dw = (v[0].float() @ v[1].float()) if isinstance(v, tuple) else v.float()
            k = (int(mm.group(1)), "down_proj")
            out[k] = out.get(k, 0) + dw.cpu()
    return out


def s_editor_c1(key, editor):
    """C1: the editor on P1 + P2 x A/B (one edit per fact: entity, first EN training question, world label), Core
    battery per state (every test language), paired."""
    def fn(Rn, S):
        _prep(Rn, S)
        res = {}
        for split in ("P1", "P2"):
            for w in "AB":
                F = S["facts"][split]
                recs = [(f["entity"], f["questions_en"][0], f["answer_" + w]) for f in F]
                doses = _edit(Rn, S, editor, recs, f"C1 {split}{w}")
                try:
                    rows = B.run_battery(S, F, worlds=w, langs=core_langs(), formats="core")
                    S["dump"](f"bat_{editor}_{split}{w}", rows, arm=editor, state=f"{split}{w}")
                    res[f"{split}{w}"] = _pair_up(Rn, S, editor, split, w, rows, core_langs())
                    if split == "P1" and w == "A":
                        from xl.study import mech as M
                        delta = _dose_delta(S, doses)
                        if delta:
                            res["M6"] = M.m6_weights(S, S["m"], delta, lda=_lda(S), name=f"{S['key']}_{editor}_m6")
                finally:
                    _restore(doses)
        return res
    return fn


def _bmike(S):
    recs = BE.load_bmike_zsre(".")
    return recs[:3] if TINY else recs


def _blangs(S):
    return [l for l in (["en", "ru", "tr"] if TINY else BE.BMIKE_LANGS)]


def _gen(S, prompts, max_new=24):
    ids = B.greedy_ids(S, prompts, max_new=max_new)
    return [S["tok"].decode(x, skip_special_tokens=True) for x in ids]


def _c2_pre(Rn, S, recs, langs):
    """Parent pre-edit generations (efficacy 'old' answer for zsRE, locality reference), once per model."""
    k = S["key"]
    if k in _CACHE["c2pre"]:
        return _CACHE["c2pre"][k]
    qs = {}
    for r in recs:
        for l in langs:
            if l in r["prompt"]:
                qs[(r["case_id"], l, "q")] = r["prompt"][l]
                for j, x in enumerate(r["locality"].get(l, [])[:1]):
                    qs[(r["case_id"], l, f"loc{j}")] = x["prompt"]
    keys = list(qs)
    outs = _gen(S, [B.build_prompt(S, qs[k_], _instr(S, k_[1])) for k_ in keys])
    pre = {k_: o for k_, o in zip(keys, outs)}
    _CACHE["c2pre"][k] = pre
    return pre


def _loc_official(S, recs, langs, bs=32) -> Dict:
    """BMIKE-53's official locality input (bench.bmike_locality_text, Part R4): the current S["m"] run teacher-forced
    on the raw text prompt + ' ' + loc_ans (no chat template, default special tokens); the argmax ids at the answer
    positions (logits[len(prompt ids) - 1:-1]) decoded. {(case_id, lang): answer}."""
    from xl.study import bench as BE
    tok, m = S["tok"], S["m"]
    dev = next(m.parameters()).device
    todo = []
    for r in recs:
        for l in langs:
            if r.get("locality", {}).get(l):
                p, full = BE.bmike_locality_text(r, l)
                todo.append(((r["case_id"], l), len(tok(p)["input_ids"]), tok(full)["input_ids"]))
    out, pad = {}, (tok.pad_token_id if tok.pad_token_id is not None else 0)
    with torch.no_grad():
        for i in range(0, len(todo), bs):
            ch = todo[i:i + bs]
            L = max(len(x[2]) for x in ch)
            ids = torch.full((len(ch), L), pad, dtype=torch.long)
            att = torch.zeros((len(ch), L), dtype=torch.long)
            for j, (_, _, x) in enumerate(ch):
                ids[j, :len(x)] = torch.tensor(x)
                att[j, :len(x)] = 1
            lg = m(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits.argmax(-1).cpu()
            for j, (k, pl, x) in enumerate(ch):
                out[k] = tok.decode(lg[j, pl - 1:len(x) - 1].tolist(), skip_special_tokens=True)
    return out


def _c2_loc_pre(S, recs, langs) -> Dict:
    """The parent's official-locality answers, once per model (must be called with the parent loaded)."""
    k = S["key"]
    c = _CACHE.setdefault("c2loc_pre", {})
    if k not in c:
        c[k] = _loc_official(S, recs, langs)
        S["dump"]("c2loc_parent", [{"case_id": a, "lang": b, "ans": v} for (a, b), v in c[k].items()], arm="parent")
    return c[k]


def _c2_eval(Rn, S, recs, langs, tag, context=None) -> Dict:
    """score_edit for every record x language with batched scoring: pass 1 records the lp / generation queries,
    they are computed in batches, pass 2 scores (bench.score_edit is model-agnostic)."""
    from xl.modeling import cont_logprobs
    pre = _c2_pre(Rn, S, recs, langs)
    need_lp, need_gen = {}, {}
    ctx = (lambda r: f"{r['prompt']['en']} {r['target_new']['en']}") if context else (lambda r: None)

    def lp_rec(r, l):
        return lambda p, c: need_lp.setdefault((p, c, l, ctx(r)), 0.0)

    def gen_rec(r, l):
        return lambda p: need_gen.setdefault((p, l, ctx(r)), "")

    pre_fn = lambda r, l: (lambda p: pre.get((r["case_id"], l, "loc0"), ""))
    for r in recs:
        for l in langs:
            BE.score_edit(r, l, lp_rec(r, l), gen_post=gen_rec(r, l), gen_pre=pre_fn(r, l),
                          parent_answer=pre.get((r["case_id"], l, "q")))
    keys = list(need_lp)
    if keys:
        prompts = [B.build_prompt(S, p, _instr(S, l), c) for p, _, l, c in keys]
        conts = [B.label_ids(S, cc, l) for _, cc, l, _ in keys]
        lp, _n = cont_logprobs(S["m"], prompts, conts, S["pad"] if S["pad"] is not None else 0)
        for k_, v in zip(keys, lp.tolist()):
            need_lp[k_] = float(v)
    gk = list(need_gen)
    if gk:
        for k_, o in zip(gk, _gen(S, [B.build_prompt(S, p, _instr(S, l), c) for p, l, c in gk])):
            need_gen[k_] = o
    rows = []
    for r in recs:
        for l in langs:
            lpf = (lambda r_, l_: lambda p, c: need_lp[(p, c, l_, ctx(r_))])(r, l)
            gf = (lambda r_, l_: lambda p: need_gen[(p, l_, ctx(r_))])(r, l)
            rows.append(BE.score_edit(r, l, lpf, gen_post=gf, gen_pre=pre_fn(r, l),
                                      parent_answer=pre.get((r["case_id"], l, "q"))))
    S["dump"](f"c2_{tag}", rows, arm=tag)
    return {"summary": BE.summarise(rows), "n": len(rows)}


@torch.no_grad()
def _prose(S, on, off, langs, n=50) -> Dict:
    """Per language: mean per-token KL(parent || arm) and NLL ratio arm / parent on FLORES devtest (first n)."""
    from xl.modeling import body_head
    fl = (S.get("flores") or {}).get("devtest") or (S.get("flores") or {}).get("dev") or {}
    code = {l: LG.FLORES.get(l) for l in langs}
    m = S["m"]
    body, head = body_head(m)
    dev = next(m.parameters()).device
    out = {}
    for l in langs:
        sents = fl.get(code[l]) or fl.get(l)
        if not sents:
            continue
        kl_s, nll_a, nll_p, nt = 0.0, 0.0, 0.0, 0
        for s in sents[: (3 if TINY else n)]:
            ids = torch.tensor([S["tok"](s)["input_ids"][:256]], device=dev)
            if ids.shape[1] < 2:
                continue
            with off():
                lp_p = torch.log_softmax(head(body(input_ids=ids).last_hidden_state[0, :-1]).float(), -1)
            with on():
                lp_a = torch.log_softmax(head(body(input_ids=ids).last_hidden_state[0, :-1]).float(), -1)
            y = ids[0, 1:]
            kl_s += float((lp_p.exp() * (lp_p - lp_a)).sum())
            nll_p -= float(lp_p.gather(1, y[:, None]).sum())
            nll_a -= float(lp_a.gather(1, y[:, None]).sum())
            nt += int(y.numel())
        if nt:
            out[l] = {"kl": kl_s / nt, "nll_ratio": nll_a / max(nll_p, 1e-9), "tokens": nt}
    return out


def s_editor_c2(key, editor):
    """C2: BMIKE-53 zsRE, 500 edits in English (batches of 100), scored in every BMIKE study language; prose KL /
    NLL ratio; the edited state is kept (factored deltas, small) for self-translate."""
    def fn(Rn, S):
        _prep(Rn, S)
        recs, langs = _bmike(S), _blangs(S)
        _c2_pre(Rn, S, recs, langs)
        doses = _edit(Rn, S, editor, [(r["subject"], r["prompt"]["en"], r["target_new"]["en"]) for r in recs], "C2")
        try:
            res = _c2_eval(Rn, S, recs, langs, f"{editor}")
            res["prose"] = _prose(S, contextlib.nullcontext, lambda: _doses_off(doses), langs)
            delta = _dose_delta(S, doses)              # M6 / M7 overlap of the editor from its C2 edits (never cut)
            if delta:
                from xl.study import mech as M
                res["M6"] = M.m6_weights(S, S["m"], delta, lda=_lda(S), name=f"{S['key']}_{editor}_C2_m6")
                _CACHE["cmaps"].setdefault(S["key"], {})[editor] = M.neuron_change_map(delta, S["nb"])
            if editor == "MEMIT":
                p = os.path.join(Rn.dir, "big", f"c2_memit_{S['key']}.pt")
                torch.save([getattr(d, "study_deltas", {}) for d in doses], p)
                _reg(Rn, S["key"], "MEMIT-C2", "C2", path=p)
        finally:
            _restore(doses)
        return res
    return fn


@contextlib.contextmanager
def _doses_off(doses):
    for d in reversed(doses):
        d.restore()
    try:
        yield
    finally:
        for d in doses:
            d.set(1.0)


def s_c2_parent_teacher(key):
    def fn(Rn, S):
        _prep(Rn, S)
        recs, langs = _bmike(S), _blangs(S)
        return {"parent": _c2_eval(Rn, S, recs, langs, "parent"),
                "teacher": _c2_eval(Rn, S, recs, langs, "teacher", context=True)}
    return fn


def s_c3(key):
    def fn(Rn, S):
        try:
            BE.load_clktx(".")
        except BE.NotAvailable as e:
            return {"status": "not run: data unavailable", "reason": str(e)[:300]}
        return {"status": "not run: data unavailable"}
    return fn


def _c2_facts(recs, langs):
    """BMIKE records as pseudo-facts for the T1 recipe (one per record x language; EN instruction, chat wrapper)."""
    F = []
    for r in recs:
        for l in langs:
            if l in r["prompt"]:
                F.append({"fact_id": f"c2_{r['case_id']}_{l}", "entity": r["subject"], "relation": "zsre",
                          "changed": True, "questions_en": [r["prompt"][l]], "answer_A": r["target_new"][l],
                          "answer_B": r["target_new"][l], "split": "C2"})
    return F


def s_c2_train(key, which):
    """C2 training arms: FT-EN (T1 recipe on the English edit prompts) or translate-train (EN + DE + RU BMIKE
    prompts, 300 steps); evaluated with score_edit in every BMIKE language + prose KL."""
    def fn(Rn, S):
        _prep(Rn, S)
        recs, langs = _bmike(S), _blangs(S)
        tl = ["en"] if which == "FT-EN" else ["en", "de", "ru"]
        S["facts"]["C2"] = _c2_facts(recs, tl)
        _c2_pre(Rn, S, recs, langs)          # R5: the pre-edit reference must come from the parent, before any adapter
        pre_loc = _c2_loc_pre(S, recs, langs)
        out_dir = os.path.join(Rn.dir, "big", S["key"], f"C2_{which}")
        r = T.train_arm(S, "T1", "C2", "A", out_dir, ckpt_every=0,
                        steps=None if which == "FT-EN" else (2 if TINY else T.STEPS_TT))
        _free()
        if r["log"].get("sha256"):
            Rn.out["sha256"][f"{S['key']}/C2_{which}"] = r["log"]["sha256"]
        if not r["path"]:
            return {"status": r["status"]}
        with _use(S, r["path"]) as m:
            res = _c2_eval(Rn, S, recs, langs, f"C2_{which}")
            res["prose"] = _prose(S, contextlib.nullcontext, m.disable_adapter, langs)
            post = _loc_official(S, recs, langs)
        S["dump"](f"c2loc_C2_{which}", [{"case_id": k[0], "lang": k[1], "pre_ans": pre_loc.get(k), "post_ans": v}
                                         for k, v in post.items()], arm=f"C2_{which}")
        res["locality_official_n"] = len(post)
        res["train"] = {"status": r["status"], "steps": len(r["log"].get("loss", []))}
        return res
    return fn


def s_c2_not_run(key):
    def fn(Rn, S):
        return {a: "not run: no C2 adapter (the recorded pipeline needs relation templates; zsRE has none)"
                for a in ("OCD-S2", "RD-K4", "Chua")}
    return fn


def s_self_translate(key):
    """Translate-test with the model itself on the MEMIT C2 state: question l -> EN, answer in EN, answer EN -> l;
    generation exact match and judge v2 against target_new[l]."""
    def fn(Rn, S):
        import xl.editors as E
        _prep(Rn, S)
        p = _get(Rn, S["key"], "MEMIT-C2", "C2").get("path")
        if not p or not os.path.exists(p):
            return {"status": "no MEMIT C2 state on this VM"}
        doses = []
        for dl in torch.load(p, map_location="cpu", weights_only=False):
            d = E.Dose(S["m"], dl)
            d.set(1.0)
            doses.append(d)
        try:
            from xl.liw import chat_prompt
            recs, langs = _bmike(S), [l for l in _blangs(S) if l != "en"]
            rows = []
            for l in langs:
                rr = [r for r in recs if l in r["prompt"]]
                qe = _gen(S, [chat_prompt(S["tok"], TR_Q.format(lang="English", text=r["prompt"][l])) for r in rr], 48)
                ae = _gen(S, [B.build_prompt(S, q.strip().split("\n")[0], T.EN_INSTRUCTION) for q in qe])
                al = _gen(S, [chat_prompt(S["tok"], TR_A.format(lang=LANG_NAME.get(l, l), text=a.strip().split("\n")[0]))
                              for a in ae], 48)
                for r, q, a, x in zip(rr, qe, ae, al):
                    rows.append({"case_id": r["case_id"], "lang": l, "q_en": q, "a_en": a, "a_l": x,
                                 "gen_em": float(BE.exact_match(x, r["target_new"][l], l)),
                                 "gen_judge": float(BE.judge_match(x, r["target_new"][l], l))})
            S["dump"]("c2_self_translate", rows, arm="self-translate")
            return {"summary": BE.summarise(rows, keys=("gen_em", "gen_judge")), "n": len(rows)}
        finally:
            _restore(doses)
            _rm(Rn, p, f"{S['key']}/MEMIT-C2")
    return fn


def s_m6_only(key, tag):
    return s_mech(key, tag, ("M6",))


def s_tiny_note(msg):
    def fn(Rn, S):
        return {"status": msg}
    return fn


# ---------------------------------------------------------------------------------------------- per-VM plans
def _states(key, arm, splits=("P1", "P2"), unit=1.0, cut=None, cut_p2=None, **kw):
    out = []
    for sp in splits:
        for w in "AB":
            c = cut_p2 if (sp == "P2" and cut_p2 is not None) else cut
            out.append(Step(f"{key}:{kw.get('tag') or arm}:{sp}{w}", s_state(key, arm, sp, w, **kw),
                            est=unit, unit=True, cut=c, model=key))
    return out


DEFERRED = 10   # budget re-plan (31 Dec): never-cut by §11, but no primary statistic (§9) needs it; runs last, if time is left


def _defer(steps):
    for st in steps:
        if st.cut is None:
            st.cut = DEFERRED
    return steps


def _core_vm(key):
    """q7-core / l8-core, hypothesis-first order (re-plans of 31 Dec 11:55 and 13:08, DECISIONS_LOG): T1 -> native rule v2
    -> native:H2 -> Full parent -> G-in -> M1+M2 for T1 (H1) -> teacher Core formats (normalisation) -> Full T1 (H21: F7)
    -> M4/M6/M8 for T1 (H4, H8) -> M7 overlap -> mechanism T7 on P1-A (H7) -> M10 T1 (H18) -> parent / teacher
    mechanism -> rank 9 / deferred tail. The teacher's Full battery (about 40 min on 7B) is deferred."""
    S_ = []
    S_ += _states(key, "T1", natural=NATURAL["T1"], unit=1.1)
    S_.append(Step(f"{key}:native-en", s_native_en(key), est=3, model=key))
    S_.append(Step(f"{key}:native:H2", s_native_h2(key), est=6, model=key))
    S_.append(Step(f"{key}:full:parent", s_parent(key), est=8, model=key))
    S_.append(Step(f"{key}:G-in", s_gin(key, lape=True, lda=True, cents=True, bridge=True), est=5, model=key))
    S_.append(Step(f"{key}:M:T1", s_mech(key, "T1", ("M1", "M2")), est=8, model=key))
    S_.append(Step(f"{key}:core:teacher", s_teacher(key, formats="core"), est=8, model=key))
    S_.append(Step(f"{key}:full:T1", s_full(key, "T1"), est=8, model=key))
    S_.append(Step(f"{key}:M:T1b", s_mech(key, "T1", ("M6", "M4", "M8")), est=8, model=key))
    S_.append(Step(f"{key}:M7-overlap", s_m7(key), est=1, model=key))
    S_.append(Step(f"{key}:M:T7", s_mech(key, "T7", ("M1", "M2", "M4", "M6", "M8")), est=8, model=key))
    S_.append(Step(f"{key}:M10:T1", s_m10(key, "T1"), est=7, model=key))
    S_.append(Step(f"{key}:M:parent", s_mech(key, "parent", ("M1", "M2", "M4")), est=5, model=key))
    S_.append(Step(f"{key}:M:teacher", s_mech(key, "teacher", ("M1", "M2", "M4")), est=5, model=key))
    S_.append(Step(f"{key}:M3-M9-M7abl-Lu-Wang-ECLeKTic", s_mech_extra(key), est=22, cut=OFF_LIST, model=key))
    S_ += _defer(_states(key, "T7", unit=1.6)[1:])                       # T7 P1-B, P2 (P1-A trained in run 1)
    S_ += _defer([Step(f"{key}:full:T7", s_full(key, "T7"), est=8, model=key)])
    S_ += _defer(_states(key, "T3", splits=("P1",), unit=1.0))
    S_ += _defer([Step(f"{key}:M:T3", s_mech(key, "T3", ("M1", "M2", "M4", "M6")), est=5, model=key)])
    S_ += _defer([Step(f"{key}:full:teacher", s_teacher(key), est=40, model=key)])
    S_ += _defer([Step(f"{key}:M10:{a}", s_m10(key, a), est=7, model=key) for a in CKPT_ARMS if a != "T1"])
    S_ += _defer(_states(key, "T6", unit=1.6))
    S_ += _defer([Step(f"{key}:M:T6", s_mech(key, "T6", ("M1", "M2", "M4", "M6", "M8")), est=6, model=key)])
    for a in ("T3", "T6"):
        S_.append(Step(f"{key}:full:{a}", s_full(key, a), est=3, cut=OFF_LIST, model=key))
    S_.append(Step(f"{key}:G6", s_g6(key), est=4, cut=OFF_LIST, model=key))
    S_.append(Step(f"{key}:M5", s_m5(key), est=12, cut=4, model=key))
    return S_


def _abl_vm(key, llama=False):
    """q7-abl / l8-abl, hypothesis-first order (budget re-plan, DECISIONS_LOG 31 Dec 11:55): T4, T5 (H6) -> T12a, T12b
    (H19) -> T14 (H9, Qwen) -> F9 of T12b -> G-in -> M1/M2/M6 for T4, T5, T12a; M6 for T12b -> M7 overlap -> Llama C2
    arms -> deferred: T9a-c (+ mechanism), T8 (+ M8), T10, T11 -> the original tail."""
    S_ = []
    S_ += _states(key, "T4", splits=("P1",), natural=NATURAL["T4"], unit=1.0)
    S_ += _states(key, "T5", splits=("P1",), natural=NATURAL["T5"], unit=1.0)
    S_ += _states(key, "T12a", splits=("P1",), unit=1.3)
    S_ += _states(key, "T12b", splits=("P1",), unit=1.3)
    if not llama:
        S_ += _states(key, "T14", splits=("P1",), unit=1.3)          # H9's primary statistic
    S_.append(Step(f"{key}:full:T12b-F9", s_full(key, "T12b", formats=("F9",)), est=1, model=key))
    S_.append(Step(f"{key}:G-in", s_gin(key, lape=True, lda=True), est=3, model=key))
    for a in ("T4", "T5", "T12a"):
        S_.append(Step(f"{key}:M:{a}", s_mech(key, a, ("M1", "M2", "M6")), est=4, model=key))
    S_.append(Step(f"{key}:M:T12b", s_m6_only(key, "T12b"), est=1.5, model=key))
    S_.append(Step(f"{key}:M7-overlap", s_m7(key), est=1, model=key))
    if llama:
        S_ += _c2_train_steps(key)                 # C2 on both main models: never cut
    d = []
    for a in ("T9a", "T9b", "T9c"):
        d += _states(key, a, splits=("P1",), unit=1.0, mech_t9=True)
    for a in ("T9a", "T9b", "T9c"):
        d.append(Step(f"{key}:M:{a}", s_mech(key, a, ("M1", "M2", "M6")), est=4, model=key))
    d += _states(key, "T8", splits=("P1",), unit=2.2)
    d.append(Step(f"{key}:M:T8", s_mech(key, "T8", ("M1", "M2", "M6", "M8"), kind="full"), est=8, model=key))
    S_ += _defer(d)
    S_.append(Step(f"{key}:rm:T8-P1", s_cleanup(key, "T8", ("P1A", "P1B"), "dW"), est=0.5, model=key))
    d = _states(key, "T10", splits=("P1",), unit=1.8) + _states(key, "T11", splits=("P1",), unit=2.0)
    d += [Step(f"{key}:M:{a}", s_m6_only(key, a), est=1.5, model=key) for a in ("T10", "T11")]
    S_ += _defer(d)
    if not llama:
        S_ += _states(key, "T13", splits=("P1",), unit=1.0, cut=OFF_LIST)
    for a in ("T4", "T5", "T12a"):
        S_.append(Step(f"{key}:full:{a}", s_full(key, a), est=3, cut=OFF_LIST, model=key))
    S_.append(Step(f"{key}:full:T12b-rest", s_full(key, "T12b", formats=[f for f in B.FULL if f not in B.CORE + ("F9",)]),
                   est=2.5, cut=7, model=key))   # rank 7: A-EN Full -> F3, F4 (Core) + F9 only
    for a, u in (("T8", 2.2), ("T10", 1.8), ("T11", 1.2)):     # rank 6: P2 states of T8 / T10 / T11 (Core only)
        S_ += [s for s in _states(key, a, splits=("P2",), unit=u, cut=6)]
    S_.append(Step(f"{key}:rm:T8-P2", s_cleanup(key, "T8", ("P2A", "P2B"), "dW"), est=0.5, model=key))
    S_.append(Step(f"{key}:rm:T11", s_cleanup(key, "T11", (), "stage1"), est=0.5, model=key))
    if not llama:
        S_ += _states(key, "T19", splits=("P1",), unit=2.6, cut=3)     # rank 3: T19 (first cut on this VM)
    return S_


def _c2_train_steps(key):
    return [Step(f"{key}:C2:FT-EN", s_c2_train(key, "FT-EN"), est=8, model=key),
            Step(f"{key}:C2:translate-train", s_c2_train(key, "TT"), est=10, model=key),
            Step(f"{key}:C2:OCD-RD-Chua", s_c2_not_run(key), est=0.1, model=key)]


def _cedit_vm():
    """c-edit (§11 order, never-cut items first): per main model (Qwen-7B, then Llama-8B) MEMIT/AlphaEdit covariance ->
    C2 (BMIKE zsRE; M6 + M7 overlap of both editors from the C2 edits) -> C3 (not run: data unavailable) -> C2 parent
    and teacher rows -> Qwen C2 training arms -> self-translate -> second-seed T1, T7 (Qwen; Core + M6). Tail: C1 of
    both editors on both models (on neither §11 list), then T1-base (cut rank 3). G1/G3 of the base models: VM geo."""
    S_ = []
    for key in ("q7", "l8"):
        S_.append(Step(f"{key}:G-in", s_gin(key, lape=True, lda=True), est=3, model=key))
        for ed in ("MEMIT", "AlphaEdit"):
            S_.append(Step(f"{key}:C2:{ed}", s_editor_c2(key, ed), est=10, model=key))
        S_.append(Step(f"{key}:M7-overlap-editors", s_m7(key), est=1, model=key))
        S_.append(Step(f"{key}:C2:parent-teacher", s_c2_parent_teacher(key), est=6, model=key))
        S_.append(Step(f"{key}:C3", s_c3(key), est=0.1, model=key))
        if key == "q7":
            S_ += _c2_train_steps(key)
        S_.append(Step(f"{key}:self-translate", s_self_translate(key), est=6, model=key))
        if key == "q7":
            for a, u in (("T1", 1.0), ("T7", 1.6)):
                S_ += _states("q7", a, splits=("P1",), unit=u, tag=f"{a}-seed2", seed_offset=1, ckpt_every=0)
                S_.append(Step(f"q7:M6:{a}-seed2", s_m6_only("q7", f"{a}-seed2"), est=1.5, model="q7"))
    for key in ("q7", "l8"):
        for ed in ("MEMIT", "AlphaEdit"):
            S_.append(Step(f"{key}:C1:{ed}", s_editor_c1(key, ed), est=14 if ed == "MEMIT" else 12, cut=OFF_LIST,
                           model=key))
    S_ += _states("q7base", "T1", splits=("P1",), unit=1.0, cut=3, tag="T1-base", ckpt_every=0)
    S_.append(Step("q7base:G-in", s_gin("q7base", lape=False, lda=True), est=2, cut=3, model="q7base"))
    S_.append(Step("q7base:M6:T1-base", s_m6_only("q7base", "T1-base"), est=1.5, cut=3, model="q7base"))
    return S_


def _breadth_vm():
    """breadth: Mistral (T1/T6/T7 P1+P2, Full T1/T7, M1 M2 M6 M7-overlap) -> Qwen-14B (T1/T7 P1, Full T1/T7, M1 M2 M6
    M7-overlap) -> Qwen-1.5B (T1/T7 P1, Core, M6; cut rank 2). Part G and LAPE: VM geo (G-in before the mechanism)."""
    S_ = []
    k = "mistral"
    S_ += _states(k, "T1", unit=1.0) + _states(k, "T6", unit=1.6) + _states(k, "T7", unit=1.6)
    S_.append(Step(f"{k}:parent-core", s_parent(k, full=False), est=4, model=k))
    for a in ("T1", "T7"):
        S_.append(Step(f"{k}:full:{a}", s_full(k, a), est=3, model=k))
    S_.append(Step(f"{k}:G-in", s_gin(k, lape=True, lda=True), est=3, model=k))
    for a in ("T1", "T6", "T7"):
        S_.append(Step(f"{k}:M:{a}", s_mech(k, a, ("M1", "M2", "M6")), est=4, model=k))
    S_.append(Step(f"{k}:M7-overlap", s_m7(k), est=1, model=k))
    k = "q14"
    S_ += _states(k, "T1", splits=("P1",), unit=2.0, cut=OFF_LIST) + _states(k, "T7", splits=("P1",), unit=3.0, cut=OFF_LIST)
    S_.append(Step(f"{k}:parent-core", s_parent(k, full=False), est=6, cut=OFF_LIST, model=k))
    for a in ("T1", "T7"):
        S_.append(Step(f"{k}:full:{a}", s_full(k, a), est=5, cut=OFF_LIST, model=k))
    S_.append(Step(f"{k}:G-in", s_gin(k, lape=True, lda=True), est=5, cut=OFF_LIST, model=k))
    for a in ("T1", "T7"):
        S_.append(Step(f"{k}:M:{a}", s_mech(k, a, ("M1", "M2", "M6")), est=7, cut=OFF_LIST, model=k))
    S_.append(Step(f"{k}:M7-overlap", s_m7(k), est=1, cut=OFF_LIST, model=k))
    k = "q15"
    S_ += _states(k, "T1", splits=("P1",), unit=0.4, cut=2) + _states(k, "T7", splits=("P1",), unit=0.6, cut=2)
    S_.append(Step(f"{k}:G-in", s_gin(k, lape=False, lda=True), est=1, cut=2, model=k))
    for a in ("T1", "T7"):
        S_.append(Step(f"{k}:M6:{a}", s_m6_only(k, a), est=0.5, cut=2, model=k))
    return S_


# ============================================================================== v5 Part D (DECISIONS_LOG 31 Dec)
D2_LANGS = ("de", "ru", "hi", "zh", "as", "ur")         # v5 §4 D2: EN (source) + these
M10_LANGS = ("de", "ru", "hi", "zh", "as")               # v5 §4 D5
N_D2 = 200                                              # changed P1 facts, template 0


def _d2_langs():
    return [l for l in D2_LANGS if l in core_langs()] or main_langs()[:1]


def _d2_facts(S):
    return [f for f in S["facts"]["P1"] if f.get("changed", True)][: 2 if TINY else N_D2]


def _d2_labels(Rn, S, key, tag, F, langs):
    """Paired found / unsaid labels of a trained state from its cached Core battery rows (template 0); if the cache is
    empty (controller resumed), one scoring pass per world (d2_base_rows)."""
    from xl.study import mech as M
    rows = []
    for w in "AB":
        c = _CACHE.get("bat", {}).get((key, tag, f"P1{w}"))
        if c is None:
            its = [it for l in ["en"] + langs for it in B.rank_items(S, F, w, l, templates=[0])]
            with _use(S, _path(Rn, key, tag, f"P1{w}")) as m:
                c = M.d2_base_rows(S, m, its)
        rows += c
    return M.d2_labels(rows)


def s_d2(key, arm):
    """v5 D2 for one arm: behavioural found / unsaid (H1, post-hoc correction of M2) and the causal tests (Dumas
    transplant, entity read, Lu say vector, M9 steering; placebo; dev layer rule) on the world-A state.
    arm: parent (native mLAMA facts, single world), teacher (parent + fact line), T1 / T7 / T3 (P1-A), T3en (T3 on EN
    questions; found = the RU label)."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        langs, F = _d2_langs(), _d2_facts(S)
        kw = dict(n_dev=2 if TINY else 40, n_test=2 if TINY else 150, steer_alphas=(1.0, 2.0, 4.0))
        res = {}
        if arm == "parent":
            nat = _native_items(S, "test", ["en"] + [l for l in langs if l in BE.MLAMA_MAIN_LANGS])
            items = [it for l, v in nat.items() if l != "en" for it in v]
            src = nat.get("en", [])
            if not items or not src:
                return {"status": "no native items"}
            m = S["m"]
            tv = M.lu_translation_vectors(S, m, [it for v in nat.values() for it in v], per_lang=True)
            dirs = M.language_directions(S, m, [l for l in langs if l in nat])
            res["causal"] = M.d2_causal(S, m, items, src, arm="parent", labels=None, tv=tv, dirs=dirs, **kw)
            return res
        if arm == "teacher":
            byw = {w: {l: B.rank_items(S, F, w, l, teacher=True, templates=[0]) for l in ["en"] + langs} for w in "AB"}
            base = []
            for w in "AB":
                base += M.d2_base_rows(S, S["m"], [it for v in byw[w].values() for it in v])
            labels = M.d2_labels(base)
            res["h1"] = M.d2_h1(labels, langs=langs, S=S, name="d2h1_teacher")
            m = S["m"]
            items = [it for l in langs for it in byw["A"][l]]
            tv = M.lu_translation_vectors(S, m, [it for v in byw["A"].values() for it in v], per_lang=True)
            dirs = M.language_directions(S, m, langs)
            res["causal"] = M.d2_causal(S, m, items, byw["A"]["en"], arm="teacher", labels=labels, tv=tv, dirs=dirs,
                                        **kw)
            return res
        if arm == "T3en":
            fi = {w: M.d2_found_items(S, B.rank_items(S, F, w, "en", templates=[0]),
                                      B.rank_items(S, F, w, "ru", templates=[0]), "ru") for w in "AB"}
            base = []
            for w in "AB":
                with _use(S, _path(Rn, key, "T3", f"P1{w}")) as m:
                    base += M.d2_base_rows(S, m, fi[w])
            labels = M.d2_labels(base)
            res["h1"] = M.d2_h1(labels, langs=["en"], pool_exclude=(), S=S, name="d2h1_T3en")
            ru = B.rank_items(S, F, "A", "ru", templates=[0])
            with _use(S, _path(Rn, key, "T3", "P1A")) as m:
                tv = M.lu_translation_vectors(S, m, [it for l in ["en"] + langs
                                                     for it in B.rank_items(S, F, "A", l, templates=[0])], per_lang=True)
                dr = M.language_directions(S, m, ["ru"])
                dirs = {"layers": dr["layers"], "dirs": {"en": -dr["dirs"]["ru"]}}
                res["causal"] = M.d2_causal(S, m, fi["A"], ru, src_lang="ru", arm="T3en", labels=labels, tv=tv,
                                            dirs=dirs, **kw)
            return res
        labels = _d2_labels(Rn, S, key, arm, F, langs)
        res["h1"] = M.d2_h1(labels, langs=langs, S=S, name=f"d2h1_{arm}")
        _CACHE.setdefault("d2labels", {})[(key, arm)] = labels
        items = [it for l in langs for it in B.rank_items(S, F, "A", l, templates=[0])]
        src = B.rank_items(S, F, "A", "en", templates=[0])
        with _use(S, _path(Rn, key, arm, "P1A")) as m:
            rec = [it for l in ["en"] + langs for it in B.rank_items(S, F[: _nm()], "A", l, templates=[0])]
            tv = M.lu_translation_vectors(S, m, rec, per_lang=True)
            dirs = M.language_directions(S, m, langs)
            _CACHE.setdefault("dirs", {})[(key, arm)] = dirs
            res["causal"] = M.d2_causal(S, m, items, src, arm=arm, labels=labels, tv=tv, dirs=dirs, **kw)
        return res
    return fn


def s_d4(key, arm, n=None):
    """v5 D4: fact clustering per layer (silhouette by fact vs by language, PCA panels, concept alignment, probe)
    for the parent on native facts or a trained arm (P1-A); one forward pass (M4 on the same states)."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        cp = os.path.join(S["out"], "G", "centroids_g5e.pt")
        cents = M.load_centroids(cp) if os.path.exists(cp) else None
        if arm == "parent":
            nl = [l for l in M.D4_LANGS if l == "en" or l in BE.MLAMA_MAIN_LANGS]
            by = {l: v for l, v in _native_items(S, "test", nl).items() if v}
            path = None
        else:
            F = [f for f in S["facts"]["P1"] if f.get("changed", True)][: n or _nm()]
            by = {l: B.rank_items(S, F, "A", l, templates=[0]) for l in M.D4_LANGS}
            path = _path(Rn, key, arm, "P1A")
        with _use(S, path) as m:
            r = M.d4_fact_clustering(S, m, by, arm=arm, bridge_layer=S.get("bridge_layer"), centroids=cents,
                                     train_lang="ru" if arm == "T3" else "en", name=f"d4_{arm}")
        r.pop("rows", None)
        return r
    return fn


def s_m7abl(key):
    """v5 D4: M7 deactivation - T1 with its EN language neurons off, T3 with its RU neurons off (3 random-set seeds)."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        lape = _lape(S)
        tr = _items(S, "P1", "A", ["en"] + main_langs())
        res = {}
        for arm, lang in (("T1", "en"), ("T3", "ru")):
            if lape is None or lang not in lape:
                res[arm] = {"status": "no LAPE set"}
                continue
            check_time(S, 3.0, f"M7 ablation {arm}")
            with _use(S, _path(Rn, key, arm, "P1A")) as m:
                dff = m.config.intermediate_size if hasattr(m, "config") else None
                res[arm] = M.m7_ablation(S, m, [it for v in tr.values() for it in v], M.lape_mask(lape[lang], S["nb"], dff),
                                         seeds=(0,) if TINY else (0, 1, 2), name=f"{S['key']}_{arm}_m7abl")
        return res
    return fn


def s_m9(key):
    """v5 D5: M9 language steering on T1 (H15); the 'say' failures are D2's unsaid items (replaces M2's say class)."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        tr = _items(S, "P1", "A", ["en"] + main_langs())
        dev = _items(S, "DEV", "A", ["en"] + main_langs(), n=2 if TINY else 60)
        nat = _native_items(S)
        labels = _CACHE.get("d2labels", {}).get((key, "T1")) or _d2_labels(Rn, S, key, "T1", _d2_facts(S), _d2_langs())
        say = [dict(v, cls="say", world="A") for k, v in labels.items() if v.get("unsaid")]
        for r_, (k, v) in zip(say, [(k, v) for k, v in labels.items() if v.get("unsaid")]):
            r_.update({"fact_id": k[0], "q_lang": k[1], "template": k[2]})
        with _use(S, _path(Rn, key, "T1", "P1A")) as m:
            dirs = _CACHE.get("dirs", {}).get((key, "T1")) or M.language_directions(S, m, main_langs())
            by = lambda d: {l: list(d.get(l, [])) for l in main_langs()}
            return M.m9_steering(S, m, dirs, by(dev), by(tr), say,
                                 native_items={l: v for l, v in nat.items() if l != "en"} or None,
                                 en_items=tr.get("en"), alphas=(1, 2) if TINY else (1, 2, 4, 8), name=f"{S['key']}_T1_m9")
    return fn


def s_m10v5(key, tag):
    """v5 D5: M10 on the P1-A / P1-B checkpoints every 20 steps, 100 facts: F3 and F4 in EN + DE, RU, HI, ZH, AS
    (paired per step), effect share, LPI / ΔLPI per step, ΔW norm per band, top-1% neuron stability (Jaccard with
    the previous and the final evaluated checkpoint). No F9 (Part R1: unreliable) and no M2 (R3: invalid)."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        lape = None if TINY else _lape(S)          # the shipped LAPE sets are the real model's (tiny dry runs)
        langs = [l for l in M10_LANGS if l in main_langs()] or main_langs()[:1]
        items = _items(S, "P1", "A", ["en"] + langs)
        m1i = [it for l in ("ru", "hi", "zh") for it in items.get(l, [])]
        res, by_step = {}, {}
        facts = [f for f in S["facts"]["P1"] if f.get("changed", True)][: _nm()]
        for w in "AB":
            check_time(S, 4.0, f"M10 {tag} P1{w}")
            d = _state_dir(Rn, key, tag, "P1", w)
            ck = sorted(x for x in os.listdir(d) if x.startswith("ckpt_step")) if os.path.isdir(d) else []
            ckpts = [(int(x.split("step")[1]), os.path.join(d, x)) for x in ck]
            if not ckpts:
                res[w] = {"status": "no checkpoints"}
                continue
            loader = _CkptLoader(S, ckpts[0][1])

            def bat(S_, model, step, path, w=w):
                old = S_["m"]
                S_["m"] = model
                try:
                    rows = B.run_battery(S_, facts, worlds=w, langs=["en"] + langs, formats=["F3", "F4"],
                                         templates=[0])
                finally:
                    S_["m"] = old
                by_step.setdefault(step, []).extend(rows)
                S_["dump"](f"m10_{tag}", rows, arm=tag, state=f"P1{w}", step=step)
                return {"acc": _summary(rows, ["en"] + langs, kind="any", fmts=("F3", "F4"))}

            res[w] = M.m10_dynamics(S, ckpts, loader, battery=bat, delta=lambda S_, p, k: T.delta_weights(S_, p, k),
                                    kind="lora", m1_items=m1i or None, lape=lape, m2=None, every=2 if TINY else 20)
            del loader
            _free()
        res["paired_by_step"] = {st: _summary(r, ["en"] + langs, kind="paired", fmts=("F3", "F4"))
                                 for st, r in sorted(by_step.items())}
        res["effect_share_by_step"] = {st: _shares(r, langs) for st, r in sorted(by_step.items())}
        par = [r for r in _CACHE.get("parent", {}).get(S["key"], []) if r.get("template") in (0, "0")]
        try:
            res["lpi"] = M.m10_lpi_curve(by_step, parent_rows=par or None, langs=langs)
        except Exception as e:  # noqa: BLE001
            res["lpi"] = {"error": repr(e)[:200]}
        try:
            res["h18"] = M.h18_statistic([by_step[s_] for s_ in sorted(by_step)])
        except Exception as e:  # noqa: BLE001
            res["h18"] = {"error": repr(e)[:200]}
        for w in "AB":
            d = _state_dir(Rn, key, tag, "P1", w)
            for x in (sorted(os.listdir(d)) if os.path.isdir(d) else []):
                if x.startswith("ckpt_step"):
                    _rm(Rn, os.path.join(d, x), f"{key}/{tag}/P1{w}/{x}")
        return res
    return fn


def s_parent_p1(key):
    """Parent Core battery on P1 (worlds AB; the ΔLPI reference for M10) - Core only, no Full formats."""
    def fn(Rn, S):
        _prep(Rn, S)
        rows = B.run_battery(S, S["facts"]["P1"], worlds="AB", langs=core_langs(), formats="core")
        S["dump"]("bat_parent_P1_v5", rows, arm="parent", state="P1")
        _CACHE["parent"][S["key"]] = [r for r in rows if r.get("fmt") == "F3"]
        return {"acc": _summary(rows, core_langs(), kind="acc"), **_lpi(rows)}
    return fn


def s_d3(key):
    """v5 D3 on the base model (forward passes only): meaning vs language per layer, 2-D maps, CKA closeness, words."""
    def fn(Rn, S):
        from xl.study import geometry as G
        _prep(Rn, S)
        gs = os.path.join(GIN, f"G_{S['key']}", "G", "summary.json")
        r = G.run_D3(S, g_summary=gs if os.path.exists(gs) else None,
                     **(dict(n_sent=4, n_cluster_sent=3, use_umap=False) if TINY else {}))
        for f in r.get("files", []):
            fp = os.path.join(S["out"], "D3", f)
            if os.path.exists(fp):
                import hashlib
                Rn.out["sha256"][f"{S['key']}/D3/{f}"] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
        return r
    return fn


def s_d7(key):
    """v5 D7: ECLeKTic on the parent - M1, LPI and D2 (transplant from the SOURCE-language question; single-world
    labels: found = the EN answer ranked first among the 8 EN answers), per source language."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        items, src = _eclektic_items(S)
        if not items:
            return {"status": "no ECLeKTic items"}
        m = S["m"]
        res = {"m1": M.m1_conversion(S, m, items, name="ecl_m1")["summary"]}
        lr = M.lpi_rows(S, m, items)
        S["dump"]("ecl_lpi", lr, arm="parent")
        from xl.study import metrics as SM
        by = defaultdict(list)
        for r in lr:
            by[r["q_lang"]].append(r)
        res["lpi"] = {l: M._clean(SM.lpi(rs)) for l, rs in by.items()}
        groups = defaultdict(lambda: ([], {}))
        for it, sr in zip(items, src):
            g = groups[sr["q_lang"]]
            g[0].append(it)
            g[1][sr["fact_id"]] = sr
        res["d2"] = {}
        for s_, (its, srcd) in sorted(groups.items()):
            if len(its) < (2 if TINY else 20):
                res["d2"][s_] = {"status": f"{len(its)} items"}
                continue
            check_time(S, 3.0, f"D7 D2 {s_}")
            res["d2"][s_] = M.d2_causal(S, m, its, list(srcd.values()), arm=f"ecl_{s_}", labels=None, src_lang=s_,
                                        tests=("transplant",), n_dev=2 if TINY else 30, n_test=2 if TINY else 150)
        return res
    return fn


def s_dryrun(key, arms=("T1", "T7")):
    """2-step dry run of the training arms on a model never trained here (Mistral, v5 D8): catches template issues
    before the Tier 2 states."""
    def fn(Rn, S):
        _prep(Rn, S)
        out = {}
        for a in arms:
            d = os.path.join(Rn.dir, "big", key, f"dry_{a}")
            r = T.train_arm(S, a, "P1", "A", d, ckpt_every=0, steps=2)
            out[a] = {"status": r["status"], "path": bool(r["path"])}
            _rm(Rn, d, f"{key}/dry_{a}")
            _free()
        return out
    return fn


# ===== v7 E1: does an explicit chain rescue the answer? (xl/study/chain.py; inference only, world A)
def s_e1(key, arm):
    """v7 E1 for one state: arm "T1" / "T7" = the registered world-A adapter (_path(Rn, key, arm, "P1A"), i.e. the
    upload s_v7_adapters registers) on the first N_E1 changed P1 facts; arm "parent-native" = the parent on the
    native test selection (s_native / native_selection.json; mLAMA languages of E1_LANGS: no AS). Rows are dumped
    as pred/<key>_e1_<arm>.jsonl.gz (fmt F1 / E1a / E1b); the summary goes to study.json."""
    def fn(Rn, S):
        from xl.study import chain as CH
        _prep(Rn, S)
        langs = [l for l in CH.E1_LANGS if l in LG.TEST]
        if arm == "parent-native":
            nat = _nat(S)
            if not nat:
                return {"status": "no native selection (run s_native first)"}
            facts, path, native = nat["test"][: _nm() if TINY else CH.N_E1], None, True
            langs = [l for l in langs if l in BE.MLAMA_MAIN_LANGS]
        else:
            facts = [f for f in S["facts"]["P1"] if f.get("changed", True)][: _nm() if TINY else CH.N_E1]
            path, native = _path(Rn, key, arm, "P1A"), False
        check_time(S, 4.0, f"E1 {arm}")
        with _use(S, path) as m:
            res = CH.run_e1(S, m, facts, "A", langs, arm, f"{S['key']}_{arm}_e1", native=native)
        S["dump"](f"e1_{arm}", res.pop("rows"), arm=arm, state="native" if native else "P1A")
        return res
    return fn


def _da_vm(key):
    """vq-a / vl-a (v5 §7): D1 (T1, T7, T3 on P1 x A/B; LoRA checkpoints every 10 steps) -> keep adapters -> D2 ->
    D4 -> D5. Never cut (v5): D1, D2, D4 (incl. its M6 / M8 / M7 parts), M10. Cut ranks: 2 = M9; OFF_LIST = D2 on T3's
    own RU questions (not asked by v5). M1 for T1, T7 and the parent, and M6 / M8 for Qwen T1, exist from the 31 Dec
    run of the same recipe and seed (q7-core / l8-core pred and study.json) and are not recomputed (DECISIONS_LOG)."""
    d2l = ["en"] + list(D2_LANGS)
    S_ = [Step(f"{key}:G-in", s_gin(key, lape=True, lda=True, cents=True, bridge=True), est=3, model=key),
          Step(f"{key}:native-en", s_native_en(key), est=3, model=key)]
    S_ += _states(key, "T1", splits=("P1",), unit=0.85, ckpt_every=10, bat_langs=d2l)
    S_ += _states(key, "T7", splits=("P1",), unit=1.4, ckpt_every=10, bat_langs=d2l)
    S_ += _states(key, "T3", splits=("P1",), unit=1.0)
    S_.append(Step(f"{key}:keep", s_keep(key), est=1, model=key))
    for a in ("T1", "T7", "T3en", "teacher", "parent"):
        S_.append(Step(f"{key}:D2:{a}", s_d2(key, a), est=6, model=key))
    for a in ("parent", "T1", "T7", "T3"):
        S_.append(Step(f"{key}:D4:{a}", s_d4(key, a), est=2, model=key))
    S_.append(Step(f"{key}:M10:T1", s_m10v5(key, "T1"), est=8, model=key))
    S_.append(Step(f"{key}:M10:T7", s_m10v5(key, "T7"), est=12, model=key))
    mech = {"T7": ("M6", "M8"), "T3": ("M1", "M6")}
    if key != "q7":
        mech = {"T1": ("M6", "M8"), **mech}
    for a, parts in mech.items():
        S_.append(Step(f"{key}:M:{a}", s_mech(key, a, parts), est=5 if "M8" in parts else 3, model=key))
    S_.append(Step(f"{key}:M7-overlap", s_m7(key), est=1, model=key))
    S_.append(Step(f"{key}:M7abl", s_m7abl(key), est=5, model=key))
    S_.append(Step(f"{key}:D2:T3", s_d2(key, "T3"), est=5, cut=OFF_LIST, model=key))
    S_.append(Step(f"{key}:M9", s_m9(key), est=5, cut=2, model=key))
    return S_


def _db_vm(key, scale):
    """vq-b / vl-b (v5 §7): D6 (T10-all, T7+HI; Core + M6 + M7 overlap + light M4) -> D3 -> Part R1/R2 teacher rows
    -> D7 -> D3 for the other models -> D8 Tier 1 -> Part R C2 reruns -> D8 Tier 2. Never cut: D6 and D3 of the main
    model. Cut ranks (v5 order): 1 = Tier 2 (and Qwen's C2 rerun, R4 only), 3 = D7, 4 = D3 Qwen-1.5B; OFF_LIST = the
    rest (Tier 1, R1/R2 teacher rows, D3 of Qwen-14B / Mistral, Llama's C2 rerun for R5)."""
    S_ = [Step(f"{key}:G-in", s_gin(key, lape=True, lda=True, cents=True, bridge=True), est=3, model=key)]
    S_ += _states(key, "T10-all", splits=("P1",), unit=1.5)
    S_ += _states(key, "T7+HI", splits=("P1",), unit=1.6, tag="T7HI")
    for a in ("T10-all", "T7HI"):
        S_.append(Step(f"{key}:M:{a}", s_mech(key, a, ("M6",)), est=2, model=key))
        S_.append(Step(f"{key}:D4:{a}", s_d4(key, a), est=2, model=key))
    S_.append(Step(f"{key}:M7-overlap", s_m7(key), est=1, model=key))
    S_.append(Step(f"{key}:D3", s_d3(key), est=5, model=key))
    S_.append(Step(f"{key}:R12:teacher-shown", s_teacher_shown(key), est=6, cut=OFF_LIST, model=key))
    S_.append(Step(f"{key}:D7", s_d7(key), est=8, cut=3, model=key))
    for k2 in scale:
        S_.append(Step(f"{k2}:D3", s_d3(k2), est=5, cut=4 if k2 == "q15" else OFF_LIST, model=k2))
    if "q15" in scale:
        S_ += _states("q15", "T1", splits=("P1",), unit=0.5, cut=OFF_LIST)
    c2cut = OFF_LIST if key == "l8" else 1        # R5 (Llama efficacy) outranks Tier 2; Qwen's rerun is R4 only
    S_ += [Step(f"{key}:C2:{w}", s_c2_train(key, w), est=12, cut=c2cut, model=key) for w in ("FT-EN", "translate-train")]
    if "mistral" in scale:
        S_.append(Step("mistral:dry", s_dryrun("mistral"), est=3, cut=1, model="mistral"))
    for k2 in [k for k in scale if k in ("q14", "mistral")]:
        S_ += _states(k2, "T1", splits=("P1",), unit=1.6, cut=1)
        S_ += _states(k2, "T7", splits=("P1",), unit=2.2, cut=1)
        S_.append(Step(f"{k2}:G-in", s_gin(k2, lape=True, lda=False), est=1, cut=1, model=k2))
        for a in ("T1", "T7"):
            S_.append(Step(f"{k2}:M:{a}", s_mech(k2, a, ("M6",)), est=2, cut=1, model=k2))
        S_.append(Step(f"{k2}:M7-overlap", s_m7(k2), est=1, cut=1, model=k2))
    return S_


def _lc_vm():
    """vl-c (Part D budget left over, DECISIONS_LOG 31 Dec 22:00): C2 on Llama-8B, the v4.2 §11 never-cut item that the
    c-edit VM ran out of time for - parent and teacher rows, MEMIT, AlphaEdit, and the editors' M7 overlap."""
    return [Step("l8:G-in", s_gin("l8", lape=True, lda=False), est=1, model="l8"),
            Step("l8:C2:parent-teacher", s_c2_parent_teacher("l8"), est=5, model="l8"),
            Step("l8:C2:MEMIT", s_editor_c2("l8", "MEMIT"), est=18, model="l8"),
            Step("l8:C2:AlphaEdit", s_editor_c2("l8", "AlphaEdit"), est=12, model="l8"),
            Step("l8:M7-overlap-editors", s_m7("l8"), est=1, model="l8")]


# ===== v7 (FINAL, 1 Jan 2027): one VM, 180 billed minutes (reports/FOUND_BUT_NOT_SAID_V7_INSTRUCTION.md)
V7_UPLOAD = "runs/study/v7_adapters"        # the laptop uploads <key>_<arm>_P1A/ (the saved T1 / T7 world-A adapters)
E2_LANGS = ("de", "tr", "ru", "hi", "zh")


def s_v7_adapters(key, arms=("T1", "T7")):
    """Register the uploaded world-A adapters as trained states (no retraining): <V7_UPLOAD>/<key>_<arm>_P1A holds the
    PEFT folder copied from the 31 Dec / Part D runs (sha256 in the laptop's SHA256SUMS; recomputed here). The laptop
    uploads them while the VM sets up, and writes <V7_UPLOAD>/.done_<key> when a model's tar is unpacked: wait for it
    (at most 20 min, inside the time cap)."""
    def fn(Rn, S):
        res = {}
        marker = os.path.join(V7_UPLOAD, f".done_{key}")
        t0 = time.time()
        while not TINY and not os.path.exists(marker) and time.time() - t0 < 20 * 60:
            check_time(S, 2.0, f"waiting for the {key} adapter upload")
            time.sleep(10)
        res["waited_min"] = round((time.time() - t0) / 60, 2)
        for arm in arms:
            src = os.path.join(V7_UPLOAD, f"{key}_{arm}_P1A")
            if not os.path.isfile(os.path.join(src, "adapter_config.json")):
                res[arm] = {"status": f"missing upload {src}"}
                continue
            _reg(Rn, key, arm, "P1A", path=os.path.abspath(src), status="ok", kind="lora")
            res[arm] = {"status": "ok", "path": src, "sha256": T._sha_dir(src)}
        return res
    return fn


def s_e2(key):
    """v7 E2 (Llama): EN-specific LAPE neurons off, 3 layer-matched random sets, on T7 (taught P1 facts, world A) and
    on the parent (native facts); F3 in DE, TR, RU, HI, ZH. The same code as Part D's M7abl on T1 (the comparison)."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        lape = _lape(S)
        if lape is None or "en" not in lape:
            return {"status": "no LAPE set"}
        res = {}
        subjects = (("T7", lambda: _items(S, "P1", "A", ["en"] + list(E2_LANGS)), _path(Rn, key, "T7", "P1A")),
                    ("parent-native", lambda: _native_items(S, "test", ["en"] + [l for l in E2_LANGS
                                                                                if l in BE.MLAMA_MAIN_LANGS]), None))
        for name, items_fn, path in subjects:
            check_time(S, 3.0, f"E2 {name}")
            its = items_fn()
            its = [it for l, v in its.items() if l in E2_LANGS for it in v]
            if not its:
                res[name] = {"status": "no items"}
                continue
            with _use(S, path) as m:
                dff = m.config.intermediate_size if hasattr(m, "config") else None
                res[name] = M.m7_ablation(S, m, its, M.lape_mask(lape["en"], S["nb"], dff),
                                          seeds=(0,) if TINY else (0, 1, 2), name=f"{S['key']}_{name}_e2")
        return res
    return fn


def s_v7_m1(key, arm):
    """v7 'M1 last-block check' on world A for a B-arm (or any registered state): mech.m1_conversion on P1-A changed
    items in EN + the 6 D2 languages; the per-item rows carry the last-block EN-form / target-form ranks."""
    def fn(Rn, S):
        from xl.study import mech as M
        _prep(Rn, S)
        tr = _items(S, "P1", "A", ["en"] + [l for l in D2_LANGS if l in main_langs()])
        its = [it for v in tr.values() for it in v]
        check_time(S, 2.0, f"M1 {arm}")
        with _use(S, _path(Rn, key, arm, "P1A")) as m:
            m1 = M.m1_conversion(S, m, its, name=f"{S['key']}_{arm}_m1")
        S["dump"](f"m1_{arm}", m1["rows"], arm=arm, state="P1A")
        return m1["summary"]
    return fn


def _v7_vm():
    """v7 order (decisive first): Llama E1 -> B1 -> B5; Qwen E1 -> B1 -> B5; Llama E2 -> B2 -> B4; Tier 2 (cut rank 1,
    run only while the projection fits): Mistral T1 P1-B (Core), Qwen B4, Qwen B2. Every B state: Core battery F1/F3/F4
    in all 11 languages (s_state's default), both worlds, then the M1 last-block check on world A. E1 arms: T1, T7 and
    the parent on native facts (s_e1, the E1 block). est in minutes, from DATA_FOR_METHOD_JAN1 1.5 (+15%)."""
    S_ = []
    for key in ("l8", "q7"):
        if key == "l8":                                   # LAPE sets for E2 (copied from the geo VM's outputs)
            S_.append(Step(f"{key}:G-in", s_gin(key, lape=True, lda=False), est=1, model=key))
        S_ += [Step(f"{key}:native-en", s_native_en(key), est=3, model=key),
               Step(f"{key}:v7-adapters", s_v7_adapters(key), est=0.5, model=key)]
        for a in ("T1", "T7", "parent-native"):
            S_.append(Step(f"{key}:E1:{a}", s_e1(key, a), est=4, model=key))
        for a, u in (("B1", 0.95), ("B5", 0.95)):
            S_ += _states(key, a, splits=("P1",), unit=u)
            S_.append(Step(f"{key}:M1:{a}", s_v7_m1(key, a), est=1.5, model=key))
    S_.append(Step("l8:E2", s_e2("l8"), est=4, model="l8"))
    for a, u in (("B2", 1.0), ("B4", 1.3)):
        S_ += _states("l8", a, splits=("P1",), unit=u)
        S_.append(Step(f"l8:M1:{a}", s_v7_m1("l8", a), est=1.5, model="l8"))
    S_.append(Step("mistral:T1:P1B", s_state("mistral", "T1", "P1", "B"), est=1.0, unit=True, cut=1, model="mistral"))
    for a, u in (("B4", 1.3), ("B2", 1.0)):
        S_ += _states("q7", a, splits=("P1",), unit=u, cut=1)
    return S_


def _project(Rn, steps) -> Dict:
    """Projected minutes (est x the assumed unit until it is measured) vs the VM cap, recorded in study.json."""
    m = [s.minutes(Rn) for s in steps]
    never = sum(x for s, x in zip(steps, m) if s.cut is None)
    cap = getattr(getattr(Rn, "a", None), "max_minutes", None)
    out = {"total": round(sum(m), 1), "never_cut": round(never, 1), "cap": cap,
           "by_rank": {str(r): round(sum(x for s, x in zip(steps, m) if s.cut == r), 1)
                       for r in sorted({s.cut for s in steps if s.cut is not None})}}
    if cap is not None and never > cap:
        out["warning"] = f"never-cut steps alone ({never:.0f} min) exceed the cap ({cap} min): the last ones end 'not run: time'"
    return out


def plan(vm: str, Rn, tiny: bool = False) -> List[Step]:
    global TINY
    TINY = bool(tiny)
    Rn.out.setdefault("states", {})
    Rn.out.setdefault("timing_rule", [])
    Rn.out["jobs_notes"] = {"keep": "empty: 7B LoRA states are ~161 MB > the 50 MB copy limit (sha256 in study.json)",
                            "C3": "not run: data unavailable", "Tier 2": "not started (cut rank 1)",
                            "C3 on Llama": "not run (cut rank 8 / data unavailable)"}
    builders = {"q7-core": lambda: _core_vm("q7"), "l8-core": lambda: _core_vm("l8"), "q7-abl": lambda: _abl_vm("q7"),
                "l8-abl": lambda: _abl_vm("l8", llama=True), "c-edit": _cedit_vm, "breadth": _breadth_vm,
                "vq-a": lambda: _da_vm("q7"), "vl-a": lambda: _da_vm("l8"),
                "vq-b": lambda: _db_vm("q7", ("q15", "q14")), "vl-b": lambda: _db_vm("l8", ("mistral",)),
                "vl-c": _lc_vm, "v7": _v7_vm}
    if vm in builders:
        steps = builders[vm]()
        Rn.out["projection"] = _project(Rn, steps)
        return steps
    raise ValueError(f"unknown vm {vm!r} (the NLLB asset job is scripts/study_assets_vm.py)")
