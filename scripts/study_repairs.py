"""Part R repairs (owner instruction v5 §1): R1, R2, R4, R5 and R6 from the saved per-item files (laptop, CPU only).

Usage: python scripts/study_repairs.py [--out ../../xl_out/study/repairs/repairs.json] [--no-tokenizers]

Reads xl_out/study/<vm>/x/runs/study/<vm>/pred/*.jsonl.gz and the VMs' study*.json (read only) and writes
repairs.json. Every repaired definition is reported twice (v5 "Changes after results"): the original as run and the
corrected version, labelled "post-hoc correction" with the reason. Aggregation, pairing, chance and the
entity-clustered bootstrap (2,000 draws, seed 270129) are xl.study.metrics'. With the tokenizer checks on, only the
local Hugging Face cache is read (tokenizer.json / tokenizer_config.json; nothing is downloaded here).

  R1  F9 yes/no: contrastive scoring (an item is right if the yes-minus-no margin is larger for this world's answer
      than for the other world's answer), paired as before. Acceptance: teacher F9 in English >= 85%.
  R2  F5-F7 shown options: digit token ids, prompt end, rotation balance; content-free calibration (Zhao et al.,
      ICML 2021). Acceptance: teacher F5 in English >= 80%.
  R4  C2 edit locality: ours as run, and BMIKE-53's official measure (xl.study.bench.bmike_f1_em). Acceptance:
      parent locality >= 95%.
  R5  Llama C2 FT-EN efficacy 33% vs generation 98%: cause and fix; generation only until the GPU rerun.
  R6  Qwen T12b paired F1 / F3 / F4 per language, re-paired from the saved rows.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import glob
import gzip
import json
import math
import os
import sys
from collections import Counter, defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, REPO)

from xl.study import bench as BE          # noqa: E402
from xl.study import metrics as MT        # noqa: E402

ROOT = os.path.abspath(os.path.join(REPO, "..", "..", "xl_out", "study"))
OUT = os.path.join(ROOT, "repairs", "repairs.json")
MODELS = {"q7": "Qwen/Qwen2.5-7B-Instruct", "l8": "meta-llama/Llama-3.1-8B-Instruct"}
CORE_VM = {"q7": "q7-core", "l8": "l8-core"}
ABL_VM = {"q7": "q7-abl", "l8": "l8-abl"}
C2_VM = {"q7": "c-edit", "l8": "l8-abl"}
C2_ARMS = ("parent", "teacher", "C2_FT-EN", "C2_TT", "MEMIT", "AlphaEdit")
LANG_ORDER = ["en", "de", "tr", "ru", "hi", "zh", "as", "fr", "es", "ur", "zh-Hant"]
SHOWN = ("F5", "F6", "F7", "F8i", "F8ii")
R1_ACCEPT = 0.85
R2_ACCEPT = 0.80
R4_ACCEPT = 0.95
POST_HOC = "post-hoc correction"

FILES: Dict[str, dict] = {}               # per-file load notes (rows, duplicates)


# ------------------------------------------------------------------ loading (read only)
def pred_path(vm: str, name: str) -> str:
    return os.path.join(ROOT, vm, "x", "runs", "study", vm, "pred", name + ".jsonl.gz")


def bat_key(r: dict) -> tuple:
    return (r.get("fmt"), r.get("fact_id"), r.get("world"), r.get("q_lang"), r.get("template"), r.get("condition"))


def c2_key(r: dict) -> tuple:
    return (r.get("arm"), r.get("case_id"), r.get("lang"))


def _numdiff(a: dict, b: dict) -> float:
    d = 0.0
    for k in set(a) | set(b):
        x, y = a.get(k), b.get(k)
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            if math.isfinite(x) and math.isfinite(y):
                d = max(d, abs(float(x) - float(y)))
    return d


def load_rows(path: str, fmts: Optional[Sequence[str]] = None, key: Callable[[dict], tuple] = bat_key,
              note: Optional[Dict[str, dict]] = None) -> Optional[List[dict]]:
    """Rows of one gzipped JSONL file (optionally only some formats). A key written twice (a step re-run after a
    restart appends) keeps the last-written row; identical / differing duplicates are counted, with the largest
    numeric difference and the number of 'correct' flips, under note[path]."""
    if not os.path.exists(path):
        return None
    pats = [f'"fmt": "{f}"' for f in fmts] if fmts else None
    keyed: Dict[tuple, dict] = {}
    n = same = diff = flips = 0
    maxd = 0.0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if pats is not None and not any(p in line for p in pats):
                continue
            r = json.loads(line)
            if fmts is not None and r.get("fmt") not in fmts:
                continue
            n += 1
            k = key(r)
            if k in keyed:
                o = keyed[k]
                if o == r:
                    same += 1
                else:
                    diff += 1
                    maxd = max(maxd, _numdiff(o, r))
                    flips += int(o.get("correct") != r.get("correct"))
            keyed[k] = r
    nt = FILES if note is None else note
    rel = os.path.relpath(path, ROOT).replace("\\", "/")
    ent = nt.setdefault(rel, {"rows_read": 0, "unique": 0, "dup_identical": 0, "dup_differing": 0,
                              "dup_max_abs_diff": 0.0, "dup_correct_flips": 0, "formats": []})
    ent["rows_read"] += n; ent["unique"] += len(keyed); ent["dup_identical"] += same; ent["dup_differing"] += diff
    ent["dup_max_abs_diff"] = max(ent["dup_max_abs_diff"], maxd); ent["dup_correct_flips"] += flips
    ent["formats"] = sorted(set(ent["formats"]) | set(fmts or ["all"]))
    return list(keyed.values())


def load_pred(vm: str, name: str, fmts: Optional[Sequence[str]] = None, key=bat_key) -> Optional[List[dict]]:
    return load_rows(pred_path(vm, name), fmts, key)


def study_json(vm: str) -> List[Tuple[str, dict]]:
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, vm, "x", "runs", "study", vm, "study*.json"))):
        with open(p, encoding="utf-8") as fh:
            out.append((os.path.basename(p), json.load(fh)))
    return out


def step_status(vm: str, step: str) -> Dict[str, Optional[str]]:
    return {f: (d.get("steps", {}).get(step) or {}).get("status") for f, d in study_json(vm)}


# ------------------------------------------------------------------ cells (xl.study.metrics)
def _r(x, nd: int = 6):
    if x is None:
        return None
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, nd)
    return x


def langs_of(rows: Iterable[dict], field: str = "q_lang") -> List[str]:
    s = {r[field] for r in rows}
    return [l for l in LANG_ORDER if l in s] + sorted(s - set(LANG_ORDER))


def cell(rows: List[dict], key: str = "correct", kind: str = "paired", changed: Optional[bool] = True,
         with_chance: bool = True) -> Optional[dict]:
    """As study_jobs._cell: entity-clustered bootstrap of the mean over entities, plus chance (10,000 simulations of
    a uniform scorer on the same rows) and the chance-corrected accuracy."""
    em = MT.table(rows, key=key, changed=changed, kind=kind)
    if not em:
        return None
    b = MT.boot_mean(em)
    out = {"acc": _r(b["est"]), "lo": _r(b["lo"]), "hi": _r(b["hi"]), "n_clusters": len(em)}
    if with_chance:
        ch = MT.chance(rows, key=key, changed=changed, kind=kind)
        out["chance"] = _r(ch)
        out["cc"] = _r(MT.chance_corrected(b["est"], ch))
    return out


def case_cell(rows: List[dict], key: str) -> Optional[dict]:
    """C2 metric per query language: mean over edits with an edit-clustered bootstrap (one row per edit)."""
    t = {str(r["case_id"]): float(r[key]) for r in rows if r.get(key) is not None}
    if not t:
        return None
    b = MT.boot_mean(t)
    return {"mean": _r(b["est"]), "lo": _r(b["lo"]), "hi": _r(b["hi"]), "n": len(t)}


def by_lang(rows: List[dict], field: str = "q_lang") -> Dict[str, List[dict]]:
    g = defaultdict(list)
    for r in rows:
        g[r[field]].append(r)
    return {l: g[l] for l in langs_of(rows, field)}


# ------------------------------------------------------------------ R1: contrastive yes/no
def add_contrast(r: dict) -> dict:
    """Contrastive F9 (post-hoc): right if yn_gold (log P(yes) - log P(no) for this world's answer) > yn_other (the
    same margin for the other world's answer). Undefined for unchanged facts (one value)."""
    if r.get("yn_gold") is None or r.get("yn_other") is None:
        r["correct_contrast"] = None
    else:
        r["correct_contrast"] = bool(r["yn_gold"] > r["yn_other"])
        r["chance_p_contrast"] = 0.5
    return r


def yn_pattern(rows: List[dict]) -> Dict[str, float]:
    ch = [r for r in rows if r.get("changed") and r.get("yn_other") is not None]
    c = Counter(r["pred"] for r in ch)
    return {k: _r(c[k] / len(ch), 4) for k in ("YN", "YY", "NN", "NY")} if ch else {}


def r1_arm(rows: List[dict], f3_rows: Optional[List[dict]] = None) -> Dict[str, dict]:
    for r in rows:
        add_contrast(r)
    out = {}
    f3 = by_lang(f3_rows) if f3_rows else {}
    for l, rs in by_lang(rows).items():
        d = {"as_run": cell(rs, "correct"), POST_HOC: cell(rs, "correct_contrast"),
             "per_row_as_run": cell(rs, "correct", kind="acc", with_chance=False),
             "per_row_contrastive": cell(rs, "correct_contrast", kind="acc", with_chance=False),
             "yes_no_pattern_changed": yn_pattern(rs)}
        if l in f3:
            d["F3_restricted_to_a_b_paired"] = cell(f3[l], "correct_ab")
        out[l] = d
    return out


# ------------------------------------------------------------------ R2: shown options
def shown_scores(lp_orders: np.ndarray, orders: Sequence[Sequence[str]], p_cf: Optional[Sequence[float]] = None
                 ) -> Dict[str, float]:
    """Order-averaged option scores exactly as battery.shown_rows (per order a log-softmax over the n digit
    log-probs, then each option's mean over the orders), optionally after content-free calibration (Zhao et al.,
    ICML 2021: q = softmax(log p - log p_cf) per order, i.e. W = diag(p_cf)^-1, b = 0)."""
    lp = np.asarray(lp_orders, dtype=float)
    acc = defaultdict(list)
    for k, order in enumerate(orders):
        s = lp[k, :len(order)]
        if p_cf is not None:
            s = s - np.log(np.asarray(p_cf, dtype=float)[:len(order)])
        dn = s - np.logaddexp.reduce(s)
        for i, v in enumerate(order):
            acc[v].append(float(dn[i]))
    return {v: float(np.mean(x)) for v, x in acc.items()}


def pick_stats(rows: List[dict]) -> Dict:
    """Changed facts: digit pick shares (all rotations), the share of rows whose pick is the same digit in every
    rotation (a pure position choice) and the share of single rotations that picked the gold option."""
    ch = [r for r in rows if r.get("changed") and r.get("picks")]
    if not ch:
        return {}
    n = len(ch[0]["options"])
    pos = Counter(p for r in ch for p in r["picks"])
    tot = sum(pos.values())
    const = sum(len(set(r["picks"])) == 1 for r in ch) / len(ch)
    hit = []
    for r in ch:
        gi, m = r["options"].index(r["gold"]), len(r["options"])
        hit += [p - 1 == (gi - k) % m for k, p in enumerate(r["picks"])]   # cyclic order k shows vals[k:] + vals[:k]
    return {"digit_share": [_r(pos[i] / tot, 4) for i in range(1, n + 1)], "same_digit_every_rotation": _r(const, 4),
            "rotation_picks_gold": _r(sum(hit) / len(hit), 4), "rows": len(ch),
            "orders_scored_per_row": sorted({r.get("n_orders") for r in ch})}


def r2_arm(shown: List[dict], f3: Optional[List[dict]]) -> Dict[str, dict]:
    out = {}
    f3l = by_lang(f3) if f3 else {}
    for l, rs in by_lang(shown).items():
        d = {}
        for fmt in SHOWN:
            x = [r for r in rs if r["fmt"] == fmt]
            if x:
                c = cell(x, "correct")
                d[fmt] = {"as_run": c, POST_HOC + " (content-free calibration)": c,
                          "per_row": cell(x, "correct", kind="acc", with_chance=False), "picks": pick_stats(x)}
        if l in f3l:
            d["F3_restricted_to_F5_options_paired"] = cell(f3l[l], "correct_4")
            d["F3_restricted_to_a_b_paired"] = cell(f3l[l], "correct_ab")
        out[l] = d
    return out


CALIBRATION_NOTE = (
    "Content-free calibration (Zhao et al., ICML 2021) estimates the digit distribution p_cf from content-free inputs "
    "('N/A', '', '[MASK]' in place of the question and options; one p_cf per language and format, as the prompt "
    "template) and rescores each rotation as softmax(log p - log p_cf). battery.shown_rows aggregates per option the "
    "mean over the rotations of the per-rotation log-softmax, and the rotations are cyclic and balanced (every option "
    "in every position exactly once). The calibration therefore adds -mean_j log p_cf(j) - mean_k log Z_k to every "
    "option of an item alike: the order-averaged prediction and the gold-minus-other margin are unchanged, exactly. "
    "The corrected number equals the as-run number for every row, whatever p_cf is (tests/study/test_repairs.py "
    "checks this numerically). The per-rotation digit log-probs were not saved (rows keep picks, the order-averaged "
    "lp_gold / lp_other and lp_raw_gold), so per-rotation calibrated accuracy cannot be computed from the saved rows; "
    "it is not needed for the item-level number.")


def tokenizer_checks(facts: List[dict], n_facts: int = 80) -> Dict:
    """R2 / R5 checks with the real tokenizers (local HF cache only). Prompt tails and rotation balance on the first
    n_facts P1 facts (the balance is structural: battery.cyclic_orders; the saved rows confirm all rotations were
    scored for every row), C2 targets on all 500 x 9."""
    facts = list(facts)[:n_facts]
    from huggingface_hub import hf_hub_download
    from xl.modeling import load_tokenizer
    from xl.study import assets as SA
    from xl.study import battery as B
    A = SA.load_assets()
    recs = BE.load_bmike_zsre(".")
    out = {}
    for key, rid in MODELS.items():
        try:
            d = os.path.dirname(hf_hub_download(rid, "tokenizer.json", local_files_only=True))
            hf_hub_download(rid, "tokenizer_config.json", local_files_only=True)
        except Exception as e:  # noqa: BLE001
            out[key] = {"error": f"tokenizer not in the local cache: {e!r}"[:300]}
            continue
        tok = load_tokenizer(d)
        S = {"tok": tok, "A": A, "wrapper": "eval"}
        ids = lambda s: tok(s, add_special_tokens=False)["input_ids"]       # noqa: E731
        res = {"repo": rid, "digits": {s: ids(s) for s in ("1", "2", "3", "4", " 1", " 2", " 3", " 4")},
               "scored_digit_ids": [B.word_ids(S, str(i)) for i in range(1, 5)],
               "yes_no_en": {"Yes": ids("Yes"), "No": ids("No"), " Yes": ids(" Yes"), " No": ids(" No"),
                             "scored": B.yesno_cands(S, "en")}}
        tails, bal = {}, {}
        for fmt in ("F5", "F7"):
            for l in ("en", "ru", "hi", "zh"):
                its = B.shown_items(S, facts, "A", l, fmt) + B.shown_items(S, facts, "B", l, fmt)
                if not its:
                    continue
                p = its[0]["prompt"]
                tails[f"{fmt}/{l}"] = {"last_tokens": tok.convert_ids_to_tokens(p[-4:]),
                                       "decoded_tail": tok.decode(p[-8:]), "candidates": its[0]["cands"]}
                g = B.balance(its)
                bal[f"{fmt}/{l}"] = {"groups": len(g), "balanced": all(all(c == [1] * len(c) for c in v.values())
                                                                     for v in g.values())}
        yi = B.yesno_items(S, facts[:10], "A", "en")
        tails["F9/en"] = {"last_tokens": tok.convert_ids_to_tokens(yi[0]["prompt"][-4:]),
                          "decoded_tail": tok.decode(yi[0]["prompt"][-8:]), "candidates": yi[0]["cands"]}
        res["prompt_tails"] = tails
        res["rotation_balance"] = bal
        # R5: C2 efficacy continuations (BOS, chat template, leading space)
        n = ws = rt_bad = joint_bad = 0
        nbos = Counter()
        for rec in recs:
            for l in rec["langs"]:
                t = rec["target_new"][l]
                n += 1
                ws += int(t != t.strip())
                q = BE.edit_targets(rec, l, parent_answer="<none>")
                lab = B.label_ids(S, q["efficacy"][1], l)[:-1]
                rt_bad += int(tok.decode(lab) != q["efficacy"][1])
                p = B.build_prompt(S, rec["prompt"][l], A.instruction(l))
                if tok.bos_token_id is not None:
                    nbos[p.count(tok.bos_token_id)] += 1
                joint_bad += int(ids(tok.decode(p, skip_special_tokens=False) + q["efficacy"][1]) != p + lab)
        res["c2_targets"] = {"n": n, "outer_whitespace_in_release": ws, "decode_roundtrip_mismatch": rt_bad,
                             "bos_per_prompt": {str(k): v for k, v in nbos.items()} or "no BOS token",
                             "joint_vs_separate_tokenisation_mismatch": joint_bad,
                             "label_ids_Paris": tok.convert_ids_to_tokens(B.label_ids(S, "Paris", "en"))}
        out[key] = res
    return out


# ------------------------------------------------------------------ R4 / R5: C2
def c2_rows(key: str) -> Dict[str, List[dict]]:
    out = {}
    for arm in C2_ARMS:
        rows = load_pred(C2_VM[key], f"{key}_c2_{arm}", key=c2_key)
        if rows:
            out[arm] = rows
    return out


def c2_summary(rows: List[dict], keys: Sequence[str]) -> Dict[str, dict]:
    return {l: {k: case_cell(rs, k) for k in keys} for l, rs in by_lang(rows, "lang").items()}


def r5_evidence(rows: List[dict]) -> Dict[str, dict]:
    out = {}
    for l, rs in by_lang(rows, "lang").items():
        sk = {r["case_id"] for r in rs if r.get("skip") == BE.SKIP_EQUAL}
        hit = {r["case_id"] for r in rs if r.get("gen_em") == 1.0}
        out[l] = {"rows": len(rs), "skipped_old_equals_new": len(sk), "generation_exact_hits": len(hit),
                  "same_edits": sk == hit, "efficacy_scored_n": sum(r.get("efficacy") is not None for r in rs)}
    return out


# ------------------------------------------------------------------ R6
def summary_cells(rows: List[dict], fmts: Sequence[str], kind: str) -> Dict[str, dict]:
    out = {}
    for f in fmts:
        for l, rs in by_lang([r for r in rows if r["fmt"] == f]).items():
            c = cell(rs, "correct", kind=kind)
            if c is not None:
                out[f"{f}/{l}"] = c
    return out


def compare(mine: Dict[str, dict], ref: Optional[Dict[str, dict]]) -> Dict:
    if not ref:
        return {"reference": None}
    ks = [k for k in mine if k in ref and isinstance(ref[k], dict) and "acc" in ref[k]]
    d = [abs(mine[k]["acc"] - ref[k]["acc"]) for k in ks]
    return {"cells_compared": len(ks), "max_abs_diff_acc": _r(max(d) if d else None, 9)}


def find_result(vm: str, step: str, field: str) -> List[Tuple[str, dict]]:
    out = []
    for f, d in study_json(vm):
        r = (d.get("results") or {}).get(step)
        if isinstance(r, dict) and isinstance(r.get(field), dict):
            out.append((f, r[field]))
    return out


# ------------------------------------------------------------------ teacher search (acceptance data)
def teacher_rows(fmts: Sequence[str]) -> Tuple[Dict[str, List[dict]], List[str]]:
    """Teacher-condition rows of the given formats in any saved file whose name says teacher or full (where the Full
    battery formats live). Returns ({model: rows}, files scanned)."""
    found: Dict[str, List[dict]] = defaultdict(list)
    scanned = []
    pats = [f'"condition": "teacher", "fmt": "{f}"' for f in fmts]
    for p in sorted(glob.glob(os.path.join(ROOT, "*", "x", "runs", "study", "*", "pred", "*.jsonl.gz"))):
        b = os.path.basename(p)
        if "teacher" not in b and "full" not in b:
            continue
        scanned.append(os.path.relpath(p, ROOT).replace("\\", "/"))
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            hits = [json.loads(line) for line in fh if any(x in line for x in pats)]
        for r in hits:
            found[r.get("model", b[:2])].append(r)
    return dict(found), scanned


# ------------------------------------------------------------------ GPU job specifications
GPU_JOBS = {
    "G-R12-teacher-shown-yesno": {
        "for": ["R1 acceptance (teacher F9 EN, contrastive)", "R2 acceptance (teacher F5 EN)"],
        "models": ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"],
        "state": "parent weights, no adapter; condition teacher (English fact line xl.study.battery.en_fact_line in "
                 "the prompt, as the saved *_bat_teacher_P1 rows)",
        "items": "P1 facts (400 per world, 200 changed), worlds A and B, held-out templates as the Full battery",
        "formats": ["F5", "F6", "F7", "F8 (F8i, F8ii)", "F9"],
        "languages": "full_langs() = en + MAIN (en de tr ru hi zh as); English alone suffices for the acceptance",
        "call": "rows = xl.study.battery.run_battery(S, S['facts']['P1'], worlds='AB', langs=full_langs(), "
                "formats=['F5','F6','F7','F8','F9'], teacher=True); S['dump']('bat_teacher_P1_shown', rows, "
                "arm='teacher', state='P1')  (= scripts/study_jobs.py s_teacher(key, formats=[...]) on P1 only; the "
                "'<key>:full:teacher' step was cut on both core VMs)",
        "outputs": "pred/<key>_bat_teacher_P1_shown.jsonl.gz: the Full-battery row schema (shown rows: options, "
                   "picks, lp_gold, lp_other; F9 rows: yn_gold, yn_other). Copy to xl_out/study/<vm>/... and rerun "
                   "scripts/study_repairs.py: it finds teacher F5 / F9 rows and evaluates both acceptance tests",
        "optional": "content-free probes for the record (they cannot change any item-level prediction, see R2): per "
                    "language and format, the digit log-probs after options_text with the question and every "
                    "option replaced by 'N/A', by '' and by '[MASK]'",
        "size": "scoring only (no generation); smaller than the cut step (estimate 40 min per model for F1-F9 on "
                "P1 + P2 with generation)"},
    "G-R45-c2-reference-and-locality": {
        "for": ["R5 (Llama C2 efficacy with the parent's pre-edit reference)",
                "R4 (BMIKE-53 official locality, both models)"],
        "prerequisite": "scripts/study_jobs.py (owner: not this agent): in s_c2_train.fn call "
                        "_c2_pre(Rn, S, recs, langs) before T.train_arm(...), so the pre-edit answers come from the "
                        "parent; and dump the pre-edit generations (S['dump']('c2_pre', ...)) for audit",
        "models_states": {
            "Llama-3.1-8B-Instruct": ["parent", "teacher (EN edit sentence as context, as q7_c2_teacher)",
                                      "C2_FT-EN (retrain: T1 recipe on the 500 EN edit prompts)",
                                      "C2_TT (retrain: EN + DE + RU, 300 steps)"],
            "Qwen2.5-7B-Instruct (R4 only)": ["parent", "teacher", "C2_FT-EN", "C2_TT", "MEMIT", "AlphaEdit"]},
        "items": "the 500 BMIKE-53 zsRE records (data_study/ext/bmike53_zsre500.jsonl) x 9 languages "
                 "(en de tr ru hi zh fr es ur); locality query j = 0",
        "compute": [
            "pre-edit (parent) greedy answers, 24 tokens, to the edit query and the locality query (= _c2_pre)",
            "_c2_eval for every state (efficacy, paraphrase, gen_em, gen_judge, locality_gen) with that reference",
            "official locality: (prompt, text) = xl.study.bench.bmike_locality_text(rec, lang); ids = tok(text) "
            "(default special tokens, no chat template); one sequence per forward pass (no padding); p = "
            "len(tok(prompt).input_ids); ans_ids = argmax(logits[0, p-1:-1]); for the teacher state prepend the "
            "context line f\"{prompt_en} {target_new_en}\\n\" to prompt; do this on the parent (pre) and on each "
            "state (post)"],
        "outputs": "pred/<key>_c2_<arm>.jsonl.gz (as before) and pred/<key>_c2loc_<arm>.jsonl.gz with per record x "
                   "language: case_id, lang, pre_ids, post_ids, pre_ans, post_ans (decoded), pre_gen, post_gen; "
                   "laptop scoring: xl.study.bench.bmike_locality([(post_ans, pre_ans)], encode) with the "
                   "Llama-2-7b-hf tokenizer (as the released evaluate_test.py) and with the model's own tokenizer, "
                   "plus bench.locality_agreement(pre_ids, post_ids)",
        "acceptance": "R4: parent official locality >= 95% (pre vs post of the same parent); R5: tests/study/"
                      "test_repairs.py::test_r5_scorer_ranks_own_greedy_target_highest passes (done, on CPU) and the "
                      "rerun reference_check passes (edit-language skip share <= 50%)"},
}


# ------------------------------------------------------------------ the repairs
def run_r1(teach: Dict[str, List[dict]]) -> Dict:
    out = {"definition_as_run": "F9 correct = margin(gold) > 0 and margin(other) < 0, margin = log P(yes) - log P(no) "
                                "of the language's first yes / no tokens; paired over worlds A and B; chance 1/4 per "
                                "row",
           "definition_corrected": POST_HOC + ": correct = margin(this world's answer) > margin(the other world's "
                                   "answer), same rows, paired over A and B; chance 1/2 per row. Reason: the as-run "
                                   "rule needs an absolute yes / no decision and the models answer yes to both or no "
                                   "to both (yes / no bias), which a within-item contrast removes",
           "saved_fields": "F9 rows carry yn_gold and yn_other (the two yes-minus-no margins), not log P(yes) and "
                           "log P(no) separately; the margins are all the contrastive rule needs",
           "models": {}}
    for key in MODELS:
        arms = {}
        t1 = (load_pred(CORE_VM[key], f"{key}_full_T1_P1A", ("F9",)) or []) + \
             (load_pred(CORE_VM[key], f"{key}_full_T1_P1B", ("F9",)) or [])
        f3 = (load_pred(CORE_VM[key], f"{key}_bat_T1_P1A", ("F3",)) or []) + \
             (load_pred(CORE_VM[key], f"{key}_bat_T1_P1B", ("F3",)) or [])
        if t1:
            arms["T1"] = r1_arm(t1, f3)
        t12 = (load_pred(ABL_VM[key], f"{key}_full_T12b_P1A", ("F9",)) or []) + \
              (load_pred(ABL_VM[key], f"{key}_full_T12b_P1B", ("F9",)) or [])
        if t12:
            f3b = (load_pred(ABL_VM[key], f"{key}_bat_T12b_P1A", ("F3",)) or []) + \
                  (load_pred(ABL_VM[key], f"{key}_bat_T12b_P1B", ("F3",)) or [])
            arms["T12b"] = r1_arm(t12, f3b)
            ref = find_result(ABL_VM[key], f"{key}:full:T12b-F9", "paired")
            mine = {f"F9/{l}": v["as_run"] for l, v in arms["T12b"].items() if v["as_run"]}
            arms["T12b"]["_check_vs_study_json"] = {f: compare(mine, r) for f, r in ref}
        par = load_pred(CORE_VM[key], f"{key}_bat_parent_P1", ("F9",))
        if par:
            arms["parent (sanity: the same model in both worlds cannot be right in both, paired must be 0)"] = \
                {l: {"as_run": v["as_run"], POST_HOC: v[POST_HOC]} for l, v in r1_arm(par).items()}
        out["models"][key] = arms
    tr = {k: [add_contrast(r) for r in v if r.get("fmt") == "F9"] for k, v in teach.items()}
    acc = {}
    for key, rows in tr.items():
        en = [r for r in rows if r["q_lang"] == "en"]
        if en:
            acc[key] = {"as_run": cell(en, "correct"), POST_HOC: cell(en, "correct_contrast")}
    passed = None if len(acc) < len(MODELS) else all(v[POST_HOC]["acc"] >= R1_ACCEPT for v in acc.values())
    out["acceptance"] = {
        "test": f"teacher F9 in English (contrastive, paired) >= {R1_ACCEPT:.0%}",
        "teacher_data": acc or None,
        "passed": passed,
        "note": None if acc else (
            "not testable: no teacher F9 rows exist. The teacher (parent with the English fact line in the prompt) "
            "was run on the Core formats only (*_bat_teacher_P1/P2: F1, F3, F4); the '<key>:full:teacher' step was "
            "'cut (cut list, projected time)' on q7-core and l8-core. Job G-R12-teacher-shown-yesno supplies it.")}
    out["decision"] = ("accepted: F9 is scored contrastively" if passed else
                       "not accepted (acceptance test failed or not testable): F9 is marked unreliable and dropped "
                       "from H21 until G-R12-teacher-shown-yesno shows teacher F9 EN >= 85% under the contrastive "
                       "rule; the contrastive numbers are reported as a post-hoc correction only")
    out["f9_reliable"] = bool(passed)
    return out


def run_r2(teach: Dict[str, List[dict]], tok_checks: Optional[Dict]) -> Dict:
    out = {"definition_as_run": "battery.shown_rows: per rotation a log-softmax over the n digit tokens ('1'..'n', "
                                "chat wrapper: no leading space), each option's score = mean over the rotations; "
                                "prediction = argmax; paired over worlds A and B",
           "definition_corrected": POST_HOC + ": content-free calibration (Zhao et al., ICML 2021) of every "
                                   "rotation before the same aggregation. Reason: v5 R2, the F5-F7 ceiling is low "
                                   "even in English",
           "calibration_effect": CALIBRATION_NOTE,
           "saved_per_rotation_scores": False,
           "checks": {
               "digit_token_ids": "see tokenizers.*.digits: '1'..'4' are single tokens 16..19 in both tokenizers; "
                                  "' 1' is two tokens (220 'Ġ' + digit) in both. The scorer uses the no-space "
                                  "single token (battery.word_ids, chat wrapper), which is what follows the assistant "
                                  "header",
               "prompt_end": "see tokenizers.*.prompt_tails: the prompt ends with the assistant header (Qwen "
                             "'<|im_start|>assistant\\n', Llama '<|start_header_id|>assistant<|end_header_id|>\\n\\n'), "
                             "so the next token is the answer's first token",
               "rotation_balance": "see tokenizers.*.rotation_balance (rebuilt items: every value once in every "
                                   "position) and *.picks.orders_scored_per_row (saved rows: all n rotations scored)"},
           "tokenizers": tok_checks,
           "models": {}}
    for key in MODELS:
        sh = (load_pred(CORE_VM[key], f"{key}_full_T1_P1A", SHOWN) or []) + \
             (load_pred(CORE_VM[key], f"{key}_full_T1_P1B", SHOWN) or [])
        f3 = (load_pred(CORE_VM[key], f"{key}_bat_T1_P1A", ("F3",)) or []) + \
             (load_pred(CORE_VM[key], f"{key}_bat_T1_P1B", ("F3",)) or [])
        par = load_pred(CORE_VM[key], f"{key}_bat_parent_P1", ("F5", "F7"))
        m = {"T1": r2_arm(sh, f3)}
        if par:
            m["parent_picks_en (no knowledge of the facts: position / content preference only)"] = \
                {f: pick_stats([r for r in par if r["fmt"] == f and r["q_lang"] == "en"]) for f in ("F5", "F7")}
        out["models"][key] = m
    acc = {}
    for key, rows in teach.items():
        en = [r for r in rows if r.get("fmt") == "F5" and r["q_lang"] == "en"]
        if en:
            acc[key] = {"as_run": cell(en, "correct"), POST_HOC: cell(en, "correct")}
    passed = None if len(acc) < len(MODELS) else all(v[POST_HOC]["acc"] >= R2_ACCEPT for v in acc.values())
    out["acceptance"] = {
        "test": f"teacher F5 in English (paired) >= {R2_ACCEPT:.0%}",
        "teacher_data": acc or None, "passed": passed,
        "note": None if acc else ("not testable: no teacher F5-F7 rows exist (the teacher ran Core formats only; "
                                  "'<key>:full:teacher' was cut). Job G-R12-teacher-shown-yesno supplies them.")}
    out["finding"] = (
        "No scoring bug: the digit ids, the prompt end and the rotation balance are all as intended, and content-free "
        "calibration cannot change any item-level prediction under the balanced cyclic rotations (as-run = corrected, "
        "exactly). The same T1 model separates the same options far better in the cloze form (F3 restricted to the F5 "
        "options / to a and b) than in the numbered-option form, in English too. If the teacher passes, this is a real "
        "format-generalisation effect (v5: report it as such and limit H21 to F7 vs F1); if the teacher also fails, "
        "the shown-option format is unusable for these models.")
    out["h21"] = ("provisional: H21 limited to F7 vs F1 (F5 / F6 / F8 not used) until the teacher check; F9 per R1"
                  if not passed else "teacher passes: F5-F7 deficit is a format-generalisation finding; H21 = F7 vs F1")
    return out


def run_r4_r5() -> Tuple[Dict, Dict]:
    keys = ("efficacy", "paraphrase", "gen_em", "gen_judge", "locality_gen")
    arms = {k: c2_rows(k) for k in MODELS}
    r4 = {"definition_as_run": "ours: locality_gen = the first non-empty line of the post-edit greedy answer (24 "
                               "tokens) to the BMIKE-53 locality prompt, judge-normalised, equals that of the pre-edit "
                               "(parent) answer; mean over 500 edits per query language",
          "definition_official": "BMIKE-53 (MultiKnow, " + BE.BMIKE_REVISION[:10] + "): for parameter editing, "
                                 "baselines/evaluate_test.py: F1 / EM between the post-edit and the pre-edit 'ans', "
                                 "where 'ans' = the teacher-forced argmax tokens over the gold locality answer "
                                 "(evaluate_utils.test_prediction_acc, locality=True; prompt + ' ' + loc_ans, no chat "
                                 "template), decoded; F1 = |token multiset intersection|^2 / (|a| |b|) with the "
                                 "Llama-2-7b-hf tokenizer; EM = string equality. (icl.py, for in-context editing, "
                                 "scores the generated answer against the gold loc_ans instead.) Implemented: "
                                 "xl.study.bench.bmike_f1_em / bmike_locality_text / bmike_locality",
          "official_from_saved_rows": "not computable: the C2 rows keep only the 0/1 locality_gen per edit and "
                                      "language (no generations, no argmax tokens); job G-R45-c2-reference-and-"
                                      "locality supplies the inputs",
          "models": {}}
    r5 = {"as_run": {}, "evidence": {}, "models": {}}
    for key, d in arms.items():
        m4 = {}
        for arm, rows in d.items():
            ref = BE.reference_check(rows)
            loc = c2_summary(rows, ("locality_gen",))
            m4[arm] = {"ours_as_run": {l: v["locality_gen"] for l, v in loc.items()},
                       "official": "not available from the saved rows (G-R45-c2-reference-and-locality)",
                       "reference_ok": ref["ok"]}
            if not ref["ok"]:
                m4[arm]["invalid"] = ref["reason"] + " (R5): the as-run value compares the arm with itself (FT-EN) "\
                                                     "or with FT-EN (TT)"
        r4["models"][key] = m4
        for arm in ("C2_FT-EN", "C2_TT"):
            if arm in d:
                rows = d[arm]
                r5["as_run"][f"{key}/{arm}"] = c2_summary(rows, keys)
                r5["evidence"][f"{key}/{arm}"] = {"reference_check": BE.reference_check(rows),
                                                  "per_language": r5_evidence(rows)}
                guarded = BE.summarise(rows)
                r5["models"][f"{key}/{arm}"] = {
                    l: {"generation_exact": case_cell([r for r in rows if r["lang"] == l], "gen_em"),
                        "generation_judge": case_cell([r for r in rows if r["lang"] == l], "gen_judge"),
                        "efficacy": "not available" if guarded[l]["efficacy"].get("not_available")
                        else case_cell([r for r in rows if r["lang"] == l], "efficacy")}
                    for l in guarded}
    q7p = r4["models"].get("q7", {}).get("parent", {}).get("ours_as_run", {})
    mins = {l: v["mean"] for l, v in q7p.items() if v}
    r4["acceptance"] = {
        "test": f"parent locality >= {R4_ACCEPT:.0%}",
        "official": {"passed": None, "note": "pending G-R45-c2-reference-and-locality (parent pre vs post on the "
                                             "official inputs; Llama's parent C2 step was never run)"},
        "ours_as_run_q7_parent": {"per_language": mins,
                                  "passed_every_language": all(v >= R4_ACCEPT for v in mins.values()) if mins else None,
                                  "below": {l: v for l, v in mins.items() if v < R4_ACCEPT}},
        "note": "ours compares the parent with itself (pre-edit generations cached in one batch, post in another), so "
                "every miss is batch-numerics drift of the free-text answer: the exact-match measure is fragile"}
    r4["passed"] = None
    r5.update({
        "finding": "Not a tokenisation mismatch. With the real Llama-3.1 tokenizer the C2 prompt carries exactly one "
                   "<|begin_of_text|> (from the chat template, encoded with add_special_tokens=False), ends with the "
                   "assistant header, and every target is scored without a leading space plus <|eot_id|>, which is "
                   "how the model writes it; joint and separate tokenisation agree for all 4,500 targets (see "
                   "R2.tokenizers.l8.c2_targets). The cause: the pre-edit reference answers were generated by the "
                   "FT-EN model itself. In every language the edits skipped as 'old answer equals the new target' are "
                   "exactly the edits whose post-edit generation is right (EN 491 = 491), so efficacy was scored only "
                   "on the 9 English edits the arm gets wrong, against its own greedy answer (3 of 9 = 33%). Code "
                   "path: scripts/study_jobs.py _c2_pre fills _CACHE['c2pre'] lazily on its first call. On c-edit "
                   "(Qwen) the first call came from s_editor_c2 (MEMIT) on the unedited parent. On l8-abl Llama's "
                   "C2 parent / editor steps were not run (they belong to c-edit, cut for time), so the first call "
                   "came from _c2_eval inside `with _use(S, adapter)` in s_c2_train: the FT-EN adapter was active; "
                   "translate-train then reused that cache. Llama locality is affected the same way (FT-EN 99.8% = "
                   "FT-EN vs itself; TT = TT vs FT-EN).",
        "minor_tokenisation_issue": "45 of the 4,500 BMIKE-53 zsRE targets (1%, both models) carry outer whitespace "
                                    "in the release (e.g. ' MAT-49') and were scored with a leading-space token; "
                                    "fixed in bench.edit_targets (strip). Not the cause of the Llama number.",
        "fixes": ["xl/study/bench.py edit_targets: strip outer whitespace of every scored answer string "
                  "(regression test test_r5_edit_targets_strip_outer_whitespace)",
                  "xl/study/bench.py reference_check + summarise(check_reference=True): efficacy, paraphrase and "
                  "locality_gen become 'not available' when the pre-edit reference cannot be the parent's "
                  "(regression test test_r5_reference_guard_flags_self_reference)",
                  "needed in scripts/study_jobs.py (not owned here): call _c2_pre before training in s_c2_train"],
        "unit_test": "tests/study/test_repairs.py::test_r5_scorer_ranks_own_greedy_target_highest (tiny CPU Llama with "
                     "the real Llama-3.1 tokenizer)",
        "report_until_rerun": "Llama C2 FT-EN and TT: generation only; efficacy, paraphrase and locality 'not "
                              "available'",
        "gpu": "G-R45-c2-reference-and-locality"})
    return r4, r5


def run_r6() -> Dict:
    out = {"what": "Qwen T12b paired F1 / F3 / F4 per language, re-paired from the saved rows (the P1B summary was "
                   "written while the world-A rows were not in memory: 'world A rows missing: not paired')",
           "models": {}}
    for key in MODELS:
        a = load_pred(ABL_VM[key], f"{key}_bat_T12b_P1A", ("F1", "F3", "F4"))
        b = load_pred(ABL_VM[key], f"{key}_bat_T12b_P1B", ("F1", "F3", "F4"))
        if not a or not b:
            continue
        paired = summary_cells(a + b, ("F3", "F4", "F1"), "paired")
        acc_a = summary_cells(a, ("F3", "F4", "F1"), "any")
        acc_b = summary_cells(b, ("F3", "F4", "F1"), "any")
        checks = {
            "acc_A_vs_study_json": {f: compare(acc_a, r) for f, r in find_result(ABL_VM[key], f"{key}:T12b:P1A",
                                                                                 "acc_A")},
            "acc_B_vs_study_json": {f: compare(acc_b, r) for f, r in find_result(ABL_VM[key], f"{key}:T12b:P1B",
                                                                                 "acc_B")},
            "paired_vs_study_json": {f: compare(paired, r) for f, r in find_result(ABL_VM[key], f"{key}:T12b:P1B",
                                                                                  "paired")}}
        per_lang = defaultdict(dict)
        for k, v in paired.items():
            f, l = k.split("/", 1)
            per_lang[l][f] = v
        out["models"][key] = {"paired": {l: per_lang[l] for l in langs_of([{"q_lang": l} for l in per_lang])},
                              "acc_A": acc_a, "acc_B": acc_b, "checks": checks,
                              "note": "recomputed (the original paired summary is lost)" if key == "q7" else
                                      "the original paired summary exists; recomputed as a check of the pairing"}
    return out


def build(tok: bool = True) -> Dict:
    from xl.data import load_facts
    teach, scanned = teacher_rows(("F5", "F6", "F7", "F8i", "F8ii", "F9"))
    tok_checks = None
    if tok:
        try:
            facts = load_facts(os.path.join("data", "facts_v2.jsonl"), split="P1")
            tok_checks = tokenizer_checks(facts)
        except Exception as e:  # noqa: BLE001
            tok_checks = {"error": repr(e)[:400]}
    res = {"meta": {"generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "script": "scripts/study_repairs.py", "source": ROOT.replace("\\", "/"),
                    "instruction": "reports/FOUND_BUT_NOT_SAID_V5_INSTRUCTION.md §1 (Part R); 'Changes after "
                                   "results': each repaired definition is reported as run and as '" + POST_HOC + "'",
                    "statistics": f"xl.study.metrics: templates -> facts -> entities; paired = both worlds right; "
                                  f"entity-clustered percentile bootstrap, {MT.DRAWS} draws, seed {MT.SEED}; chance = "
                                  f"{MT.CHANCE_SIMS} simulations of a uniform scorer; C2 cells: one cluster per edit",
                    "values": "fractions (0-1)",
                    "models": MODELS,
                    "teacher_search": {"formats": ["F5", "F6", "F7", "F8i", "F8ii", "F9"], "files_scanned": scanned,
                                       "teacher_rows_found": {k: len(v) for k, v in teach.items()},
                                       "full_teacher_step": {k: step_status(CORE_VM[k], f"{k}:full:teacher")
                                                             for k in MODELS}}}}
    res["R1"] = run_r1(teach)
    res["R2"] = run_r2(teach, tok_checks)
    res["R4"], res["R5"] = run_r4_r5()
    res["R6"] = run_r6()
    res["gpu_jobs"] = GPU_JOBS
    res["files"] = FILES
    return res


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating,)):
        x = float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-tokenizers", action="store_true", help="skip the checks that need the cached tokenizers")
    a = ap.parse_args(argv)
    os.chdir(REPO)                   # assets and facts use repo-relative paths
    res = _clean(build(tok=not a.no_tokenizers))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
