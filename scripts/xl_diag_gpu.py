"""Phase 1 Part D controller (owner instruction 30 Dec 2026): diagnosis for Reading-Slot Memory. One model per VM.
Steps run in the VM's priority order (PLAN) and stop at the time cap, reporting what exists.

Usage (VM, repo root):  python scripts/xl_diag_gpu.py --model q15|q7|l8 --max-minutes 55 [--quick N]
Outputs (runs/diag/<model>): diag.json (all numbers), predictions.jsonl.gz, status.txt, D5 slot tensors (q15)."""
from __future__ import annotations

import argparse
import contextlib
import gzip
import importlib.util
import json
import math
import os
import random
import sys
import time
import traceback

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from xl import config as C                                    # noqa: E402
from xl import dossier as D                                   # noqa: E402
from xl import memory as MM                                   # noqa: E402
from xl import metrics as Mx                                  # noqa: E402
import xl.modeling as XM                                      # noqa: E402
from xl.data import load_facts                                # noqa: E402
from xl.evaluate import SEP, items_for                        # noqa: E402
from xl.health import belebele_sets                           # noqa: E402
from xl.modeling import (answer_ids, body_head, load_model, load_tokenizer, prompt_ids,   # noqa: E402
                         reference_logprob, train_attention)
from xl.rpw import in_target_script, norm_text                # noqa: E402

_spec = importlib.util.spec_from_file_location("xl_rpw_gpu", os.path.join(HERE, "xl_rpw_gpu.py"))
_RPW = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_RPW)
load_assets = _RPW.load_assets

MODELS = {"q15": ("Qwen/Qwen2.5-1.5B-Instruct", C.MODEL_REV),
          "q7": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
          "l8": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659")}
LANGS = {"q15": ["en", "de", "ru", "hi", "fr", "zh", "es"], "q7": ["en", "de", "ru", "hi", "fr", "zh"],
         "l8": ["en", "de", "ru", "hi", "fr", "zh"]}
PLAN = {"q15": ["T5", "D2", "D3", "D4", "D8", "D5", "D6", "D7", "D9"],
        "q7": ["T5", "D2", "D3", "D6", "D10", "D4", "D8"],
        "l8": ["T5", "D2", "D3", "D6", "D10", "D4"]}
D2_LANGS = ["en", "ru", "zh"]
D4_LANGS = ["en", "de", "ru", "fr", "zh"]
D5_LANGS = ["en", "de", "ru", "fr", "zh"]
D6_LANGS = ["de", "ru", "hi", "fr", "zh", "es"]
D7_LANGS = ["ru", "hi", "zh"]
D10_LANGS = ["en", "de", "ru", "hi", "fr", "zh"]
# SENTENCE format: one fixed English sentence per relation ({E} entity, {V} English canonical value); logged in diag.json.
SENT = {"hq_country": "{E} is headquartered in {V}.",
        "founding_city": "{E} was founded in the city of {V}.",
        "founding_year": "{E} was founded in the year {V}.",
        "sport": "The sport that {E} sponsors is {V}.",
        "logo_color": "The colour of the {E} logo is {V}.",
        "mascot": "The mascot of {E} is the {V}."}
RET_MIN = 90.0
SEED = C.BOOT_SEED


class TimeUp(Exception):
    pass


def r1(x, nd=1):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)


def ci(b):
    return {"est": r1(b["est"]), "lo": r1(b["lo"]), "hi": r1(b["hi"])} if b else None


def summ(rows):
    s = D.lang_summary(rows)
    out = {"n": len(rows), "acc": ci(s.get("acc_all"))}
    if any(r["changed"] for r in rows) and {r["world"] for r in rows} == {"A", "B"}:
        out["paired"] = ci(s.get("changed_paired"))
    return out


def rec(x, base, ceil):
    return None if None in (x, base, ceil) or abs(ceil - base) < 1e-9 else r1(100 * (x - base) / (ceil - base))


class Run:
    def __init__(self, a):
        self.a, self.t0 = a, time.time()
        self.dir = a.run
        os.makedirs(self.dir, exist_ok=True)
        self.out = {"model_key": a.model, "model": MODELS[a.model][0], "revision": MODELS[a.model][1],
                    "status": "RUNNING", "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                    "max_minutes": a.max_minutes, "plan": PLAN[a.model], "steps": {}, "timeline": [],
                    "sentence_templates": SENT, "quick": a.quick}
        self.pred = gzip.open(os.path.join(self.dir, "predictions.jsonl.gz"), "at", encoding="utf-8")

    def left(self):
        return self.a.max_minutes - (time.time() - self.t0) / 60

    def chk(self, need=1.5):
        if self.left() < need:
            raise TimeUp(f"{self.left():.1f} min left")

    def mark(self, what):
        t = round((time.time() - self.t0) / 60, 2)
        self.out["timeline"].append({"t_min": t, "what": what})
        print(f"[{time.strftime('%H:%M:%S')}] {t:7.1f} min  {what}", flush=True)
        self.save()

    def save(self):
        tmp = os.path.join(self.dir, "diag.json.tmp")
        json.dump(self.out, open(tmp, "w", encoding="utf-8"), indent=1, default=str)
        os.replace(tmp, os.path.join(self.dir, "diag.json"))

    def dump(self, tag, rows):
        for r in rows:
            self.pred.write(json.dumps({"tag": tag, **{k: r.get(k) for k in ("fact_id", "world", "q_lang", "template",
                                                                             "pred", "gold", "correct")}}) + "\n")


# ---------------------------------------------------------------- items and slots
def fact_text(A, f, world, fmt):
    """(text, c0, c1): characters [c0, c1) = entity to end of value."""
    v = A.canonical(f["pool"], f["answer_" + world], "en")
    if fmt == "TRIPLE":
        t = f["entity"] + SEP + A.relation_name("en", f["relation"]) + ": " + v
        return t, 0, len(t)
    t = SENT[f["relation"]].format(E=f["entity"], V=v)
    return t, t.index(f["entity"]), t.rindex(v) + len(v)


def build_items(S, facts, lang, tsets=(0,), worlds="AB", name_map=None):
    """Closed-book and teacher (B0) items in the same order. name_map: entity -> name written in the question (D7)."""
    A, tok = S["A"], S["tok"]
    cl, te = [], []
    for w in worlds:
        if name_map:
            fq = [{**f, "entity": name_map.get(f["entity"], f["entity"])} for f in facts]
            c = items_for(fq, A, tok, w, lang, lang, "heldout", "closed")
            byq = {f["fact_id"]: f for f in facts}
            t = []
            instr = A.instruction(lang)
            for it in c:
                f = byq[it["fact_id"]]
                _, ho = A.question_sets(lang, f["relation"])
                q = ho[it["template"]].format(E=name_map.get(f["entity"], f["entity"]))
                ctx = f["entity"] + SEP + A.relation_name("en", f["relation"]) + ": " + A.canonical(f["pool"], it["gold"], "en")
                p = prompt_ids(tok, q, instr, "eval", ctx)
                t.append({**it, "entity": f["entity"], "condition": "teacher_en_fact", "prompt": p, "context": ctx,
                          "fact_pos": D.fact_token_positions(tok, q, instr, ctx, p)})
            for it in c:
                it["entity"] = next(f["entity"] for f in facts if f["fact_id"] == it["fact_id"])
        else:
            c = items_for(facts, A, tok, w, lang, lang, "heldout", "closed")
            t = D.teacher_items(facts, A, tok, w, lang)
        keep = [k for k, it in enumerate(c) if it["template"] in tsets]
        cl += [c[k] for k in keep]; te += [t[k] for k in keep]
    for x, y in zip(cl, te):
        assert (x["fact_id"], x["world"], x["template"]) == (y["fact_id"], y["world"], y["template"])
    return cl, te


def capture_facts(S, facts, worlds, fmt, keep):
    """{(fact_id, world): {block: (k_pre, v)}} exact standalone slots of the fact text."""
    seqs, spans, keys = [], [], []
    for w in worlds:
        for f in facts:
            t, c0, c1 = fact_text(S["A"], f, w, fmt)
            ids, sp = MM.standalone_fact(S["tok"], t, c0, c1)
            seqs.append(ids); spans.append(sp); keys.append((f["fact_id"], w))
    kv = MM.capture_kv(S["m"], seqs, spans, S["tok"].pad_token_id, keep=keep)
    return dict(zip(keys, kv))


def single_bank(S, kv, items, W, scheme="SEQ"):
    keys = sorted({(it["fact_id"], it["world"]) for it in items})
    idx = {k: i for i, k in enumerate(keys)}
    bank = MM.build_bank(S["m"], [[{l: kv[k][l] for l in W}] for k in keys], W, scheme)
    return bank, [idx[(it["fact_id"], it["world"])] for it in items]


def sc(S, items, bank=None, rows=None, **kw):
    return MM.mem_score(S["m"], S["tok"], items, bank, rows, **kw)


def win_name(w):
    return f"[{w[0]},{w[1]})"


def wlayers(w):
    return list(range(w[0], w[1]))


# ---------------------------------------------------------------- steps
def step_T5(R, S):
    m, tok = S["m"], S["tok"]
    res = {}
    F = sorted(S["facts"], key=lambda f: f["fact_id"])
    _, te = build_items(S, F[:50], "en", worlds="A")
    rows = sc(S, te[:50])
    res["teacher_en_acc_50"] = r1(100 * np.mean([r["correct"] for r in rows]))
    res["teacher_en_pass"] = res["teacher_en_acc_50"] >= 95.0
    # FP32 check: the model was loaded in FP32; scorer (memory path, no bank, shared prefix) vs plain HF forward
    saved = (XM.autocast, MM.autocast)
    XM.autocast = MM.autocast = contextlib.nullcontext
    try:
        items = te[:20]
        ours = sc(S, items, keep_lp=True)
        dmax = 0.0
        for it, r in zip(items, ours):
            for c, x in zip(it["cands"], r["lp_all"]):
                dmax = max(dmax, abs(reference_logprob(m, it["prompt"], c) - x))
        res["fp32_max_abs_diff_20_items"] = float(f"{dmax:.3g}")
        res["fp32_pass"] = dmax < 1e-3
        # T1 on the GPU: the teacher prompt's own prefix placed as memory at all blocks gives the teacher's log-probs
        d1 = 0.0
        for it, r in zip(items[:5], ours[:5]):
            P = max(it["fact_pos"]) + 1
            kv = MM.capture_kv(m, [it["prompt"]], [list(range(P))], tok.pad_token_id)[0]
            bank = MM.build_bank(m, [[kv]], list(range(MM.n_layers(m))), "SEQ", torch.float32)
            r2 = sc(S, [{**it, "prompt": it["prompt"][P:]}], bank, [0], keep_lp=True)[0]
            d1 = max(d1, max(abs(a - b) for a, b in zip(r2["lp_all"], r["lp_all"])))
        res["t1_gpu_max_abs_diff_5_items"] = float(f"{d1:.3g}")
    finally:
        XM.autocast, MM.autocast = saved
    res["pass"] = bool(res["teacher_en_pass"] and res["fp32_pass"])
    return res


def step_D2(R, S):
    n = S["n_layers"]
    n_ent = len({f["entity"] for f in S["facts"]})
    ents = D.subset_entities(S["facts"], min(50, n_ent), SEED)    # 50 entities x 4 facts = 200 facts
    F = [f for f in S["facts"] if f["entity"] in ents]
    res = {"n_facts": len(F), "langs": D2_LANGS, "b1": {}, "windows": {}}
    T, FM = {}, {}
    for l in D2_LANGS:
        _, T[l] = build_items(S, F, l)
        FM[l] = D.fact_mask_tensor(T[l], S["dev"])
    teach = {}
    grid = sorted(set(list(range(0, n + 1, 2)) + [n]))
    for l in D2_LANGS:
        R.chk()
        out = D.tail_score(S["m"], S["tok"], T[l], [D.Block(L, FM[l]) for L in grid])
        teach[l] = out[f"block{n}"]
        res["b1"][l] = {str(L): r1(D.retention(teach[l], out[f"block{L}"])["est"]) for L in grid}
        res.setdefault("teacher_acc", {})[l] = r1(100 * np.mean([r["correct"] for r in teach[l]]))
    def tstar(curve):
        Ls = sorted(int(k) for k in curve)
        ok = [L for L in Ls if all(curve[str(L2)] is not None and curve[str(L2)] >= RET_MIN for L2 in Ls if L2 >= L)]
        return min(ok) if ok else n
    ts = {l: tstar(res["b1"][l]) for l in D2_LANGS}
    # refine: the odd block below each even t*
    for l in D2_LANGS:
        L = ts[l] - 1
        if L >= 0 and str(L) not in res["b1"][l]:
            R.chk()
            out = D.tail_score(S["m"], S["tok"], T[l], [D.Block(L, FM[l])])
            res["b1"][l][str(L)] = r1(D.retention(teach[l], out[f"block{L}"])["est"])
        ts[l] = tstar(res["b1"][l])
    res["t_star"] = ts
    t = max(ts.values())
    res["t_star_model"] = t
    wins = [(a, t) for a in range(0, t, 2)] + [(0, n)]
    for l in D2_LANGS:
        R.chk()
        out = D.tail_score(S["m"], S["tok"], T[l], [MM.Window(a, b, FM[l], win_name((a, b))) for a, b in wins])
        res["windows"][l] = {win_name(w): r1(D.retention(teach[l], out[win_name(w)])["est"]) for w in wins}
    good = [w for w in wins[:-1] if all((res["windows"][l][win_name(w)] or 0) >= RET_MIN for l in D2_LANGS)]
    best = max(good, key=lambda w: w[0]) if good else (0, n)
    res["per_lang_smallest"] = {}
    for l in D2_LANGS:
        g = [w for w in wins[:-1] if (res["windows"][l][win_name(w)] or 0) >= RET_MIN]
        res["per_lang_smallest"][l] = win_name(max(g, key=lambda w: w[0])) if g else None
    res["window"] = list(best)
    res["window_fraction_of_depth"] = [r1(best[0] / n, 3), r1(best[1] / n, 3)]
    res["narrow"] = bool(good) and (best[1] - best[0]) <= n / 2       # Q1 "narrow" = at most half the depth (logged rule)
    S["W2"] = best
    return res


def d3_windows(S):
    n = S["n_layers"]
    a, b = S.get("W2", (0, n))
    ws = [(a, b), (max(a - 2, 0), b), (max(a - 4, 0), b), (0, n)]
    out = []
    for w in ws:
        if w not in out:
            out.append(w)
    return out


def base_scores(R, S, langs):
    """Closed-book and teacher rows for the eval items (template 0, both worlds), cached."""
    for l in langs:
        if l in S["closed"]:
            continue
        R.chk()
        S["items"][l] = build_items(S, S["facts"], l)
        cl, te = S["items"][l]
        S["closed"][l] = sc(S, cl); S["teacher"][l] = sc(S, te)
        R.dump(f"closed/{l}", S["closed"][l]); R.dump(f"teacher/{l}", S["teacher"][l])
        R.out.setdefault("base", {})[l] = {"closed": summ(S["closed"][l]), "teacher": summ(S["teacher"][l])}
    R.save()


def cfg_eval(R, S, res, name, langs, make_bank):
    """make_bank(lang) -> (bank, rows); records summary + recovery per language under res['configs'][name]."""
    out = res.setdefault("configs", {}).setdefault(name, {})
    for l in langs:
        if l in out:
            continue
        R.chk()
        bank, rows = make_bank(l)
        rr = sc(S, S["items"][l][0], bank, rows)
        R.dump(f"{name}/{l}", rr)
        s = summ(rr)
        c, t = R.out["base"][l]["closed"]["acc"]["est"], R.out["base"][l]["teacher"]["acc"]["est"]
        s["recovery"] = rec(s["acc"]["est"], c, t)
        if "paired" in s and "paired" in R.out["base"][l]["closed"]:
            s["recovery_paired"] = rec(s["paired"]["est"], R.out["base"][l]["closed"]["paired"]["est"],
                                       R.out["base"][l]["teacher"]["paired"]["est"])
        out[l] = s
        R.save()
        del bank


def mean_rec(cfg, langs):
    v = [cfg[l]["recovery"] for l in langs if l in cfg and cfg[l].get("recovery") is not None]
    return r1(float(np.mean(v))) if v else None


def step_D3(R, S):
    langs = LANGS[R.a.model]
    base_scores(R, S, langs)
    res = {"windows": [list(w) for w in d3_windows(S)]}
    R.out["steps"]["D3"] = res
    ws = d3_windows(S)
    allW = sorted({l for w in ws for l in wlayers(w)})
    kv = {"TRIPLE": capture_facts(S, S["facts"], "AB", "TRIPLE", allW)}
    for w in ws:
        cfg_eval(R, S, res, f"TRIPLE/standalone/{win_name(w)}", langs,
                 lambda l, w=w: single_bank(S, kv["TRIPLE"], S["items"][l][0], wlayers(w)))
    w0 = ws[0]

    def inprompt(l, w=w0):
        te = S["items"][l][1]
        kvs = MM.capture_kv(S["m"], [it["prompt"] for it in te], [it["fact_pos"] for it in te], S["tok"].pad_token_id,
                            keep=wlayers(w))
        return MM.build_bank(S["m"], [[x] for x in kvs], wlayers(w), "SEQ"), list(range(len(te)))
    cfg_eval(R, S, res, f"TRIPLE/in_prompt/{win_name(w0)}", langs, inprompt)
    kv["SENTENCE"] = capture_facts(S, S["facts"], "AB", "SENTENCE", allW)
    for w in ws:
        cfg_eval(R, S, res, f"SENTENCE/standalone/{win_name(w)}", langs,
                 lambda l, w=w: single_bank(S, kv["SENTENCE"], S["items"][l][0], wlayers(w)))
    choose_d3(S, res, langs)
    S["kv_eval"] = kv
    return res


def choose_d3(S, res, langs):
    """Pre-registered (DECISIONS_LOG 30 Dec): window = the TRIPLE standalone window with the highest mean recovery over
    the non-English languages (tie: smaller window); format = the better of TRIPLE / SENTENCE at that window."""
    ne = [l for l in langs if l != "en"]
    cf = res.get("configs", {})
    best, bv = None, -1e9
    for w in d3_windows(S):
        v = mean_rec(cf.get(f"TRIPLE/standalone/{win_name(w)}", {}), ne)
        if v is not None and v > bv + 1e-9:
            best, bv = w, v
    if best is None:
        return
    fmt = "TRIPLE"
    vs = mean_rec(cf.get(f"SENTENCE/standalone/{win_name(best)}", {}), ne)
    if vs is not None and vs > bv:
        fmt = "SENTENCE"
    res["chosen"] = {"window": list(best), "format": fmt, "mean_recovery_non_en": bv, "sentence_at_window": vs}
    S["W3"], S["FMT"] = best, fmt


def step_D4(R, S):
    langs = D4_LANGS
    base_scores(R, S, langs)
    W = S.get("W3") or S.get("W2") or (0, S["n_layers"])
    fmt = S.get("FMT", "TRIPLE")
    Wl = wlayers(W)
    res = {"window": list(W), "format": fmt}
    R.out["steps"]["D4"] = res
    big = R.a.model == "q15"
    sizes = [1, 4, 100, 400, 1600] if big else [1, 400]
    F = S["facts"]
    allF = F
    if 1600 in sizes:
        allF = sorted([f for s in ("P1", "P2", "C1", "C2") for f in load_facts(S["facts_path"], s)], key=lambda f: f["fact_id"])
        if R.a.quick:
            ids = {f["fact_id"] for f in F}
            allF = sorted(F + [f for f in allF if f["fact_id"] not in ids][:3 * len(F)], key=lambda f: f["fact_id"])
        assert {f["fact_id"] for f in F} <= {f["fact_id"] for f in allF}
    have = S.get("kv_eval", {}).get(fmt)
    kv = capture_facts(S, [f for f in allF if not (have and (f["fact_id"], "A") in have)], "AB", fmt, Wl)
    if have:
        kv.update({k: {l: v[l] for l in Wl} for k, v in have.items()})
    ents = sorted({f["entity"] for f in F})
    groups = {e: i * 4 // len(ents) for i, e in enumerate(ents)}            # 4 fixed groups of 25 entities (100 facts)
    byent = {}
    for f in F:
        byent.setdefault(f["entity"], []).append(f)

    def rows_for(size, items):
        keys, rows = {}, []
        for it in items:
            w = it["world"]
            if size == 1:
                k = ("1", it["fact_id"], w); fl = [it["fact_id"]]
            elif size == 4:
                k = ("4", it["entity"], w); fl = sorted(f["fact_id"] for f in byent[it["entity"]])
            elif size == 100:
                g = groups[it["entity"]]; k = ("100", g, w)
                fl = sorted(f["fact_id"] for f in F if groups[f["entity"]] == g)
            elif size == 400:
                k = ("400", w); fl = sorted(f["fact_id"] for f in F)
            else:
                k = ("1600", w); fl = [f["fact_id"] for f in allF]
            if k not in keys:
                keys[k] = (len(keys), fl, w)
            rows.append(keys[k][0])
        return [(fl, w) for _, fl, w in sorted(keys.values())], rows

    vals = {}
    for f in allF:
        for w in "AB":
            vals[(f["fact_id"], w)] = (f["entity"], f["relation"], f["answer_" + w])
    for size in sizes:
        for scheme in (["SEQ"] if size == 1 else ["SEQ", "PAR"]):
            name = f"bank{size}/{scheme}"
            out = res.setdefault("configs", {}).setdefault(name, {})
            for l in langs:
                if l in out:
                    continue
                R.chk(3.0 if size >= 400 else 1.5)
                items = S["items"][l][0]
                spec, rows = rows_for(size, items)
                bank = MM.build_bank(S["m"], [[{x: kv[(fid, w)][x] for x in Wl} for fid in fl] for fl, w in spec], Wl, scheme)
                rr = sc(S, items, bank, rows)
                R.dump(f"D4/{name}/{l}", rr)
                s = summ(rr)
                s["recovery"] = rec(s["acc"]["est"], R.out["base"][l]["closed"]["acc"]["est"],
                                    R.out["base"][l]["teacher"]["acc"]["est"])
                s["bank_tokens"] = int(bank.M)
                inter, wrong = 0, 0                                  # another bank entity's value for the same relation
                for k, (it, r) in enumerate(zip(items, rr)):
                    if r["correct"]:
                        continue
                    wrong += 1
                    fl, w = spec[rows[k]]
                    others = {vals[(fid, w)][2] for fid in fl
                              if vals[(fid, w)][1] == it["relation"] and vals[(fid, w)][0] != it["entity"]}
                    inter += r["pred"] in others
                s["interference_pct_all"] = r1(100 * inter / max(len(items), 1))
                s["interference_pct_of_wrong"] = r1(100 * inter / max(wrong, 1))
                out[l] = s
                R.save()
                del bank
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
    # reference: the same 400 fact texts in the prompt (shared prefix computed once per language and world)
    ref = res.setdefault("configs", {}).setdefault("prompt400/reference", {})
    for l in langs:
        if l in ref:
            continue
        R.chk(3.0)
        rr_all, dropped = [], 0
        for w in "AB":
            items = [it for it in S["items"][l][0] if it["world"] == w]
            lines = "\n".join(fact_text(S["A"], f, w, "TRIPLE")[0] for f in sorted(F, key=lambda f: f["fact_id"]))
            instr = S["A"].instruction(l)
            q0 = "\u0001"
            text = S["tok"].apply_chat_template([{"role": "system", "content": XM.EVAL_SYSTEM},
                                                 {"role": "user", "content": instr + "\n" + lines + "\n" + q0}],
                                                tokenize=False, add_generation_prompt=True)
            cut = text.index(q0)
            enc = S["tok"](text, add_special_tokens=False, return_offsets_mapping=True)
            P = sum(1 for (a, b) in enc["offset_mapping"] if b <= cut)
            prefix = enc["input_ids"][:P]
            kvp = MM.capture_kv(S["m"], [prefix], [list(range(P))], S["tok"].pad_token_id)[0]
            bank = MM.build_bank(S["m"], [[kvp]], list(range(S["n_layers"])), "SEQ")
            byid = {f["fact_id"]: f for f in F}
            tails, keep = [], []
            for it in items:
                f = byid[it["fact_id"]]
                q = (f["questions_en_heldout"][it["template"]] if l == "en" else
                     S["A"].question_sets(l, f["relation"])[1][it["template"]].format(E=f["entity"]))
                full = prompt_ids(S["tok"], q, instr, "eval", lines)
                if full[:P] != prefix:
                    dropped += 1
                    continue
                tails.append({**it, "prompt": full[P:]}); keep.append(it)
            rr_all += sc(S, tails, bank, [0] * len(tails))
            del bank, kvp
        s = summ(rr_all)
        s["recovery"] = rec(s["acc"]["est"], R.out["base"][l]["closed"]["acc"]["est"], R.out["base"][l]["teacher"]["acc"]["est"])
        s["dropped_items"] = dropped
        ref[l] = s
        R.save()
    # scheme choice for later steps (pre-registered): SEQ vs PAR at bank 400 by mean non-English recovery (tie: SEQ)
    c = res["configs"]
    ne = [l for l in langs if l != "en"]
    seq, par = mean_rec(c.get("bank400/SEQ", {}), ne), mean_rec(c.get("bank400/PAR", {}), ne)
    S["SCHEME"] = "PAR" if (seq is not None and par is not None and par > seq) else "SEQ"
    res["scheme_chosen"] = S["SCHEME"]
    return res


def step_D5(R, S):
    W = S.get("W3") or S.get("W2") or (0, S["n_layers"])
    Wl, fmt, scheme = wlayers(W), S.get("FMT", "TRIPLE"), S.get("SCHEME", "SEQ")
    m, tok, A = S["m"], S["tok"], S["A"]
    F1 = sorted(load_facts(S["facts_path"], "P1"), key=lambda f: f["fact_id"])
    if R.a.quick:
        F1 = F1[:4 * R.a.quick]
    res = {"window": list(W), "format": fmt, "scheme": scheme, "n_facts": len(F1), "runs": {}}
    R.out["steps"]["D5"] = res
    kv = capture_facts(S, F1, "AB", fmt, Wl)
    body, head = body_head(m)
    dev = S["dev"]
    hw = head.weight.float()
    hb = head.bias.float() if getattr(head, "bias", None) is not None else None
    en_instr = A.instruction("en")
    evl = {}
    for l in D5_LANGS:
        cl, te = [], []
        for w in "AB":
            c = items_for(F1, A, tok, w, l, l, "heldout", "closed")
            t = D.teacher_items(F1, A, tok, w, l)
            cl += [x for x in c if x["changed"]]; te += [x for x in t if x["changed"]]
        evl[l] = (cl, te)
    base = res.setdefault("base", {})
    for l in D5_LANGS:
        R.chk()
        cl, te = evl[l]
        exact = {}
        for w in "AB":
            bank = MM.build_bank(m, [[{x: kv[(f["fact_id"], w)][x] for x in Wl} for f in F1]], Wl, scheme)
            sub = [it for it in cl if it["world"] == w]
            exact[w] = sc(S, sub, bank, [0] * len(sub))
            del bank
        base[l] = {"closed": summ(sc(S, cl)), "teacher": summ(sc(S, te)), "exact_bank": summ(exact["A"] + exact["B"])}
        R.save()

    def train(k, w, steps, tag):
        rng = random.Random(f"{SEED}:d5:{k}:{w}")
        init = {x: (torch.stack([kv[(f["fact_id"], w)][x][0][-k:] for f in F1]).reshape(-1, *kv[(F1[0]["fact_id"], w)][x][0].shape[1:]),
                    torch.stack([kv[(f["fact_id"], w)][x][1][-k:] for f in F1]).reshape(-1, *kv[(F1[0]["fact_id"], w)][x][1].shape[1:]))
                for x in Wl}
        rows0 = [[{x: (init[x][0][i * k:(i + 1) * k], init[x][1][i * k:(i + 1) * k]) for x in Wl} for i in range(len(F1))]]
        bank = MM.build_bank(m, rows0, Wl, scheme, dtype=torch.float32)
        k0 = {x: bank.k[x].detach().clone() for x in Wl}
        v0 = {x: bank.v[x].detach().clone() for x in Wl}
        params = []
        for x in Wl:
            bank.k[x].requires_grad_(True); bank.v[x].requires_grad_(True)
            params += [bank.k[x], bank.v[x]]
        opt = torch.optim.Adam(params, lr=1e-3)
        ex = []
        for f in F1:
            g = A.canonical(f["pool"], f["answer_" + w], "en")
            ctx = f["entity"] + SEP + A.relation_name("en", f["relation"]) + ": " + g
            cont = answer_ids(tok, g)
            for q in f["questions_en"]:
                ex.append((prompt_ids(tok, q, en_instr, "eval", ctx), prompt_ids(tok, q, en_instr, "eval"), cont))
        log = []
        t0 = time.time()
        for step in range(1, steps + 1):
            R.chk(2.0)
            bt = [ex[rng.randrange(len(ex))] for _ in range(32)]

            def run(seqs, with_bank, grad):
                L = max(len(s) for s in seqs)
                ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
                msk = torch.zeros((len(seqs), L), dtype=torch.long)
                for b, s in enumerate(seqs):
                    ids[b, :len(s)] = torch.tensor(s); msk[b, :len(s)] = 1
                off = int(bank.offset[0]) if with_bank else 0
                pos = off + torch.arange(L)[None].expand(len(seqs), L)
                ctxm = contextlib.nullcontext() if grad else torch.no_grad()
                with ctxm, MM.mem_ctx(bank if with_bank else None, torch.zeros(len(seqs), dtype=torch.long, device=dev)), XM.autocast():
                    return body(input_ids=ids.to(dev), attention_mask=msk.to(dev), position_ids=pos.to(dev),
                                use_cache=False).last_hidden_state
            hT = run([pT + c[:-1] for pT, _, c in bt], False, False)
            with train_attention():
                hS = run([pS + c[:-1] for _, pS, c in bt], True, True)
            rr, pt, ps = [], [], []
            for b, (pT, pS, c) in enumerate(bt):
                for j in range(len(c)):
                    rr.append(b); pt.append(len(pT) - 1 + j); ps.append(len(pS) - 1 + j)
            rr_t = torch.tensor(rr, device=dev)
            with torch.autocast(device_type=dev.type, enabled=False):
                lpT = torch.log_softmax(torch.nn.functional.linear(hT[rr_t, torch.tensor(pt, device=dev)].float(), hw, hb), -1)
                lpS = torch.log_softmax(torch.nn.functional.linear(hS[rr_t, torch.tensor(ps, device=dev)].float(), hw, hb), -1)
                kl = torch.nn.functional.kl_div(lpS, lpT, log_target=True, reduction="batchmean")
                reg = torch.stack([((bank.k[x] - k0[x]) ** 2).sum() / (k0[x] ** 2).sum() for x in Wl]
                                  + [((bank.v[x] - v0[x]) ** 2).sum() / (v0[x] ** 2).sum() for x in Wl]).mean()
                loss = kl + 0.01 * reg
            if not torch.isfinite(loss):
                raise RuntimeError(f"HARDSTOP non-finite D5 loss at step {step}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step == 1 or step % 25 == 0 or step == steps:
                log.append({"step": step, "loss": float(loss), "kl": float(kl), "reg": float(reg)})
        for x in Wl:
            bank.k[x].requires_grad_(False); bank.v[x].requires_grad_(False)
        return bank, log, (time.time() - t0) / steps

    for k in (2, 1):
        if k == 1 and R.left() < 12:
            res["runs"]["1_slot"] = "skipped (time)"
            break
        name = f"{k}_slot"
        res["runs"][name] = {"states": {}}
        _, slog, sps = train(k, "A", 20, "smoke")
        res["runs"][name]["smoke"] = {"steps": 20, "s_per_step": r1(sps, 3), "last": slog[-1]}
        R.mark(f"D5 {name} smoke ok ({sps:.3f} s/step)")
        rows = {l: [] for l in D5_LANGS}
        for w in "AB":
            bank, log, sps = train(k, w, 300 if not R.a.quick else 3, "main")
            torch.save({"window": list(W), "scheme": scheme, "k": {x: bank.k[x].cpu() for x in Wl},
                        "v": {x: bank.v[x].cpu() for x in Wl}, "offset": bank.offset.cpu(), "mask": bank.mask.cpu()},
                       os.path.join(R.dir, f"d5_slots_{k}_P1{w}.pt"))
            res["runs"][name]["states"][f"P1{w}"] = {"log": log, "s_per_step": r1(sps, 3)}
            for l in D5_LANGS:
                sub = [it for it in evl[l][0] if it["world"] == w]
                rows[l] += sc(S, sub, bank, [0] * len(sub))
            del bank
            R.save()
        for l in D5_LANGS:
            s = summ(rows[l])
            c, e = base[l]["closed"]["paired"]["est"], base[l]["exact_bank"]["paired"]["est"]
            s["share_of_exact_gain_paired"] = rec(s["paired"]["est"], c, e)
            s["share_of_exact_gain_acc"] = rec(s["acc"]["est"], base[l]["closed"]["acc"]["est"], base[l]["exact_bank"]["acc"]["est"])
            res["runs"][name][l] = s
        R.mark(f"D5 {name} done")
    return res


def load_edits(S):
    p = os.path.join(S["data_diag"], "bmike_cf.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    return d


def step_D6(R, S):
    d = load_edits(S)
    if d is None:
        return {"status": "SKIPPED (no edit data in data_diag/bmike_cf.json)"}
    E = d["edits"][: (R.a.quick or len(d["edits"]))]
    W = S.get("W3") or S.get("W2") or (0, S["n_layers"])
    Wl, scheme = wlayers(W), S.get("SCHEME", "SEQ")
    m, tok, A = S["m"], S["tok"], S["A"]
    res = {"source": d.get("source"), "licence": d.get("licence"), "n_edits": len(E), "window": list(W), "scheme": scheme,
           "langs": {}}
    R.out["steps"]["D6"] = res
    seqs, spans = [], []
    for e in E:
        t = e["edit_en"]
        c0 = max(t.find(e["subject"]), 0)
        nw = e["en"]["new"]
        c1 = t.rfind(nw) + len(nw) if nw and t.rfind(nw) >= 0 else len(t)
        ids, sp = MM.standalone_fact(tok, t, c0, max(c1, c0 + 1))
        seqs.append(ids); spans.append(sp)
    kv = MM.capture_kv(m, seqs, spans, tok.pad_token_id, keep=Wl)
    single = MM.build_bank(m, [[x] for x in kv], Wl, scheme)
    allb = MM.build_bank(m, [kv], Wl, scheme)
    for l in ["en"] + D6_LANGS:
        if l != "en" and l not in LANGS[R.a.model] and l != "es":
            continue
        R.chk(2.0)
        instr = A.instruction(l) if l in A.templates else A.instruction("en")
        cl, te, row = [], [], []
        for i, e in enumerate(E):
            x = e.get(l)
            if not x or not x.get("query") or not x.get("new") or not x.get("old") or x.get("same_target"):
                continue
            for qi, q in enumerate(x["query"][:2]):
                base = {"fact_id": str(e["id"]), "entity": e["subject"], "relation": e.get("relation", "cf"), "changed": True,
                        "world": "A", "q_lang": l, "a_lang": l, "tset": "reliability", "template": qi, "condition": "closed",
                        "gold": x["new"], "other": x["old"], "sem": [x["new"], x["old"]],
                        "cands": [answer_ids(tok, x["new"]), answer_ids(tok, x["old"])]}
                cl.append({**base, "prompt": prompt_ids(tok, q, instr, "eval")})
                te.append({**base, "condition": "teacher", "prompt": prompt_ids(tok, q, instr, "eval", e["edit_en"])})
                row.append(i)
        if not cl:
            continue
        out = {"n_items": len(cl), "n_edits": len(set(row))}
        conds = {"closed": sc(S, cl), "teacher": sc(S, te), "slots_single": sc(S, cl, single, row),
                 "slots_bank_all": sc(S, cl, allb, [0] * len(cl))}
        for k, rr in conds.items():
            R.dump(f"D6/{k}/{l}", rr)
            out[k] = {"efficacy": r1(100 * np.mean([r["correct"] for r in rr]))}
        c, t = out["closed"]["efficacy"], out["teacher"]["efficacy"]
        for k in ("slots_single", "slots_bank_all"):
            out[k]["share_of_teacher_gain"] = rec(out[k]["efficacy"], c, t)
        if R.left() > 4:
            gen_items = list(range(min(len(cl), 200)))
            g_cl = [cl[k]["prompt"] for k in gen_items]
            g_te = [te[k]["prompt"] for k in gen_items]
            outs = {"closed": MM.mem_greedy(m, tok, g_cl, None, max_new_tokens=16),
                    "teacher": MM.mem_greedy(m, tok, g_te, None, max_new_tokens=16),
                    "slots_single": MM.mem_greedy(m, tok, g_cl, single, [row[k] for k in gen_items], max_new_tokens=16)}
            for k, o in outs.items():
                em, cont = [], []
                for gi, s in zip(gen_items, o):
                    e = E[row[gi]][l]
                    golds = [e["new"]] + list(e.get("new_aliases") or [])
                    em.append(any(norm_text(s) == norm_text(g) for g in golds))
                    cont.append(any(norm_text(g) and norm_text(g) in norm_text(s) for g in golds))
                out[k]["gen_exact_match"] = r1(100 * np.mean(em))
                out[k]["gen_contains"] = r1(100 * np.mean(cont))
                out[k]["gen_examples"] = o[:3]
        res["langs"][l] = out
        R.save()
    return res


def step_D7(R, S):
    p = os.path.join(S["data_diag"], "translit.json")
    if not os.path.exists(p):
        return {"status": "SKIPPED (no data_diag/translit.json)"}
    tr = json.load(open(p, encoding="utf-8"))["names"]
    W = S.get("W3") or S.get("W2") or (0, S["n_layers"])
    Wl, fmt = wlayers(W), S.get("FMT", "TRIPLE")
    res = {"window": list(W), "format": fmt, "langs": {}}
    R.out["steps"]["D7"] = res
    kv = S.get("kv_eval", {}).get(fmt) or capture_facts(S, S["facts"], "AB", fmt, Wl)
    for l in D7_LANGS:
        R.chk(2.0)
        nm = {e: v.get(l) for e, v in tr.items() if v.get(l)}
        F = [f for f in S["facts"] if f["entity"] in nm]
        cl, te = build_items(S, F, l, name_map=nm)
        c, t = sc(S, cl), sc(S, te)
        bank, rows = single_bank(S, {k: {x: v[x] for x in Wl} for k, v in kv.items()}, cl, Wl)
        s_ = sc(S, cl, bank, rows)
        out = {"n_facts": len(F), "closed": summ(c), "teacher": summ(t), "slots": summ(s_)}
        out["slots"]["recovery"] = rec(out["slots"]["acc"]["est"], out["closed"]["acc"]["est"], out["teacher"]["acc"]["est"])
        lat = R.out.get("base", {}).get(l)
        if lat:
            out["latin_teacher_acc"] = lat["teacher"]["acc"]["est"]
            cfg = R.out["steps"].get("D3", {}).get("configs", {}).get(f"{fmt}/standalone/{win_name(W)}", {}).get(l)
            if cfg:
                out["latin_slots_acc"] = cfg["acc"]["est"]
        res["langs"][l] = out
        R.save()
    return res


def step_D8(R, S):
    W = S.get("W3") or S.get("W2") or (0, S["n_layers"])
    Wl, fmt = wlayers(W), S.get("FMT", "TRIPLE")
    m, tok, A = S["m"], S["tok"], S["A"]
    langs = LANGS[R.a.model]
    res = {"window": list(W), "format": fmt, "langs": {}}
    R.out["steps"]["D8"] = res
    kv = S.get("kv_eval", {}).get(fmt) or capture_facts(S, S["facts"], "AB", fmt, Wl)
    Fc = sorted([f for f in S["facts"] if f["changed"]], key=lambda f: f["fact_id"])[:100]
    byid = {f["fact_id"]: f for f in Fc}
    for l in langs:
        R.chk(2.0)
        cl, te = build_items(S, Fc, l)
        bank, rows = single_bank(S, {k: {x: v[x] for x in Wl} for k, v in kv.items()}, cl, Wl)
        outs = {"teacher": MM.mem_greedy(m, tok, [it["prompt"] for it in te], None, max_new_tokens=12),
                "slots": MM.mem_greedy(m, tok, [it["prompt"] for it in cl], bank, rows, max_new_tokens=12)}
        o = {"n": len(cl)}
        for k, gen in outs.items():
            em, scr = [], []
            for it, s in zip(cl, gen):
                f = byid[it["fact_id"]]
                gold = {norm_text(x) for x in [A.canonical(f["pool"], it["gold"], l)] + A.aliases(f["pool"], it["gold"], l)}
                em.append(norm_text(s) in gold); scr.append(in_target_script(s, l))
            o[k] = {"exact_match": r1(100 * np.mean(em)), "target_script_pct": r1(100 * np.mean(scr)), "examples": gen[:4]}
        if l != "en":
            ucl = D.add_en_cands(cl, A, tok, Fc); ute = D.add_en_cands(te, A, tok, Fc)
            for k, rr in (("teacher", sc(S, ute)), ("slots", sc(S, ucl, bank, rows))):
                d = [r for r in rr if r.get("differs")]
                o[k]["fidelity_summed"] = r1(100 * np.mean([not r.get("switch_en") for r in d])) if d else None
                o[k]["fidelity_norm"] = r1(100 * np.mean([not r.get("switch_en_norm") for r in d])) if d else None
                o[k]["fidelity_n"] = len(d)
        res["langs"][l] = o
        R.save()
        del bank
    return res


def step_D9(R, S):
    W = S.get("W3") or S.get("W2") or (0, S["n_layers"])
    Wl, fmt, scheme = wlayers(W), S.get("FMT", "TRIPLE"), S.get("SCHEME", "SEQ")
    m, tok, A = S["m"], S["tok"], S["A"]
    kv = S.get("kv_eval", {}).get(fmt) or capture_facts(S, S["facts"], "A", fmt, Wl)
    bank = MM.build_bank(m, [[{x: kv[(f["fact_id"], "A")][x] for x in Wl} for f in sorted(S["facts"], key=lambda f: f["fact_id"])]],
                         Wl, scheme)
    FD = sorted(load_facts(S["facts_path"], "D"), key=lambda f: f["fact_id"])
    if R.a.quick:
        FD = FD[:4 * R.a.quick]
    res = {"window": list(W), "scheme": scheme, "bank_facts": len(S["facts"]), "split_D_facts": len(FD), "closed": {},
           "supplied": {}, "ppl": {}}
    R.out["steps"]["D9"] = res
    for l in LANGS[R.a.model]:
        R.chk(1.5)
        it = [x for x in items_for(FD, A, tok, "A", l, l, "heldout", "closed") if x["template"] == 0]
        a, b = sc(S, it), sc(S, it, bank, [0] * len(it))
        res["closed"][l] = {"parent_acc": r1(100 * np.mean([r["correct"] for r in a])),
                            "bank_acc": r1(100 * np.mean([r["correct"] for r in b])),
                            "pred_changed_pct": r1(100 * np.mean([x["pred"] != y["pred"] for x, y in zip(a, b)]))}
        R.save()
    for l in C.LANGS:
        R.chk(1.5)
        it = [x for x in items_for(FD, A, tok, "A", l, l, "heldout", "context") if x["template"] == 0]
        a, b = sc(S, it), sc(S, it, bank, [0] * len(it))
        res["supplied"][l] = {"parent_acc": r1(100 * np.mean([r["correct"] for r in a])),
                              "bank_acc": r1(100 * np.mean([r["correct"] for r in b]))}
        R.save()
    bs = belebele_sets(S["data"])
    for l in C.LANGS:
        R.chk(1.5)
        docs = bs[l]["dec_docs"][: (4 if R.a.quick else None)]
        seqs = [tok(d_, add_special_tokens=False)["input_ids"][:512] for d_ in docs]
        n0, c0 = MM.mem_nll(m, seqs, tok.pad_token_id, None)
        n1, c1 = MM.mem_nll(m, seqs, tok.pad_token_id, bank)
        res["ppl"][l] = {"parent": r1(math.exp(n0 / c0), 3), "bank": r1(math.exp(n1 / c1), 3),
                         "ratio": r1(math.exp(n1 / c1 - n0 / c0), 4)}
        R.save()
    return res


def final_ckpt(log: dict) -> str:
    """train_writer records saved states in log["ckpts"] (it has no top-level "path"); the last one is the final state."""
    assert log.get("ckpts"), f"no checkpoint saved (status {log.get('status')}, final step {log.get('final_step')})"
    return log["ckpts"][-1]["path"]


def step_D10(R, S):
    from xl.writers import load_state, train_writer
    tok, A = S["tok"], S["A"]
    F1 = sorted(load_facts(S["facts_path"], "P1"), key=lambda f: f["fact_id"])
    if R.a.quick:
        F1 = F1[:4 * R.a.quick]
    spec = C.WRITERS["lora"]
    res = {"recipe": {"rank": spec["rank"], "alpha": spec["alpha"], "lr": 2e-4, "steps": 150}, "attempts": []}
    R.out["steps"]["D10"] = res
    teacher = {}
    for l in D10_LANGS:
        R.chk(2.0)
        te = [x for w in "AB" for x in D.teacher_items(F1, A, tok, w, l)]
        teacher[l] = sc(S, te)
    for steps in (150, 300):
        if steps == 300 and (res["attempts"] and res["attempts"][-1]["en_heldout"] >= 80):
            break
        R.chk(14.0 if steps == 150 else 20.0)
        att = {"steps": steps if not R.a.quick else 2, "states": {}}
        rows = {l: [] for l in D10_LANGS}
        en_acc = []
        for w in "AB":
            od = os.path.join(R.dir, "states", f"lora_{steps}", f"P1{w}")
            with train_attention():
                log = train_writer("lora", spec, F1, w, tok, od, 2e-4, "P1", stop_step=att["steps"],
                                   model_id=S["model_dir"], only_final=True, should_stop=lambda: R.left() < 3)
            if log.get("status") != "ok" or log.get("nonfinite_step"):
                raise RuntimeError(f"HARDSTOP D10 training {w}: {log.get('status')} {log.get('nonfinite_step')}")
            lm, _ = load_state("lora", final_ckpt(log), S["model_dir"]); lm.eval()
            for l in D10_LANGS:
                it = items_for(F1, A, tok, w, l, l, "heldout", "closed")
                rows[l] += sc({**S, "m": lm}, it)
            en_acc.append(100 * np.mean([r["correct"] for r in rows["en"] if r["world"] == w]))
            att["states"][f"P1{w}"] = {"final_step": log.get("final_step"), "train_min": r1(log.get("train_min"), 2),
                                       "en_heldout": r1(en_acc[-1])}
            del lm
            torch.cuda.empty_cache()
        att["en_heldout"] = r1(float(np.mean(en_acc)))
        for l in D10_LANGS:
            s = summ(rows[l]); s["teacher"] = summ(teacher[l])
            if l != "en":
                s["gap_beyond_test_loss"] = ci(Mx.gap_beyond_supplied(rows["en"], rows[l], teacher["en"], teacher[l]))
            att[l] = s
        res["attempts"].append(att)
        R.save()
    return res


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--run", default=None)
    ap.add_argument("--data", default="data")
    ap.add_argument("--data-b6", default="data_b6")
    ap.add_argument("--data-diag", default="data_diag")
    ap.add_argument("--max-minutes", type=float, required=True)
    ap.add_argument("--model-path", default=None, help="local model dir (dry runs) instead of the hub id")
    ap.add_argument("--quick", type=int, default=0, help="dry run: number of entities")
    ap.add_argument("--only", default=None, help="comma-separated steps (dry runs)")
    ap.add_argument("--dry", action="store_true", help="dry run on a random model: a T5 failure does not stop the run")
    a = ap.parse_args()
    a.run = a.run or os.path.join("runs", "diag", a.model)
    R = Run(a)
    status = "DONE"
    try:
        mid = a.model_path or MODELS[a.model][0]
        rev = None if a.model_path else MODELS[a.model][1]
        tok = load_tokenizer(mid, revision=rev)
        m = load_model(mid, dtype=torch.float32, revision=rev)
        MM.install(m)
        A, errs = load_assets(a.data, a.data_b6)
        assert not errs, errs[:5]
        fp = os.path.join(a.data, "facts_v2.jsonl")
        if a.model == "q15":
            P = load_facts(fp, "P1") + load_facts(fp, "P2")
            ents = D.subset_entities(P)
            facts = [f for f in P if f["entity"] in ents]
        else:
            facts = load_facts(fp, "P1")
        if a.quick:
            keep = sorted({f["entity"] for f in facts})[:a.quick]
            facts = [f for f in facts if f["entity"] in keep]
        facts = sorted(facts, key=lambda f: f["fact_id"])
        S = {"m": m, "tok": tok, "A": A, "facts": facts, "facts_path": fp, "data": a.data, "data_diag": a.data_diag,
             "dev": next(m.parameters()).device, "n_layers": MM.n_layers(m), "items": {}, "closed": {}, "teacher": {},
             "model_dir": mid}
        R.out.update({"n_layers": S["n_layers"], "n_eval_facts": len(facts), "kv_heads_head_dim": list(MM.head_shape(m)),
                      "torch": torch.__version__, "eos_token": tok.convert_ids_to_tokens(XM.im_end_id(tok))})
        R.mark("setup done (FP32 weights)")
        steps = PLAN[a.model] if not a.only else a.only.split(",")
        for name in steps:
            if name != "T5" and "m_bf16" not in S:
                if torch.cuda.is_available():
                    m.to(torch.bfloat16)
                S["m_bf16"] = True
                if name != "T5":
                    R.mark("model cast to bf16 (Phase 1 scorer: bf16 weights, bf16 autocast)")
            fn = globals()[f"step_{name}"]
            for attempt in (1, 2):
                try:
                    R.chk()
                    t0 = time.time()
                    res = fn(R, S)
                    res["minutes"] = r1((time.time() - t0) / 60, 2)
                    R.out["steps"][name] = res
                    R.mark(f"{name} done ({res['minutes']} min)")
                    break
                except TimeUp as e:
                    R.out["steps"].setdefault(name, {})["stopped"] = f"time cap: {e}"
                    R.mark(f"{name} stopped at the time cap")
                    raise
                except Exception as e:
                    msg = f"{type(e).__name__}: {e}"
                    R.out["steps"].setdefault(name, {})[f"error_{attempt}"] = msg + "\n" + traceback.format_exc()[-2500:]
                    R.mark(f"{name} FAILED (attempt {attempt}): {msg[:200]}")
                    if "HARDSTOP" in msg:
                        raise
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            if name == "T5" and not R.out["steps"].get("T5", {}).get("pass"):
                first = R.out["steps"]["T5"]
                R.mark("T5 did not pass; second attempt (owner rule: skip the model only if T5 fails twice)")
                try:
                    res = fn(R, S)
                except Exception as e:
                    res = {"pass": False, "error": f"{type(e).__name__}: {e}"}
                res["first_attempt"] = first
                R.out["steps"]["T5"] = res
                if not res.get("pass") and not a.dry:
                    res["verdict"] = "FAILED twice: model skipped (no number counts)"
                    status = "T5_FAILED"
                    break
    except TimeUp:
        status = "DONE (time cap reached)"
    except Exception as e:
        status = f"ERROR {type(e).__name__}: {e}"
        R.out["traceback"] = traceback.format_exc()[-4000:]
    R.out["status"] = status
    R.out["minutes"] = r1((time.time() - R.t0) / 60, 2)
    R.out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    R.pred.close()
    R.save()
    open(os.path.join(R.dir, "status.txt"), "w").write(status + "\n")
    print("FINAL", status, flush=True)


if __name__ == "__main__":
    main()
