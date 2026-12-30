"""CTW Rung 0 controller (owner instruction v2, 30 Dec 2026, section 3): measure every assumption. One model per VM.
Steps in the instruction's order (Step 0, R0.1, R0.6, R0.2, R0.3, R0.4, R0.5); each stops at the time cap and the rest is
recorded as not run. Choices: reports/DECISIONS_LOG.md, "Phase 1 final run: Concept-Targeted Writing" (items 1-17).

Usage (VM, repo root): python scripts/xl_ctw_r0.py --model q15|q7|l8 --max-minutes 40 [--quick N --model-path DIR]
Outputs (runs/ctw/r0_<model>): r0.json (all numbers), predictions.jsonl.gz, deltas/*.pt (oracle deltas, fp16),
neurons.pt (R0.6 attribution), status.txt."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import random
import subprocess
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
from xl import dossier as D                                   # noqa: E402
from xl import metrics as M                                   # noqa: E402
from xl import rpw as R                                       # noqa: E402
from xl.data import load_facts                                # noqa: E402
from xl.evaluate import SEP, items_for                        # noqa: E402
from xl.modeling import answer_ids, im_end_id, layers, load_model, load_tokenizer, prompt_ids   # noqa: E402

MODELS = {"q15": ("Qwen/Qwen2.5-1.5B-Instruct", C.MODEL_REV),
          "q7": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
          "l8": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659")}
LANGS = ["en", "de", "ru", "hi", "fr", "zh", "es"]
NON_EN = LANGS[1:]
SEED = 300101
ALPHAS = (1, 2, 4, 8)
BAND_W = 5
N_GEN = 200
GEN_TOK = 16
CTX_SEEDS = ["The", "Therefore", "Because", "I", "You"]          # MEMIT get_context_templates
GATE = dict(t_frac=0.85, t_flip=70.0, r_frac=0.85, r_en=0.9, r_flip_en=70.0, r_flip6=60.0, r_rec=0.9, c_diff=15.0, c_en=90.0)
MLAMA_VARIANT = "anytail"                                        # DECISIONS_LOG amendment, 30 Dec 13:50 UTC
# EasyEdit MEMIT hparams (hparams/MEMIT/qwen2.5-7b.yaml; llama-7b.yaml for Llama-3.1-8B, which has no MEMIT file; the
# 1.5B has 28 blocks like the 7B, so the same layers). Used when xl/editors.py is absent; Rung 1 asserts they agree.
MEMIT_HP = {k: {"layers": [4, 5, 6, 7, 8], "v_lr": 0.5, "v_num_grad_steps": 25, "v_weight_decay": 1e-3,
                "clamp_norm_factor": 4, "kl_factor": 0.0625, "mom2_update_weight": 15000, "mom2_n_samples": 100000}
            for k in ("q15", "q7", "l8")}
STEPS = ["step0", "r01", "r06", "r02", "r03", "gen", "r04", "r05"]
N_GRID = 25                                                     # dev entities for the R0.2/R0.3 grids (DECISIONS_LOG 30 Dec 14:40)


class TimeUp(Exception):
    pass


def r1(x, nd=1):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), nd)


def ci(b):
    return None if not b else {"est": r1(b["est"]), "lo": r1(b["lo"]), "hi": r1(b["hi"]), "n_entities": b["n_entities"]}


def _acc1(rs):
    """Entity-clustered item accuracy over whatever rows exist (one world or both), template-averaged per fact."""
    per, ent = {}, {}
    for r in rs:
        per.setdefault(r["fact_id"], []).append(float(r["correct"]))
        ent[r["fact_id"]] = r["entity"]
    return M.boot_mean(M.entity_means({f: (ent[f], float(np.mean(v))) for f, v in per.items()}), C.BOOT_DRAWS_DEV)


def summ(rows):
    """Per language: item accuracy, and changed paired on the (fact, template) items present in both worlds.
    Rows of one world only (a single-world state, or a run stopped at its time cap) give accuracy and no paired value."""
    out = {}
    for l, rs in D.by_lang(rows).items():
        ws = {}
        for r in rs:
            ws.setdefault((r["fact_id"], r["template"]), set()).add(r["world"])
        both = [r for r in rs if ws[(r["fact_id"], r["template"])] >= {"A", "B"}]
        s = D.lang_summary(both) if both else {}
        out[l] = {"n": len(rs), "n_paired_rows": len(both), "acc": ci(s.get("acc_all") if both else _acc1(rs)),
                  "paired": ci(s.get("changed_paired")), "changed_A": ci(s.get("changed_acc_A"))}
    return out


def est(s, l, k="paired"):
    v = (s.get(l) or {}).get(k)
    return None if v is None else v["est"]


def mean6(s, k="paired"):
    v = [est(s, l, k) for l in NON_EN]
    return None if any(x is None for x in v) else r1(float(np.mean(v)))


def sha_t(t):
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()


class Run:
    def __init__(self, a):
        self.a, self.t0 = a, time.time()
        self.dir = a.run
        os.makedirs(os.path.join(self.dir, "deltas"), exist_ok=True)
        self.out = {"model_key": a.model, "model": MODELS[a.model][0], "revision": MODELS[a.model][1], "status": "RUNNING",
                    "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), "max_minutes": a.max_minutes,
                    "steps": {}, "timeline": [], "quick": a.quick, "gates": GATE, "delta_sha256": {}}
        self.pred = gzip.open(os.path.join(self.dir, "predictions.jsonl.gz"), "at", encoding="utf-8")

    def left(self):
        return self.a.max_minutes - (time.time() - self.t0) / 60

    def chk(self, need=1.0):
        if self.left() < need:
            raise TimeUp(f"{self.left():.1f} min left")

    def mark(self, what):
        t = round((time.time() - self.t0) / 60, 2)
        self.out["timeline"].append({"t_min": t, "what": what})
        print(f"[{time.strftime('%H:%M:%S')}] {t:7.1f} min  {what}", flush=True)
        self.save()

    def save(self):
        tmp = os.path.join(self.dir, "r0.json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.out, fh, indent=1, ensure_ascii=False)
        os.replace(tmp, os.path.join(self.dir, "r0.json"))

    def dump(self, tag, rows):
        for r in rows:
            self.pred.write(json.dumps({"tag": tag, **{k: r.get(k) for k in ("fact_id", "world", "q_lang", "template",
                                                                             "pred", "gold", "correct", "uuid")}},
                                       ensure_ascii=False) + "\n")

    def save_delta(self, name, t):
        p = os.path.join(self.dir, "deltas", name + ".pt")
        torch.save(t.detach().half().cpu(), p)
        self.out["delta_sha256"][name] = sha_t(t)


# ---------------------------------------------------------------- items
def q_text(f, A, lang, tset, t):
    if lang == "en":
        return (f["questions_en"] if tset == "train" else f["questions_en_heldout"])[t]
    tr, ho = A.question_sets(lang, f["relation"])
    return (tr if tset == "train" else ho)[t].format(E=f["entity"])


def en_fact_line(f, A, world):
    return f["entity"] + SEP + A.relation_name("en", f["relation"]) + ": " + A.canonical(f["pool"], f["answer_" + world], "en")


def build(S, facts, lang, cond, world, templates=None, a_lang=None):
    """Closed-book or teacher (B0) eval items with the entity's last token (ent_pos) and, for the teacher, fact_pos."""
    tok, A = S["tok"], S["A"]
    a_lang = a_lang or lang
    byid = {f["fact_id"]: f for f in facts}
    out = []
    for it in items_for(facts, A, tok, world, lang, a_lang, "heldout", "closed", template_ids=templates):
        f = byid[it["fact_id"]]
        q, instr = q_text(f, A, lang, "heldout", it["template"]), A.instruction(lang)
        ctx = en_fact_line(f, A, world) if cond == "teacher" else None
        if ctx:
            it = {**it, "prompt": prompt_ids(tok, q, instr, "eval", ctx), "condition": "teacher"}
        it["ent_pos"] = CD.entity_last_token(tok, it["prompt"], q, instr, "eval", f["entity"], ctx)
        it["other"] = f["answer_" + ("B" if world == "A" else "A")]
        it["_q"], it["_instr"], it["_ctx"] = q, instr, ctx
        out.append(it)
    return out


def items_all(S, facts, cond, templates=None, langs=LANGS, worlds="AB"):
    key = (id(facts), cond, tuple(templates or ()), tuple(langs), worlds)
    if key not in S["cache"]:
        S["cache"][key] = [it for l in langs for w in worlds for it in build(S, facts, l, cond, w, templates)]
    return S["cache"][key]


def run_score(S, items, edits=(), knock=None):
    lp, nt = CT.score(S["m"], items, S["pad"], edits=edits, knock=knock)
    rows = CT.rows_from(items, lp, nt)
    for r, it in zip(rows, items):
        r["q_lang"] = it["q_lang"]
    return rows


def ent_edit(items, L, vec_of, scale=1.0):
    """Edit at block L, entity last token: vec_of(item) -> (d,) tensor."""
    vecs = torch.stack([vec_of(it) for it in items]).float() * scale
    return CT.Edit(layer=L, vecs=vecs, pos=[it["ent_pos"] for it in items])


# ---------------------------------------------------------------- greedy generation with prompt-pass edits
@torch.no_grad()
def greedy_edits(S, prompts, edit_layer=None, vecs=None, pos=None, max_new=GEN_TOK, batch=64):
    """Greedy decoding (left padding). If edit_layer is set, vecs[i] is added to that block's output at prompt position
    pos[i] in the prompt pass only (the cache carries it on)."""
    m, tok = S["m"], S["tok"]
    dev = next(m.parameters()).device
    stop = {im_end_id(tok), tok.eos_token_id}
    outs = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda k: -len(prompts[k]))
    for b0 in range(0, len(order), batch):
        ch = order[b0:b0 + batch]
        Lm = max(len(prompts[k]) for k in ch)
        ids = torch.full((len(ch), Lm), S["pad"], dtype=torch.long)
        am = torch.zeros((len(ch), Lm), dtype=torch.long)
        off = []
        for r, k in enumerate(ch):
            p = prompts[k]
            ids[r, Lm - len(p):] = torch.tensor(p)
            am[r, Lm - len(p):] = 1
            off.append(Lm - len(p))
        ids, am = ids.to(dev), am.to(dev)
        hk = None
        if edit_layer is not None:
            rows = torch.arange(len(ch), device=dev)
            pp = torch.tensor([off[r] + pos[k] for r, k in enumerate(ch)], device=dev)
            vv = torch.stack([vecs[k] for k in ch]).to(dev).float()

            def hook(mod, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] == 1:
                    return out
                h = h.clone()
                h[rows, pp] = (h[rows, pp].float() + vv).to(h.dtype)
                return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
            hk = layers(m)[edit_layer].register_forward_hook(hook)
        try:
            pos_ids = (am.cumsum(-1) - 1).clamp(min=0)
            with CT.autocast():
                o = m(input_ids=ids, attention_mask=am, position_ids=pos_ids, use_cache=True)
        finally:
            if hk:
                hk.remove()
        cache = o.past_key_values
        nxt = o.logits[:, -1].argmax(-1)
        gen = [[] for _ in ch]
        alive = torch.ones(len(ch), dtype=torch.bool, device=dev)
        last = pos_ids[:, -1]
        for t in range(max_new):
            for r in range(len(ch)):
                if alive[r]:
                    if int(nxt[r]) in stop:
                        alive[r] = False
                    else:
                        gen[r].append(int(nxt[r]))
            if not bool(alive.any()) or t == max_new - 1:
                break
            am = torch.cat([am, torch.ones((len(ch), 1), dtype=am.dtype, device=dev)], 1)
            last = last + 1
            with CT.autocast():
                o = m(input_ids=nxt[:, None], attention_mask=am, position_ids=last[:, None], past_key_values=cache,
                      use_cache=True)
            cache = o.past_key_values
            nxt = o.logits[:, -1].argmax(-1)
        for r, k in enumerate(ch):
            outs[k] = tok.decode(gen[r], skip_special_tokens=True)
    return outs


def gen_items(S, facts, n=N_GEN):
    """200 changed-fact (fact, world) pairs per language, seeded, template 0."""
    rng = random.Random(f"{SEED}:gen")
    ch = sorted(f["fact_id"] for f in facts if f["changed"])
    pairs = [(fid, w) for fid in ch for w in "AB"]
    return sorted(rng.sample(pairs, min(n, len(pairs))))


def em_rows(S, facts, pairs, lang, outs, items):
    A = S["A"]
    byid = {f["fact_id"]: f for f in facts}
    res = []
    for it, o in zip(items, outs):
        f = byid[it["fact_id"]]
        gold = {R.norm_text(x) for x in [A.canonical(f["pool"], it["gold"], lang)] + A.aliases(f["pool"], it["gold"], lang)}
        res.append({"fact_id": it["fact_id"], "world": it["world"], "out": o, "em": R.norm_text(o) in gold,
                    "script": R.in_target_script(o, lang)})
    return res


def gen_summary(res):
    return {"n": len(res), "exact_match_pct": r1(100 * np.mean([x["em"] for x in res])) if res else None,
            "target_script_pct": r1(100 * np.mean([x["script"] for x in res])) if res else None,
            "examples": [{k: x[k] for k in ("fact_id", "world", "out", "em")} for x in res[:4]]}


def gen_run(S, facts, vec_of=None, L=None, cond="closed"):
    """Free generation per language on the seeded changed-fact items; vec_of(item) -> delta at block L (or None)."""
    pairs = set(gen_items(S, facts))
    out = {}
    for l in LANGS:
        its = [it for w in "AB" for it in build(S, facts, l, cond, w, [0]) if (it["fact_id"], it["world"]) in pairs]
        if vec_of is None:
            outs = greedy_edits(S, [it["prompt"] for it in its])
        else:
            outs = greedy_edits(S, [it["prompt"] for it in its], L, [vec_of(it) for it in its], [it["ent_pos"] for it in its])
        out[l] = gen_summary(em_rows(S, facts, pairs, l, outs, its))
    return out


# ---------------------------------------------------------------- Step 0
def step_step0(Rn, S):
    res = {}
    for name, facts in (("dev", S["dev"]), ("p", S["P"])):
        for cond in ("closed", "teacher"):
            Rn.chk(2)
            rows = run_score(S, items_all(S, facts, cond, [0]))
            Rn.dump(f"step0/{name}/{cond}", rows)
            s, s0 = summ(rows), summ([r for r in rows if r["template"] == 0])
            S["ref"][(name, cond)], S["ref"][(name, cond, 0)] = s, s0
            res[f"{name}_{cond}"], res[f"{name}_{cond}_t0"] = s, s0
            res[f"{name}_{cond}_mean6"], res[f"{name}_{cond}_t0_mean6"] = mean6(s), mean6(s0)
        Rn.mark(f"step0 {name}: teacher 6-lang {res[name + '_teacher_mean6']}, closed {res[name + '_closed_mean6']}")
    return res


# ---------------------------------------------------------------- R0.1 entity representation across languages
def step_r01(Rn, S):
    top = (2 * S["nb"]) // 3
    blocks = list(range(top + 1))
    its = {l: build(S, S["dev"], l, "closed", "A", [0]) for l in LANGS}
    ids = [it["fact_id"] for it in its["en"]]
    assert all([it["fact_id"] for it in its[l]] == ids for l in LANGS)
    rel = [it["relation"] for it in its["en"]]
    ent = [it["entity"] for it in its["en"]]
    st = {l: F.normalize(CT.capture(S["m"], [it["prompt"] for it in its[l]], S["pad"], [[it["ent_pos"]] for it in its[l]],
                                    blocks, site="mlp_in")[:, :, 0], dim=-1) for l in LANGS}        # (N, nb, d)
    groups = {}
    for i, r in enumerate(rel):
        groups.setdefault(r, []).append(i)
    res = {"blocks": blocks, "n_items": len(ids)}
    for l in NON_EN:
        same, other, near = np.zeros(len(blocks)), np.zeros(len(blocks)), np.zeros(len(blocks))
        for g in groups.values():
            if len(g) < 2:
                continue
            gi = torch.tensor(g)
            M = torch.einsum("ibd,jbd->bij", st["en"][gi], st[l][gi])                          # (nb, g, g)
            d = torch.diagonal(M, dim1=1, dim2=2)
            same += d.sum(-1).numpy()
            other += ((M.sum(-1) - d) / (len(g) - 1)).sum(-1).numpy()
            near += (M.argmax(-1) == torch.arange(len(g))).float().sum(-1).numpy()
        n = sum(len(g) for g in groups.values() if len(g) >= 2)
        same, other, near = same / n, other / n, 100 * near / n
        res[l] = {"cos_same": [r1(x, 3) for x in same], "cos_other": [r1(x, 3) for x in other],
                  "nearest_pct": [r1(x) for x in near], "mean_cos_same": r1(same.mean(), 3),
                  "mean_cos_other": r1(other.mean(), 3), "mean_nearest_pct": r1(near.mean()),
                  "best_block": blocks[int(near.argmax())], "best_nearest_pct": r1(near.max())}
    return res


# ---------------------------------------------------------------- R0.6 native facts and the memory-circuit profile
def native_select(Rn, S):
    """mLAMA candidates in their seeded order, scored in chunks of 300 until 300 are answered correctly in all 7 languages
    (the selection rule of item 4; chunking only skips candidates after the 300th kept one)."""
    cands, pools = CD.load_mlama(S["data_ctw"], MLAMA_VARIANT)
    if Rn.a.quick:
        cands = cands[:60]
    keep, seen, acc = [], 0, {l: [0, 0] for l in LANGS}
    for c0 in range(0, len(cands), 300):
        chunk = cands[c0:c0 + 300]
        ok = {c["uuid"]: True for c in chunk}
        for l in LANGS:
            its = CD.mlama_items(S["tok"], chunk, pools, l, with_tail=True)
            lp, nt = CT.score(S["m"], its, S["pad"])
            for k, it in enumerate(its):
                c = it["sem"][int(lp[k, :len(it["cands"])].argmax())] == it["gold"]
                acc[l][0] += c
                acc[l][1] += 1
                ok[it["uuid"]] = ok[it["uuid"]] and c
        seen += len(chunk)
        keep += [c for c in chunk if ok[c["uuid"]]]
        if len(keep) >= 300:
            break
    keep = keep[:300]
    if Rn.a.quick and len(keep) < 6:                         # dry run on a random tiny model: nothing is answered
        keep = cands[:9]
    nd = min(100, len(keep) // 3) if Rn.a.quick else 100
    S["native"] = {"dev": keep[:nd], "test": keep[nd:nd + 200], "pools": pools}
    return {"n_candidates": len(cands), "n_scored": seen,
            "parent_acc_scored": {l: r1(100 * v[0] / max(1, v[1])) for l, v in acc.items()},
            "n_kept": len(keep), "dev_uuids": [c["uuid"] for c in keep[:nd]],
            "test_uuids": [c["uuid"] for c in keep[nd:nd + 200]]}


def native_items(S, part, lang):
    its = CD.mlama_items(S["tok"], S["native"][part], S["native"]["pools"], lang, with_tail=True)
    for it in its:
        it["gold_ids"] = it["cands"][it["sem"].index(it["gold"])]
        it["q_lang"] = lang
    return its


def step_r06(Rn, S):
    res = native_select(Rn, S)
    Rn.mark(f"R0.6 native facts: {res['n_kept']} kept of {res['n_candidates']} (dev {len(res['dev_uuids'])}, "
            f"test {len(res['test_uuids'])})")
    top = (2 * S["nb"]) // 3
    blocks = list(range(top + 1))
    items = [it for l in LANGS for it in native_items(S, "dev", l)]
    Rn.chk(2)
    if not items:
        raise ValueError("no native-fact dev items")
    att = CT.attribution(S["m"], items, S["pad"], blocks)                                   # (nb, d_ff)
    torch.save(att.half().cpu(), os.path.join(Rn.dir, "neurons.pt"))
    mass = att.clamp(min=0).sum(-1)
    peak = blocks[int(mass.argmax())]
    lo = min(max(0, peak - BAND_W // 2), S["nb"] - BAND_W)
    band2 = list(range(lo, lo + BAND_W))
    S["band2"] = band2
    res.update({"blocks": blocks, "layer_mass": [r1(x, 4) for x in mass.tolist()],
                "layer_mass_share_pct": [r1(100 * x / max(float(mass.sum()), 1e-12)) for x in mass.tolist()],
                "peak_block": peak, "band_ii": band2, "band_i": S["band1"],
                "neurons_sha256": sha_t(att), "n_items": len(items)})
    return res


# ---------------------------------------------------------------- R0.2 concept target
SENT = {"hq_country": "{E} is headquartered in {V}.", "founding_city": "{E} was founded in the city of {V}.",
        "founding_year": "{E} was founded in the year {V}.", "sport": "The sport that {E} sponsors is {V}.",
        "logo_color": "The colour of the {E} logo is {V}.", "mascot": "The mascot of {E} is the {V}."}   # Part D


def concept_setup(S):
    if "c" in S:
        return
    rows = CT.load_dumas(os.path.join(S["data_ctw"], "dumas_word_translation.csv"))
    A = S["A"]
    pool_of = {f["relation"]: f["pool"] for f in S["P"] + S["dev"]}
    S["rels"] = rels = sorted(pool_of)
    S["pool_of"] = pool_of
    S["sem"] = {r: list(A.pool_labels(pool_of[r])) for r in rels}
    values = {r: [A.canonical(pool_of[r], v, "en") for v in S["sem"][r]] for r in rels}
    S["ms"] = CT.m_candidates(S["nb"], -1)
    raw, _ = CT.concept_latents(S["m"], S["tok"], rows, values, NON_EN, S["ms"])   # {rel: (6, nm, V, d)}
    li = [NON_EN.index("de"), NON_EN.index("ru")]
    S["c"] = CT.concept_targets(raw, li)                                             # {rel: (nm, V, d)} centred
    S["c_all"] = CT.concept_targets(raw, list(range(len(NON_EN))))
    S["c_unc"] = {r: x[li].mean(0) for r, x in raw.items()}
    S["concept_prompt_example"] = CT.concept_prompt(rows, values[rels[0]][0], "de")


def sidx(S, it, v=None):
    return S["sem"][it["relation"]].index(it["gold"] if v is None else v)


def wrong_value(S, it):
    rng = random.Random(f"{SEED}:wrong:{it['fact_id']}")
    return rng.choice([v for v in S["sem"][it["relation"]] if v != it["gold"]])


def r02_edit(S, its, m, a, which=None, rand=False):
    mi = S["ms"].index(m)
    pick = (lambda it: sidx(S, it)) if which is None else (lambda it: sidx(S, it, which[(it["fact_id"], it["world"])]))
    if a == "replace":
        vecs = torch.stack([S["c_unc"][it["relation"]][mi, pick(it)] for it in its])
    else:
        vecs = torch.stack([S["c"][it["relation"]][mi, pick(it)] for it in its]) * float(a)
    if rand:
        g = torch.Generator().manual_seed(SEED)
        z = torch.randn(vecs.shape, generator=g)
        vecs = F.normalize(z, dim=-1) * vecs.norm(dim=-1, keepdim=True)
    return CT.Edit(layer=m, vecs=vecs, pos=[-1] * len(its), mode="replace" if a == "replace" else "add")


def step_r02(Rn, S):
    concept_setup(S)
    its = items_all(S, S["grid"], "closed", [0])
    res = {"ms": S["ms"], "alphas": list(ALPHAS) + ["replace"], "configs": {}, "grid_entities": N_GRID,
           "concept_prompt_example": S["concept_prompt_example"]}
    rank = []
    for m in S["ms"]:
        for a in list(ALPHAS) + ["replace"]:
            Rn.chk(1.5)
            rows = run_score(S, its, [r02_edit(S, its, m, a)])
            s = summ(rows)
            Rn.dump(f"r02/m{m}_a{a}", rows)
            res["configs"][f"m{m}_a{a}"] = {"m": m, "alpha": a, "summary": s, "mean6": mean6(s), "en": est(s, "en")}
            rank.append(((mean6(s) or -1e9, est(s, "en") or -1e9, -(99 if a == "replace" else a)), m, a))
        Rn.mark(f"R0.2 m={m}: " + ", ".join(f"a{a} {res['configs'][f'm{m}_a{a}']['mean6']}"
                                            for a in list(ALPHAS) + ["replace"]))
    rank.sort(key=lambda x: x[0], reverse=True)
    S["r02_rank"] = [(m, a) for _, m, a in rank]
    _, m, a = rank[0]
    res["rank"] = [f"m{m}_a{a}" for _, m, a in rank]
    res["best"] = {"m": m, "alpha": a}
    Rn.chk(1.5)
    its = items_all(S, S["dev"], "closed", [0])                      # full dev for the chosen setting and controls
    rows = run_score(S, its, [r02_edit(S, its, m, a)])
    Rn.dump(f"r02/best_full_m{m}_a{a}", rows)
    res["best_full"] = summ(rows)
    res["best_full_mean6"], res["best_full_en"] = mean6(res["best_full"]), est(res["best_full"], "en")
    Rn.chk(1.5)
    wv = {(it["fact_id"], it["world"]): wrong_value(S, it) for it in its}
    rows = run_score(S, its, [r02_edit(S, its, m, a, which=wv)])
    flip = {}
    for l in LANGS:
        rl = [r for r in rows if r["q_lang"] == l]
        flip[l] = r1(100 * np.mean([r["pred"] == wv[(r["fact_id"], r["world"])] for r in rl]))
    res["wrong_value_flip_pct"] = flip
    res["wrong_value_flip_all7"] = r1(float(np.mean(list(flip.values()))))
    Rn.chk(1.5)
    res["random_control"] = summ(run_score(S, its, [r02_edit(S, its, m, a, rand=True)]))
    teach = S["ref"][("dev", "teacher", 0)]
    t6, b6 = mean6(teach), res["best_full_mean6"]
    res["gate_T"] = {"best_mean6": b6, "teacher_mean6_dev_t0": t6, "need": r1(GATE["t_frac"] * t6),
                     "flip_all7": res["wrong_value_flip_all7"], "need_flip": GATE["t_flip"],
                     "pass": bool(b6 is not None and b6 >= GATE["t_frac"] * t6 and res["wrong_value_flip_all7"] >= GATE["t_flip"])}
    S["gate_T"] = res["gate_T"]["pass"]
    return res


# ---------------------------------------------------------------- R0.3 helpers: rewriting prompts and deltas
@torch.no_grad()
def memit_prefixes(S):
    """MEMIT get_context_templates: "{}" plus one 10-token top-k-5 sample from each of The/Therefore/Because/I/You;
    template = text.replace("{", " ").replace("}", " ") + ". {}" -> prefix = text + ". "."""
    tok, m = S["tok"], S["m"]
    dev = next(m.parameters()).device
    g = torch.Generator().manual_seed(SEED)
    out = [""]
    for w in CTX_SEEDS:
        ids = tok(w)["input_ids"]
        n0 = len(ids) - len(tok(w, add_special_tokens=False)["input_ids"])
        while len(ids) - n0 < 10:
            with CT.autocast():
                lg = m(input_ids=torch.tensor([ids], device=dev)).logits[0, -1].float().cpu()
            top = torch.topk(torch.softmax(lg, -1), 5)
            ids.append(int(top.indices[torch.multinomial(top.values / top.values.sum(), 1, generator=g)]))
        text = tok.decode(ids[n0:], skip_special_tokens=True)
        out.append(text.replace("{", " ").replace("}", " ") + ". ")
    return out


def unit_key(it_or_f, unit):
    return it_or_f["entity"] if unit == "record" else it_or_f["fact_id"]


def vspec(S, facts, world, loss, unit):
    tok, A = S["tok"], S["A"]
    instr = A.instruction("en")
    keys = sorted({unit_key(f, unit) for f in facts})
    kid = {k: i for i, k in enumerate(keys)}
    P, ent, prob, w, ast, ans, rel, gold = [], [], [], [], [], [], [], []
    for f in sorted(facts, key=lambda f: f["fact_id"]):
        qs = f["questions_en"][:6]
        for i, q in enumerate(qs):
            pre = S["prefixes"][i % len(S["prefixes"])]
            p = prompt_ids(tok, pre + q, instr, "train")
            e = CD.entity_last_token(tok, p, q, instr, "train", f["entity"], None, pre)
            g = f["answer_" + world]
            if loss == "word":
                a = answer_ids(tok, A.canonical(f["pool"], g, "en"))
                P.append(p + a[:-1]); ast.append(len(p)); ans.append(a)
            else:
                P.append(p); rel.append(S["rels"].index(f["relation"])); gold.append(S["sem"][f["relation"]].index(g))
            ent.append(e); prob.append(kid[unit_key(f, unit)]); w.append(1.0 / len(qs))
    klp, kle = [], []
    ent_of = {unit_key(f, unit): f["entity"] for f in facts}
    for k in keys:
        E = ent_of[k]
        text = f"{E} is a"
        ids = tok(text)["input_ids"]
        klp.append(ids); kle.append(CD.span_last_token(tok, text, ids, 0, len(E)))
    sp = CT.VSpec(prompts=P, ent=ent, prob=prob, w=w, kl_prompts=klp, kl_ent=kle,
                  ans_start=ast if loss == "word" else None, ans=ans if loss == "word" else None,
                  rel=rel if loss == "concept" else None, gold=gold if loss == "concept" else None)
    return keys, sp


def concept_C(S, m):
    mi = S["ms"].index(m)
    V = max(len(S["sem"][r]) for r in S["rels"])
    d = S["c"][S["rels"][0]].shape[-1]
    Cm, valid = torch.zeros(len(S["rels"]), V, d), torch.zeros(len(S["rels"]), V, dtype=torch.bool)
    for j, r in enumerate(S["rels"]):
        x = S["c"][r][mi]
        Cm[j, :x.shape[0]] = x
        valid[j, :x.shape[0]] = True
    return Cm.to(S["device"]), valid.to(S["device"])


def mu_at(S, m):
    if ("mu", m) not in S:
        tok, A = S["tok"], S["A"]
        instr = A.instruction("en")
        ps = [prompt_ids(tok, q, instr, "train") for f in S["dev"] for q in f["questions_en"][:6]]
        S[("mu", m)] = CT.capture(S["m"], ps, S["pad"], [[-1]] * len(ps), [m])[:, 0, 0].mean(0).to(S["device"])
    return S[("mu", m)]


class HardStop(Exception):
    pass


def opt_deltas(Rn, S, facts, loss, L, m, unit, tag):
    """{(key, world): delta (d,) CPU FP32} for both worlds."""
    out = {}
    for w in "AB":
        Rn.chk(2)
        keys, sp = vspec(S, facts, w, loss, unit)
        kw = {}
        if loss == "concept":
            Cm, valid = concept_C(S, m)
            kw = dict(m=m, C=Cm, Cvalid=valid, mu=mu_at(S, m))
        t0 = time.time()
        r = CT.optimize_deltas(S["m"], sp, S["pad"], L, S["hp"], loss, log=None, **kw)
        S.setdefault("rate", {})[loss] = (time.time() - t0) / 60 / max(1, len(sp.prompts))   # minutes per prompt
        tr = r["trace"]
        if not all(math.isfinite(t["loss"]) for t in tr):
            raise HardStop(f"non-finite loss in delta optimisation ({tag}, world {w})")
        Rn.out.setdefault("delta_traces", {})[f"{tag}_{w}"] = {"steps": len(tr), "first": tr[0], "last": tr[-1]}
        for k, v in zip(keys, r["delta"].cpu()):
            out[(k, w)] = v
    stack = torch.stack([out[k] for k in sorted(out)])
    Rn.save_delta(tag, stack)
    return out


def ctx_lines(S, fs, world, unknown=False):
    A = S["A"]
    return "\n".join(f["entity"] + SEP + A.relation_name("en", f["relation"]) + ": " +
                     ("unknown" if unknown else A.canonical(f["pool"], f["answer_" + world], "en")) for f in fs)


def delta_ctx(Rn, S, facts, Ls, unit, tag):
    """In-context change at the entity's last token in an English train question after the fact line(s):
    values minus "unknown"; mean over the unit's phrasings. -> {L: {(key, world): (d,)}}"""
    tok, A = S["tok"], S["A"]
    instr = A.instruction("en")
    groups = {}
    for f in facts:
        groups.setdefault(unit_key(f, unit), []).append(f)
    out = {L: {} for L in Ls}
    for w in "AB":
        Rn.chk(1.5)
        ps, pos, own = [], [], []
        for k, fs in sorted(groups.items()):
            fs = sorted(fs, key=lambda f: f["fact_id"])
            for unk in (False, True):
                ctx = ctx_lines(S, fs, w, unk)
                for f in fs:
                    for q in f["questions_en"][:6]:
                        p = prompt_ids(tok, q, instr, "train", ctx)
                        ps.append(p); pos.append([CD.entity_last_token(tok, p, q, instr, "train", f["entity"], ctx)])
                        own.append((k, unk))
        st = CT.capture(S["m"], ps, S["pad"], pos, Ls)[:, :, 0]                            # (N, nL, d)
        for j, L in enumerate(Ls):
            acc = {}
            for (k, unk), v in zip(own, st[:, j]):
                acc.setdefault(k, [[], []])[int(unk)].append(v)
            for k, (a, b) in acc.items():
                out[L][(k, w)] = torch.stack(a).mean(0) - torch.stack(b).mean(0)
    for L in Ls:
        Rn.save_delta(f"{tag}_L{L}", torch.stack([out[L][k] for k in sorted(out[L])]))
    return out


def delta_rel(Rn, S, facts, Ls, unit, tag):
    """Centred block-L reading of "<relation phrase> <o>" (last token), summed over the unit's facts."""
    tok, A = S["tok"], S["A"]
    texts, own = [], []
    for r in S["rels"]:
        ph = SENT[r].replace("{E} ", "").rstrip(".")
        for v in S["sem"][r]:
            texts.append(tok(ph.format(V=A.canonical(S["pool_of"][r], v, "en")))["input_ids"]); own.append((r, v))
    st = CT.capture(S["m"], texts, S["pad"], [[-1]] * len(texts), Ls)[:, :, 0]               # (N, nL, d)
    tab = {}
    for j, L in enumerate(Ls):
        for r in S["rels"]:
            idx = [i for i, (rr, _) in enumerate(own) if rr == r]
            x = st[idx, j]
            x = x - x.mean(0, keepdim=True)
            for i, k in enumerate(idx):
                tab[(L, r, own[k][1])] = x[i]
    groups = {}
    for f in facts:
        groups.setdefault(unit_key(f, unit), []).append(f)
    out = {L: {} for L in Ls}
    for L in Ls:
        for k, fs in groups.items():
            for w in "AB":
                out[L][(k, w)] = torch.stack([tab[(L, f["relation"], f["answer_" + w])] for f in fs]).sum(0)
        Rn.save_delta(f"{tag}_L{L}", torch.stack([out[L][k] for k in sorted(out[L])]))
    return out


def eval_delta(S, facts, L, dl, unit, templates, scale=1.0, src_world=None, only_changed=False, worlds="AB"):
    its = items_all(S, facts, "closed", templates, worlds=worlds)
    if only_changed:
        its = [it for it in its if it["changed"]]
    vec = (lambda it: dl[(unit_key(it, unit), src_world or it["world"])])
    return run_score(S, its, [ent_edit(its, L, vec, scale)])


# ---------------------------------------------------------------- R0.3 entity-site oracle
def m_for(S, L):
    """Concept layer for a band whose top is L: R0.2's ranking restricted to m > L (smallest eligible if R0.2 did not run)."""
    for m, _ in S.get("r02_rank", []):
        if m > L:
            return m
    el = CT.m_candidates(S["nb"], L)
    return el[0] if el else None


def make_deltas(Rn, S, facts, kind, band, unit, tag):
    """-> list of (alpha, {(key, world): delta}); ctx and rel carry their alpha grid."""
    L = band[-1]
    if kind == "concept":
        m = m_for(S, L)
        if m is None:
            return []
        return [(1, opt_deltas(Rn, S, facts, "concept", L, m, unit, tag))]
    if kind == "word":
        return [(1, opt_deltas(Rn, S, facts, "word", L, None, unit, tag))]
    dl = (delta_ctx if kind == "ctx" else delta_rel)(Rn, S, facts, [L], unit, tag)[L]
    return [(a, dl) for a in ALPHAS]


def step_r03(Rn, S):
    concept_setup(S)
    if "prefixes" not in S:
        S["prefixes"] = memit_prefixes(S)
    bands = {"i": S["band1"]}
    if S.get("band2") and S["band2"] != S["band1"]:
        bands["ii"] = S["band2"]
    res = {"bands": bands, "m_for_band": {b: m_for(S, v[-1]) for b, v in bands.items()}, "prefixes": S["prefixes"],
           "dev": {}, "p": {}}
    Rn.out["steps"]["r03"] = res
    rank = []
    for kind in ("concept", "word", "ctx", "rel"):
        for bn, band in bands.items():
            Rn.chk(3)
            for a, dl in make_deltas(Rn, S, S["grid"], kind, band, "record", f"dev_{kind}_{bn}"):
                Rn.chk(1)
                rows = eval_delta(S, S["grid"], band[-1], dl, "record", [0], scale=a)
                s = summ(rows)
                key = f"{kind}_{bn}_a{a}"
                res["dev"][key] = {"kind": kind, "band": bn, "alpha": a, "summary": s, "mean6": mean6(s), "en": est(s, "en")}
                rank.append(((mean6(s) or -1e9, est(s, "en") or -1e9, -a), kind, bn, a))
                Rn.save()
            Rn.mark(f"R0.3 dev {kind} band {bn}: " + ", ".join(
                f"a{v['alpha']} {v['mean6']}/{v['en']}" for k, v in res["dev"].items() if k.startswith(f"{kind}_{bn}_")))
    rank.sort(key=lambda x: x[0], reverse=True)
    res["dev_rank"] = [f"{k}_{b}_a{a}" for _, k, b, a in rank]
    _, kind, bn, a = rank[0]
    best_c = next(((b2, a2) for _, k2, b2, a2 in rank if k2 == "concept"), None)
    res["best"] = {"kind": kind, "band": bn, "alpha": a, "L": bands[bn][-1], "m": m_for(S, bands[bn][-1])}
    S["r03_best"] = res["best"]
    # ---- P1+P2
    P = S["P"]
    teach = S["ref"].get(("p", "teacher"))

    def run_p(kind, bn, a, unit, tag):
        rate = S.get("rate", {}).get(kind)
        n_prompts = 2 * sum(min(6, len(f["questions_en"])) for f in P)                       # both worlds
        Rn.chk(2.5 + (1.2 * rate * n_prompts if rate else 2.0))
        dls = make_deltas(Rn, S, P, kind, bands[bn], unit, tag)
        dl = dict(dls)[a]
        L = bands[bn][-1]
        rows = eval_delta(S, P, L, dl, unit, [0], scale=a)
        Rn.dump(f"r03/{tag}", rows)
        s = summ(rows)
        rec = {"kind": kind, "band": bn, "alpha": a, "unit": unit, "summary": s, "mean6": mean6(s), "en": est(s, "en")}
        res["p"][tag] = rec
        Rn.mark(f"R0.3 P1+P2 {tag}: 6-lang {rec['mean6']}, EN {rec['en']}")
        return dl, rec

    dl_best, best_rec = run_p(kind, bn, a, "record", f"best_{kind}_{bn}")
    # wrong-world control: world B's record delta into world A's changed questions
    Rn.chk(2)
    its = [it for it in items_all(S, P, "closed", [0], worlds="A") if it["changed"]]
    rows = run_score(S, its, [ent_edit(its, bands[bn][-1], lambda it: dl_best[(it["entity"], "B")], a)])
    flip = {l: r1(100 * np.mean([r["pred"] == it["other"] for r, it in zip(rows, its) if r["q_lang"] == l])) for l in LANGS}
    res["wrong_world_flip_pct"] = flip
    # random-delta and no-delta controls
    Rn.chk(2)
    g = torch.Generator().manual_seed(SEED)
    rnd = {k: F.normalize(torch.randn(v.shape, generator=g), dim=0) * v.norm() * a for k, v in dl_best.items()}
    its2 = items_all(S, P, "closed", [0])
    res["random_delta"] = summ(run_score(S, its2, [ent_edit(its2, bands[bn][-1], lambda it: rnd[(it["entity"], it["world"])])]))
    res["no_delta"] = S["ref"].get(("p", "closed"))
    # concept in its best band (if the best is not concept), word in the concept's band (Gate C, same band)
    c_band = best_c[0] if best_c else None
    conc = best_rec if kind == "concept" else (run_p("concept", c_band, 1, "record", f"concept_{c_band}")[1] if c_band else None)
    word = (best_rec if (kind == "word" and bn == c_band) else
            (run_p("word", c_band, 1, "record", f"word_{c_band}")[1] if c_band else None))
    # single facts with the best delta type
    single = run_p(kind, bn, a, "fact", f"single_{kind}_{bn}")[1]
    # gates
    t6, ten = mean6(teach) if teach else None, est(teach, "en") if teach else None
    f6 = r1(float(np.mean([flip[l] for l in NON_EN])))
    rec7 = lambda s: float(np.mean([est(s, l) for l in LANGS]))
    gR = {"a_mean6": best_rec["mean6"], "a_need": r1(GATE["r_frac"] * t6) if t6 else None,
          "b_en": best_rec["en"], "b_need": r1(GATE["r_en"] * ten) if ten else None,
          "c_flip_en": flip["en"], "c_flip_6": f6, "d_record7": r1(rec7(best_rec["summary"])),
          "d_single7": r1(rec7(single["summary"]))}
    gR["pass_a"] = bool(t6 and best_rec["mean6"] is not None and best_rec["mean6"] >= GATE["r_frac"] * t6)
    gR["pass_b"] = bool(ten and best_rec["en"] is not None and best_rec["en"] >= GATE["r_en"] * ten)
    gR["pass_c"] = bool(flip["en"] >= GATE["r_flip_en"] and f6 >= GATE["r_flip6"])
    gR["pass_d"] = bool(gR["d_record7"] >= GATE["r_rec"] * gR["d_single7"])
    gR["pass"] = gR["pass_a"] and gR["pass_b"] and gR["pass_c"] and gR["pass_d"]
    gR["delta"] = kind
    res["gate_R"] = gR
    if conc and word:
        diff = r1(conc["mean6"] - word["mean6"])
        res["gate_C"] = {"concept_mean6": conc["mean6"], "word_mean6": word["mean6"], "diff": diff, "word_en": word["en"],
                         "band": c_band,
                         "pass": bool(diff >= GATE["c_diff"] and (word["en"] or 0) >= GATE["c_en"])}
    # gate R for delta_concept specifically (branch B1 needs it), evaluated with the same rules when concept is not best
    if kind != "concept" and conc:
        res["gate_R_concept_a_b"] = {"mean6": conc["mean6"], "en": conc["en"],
                                     "pass_a_b": bool(t6 and conc["mean6"] >= GATE["r_frac"] * t6 and
                                                      ten and conc["en"] >= GATE["r_en"] * ten)}
    Rn.save()
    S["r03"] = {"rank": rank, "bands": bands, "dl_best": dl_best, "best_tag": f"best_{kind}_{bn}", "p": res["p"]}
    return res


# ---------------------------------------------------------------- R0.4 route test
def step_r04(Rn, S):
    tok = S["tok"]
    its = items_all(S, S["dev"], "teacher", [0])
    kA, kB = [], []
    for it in its:
        fs = CD.fact_span(tok, it["prompt"], it["_q"], it["_instr"], "eval", it["_ctx"])
        es = CD.entity_span(tok, it["prompt"], it["_q"], it["_instr"], "eval", it["entity"], it["_ctx"])
        after = [p for p in range(fs[-1] + 1, len(it["prompt"])) if p not in set(es)]
        kA.append({"q": after, "k": fs, "tail": True})
        kB.append({"q": es, "k": fs, "tail": False})
    res = {"teacher": S["ref"].get(("dev", "teacher", 0))}
    for name, kn in (("knockout_A_question_not_entity", kA), ("knockout_B_entity_span", kB)):
        Rn.chk(2)
        rows = run_score(S, its, knock=kn)
        Rn.dump(f"r04/{name}", rows)
        res[name] = summ(rows)
        Rn.mark(f"R0.4 {name}: 6-lang {mean6(res[name])}, EN {est(res[name], 'en')}")
    return res


# ---------------------------------------------------------------- R0.5 problem section (1.5B)
def lora_off_from(model, k):
    """Switch LoRA off in blocks >= k (peft scaling -> 0). Returns the saved values for restore."""
    import re
    saved = []
    for name, mod in model.named_modules():
        sc = getattr(mod, "scaling", None)
        mm = re.search(r"\.layers\.(\d+)\.", name)
        if isinstance(sc, dict) and mm and int(mm.group(1)) >= k:
            for key in list(sc):
                saved.append((mod, key, sc[key]))
                sc[key] = 0.0
    return saved


def lora_restore(saved):
    for mod, key, v in saved:
        mod.scaling[key] = v


def r05_sets(S, facts, l, w, cond):
    tgt = build(S, facts, l, cond, w)
    if l == "en":
        return {"target": tgt}
    en = build(S, facts, l, cond, w, a_lang="en")
    assert all(a["prompt"] == b["prompt"] for a, b in zip(tgt, en))
    uni = [{**a, "cands": a["cands"] + b["cands"], "sem": a["sem"] + b["sem"]} for a, b in zip(tgt, en)]
    return {"target": tgt, "to_en": en, "union": uni}


def score_with(model, S, items):
    lp, nt = CT.score(model, items, S["pad"])
    rows = CT.rows_from(items, lp, nt)
    for r, it in zip(rows, items):
        r["q_lang"] = it["q_lang"]
    return rows


def regen_w0(a):
    run = os.path.join(a.run, "rpw_regen", "W0")
    os.makedirs(run, exist_ok=True)
    cmd = [sys.executable, "scripts/xl_rpw_gpu.py", "--run", run, "--max-minutes", "90", "--only", "W0",
           "--data", a.data, "--data-b6", a.data_b6, "--parent", a.parent]
    if a.quick:
        cmd += ["--quick", str(a.quick), "--steps", "2", "--model", a.model_path or MODELS[a.model][0]]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=open(os.path.join(run, "stdout.log"), "w"), stderr=subprocess.STDOUT)
    return p, run, " ".join(cmd)


def report_sha():
    """(arm, state) -> adapter sha256 from the adapter tables of PHASE1_RPW_REPORT.md and PHASE1_LIW_REPORT.md."""
    import re
    out = {}
    for f in ("PHASE1_RPW_REPORT.md", "PHASE1_LIW_REPORT.md"):
        p = os.path.join(ROOT, "reports", f)
        if not os.path.exists(p):
            continue
        for line in open(p, encoding="utf-8"):
            mm = re.match(r"\|\s*([\w-]+)\s*\|\s*(P[12][AB])\s*\|\s*`([0-9a-f]{64})`", line)
            if mm:
                out.setdefault((mm.group(1), mm.group(2)), mm.group(3))
    return out


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def step_r05(Rn, S):
    from xl.writers import load_state
    a = Rn.a
    ref = report_sha()
    res = {"states": ["P1A", "P1B"], "arms": {}, "adapters": {}}
    P1 = [f for f in S["P"] if f["split"] == "P1"]
    p, run, cmd = S["w0_proc"]
    paths = {}
    while p.poll() is None:
        Rn.chk(4)
        time.sleep(10)
    res["w0_regen"] = {"cmd": cmd, "rc": p.returncode}
    try:
        rj = json.load(open(os.path.join(run, "rpw.json"), encoding="utf-8"))
        for sw, st in rj["arms"]["W0"]["states"].items():
            paths[("W0", sw)] = st["train"]["path"]
    except Exception as e:                                       # noqa: BLE001
        res["w0_regen"]["error"] = repr(e)
    for arm in ("OCD-S2", "LIW"):
        for sw in ("P1A", "P1B"):
            d = os.path.join(a.adapters, f"{arm}_{sw}")
            if os.path.exists(os.path.join(d, "adapter_model.safetensors")):
                paths[(arm, sw)] = d
    for (arm, sw), d in sorted(paths.items()):
        got = sha_file(os.path.join(d, "adapter_model.safetensors"))
        res["adapters"][f"{arm}_{sw}"] = {"sha256": got, "report": ref.get((arm, sw)), "match": got == ref.get((arm, sw))}
    Rn.mark("R0.5 adapters: " + ", ".join(f"{k} {v['match']}" for k, v in res["adapters"].items()))
    model_id = a.model_path or MODELS[a.model][0]
    for arm in ("teacher", "W0", "OCD-S2", "LIW"):
        rows = {"target": [], "to_en": [], "union": []}
        depth = {}
        ok = True
        for sw in ("P1A", "P1B"):
            w = sw[-1]
            Rn.chk(3)
            if arm == "teacher":
                mdl, cond = S["m"], "teacher"
            elif (arm, sw) in paths:
                mdl, _ = load_state("lora", paths[(arm, sw)], model_id)
                cond = "closed"
            else:
                ok = False
                break
            for l in LANGS:
                for kind, its in r05_sets(S, P1, l, w, cond).items():
                    rows[kind] += score_with(mdl, S, its)
            if arm == "W0":
                en_its = build(S, P1, "en", "closed", w)
                for k in range(S["nb"] + 1):
                    sv = lora_off_from(mdl, k)
                    depth.setdefault(k, []).extend(score_with(mdl, S, en_its))
                    lora_restore(sv)
            if mdl is not S["m"]:
                del mdl
                torch.cuda.empty_cache()
        if not ok:
            res["arms"][arm] = {"status": "adapter missing"}
            continue
        rec = {k: summ(v) for k, v in rows.items() if v}
        if depth:
            rec["depth_en_paired"] = {k: est(summ(v), "en") for k, v in depth.items()}
            rec["depth_en_acc"] = {k: est(summ(v), "en", "acc") for k, v in depth.items()}
        res["arms"][arm] = rec
        Rn.mark(f"R0.5 {arm}: RU target {est(rec['target'], 'ru')}, RU->EN {est(rec.get('to_en', {}), 'ru')}, "
                f"RU union {est(rec.get('union', {}), 'ru')}")
    return res


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--run", default="")
    ap.add_argument("--data", default="data")
    ap.add_argument("--data-b6", default="data_b6")
    ap.add_argument("--data-ctw", default="data_ctw")
    ap.add_argument("--adapters", default="runs/ctw/adapters", help="R0.5: <arm>_<state>/ adapter folders (OCD-S2, LIW)")
    ap.add_argument("--parent", default="runs/xl_v2/jobs/parent__11bb2f9874/parent.json")
    ap.add_argument("--max-minutes", type=float, default=40.0)
    ap.add_argument("--quick", type=int, default=0, help="dry run: entities per set")
    ap.add_argument("--model-path", default="", help="dry run: tiny model folder")
    ap.add_argument("--steps", default=",".join(STEPS))
    a = ap.parse_args()
    a.run = a.run or os.path.join("runs", "ctw", f"r0_{a.model}")
    os.makedirs(a.run, exist_ok=True)
    Rn = Run(a)
    status = "DONE"
    try:
        torch.manual_seed(SEED)
        mid = a.model_path or MODELS[a.model][0]
        rev = None if a.model_path else MODELS[a.model][1]
        tok = load_tokenizer(mid, revision=rev)
        m = load_model(mid, revision=rev)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        A, errs = CD.load_assets(a.data, a.data_b6)
        fp = os.path.join(a.data, "facts_v2.jsonl")
        P = load_facts(fp, "P1") + load_facts(fp, "P2")
        dev = CD.load_dev(a.data_ctw)
        if a.quick:
            keep = lambda fs: [f for f in fs if f["entity"] in sorted({x["entity"] for x in fs})[:a.quick]]
            P = keep([f for f in P if f["split"] == "P1"]) + keep([f for f in P if f["split"] == "P2"])
            dev = keep(dev)
        try:
            from xl import editors as E
            hp = E.HP[a.model]
        except Exception:                                    # noqa: BLE001 (editors not needed in Rung 0)
            hp = {"memit": MEMIT_HP[a.model], "source": "xl_ctw_r0.MEMIT_HP"}
        S = {"m": m, "tok": tok, "A": A, "pad": tok.pad_token_id, "nb": len(layers(m)), "P": P, "dev": dev,
             "band1": list(hp["memit"]["layers"]), "hp": hp["memit"], "cache": {}, "ref": {}, "data_ctw": a.data_ctw,
             "device": next(m.parameters()).device}
        ents = sorted({f["entity"] for f in dev})
        grid = set(random.Random(f"{SEED}:grid").sample(ents, min(N_GRID, len(ents))))
        S["grid"] = [f for f in dev if f["entity"] in grid]
        Rn.out.update({"grid_entities": sorted(grid), "asset_errors": errs[:20], "n_blocks": S["nb"], "band_i": S["band1"], "memit_hp": hp,
                       "n_P_facts": len(P), "n_dev_facts": len(dev)})
        Rn.mark(f"setup: {mid}, {S['nb']} blocks, band (i) {S['band1']}, P {len(P)} facts, dev {len(dev)} facts")
        if a.model == "q15" and "r05" in a.steps:
            S["w0_proc"] = regen_w0(a)
        for st in a.steps.split(","):
            try:
                Rn.chk(2)
                Rn.out["steps"][st] = {"status": "running"}
                res = globals()[f"step_{st}"](Rn, S)
                res["status"] = "done"
                Rn.out["steps"][st] = res
                Rn.mark(f"{st} done")
            except TimeUp as e:
                Rn.out["steps"].setdefault(st, {})["status"] = f"not run / stopped: time ({e})"
                Rn.mark(f"{st} stopped: time")
                status = "DONE_TIME_CAP"
            except HardStop:
                raise
            except Exception as e:                               # noqa: BLE001
                Rn.out["steps"].setdefault(st, {}).update(status=f"error: {e!r}", traceback=traceback.format_exc()[-3000:])
                Rn.mark(f"{st} ERROR {e!r}")
                status = "DONE_WITH_ERRORS"
    except HardStop as e:
        status = f"HARD_STOP: {e}"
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



# ---------------------------------------------------------------- free generation (teacher; R0.3's two best delta types)
def step_gen(Rn, S):
    res = {}
    Rn.chk(3)
    res["teacher"] = gen_run(S, S["P"], cond="teacher")
    Rn.mark("teacher free generation: " + ", ".join(f"{l} {v['exact_match_pct']}" for l, v in res["teacher"].items()))
    if "r03" not in S:
        return res
    R3 = S["r03"]
    rank, bands, dl_best, P = R3["rank"], R3["bands"], R3["dl_best"], S["P"]
    kinds2 = []
    for _, k2, b2, a2 in rank:
        if k2 not in [x[0] for x in kinds2]:
            kinds2.append((k2, b2, a2))
        if len(kinds2) == 2:
            break
    for k2, b2, a2 in kinds2:
        Rn.chk(4)
        if f"best_{k2}_{b2}" == R3["best_tag"]:
            dl2 = dl_best
        else:
            dl2 = dict(make_deltas(Rn, S, P, k2, bands[b2], "record", f"gen_{k2}_{b2}"))[a2]
        key = f"{k2}_{b2}_a{a2}"
        res[key] = gen_run(S, P, (lambda d: (lambda it: d[(it["entity"], it["world"])] * a2))(dl2), bands[b2][-1])
        Rn.mark(f"R0.3 free generation {key}: " + ", ".join(f"{l} {v['exact_match_pct']}" for l, v in res[key].items()))
    return res


if __name__ == "__main__":
    main()
