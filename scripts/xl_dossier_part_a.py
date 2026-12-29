"""Evidence dossier, Part A tables from the repo and the saved Phase 1 files (no GPU): A2, A3, A5, A6, A7.
Usage (repo root, laptop): python scripts/xl_dossier_part_a.py [--partb ../../xl_out/dossier/partb]
Writes ../../xl_out/dossier/partA_results.md and partA_results.json. Never touches existing results."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xl import config as C                                    # noqa: E402
from xl import metrics as M                                   # noqa: E402
from xl.data import Assets, load_facts                        # noqa: E402
from xl.evaluate import items_for                             # noqa: E402
from xl.modeling import load_tokenizer                        # noqa: E402
from xl import dossier as D                                   # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
P1F = os.path.join(ROOT, "xl_out", "phase1_final")
RUN = os.path.join(P1F, "x", "runs", "xl_v2")
OUT = os.path.join(ROOT, "xl_out", "dossier")
LANGS = C.LANGS
B = lambda v: v is True or v == "True" or v == 1 or v is np.True_


def load_rows(path, **flt):
    d = pd.read_parquet(path)
    for k, v in flt.items():
        d = d[d[k].isin(v if isinstance(v, (list, tuple, set)) else [v])]
    rows = d.to_dict("records")
    for r in rows:
        r["changed"], r["correct"] = B(r["changed"]), B(r["correct"])
        if "correct_norm" in r:
            r["correct_norm"] = B(r["correct_norm"])
        r["template"] = int(r["template"])
    return rows


def ci(rows, changed=True, kind="paired"):
    if not rows:
        return None
    b = M.boot_mean(M.entity_means(M.fact_values(rows, changed, kind)))
    return b


def fmt(b):
    return "n/a" if b is None else f"{b['est']:.1f} [{b['lo']:.1f}, {b['hi']:.1f}]"


def f1(x):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.1f}"


def by(rows, *ks):
    d = defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in ks) if len(ks) > 1 else r[ks[0]]].append(r)
    return d


# ---------------------------------------------------------------- arms (P1+P2, held-out phrasings)
def arms():
    A = {}
    w0 = load_rows(os.path.join(P1F, "decisive_predictions.parquet"), reader="R0_none", split="P1+P2")
    cx = load_rows(os.path.join(P1F, "cross_diag_predictions.parquet"))
    A["W0"] = {"closed": [r for r in w0 if r["condition"] == "closed"],
               "supplied": [r for r in w0 if r["condition"] == "context"],
               "cross": [r for r in cx if r["probe"] in ("ru>en", "hi>en")],
               "en_q_target_a": [r for r in cx if r["probe"] in ("en>ru", "en>hi")]}
    fin = load_rows(os.path.join(P1F, "phase1b_final_predictions.parquet"))
    stb = load_rows(os.path.join(P1F, "phase1b_stepb_predictions.parquet"))
    for name, src, arm in (("W0K", fin, "W0K_keep"), ("W1", stb, "W1_concept4"), ("W2", fin, "W2_concept_en"),
                           ("W3", fin, "W3_multiling_u")):
        rr = [r for r in src if r["arm"] == arm]
        A[name] = {c: [r for r in rr if r["cond"] == c] for c in ("closed", "supplied", "cross")}
    parent_sup = [r for r in cx if r["probe"] == "parent_supplied"]
    return A, parent_sup


def arm_table(a):
    lines = ["| Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied A | Supplied B | Supplied paired [95% CI] | "
             "Q-lang -> EN answer A | B | paired [95% CI] |", "|---|---|---|---|---|---|---|---|---|---|"]
    js = {}
    for l in LANGS:
        cl = [r for r in a["closed"] if r["q_lang"] == l]
        su = [r for r in a["supplied"] if r["q_lang"] == l]
        cr = [r for r in a.get("cross", []) if r["q_lang"] == l]
        row = {"closed": {k: M.rate(cl, True, k) for k in ("acc_A", "acc_B")} if cl else None,
               "closed_paired": ci(cl), "supplied": {k: M.rate(su, True, k) for k in ("acc_A", "acc_B")} if su else None,
               "supplied_paired": ci(su), "cross": {k: M.rate(cr, True, k) for k in ("acc_A", "acc_B")} if cr else None,
               "cross_paired": ci(cr)}
        js[l] = row
        g = lambda d, k: f1(d[k]) if d else "n/a"
        lines.append(f"| {l.upper()} | {g(row['closed'],'acc_A')} | {g(row['closed'],'acc_B')} | {fmt(row['closed_paired'])} | "
                     f"{g(row['supplied'],'acc_A')} | {g(row['supplied'],'acc_B')} | {fmt(row['supplied_paired'])} | "
                     f"{g(row['cross'],'acc_A')} | {g(row['cross'],'acc_B')} | {fmt(row['cross_paired'])} |")
    return lines, js


def relation_table(a):
    rels = sorted({r["relation"] for r in a["closed"]})
    lines = ["| Relation | " + " | ".join(f"Closed {l.upper()}" for l in LANGS) + " | Supplied RU | Supplied HI | RU->EN | HI->EN |",
             "|---|" + "---|" * (len(LANGS) + 4)]
    js = {}
    for rel in rels:
        cells, js[rel] = [], {}
        for l in LANGS:
            rows = [r for r in a["closed"] if r["q_lang"] == l and r["relation"] == rel]
            v = M.rate(rows, True, "paired"); js[rel][f"closed_{l}"] = v; cells.append(f1(v))
        for c, l in (("supplied", "ru"), ("supplied", "hi"), ("cross", "ru"), ("cross", "hi")):
            rows = [r for r in a[c] if r["q_lang"] == l and r["relation"] == rel]
            v = M.rate(rows, True, "paired") if rows else None; js[rel][f"{c}_{l}"] = v; cells.append(f1(v))
        n = len({r["fact_id"] for r in a["closed"] if r["relation"] == rel and r["changed"]})
        lines.append(f"| {rel} (n={n} changed facts) | " + " | ".join(cells) + " |")
    return lines, js


# ---------------------------------------------------------------- A6
def two_by_two(closed, cross, lang):
    """Items (fact, world, template) on changed facts: target question -> EN answer correct? x -> target answer correct?"""
    k = lambda r: (r["fact_id"], r["world"], r["template"])
    cl = {k(r): r for r in closed if r["q_lang"] == lang and r["changed"]}
    cr = {k(r): r for r in cross if r["q_lang"] == lang and r["changed"]}
    common = sorted(set(cl) & set(cr))
    c = Counter((cr[x]["correct"], cl[x]["correct"]) for x in common)
    return {"n_items": len(common), "en_yes_tgt_yes": c[(True, True)], "en_yes_tgt_no": c[(True, False)],
            "en_no_tgt_yes": c[(False, True)], "en_no_tgt_no": c[(False, False)]}


def error_kinds(closed, lang, facts_by_id, prior=None):
    """target -> target errors on changed facts: other world's value / parent's no-context pick / something else."""
    out = Counter()
    for r in closed:
        if r["q_lang"] != lang or not r["changed"] or r["correct"]:
            continue
        f = facts_by_id[r["fact_id"]]
        other = f["answer_B"] if r["world"] == "A" else f["answer_A"]
        pr = None if prior is None else prior.get((r["fact_id"], r["template"], lang))
        if r["pred"] == other:
            out["other_world_value"] += 1
            if pr is not None and pr == other:
                out["other_world_value_and_parent_prior"] += 1
        elif pr is not None and r["pred"] == pr:
            out["parent_prior"] += 1
        else:
            out["something_else"] += 1
    out["n_errors"] = sum(v for k, v in out.items() if k in ("other_world_value", "parent_prior", "something_else"))
    return dict(out)


def found_not_said(closed_scores, cross, lang):
    """Items with target question -> EN answer correct and target -> target wrong: rank of the correct target candidate
    (1 = best) and log-prob margin (correct minus best)."""
    k = lambda r: (r["fact_id"], r["world"], r["template"])
    cr = {k(r): r for r in cross if r["q_lang"] == lang and r["changed"]}
    ranks, margins = [], []
    for r in closed_scores:
        if r["q_lang"] != lang or not r["changed"] or r["correct"]:
            continue
        x = cr.get(k(r))
        if x is None or not x["correct"]:
            continue
        s = np.array(r["scores"], dtype=float)
        g = float(r["lp_gold"])
        ranks.append(int((s > g + 1e-6).sum()) + 1)
        margins.append(g - float(s.max()))
    if not ranks:
        return {"n": 0}
    ranks, margins = np.array(ranks), np.array(margins)
    return {"n": int(len(ranks)), "rank_median": float(np.median(ranks)), "rank_2_share": float(100 * np.mean(ranks == 2)),
            "rank_le3_share": float(100 * np.mean(ranks <= 3)), "rank_mean": float(ranks.mean()),
            "margin_median": float(np.median(margins)), "margin_p25": float(np.percentile(margins, 25)),
            "margin_p75": float(np.percentile(margins, 75)), "n_cands_median": None}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--partb", default=None, help="Part B output dir (dossier_b_predictions.parquet) for A6b/A6c")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tok = load_tokenizer()
    A = Assets.load("data")
    facts = load_facts("data/facts_v2.jsonl", ["P1", "P2"])
    fbi = {f["fact_id"]: f for f in facts}
    md, js = ["# Part A results (computed from saved files; no GPU)", ""], {}

    # ---- A2 scoring
    md += ["## A2 Scoring", "", "### Candidate sets", "",
           "| Relation | Pool | Candidates per item | Built from |", "|---|---|---|---|"]
    from wo.data.make_facts import RELATIONS
    for rel, spec in RELATIONS.items():
        n = len(A.pool_labels(spec["pool"]))
        md.append(f"| {rel} | {spec['pool']} | {n} | every value of the pool, as its canonical label in the answer "
                  f"language (`labels.json` first entry; years as digits), followed by `<|im_end|>` |")
    md += ["", "### Label length in tokens (canonical label, without `<|im_end|>`)", "",
           "| Pool | " + " | ".join(f"{l.upper()} single-token % / mean / max" for l in LANGS) + " |",
           "|---|" + "---|" * len(LANGS)]
    tl = {}
    for pool in sorted({spec["pool"] for spec in RELATIONS.values()}):
        cells = []
        for l in LANGS:
            n = [len(tok(A.canonical(pool, o, l), add_special_tokens=False)["input_ids"]) for o in A.pool_labels(pool)]
            tl[(pool, l)] = n
            cells.append(f"{100 * np.mean(np.array(n) == 1):.0f} / {np.mean(n):.2f} / {max(n)}")
        md.append(f"| {pool} | " + " | ".join(cells) + " |")
    js["A2_token_lengths"] = {f"{p}|{l}": v for (p, l), v in tl.items()}
    md += ["", "Scoring rule (`xl/evaluate.py` `score_items`): each candidate's summed continuation log-probability "
           "(sum over its tokens including `<|im_end|>`) given the prompt; prediction = argmax of the sum. "
           "`pred_norm` (sum / number of tokens) is recorded but never used for any reported number.",
           "", "Paired accuracy (`xl/metrics.py` `fact_values`, `entity_means`, `boot_mean`): for each (fact, held-out "
           "template), 1 if world A's model answers A's value AND world B's model answers B's value; averaged over the "
           "templates of the fact, then over the facts of an entity, then over entities. 95% CI = percentile interval of "
           f"{C.BOOT_DRAWS_DEV} entity-resampling draws, seed {C.BOOT_SEED}. Headline numbers use changed facts only.", ""]

    # ---- A3 prompts
    f0 = next(f for f in facts if f["changed"] and f["relation"] == "hq_country")
    md += ["## A3 Prompts (verbatim, decoded token ids; one fact, both held-out templates)", "",
           f"Fact: `{f0['fact_id']}`, world A value `{f0['answer_A']}`, world B value `{f0['answer_B']}`.", ""]
    WRAP_PRE, WRAP_POST = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n", \
        "<|im_end|>\n<|im_start|>assistant\n"
    md += ["Every evaluation prompt is exactly `" + WRAP_PRE.replace("\n", "\\n") + "{user}" + WRAP_POST.replace("\n", "\\n")
           + "` (Qwen chat template, `EVAL_SYSTEM`); below, `{user}` is quoted verbatim (decoded token ids) and the "
           "wrapper is checked to match for every example. The answer is scored right after `assistant\\n`. Each block "
           "below holds two prompts: held-out template 0, a blank line, held-out template 1 (no prompt contains a blank "
           "line itself).", ""]

    def show(title, its, n=2):
        users, cl = [], []
        for it in its[:n]:
            text = tok.decode(it["prompt"])
            assert text.startswith(WRAP_PRE) and text.endswith(WRAP_POST), text
            user = text[len(WRAP_PRE):-len(WRAP_POST)]
            assert "\n\n" not in user, user
            users.append(user)
            pool = next(f["pool"] for f in facts if f["fact_id"] == it["fact_id"])
            gi = A.pool_labels(pool).index(it["gold"])
            cands = [tok.decode(c) for c in it["cands"][:4]]
            cl.append(f"Candidates: {len(it['cands'])}; first 4 decoded: `{' | '.join(cands)}`; gold: `{tok.decode(it['cands'][gi])}`")
        md.extend([f"### {title}", "", "```", "\n\n".join(users), "```"]
                  + (cl[:1] if len(set(cl)) == 1 else [f"Template {i}: {c}" for i, c in enumerate(cl)]) + [""])

    for l in ("en", "ru", "hi"):
        show(f"Closed book, {l.upper()}", items_for([f0], A, tok, "A", l, l, "heldout", "closed"))
        show(f"Supplied fact (Phase 1), {l.upper()}", items_for([f0], A, tok, "A", l, l, "heldout", "context"))
    for ql, al in (("ru", "en"), ("en", "ru"), ("hi", "en"), ("en", "hi")):
        show(f"Question {ql.upper()} -> answer {al.upper()}", items_for([f0], A, tok, "A", ql, al, "heldout", "closed"))
    show("B0 teacher (Part B), RU: English fact line, RU instruction / question / candidates", D.teacher_items([f0], A, tok, "A", "ru"))
    from xl.modeling import prompt_ids
    from xl.data import EN_INSTRUCTION
    md += ["### Writer training prompt (English, `wrapper=\"train\"`: Qwen's default system text)", "", "```",
           tok.decode(prompt_ids(tok, f0["questions_en"][0], EN_INSTRUCTION, "train")), "```", "",
           "Language of the supplied fact (Phase 1 `supplied` condition, `xl/evaluate.py` `items_for`): the fact line is "
           "`<entity> — <relation name in the QUESTION language>: <value as the canonical label in the ANSWER language>`, "
           "placed between the instruction and the question in the user turn. So in RU/HI it is written in RU/HI, not English.",
           ""]

    # ---- A5 results
    ARM, parent_sup = arms()
    md += ["## A5 Results per arm (P1+P2 = 200 entities, 400 changed facts, held-out phrasings; changed facts)", "",
           "Columns A/B = accuracy in that world; paired = both worlds right. Q-lang -> EN answer = target-language "
           "question scored against the English candidate labels (RU/HI only; not run for DE in Phase 1).", ""]
    js["A5"] = {}
    for name in ("W0", "W0K", "W1", "W2", "W3"):
        lines, t = arm_table(ARM[name])
        js["A5"][name] = t
        md += [f"### {name}", ""] + lines + [""]
    # readers
    rd = load_rows(os.path.join(P1F, "decisive_method_predictions.parquet"))
    md += ["### Readers R1-R5 (on the W0 states; RU/HI only; closed = with the reader on)", "",
           "| Reader | Lang | Closed A | Closed B | Closed paired [95% CI] | Supplied paired (reader on) |", "|---|---|---|---|---|---|"]
    js["A5"]["readers"] = {}
    for (rdr, l), rows in sorted(by(rd, "reader", "q_lang").items()):
        cl = [r for r in rows if r["condition"] == "closed"]; su = [r for r in rows if r["condition"] == "context"]
        b = ci(cl); s = M.rate(su, True, "paired") if su else None
        js["A5"]["readers"][f"{rdr}|{l}"] = {"closed_paired": b, "supplied_paired": s,
                                             "n_supplied_facts": len({r["fact_id"] for r in su})}
        md.append(f"| {rdr} | {l.upper()} | {f1(M.rate(cl, True, 'acc_A'))} | {f1(M.rate(cl, True, 'acc_B'))} | {fmt(b)} | "
                  f"{f1(s)} (n={len({r['fact_id'] for r in su})} facts) |")
    md += ["", "### Per relation, W0 (closed-book / supplied / question -> EN answer; paired, changed facts)", ""]
    lines, js["A5_rel_W0"] = relation_table(ARM["W0"]); md += lines + [""]
    md += ["### Per relation, W2", ""]
    lines, js["A5_rel_W2"] = relation_table(ARM["W2"]); md += lines + [""]
    md += ["### Parent, supplied fact (Phase 1 condition, P1+P2)", "", "| Lang | A | B | paired [95% CI] |", "|---|---|---|---|"]
    for l in LANGS:
        rows = [r for r in parent_sup if r["q_lang"] == l]
        md.append(f"| {l.upper()} | {f1(M.rate(rows, True, 'acc_A'))} | {f1(M.rate(rows, True, 'acc_B'))} | {fmt(ci(rows))} |")
    md.append("")

    # ---- A6 error analysis
    pb = None
    if a.partb and os.path.exists(os.path.join(a.partb, "dossier_b_predictions.parquet")):
        pb = pd.read_parquet(os.path.join(a.partb, "dossier_b_predictions.parquet"))
    prior = None
    if pb is not None:
        pc = pb[(pb["step"] == "B0") & (pb["cond"] == "closed")]
        prior = {(r.fact_id, int(r.template), r.q_lang): r.pred for r in pc.itertuples() if r.world == "A"}
    md += ["## A6 Error analysis (changed facts; unit = item = (fact, world, held-out template))", ""]
    js["A6"] = {}
    # Two sources, never mixed in one row: the recorded Phase 1 prediction files (no DE -> EN condition there) and the
    # Part B retrain of the same arm with the frozen recipe (all three languages, every candidate score kept).
    def sources(name):
        out = [("Phase 1 files", ARM[name]["closed"], ARM[name]["cross"], ("ru", "hi"))]
        if pb is not None:
            arm_b = "W0_retrained" if name == "W0" else "W2_retrained"
            cl = sum((rows_of(pb, step="A6", arm=arm_b, cond=f"closed_scores_{l}") for l in ("de", "ru", "hi")), [])
            cr = sum((rows_of(pb, step="A6", arm=arm_b, cond=f"cross_{l}_scores") for l in ("de", "ru", "hi")), [])
            if cl:
                out.append((f"Part B {arm_b}", cl, cr, ("de", "ru", "hi")))
        return out
    md += ["### (a) 2x2: target question -> English answer correct? x target question -> target answer correct?", "",
           "| Arm | Source | Lang | Items | EN yes, target yes | EN yes, target no (found, not said) | EN no, target yes | EN no, target no |",
           "|---|---|---|---|---|---|---|---|"]
    for name in ("W0", "W2"):
        for src, closed, cross, langs in sources(name):
            for l in langs:
                t = two_by_two(closed, cross, l); js["A6"][f"a|{name}|{src}|{l}"] = t
                md.append(f"| {name} | {src} | {l.upper()} | {t['n_items']} | {t['en_yes_tgt_yes']} | {t['en_yes_tgt_no']} | "
                          f"{t['en_no_tgt_yes']} | {t['en_no_tgt_no']} |")
    md += ["", "Phase 1 files have no DE question -> EN answer condition, so DE comes from the Part B retrain only.", "",
           "### (b) Target -> target errors: which wrong value was chosen", "",
           "Priority: other world's value, then the parent's own no-context pick for the same question (from Part B, B0 "
           "closed-book parent run), then something else.", "",
           "| Arm | Source | Lang | Errors | Other world's value | of which also the parent's pick | Parent's no-context pick | Something else |",
           "|---|---|---|---|---|---|---|---|"]
    for name in ("W0", "W2"):
        for src, closed, _, _ in sources(name):
            for l in ("de", "ru", "hi"):
                e = error_kinds(closed, l, fbi, prior); js["A6"][f"b|{name}|{src}|{l}"] = e
                pp = "pending Part B" if prior is None else e.get("parent_prior", 0)
                md.append(f"| {name} | {src} | {l.upper()} | {e['n_errors']} | {e.get('other_world_value', 0)} | "
                          f"{'pending Part B' if prior is None else e.get('other_world_value_and_parent_prior', 0)} | {pp} | "
                          f"{e.get('something_else', 0)} |")
    md += ["", "### (c) Found but not said: rank and margin of the correct target-language candidate", ""]
    if pb is None:
        md += ["Pending Part B: the Phase 1 prediction files keep only the gold and the other world's log-prob, not every "
               "candidate's score, so the rank cannot be computed from them. Part B rescored the retrained W0 (and W2 if "
               "time allowed) with all candidate scores kept.", ""]
    else:
        md += ["| Arm (retrained, Part B) | Lang | Items found-not-said | Median rank | Rank 2 % | Rank <= 3 % | Median margin (nats) | IQR margin |",
               "|---|---|---|---|---|---|---|---|"]
        for arm_b in ("W0_retrained", "W2_retrained"):
            for l in ("de", "ru", "hi"):
                cs = rows_of(pb, step="A6", arm=arm_b, cond=f"closed_scores_{l}")
                cr = rows_of(pb, step="A6", arm=arm_b, cond=f"cross_{l}_scores" if l != "de" else "cross_de_scores")
                if not cs:
                    md.append(f"| {arm_b} | {l.upper()} | not run | | | | | |"); continue
                r = found_not_said(cs, cr, l); js["A6"][f"c|{arm_b}|{l}"] = r
                if r["n"] == 0:
                    md.append(f"| {arm_b} | {l.upper()} | 0 | | | | | |"); continue
                md.append(f"| {arm_b} | {l.upper()} | {r['n']} | {r['rank_median']:.0f} | {r['rank_2_share']:.1f} | "
                          f"{r['rank_le3_share']:.1f} | {r['margin_median']:.2f} | [{r['margin_p25']:.2f}, {r['margin_p75']:.2f}] |")
        md.append("")

    # ---- A7 Step A
    s1b = json.load(open(os.path.join(RUN, "phase1b.json"), encoding="utf-8"))
    from xl.phase1b import CONCEPT_TEXT
    ru = items_for([f0], A, tok, "A", "ru", "ru", "heldout")[0]
    en = items_for([f0], A, tok, "A", "en", "en", "heldout")[0]
    md += ["## A7 Step A (oracle patch on the W0 states), exactly", "",
           "Target run: the written model (W0 state of the item's split and world), closed-book target-language "
           "question, held-out phrasings, changed facts, full candidate pools. Example target prompt (RU):", "",
           "```", tok.decode(ru["prompt"]), "```", "",
           "O1 source run: the same written model on the English held-out question of the same fact (template index t mod "
           "number of English held-out templates). Example source prompt:", "", "```", tok.decode(en["prompt"]), "```", "",
           "Position: the final prompt position (the `\\n` after `<|im_start|>assistant`), residual stream after block l "
           "(0-based). The patch replaces the whole residual vector at that one position in that one block; later "
           "positions (the answer tokens) are not patched.", "",
           "O2 vector: c(o) for the correct answer o = mean over EN/DE/RU/HI of the PARENT's residual after block l at the "
           "last token of the label in these texts: " + "; ".join(f"{k.upper()} `{v}`" for k, v in CONCEPT_TEXT.items()) + ".", "",
           "| Split | Lang | O0 (no patch) | " + " | ".join(f"O1@{l} / O2@{l}" for l in s1b["layers"]) + " |",
           "|---|---|---|" + "---|" * len(s1b["layers"])]
    for l in ("ru", "hi"):
        v = s1b["step_a_V"][l]
        md.append(f"| V (400 facts) | {l.upper()} | {v['O0']:.1f} | " + " | ".join(
            f"{v[f'O1@{x}']:.1f} / {v[f'O2@{x}']:.1f}" for x in s1b["layers"]) + " |")
    md += ["", f"P1+P2 at the layer chosen on V (l = {s1b['step_a']['layer']}, highest RU/HI-average O2 on V):", "",
           "| Lang | O0 | O0 recorded | O1 [95% CI] | O2 [95% CI] | O2 - O1 [95% CI] |", "|---|---|---|---|---|---|"]
    for l in ("ru", "hi"):
        v = s1b["step_a"]["lang"][l]
        md.append(f"| {l.upper()} | {v['O0']:.1f} | {v['O0_recorded']:.1f} | {fmt(v['O1_ci'])} | {fmt(v['O2_ci'])} | {fmt(v['O2_minus_O1'])} |")
    md += ["", "Recorded status: `STEP_A_STOP`, later re-recorded by the owner as INVALID (no manipulation effect: even the "
           "correct answer's concept left accuracy at the no-patch level). All numbers: paired accuracy, changed facts.", ""]

    js["meta"] = {"facts": len(facts), "entities": len({f["entity"] for f in facts})}
    open(os.path.join(OUT, "partA_results.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(js, open(os.path.join(OUT, "partA_results.json"), "w", encoding="utf-8"), indent=1, default=str)
    print("wrote", os.path.join(OUT, "partA_results.md"), len(md), "lines")


def rows_of(pb, **flt):
    d = pb
    for k, v in flt.items():
        d = d[d[k] == v]
    rows = d.to_dict("records")
    for r in rows:
        r["changed"], r["correct"] = B(r["changed"]), B(r["correct"])
        r["template"] = int(r["template"])
        if isinstance(r.get("scores"), str):             # parquet stores the score lists as JSON text
            r["scores"] = json.loads(r["scores"])
        elif r.get("scores") is not None and not isinstance(r["scores"], list):
            r["scores"] = list(r["scores"])
    return rows


if __name__ == "__main__":
    main()
