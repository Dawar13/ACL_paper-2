"""CTW (final Phase 1 run) report data: Rung 1 tables, pre-registered gates, figures.

Reads the files copied from the VMs (xl_out/ctw/r1_<model>_<job>/x/runs/ctw/...) and the Rung 0 JSONs (runs/ctw/r0_*.json)
and writes reports/ctw/{tables.md, results.json, delta_sha256.json} and reports/figures/ctw/F*.png.
Gates follow the instruction's section 4 with the branch-B4 reading fixed in DECISIONS_LOG 30 Dec 14:58: G1-G3 use RD-K4 in
CTW's place; G5 stays CTW-closed vs MEMIT. Bootstrap: entity-clustered, 2,000 draws, seed C.BOOT_SEED (270129).
"""
from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from xl import config as C            # noqa: E402
from xl import metrics as M           # noqa: E402
from xl.data import load_facts        # noqa: E402


def _liw():
    spec = importlib.util.spec_from_file_location("xl_liw_report", os.path.join(ROOT, "scripts", "xl_liw_report.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L = _liw()
f1, ci_s, est, tick, table, mean = L.f1, L.ci_s, L.est, L.tick, L.table, L.mean

LANGS7 = ["en", "de", "ru", "hi", "fr", "zh", "es"]
NON_EN = LANGS7[1:]
SUP = ["en", "de", "ru", "hi"]
DRAWS = 2000
BIG = {"q7": "Qwen2.5-7B-Instruct", "l8": "Llama-3.1-8B-Instruct"}
R0_MODELS = {"q15": "Qwen2.5-1.5B-Instruct", **BIG}
CTW_STANDIN = "RD-K4"                          # branch B4 (DECISIONS_LOG 30 Dec 14:58)
BASELINES = ["FT", "MEMIT", "AlphaEdit", "GRACE"]  # arms 1-4, English only
LORA_ARMS = {"FT", "OCD-S2", "TT", "CTW-LoRA", "RD-K2", "RD-K4", "RD-K8"}
ORDER = ["parent", "FT", "MEMIT", "MEMIT-std", "AlphaEdit", "GRACE", "CTW-closed", "CTW-LoRA", "CTW-ML", "CTW-call",
         "OCD-S2", "TT", "RD-K2", "RD-K4", "RD-K8"]
DESC = {"parent": "parent, no edit (floor)", "FT": "1. FT: W0 recipe, English answers",
        "MEMIT": "2. MEMIT, chosen band, word target (cause control)", "MEMIT-std": "2b. MEMIT, standard band",
        "AlphaEdit": "3. AlphaEdit", "GRACE": "4. GRACE", "CTW-closed": "5. CTW-closed (concept target, MEMIT solver)",
        "CTW-LoRA": "6. CTW-LoRA (concept InfoNCE, no answer loss)", "OCD-S2": "7. OCD-S2 (self-made DE+RU questions)",
        "TT": "8. Translate-train (NLLB DE+RU QA, target-language answers)", "CTW-ML": "9. CTW-closed, ML-keys",
        "CTW-call": "10. CTW-closed, c-all target", "RD-K2": "B4: Reader Distillation, K=2 (EN, RU)",
        "RD-K4": "B4: Reader Distillation, K=4 (EN, RU, DE, JA) - stands in for CTW",
        "RD-K8": "B4: Reader Distillation, K=8 (+AR, KO, FR, ZH)"}
SOURCES = [("base", ""), ("base", "ctwlora"), ("rd", ""), ("edit", ""), ("edit", "first")]


def r1(x, nd=1):
    return None if x is None else round(float(x), nd)


# ------------------------------------------------------------------------------------------------- loading
class Model:
    def __init__(self, key, xo, facts):
        self.key, self.xo, self.facts = key, xo, facts
        self.arms, self.meta, self.missing, self._rows = {}, {}, {}, {}
        for job, sub in SOURCES:
            d = os.path.join(xo, f"r1_{key}_{job}", "x", "runs", "ctw", f"r1_{key}_{job}", sub)
            f = os.path.join(d, "r1.json")
            if not os.path.isfile(f):
                continue
            r = json.load(open(f, encoding="utf-8"))
            self.meta[job + (f"/{sub}" if sub else "")] = r
            for arm, a in r.get("arms", {}).items():
                ok = (a.get("summary") or {}).get("mean6") is not None
                if not ok:
                    self.missing.setdefault(arm, a.get("status") or "no summary")
                    continue
                if arm in self.arms and sub == "first":
                    continue
                self.arms[arm] = {**a, "src": d, "job": job + (f"/{sub}" if sub else "")}
                self.missing.pop(arm, None)

    def rows(self, arm, kind="closed"):
        k = (arm, kind)
        if k not in self._rows:
            out = []
            p = os.path.join(self.arms[arm]["src"], "predictions.jsonl.gz")
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    t = r["tag"].split("/")
                    if t[0] != arm or t[-1] != kind:
                        continue
                    f = self.facts[r["fact_id"]]
                    r["entity"], r["changed"] = f["entity"], f["changed"]
                    out.append(r)
            if kind == "closed":
                # an arm stopped on time can lack a state (e.g. RD-K8 on Qwen-7B has no P2B): keep only items scored
                # in both worlds, as R0.summ does (DECISIONS_LOG 30 Dec, one-world summ fix)
                w = {}
                for r in out:
                    w.setdefault((r["fact_id"], r["q_lang"], r["template"]), set()).add(r["world"])
                out = [r for r in out if w[(r["fact_id"], r["q_lang"], r["template"])] >= {"A", "B"}]
            self._rows[k] = out
        return self._rows[k]

    def lang_rows(self, arm, l, template=None):
        return [r for r in self.rows(arm) if r["q_lang"] == l and (template is None or r["template"] == template)]

    def sm(self, arm):
        return self.arms[arm]["summary"] if arm in self.arms else None

    def closed(self, arm, l):
        s = self.sm(arm)
        return None if s is None else est((s["closed"].get(l) or {}).get("paired"))

    def edit_meta(self, key):
        for j in ("edit", "edit/first"):
            if key in (self.meta.get(j) or {}):
                return self.meta[j][key]
        return None


def paired_t0(m, arm, l):
    rows = m.lang_rows(arm, l, template=0)
    return M.boot_mean(M.entity_means(M.fact_values(rows, True, "paired")), DRAWS)["est"] if rows else None


def mdiff(m, x, y, langs=NON_EN):
    if x not in m.arms or y not in m.arms:
        return None
    b = M.macro_diff([(m.lang_rows(x, l), m.lang_rows(y, l)) for l in langs], True, "paired", DRAWS)
    return {k: (r1(v) if k != "n_entities" else v) for k, v in b.items()}


def state_eval(a, key):
    """Mean over the four states (P1A, P1B, P2A, P2B) of states[sw]['eval'][key][lang]; prose: worst state."""
    per = defaultdict(list)
    for sw, st in (a.get("states") or {}).items():
        ev = (st or {}).get("eval") or {}
        v = ev.get(key)
        if isinstance(v, dict):
            for l, x in v.items():
                per[l].append(x)
    return per


# ------------------------------------------------------------------------------------------------- teacher
def teacher(r0):
    s0 = r0["steps"]["step0"]
    t = s0.get("p_teacher_t0") or s0["p_teacher"]
    out = {l: est((t.get(l) or {}).get("paired")) for l in LANGS7}
    out["mean6"] = s0.get("p_teacher_t0_mean6", s0.get("p_teacher_mean6"))
    g = (r0["steps"].get("gen") or {}).get("teacher") or {}
    out["gen"] = {l: (g.get(l) or {}).get("exact_match_pct") for l in LANGS7}
    out["gen_mean6"] = mean([out["gen"][l] for l in NON_EN])
    return out


# ------------------------------------------------------------------------------------------------- gates
def g4(m, arm):
    a, p = m.arms.get(arm), m.arms.get("parent")
    if a is None:
        return None
    lora = arm in LORA_ARMS
    kl_max, nll_max = (0.10, 1.05) if lora else (0.05, 1.02)
    nat = state_eval(a, "native")
    unr = state_eval(a, "unrelated")
    out = {"thresholds": {"kl": kl_max, "nll": nll_max}}
    if p is not None:
        pn = state_eval(p, "native")
        out["native_preserved"] = {l: r1(100 * np.mean(nat[l]) / np.mean(pn[l])) for l in LANGS7
                                   if nat.get(l) and pn.get(l) and np.mean(pn[l]) > 0}
        out["native_pass"] = bool(out["native_preserved"]) and all(v >= 95 for v in out["native_preserved"].values())
        sa, sp = a["summary"].get("supplied") or {}, p["summary"].get("supplied") or {}
        out["supplied"] = {l: (est((sa.get(l) or {}).get("paired")), est((sp.get(l) or {}).get("paired"))) for l in SUP}
        out["supplied_pass"] = all(x is not None and y is not None and x >= y - 2 for x, y in out["supplied"].values())
    else:
        out["native_pass"] = out["supplied_pass"] = None
    out["unrelated"] = {l: r1(np.mean(v)) for l, v in unr.items() if v and None not in v}
    out["unrelated_pass"] = bool(out["unrelated"]) and all(v >= 95 for v in out["unrelated"].values())
    kl, nll = {}, {}
    for sw, st in (a.get("states") or {}).items():
        pr = ((st or {}).get("eval") or {}).get("prose") or {}
        for l, v in pr.items():
            kl[l] = max(kl.get(l, 0), v.get("kl_per_token") or 0)
            nll[l] = max(nll.get(l, 0), v.get("nll_ratio") or 0)
    out["prose_kl"], out["prose_nll"] = {l: r1(v, 4) for l, v in kl.items()}, {l: r1(v, 4) for l, v in nll.items()}
    out["prose_pass"] = bool(kl) and all(v <= kl_max for v in kl.values()) and all(v <= nll_max for v in nll.values())
    parts = [out["native_pass"], out["unrelated_pass"], out["supplied_pass"], out["prose_pass"]]
    out["pass"] = None if None in parts else all(parts)
    return out


def gates(m, T, cand=CTW_STANDIN):
    g = {"candidate": cand}
    if cand not in m.arms:
        g["note"] = f"{cand} not available"
        return g
    base = [b for b in BASELINES if b in m.arms]
    g["baselines_available"] = base
    g["baselines_missing"] = [b for b in BASELINES if b not in m.arms]
    if base:
        best = max(base, key=lambda b: m.sm(b)["mean6"])
        d = mdiff(m, cand, best)
        g["G1"] = {"best_baseline": best, "cand_mean6": m.sm(cand)["mean6"], "best_mean6": m.sm(best)["mean6"],
                   "diff": d, "pass": d is not None and d["est"] >= 20 and d["lo"] > 0}
        bg = max(base, key=lambda b: m.sm(b).get("gen_mean6") or -1)
        dg = (m.sm(cand).get("gen_mean6") or 0) - (m.sm(bg).get("gen_mean6") or 0)
        g["G1gen"] = {"best_baseline": bg, "cand": m.sm(cand).get("gen_mean6"), "best": m.sm(bg).get("gen_mean6"),
                      "diff": r1(dg), "pass": dg >= 15}
        g["G3"] = {"cand_en": m.sm(cand)["en"], "best_en": m.sm(best)["en"],
                   "pass": m.sm(cand)["en"] >= m.sm(best)["en"] - 3}
    c6 = mean([paired_t0(m, cand, l) for l in NON_EN])
    g["G2"] = {"cand_mean6_t0": r1(c6), "cand_mean6_both": m.sm(cand)["mean6"], "teacher_mean6_t0": T["mean6"],
               "ratio_t0": r1(100 * c6 / T["mean6"]) if c6 is not None else None,
               "ratio_both": r1(100 * m.sm(cand)["mean6"] / T["mean6"]),
               "pass": c6 is not None and c6 >= 0.80 * T["mean6"]}
    g["G4"] = g4(m, cand)
    if "CTW-closed" in m.arms and "MEMIT" in m.arms:
        d5 = mdiff(m, "CTW-closed", "MEMIT")
        g["G5"] = {"ctw_closed": m.sm("CTW-closed")["mean6"], "memit": m.sm("MEMIT")["mean6"], "diff": d5,
                   "pass": d5["est"] >= 15}
    return g


def verdict(G):
    def allp(k):
        v = [((G[m].get(k) or {}).get("pass") if k != "G4" else (G[m].get("G4") or {}).get("pass")) for m in BIG]
        # "on both big models": a fail on either model fails the gate even if the other is not computable
        return False if False in v else (None if None in v else True)
    p = {k: allp(k) for k in ("G1", "G2", "G3", "G4", "G5", "G1gen")}
    core = [p["G1"], p["G2"], p["G3"], p["G4"]]
    if all(x is True for x in core):
        v = "STRONG GO" if p["G5"] and p["G1gen"] else "GO"
    elif any(x is False for x in core):
        v = "NO-GO"
    else:
        v = "INCOMPLETE"
    return v, p


# ------------------------------------------------------------------------------------------------- tables
def arm_list(m):
    return [a for a in ORDER if a in m.arms] + [a for a in m.arms if a not in ORDER]


def main_table(m, T):
    head = ["arm"] + [l.upper() for l in LANGS7] + ["6-lang mean", "gen EM 6-lang", "fidelity (ln) 6-lang", "source"]
    rows = []
    for a in arm_list(m):
        s = m.sm(a)
        rows.append([DESC.get(a, a)] + [ci_s((s["closed"].get(l) or {}).get("paired")) for l in LANGS7] +
                    [f1(s["mean6"]), f1(s.get("gen_mean6")), f1(mean(list((s.get("fidelity_ln") or {}).values()))),
                     m.arms[a]["job"]])
    rows.append(["teacher (English fact in prompt; template 0)"] + [f1(T[l]) for l in LANGS7] +
                [f1(T["mean6"]), f1(T["gen_mean6"]), "–", "Rung 0 step 0"])
    return table(head, rows)


def gen_table(m, T):
    head = ["arm"] + [l.upper() for l in LANGS7] + ["6-lang mean"]
    rows = [[DESC.get(a, a)] + [f1(((m.sm(a).get("gen") or {}).get(l) or {}).get("exact_match_pct")) for l in LANGS7] +
            [f1(m.sm(a).get("gen_mean6"))] for a in arm_list(m)]
    rows.append(["teacher"] + [f1(T["gen"][l]) for l in LANGS7] + [f1(T["gen_mean6"])])
    return table(head, rows)


def ft_language_table(m):
    if "FT" not in m.arms:
        return "FT not available."
    s = m.sm("FT")
    head = ["language", "closed paired, target-language answer", "fidelity, summed (% target-language argmax)",
            "answers in English, summed (%)", "fidelity, length-normalised", "free-gen target script (%)"]
    rows = []
    for l in NON_EN:
        fs = (s.get("fidelity_sum") or {}).get(l)
        rows.append([l.upper(), f1(m.closed("FT", l)), f1(fs), f1(None if fs is None else 100 - fs),
                     f1((s.get("fidelity_ln") or {}).get(l)), f1(((s.get("gen") or {}).get(l) or {}).get("target_script_pct"))])
    return table(head, rows)


def damage_table(m):
    head = ["arm", "native preserved, min over 7 langs (%)", "unrelated unchanged, min (%)",
            "supplied paired EN/DE/RU/HI (arm vs parent)", "prose KL max", "prose NLL ratio max", "G4"]
    rows = []
    for a in arm_list(m):
        if a == "parent":
            continue
        g = g4(m, a)
        np_ = g.get("native_preserved") or {}
        sup = g.get("supplied") or {}
        rows.append([a, f1(min(np_.values()) if np_ else None), f1(min(g["unrelated"].values()) if g["unrelated"] else None),
                     " / ".join(f"{f1(x)} vs {f1(y)}" for x, y in sup.values()) if sup else "–",
                     f1(max(g["prose_kl"].values()) if g["prose_kl"] else None, 4),
                     f1(max(g["prose_nll"].values()) if g["prose_nll"] else None, 3), tick(g["pass"])])
    return table(head, rows)


def dose_table(m):
    dose = m.edit_meta("dose")
    if not dose:
        return "Dose-response not run on this model."
    out = []
    for arm, rec in dose.items():
        head = ["s"] + [l.upper() for l in LANGS7] + ["6-lang mean", "spread EN - mean6", "gen EM 6-lang"]
        rows = []
        for s, v in rec.items():
            a6 = mean([v["acc"].get(l) for l in NON_EN])
            rows.append([s] + [f1(v["acc"].get(l)) for l in LANGS7] + [f1(a6), f1(v.get("spread_en_minus_mean6")),
                                                                         f1(mean([v["gen_em"].get(l) for l in NON_EN]))])
        out.append(f"**{arm}** (P1-A, closed-book item accuracy on world A, union candidates; generation exact match)\n\n"
                   + table(head, rows))
    return "\n\n".join(out)


def gate_table(G):
    head = ["gate", "rule"] + [BIG[m] for m in BIG]
    def c(m, k, fmt):
        g = G[m].get(k)
        return "–" if not g else f"{fmt(g)} → {tick(g.get('pass'))}"
    rows = [
        ["G1", f"{CTW_STANDIN} − best of FT/MEMIT/AlphaEdit/GRACE, 6-lang closed paired ≥ +20, lower CI > 0",
         *[c(m, "G1", lambda g: f"vs {g['best_baseline']}: {ci_s(g['diff'])}") for m in BIG]],
        ["G1-gen", "same, free-generation exact match ≥ +15",
         *[c(m, "G1gen", lambda g: f"vs {g['best_baseline']}: {f1(g['cand'])} − {f1(g['best'])} = {f1(g['diff'])}") for m in BIG]],
        ["G2", "6-lang mean ≥ 0.80 × teacher (template 0, like for like)",
         *[c(m, "G2", lambda g: f"{f1(g['cand_mean6_t0'])} / {f1(g['teacher_mean6_t0'])} = {f1(g['ratio_t0'])}%") for m in BIG]],
        ["G3", "EN ≥ best English-only baseline's EN − 3",
         *[c(m, "G3", lambda g: f"{f1(g['cand_en'])} vs {f1(g['best_en'])}") for m in BIG]],
        ["G4", "native ≥ 95% kept, unrelated ≥ 95% unchanged, supplied ≥ parent − 2, prose KL ≤ 0.10 and NLL ≤ 1.05 (LoRA)",
         *[c(m, "G4", lambda g: "native " + tick(g.get("native_pass")) + ", unrelated " + tick(g.get("unrelated_pass")) +
             ", supplied " + tick(g.get("supplied_pass")) + ", prose " + tick(g.get("prose_pass"))) for m in BIG]],
        ["G5", "CTW-closed − MEMIT (same band), 6-lang mean ≥ +15",
         *[c(m, "G5", lambda g: f"{f1(g['ctw_closed'])} − {f1(g['memit'])}: {ci_s(g['diff'])}") for m in BIG]],
    ]
    return table(head, rows)


def compare_table(m, T):
    """Pairwise 6-language differences with CIs: the stand-in and the other method arms against the best baseline."""
    base = [b for b in BASELINES if b in m.arms]
    if not base:
        return "No English-only baseline available."
    best = max(base, key=lambda b: m.sm(b)["mean6"])
    head = ["arm", f"− {best} (6-lang, CI)", "ceiling recovery (%)", "EN"]
    rows = []
    for a in arm_list(m):
        if a in (best, "parent"):
            continue
        d = mdiff(m, a, best)
        rec = L.recovery(m.sm(a)["mean6"], m.sm(best)["mean6"], T["mean6"])
        rows.append([DESC.get(a, a), ci_s(d), f1(rec), f1(m.sm(a)["en"])])
    return table(head, rows)


# ------------------------------------------------------------------------------------------------- figures
def figures(models, T, r0s, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    out = []

    def save(fig, name):
        fig.tight_layout(); p = os.path.join(figdir, name); fig.savefig(p, dpi=130); plt.close(fig); out.append(p)

    # F1: 6-language non-English mean per arm per model, teacher line
    fig, axs = plt.subplots(1, len(models), figsize=(6 * len(models), 4.2), squeeze=False)
    for ax, (k, m) in zip(axs[0], models.items()):
        arms = [a for a in arm_list(m) if a != "parent"]
        v = [m.sm(a)["mean6"] for a in arms]
        col = ["C3" if a == CTW_STANDIN else ("C0" if a in BASELINES else ("C2" if a.startswith("CTW") else "C7"))
               for a in arms]
        ax.bar(range(len(arms)), v, color=col)
        ax.axhline(T[k]["mean6"], ls="--", color="k", lw=1, label=f"teacher {T[k]['mean6']:.1f}")
        ax.set_xticks(range(len(arms))); ax.set_xticklabels(arms, rotation=45, ha="right", fontsize=8)
        ax.set_ylim(0, 100); ax.set_ylabel("closed paired, 6 non-English languages (%)"); ax.set_title(BIG[k])
        ax.legend(fontsize=8)
    fig.suptitle("F1: 6-language non-English mean per arm (blue: English-only baselines, green: CTW, red: RD-K4)")
    save(fig, "F1_headline.png")

    # F2: per-language bars
    show = ["FT", "MEMIT", "AlphaEdit", "CTW-closed", "OCD-S2", "TT", "RD-K4"]
    fig, axs = plt.subplots(len(models), 1, figsize=(10, 3.8 * len(models)), squeeze=False)
    for ax, (k, m) in zip(axs[:, 0], models.items()):
        sh = [a for a in show if a in m.arms]
        x = np.arange(len(LANGS7)); wd = 0.8 / (len(sh) + 1)
        for i, a in enumerate(sh):
            ax.bar(x + i * wd, [m.closed(a, l) or 0 for l in LANGS7], wd, label=a)
        ax.bar(x + len(sh) * wd, [T[k][l] or 0 for l in LANGS7], wd, label="teacher", color="0.75")
        ax.set_xticks(x + wd * len(sh) / 2); ax.set_xticklabels([l.upper() for l in LANGS7])
        ax.set_ylim(0, 100); ax.set_ylabel("closed paired (%)"); ax.set_title(BIG[k]); ax.legend(fontsize=7, ncol=8)
    fig.suptitle("F2: closed-book paired accuracy per language (P1+P2, changed facts)")
    save(fig, "F2_languages.png")

    # F3: word vs concept target per language (Rung 0 R0.3, P1+P2 template 0)
    fig, axs = plt.subplots(1, len(r0s), figsize=(5 * len(r0s), 3.8), squeeze=False)
    for ax, (k, r0) in zip(axs[0], r0s.items()):
        p = ((r0["steps"].get("r03") or {}).get("p")) or {}
        best = {}
        for name, e in p.items():
            kind = e.get("kind")
            sm = e.get("summary") or {}
            m6 = mean([est((sm.get(l) or {}).get("paired")) for l in NON_EN])
            if kind in ("word", "concept") and m6 is not None and (kind not in best or m6 > best[kind][0]):
                best[kind] = (m6, name, sm)
        x = np.arange(len(LANGS7)); wd = 0.4
        for i, kind in enumerate(("word", "concept")):
            if kind in best:
                sm = best[kind][2]
                ax.bar(x + i * wd, [est((sm.get(l) or {}).get("paired")) or 0 for l in LANGS7], wd,
                       label=f"{kind} δ ({best[kind][1]})")
        ax.set_xticks(x + wd / 2); ax.set_xticklabels([l.upper() for l in LANGS7]); ax.set_ylim(0, 100)
        ax.set_title(R0_MODELS[k], fontsize=9); ax.legend(fontsize=7)
    axs[0][0].set_ylabel("oracle δ, closed paired (%)")
    fig.suptitle("F3: word target vs concept target (Rung 0 R0.3, same δ pasted at the entity)")
    save(fig, "F3_word_vs_concept.png")

    # F4: route test (R0.4)
    fig, axs = plt.subplots(1, len(r0s), figsize=(5 * len(r0s), 3.8), squeeze=False)
    for ax, (k, r0) in zip(axs[0], r0s.items()):
        s = (r0["steps"].get("r04") or {})
        conds = [("teacher", "teacher"), ("knockout_A_question_not_entity", "block question→fact, entity kept"),
                 ("knockout_B_entity_span", "block entity span→fact")]
        x = np.arange(len(LANGS7)); wd = 0.27
        for i, (c, lab) in enumerate(conds):
            if c in s:
                ax.bar(x + i * wd, [est((s[c].get(l) or {}).get("paired")) or 0 for l in LANGS7], wd, label=lab)
        ax.set_xticks(x + wd); ax.set_xticklabels([l.upper() for l in LANGS7]); ax.set_ylim(0, 100)
        ax.set_title(R0_MODELS[k], fontsize=9); ax.legend(fontsize=7)
    axs[0][0].set_ylabel("teacher, dev, paired (%)")
    fig.suptitle("F4: route test (R0.4): does the fact travel through the entity position?")
    save(fig, "F4_route.png")

    # F6: dose-response
    dm = {k: m.edit_meta("dose") for k, m in models.items() if m.edit_meta("dose")}
    if dm:
        fig, axs = plt.subplots(len(dm), 2, figsize=(10, 3.6 * len(dm)), squeeze=False)
        for row, (k, dose) in zip(axs, dm.items()):
            for ax, arm in zip(row, ("MEMIT", "CTW-closed")):
                rec = dose.get(arm) or {}
                ss = [float(s) for s in rec]
                for l in LANGS7:
                    ax.plot(ss, [rec[s]["acc"].get(l) for s in rec], marker="o", ms=3, label=l.upper(),
                            lw=2 if l == "en" else 1)
                ax.set_title(f"{BIG[k]}: {arm}", fontsize=9); ax.set_xlabel("dose s"); ax.set_ylim(0, 100)
                ax.set_ylabel("closed accuracy, world A (%)"); ax.legend(fontsize=6, ncol=4)
        fig.suptitle("F6: dose-response, one curve per language")
        save(fig, "F6_dose.png")

    # F8: memory-circuit layer profile with bands
    fig, axs = plt.subplots(1, len(r0s), figsize=(5 * len(r0s), 3.4), squeeze=False)
    for ax, (k, r0) in zip(axs[0], r0s.items()):
        s = r0["steps"].get("r06") or {}
        if "layer_mass_share_pct" in s:
            ax.bar(s["blocks"], s["layer_mass_share_pct"], color="0.4")
            for b, c, lab in (("band_i", "C0", "band i"), ("band_ii", "C1", "band ii")):
                if s.get(b):
                    ax.axvspan(min(s[b]) - 0.5, max(s[b]) + 0.5, color=c, alpha=0.2, label=lab)
            ax.legend(fontsize=7)
        ax.set_title(R0_MODELS[k], fontsize=9); ax.set_xlabel("block")
    axs[0][0].set_ylabel("share of memory-circuit mass (%)")
    fig.suptitle("F8: memory-circuit layer profile (R0.6) with both write bands")
    save(fig, "F8_circuit_profile.png")
    return out


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    outer = os.path.dirname(os.path.dirname(ROOT))
    ap.add_argument("--xo", default=os.path.join(outer, "xl_out", "ctw"))
    ap.add_argument("--r0", default=os.path.join(ROOT, "runs", "ctw"))
    ap.add_argument("--out", default=os.path.join(ROOT, "reports"))
    ap.add_argument("--no-fig", action="store_true")
    a = ap.parse_args()
    facts = {f["fact_id"]: f for f in load_facts(os.path.join(ROOT, "data", "facts_v2.jsonl"), ["P1", "P2"])}
    r0s = {k: json.load(open(os.path.join(a.r0, f"r0_{k}.json"), encoding="utf-8")) for k in R0_MODELS
           if os.path.isfile(os.path.join(a.r0, f"r0_{k}.json"))}
    T = {k: teacher(r0s[k]) for k in BIG}
    models = {k: Model(k, a.xo, facts) for k in BIG}
    G = {k: gates(models[k], T[k]) for k in BIG}
    info = {k: {c: gates(models[k], T[k], c) for c in ("CTW-closed", "CTW-LoRA", "RD-K2", "RD-K8", "OCD-S2", "TT")
                if c in models[k].arms} for k in BIG}
    v, per = verdict(G)
    od = os.path.join(a.out, "ctw")
    os.makedirs(od, exist_ok=True)
    md = [f"# CTW Rung 1 tables (generated by scripts/xl_ctw_report.py)\n\nVerdict (B4 reading): **{v}**\n",
          "## Gates\n", gate_table(G)]
    for k, m in models.items():
        md += [f"\n## {BIG[k]}\n", "### Closed-book paired accuracy, P1+P2 changed facts, both held-out templates "
               "(entity-clustered 95% CI)\n", main_table(m, T[k]),
               "\n### Differences against the best English-only baseline\n", compare_table(m, T[k]),
               "\n### Free generation, exact match (%)\n", gen_table(m, T[k]),
               "\n### FT: answers in English vs in the target language\n", ft_language_table(m),
               "\n### No-damage checks (G4 rules)\n", damage_table(m),
               "\n### Dose-response\n", dose_table(m),
               f"\n### Storage check\n\n`{json.dumps(m.edit_meta('storage'))}`\n",
               f"\nArms not available: {json.dumps(m.missing)}\n"]
    open(os.path.join(od, "tables.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    deltas = {k: m.edit_meta("delta_sha256") for k, m in models.items()}
    adapters = {k: {j: (m.meta[j].get("adapter_sha256")) for j in m.meta if m.meta[j].get("adapter_sha256")}
                for k, m in models.items()}
    json.dump({"verdict": v, "per_gate_both_models": per, "gates": G, "info_gates": info, "teacher": T,
               "arms": {k: {a: {"mean6": m.sm(a)["mean6"], "en": m.sm(a)["en"], "gen_mean6": m.sm(a).get("gen_mean6"),
                                "closed": {l: m.closed(a, l) for l in LANGS7}, "job": m.arms[a]["job"]}
                            for a in m.arms} for k, m in models.items()},
               "missing": {k: m.missing for k, m in models.items()}},
              open(os.path.join(od, "results.json"), "w", encoding="utf-8"), indent=1, default=str)
    json.dump({"edit_deltas": deltas, "adapters": adapters}, open(os.path.join(od, "delta_sha256.json"), "w"), indent=1)
    figs = [] if a.no_fig else figures(models, T, r0s, os.path.join(a.out, "figures", "ctw"))
    # the full report: hand-written verdict/branch/incident sections (reports/ctw/*.md) around the generated tables
    parts = [open(os.path.join(od, f), encoding="utf-8").read() for f in ("narrative_head.md", "rung0_section.md")
             if os.path.isfile(os.path.join(od, f))]
    parts.append("\n".join(md[1:]).replace("## Gates", "## Rung 1 gate table (B4 reading: RD-K4 in CTW's place)", 1))
    parts.append("## Figures\n\n" + "\n".join(f"- reports/figures/ctw/{os.path.basename(p)}" for p in sorted(figs)) +
                 "\n- F5 (scale curve) and F7 (double dissociation): Rung 2 only, not run (NO-GO).\n")
    if os.path.isfile(os.path.join(od, "narrative_tail.md")):
        parts.append(open(os.path.join(od, "narrative_tail.md"), encoding="utf-8").read())
    open(os.path.join(a.out, "PHASE1_CTW_REPORT.md"), "w", encoding="utf-8").write("\n\n".join(parts) + "\n")
    print("verdict:", v, per, "| figures:", len(figs))


if __name__ == "__main__":
    main()
