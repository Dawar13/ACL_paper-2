"""Owner data request, 1 Jan 2027 (reports/DATA_REQUEST_JAN1_INSTRUCTION.md): sections 1, 2 and 6 from saved files
only, and the assembly of reports/DATA_FOR_METHOD_JAN1.md with the section 3-4 and 5/7 fragments written by
scripts/study_data_jan1_s34.py and scripts/study_data_jan1_s57.py. Laptop only; read-only on xl_out.

  OMP_NUM_THREADS=2 python scripts/study_data_jan1.py --s34 <frag> --s57 <frag> --s8 <frag> --out reports/DATA_FOR_METHOD_JAN1.md
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import re
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import study_results as SR                      # noqa: E402  shared loaders (files, load)
from xl.study import metrics as M               # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "xl_out", "study")
LANGS = ["en", "de", "fr", "es", "tr", "ru", "hi", "ur", "zh", "zh-Hant", "as"]
HEAD = ["EN", "DE", "FR", "ES", "TR", "RU", "HI", "UR", "ZH", "ZH-Hant", "AS"]
MODELS = {"q7": "Qwen-7B", "l8": "Llama-8B"}


def jload(p):
    return json.load(open(p, encoding="utf-8"))


def pct(x, d=0) -> str:
    return "–" if x is None or x != x else f"{100 * x:.{d}f}"


def ci(c: Optional[dict], key="acc", lo="lo", hi="hi") -> str:
    if not c or c.get(key) is None or c.get(key) != c.get(key):
        return "–"
    if c.get(lo) is None:
        return pct(c[key])
    return f"{pct(c[key])} ({pct(c[lo])}–{pct(c[hi])})"


def table(head: List[str], rows: List[List[str]]) -> List[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return out + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]


def span(v: List[float]) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "–"
    return f"{min(v):.1f}–{max(v):.1f}" if max(v) - min(v) >= 0.05 else f"{v[0]:.1f}"


# ------------------------------------------------------------------------------------------- section 1
def costs() -> Dict:
    """Measured minutes per step from every VM's study.json (done steps only)."""
    agg = collections.defaultdict(list)
    train = collections.defaultdict(list)
    for p in sorted(glob.glob(os.path.join(ROOT, "*", "x", "runs", "study", "*", "study.json"))):
        d = jload(p)
        for k, v in d.get("steps", {}).items():
            if v.get("status") == "done" and v.get("minutes") is not None:
                agg[k].append(v["minutes"])
        for k, r in d.get("results", {}).items():
            if isinstance(r, dict) and "train_minutes" in r:
                train[k].append((r["train_minutes"], r.get("minutes")))
    return {"steps": agg, "train": train}


def section1(res: dict) -> List[str]:
    out = ["## 1. Inventory", ""]
    files = sorted(glob.glob(os.path.join(ROOT, "*", "x", "runs", "study", "*", "pred", "*.jsonl.gz")))
    groups = collections.defaultdict(set)
    for p in files:
        vm = p.replace("\\", "/").split("/")[-3]
        n = os.path.basename(p)[:-9]
        m = n.split("_")[0]
        g = re.sub(r"^(q7|l8|q15|q14|mistral)_", "", n)
        kind = g.split("_")[0]
        groups[kind].add(f"{m}@{vm}")
    out += [f"**1.1 Saved per-item files** ({len(files)} files, "
            f"{sum(os.path.getsize(p) for p in files) / 1e6:.0f} MB; `xl_out/study/<vm>/x/runs/study/<vm>/pred/"
            "<model>_<kind>_<arm>[_<state>].jsonl.gz`). `bat` = F1/F3/F4 in all 11 languages per state (Core states "
            "also F2 in the 7 main languages, F5–F9, F10); Part D retrains (vq-a/vl-a) ran EN + D2 languages only (EN "
            "DE RU HI ZH AS UR). Arms × models as in section 2. Kinds (model@folder): "
            + "; ".join(f"**{k}** {', '.join(sorted(v))}" for k, v in sorted(groups.items())) + ".", ""]
    ad = sorted(glob.glob(os.path.join(ROOT, "v*-a", "adapter_*.tar")))
    out += ["**1.2 Adapters on the laptop** (LoRA r16, all blocks; tar of the PEFT folder; sha256 in each folder's "
            "SHA256SUMS): " + "; ".join(f"`{os.path.basename(p)[8:-4]}` {os.path.getsize(p) / 1e6:.0f} MB" for p in ad)
            + f". Total {sum(os.path.getsize(p) for p in ad) / 1e9:.2f} GB. No T3, T7+HI or T10-all adapters were "
              "kept (v5 kept T1/T7 only)."]
    out[-1] = out[-1] + " "
    g5 = jload(os.path.join(ROOT, "geo", "x", "runs", "study", "geo", "G_q7", "G", "g5_items.json"))
    cov = collections.Counter(x["lang"] for x in (g5 if isinstance(g5, list) else g5["items"]))
    out[-1] += ("**1.3 G5c translatability and G5a tokens per label**: present for both models "
            "(`geo/x/runs/study/geo/G_<m>/G/g5_items.json`), per pool value × language: "
            + ", ".join(f"{k.upper()} {v}" for k, v in sorted(cov.items()))
            + " values (AS: 15 pool values have no Assamese label). EN is the source. Per item: label, n_tok, n_tok_en, "
              "Jaccard, the parent's translation, translatable."); out += [""]
    out += ["**1.4 Recipes** (xl/study/train.py ARMS; LoRA r16 α32, dropout 0, q/k/v/o/gate/up/down, AdamW, batch 32, "
            "clip 1, warm-up over 8 planned epochs; P1 = 200 facts per world, 6 training phrasings per fact)", ""]
    out += table(["arm", "data", "steps", "lr", "loss / targets"], [
        ["T1", "EN questions, 6 phrasings per fact (1,200 examples)", "150 (4 epochs)", "2e-4",
         "answer-only CE on the English label"],
        ["RD-K4 (T7)", "parent self-translations of the 6 EN phrasings into EN RU DE JA (held-out templates "
                       "excluded): 1 example per fact × language × phrasing (≤ 24 per fact)", "300", "2e-4",
         "full-vocab KL(teacher‖student) at the answer positions + 0.1·KL_keep. Teacher = frozen parent, prompt = EN "
         "fact line + question + 'Answer in {language}.', greedy ≤ 16 tokens"],
        ["T7+HI", "RD with K = 5: EN RU DE JA HI", "300", "2e-4", "as RD"],
        ["T10", "translate-train: EN + DE + RU questions (NLLB) with Wikidata labels", "300", "1e-4, FP32 (Qwen)",
         "answer-only CE"],
        ["T10-all", "T10 into DE TR RU HI ZH AS (study assets)", "584 (T10's epochs)", "1e-4, FP32",
         "answer-only CE"],
        ["T3 / T14", "T1 with Russian questions and labels / T1 + 10 paraphrases per fact", "150", "2e-4",
         "answer-only CE (RU label / EN label)"],
    ]) + [""]
    c = costs()
    st, tr = c["steps"], c["train"]
    rows = []
    for arm in ("T1", "T7", "T7HI", "T10-all", "T3"):
        rows.append([arm] + [f"{span([x[0] for x in tr.get(f'{m}:{arm}:P1A', [])])} / "
                             f"{span([x[1] for x in tr.get(f'{m}:{arm}:P1A', [])])}" for m in MODELS])
    rows.append(["Core battery per state: 11 langs (+F2 on Core) / EN + D2 langs only"] + [
        f"{max(x[1] - x[0] for x in tr[f'{m}:T1:P1A']):.1f} / {min(x[1] - x[0] for x in tr[f'{m}:T1:P1A']):.1f}"
        for m in MODELS])
    rows.append(["D2, one arm (4 tests, 6 langs, 200 facts)"] + [
        span([x for a in ("T1", "T7", "teacher", "parent") for x in st.get(f"{m}:D2:{a}", [])]) for m in MODELS])
    rows.append(["G1-style deactivation (M7abl: T1 EN-off + T3 RU-off, 3 random sets each)"] + [
        span(st.get(f"{m}:M7abl", [])) + " (≈ 1 per condition)" for m in MODELS])
    rows.append(["VM: create → controller start / first model load (G-in) / copy + delete (no adapters, 4 adapters)",
                 "5–7 / 2.3–2.4 / ≈ 2, ≈ 8", "5–7 / 2.3–2.4 / ≈ 2, ≈ 8"])
    out += ["**1.5 Measured costs** (billed minutes on 1×H200, from each VM's study.json; arm rows = training only / "
            "training + Core battery)", ""]
    out += table(["item", "Qwen-7B", "Llama-8B"], rows) + [""]
    return out


# ------------------------------------------------------------------------------------------- section 2
ROWS2 = [("parent (native)", "native", ["F1·F3"]), ("teacher", "teacher", ["F1·F4", "F3"]),
         ("T1", "T1", ["F1·F4", "F2", "F3"]), ("T3 (RU)", "T3", ["F3"]), ("T7", "T7", ["F1·F4", "F3"]),
         ("T7+HI", "T7HI", ["F1·F4", "F3"]), ("T10 (DE+RU)", "T10", ["F3"]),
         ("T10-all", "T10-all", ["F1·F4", "F3"]), ("T14", "T14", ["F3"]), ("T1 seed 2", "T1-seed2", ["F3"]),
         ("T7 seed 2", "T7-seed2", ["F3"])]


def native_cells(m: str) -> Dict:
    """Parent on native (mLAMA) facts, single world: F3 = choose among 16 candidates (fmt native), F1 = generation
    (fmt native_F1, judge v2). Entity-clustered bootstrap."""
    out = {}
    for fmt, name in (("F3", f"{m}_native_parent"), ("F1", f"{m}_native_gen_parent")):
        by = collections.defaultdict(list)
        for r in SR.load(name):
            by[r.get("q_lang")].append(r)
        for l, rr in by.items():
            b = M.boot_stats({"a": M.table(rr, "correct", False, "any")}, {"acc": lambda mm: mm["a"]})["acc"]
            out[(fmt, l)] = {"acc": b["est"], "lo": b["lo"], "hi": b["hi"], "n": b["n_entities"]}
    return out


def worlds_by_lang(cell: dict) -> Dict[str, set]:
    w = collections.defaultdict(set)
    for f in cell.get("files", []):
        for r in SR.load(f["name"]):
            if r.get("fmt") in ("F1", "F3", "F4"):
                w[r.get("q_lang")].add(r.get("world"))
    return w


def section2(res: dict) -> List[str]:
    out = ["## 2. Accuracy per language (paired %, changed facts; 95% entity-clustered CI on F3; † = world A only)",
           "", "Teacher = parent with the English fact line in the prompt. F1 write in ℓ, F2 write in English, F3 "
               "choose among ℓ labels, F4 choose among English labels. Native = mLAMA facts the parent knows (single "
               "world, 16 candidates; mLAMA has no FR/ES/UR/ZH-Hant/AS items here). Teacher F2 was not run (the teacher battery has "
               "no F2).", ""]
    for m in MODELS:
        nat = native_cells(m)
        rows, missing = [], []
        for lab, arm, fmts in ROWS2:
            for fm in fmts:
                if arm == "native":
                    rows.append([lab + " F1 · F3"] + [
                        "–" if not nat.get(("F3", l)) else
                        f"{pct((nat.get(('F1', l)) or {}).get('acc'))} · {ci(nat.get(('F3', l)))}" for l in LANGS])
                    continue
                cell = (res["cells"][m].get(arm) or {}).get("P1")
                if not cell:
                    missing.append(f"{lab} {fm} (not trained on this model: v4.2 cut list)")
                    continue
                if fm == "F1·F4":
                    f1, f4 = cell["formats"].get("F1", {}), cell["formats"].get("F4", {})
                    w = worlds_by_lang(cell) if cell.get("kind") == "paired" else {}
                    r = [lab + " F1 · F4"]
                    for l in LANGS:
                        c = f1.get(l)
                        x = f"{pct((c or {}).get('acc'))} · {pct((f4.get(l) or {}).get('acc'))}"
                        r.append(x + ("†" if c and w.get(l) and {"A", "B"} - w[l] else ""))
                    rows.append(r)
                    continue
                f = cell["formats"].get(fm)
                if f is None:
                    missing.append(f"{lab} {fm} (not run: this battery has no {fm})")
                    continue
                w = worlds_by_lang(cell) if cell.get("kind") == "paired" else {}
                r = [lab + " " + fm]
                for l in LANGS:
                    c = f.get(l)
                    s = ci(c) if fm == "F3" else pct((c or {}).get("acc"))
                    if c and w.get(l) and {"A", "B"} - w[l]:
                        s += "†"
                    r.append(s)
                rows.append(r)
        out += [f"**{MODELS[m]}**", ""] + table(["arm fmt"] + HEAD, rows) + [""]
        if missing:
            out += ["Not available: " + "; ".join(missing) + ".", ""]
    rows = []
    for arm in ("T1", "T7", "T7HI", "T10-all"):
        r = [arm]
        for l in LANGS:
            cs = []
            for m in MODELS:
                c = ((res["cells"][m].get(arm) or {}).get("P1") or {}).get("formats", {}).get("F3", {}).get(l)
                cs.append(pct((c or {}).get("tn")))
            r.append(" / ".join(cs))
        rows.append(r)
    out += ["**Teacher-normalised F3** (chance-corrected arm ÷ chance-corrected teacher, %), Qwen / Llama. Above 100 = "
            "the arm beats the teacher (T10-all trains on target-language labels; the Qwen teacher is weak in TR, HI, "
            "AS).", ""]
    out += table(["arm"] + HEAD, rows) + [""]
    return out


# ------------------------------------------------------------------------------------------- section 6
def section6(res: dict) -> List[str]:
    C = res["c2"]["models"]
    arms = [("parent", "parent"), ("teacher", "teacher"), ("FT-EN", "C2_FT-EN"), ("translate-train", "C2_TT"),
            ("MEMIT", "MEMIT"), ("AlphaEdit", "AlphaEdit")]
    l8_alias = {"C2_FT-EN": "C2_FT-EN [post-hoc R5 rerun, vl-b]", "C2_TT": "C2_translate-train"}
    L6 = ["en", "de", "fr", "es", "tr", "ru", "hi", "ur", "zh"]
    out = ["## 6. Editors (BMIKE-53 C2, 500 edits per query language)", "",
           "Cell = efficacy / generation (judge v2) / locality (ours, as run) in %, Qwen \\| Llama. ZH-Hant and AS are "
           "not in BMIKE-53. Llama FT-EN / TT = the R5 rerun (post-hoc correction). Llama MEMIT collapsed the model "
           "(generation and locality 0 everywhere, efficacy at chance).", ""]
    rows = []
    for lab, a in arms:
        r = [lab]
        for l in L6:
            cs = []
            for m in MODELS:
                c = C[m].get(l8_alias.get(a, a) if m == "l8" else a)
                x = (c or {}).get("langs", {}).get(l) or {}
                cs.append("/".join(pct((x.get(k) or {}).get("mean")) for k in ("efficacy", "gen_judge", "locality_gen"))
                          if c else "–")
            r.append(" \\| ".join(cs))
        rows.append(r)
    out += table(["arm"] + [l.upper() for l in L6], rows) + [""]
    rows = []
    for m in MODELS:
        for a in ("C2_FT-EN", "C2_translate-train"):
            p = glob.glob(os.path.join(ROOT, "*", "x", "runs", "study", "*", "pred", f"{m}_c2loc_{a}.jsonl.gz"))
            if not p:
                continue
            by = collections.defaultdict(list)
            for x in gzip.open(p[0], "rt", encoding="utf-8"):
                r = json.loads(x)
                by[r["lang"]].append(1.0 if (r.get("post_ans") or "") == (r.get("pre_ans") or "") else 0.0)
            rows.append([f"{MODELS[m]} {a[3:]}"] + [pct(sum(by[l]) / len(by[l])) if by.get(l) else "–" for l in L6])
    out += ["**Locality, corrected (R4): official BMIKE EM** (post-edit vs pre-edit teacher-forced answer, %). Official "
            "F1 needs the gated Llama-2-7b-hf tokenizer, which is not on the laptop: not available. Pre/post answers "
            "were saved only in the Part D reruns of FT-EN and translate-train; for MEMIT / AlphaEdit: not available.",
            ""]
    out += table(["model arm"] + [l.upper() for l in L6], rows) + [""]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s34", default=None)
    ap.add_argument("--s57", default=None)
    ap.add_argument("--s8", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = jload(os.path.join(ROOT, "results", "results.json"))

    def frag(p):
        if p and os.path.exists(p):
            return open(p, encoding="utf-8").read().rstrip().splitlines() + [""]
        return ["(fragment missing)", ""]

    out = ["# Data for the method, 1 Jan 2027 (answers reports/DATA_REQUEST_JAN1_INSTRUCTION.md)", "",
           "Saved files only; no GPU. Paired accuracy on P1 changed facts unless marked; entity-clustered bootstrap "
           "(2,000 draws, seed 270129). Both models side by side (Qwen-7B | Llama-8B) unless a table is per model. "
           "Source: xl_out/study/results/results.json and the per-item files in 1.1.", ""]
    s57 = frag(a.s57)
    cut = next((i for i, x in enumerate(s57) if x.startswith("## 7.")), len(s57))
    out += section1(res) + section2(res) + frag(a.s34) + s57[:cut] + section6(res) + s57[cut:] + frag(a.s8)
    out = [x for i, x in enumerate(out) if not (x == "" and i and out[i - 1].startswith("## "))]
    with open(a.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(out).rstrip() + "\n")
    print(len(out), "lines ->", a.out)


if __name__ == "__main__":
    main()
