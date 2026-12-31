"""Build templates/chrf_by_item.tsv: one row per final template / instruction / relation name / frame string of every
study language, with the back-translation chrF of the kept translation and where it came from.
Reads only files in this release folder. Usage: python tools/build_chrf_table.py   (from reports/release/)"""
import csv
import json
import os
import sys

T = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "templates")
RELS = ["hq_country", "founding_city", "founding_year", "sport", "logo_color", "mascot"]


def load(name):
    with open(os.path.join(T, name), encoding="utf-8") as f:
        return json.load(f)


rows = []
unmatched = []


def add(lang, kind, relation, slot, idx, text, chrf, threshold, source, note=""):
    rows.append({"lang": lang, "kind": kind, "relation": relation, "slot": slot, "index": idx, "text": text,
                 "chrf": "" if chrf is None else chrf, "threshold": threshold, "source": source, "note": note})


def items(tpl):
    """(kind, relation, slot, index, text) of a templates file."""
    yield ("instruction", "", "_instruction", 0, tpl["_instruction"])
    for r in RELS:
        if "relation_name" in tpl[r]:
            yield ("relation_name", r, "relation_name", 0, tpl[r]["relation_name"])
        for s in ("questions", "questions_heldout"):
            for i, q in enumerate(tpl[r].get(s, [])):
                yield ("template", r, s, i, q)


# ---- Phase 1 languages (NLLB-200-distilled-600M rev f8d333a0, chrF >= 45, then manual fixes)
P1_SRC = "NLLB-200-distilled-600M (rev f8d333a098d1), Phase 1"
g0b = load("templates_ru_gear0b_checks.json")["new"]
for lang, tfile, rfile in [("de", "templates_de.json", "templates_de_report.json"),
                           ("fr", "templates_fr.json", "templates_fr_report.json"),
                           ("ru", "templates_ru.json", "templates_ru_report.json"),
                           ("hi", "templates_hi.json", "templates_hi_report.json"),
                           ("zh", "templates_zh.json", "templates_zh_report.json"),
                           ("es", "templates_es.json", "templates_es_report.json")]:
    tpl, rep = load(tfile), load(rfile)
    src = P1_SRC if lang != "es" else "NLLB-200-distilled-600M (rev f8d333a098d1), B6 dossier"
    nllb = {}      # final text ({E} form) -> chrF of that NLLB output
    manual = {}    # manual text -> NLLB text it replaced
    for x in rep:
        if x.get("source") == "manual":
            manual[x["manual"]] = x["nllb"]
        elif "tgt" in x:
            t = x["tgt"].replace(x["placeholder"], "{E}") if x.get("placeholder") else x["tgt"]
            nllb.setdefault(t, x["chrf"])
    for kind, r, s, i, q in items(tpl):
        if q in nllb:
            add(lang, kind, r, s, i, q, nllb[q], 45.0, src)
        elif q in manual:
            old = manual[q]
            note = ("chrF is that of the NLLB output it replaced: " + old if nllb.get(old) is not None else
                    "no chrF: the NLLB output it replaced (" + old + ") was not scored (instruction / relation name)")
            add(lang, kind, r, s, i, q, nllb.get(old), 45.0 if kind == "template" else "",
                src + " + manual fix (wo/data/fix_templates.py)", note)
        elif lang == "ru" and s == "questions_heldout" and any(c["q"] == q for c in g0b.get(r, [])):
            c = next(c for c in g0b[r] if c["q"] == q)
            add(lang, kind, r, s, i, q, c["C2"]["chrf_same"], 45.0,
                "Gear 0b new Russian phrasing (scripts/xl_gear0b_checks.py, NLLB-600M back-translation)",
                "chrF vs the closest same-relation English template; best other relation " + str(c["C2"]["chrf_best_other"]))
        elif kind in ("instruction", "relation_name"):
            add(lang, kind, r, s, i, q, None, "", src,
                "Phase 1 translated the instruction and relation names without a chrF check "
                "(wo/data/translate_templates.py scores question templates only)")
        else:
            unmatched.append((lang, kind, r, s, i, q))
            add(lang, kind, r, s, i, q, None, 45.0, src, "no chrF record found")

# ---- study languages tr/ur/as (NLLB-200 3.3B, chrF >= 50) and zh-Hant (OpenCC s2t of zh)
rep = load("nllb_report.json")["items"]
S_SRC = "NLLB-200 3.3B (rev 1a07f7d19589), study v4"
for lang in ("tr", "ur", "as"):
    tpl = load(f"templates_{lang}.json")
    best, fail = {}, {}
    for x in rep:
        if x["lang"] != lang or x["kind"] not in ("template", "instruction", "relation_name"):
            continue
        t = x["tgt"].replace(x["E"], "{E}") if x.get("E") else x["tgt"]
        if x["pass"]:
            best.setdefault(t, x["chrf"])
        else:
            fail[t] = max(fail.get(t, -1.0), x["chrf"] if x["chrf"] is not None else -1.0)
    below = set(tpl.get("_source", {}).get("below_filter", []))
    for kind, r, s, i, q in items(tpl):
        key = "instruction" if kind == "instruction" else f"relation_name/{r}"
        if q in best:
            add(lang, kind, r, s, i, q, best[q], 50.0, S_SRC)
        elif kind != "template" and key in below:
            add(lang, kind, r, s, i, q, fail.get(q), 50.0, S_SRC + ", below filter (best candidate kept, flagged)",
                "listed in _source.below_filter of templates_" + lang + ".json")
        else:
            unmatched.append((lang, kind, r, s, i, q))
            add(lang, kind, r, s, i, q, None, 50.0, S_SRC, "no chrF record found")
zh = load("templates_zh.json")
zh_rows = {(x["kind"], x["relation"], x["slot"], x["index"]): x for x in rows if x["lang"] == "zh"}
for kind, r, s, i, q in items(load("templates_zh-Hant.json")):
    z = zh_rows.get((kind, r, s, i))
    add("zh-Hant", kind, r, s, i, q, z["chrf"] if z else None, "",
        "OpenCC s2t of the zh item (no translation)", "chrF is that of the zh source item")

# ---- frames (yes/no questions, 'Answer in English.', options header, 'Answer with the number.')
fr = load("frames.json")
for lang, d in fr.items():
    ch = d.get("_chrf", {})
    src = d.get("_source", "")
    for k in ("answer_in_english", "options_header", "answer_with_number"):
        if k in d:
            add(lang, "frame", "", k, 0, d[k], ch.get(f"frame/{k}"), 50.0 if ch else "", src)
    for r, q in d.get("yesno", {}).items():
        add(lang, "yesno", r, "yesno", 0, q, ch.get(f"yesno/{r}"), 50.0 if ch else "", src)

out = os.path.join(T, "chrf_by_item.tsv")
with open(out, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
from collections import Counter  # noqa: E402
print("rows", len(rows), Counter(r["lang"] for r in rows))
print("without chrF:", Counter((r["lang"], r["kind"], r["source"][:30]) for r in rows if r["chrf"] in ("", None)))
print("unmatched:", len(unmatched))
