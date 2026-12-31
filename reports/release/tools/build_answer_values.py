"""Build labels/answer_values.tsv (QID and canonical label per answer value and language) from this release folder
only, with the label merge rule of xl.study.assets.load_assets. Usage: python tools/build_answer_values.py"""
import json, os, sys

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "labels")
load = lambda f: json.load(open(os.path.join(R, f), encoding="utf-8"))
pools, labels, b6, st = load("pools.json"), load("labels.json"), load("labels_b6.json"), load("labels_study.json")
B6_FILL = ("es", "fr", "zh", "ja", "ar", "ko")      # xl.study.assets.PHASE1_B6_FILL
NEW = ("tr", "ur", "as", "zh-Hant")                 # xl.study.langs.NEW
LANGS = ["en", "de", "fr", "es", "ru", "hi", "zh", "zh-Hant", "tr", "ur", "as"]

# phase1_labels: labels.json, an empty es/fr/zh/ja/ar/ko list filled from labels_b6.json
for pool, vals in labels.items():
    for en, by in vals.items():
        for l in B6_FILL:
            if not by.get(l) and b6.get(pool, {}).get(en, {}).get(l):
                by[l] = list(b6[pool][en][l])
for pool, vals in st["labels"].items():
    for en, by in vals.items():
        labels[pool][en].update({l: v for l, v in by.items() if l in NEW})

rows = [["pool", "relation", "value_en", "qid"] + [f"label_{l}" for l in LANGS] + ["n_aliases_total", "zh-Hant_source"]]
REL = {"countries": "hq_country", "cities": "founding_city", "years": "founding_year", "sports": "sport",
       "colors": "logo_color", "animals": "mascot"}
for pool, items in pools.items():
    for it in items:
        en, qid = (it[0], it[1]) if isinstance(it, list) else (str(it), "")
        by = labels.get(pool, {}).get(en, {})
        canon = [(by.get(l) or [""])[0] for l in LANGS]
        src = st.get("sources", {}).get(pool, {}).get(en, {}).get("zh-Hant", "")
        rows.append([pool, REL[pool], en, qid or ""] + canon + [str(sum(len(v) for v in by.values())), src])
out = os.path.join(R, "answer_values.tsv")
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for r in rows:
        f.write("\t".join(c.replace("\t", " ") for c in r) + "\n")
print("rows", len(rows) - 1, {p: len(v) for p, v in pools.items()})
print("empty canonical cells per lang:", {l: sum(1 for r in rows[1:] if not r[4 + i]) for i, l in enumerate(LANGS)})
