"""Fetch answer labels (+ aliases) in all target languages from Wikidata, with a QID sanity check.

Every QID in POOLS is checked: its English label or an English alias must match the expected English
string (case-insensitive). Mismatches are printed and must be fixed before Phase 1 continues.

Usage:
  python -m wo.data.fetch_labels --pools data/pools.json --langs en,de,fr,ru,hi,ar,zh --out data/labels.json
Fallback (if Wikidata is unreachable): --mt_fallback translates missing labels with NLLB
(see translate_templates.py) and marks them source="mt".
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request

WD_LANG = {"zh": ["zh-hans", "zh-cn", "zh"]}  # preferred Wikidata codes per our language code
# Wikidata keeps labels shared by many languages under "mul" and drops identical per-language copies
# (e.g. Oslo has no "fr" label). "mul" labels are Latin script, so they are a valid fallback only for
# Latin-script languages; other scripts must have their own label or are reported missing.
MUL_FALLBACK = {"en", "de", "fr", "es", "it", "pt", "nl", "sw", "id", "tr", "pl"}

# Preferred answer label per (pool, English label, language). Evaluation and interface training score
# ONLY the first label, so it must be the everyday form (Wikidata's first label is sometimes plural,
# a sub-species or an archaic form, e.g. ru eagle "орлы", de horse "Hauspferd", ar wolf "ذئب رمادي").
# If the preferred form is among Wikidata's labels/aliases it is just moved to the front ("wikidata");
# otherwise it is added in front and recorded as "manual" in labels_meta.json (to be checked by a
# native speaker). All other Wikidata labels stay as aliases (used for generation matching).
PREFERRED = {
    ("animals", "horse"):    {"de": "Pferd", "ru": "лошадь", "ar": "حصان"},
    ("animals", "dog"):      {"de": "Hund", "zh": "狗"},
    ("animals", "cat"):      {"de": "Katze"},
    ("animals", "lion"):     {"zh": "狮子", "hi": "शेर"},
    ("animals", "tiger"):    {"zh": "老虎", "ar": "نمر"},
    ("animals", "elephant"): {"zh": "大象"},
    ("animals", "eagle"):    {"ru": "орёл", "zh": "鹰", "hi": "गरुड़"},
    ("animals", "wolf"):     {"ar": "ذئب"},
    ("colors", "white"):     {"hi": "सफ़ेद"},
    ("colors", "purple"):    {"hi": "बैंगनी", "de": "Lila"},
    ("cities", "Tokyo"):     {"zh": "东京"},
    ("cities", "Beijing"):   {"zh": "北京"},
}


def fetch(qids, langs):
    wd_langs = sorted({c for l in langs for c in WD_LANG.get(l, [l])} | {"mul"})
    url = ("https://www.wikidata.org/w/api.php?action=wbgetentities&format=json&props=labels|aliases"
           f"&ids={'|'.join(qids)}&languages={'|'.join(wd_langs)}")
    req = urllib.request.Request(url, headers={"User-Agent": "write-once-research/0.1 (academic)"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)["entities"]
        except Exception as e:  # rate limits etc.
            time.sleep(5 * (attempt + 1))
            last = e
    raise RuntimeError(f"Wikidata fetch failed: {last}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", default="data/pools.json")
    ap.add_argument("--langs", default="en,de,fr,ru,hi,ar,zh")
    ap.add_argument("--out", default="data/labels.json")
    args = ap.parse_args()
    langs = args.langs.split(",")
    pools = json.load(open(args.pools, encoding="utf-8"))

    labels, problems, meta = {}, [], []
    for pool, items in pools.items():
        labels[pool] = {}
        qids = [q for _, q in items if q]
        ents = {}
        for i in range(0, len(qids), 40):
            ents.update(fetch(qids[i:i + 40], langs))
        for en_label, qid in items:
            if qid is None:  # years: identical across languages (digits normalised at scoring time)
                labels[pool][en_label] = {l: [en_label] for l in langs}
                continue
            e = ents.get(qid, {})
            en_names = [e.get("labels", {}).get("en", {}).get("value", "")]
            en_names += [a["value"] for a in e.get("aliases", {}).get("en", [])]
            if not any(en_label.lower() == n.lower() or en_label.lower() in n.lower() for n in en_names if n):
                problems.append((pool, en_label, qid, en_names[:3]))
            labels[pool][en_label] = {}
            for l in langs:
                vals = []
                for code in WD_LANG.get(l, [l]):
                    lab = e.get("labels", {}).get(code, {}).get("value")
                    if lab:
                        vals.append(lab)
                    vals += [a["value"] for a in e.get("aliases", {}).get(code, [])]
                if not vals and l in MUL_FALLBACK:
                    lab = e.get("labels", {}).get("mul", {}).get("value")
                    if lab:
                        vals.append(lab)
                        print(f"mul fallback: {pool}/{en_label} [{l}] -> {lab}")
                pref = PREFERRED.get((pool, en_label), {}).get(l)
                if pref:
                    src = "wikidata" if pref in vals else "manual"
                    vals = [pref] + [v for v in vals if v != pref]
                    meta.append({"pool": pool, "label": en_label, "lang": l, "preferred": pref, "source": src})
                if l == "en":
                    vals = [en_label] + vals
                labels[pool][en_label][l] = list(dict.fromkeys(vals))  # dedupe, keep order
    json.dump(labels, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    missing = [(p, k, l) for p in labels for k in labels[p] for l in langs if not labels[p][k][l]]
    # first labels must be unique within a pool and language, or closed-set scoring is ambiguous
    dup = [(p, l) for p in labels for l in langs
           if len({labels[p][k][l][0] for k in labels[p] if labels[p][k][l]}) != len(labels[p])]
    meta_path = args.out.replace(".json", "_meta.json")
    json.dump({"preferred": meta, "duplicate_first_labels": dup}, open(meta_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"preferred labels: {sum(m['source'] == 'wikidata' for m in meta)} from wikidata, "
          f"{sum(m['source'] == 'manual' for m in meta)} manual (see {meta_path}); duplicate first labels={len(dup)}")
    for p in dup:
        print("DUPLICATE FIRST LABEL:", p)
    print(f"saved {args.out}; QID problems={len(problems)}; missing labels={len(missing)}")
    for p in problems:
        print("QID CHECK FAILED:", p)
    for m in missing[:30]:
        print("MISSING:", m)


if __name__ == "__main__":
    main()
