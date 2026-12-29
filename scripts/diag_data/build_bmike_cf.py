"""Build data_diag/bmike_cf.json: 300 English-source CounterFact edits from BMIKE-53.

Usage (reads downloaded third-party files, so run isolated):
  py -3.12 -I -X utf8 scripts/diag_data/build_bmike_cf.py <bmike_raw_dir> <counterfact.json> <out.json>

<bmike_raw_dir> holds counterfact_test_{en,de,ru,hi,fr,zh,es}.json from
github.com/ercong21/MultiKnow data/BMIKE53/CounterFact/ (commit pinned below).
<counterfact.json> is the original ROME CounterFact (rome.baulab.info/data/dsets/counterfact.json),
used only for relation_id and the English cloze edit prompt, joined on case_id.
"""
import hashlib
import json
import os
import sys

LANGS = ["de", "ru", "hi", "fr", "zh", "es"]
N = 300
BMIKE_COMMIT = "32911d211bb4020cce46d6f593d6dbfcf1348670"
BMIKE_URL = ("https://raw.githubusercontent.com/ercong21/MultiKnow/main/"
             "data/BMIKE53/CounterFact/counterfact_test_{lang}.json")
CF_URL = "https://rome.baulab.info/data/dsets/counterfact.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def fill(s, subj):
    return s.replace("{}", subj) if "{}" in s else s


def main(raw_dir, cf_path, out_path):
    files = {l: os.path.join(raw_dir, f"counterfact_test_{l}.json") for l in ["en"] + LANGS}
    data = {l: load(p) for l, p in files.items()}
    en = data["en"]
    order = [r["en"]["case_id"] for r in en]
    assert len(order) == len(set(order)), "duplicate case_id in en file"

    # per-language lookup by case_id; check the embedded English block matches the en file
    by_lang = {}
    for l in LANGS:
        m = {}
        for r in data[l]:
            cid = r["en"]["case_id"]
            if l in r:
                assert r[l]["case_id"] == cid, (l, cid)
                m[cid] = r[l]
        by_lang[l] = m
    en_by_id = {r["en"]["case_id"]: r["en"] for r in en}

    cf = {r["case_id"]: r for r in load(cf_path)}

    def usable(rec):
        return bool(rec) and bool((rec.get("src") or "").strip()) and bool((rec.get("alt") or "").strip())

    # rank: number of target languages with a usable reliability query + new target (desc), then original order
    ranked = []
    for pos, cid in enumerate(order):
        cov = [l for l in LANGS if usable(by_lang[l].get(cid))]
        ranked.append((-len(cov), pos, cid, cov))
    ranked.sort()
    chosen = ranked[:N]

    edits = []
    for _, pos, cid, cov in chosen:
        e = en_by_id[cid]
        c = cf[cid]
        rr = c["requested_rewrite"]
        assert rr["subject"] == e["subject"] and rr["target_new"]["str"] == e["alt"] \
            and rr["target_true"]["str"] == e["old"], f"CounterFact join mismatch for case {cid}"
        item = {
            "id": cid,
            "subject": e["subject"],
            "relation": rr["relation_id"],
            "edit_en": rr["prompt"].format(rr["subject"]) + " " + rr["target_new"]["str"],
            "en": {"query": [fill(e["src"], e["subject"])], "new": e["alt"], "old": e["old"]},
        }
        if e["alt"].strip() == e["old"].strip():
            item["en"]["same_target"] = True
        for l in cov:
            t = by_lang[l][cid]
            d = {"subject": t["subject"], "query": [fill(t["src"], t["subject"])],
                 "new": t["alt"], "old": t["old"]}
            for k_src, k_dst in (("alt_aliases", "new_aliases"), ("new_aliases", "new_aliases"),
                                 ("old_aliases", "old_aliases")):
                if k_src in t:
                    d[k_dst] = list(t[k_src])
            if t["alt"].strip() == t["old"].strip():
                d["same_target"] = True
            item[l] = d
        edits.append(item)

    out = {
        "source": {
            "dataset": "BMIKE-53 (Nie et al., ACL 2025), CounterFact part, test split",
            "repo": "https://github.com/ercong21/MultiKnow",
            "commit": BMIKE_COMMIT,
            "files": {l: {"url": BMIKE_URL.format(lang=l), "sha256": sha256(p)} for l, p in files.items()},
            "relation_and_edit_prompt_from": {"dataset": "CounterFact (Meng et al., ROME, NeurIPS 2022)",
                                              "url": CF_URL, "sha256": sha256(cf_path),
                                              "join": "case_id; subject, target_new, target_true verified equal for every selected edit"},
        },
        "licence": "BMIKE-53: MIT (README 'This project is licensed under the MIT License' + badge; HF card nielklug/bmike license: mit). "
                   "CounterFact/ROME repo: MIT License, Copyright (c) 2022 Kevin Meng. See data_diag/BMIKE_LICENSE.md.",
        "selection_rule": (
            "From BMIKE-53 CounterFact test (1031 edits, English source block 'en'), rank edits by the number of "
            "languages in [de, ru, hi, fr, zh, es] whose record has a non-empty reliability query ('src') and new target "
            "('alt'), descending; ties broken by position in counterfact_test_en.json; take the first 300. "
            "All 1031 edits cover all six languages, so this is the first 300 edits in file order."),
        "fields": {
            "query": "reliability (efficacy) query only = BMIKE 'src' of that language, verbatim (no '{}' placeholders occur in this data)",
            "new": "BMIKE 'alt' (counterfactual new target) of that language",
            "old": "BMIKE 'old' (true target) of that language",
            "subject": "BMIKE 'subject' of that language (extra field, as given by the data)",
            "edit_en": "CounterFact requested_rewrite.prompt with subject filled in + ' ' + target_new.str",
            "relation": "CounterFact requested_rewrite.relation_id (BMIKE-53 itself carries no relation id)",
            "aliases": "BMIKE-53 CounterFact has no alias fields, so new_aliases/old_aliases are omitted",
            "same_target": "present and true only where new and old are identical strings (none in this selection)",
        },
        "n": len(edits),
        "edits": edits,
    }
    assert out["n"] == N
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")

    # summary
    print(f"wrote {out_path}  n={len(edits)}  ({os.path.getsize(out_path)} bytes)")
    print("coverage of all 6 languages in the full set:",
          sum(1 for r in ranked if -r[0] == len(LANGS)), "/", len(ranked))
    for l in ["en"] + LANGS:
        n_l = sum(1 for x in edits if l in x)
        same = sum(1 for x in edits if l in x and x[l].get("same_target"))
        subj_in_q = sum(1 for x in edits if l in x and x[l].get("subject", x["subject"]) in x[l]["query"][0])
        print(f"  {l}: edits {n_l}  queries {sum(len(x[l]['query']) for x in edits if l in x)}  "
              f"same_target {same}  subject-string-in-query {subj_in_q}")
    rels = {}
    for x in edits:
        rels[x["relation"]] = rels.get(x["relation"], 0) + 1
    print("relations:", len(rels), sorted(rels.items(), key=lambda kv: -kv[1])[:10])
    for x in edits[:3]:
        print("---- id", x["id"], x["relation"])
        print("  edit_en:", x["edit_en"])
        for l in ["en", "de", "zh"]:
            d = x[l]
            print(f"  {l}: q={d['query']} new={d['new']!r} old={d['old']!r}"
                  + (f" subj={d['subject']!r}" if "subject" in d else ""))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
