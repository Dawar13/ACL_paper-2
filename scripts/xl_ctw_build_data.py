"""Build the CTW data package data_ctw/ (CPU only, deterministic, no model).

  python scripts/xl_ctw_build_data.py --mlama <mlama.zip> --flores <flores200.tar.gz> [--out data_ctw]

1. dev_facts.jsonl: 100 new entities from the Phase 1 generator (seed 300101), rows via xl.data.make_split, checked like
   xl.data.check_splits; names disjoint from every pool label and every entity in data/facts_v2.jsonl.
2. mlama_candidates.jsonl / mlama_pools.json: parallel mLAMA 1.1 facts in en,de,ru,hi,fr,zh,es (rules in MANIFEST.json).
   Relaxed variants (suffix _cue, _anytail) are written next to it; they are NOT the specified rule (see MANIFEST).
3. flores_devtest200.json / flores_dev.json: FLORES-200 sentences.
4. LICENSES.md and MANIFEST.json (sha256 of every output and of both input archives, seeds, rules, counts).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import tarfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from wo.data.make_facts import POOLS, RELATIONS, make_names   # noqa: E402
from xl import config as C                                     # noqa: E402
from xl import ctw_data as D                                   # noqa: E402
from xl.data import check_splits, make_split                   # noqa: E402

VARIANTS = {
    # name -> rule parameters. "" is the rule as specified by the owner instruction.
    "": {"tail_free_langs": [], "need_cue": False,
         "doc": "relations whose template in ALL 7 languages has [X] before [Y] and nothing but whitespace/punctuation "
                "after [Y]"},
    "cue": {"tail_free_langs": list(D.LANGS7), "need_cue": True,
            "doc": "NOT the specified rule (proposal, owner decision needed): [X] before [Y] in all 7 languages, any "
                   "text after [Y], and in every language the prompt (template before [Y]) has a letter outside [X], "
                   "i.e. a relation cue; label-only scoring as specified (the tail is stored but not scored)"},
    "anytail": {"tail_free_langs": list(D.LANGS7), "need_cue": False,
                "doc": "NOT the specified rule (proposal, owner decision needed): [X] before [Y] in all 7 languages, "
                       "any text after [Y]. langs[l].tail holds that text; where the prompt carries no relation cue "
                       "(most hi templates are '[X] [Y] ...', e.g. '[X] [Y] में स्थित है।') only label+tail scoring "
                       "(mlama_items(..., with_tail=True)) is informative"},
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


WRITTEN: List[str] = []                       # files this builder wrote (only these go into MANIFEST "outputs")


def write_text(path: str, s: str) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)
    WRITTEN.append(os.path.basename(path))


def write_jsonl(path: str, rows: List[dict]) -> None:
    write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def write_json(path: str, obj) -> None:
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=1) + "\n")


# ---------------------------------------------------------------- 1. dev entities
def existing_entities(data_dir: str) -> Dict[str, set]:
    by_split = defaultdict(set)
    with open(os.path.join(data_dir, "facts_v2.jsonl"), encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            by_split[r["split"]].add(r["entity"])
    return by_split


def build_dev(data_dir: str) -> Tuple[List[dict], Dict]:
    rng = random.Random(f"{D.DEV_SEED}:names")
    old = existing_entities(data_dir)
    pool_labels = {lbl for pool in POOLS.values() for lbl, _ in pool}
    forbidden = pool_labels | set().union(*old.values())
    names = make_names(D.DEV_N, rng, forbidden)
    rows, info = make_split(names, D.DEV_SPLIT, D.DEV_SEED)
    check_dev(rows, old, pool_labels)
    assert info["derangement_fallbacks"] == 0, info
    return rows, {"n_forbidden": len(forbidden), "n_existing_entities": len(set().union(*old.values())), **info}


def check_dev(rows: List[dict], old: Dict[str, set], pool_labels: set) -> None:
    """check_splits on DEV alone and on DEV + every existing split (entity disjointness), plus name rules."""
    assert {r["split"] for r in rows} == {D.DEV_SPLIT}
    check_splits(rows, exempt=())
    names = sorted({r["entity"] for r in rows})
    assert len(names) == D.DEV_N and len(rows) == D.DEV_N * C.RELS_PER_ENTITY
    low = {n.lower() for n in names}
    assert len(low) == D.DEV_N
    assert not low & {x.lower() for s in old.values() for x in s}, "DEV name collides with an existing entity"
    assert not low & {x.lower() for x in pool_labels}, "DEV name collides with a pool label"
    assert D.DEV_SPLIT not in old
    fake = [{"split": s, "entity": e} for s, es in old.items() for e in es]
    ents = defaultdict(set)
    for r in fake + rows:
        ents[r["split"]].add(r["entity"])
    ks = sorted(ents)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            assert not ents[ks[i]] & ents[ks[j]], (ks[i], ks[j])


def template_report(rows: List[dict], assets, langs=D.LANGS7) -> Dict:
    """Every train and held-out question template of every language formats with every DEV name."""
    names = sorted({r["entity"] for r in rows})
    out = {}
    for l in langs:
        n = 0
        for rel in RELATIONS:
            tr, ho = assets.question_sets(l, rel)
            for q in tr + ho:
                assert q.count("{E}") == 1, (l, rel, q)
                for e in names:
                    s = q.format(E=e)
                    assert s.count(e) == 1 and "{" not in s and "}" not in s, (l, rel, q, e)
                    n += 1
        out[l] = {"templates": sum(len(sum(assets.question_sets(l, r), [])) for r in RELATIONS), "formatted": n}
    return out


# ---------------------------------------------------------------- 2. mLAMA
def _punct_ws(s: str) -> bool:
    return all(c.isspace() or unicodedata.category(c).startswith("P") for c in s)


def _qnum(uri: str) -> Tuple[int, str]:
    m = re.fullmatch(r"Q(\d+)", uri)
    return (int(m.group(1)), uri) if m else (1 << 62, uri)


def read_mlama(zip_path: str, langs=D.LANGS7):
    z = zipfile.ZipFile(zip_path)
    tpl, data = {}, defaultdict(dict)
    names = z.namelist()
    for l in langs:
        rows = [json.loads(x) for x in z.read(f"mlama1.1/{l}/templates.jsonl").decode("utf-8").splitlines() if x.strip()]
        c = Counter(r["relation"] for r in rows)
        assert max(c.values()) == 1, f"duplicate templates in {l}"
        tpl[l] = {r["relation"]: r["template"] for r in rows}
    rels = set.intersection(*[{n.split("/")[-1][:-len(".jsonl")] for n in names
                               if n.startswith(f"mlama1.1/{l}/") and n.endswith(".jsonl")
                               and not n.endswith("/templates.jsonl")} for l in langs])
    for rel in sorted(rels):
        for l in langs:
            data[rel][l] = [json.loads(x) for x in z.read(f"mlama1.1/{l}/{rel}.jsonl").decode("utf-8").splitlines()
                            if x.strip()]
    return tpl, data


def template_ok(t: str, lang: str, rule: Dict) -> Tuple[bool, str]:
    if t.count("[X]") != 1 or t.count("[Y]") != 1:
        return False, "placeholder count"
    x, y = t.index("[X]"), t.index("[Y]")
    if x > y:
        return False, "[Y] before [X]"
    if lang not in rule["tail_free_langs"] and not _punct_ws(t[y + 3:]):
        return False, f"tail {t[y + 3:]!r}"
    pre = t[:y].rstrip()
    if lang not in D.NO_SPACE_LANGS and not t[:y][-1:].isspace():      # needed by the continuation rule
        return False, "no space before [Y]"
    if lang in D.NO_SPACE_LANGS and t[:y][-1:].isspace():
        return False, "space before [Y] in a no-space language"
    if rule["need_cue"] and not any(ch.isalpha() for ch in pre.replace("[X]", "")):
        return False, "prompt is the subject only"
    return True, ""


def build_mlama(tpl: Dict, data: Dict, rule: Dict, langs=D.LANGS7):
    report = {"relations": {}}
    kept_items, pools = {}, {}
    for rel in sorted(data):
        why = {l: template_ok(tpl[l][rel], l, rule)[1] if rel in tpl[l] else "no template" for l in langs}
        why = {l: w for l, w in why.items() if w}
        rr = report["relations"].setdefault(rel, {})
        if why:
            rr.update(status="dropped: template", why=why)
            continue
        by = {l: {r["uuid"]: r for r in data[rel][l]} for l in langs}
        common = set.intersection(*[set(v) for v in by.values()])
        bad = [u for u in common if len({by[l][u]["obj_uri"] for l in langs}) > 1
               or not all(by[l][u]["sub_label"].strip() and by[l][u]["obj_label"].strip() for l in langs)]
        common -= set(bad)
        uris = sorted({by["en"][u]["obj_uri"] for u in common}, key=_qnum)
        rr.update(parallel_items=len(common), bad_items=len(bad), pool_uris=len(uris))
        if len(uris) > D.MLAMA_MAX_POOL:
            rr["status"] = f"dropped: pool {len(uris)} > {D.MLAMA_MAX_POOL}"
            continue
        # per-language label of each uri: first parallel item in that language's file order
        label, n_incons = {l: {} for l in langs}, 0
        for l in langs:
            seen = defaultdict(set)
            for r in data[rel][l]:
                if r["uuid"] in common:
                    label[l].setdefault(r["obj_uri"], r["obj_label"])
                    seen[r["obj_uri"]].add(r["obj_label"])
            n_incons += sum(len(v) > 1 for v in seen.values())
        keep_uris, used, dropped_uris = [], {l: set() for l in langs}, []
        for u in uris:                                       # dedupe: a later uri sharing a label is dropped
            keys = {l: label[l][u].strip().casefold() for l in langs}
            if any(keys[l] in used[l] for l in langs):
                dropped_uris.append(u)
                continue
            keep_uris.append(u)
            for l in langs:
                used[l].add(keys[l])
        rr.update(label_inconsistencies=n_incons, uris_dropped_shared_label=dropped_uris)
        if len(keep_uris) < 2:
            rr["status"] = f"dropped: pool of {len(keep_uris)} after dedupe"
            continue
        ks = set(keep_uris)
        items, leak = [], 0
        for u in sorted(common):
            if by["en"][u]["obj_uri"] not in ks:
                continue
            langs_d, leaked = {}, False
            for l in langs:
                t = tpl[l][rel]
                y = t.index("[Y]")
                pre = t[:y].rstrip()
                sub = by[l][u]["sub_label"]
                x = pre.index("[X]")
                prompt = pre[:x] + sub + pre[x + 3:]
                obj = label[l][by[l][u]["obj_uri"]]
                if obj.casefold() in prompt.casefold() or by[l][u]["obj_label"].casefold() in prompt.casefold():
                    leaked = True
                langs_d[l] = {"prompt": prompt, "sub": sub, "sub_start": x, "obj": obj, "tail": t[y + 3:],
                              "cue": any(ch.isalpha() for ch in pre.replace("[X]", ""))}
            if leaked:
                leak += 1
                continue
            items.append({"uuid": u, "relation": rel, "obj_uri": by["en"][u]["obj_uri"], "langs": langs_d})
        rr.update(items_obj_in_prompt=leak, items_after_filters=len(items))
        if not items:
            rr["status"] = "dropped: no items left"
            continue
        rr["status"] = "kept"
        kept_items[rel] = items
        pools[rel] = {"uris": keep_uris, **{l: [label[l][u] for u in keep_uris] for l in langs}}
    rng = random.Random(D.MLAMA_SEED)
    allc = []
    for rel in sorted(kept_items):
        its = sorted(kept_items[rel], key=lambda r: r["uuid"])
        rng.shuffle(its)
        report["relations"][rel]["items_capped"] = min(len(its), D.MLAMA_MAX_PER_REL)
        allc += its[:D.MLAMA_MAX_PER_REL]
    rng.shuffle(allc)
    cands = allc[:D.MLAMA_MAX_TOTAL]
    used_rels = sorted({c["relation"] for c in cands})
    pools = {r: pools[r] for r in used_rels}
    per_rel = Counter(c["relation"] for c in cands)
    nocue = {r: sorted({l for c in cands if c["relation"] == r for l in langs if not c["langs"][l]["cue"]})
             for r in used_rels}
    report.update(n_candidates=len(cands), n_before_total_cap=len(allc), relations_kept=used_rels,
                  n_candidates_cue_all_langs=sum(all(c["langs"][l]["cue"] for l in langs) for c in cands),
                  per_relation={r: {"items": per_rel[r], "pool": len(pools[r]["uris"]), "no_cue_langs": nocue[r],
                                    "tail_langs": sorted({l for c in cands if c["relation"] == r for l in langs
                                                          if not _punct_ws(c["langs"][l]["tail"])})}
                                for r in used_rels})
    return cands, pools, report


# ---------------------------------------------------------------- 3. FLORES
def read_flores(tar_path: str) -> Tuple[Dict, Dict]:
    want = {}
    for l, code in D.FLORES_CODES.items():
        want[f"flores200_dataset/devtest/{code}.devtest"] = ("devtest", l)
        want[f"flores200_dataset/dev/{code}.dev"] = ("dev", l)
    got = {"dev": {}, "devtest": {}}
    with tarfile.open(tar_path, "r:gz") as t:
        for m in t:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if name in want and m.isfile():
                split, l = want[name]
                txt = t.extractfile(m).read().decode("utf-8")
                lines = txt.split("\n")
                if lines and lines[-1] == "":
                    lines.pop()
                got[split][l] = [x.rstrip("\r") for x in lines]
    for split in got:
        missing = set(D.LANGS7) - set(got[split])
        assert not missing, (split, missing)
        assert len({len(v) for v in got[split].values()}) == 1, {l: len(v) for l, v in got[split].items()}
        assert all(s.strip() for v in got[split].values() for s in v), f"empty FLORES line in {split}"
    return ({l: got["devtest"][l][:200] for l in D.LANGS7}, {l: got["dev"][l] for l in D.LANGS7})


LICENSES = """# Licences of the third-party data in data_ctw/

## mLAMA 1.1 (mlama_candidates*.jsonl, mlama_pools*.json)

Derived from mLAMA (multilingual LAMA), version 1.1: subject and object labels and the cloze templates of the
languages en, de, ru, hi, fr, zh, es. Licence: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International
(CC BY-NC-SA 4.0), https://creativecommons.org/licenses/by-nc-sa/4.0/. The derived files are distributed under the same
licence. Changes: parallel items selected, prompts cut before [Y], object pools deduplicated (see MANIFEST.json).

Kassner, Nora, Philipp Dufter and Hinrich Schuetze. 2021. Multilingual LAMA: Investigating Knowledge in Multilingual
Pretrained Language Models. In Proceedings of the 16th Conference of the European Chapter of the Association for
Computational Linguistics (EACL 2021), pages 3250-3258.

## FLORES-200 (flores_devtest200.json, flores_dev.json)

Sentences of the FLORES-200 dev and devtest sets (eng_Latn, deu_Latn, rus_Cyrl, hin_Deva, fra_Latn, zho_Hans,
spa_Latn). Licence: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0),
https://creativecommons.org/licenses/by-sa/4.0/. The derived files are distributed under the same licence. Changes:
devtest cut to its first 200 sentences; files re-encoded as JSON.

NLLB Team, Marta R. Costa-jussa, James Cross, Onur Celebi, et al. 2022. No Language Left Behind: Scaling
Human-Centered Machine Translation. arXiv:2207.04672.

## dev_facts.jsonl

Invented entities and facts generated by this repository (wo/data/make_facts.py, xl/data.py); no third-party data.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlama", required=True, help="mlama1.1 zip")
    ap.add_argument("--flores", required=True, help="flores200 tar.gz")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--data-b6", default=os.path.join(ROOT, "data_b6"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data_ctw"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = {"package": "CTW data (data_ctw/)", "builder": "scripts/xl_ctw_build_data.py",
           "code_sha256": {p: sha256_file(os.path.join(ROOT, p)) for p in
                           ("scripts/xl_ctw_build_data.py", "xl/ctw_data.py", "xl/data.py", "wo/data/make_facts.py")},
           "inputs": {"mlama": {"file": os.path.basename(a.mlama), "sha256": sha256_file(a.mlama),
                                "licence": "CC BY-NC-SA 4.0"},
                      "flores": {"file": os.path.basename(a.flores), "sha256": sha256_file(a.flores),
                                 "licence": "CC BY-SA 4.0"},
                      "facts_v2": {"file": "data/facts_v2.jsonl",
                                   "sha256": sha256_file(os.path.join(a.data, "facts_v2.jsonl"))}},
           "langs": D.LANGS7}
    # 1. dev
    rows, info = build_dev(a.data)
    assets, errs = D.load_assets(a.data, a.data_b6)
    assert not errs, errs[:5]
    trep = template_report(rows, assets)
    write_jsonl(os.path.join(a.out, "dev_facts.jsonl"), rows)
    names = [r["entity"] for r in rows][::C.RELS_PER_ENTITY]
    man["dev"] = {"seed": D.DEV_SEED, "names_rng": f"random.Random('{D.DEV_SEED}:names')",
                  "assign_rng": f"random.Random('{D.DEV_SEED}:assign:{D.DEV_SPLIT}') (xl.data.make_split)",
                  "split": D.DEV_SPLIT, "n_entities": len(set(names)), "n_facts": len(rows),
                  "n_changed": sum(r["changed"] for r in rows),
                  "ids_sha256": hashlib.sha256("\n".join(sorted(r["fact_id"] for r in rows)).encode()).hexdigest(),
                  "per_relation": dict(sorted(Counter(r["relation"] for r in rows).items())),
                  "forbidden": "every pool label (as xl.data.build_splits) + every entity of data/facts_v2.jsonl",
                  "checks": "xl.data.check_splits on DEV and on DEV + all facts_v2 splits; 4 facts/entity, 2 changed, "
                            "A!=B iff changed, A/B histograms equal per relation; 0 derangement fallbacks; every "
                            "train+held-out template of the 7 languages formats with every name",
                  "templates": trep, "asset_notes": assets.notes, **info}
    # 2. mLAMA
    tpl, data = read_mlama(a.mlama)
    man["mlama"] = {"seed": D.MLAMA_SEED, "max_per_relation": D.MLAMA_MAX_PER_REL, "max_total": D.MLAMA_MAX_TOTAL,
                    "max_pool": D.MLAMA_MAX_POOL, "continuation_rule": D.CONTINUATION_RULE,
                    "gpu_selection_rule": D.GPU_SELECTION_RULE,
                    "order": "per relation (sorted names): items sorted by uuid, rng.shuffle, first 120; then all "
                             "relations concatenated, rng.shuffle (same rng), first 1500",
                    "pool": "distinct obj_uri over the parallel items, sorted by Wikidata number; label per language = "
                            "obj_label of the first parallel item with that uri in the language's file; a uri whose "
                            "label (strip+casefold) equals an earlier uri's label in any language is dropped with its "
                            "items; relations with < 2 uris left are dropped",
                    "item_filters": "uuid in all 7 languages with one obj_uri and non-empty labels; obj label "
                                    "(casefold) not inside the prompt in any language",
                    "fields": "langs[l] = {prompt, sub, sub_start (char index of sub in prompt), obj, tail (template "
                              "text after [Y]), cue (prompt has a letter outside the subject, i.e. a relation cue)}",
                    "variants": {}}
    for name, rule in VARIANTS.items():
        cands, pools, rep = build_mlama(tpl, data, rule)
        sfx = "_" + name if name else ""
        write_jsonl(os.path.join(a.out, f"mlama_candidates{sfx}.jsonl"), cands)
        write_json(os.path.join(a.out, f"mlama_pools{sfx}.json"), pools)
        man["mlama"]["variants"][name or "specified"] = {
            "files": [f"mlama_candidates{sfx}.jsonl", f"mlama_pools{sfx}.json"],
            "load": f"xl.ctw_data.load_mlama(root, variant={name!r})", "template_rule": rule["doc"],
            "tail_free_langs": rule["tail_free_langs"], "need_relation_cue": rule["need_cue"], **rep}
    # 3. FLORES
    dt, dv = read_flores(a.flores)
    write_json(os.path.join(a.out, "flores_devtest200.json"), dt)
    write_json(os.path.join(a.out, "flores_dev.json"), dv)
    man["flores"] = {"codes": D.FLORES_CODES, "devtest200": {l: len(v) for l, v in dt.items()},
                     "dev": {l: len(v) for l, v in dv.items()}}
    # 4. licences + manifest
    write_text(os.path.join(a.out, "LICENSES.md"), LICENSES)
    outs = sorted(set(WRITTEN))
    man["outputs"] = {f: {"sha256": sha256_file(os.path.join(a.out, f)), "bytes": os.path.getsize(os.path.join(a.out, f))}
                      for f in outs}
    other = sorted(set(os.listdir(a.out)) - set(outs) - {"MANIFEST.json"})
    man["not_built_here"] = {f: {"sha256": sha256_file(os.path.join(a.out, f)), "bytes": os.path.getsize(os.path.join(a.out, f))}
                             for f in other}          # files other tools put in this folder (hashed, not rebuilt)
    write_json(os.path.join(a.out, "MANIFEST.json"), man)
    tot = sum(v["bytes"] for v in man["outputs"].values())
    print(f"wrote {len(outs) + 1} files to {a.out} ({tot / 1e6:.2f} MB + manifest)")
    for name, v in man["mlama"]["variants"].items():
        print(f"mLAMA [{name}]: {v['n_candidates']} candidates, relations {v['per_relation']}")
    print("dev:", man["dev"]["n_entities"], "entities,", man["dev"]["n_facts"], "facts; FLORES:", man["flores"]["devtest200"]["en"],
          "devtest /", man["flores"]["dev"]["en"], "dev per language")


if __name__ == "__main__":
    main()
