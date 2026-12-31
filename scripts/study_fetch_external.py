"""Fetch and build the external data of study v4 into data_study/ext/ (laptop, CPU, no model).

  python scripts/study_fetch_external.py [--only flores,mlama,eclektic,bmike,clktx,lang2vec] [--counterfact]
                                         [--tmp DIR] [--keep-raw]

Steps (each writes its outputs and its entry of data_study/ext/MANIFEST.json: source URL / dataset id, revision,
input and output sha256, licence note, and what is missing and why):
  flores     FLORES-200 (public 2022 tarball; the gated openlanguagedata/flores_plus is not open to this account):
             dev (997) and devtest first 200 for the 35 map languages, keyed by FLORES-200 code
  mlama      mLAMA 1.1 native-fact candidates for en,de,tr,ru,hi,zh with the data_ctw "anytail" rule adopted by the
             30 Dec 2026 CTW amendment (scripts/xl_ctw_build_data.py; full-sentence scoring); as/ur coverage logged
  eclektic   ECLeKTic (Kaggle googleai/eclektic v2): the overlapping languages
  bmike      BMIKE-53 zsRE (github ercong21/MultiKnow, pinned commit): 500 edits, seed xl.study.bench.BMIKE_SEED
  counterfact  BMIKE-53 CounterFact files of the study languages (Tier 2; only with --counterfact / --only counterfact)
  clktx      CLKTX availability check (arXiv 2611.37344); records the result, fetches nothing if the repo is empty
  lang2vec   URIEL distances (lang2vec, pinned GitHub commit; the PyPI 1.1.2 wheel has features but no distances)
Raw downloads go to --tmp (one fresh sub-directory per source) and are deleted unless --keep-raw.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import random
import shutil
import sys
import tarfile
import time
import zipfile
from collections import Counter
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from xl.study import bench as B       # noqa: E402
from xl.study import langs as L       # noqa: E402

UA = {"User-Agent": "research-data-fetch/1.0 (academic study; contact via repository)"}
CHECKED = "2026-12-31"

# ---------------------------------------------------------------- pinned sources
FLORES_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
FLORES_SHA = "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"   # = data_ctw/MANIFEST.json input
MLAMA_URL = "http://cistern.cis.lmu.de/mlama/mlama1.1.zip"
MLAMA_SHA = "043dc82b1b4b72de10ec98fb3a75341af13a1b439f6ee8e769398f42bd6d5883"    # = data_ctw/MANIFEST.json input
ECLEKTIC_URL = "https://www.kaggle.com/api/v1/datasets/download/googleai/eclektic"
ECLEKTIC_PAGE = "https://www.kaggle.com/datasets/googleai/eclektic"
ECLEKTIC_SHA = "206f2dc8a29eb1de9f111afa9a74a29c5e9b2e48b32763ec0cf779b7b1e6b4dd"  # archive.zip of Kaggle version 2
BMIKE_REPO = "ercong21/MultiKnow"
BMIKE_COMMIT = "32911d211bb4020cce46d6f593d6dbfcf1348670"
BMIKE_RAW = f"https://raw.githubusercontent.com/{BMIKE_REPO}/{BMIKE_COMMIT}/data/BMIKE53"
L2V_REPO = "antonisa/lang2vec"
L2V_COMMIT = "82ab4457ae3a45f552b8d70310ac2a259b44c62a"
L2V_RAW = f"https://raw.githubusercontent.com/{L2V_REPO}/{L2V_COMMIT}/lang2vec/data"
L2V_DIST_FILES = {"genetic": "genetic_upper_sparse.npz", "geographic": "geographic_upper_round1_sparse.npz",
                  "syntactic": "syntactic_upper_round2_sparse.npz", "phonological": "phonological_upper_sparse.npz",
                  "inventory": "inventory_upper_sparse.npz", "featural": "featural_upper_round1_sparse.npz"}

# ISO 639-3 code used for URIEL when the FLORES-200 code's own ISO code is not in URIEL's distance table
L2V_FALLBACK = {"zho": "cmn", "arb": "ara", "pes": "fas", "azj": "aze", "swh": "swa"}


# ---------------------------------------------------------------- io helpers
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(url: str, dest: str, sha: Optional[str] = None, tries: int = 3) -> str:
    import requests
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for k in range(tries):
        try:
            with requests.get(url, headers=UA, stream=True, timeout=120, allow_redirects=True) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            break
        except Exception as e:                   # noqa: BLE001
            print(f"  fetch {url} attempt {k + 1} failed: {e!r}"[:300], flush=True)
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))
    got = sha256_file(dest)
    if sha and got != sha:
        raise RuntimeError(f"sha256 mismatch for {url}: {got} != {sha}")
    return got


def get_json(url: str):
    import requests
    r = requests.get(url, headers={**UA, "Accept": "application/vnd.github+json"}, timeout=60)
    return r.status_code, (r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text)


class Out:
    """Writes outputs into data_study/ext and records their sha256/bytes."""

    def __init__(self, out: str):
        self.dir = out
        os.makedirs(out, exist_ok=True)

    def text(self, name: str, s: str) -> Dict:
        p = os.path.join(self.dir, name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(s)
        return {"file": name, "sha256": sha256_file(p), "bytes": os.path.getsize(p)}

    def json(self, name: str, obj) -> Dict:
        return self.text(name, json.dumps(obj, ensure_ascii=False, indent=1) + "\n")

    def jsonl(self, name: str, rows: List[dict]) -> Dict:
        return self.text(name, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def rawdir(a, name: str) -> str:
    d = os.path.join(a.tmp, f"raw_{name}")
    if os.path.isdir(d) and not a.keep_raw:
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)
    return d


def cleanup(a, d: str) -> None:
    if not a.keep_raw:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------- 1. FLORES-200
def step_flores(a, o: Out) -> Dict:
    d = rawdir(a, "flores")
    tgz = os.path.join(d, "flores200_dataset.tar.gz")
    fetch(FLORES_URL, tgz, FLORES_SHA)
    want = {}
    for c in L.MAP35:
        want[f"flores200_dataset/dev/{c}.dev"] = ("dev", c)
        want[f"flores200_dataset/devtest/{c}.devtest"] = ("devtest", c)
    got: Dict[str, Dict[str, List[str]]] = {"dev": {}, "devtest": {}}
    with tarfile.open(tgz, "r:gz") as t:
        for m in t:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if name in want and m.isfile():
                split, c = want[name]
                lines = t.extractfile(m).read().decode("utf-8").split("\n")
                if lines and lines[-1] == "":
                    lines.pop()
                got[split][c] = [x.rstrip("\r") for x in lines]
    missing = {s: sorted(set(L.MAP35) - set(v)) for s, v in got.items()}
    for split, v in got.items():
        assert not missing[split], (split, missing[split])
        assert len({len(x) for x in v.values()}) == 1, {c: len(x) for c, x in v.items()}
        assert all(s.strip() for x in v.values() for s in x), f"empty FLORES line in {split}"
    dev = {c: got["dev"][c] for c in L.MAP35}
    dt = {c: got["devtest"][c][:B.FLORES_DEVTEST_N] for c in L.MAP35}
    # consistency with data_ctw (same tarball) for its 7 languages
    from xl import ctw_data as D
    same = {}
    for split, ours, fn in (("dev", dev, "flores_dev.json"), ("devtest", dt, "flores_devtest200.json")):
        p = os.path.join(ROOT, "data_ctw", fn)
        if os.path.exists(p):
            old = json.load(open(p, encoding="utf-8"))
            same[split] = {l: old[l] == ours[c] for l, c in D.FLORES_CODES.items() if l in old}
    outs = [o.json(B.FLORES_FILES["dev"], dev), o.json(B.FLORES_FILES["devtest"], dt)]
    cleanup(a, d)
    return {"source": FLORES_URL, "dataset": "FLORES-200 (NLLB Team 2022), public release of 14 Jul 2022",
            "revision": "flores200_dataset.tar.gz, S3 version id KJZoZnGvyduN3osrx.67C_UQ7C9oNDic",
            "input_sha256": FLORES_SHA,
            "licence": "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); derived files under the same "
                       "licence. Changes: devtest cut to its first 200 sentences; JSON re-encoding.",
            "citation": "NLLB Team et al. 2022. No Language Left Behind: Scaling Human-Centered Machine Translation. "
                        "arXiv:2207.04672.",
            "langs": L.MAP35, "keys": "FLORES-200 codes (zho_Hans, zho_Hant; flores_plus renamed them cmn_Hans/"
                                      "cmn_Hant, see xl.study.langs.FLORES_PLUS)",
            "n_dev": len(dev["eng_Latn"]), "n_devtest": len(dt["eng_Latn"]),
            "same_as_data_ctw": same, "outputs": outs,
            "missing": ["openlanguagedata/flores_plus (the instruction's named source) is gated and this account is not "
                        "authorised (HTTP 403 on 31 Dec 2026; DECISIONS_LOG, CTW item 4, already records the gated FLORES+ copy as unavailable); the public FLORES-200 "
                        "release is used instead (flores_plus has later corrections to some sentences)"]}


# ---------------------------------------------------------------- 2. mLAMA native facts
def _ctw_builder():
    spec = importlib.util.spec_from_file_location("xl_ctw_build_data", os.path.join(ROOT, "scripts",
                                                                                     "xl_ctw_build_data.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def step_mlama(a, o: Out) -> Dict:
    from xl import ctw_data as D
    d = rawdir(a, "mlama")
    z = os.path.join(d, "mlama1.1.zip")
    fetch(MLAMA_URL, z, MLAMA_SHA)
    names = zipfile.ZipFile(z).namelist()
    have = sorted({n.split("/")[1] for n in names if n.startswith("mlama1.1/") and n.count("/") >= 2 and
                   n.split("/")[1]})
    study = ["en"] + L.TEST
    cover = {l: (l in have) for l in study}
    m = _ctw_builder()
    langs = B.MLAMA_MAIN_LANGS
    tpl, data = m.read_mlama(z, langs)
    rule = dict(m.VARIANTS[B.MLAMA_VARIANT])
    rule["tail_free_langs"] = list(langs)
    cands, pools, rep = m.build_mlama(tpl, data, rule, langs)
    spec_rule = dict(m.VARIANTS[""])          # the rule as first written: reported only (it keeps 0 items with tr)
    n_spec = m.build_mlama(tpl, data, spec_rule, langs)[2]["n_candidates"]
    outs = [o.jsonl("mlama_candidates_main.jsonl", cands), o.json("mlama_pools_main.json", pools)]
    # overlap with the data_ctw candidates (same rule, 7 languages en de ru hi fr zh es)
    ctw_u = set()
    p = os.path.join(ROOT, "data_ctw", "mlama_candidates_anytail.jsonl")
    if os.path.exists(p):
        ctw_u = {json.loads(x)["uuid"] for x in open(p, encoding="utf-8") if x.strip()}
    cleanup(a, d)
    dropped = {r: v.get("why") or v.get("status") for r, v in rep["relations"].items() if v.get("status") != "kept"}
    return {"source": MLAMA_URL, "dataset": "mLAMA 1.1 (Kassner, Dufter and Schuetze, EACL 2021)",
            "revision": "mlama1.1.zip, Last-Modified 22 Feb 2021", "input_sha256": MLAMA_SHA,
            "licence": "CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/); derived files under the "
                       "same licence. Changes: parallel items selected, prompts cut before [Y], pools deduplicated.",
            "langs": langs, "variant": B.MLAMA_VARIANT,
            "rule": "relations whose template has [X] before [Y] in all 6 languages (en de tr ru hi zh), any text after "
                    "[Y] (stored as langs[l].tail and scored with the label); items present in all 6 with one obj_uri "
                    "and non-empty labels; object label not inside the prompt; pools of at most 100 deduplicated uris "
                    "(xl_ctw_build_data.build_mlama, VARIANTS['anytail'])",
            "why_variant": "DECISIONS_LOG 30 Dec 2026 13:50 UTC (CTW amendment): native facts use the 'anytail' build "
                           "with full-sentence scoring (label + template text after [Y]); with tr added, the rule as "
                           f"first written (nothing but punctuation after [Y]) keeps {n_spec} items, because every "
                           "Turkish template is verb-final",
            "scoring": "xl.ctw_data.mlama_items(tok, cands, pools, lang, with_tail=True) in every language",
            "builder": "scripts/xl_ctw_build_data.py read_mlama/build_mlama (anytail variant), langs=" + str(langs),
            "seed": D.MLAMA_SEED, "max_per_relation": D.MLAMA_MAX_PER_REL, "max_total": D.MLAMA_MAX_TOTAL,
            "max_pool": D.MLAMA_MAX_POOL, "continuation_rule": D.CONTINUATION_RULE,
            "gpu_selection_rule": B.NATIVE_RULE + " (xl.study.bench.select_native)",
            "n_candidates": rep["n_candidates"], "n_before_total_cap": rep["n_before_total_cap"],
            "relations_kept": rep["relations_kept"], "per_relation": rep["per_relation"],
            "relations_dropped": dropped,
            "n_candidates_also_in_data_ctw_anytail": len({c["uuid"] for c in cands} & ctw_u),
            "mlama_languages_present": {l: cover[l] for l in study},
            "outputs": outs,
            "missing": [f"{l}: not in mLAMA 1.1" + (" (an OpenCC s2t conversion of zh would be a derived set, not mLAMA)"
                                                    if l == "zh-Hant" else "") for l in study if not cover[l]] +
                       ["ur, fr, es: in mLAMA 1.1 but not main languages, so not required and not stored here "
                        "(fr/es candidates stay in data_ctw)"]}


# ---------------------------------------------------------------- 3. ECLeKTic
def step_eclektic(a, o: Out) -> Dict:
    d = rawdir(a, "eclektic")
    zp = os.path.join(d, "archive.zip")
    got = fetch(ECLEKTIC_URL, zp, ECLEKTIC_SHA)
    z = zipfile.ZipFile(zp)
    raw = z.read("eclektic_main.jsonl")
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    keep = B.ECLEKTIC_LANGS
    out, mism = [], []
    for r in rows:
        s = r["original_lang"]
        lk = [l for l in B.ECLEKTIC_ALL if l in keep or l == s]
        rec = {"q_id": r["q_id"], "source_lang": s, "title": r["title"], "url": r["url"],
               "source_question": r["question"], "source_answer": r["answer"],
               "langs": {l: {"q": r[f"{l}_q"], "a": r[f"{l}_a"]} for l in lk}}
        if r[f"{s}_q"] != r["question"] or r[f"{s}_a"] != r["answer"]:
            mism.append(r["q_id"])
        out.append(rec)
    out.sort(key=lambda r: r["q_id"])
    by_src = Counter(r["source_lang"] for r in out)
    outs = [o.jsonl("eclektic.jsonl", out)]
    cleanup(a, d)
    return {"source": ECLEKTIC_PAGE + " (download " + ECLEKTIC_URL + ")",
            "dataset": "ECLeKTic (Goldman et al. 2025, arXiv 2502.21228); Kaggle googleai/eclektic version 2 "
                       "('paper release', 26 Feb 2025)",
            "revision": "Kaggle version 2", "input_sha256": got,
            "input_files": {n.filename: n.file_size for n in z.infolist()},
            "eclektic_main_sha256": sha256_bytes(raw),
            "licence": "CC BY-SA 4.0 (Kaggle dataset licence); derived file under the same licence. Changes: only the "
                       "question/answer fields of the overlapping languages and of each item's source language are "
                       "kept; the translated passages (*_c) and the original passage are dropped (closed-book use).",
            "langs_kept": keep, "langs_not_ours": [l for l in B.ECLEKTIC_ALL if l not in keep],
            "n_items": len(out), "items_by_source_lang": dict(sorted(by_src.items())),
            "items_with_source_in_kept_langs": sum(v for k, v in by_src.items() if k in keep),
            "source_field_mismatch": mism,
            "note": "source_lang = original_lang (the language whose Wikipedia alone has the fact); the loader keeps by "
                    "default items whose source language is one of ours, so the M2 patching source is ours",
            "outputs": outs,
            "missing": ["tr, ru, as, ur, zh-Hant: not among ECLeKTic's 12 languages",
                        "eclektic_popular_pages.jsonl (25.9 MB, control set of popular pages): not stored (not "
                        "required by H11)"]}


# ---------------------------------------------------------------- 4. BMIKE-53 zsRE
def _bmike_tree() -> Dict[str, int]:
    st, t = get_json(f"https://api.github.com/repos/{BMIKE_REPO}/git/trees/{BMIKE_COMMIT}?recursive=1")
    assert st == 200, (st, str(t)[:200])
    return {e["path"]: e.get("size", 0) for e in t["tree"] if e["type"] == "blob"}


def step_bmike(a, o: Out) -> Dict:
    d = rawdir(a, "bmike")
    tree = _bmike_tree()
    langs = [l for l in B.BMIKE_LANGS if l != B.BMIKE_EDIT_LANG]
    files, per = {}, {}
    for l in langs + ["en"]:
        rel = f"zsRE/zsre_test_{l}.json"
        p = os.path.join(d, os.path.basename(rel))
        files[rel] = fetch(f"{BMIKE_RAW}/{rel}", p)
        assert os.path.getsize(p) == tree[f"data/BMIKE53/{rel}"], rel
        per[l] = json.load(open(p, encoding="utf-8"))
    en_is_de = files["zsRE/zsre_test_en.json"] == files["zsRE/zsre_test_de.json"]
    recs: Dict[int, Dict[str, dict]] = {}
    en_conflict, missing = [], {l: [] for l in langs}
    for l in langs:
        for r in per[l]:
            cid = r["en"]["case_id"]
            cur = recs.setdefault(cid, {})
            if "en" in cur and cur["en"] != r["en"]:
                en_conflict.append((l, cid))
            cur.setdefault("en", r["en"])
            if l in r:
                assert r[l]["case_id"] == cid, (l, cid)
                cur[l] = r[l]
            else:
                missing[l].append(cid)
    ids = sorted(recs)
    complete = [c for c in ids if all(l in recs[c] for l in langs)]
    rng = random.Random(B.BMIKE_SEED)
    sample = sorted(rng.sample(complete, B.BMIKE_N))
    keys = ["case_id", "subject", "src", "rephrase", "alt", "loc", "loc_ans", "port", "port_ans"]
    rows = [{"case_id": c, "langs": {l: {k: recs[c][l][k] for k in keys} for l in B.BMIKE_LANGS}} for c in sample]
    outs = [o.jsonl(B.BMIKE_ZSRE_FILE, rows)]
    cleanup(a, d)
    return {"source": f"https://github.com/{BMIKE_REPO}/tree/{BMIKE_COMMIT}/data/BMIKE53/zsRE",
            "dataset": "BMIKE-53 (Nie et al., ACL 2025, arXiv 2406.17764), zsRE subset, test split",
            "revision": BMIKE_COMMIT, "input_sha256": files,
            "licence": "repository README: MIT. Underlying zsRE (Levy et al. 2017, via the MEND/ROME edit sets) keeps "
                       "its own terms; translations by the BMIKE-53 authors.",
            "seed": B.BMIKE_SEED, "n": B.BMIKE_N,
            "sampling": "random.Random(BMIKE_SEED).sample(sorted case ids present in every study language file, "
                        "BMIKE_N), then sorted",
            "n_cases": len(ids), "n_complete_in_all_study_langs": len(complete),
            "langs": B.BMIKE_LANGS, "edit_lang": B.BMIKE_EDIT_LANG,
            "fields": "langs[l] = {case_id, subject, src (edit/efficacy prompt), rephrase (paraphrase), alt (target_new), "
                      "loc, loc_ans (locality), port, port_ans (portability)}; zsRE has no old answer",
            "cases_missing_a_language": {l: v for l, v in missing.items() if v},
            "en_record_conflicts_across_files": en_conflict[:20], "n_en_record_conflicts": len(en_conflict),
            "zsre_test_en_is_byte_copy_of_de": en_is_de, "outputs": outs,
            "missing": [f"{l}: not among the 53 BMIKE-53 languages" for l in B.BMIKE_MISSING] +
                       ([] if not en_is_de else ["zsre_test_en.json is a byte copy of zsre_test_de.json in the release; "
                                                 "the en side is taken from the 'en' entry of each language file"])}


def step_counterfact(a, o: Out) -> Dict:
    d = rawdir(a, "counterfact")
    files = {}
    tree = _bmike_tree()
    for l in [l for l in B.BMIKE_LANGS if l != B.BMIKE_EDIT_LANG]:
        rel = f"CounterFact/counterfact_test_{l}.json"
        p = os.path.join(o.dir, B.BMIKE_CF_DIR, os.path.basename(rel))
        files[rel] = fetch(f"{BMIKE_RAW}/{rel}", p)
        assert os.path.getsize(p) == tree[f"data/BMIKE53/{rel}"], rel
    cleanup(a, d)
    outs = [{"file": f"{B.BMIKE_CF_DIR}/{os.path.basename(k)}", "sha256": v,
             "bytes": os.path.getsize(os.path.join(o.dir, B.BMIKE_CF_DIR, os.path.basename(k)))}
            for k, v in files.items()]
    return {"source": f"https://github.com/{BMIKE_REPO}/tree/{BMIKE_COMMIT}/data/BMIKE53/CounterFact",
            "dataset": "BMIKE-53 CounterFact subset (Tier 2), unmodified files", "revision": BMIKE_COMMIT,
            "licence": "repository README: MIT; CounterFact (Meng et al. 2022) keeps its own terms",
            "outputs": outs, "missing": [f"{l}: not in BMIKE-53" for l in B.BMIKE_MISSING]}


# ---------------------------------------------------------------- 5. CLKTX
def step_clktx(a, o: Out) -> Dict:
    owner_repo = B.CLKTX_REPO.split("github.com/")[1]
    st, info = get_json(f"https://api.github.com/repos/{owner_repo}")
    st_b, br = get_json(f"https://api.github.com/repos/{owner_repo}/branches")
    st_c, cm = get_json(f"https://api.github.com/repos/{owner_repo}/commits")
    empty = st == 200 and isinstance(br, list) and not br
    ent = {"paper": "https://arxiv.org/abs/2611.37344", "title": "Assessing Cross-lingual Knowledge Conductivity in "
           "LLMs (Lasik, Dusek and Lango; arXiv 2611.37344v1, 27 Nov 2026; EACL 2027)",
           "release_stated_in_paper": "'Our CLKT_X benchmark and experimental code is publicly available at "
                                      "https://github.com/L-asik/CLKTx.' (Section 1)",
           "repo": B.CLKTX_REPO, "checked": CHECKED,
           "github_api": {"repo_status": st, "created_at": info.get("created_at") if isinstance(info, dict) else None,
                          "pushed_at": info.get("pushed_at") if isinstance(info, dict) else None,
                          "size_kb": info.get("size") if isinstance(info, dict) else None,
                          "branches": br if isinstance(br, list) else st_b,
                          "commits": (cm.get("message") if isinstance(cm, dict) else f"{len(cm)} commits")},
           "protocol_from_paper": "two databases of people (name, date of birth, date of death, place of living), one "
                                  "factual, one fictional; 30 templates per language turn them into QA pairs; one-shot "
                                  "prompting; accuracy per language and prediction overlap with English (en-CO); "
                                  "conductivity: fictional QA pairs are taught by fine-tuning in the source language and "
                                  "asked in the others; target languages pl, zh, it, fr, ja, cs (source en)",
           "licence": "paper CC BY 4.0; data not released"}
    if empty:
        ent["status"] = "not available"
        ent["missing"] = ["all CLKTX data: the release repository exists but is empty (no branches, no commits), so "
                          "the factual/fictional databases and the 30 templates per language are not public; "
                          "xl.study.bench.load_clktx raises NotAvailable -> 'not run: data unavailable'"]
    else:
        ent["status"] = "repository not empty: inspect and implement the loader before use"
        ent["missing"] = ["loader not implemented for the released format"]
    return ent


# ---------------------------------------------------------------- 6. lang2vec
def _iso3(code: str) -> str:
    return code.split("_")[0]


def step_lang2vec(a, o: Out) -> Dict:
    import numpy as np
    from scipy import sparse
    d = rawdir(a, "lang2vec")
    dz = os.path.join(d, "distances2.zip")
    dl = os.path.join(d, "distances_languages.txt")
    sha_z = fetch(f"{L2V_RAW}/distances2.zip", dz)
    sha_l = fetch(f"{L2V_RAW}/distances_languages.txt", dl)
    with open(dl, encoding="utf-8") as f:
        dlangs = f.readlines()[0].strip().split(",")          # exactly lang2vec.available_distance_languages()
    codes = list(L.MAP35)
    iso, fallback, missing = {}, {}, []
    for c in codes:
        i3 = _iso3(c)
        if i3 in dlangs:
            iso[c] = i3
        elif L2V_FALLBACK.get(i3) in dlangs:
            iso[c] = L2V_FALLBACK[i3]
            fallback[c] = f"{i3} not in the URIEL distance table; macro/individual-language code {iso[c]} used"
        else:
            iso[c] = None
            missing.append(c)
    idx = {c: dlangs.index(iso[c]) for c in codes if iso[c]}
    N = len(codes)
    dist = {}
    with zipfile.ZipFile(dz) as zp:
        for name, fn in L2V_DIST_FILES.items():
            m = sparse.load_npz(io.BytesIO(zp.read(fn))).tocsr()
            arr = [[None] * N for _ in range(N)]
            for a_, c1 in enumerate(codes):
                for b_, c2 in enumerate(codes):
                    if c1 not in idx or c2 not in idx:
                        continue
                    if a_ == b_:
                        arr[a_][b_] = 0.0
                        continue
                    i, j = idx[c1], idx[c2]
                    v = m[min(i, j), max(i, j)]            # upper-triangular, as lang2vec.distance() reads it
                    arr[a_][b_] = round(float(v), 6)
            dist[name] = arr
    script = {c: c.split("_")[1] for c in codes}
    same = [[int(script[x] == script[y]) for y in codes] for x in codes]
    han = {"Hans": "Han", "Hant": "Han"}
    same_h = [[int(han.get(script[x], script[x]) == han.get(script[y], script[y])) for y in codes] for x in codes]
    # Feature-based distances from the installed lang2vec wheel: the instruction names syntax_knn, so the syntactic
    # distance of G2 is the cosine distance of the kNN-imputed URIEL syntax vectors (get_features(..., "syntax_knn")).
    # phonology_knn and inventory_knn are computed the same way as extras. The precomputed URIEL "syntactic" /
    # "phonological" tables (above) are NOT these: they are lang2vec.distance() values (rounded) and correlate only
    # moderately with the knn cosines (see cross_check), so both are stored and the primary set is named explicitly.
    import lang2vec.lang2vec as l2v
    feat = {}
    for fs in ("syntax_knn", "phonology_knn", "inventory_knn"):
        ok = [c for c in codes if iso[c]]
        f = l2v.get_features(sorted({iso[c] for c in ok}), fs)
        arr = [[None] * N for _ in range(N)]
        for a_, c1 in enumerate(codes):
            for b_, c2 in enumerate(codes):
                if c1 in ok and c2 in ok:
                    x = np.array([float(v) for v in f[iso[c1]]])
                    y = np.array([float(v) for v in f[iso[c2]]])
                    arr[a_][b_] = 0.0 if a_ == b_ else round(float(1 - x @ y / (np.linalg.norm(x) * np.linalg.norm(y))), 6)
        feat[fs] = arr
        dist[fs] = arr
    check = {}
    pos = {c: codes.index(c) for c in codes if iso[c]}
    for fs, dn in (("syntax_knn", "syntactic"), ("phonology_knn", "phonological"), ("inventory_knn", "inventory")):
        xs, ys = [], []
        ok = list(pos)
        for p_ in range(len(ok)):
            for q_ in range(p_ + 1, len(ok)):
                if iso[ok[p_]] == iso[ok[q_]]:
                    continue
                xs.append(feat[fs][pos[ok[p_]]][pos[ok[q_]]])
                ys.append(dist[dn][pos[ok[p_]]][pos[ok[q_]]])
        check[f"{fs}_cosine_vs_uriel_{dn}"] = {"pearson_r": round(float(np.corrcoef(xs, ys)[0, 1]), 6), "n_pairs": len(xs)}
    e, fr = codes.index("eng_Latn"), codes.index("fra_Latn")
    check["uriel_syntactic_eng_fra"] = {"stored": dist["syntactic"][e][fr],
                                        "lang2vec_readme_distance('syntactic','eng','fra')": 0.4569,
                                        "note": "the table file is rounded to 2 decimals (syntactic_upper_round2)"}
    check["wheel"] = "lang2vec 1.1.2 (PyPI wheel; features only, it has no distance())"
    obj = {"langs": codes, "groups": L.MAP_GROUP_OF, "iso639_3": iso, "iso_fallbacks": fallback,
           "script": script, "distances": dist, "same_script": same, "same_script_han_merged": same_h,
           "primary": list(B.LANG2VEC_PRIMARY),
           "notes": {"primary": "the instruction's four (G2): genetic, syntax_knn, phonological, geographic",
                     "distances": "genetic, geographic, syntactic, phonological, inventory, featural: URIEL precomputed "
                                  "distances (lang2vec.distance(); Littell et al., EACL 2017), read from distances2.zip "
                                  "of github.com/antonisa/lang2vec at the pinned commit exactly as lang2vec.distance() "
                                  "reads them (upper-triangular sparse matrices; geographic and featural rounded to 1 "
                                  "decimal, syntactic to 2). syntax_knn, phonology_knn, inventory_knn: 1 - cosine of "
                                  "the kNN-imputed URIEL feature vectors (lang2vec.get_features, wheel 1.1.2). "
                                  "Diagonal 0",
                     "same_script": "1 if the FLORES-200 script codes (ISO 15924) are equal; Hans and Hant count as "
                                    "different; same_script_han_merged treats them as one (Han)",
                     "zho": "zho_Hans and zho_Hant map to one URIEL language (zho), so every URIEL distance between "
                            "them is 0; only the script indicator separates them"},
           "cross_check": check, "missing": missing}
    outs = [o.json(B.LANG2VEC_FILE, obj)]
    cleanup(a, d)
    return {"source": f"https://github.com/{L2V_REPO}/tree/{L2V_COMMIT}/lang2vec/data (distances2.zip, "
                      "distances_languages.txt)", "revision": L2V_COMMIT,
            "input_sha256": {"distances2.zip": sha_z, "distances_languages.txt": sha_l},
            "installed": "lang2vec 1.1.2 from the PyPI wheel (/tmp/l2v/lang2vec-1.1.2-py3-none-any.whl): "
                         "syntax_knn / phonology_knn / inventory_knn feature vectors",
            "primary": list(B.LANG2VEC_PRIMARY),
            "licence": "lang2vec / URIEL: CC BY-SA 4.0 (repository LICENSE.txt)",
            "citation": "Littell, P., Mortensen, D. R., Lin, K., Kairis, K., Turner, C., Levin, L. 2017. URIEL and "
                        "lang2vec: Representing languages as typological, geographical, and phylogenetic vectors. "
                        "EACL 2017.",
            "iso639_3": iso, "iso_fallbacks": fallback, "cross_check": check, "outputs": outs,
            "missing": ([f"{c}: no URIEL distance row" for c in missing] or []) +
                       ["zho_Hans vs zho_Hant: one URIEL language (all distances 0)"]}


# ---------------------------------------------------------------- main
STEPS = {"flores": step_flores, "mlama": step_mlama, "eclektic": step_eclektic, "bmike": step_bmike,
         "clktx": step_clktx, "lang2vec": step_lang2vec, "counterfact": step_counterfact}
DEFAULT = ["flores", "mlama", "eclektic", "bmike", "clktx", "lang2vec"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=",".join(DEFAULT))
    ap.add_argument("--counterfact", action="store_true", help="also fetch the BMIKE-53 CounterFact files (Tier 2)")
    ap.add_argument("--out", default=os.path.join(ROOT, B.EXT))
    ap.add_argument("--tmp", default=os.path.join(ROOT, "runs", "study", "fetch_tmp"))
    ap.add_argument("--keep-raw", action="store_true")
    a = ap.parse_args()
    steps = [s for s in a.only.split(",") if s]
    if a.counterfact and "counterfact" not in steps:
        steps.append("counterfact")
    bad = [s for s in steps if s not in STEPS]
    if bad:
        raise SystemExit(f"unknown steps {bad}; known: {list(STEPS)}")
    o = Out(a.out)
    mp = os.path.join(a.out, "MANIFEST.json")
    man = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    man.setdefault("package", "study v4 external data (data_study/ext/)")
    man["builder"] = "scripts/study_fetch_external.py"
    man.setdefault("entries", {})
    for s in steps:
        t0 = time.time()
        print(f"== {s}", flush=True)
        try:
            ent = STEPS[s](a, o)
            ent["built_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            ent["seconds"] = round(time.time() - t0, 1)
        except Exception as e:                  # noqa: BLE001
            ent = {"status": "failed", "error": repr(e)[:500],
                   "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            print(f"   FAILED: {e!r}"[:500], flush=True)
        man["entries"][s] = ent
        for x in ent.get("outputs", []):
            print(f"   wrote {x['file']} ({x['bytes'] / 1e6:.2f} MB)", flush=True)
        for x in ent.get("missing", []):
            print(f"   missing: {x}", flush=True)
    man["code_sha256"] = {p: sha256_file(os.path.join(ROOT, p)) for p in
                          ("scripts/study_fetch_external.py", "xl/study/bench.py", "xl/study/langs.py",
                           "scripts/xl_ctw_build_data.py")}
    man["missing"] = {k: v.get("missing", []) for k, v in man["entries"].items()}
    man["total_bytes"] = sum(x["bytes"] for v in man["entries"].values() for x in v.get("outputs", []))
    # flat {repo-relative path: sha256} map in the format of scripts/study_check_manifest.py (run from the repo root)
    rel = os.path.relpath(a.out, ROOT).replace(os.sep, "/")
    man["files"] = {f"{rel}/{x['file']}": x["sha256"] for v in man["entries"].values() for x in v.get("outputs", [])}
    with open(mp, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(man, ensure_ascii=False, indent=1) + "\n")
    print(f"MANIFEST: {mp}; outputs {man['total_bytes'] / 1e6:.2f} MB", flush=True)
    if os.path.isdir(a.tmp) and not a.keep_raw and not os.listdir(a.tmp):
        os.rmdir(a.tmp)


if __name__ == "__main__":
    main()
