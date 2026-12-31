"""Build the study v4 language assets on the laptop (CPU, network for Wikidata only): data_study/.

  python scripts/study_build_data.py                  # fetch (or reuse the cache in data_study/raw/), build, finalize
  python scripts/study_build_data.py --offline        # rebuild from data_study/raw/ only (no network)
  python scripts/study_build_data.py --dry-run-nllb   # + CPU dry run of the NLLB pipeline (2 items, 600M distilled)
  python scripts/study_build_data.py --finalize       # only zh-Hant frames (OpenCC) + coverage.json + MANIFEST.json
                                                      # (after the VM job copied its outputs back)

Laptop part (this script), deterministic given data/, data_b6/, data_ctw/ and the raw Wikidata responses:
  raw/wikidata_*.json      raw wbgetentities responses (labels + aliases), cached; QIDs from data/pools.json
  labels_study.json        labels + aliases for tr, ur, as, zh-Hant (new languages only; Phase 1 languages untouched),
                           sources, dropped values, zh-Hant OpenCC fallbacks, QID problems
  labels_verify.json       today's Wikidata labels for de ru hi zh fr es vs the Phase 1 labels (kept unchanged)
  templates_zh-Hant.json   OpenCC s2t of the Phase 1 zh templates (data/templates_zh.json)
  sources_en.json          every English text the NLLB job translates (templates, instruction, relation names,
                           frames, yes/no question, anchoring sentences), stand-ins and thresholds
  anchors.json             anchored / unanchored P1 entities (random.Random(310102)), English identity texts;
                           translated texts added by the VM job
  translit.json            ICU transliterations (ru, hi, ur, as) of every entity (data/facts_v2.jsonl all splits +
                           data_ctw/dev_facts.jsonl), every English pool label and alias, and the {E} stand-ins
  frames.json              English frames now; every test language after the VM job (zh-Hant by OpenCC from zh)
  coverage.json            per language: template count, pool size, value coverage, chance (NLLB rows pending)
  build_log.json           what was fetched, dropped, flagged
  MANIFEST.json            sha256 of every file in data_study/
VM part: xl.study.assets.build_nllb_assets(out_dir="data_study", device="cuda") (NLLB-200 3.3B, job "breadth")."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from xl.study import assets as SA          # noqa: E402
from xl.study import langs as LG           # noqa: E402

WD_API = "https://www.wikidata.org/w/api.php"
USER_AGENT = "study-assets-builder/1.0 (research data build; python-urllib)"   # generic, no personal details
WD_BATCH = 50
WD_PAUSE_S = 1.0


# ================================================================ Wikidata (cached)
def wikidata_codes() -> list:
    return sorted({c for l in LG.ALL for c in LG.WIKIDATA[l]} | {"mul", "en"})


def fetch_entities(qids: list, raw_dir: str, offline: bool, refresh: bool, log) -> dict:
    """wbgetentities (labels|aliases) for qids in batches of 50; each raw response cached as
    raw/wikidata_<i>.json with its request. Cached responses are reused unless refresh."""
    os.makedirs(raw_dir, exist_ok=True)
    codes = wikidata_codes()
    ents = {}
    for bi in range(0, len(qids), WD_BATCH):
        ids = qids[bi:bi + WD_BATCH]
        path = os.path.join(raw_dir, f"wikidata_{bi // WD_BATCH:02d}.json")
        params = {"action": "wbgetentities", "format": "json", "props": "labels|aliases", "ids": "|".join(ids),
                  "languages": "|".join(codes), "maxlag": "5"}
        cached = SA.read_json(path) if os.path.exists(path) else None
        if cached is not None and cached.get("request", {}).get("ids") == ids and \
                cached["request"].get("languages") == codes and not refresh:
            ents.update(cached["response"]["entities"])
            log(f"[wikidata] batch {bi // WD_BATCH}: {len(ids)} QIDs from cache {path}")
            continue
        if offline:
            raise SystemExit(f"--offline but no usable cache at {path}")
        url = WD_API + "?" + urllib.parse.urlencode(params)
        last = None
        for attempt in range(5):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=60) as r:
                    resp = json.load(r)
                if "error" in resp:
                    raise RuntimeError(resp["error"])
                break
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"Wikidata fetch failed: {last}")
        SA.write_json(path, {"request": {"api": WD_API, "ids": ids, "languages": codes, "props": "labels|aliases",
                                         "user_agent": USER_AGENT},
                             "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                             "response": resp})
        ents.update(resp["entities"])
        log(f"[wikidata] batch {bi // WD_BATCH}: {len(ids)} QIDs fetched -> {path}")
        time.sleep(WD_PAUSE_S)
    return ents


# ================================================================ steps
def build_labels(out: str, data: str, data_b6: str, offline: bool, refresh: bool, log) -> dict:
    pools = SA.read_json(os.path.join(data, "pools.json"))
    qids = sorted({q for items in pools.values() for _, q in items if q}, key=lambda q: int(q[1:]))
    ents = fetch_entities(qids, os.path.join(out, "raw"), offline, refresh, log)
    p1 = SA.phase1_labels(data, data_b6)

    # new languages: Wikidata by QID; zh-Hant fallback OpenCC(zh); drop values with no label / duplicate canonical
    labels, sources, missing, problems = SA.labels_from_entities(pools, ents, LG.NEW)
    flagged = SA.zh_hant_fallback(labels, sources, p1, SA.opencc_s2t())
    dropped = SA.drop_unusable(labels, LG.NEW)
    for pool, en, l, why in dropped:
        log(f"[labels] dropped {pool}/{en} from the {l} pool: {why}")
    for pool, en in flagged:
        log(f"[labels] zh-Hant {pool}/{en}: no Wikidata label, OpenCC s2t of zh {labels[pool][en]['zh-Hant']}")
    for p in problems:
        log(f"[labels] QID check problem: {p}")
    # diagnostic only (H6 reads zh-Hant against zh): Wikidata zh-Hant canonical vs OpenCC s2t of the zh canonical
    conv = SA.opencc_s2t()
    hant_diff = [{"pool": pool, "en": en, "zh": p1[pool][en]["zh"][0], "s2t_zh": conv.convert(p1[pool][en]["zh"][0]),
                  "zh_hant": labels[pool][en]["zh-Hant"][0],
                  "s2t_zh_among_zh_hant_aliases": conv.convert(p1[pool][en]["zh"][0]) in labels[pool][en]["zh-Hant"]}
                 for pool in labels for en in labels[pool]
                 if pool != "years" and labels[pool][en].get("zh-Hant") and p1[pool][en].get("zh")
                 and labels[pool][en]["zh-Hant"][0] != conv.convert(p1[pool][en]["zh"][0])]
    log(f"[labels] zh-Hant canonical != s2t(zh canonical) for {len(hant_diff)} values (diagnostic, kept as Wikidata)")
    SA.write_json(os.path.join(out, "labels_study.json"), {
        "langs": LG.NEW, "labels": labels, "sources": sources, "dropped": dropped, "zh_hant_opencc": flagged,
        "missing_on_wikidata": missing, "qid_problems": problems, "zh_hant_vs_s2t_zh": hant_diff,
        "rule": "Wikidata labels + aliases by QID (QIDs from data/pools.json, English label checked); codes per "
                "language: " + json.dumps({l: LG.WIKIDATA[l] for l in LG.NEW}) + "; 'mul' only for Latin script "
                "(tr); first label = canonical; years = Western digits, no Wikidata; a value with no label is "
                "dropped from that language's pool; zh-Hant missing -> OpenCC s2t of the Phase 1 zh labels "
                "(flagged); a value whose canonical label repeats another value's is dropped too. No manual "
                "overrides."})

    # Phase 1 languages: verification only (kept exactly as in data/labels.json + data_b6)
    now, _, _, _ = SA.labels_from_entities(pools, ents, LG.PHASE1)
    ver = {}
    for l in LG.PHASE1:
        same, diff = 0, []
        for pool in pools:
            if pool == "years":
                continue
            for en, _ in pools[pool]:
                old = p1[pool][en].get(l) or []
                new = now[pool][en].get(l) or []
                if old[:1] == new[:1]:
                    same += 1
                else:
                    diff.append({"pool": pool, "en": en, "phase1": old[:1], "wikidata_now": new[:1],
                                 "phase1_canonical_in_wikidata_now": bool(old) and old[0] in new})
        ver[l] = {"canonical_same": same, "canonical_differs": len(diff), "diffs": diff}
        log(f"[verify] {l}: Phase 1 canonical == today's Wikidata first label for {same} values, differs for "
            f"{len(diff)} (Phase 1 labels kept unchanged)")
    meta = SA.read_json(os.path.join(data, "labels_meta.json"))
    SA.write_json(os.path.join(out, "labels_verify.json"), {
        "note": "Phase 1 labels are never changed (Phase 1 numbers stay reproducible). Differences are expected "
                "where Phase 1 applied a documented preferred label (data/labels_meta.json) or Wikidata changed.",
        "phase1_preferred_overrides": len(meta.get("preferred", [])), "langs": ver})
    return {"dropped": dropped, "zh_hant_opencc": flagged, "qid_problems": problems,
            "missing_on_wikidata": missing}


def build_zh_hant_templates(out: str, data: str, data_b6: str, log) -> None:
    src = SA.phase1_template_file("zh", data, data_b6)
    zh = SA.read_json(src)
    t = SA.s2t_tree(zh, SA.opencc_s2t())
    t["_source"] = {"converter": "OpenCC s2t", "opencc_version": _opencc_version(),
                    "from": os.path.relpath(src, ROOT).replace(os.sep, "/")}
    SA.write_json(SA.tpl_path(out, "zh-Hant"), t)
    log(f"[templates] zh-Hant: OpenCC s2t of {src}")


def _opencc_version() -> str:
    try:
        from importlib.metadata import version
        return version("opencc")
    except Exception:  # noqa: BLE001
        return "unknown"


def entities_by_split(data: str, data_ctw: str) -> dict:
    out = {}
    with open(os.path.join(data, "facts_v2.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.setdefault(r["split"], set()).add(r["entity"])
    dp = os.path.join(data_ctw, "dev_facts.jsonl")
    if os.path.exists(dp):
        with open(dp, encoding="utf-8") as f:
            for line in f:
                out.setdefault("DEV", set()).add(json.loads(line)["entity"])
    return {k: sorted(v) for k, v in sorted(out.items())}


def build_anchors(out: str, data: str, data_ctw: str, log) -> None:
    splits = entities_by_split(data, data_ctw)
    anchored, unanchored = SA.anchor_split(splits["P1"])
    SA.write_json(os.path.join(out, "anchors.json"), {
        "seed": LG.ANCHOR_SEED,
        "rule": "anchored = sorted(random.Random(310102).sample(sorted(set(P1 entities)), n // 2)); the rest unanchored",
        "n_p1": len(splits["P1"]), "anchored": anchored, "unanchored": unanchored,
        "source": {"identity": list(SA.ANCHOR_EN), "translit": SA.ANCHOR_TRANSLIT_EN},
        "langs": list(LG.ANCHOR_LANGS), "translit_langs": list(LG.TRANSLIT_LANGS),
        "templates": {},
        "note": "templates[lang] = {identity: [3 sentences with {E}], translit: '{E} ... {T}' (ru hi ur as)} is "
                "filled by the NLLB job (chrF >= 50, placeholders survive, no value label / relation word)"})
    log(f"[anchors] {len(anchored)} anchored / {len(unanchored)} unanchored of {len(splits['P1'])} P1 entities")


def build_translit(out: str, data: str, data_b6: str, data_ctw: str, log) -> None:
    import icu
    tr = {l: icu.Transliterator.createInstance(tid) for l, tid in LG.TRANSLIT_ICU.items()}
    splits = entities_by_split(data, data_ctw)
    ents = sorted({e for v in splits.values() for e in v})
    p1 = SA.phase1_labels(data, data_b6)
    en_forms = sorted({a for pool in p1 for en in p1[pool] for a in ([en] + (p1[pool][en].get("en") or []))})
    doc = {"meta": {"engine": "ICU transforms via PyICU (deterministic; approximate)", "icu_version": icu.ICU_VERSION,
                    "pyicu_version": icu.VERSION, "ids": dict(LG.TRANSLIT_ICU),
                    "entity_splits": {k: len(v) for k, v in splits.items()},
                    "label_rule": "every English canonical label and English alias of every pool value"},
           "entities": {e: {l: tr[l].transliterate(e) for l in LG.TRANSLIT_LANGS} for e in ents},
           "labels": {l: {a: tr[l].transliterate(a) for a in en_forms} for l in LG.TRANSLIT_LANGS},
           "standins": {l: {e: tr[l].transliterate(e) for e in SA.E_STANDINS} for l in LG.TRANSLIT_LANGS}}
    SA.write_json(os.path.join(out, "translit.json"), doc)
    log(f"[translit] {len(ents)} entities, {len(en_forms)} English label forms, langs {LG.TRANSLIT_LANGS}")


def build_sources_and_frames(out: str, data: str, log) -> None:
    SA.write_json(os.path.join(out, "sources_en.json"), SA.english_sources(data))
    fp = os.path.join(out, "frames.json")
    frames = SA.read_json(fp) if os.path.exists(fp) else {}
    frames["en"] = SA.english_frames()
    SA.write_json(fp, frames)
    log("[sources] sources_en.json and frames.json (en) written")


def dry_run_nllb(out: str, data: str, data_b6: str, log) -> dict:
    """CPU dry run of build_nllb_assets on 2 items (tr: 1 template + 1 yes/no question) with the distilled 600M
    model, in a copy of data_study; the report is kept in data_study/dryrun/ (marked partial, not used)."""
    tmp = os.path.join(out, "_dry_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    for n in os.listdir(out):
        p = os.path.join(out, n)
        if os.path.isfile(p) and n.endswith(".json") and n != "MANIFEST.json":
            shutil.copy(p, tmp)
    t0 = time.time()
    meta = SA.build_nllb_assets(out_dir=tmp, device="cpu", model_id=LG.NLLB_DRY_MODEL, data=data, data_b6=data_b6,
                                langs=["tr"], kinds=["template", "yesno"], limit_per_kind=1, log=log)
    rep = SA.read_json(os.path.join(tmp, "nllb_report.json"))
    os.makedirs(os.path.join(out, "dryrun"), exist_ok=True)
    rep["meta"]["note"] = "CPU dry run of the pipeline (2 items, distilled 600M model); NOT study data"
    SA.write_json(os.path.join(out, "dryrun", "nllb_report_cpu_600M.json"), rep)
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"[dry-run] done in {time.time() - t0:.0f}s: {meta['summary']}")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_study")
    ap.add_argument("--data", default="data")
    ap.add_argument("--data-b6", default="data_b6")
    ap.add_argument("--data-ctw", default="data_ctw")
    ap.add_argument("--offline", action="store_true", help="use data_study/raw/ only")
    ap.add_argument("--refresh", action="store_true", help="re-fetch Wikidata even if cached")
    ap.add_argument("--dry-run-nllb", action="store_true")
    ap.add_argument("--finalize", action="store_true", help="only finalize (zh-Hant frames, coverage, manifest)")
    a = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(a.out, exist_ok=True)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)
    if not a.finalize:
        LG.check_tables()
        lab = build_labels(a.out, a.data, a.data_b6, a.offline, a.refresh, log)
        build_zh_hant_templates(a.out, a.data, a.data_b6, log)
        build_anchors(a.out, a.data, a.data_ctw, log)
        build_translit(a.out, a.data, a.data_b6, a.data_ctw, log)
        build_sources_and_frames(a.out, a.data, log)
        dry = dry_run_nllb(a.out, a.data, a.data_b6, log) if a.dry_run_nllb else None
        SA.write_json(os.path.join(a.out, "build_log.json"), {
            "script": "scripts/study_build_data.py", "args": vars(a), "log": lines,
            "dropped": lab["dropped"], "zh_hant_opencc": lab["zh_hant_opencc"], "qid_problems": lab["qid_problems"],
            "dry_run_nllb": {k: dry[k] for k in ("model", "device", "summary", "seconds")} if dry is not None else
            ("see dryrun/" if os.path.isdir(os.path.join(a.out, "dryrun")) else None)})
    cov = SA.finalize(a.out, a.data, a.data_b6, log=log)
    for l, row in cov["langs"].items():
        sizes = {r: v["size"] for r, v in row["pools"].items()}
        print(f"  {l:8s} templates={row['template_count']} pool sizes={sizes} frames="
              f"{'ok' if isinstance(row['frames'], dict) else row['frames']}")
    A = SA.load_assets(a.data, a.data_b6, a.out)
    errs = A.validate()
    print(f"validate ({A.langs}): {errs or 'ok'}")


if __name__ == "__main__":
    main()
