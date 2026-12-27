"""Build language-balanced, article-disjoint public text for healing, background slot counts and held-out
perplexity (plan step 1.1.4).

Source: Wikipedia (wikimedia/wikipedia, config 20231101.<lang>, split train), read page by page through the
Hugging Face datasets-server REST API (no auth, no dataset download, constant memory).

Method (per language, deterministic given --seed and the dataset snapshot):
  1. Look up num_rows of the config, draw seeded-random 100-row pages spread over the whole split.
  2. Fetch pages in that order. Each article is cut at its first reference-type section heading
     (References / Einzelnachweise / Примечания / सन्दर्भ / المراجع / 参考文献 ...), split on newlines into
     paragraphs, and every paragraph must pass: length 200-1500 chars (zh 80-600), no list/table/markup
     start or residue, no URL/ISBN/DOI, >= 60% letters, >= 90% (Latin-script langs) or >= 75% (others)
     of words in the language's script, sentence-final punctuation, no whole-word hit (case-insensitive)
     on any entity name in --facts, not a duplicate (NFKC, whitespace and case insensitive). Up to 8
     paragraphs per article are kept.
  3. Stop once the pool is large enough; drop texts already used by an earlier language (global dedup).
  4. Shuffle articles (seeded), then assign WHOLE articles to heldout, then background, then heal.
     Paragraphs beyond a file's quota are discarded, never moved, so the files are article-disjoint.
  5. Truncate every file to the same number of lines per language, shuffle (seeded), write.

Output lines: {"text", "lang", "source": "wikimedia/wikipedia:<config>", "doc_id": <Wikipedia page id>}.
A provenance file <out>/text_build_meta.json records configs, pages read, filter counts and sha256.

Usage:
  python -m wo.data.build_text --out data --langs en,de,fr,ru,hi,ar,zh --n_heal 30000 --n_bg 20000 \
      --n_heldout_per_lang 300 --seed 0 --facts data/facts.jsonl
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

API = "https://datasets-server.huggingface.co"
HUB_API = "https://huggingface.co/api/datasets"
UA = "research-data-builder/0.1"
PAGE = 100                    # datasets-server /rows maximum length
MAX_PARAS_PER_ARTICLE = 8

LEN_BOUNDS = {"zh": (80, 600)}
DEFAULT_LEN = (200, 1500)

# Script of each language; (ranges, minimum share of letters in that script).
LATIN = ((0x41, 0x5A), (0x61, 0x7A), (0xC0, 0x24F), (0x1E00, 0x1EFF))
SCRIPTS = {
    "en": (LATIN, 0.90), "de": (LATIN, 0.90), "fr": (LATIN, 0.90),
    "ru": (((0x400, 0x52F), (0x1C80, 0x1C8F), (0x2DE0, 0x2DFF), (0xA640, 0xA69F)), 0.75),
    "hi": (((0x900, 0x97F), (0xA8E0, 0xA8FF)), 0.75),
    "ar": (((0x600, 0x6FF), (0x750, 0x77F), (0x8A0, 0x8FF), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)), 0.75),
    "zh": (((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x2EBEF)), 0.75),
}

# An article is cut at the first line equal to one of these headings (everything after is references,
# bibliographies, link lists).
TAIL_HEADINGS = {
    "en": ["References", "See also", "External links", "Further reading", "Notes", "Bibliography", "Sources",
           "Citations", "Footnotes", "Works cited", "Notes and references", "Literature"],
    "de": ["Einzelnachweise", "Literatur", "Weblinks", "Siehe auch", "Quellen", "Anmerkungen", "Fußnoten",
           "Belege", "Quellen und Literatur"],
    "fr": ["Références", "Notes et références", "Liens externes", "Bibliographie", "Voir aussi",
           "Articles connexes", "Notes", "Sources"],
    "ru": ["Примечания", "Литература", "Ссылки", "См. также", "Источники", "Библиография"],
    "hi": ["सन्दर्भ", "संदर्भ", "बाहरी कड़ियाँ", "बाहरी कड़ियां", "इन्हें भी देखें", "सन्दर्भ ग्रन्थ", "संदर्भ ग्रंथ",
           "टीका टिप्पणी", "स्रोत"],
    "ar": ["المراجع", "مراجع", "المصادر", "مصادر", "وصلات خارجية", "روابط خارجية", "انظر أيضا", "انظر أيضًا",
           "ملاحظات", "المراجع والمصادر", "المصادر والمراجع", "هوامش"],
    "zh": ["参考文献", "參考文獻", "参考资料", "參考資料", "外部链接", "外部連結", "外部鏈接", "参见", "參見",
           "参看", "參看", "注释", "註釋", "注釋", "脚注", "腳註", "延伸阅读", "延伸閱讀", "相关条目", "相關條目",
           "来源", "來源"],
}

BAD_START = tuple("*|{}=#:;!<>[•·-–—")
MARKUP = ("{{", "}}", "[[", "]]", "-{", "}-", "<ref", "</", "&nbsp;", "&amp;")
LINKLIKE = re.compile(r"https?://|www\.|\bISBN\b|\bISSN\b|\bdoi\b", re.IGNORECASE)
TERMINAL = set(".!?。！？।॥؟۔…")
CLOSERS = "\"'”’»」』)）]›"
WS = re.compile(r"[ \t\r\f\v]+")
ASCII_WORD = re.compile(r"[A-Za-z0-9]+")


# ---------------------------------------------------------------------------------------------- http

class Throttle:
    """One request at a time across all worker threads, at least `interval` seconds apart; a 429 pauses
    every worker (the API rate-limits per client, so per-thread backoff alone keeps hammering it)."""

    def __init__(self, interval):
        self.interval, self.lock, self.next_t = interval, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            now = time.time()
            if self.next_t > now:
                time.sleep(self.next_t - now)
            self.next_t = time.time() + self.interval

    def cool_down(self, seconds):
        with self.lock:
            self.next_t = max(self.next_t, time.time() + seconds)


THROTTLE = Throttle(0.5)
CACHE_DIR = None


def get_json(url, retries=14, timeout=90):
    """GET a JSON document with retries. 429 and 5xx back off exponentially (up to 5 minutes)."""
    cache = None
    if CACHE_DIR and "/rows?" in url:
        cache = os.path.join(CACHE_DIR, hashlib.sha1(url.encode()).hexdigest() + ".json.gz")
        if os.path.exists(cache):
            with gzip.open(cache, "rt", encoding="utf-8") as f:
                return json.load(f)
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
    rng = random.Random()
    for attempt in range(retries):
        THROTTLE.wait()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            d = json.loads(raw.decode("utf-8"))
            if cache:
                tmp = cache + ".tmp"
                with gzip.open(tmp, "wb") as f:
                    f.write(raw)
                os.replace(tmp, cache)
            return d
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise RuntimeError(f"HTTP {e.code} for {url}") from e
            wait = float(e.headers.get("Retry-After") or 0) or min(300.0, 5.0 * 2 ** attempt)
            if e.code == 429:
                THROTTLE.cool_down(wait)
            reason = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
            if attempt == retries - 1:
                raise RuntimeError(f"{type(e).__name__} for {url}: {e}") from e
            wait = min(300.0, 5.0 * 2 ** attempt)
            reason = type(e).__name__
        print(f"  {reason}, retry {attempt + 1}/{retries} in {wait:.0f}s: {url}", flush=True)
        time.sleep(wait + rng.random())


def q(**kw):
    return urllib.parse.urlencode(kw)


def resolve_config(dataset, lang, template, split):
    """Return (config, num_rows). Falls back to the newest '<date>.<lang>' config if the template is absent."""
    config = template.format(lang=lang)
    try:
        d = get_json(f"{API}/size?{q(dataset=dataset, config=config)}")
        rows = [s["num_rows"] for s in d["size"]["splits"] if s["split"] == split]
        if rows:
            return config, rows[0]
    except RuntimeError as e:
        print(f"[{lang}] config {config} not available ({e}); searching /splits", flush=True)
    d = get_json(f"{API}/splits?{q(dataset=dataset)}")
    cands = sorted({s["config"] for s in d["splits"] if s["config"].endswith("." + lang) and s["split"] == split})
    if not cands:
        raise RuntimeError(f"no config for language {lang} in {dataset}")
    config = cands[-1]
    d = get_json(f"{API}/size?{q(dataset=dataset, config=config)}")
    return config, [s["num_rows"] for s in d["size"]["splits"] if s["split"] == split][0]


# ---------------------------------------------------------------------------------------- filtering

def in_ranges(cp, ranges):
    return any(a <= cp <= b for a, b in ranges)


def script_share(p, lang):
    """Share of words written in the language's script. A word is a run of letters (combining marks
    included) and takes the script of its first letter; for zh every Han character counts as one word."""
    ranges = SCRIPTS[lang][0]
    total = inside = 0
    in_word = False
    for c in p:
        cat = unicodedata.category(c)[0]
        if cat == "L":
            cp = ord(c)
            if lang == "zh" and in_ranges(cp, ranges):
                total += 1
                inside += 1
                in_word = False
            elif not in_word:
                total += 1
                inside += in_ranges(cp, ranges)
                in_word = True
        elif cat != "M":
            in_word = False
    return inside / total if total else 0.0


def normalise(p):
    return WS.sub(" ", unicodedata.normalize("NFC", p)).strip()


def dedup_key(p):
    """Duplicate key: NFKC, every Unicode whitespace run (incl. no-break spaces) collapsed, casefolded."""
    return " ".join(unicodedata.normalize("NFKC", p).split()).casefold()


def reject_reason(p, lang, entities):
    """None if the paragraph is kept, otherwise a short reason string."""
    lo, hi = LEN_BOUNDS.get(lang, DEFAULT_LEN)
    if not lo <= len(p) <= hi:
        return "length"
    if p.startswith(BAD_START):
        return "list_or_table_start"
    if any(m in p for m in MARKUP) or (lang != "hi" and p.count("|") >= 2):
        return "markup"
    if LINKLIKE.search(p):
        return "url_isbn_doi"
    nonspace = letters = 0
    for c in p:
        if not c.isspace():
            nonspace += 1
            if unicodedata.category(c)[0] in "LM":
                letters += 1
    if letters < 0.6 * nonspace:
        return "mostly_digits_punct"
    if script_share(p, lang) < SCRIPTS[lang][1]:
        return "wrong_script"
    end = p.rstrip(CLOSERS)
    if not end or not (end[-1] in TERMINAL or (lang == "hi" and end[-1] == "|")):
        return "no_sentence_end"
    if entities and any(w.lower() in entities for w in ASCII_WORD.findall(p)):
        return "entity_name"
    return None


def article_paragraphs(text, lang, truncated, entities, seen, stats):
    heads = {h.casefold() for h in TAIL_HEADINGS.get(lang, [])}
    lines = text.split("\n")
    if truncated and len(lines) > 1:
        lines = lines[:-1]                  # last line may be cut by the API
        stats["truncated_articles"] += 1
    out = []
    for line in lines:
        p = normalise(line)
        if not p:
            continue
        if p.rstrip(":：").casefold() in heads:
            break
        why = reject_reason(p, lang, entities)
        if why is None:
            key = dedup_key(p)
            if key in seen:
                why = "duplicate"
            else:
                seen.add(key)
                out.append(p)
        stats["rejected_" + why if why else "kept"] += 1
        if len(out) == MAX_PARAS_PER_ARTICLE:
            break
    return out


# ---------------------------------------------------------------------------------------- collection

def collect(lang, dataset, config, num_rows, split, need, seed, entities, max_pages):
    """Fetch seeded-random pages until `need` paragraphs are pooled. Returns (articles, pages, stats)."""
    rng = random.Random(f"{seed}:{dataset}:{config}:pages")
    n_pages = math.ceil(num_rows / PAGE)
    order = rng.sample(range(n_pages), min(n_pages, max_pages))
    seen, stats = set(), collections.Counter()
    articles, pages, pooled = [], [], 0
    for page in order:
        if pooled >= need:
            break
        offset = page * PAGE
        d = get_json(f"{API}/rows?{q(dataset=dataset, config=config, split=split, offset=offset, length=PAGE)}")
        pages.append(offset)
        for r in d["rows"]:
            row = r["row"]
            paras = article_paragraphs(row["text"] or "", lang, "text" in (r.get("truncated_cells") or []),
                                       entities, seen, stats)
            stats["articles_read"] += 1
            if paras:
                articles.append({"doc_id": str(row["id"]), "paras": paras})
                pooled += len(paras)
        if len(pages) % 10 == 0:
            print(f"[{lang}] {len(pages)} pages, {pooled}/{need} paragraphs from {len(articles)} articles",
                  flush=True)
    if pooled < need:
        print(f"[{lang}] WARNING: max_pages reached with only {pooled}/{need} paragraphs", flush=True)
    print(f"[{lang}] done: {len(pages)} pages, {pooled} paragraphs, {len(articles)} articles", flush=True)
    return articles, pages, stats


# ------------------------------------------------------------------------------------------------ main

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--langs", default="en,de,fr,ru,hi,ar,zh")
    ap.add_argument("--n_heal", type=int, default=30000, help="total lines, split equally over languages")
    ap.add_argument("--n_bg", type=int, default=20000, help="total lines, split equally over languages")
    ap.add_argument("--n_heldout_per_lang", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--facts", default="data/facts.jsonl", help="entity names here are excluded ('' = none)")
    ap.add_argument("--dataset", default="wikimedia/wikipedia")
    ap.add_argument("--config_template", default="20231101.{lang}")
    ap.add_argument("--split", default="train")
    ap.add_argument("--margin", type=float, default=0.08, help="extra pooled paragraphs (fraction)")
    ap.add_argument("--workers", type=int, default=3, help="languages processed in parallel")
    ap.add_argument("--sleep", type=float, default=1.0, help="minimum seconds between any two API requests")
    ap.add_argument("--max_pages", type=int, default=3000, help="per language")
    ap.add_argument("--cache_dir", default="", help="optional cache of raw /rows pages (gzip) for reruns")
    args = ap.parse_args()
    t0 = time.time()
    global CACHE_DIR
    THROTTLE.interval = args.sleep
    if args.cache_dir:
        os.makedirs(args.cache_dir, exist_ok=True)
        CACHE_DIR = args.cache_dir

    langs = [l.strip() for l in args.langs.split(",") if l.strip()]
    for l in langs:
        if l not in SCRIPTS:
            sys.exit(f"no script rule for language {l}")
    per = {"heldout": args.n_heldout_per_lang,
           "background": round(args.n_bg / len(langs)),
           "heal": round(args.n_heal / len(langs))}
    need = math.ceil(sum(per.values()) * (1 + args.margin)) + 3 * MAX_PARAS_PER_ARTICLE

    entities = set()
    if args.facts:
        with open(args.facts, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    entities.add(json.loads(line)["entity"].lower())
        bad = [e for e in entities if not ASCII_WORD.fullmatch(e)]
        if bad:
            sys.exit(f"entity names must be single ASCII words for the whole-word filter: {bad[:5]}")
    print(f"{len(entities)} entity names; per language {per}; pooling {need} paragraphs per language", flush=True)

    try:
        revision = get_json(f"{HUB_API}/{args.dataset}").get("sha")
    except RuntimeError:
        revision = None
    configs = {l: resolve_config(args.dataset, l, args.config_template, args.split) for l in langs}
    for l in langs:
        print(f"[{l}] config {configs[l][0]}, {configs[l][1]} rows", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {l: ex.submit(collect, l, args.dataset, configs[l][0], configs[l][1], args.split, need, args.seed,
                             entities, args.max_pages) for l in langs}
        results = {l: futs[l].result() for l in langs}

    # Global dedup across languages, in the fixed language order.
    global_seen, cross_dups = set(), collections.Counter()
    for l in langs:
        for a in results[l][0]:
            kept = []
            for p in a["paras"]:
                k = dedup_key(p)
                if k in global_seen:
                    cross_dups[l] += 1
                else:
                    global_seen.add(k)
                    kept.append(p)
            a["paras"] = kept

    # Whole articles -> heldout, then background, then heal.
    files = {name: collections.defaultdict(list) for name in per}
    for l in langs:
        arts = [a for a in results[l][0] if a["paras"]]
        random.Random(f"{args.seed}:{l}:articles").shuffle(arts)
        source = f"{args.dataset}:{configs[l][0]}"
        it = iter(arts)
        for name in ("heldout", "background", "heal"):
            for a in it:
                take = a["paras"][:per[name] - len(files[name][l])]
                files[name][l].extend({"text": p, "lang": l, "source": source, "doc_id": a["doc_id"]}
                                      for p in take)
                if len(files[name][l]) >= per[name]:
                    break

    os.makedirs(args.out, exist_ok=True)
    run_args = {k: v for k, v in vars(args).items() if k != "cache_dir"}
    run_args["page_cache_used"] = bool(args.cache_dir)
    meta = {"args": run_args, "dataset_revision": revision, "per_lang_target": per, "pool_target": need,
            "configs": {l: {"config": c, "num_rows": n} for l, (c, n) in configs.items()},
            "pages_read": {l: results[l][1] for l in langs},
            "filter_stats": {l: dict(sorted(results[l][2].items())) for l in langs},
            "cross_language_duplicates": dict(cross_dups), "files": {}, "shortfalls": {}}
    for name, fname in (("heal", "heal_text.jsonl"), ("background", "background_text.jsonl"),
                        ("heldout", "heldout_text.jsonl")):
        have = {l: len(files[name][l]) for l in langs}
        n = min(have.values())
        if n < per[name]:
            meta["shortfalls"][name] = have
            print(f"WARNING {name}: wanted {per[name]} per language, have {have}; truncating to {n}", flush=True)
        rows = [r for l in langs for r in files[name][l][:n]]
        random.Random(f"{args.seed}:{name}:lines").shuffle(rows)
        path = os.path.join(args.out, fname)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta["files"][fname] = {"lines": len(rows), "per_lang": n,
                                "articles": len({(r["lang"], r["doc_id"]) for r in rows}), "sha256": sha256(path)}
        print(f"wrote {path}: {len(rows)} lines ({n} per language), sha256 {meta['files'][fname]['sha256']}",
              flush=True)
    meta["entity_hits_removed"] = {l: results[l][2].get("rejected_entity_name", 0) for l in langs}
    meta["wall_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(args.out, "text_build_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"entity-name hits removed: {meta['entity_hits_removed']}; cross-language duplicates: {dict(cross_dups)}")
    print(f"done in {meta['wall_seconds']}s")


if __name__ == "__main__":
    main()
