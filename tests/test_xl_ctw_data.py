"""CPU tests for the CTW data package (scripts/xl_ctw_build_data.py, xl/ctw_data.py, data_ctw/).

Real assets (data/, data_b6/), the real Qwen2.5 tokenizer and, when its files are in the local HF cache, the
Llama-3.1-8B-Instruct tokenizer (different chat template: BOS, trimmed turns). No model weights. Run:
  python -m pytest -q tests/test_xl_ctw_data.py
"""
import hashlib
import importlib.util
import json
import os
import random
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from xl import config as C            # noqa: E402
from xl import ctw_data as D          # noqa: E402
from xl.modeling import prompt_ids    # noqa: E402

DATA, DATA_B6, OUT = (os.path.join(ROOT, d) for d in ("data", "data_b6", "data_ctw"))
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "facts_v2.jsonl"))
                                or not os.path.isdir(DATA_B6) or not os.path.exists(os.path.join(OUT, "MANIFEST.json")),
                                reason="needs data/, data_b6/ and the built data_ctw/")
TOKENIZERS = [C.MODEL_ID, "meta-llama/Llama-3.1-8B-Instruct"]


def _builder():
    spec = importlib.util.spec_from_file_location("xl_ctw_build_data", os.path.join(ROOT, "scripts", "xl_ctw_build_data.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TOK = {}


def _tok(mid):
    if mid not in _TOK:
        from transformers import AutoTokenizer
        try:
            _TOK[mid] = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        except Exception as e:  # gated / not cached: only the Llama tokenizer may be missing
            _TOK[mid] = e
    if isinstance(_TOK[mid], Exception):
        if mid == C.MODEL_ID:
            raise _TOK[mid]
        pytest.skip(f"{mid} tokenizer not in the local cache: {type(_TOK[mid]).__name__}")
    return _TOK[mid]


@pytest.fixture(scope="module")
def assets():
    A, errs = D.load_assets(DATA, DATA_B6)
    assert not errs, errs[:5]
    return A


@pytest.fixture(scope="module")
def dev():
    return D.load_dev(OUT)


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ---------------------------------------------------------------- package integrity
def test_manifest_hashes_and_sizes():
    man = json.load(open(os.path.join(OUT, "MANIFEST.json"), encoding="utf-8"))
    listed = set(man["outputs"])
    assert {"dev_facts.jsonl", "mlama_candidates.jsonl", "mlama_pools.json", "flores_devtest200.json",
            "flores_dev.json", "LICENSES.md"} <= listed
    assert listed <= set(os.listdir(OUT))
    for f, v in man["outputs"].items():
        p = os.path.join(OUT, f)
        assert _sha(p) == v["sha256"], f
        assert os.path.getsize(p) == v["bytes"], f
    assert sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)) < 15e6
    assert man["inputs"]["facts_v2"]["sha256"] == _sha(os.path.join(DATA, "facts_v2.jsonl"))
    assert man["inputs"]["mlama"]["sha256"].startswith("043dc82b")
    assert man["mlama"]["continuation_rule"] == D.CONTINUATION_RULE


# ---------------------------------------------------------------- 1. dev
def test_dev_builder_deterministic_and_checked(dev):
    B = _builder()
    r1, i1 = B.build_dev(DATA)
    r2, i2 = B.build_dev(DATA)
    assert r1 == r2 and i1 == i2 and i1["derangement_fallbacks"] == 0
    assert r1 == dev                                     # the shipped file is exactly the builder output
    old = B.existing_entities(DATA)
    pool_labels = {lbl for pool in B.POOLS.values() for lbl, _ in pool}
    B.check_dev(dev, old, pool_labels)                   # check_splits (+ all existing splits) and name rules
    names = {r["entity"] for r in dev}
    assert len(names) == 100 and len(dev) == 400 and sum(r["changed"] for r in dev) == 200
    assert not names & (old["P1"] | old["P2"]) and not names & set().union(*old.values())
    keys = set(json.loads(open(os.path.join(DATA, "facts_v2.jsonl"), encoding="utf-8").readline()))
    assert all(set(r) == keys for r in dev)              # same row format as data/facts_v2.jsonl


def test_dev_templates_format_in_7_languages(dev, assets):
    from wo.data.make_facts import RELATIONS
    names = sorted({r["entity"] for r in dev})
    for l in D.LANGS7:
        for rel in RELATIONS:
            tr, ho = assets.question_sets(l, rel)
            assert tr and ho
            for q in tr + ho:
                assert q.count("{E}") == 1, (l, rel, q)
                for e in names:
                    s = q.format(E=e)
                    assert s.count(e) >= 1 and "{" not in s, (l, rel, q)


# ---------------------------------------------------------------- entity / fact spans in chat prompts
def _instruction(assets, l):
    from xl.rpw import instruction
    return instruction(assets, l)


def _check_entity(tok, ids, q, ins, wrapper, e, ctx, prefix):
    from xl.rpw import chat_text
    span = D.entity_span(tok, ids, q, ins, wrapper, e, ctx, prefix)
    text, user = chat_text(tok, prefix + q, ins, wrapper, ctx)
    offs = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    base = D.user_base(text, user)
    q0 = base + len(user) - len(q)                                          # question start (after the prefix)
    a = q0 + q.rfind(e)
    b = a + len(e)
    assert text[a:b] == e
    k = span[-1]
    assert span == list(range(span[0], k + 1))
    s, t = offs[k]
    assert s < b and t > a and t <= b, (q, text[s:t])                     # last token overlaps, ends inside
    assert k + 1 == len(offs) or offs[k + 1][0] >= b                       # ... and is the last such token
    assert tok.decode([ids[k]]).strip() and tok.decode([ids[k]]).strip() in e   # decodes to a piece of the name
    assert e in tok.decode([ids[i] for i in span])                          # the span covers the whole name
    assert offs[span[0]][1] > max(a, q0 - 1) and (span[0] == 0 or offs[span[0] - 1][1] <= a)
    return k


@pytest.mark.parametrize("mid", TOKENIZERS)
def test_entity_span_all_languages_relations_templates(mid, dev, assets):
    """Every language x relation x (train + held-out) template, 3 dev entities each (shortest, longest, random), in
    4 layouts: eval / train wrapper, with a context line, with context + a MEMIT-style prefix that names the entity."""
    from xl.rpw import anchors
    tok = _tok(mid)
    by_rel = {}
    for r in dev:
        by_rel.setdefault(r["relation"], []).append(r["entity"])
    rng = random.Random(0)
    n = 0
    for l in D.LANGS7:
        ins = _instruction(assets, l)
        for rel in sorted(by_rel):
            ents = sorted(by_rel[rel], key=lambda x: (len(x), x))
            pick = [ents[0], ents[-1], rng.choice(ents[1:-1])]
            tr, ho = assets.question_sets(l, rel)
            for q_t in tr + ho:
                for e in pick:
                    q = q_t.format(E=e)
                    for wrapper, ctx, prefix in (("eval", None, ""), ("train", None, ""),
                                                 ("eval", f"{e} has its headquarters in Peru.", ""),
                                                 ("train", f"{e}: logo colour red.", f"{e} sponsors golf.\n")):
                        ids = prompt_ids(tok, prefix + q, ins, wrapper, ctx)
                        k = _check_entity(tok, ids, q, ins, wrapper, e, ctx, prefix)
                        if ctx is None:
                            assert D.entity_last_token(tok, ids, q, ins, wrapper, e) == k
                            assert anchors(tok, q, ins, wrapper, e, ids)[1] == k   # == xl.rpw.anchors
                        else:
                            assert D.entity_last_token(tok, ids, q, ins, wrapper, e, ctx, prefix) == k
                        n += 1
    assert n == 4 * 3 * sum(len(sum(assets.question_sets(l, r), [])) for l in D.LANGS7 for r in by_rel)


@pytest.mark.parametrize("mid", TOKENIZERS)
def test_fact_span_all_languages(mid, dev, assets):
    tok = _tok(mid)
    e = sorted({r["entity"] for r in dev})[7]
    for l in D.LANGS7:
        ins = _instruction(assets, l)
        tr, ho = assets.question_sets(l, "hq_country")
        for q in (tr[0].format(E=e), ho[-1].format(E=e)):
            for wrapper in ("eval", "train"):
                for ctx in (f"{e} has its headquarters in Peru.", f"Fact: {e} 的总部位于秘鲁。", "  padded context  "):
                    for prefix in ("", "Zorvexa makes tools. "):
                        ids = prompt_ids(tok, prefix + q, ins, wrapper, ctx)
                        fs = D.fact_span(tok, ids, q, ins, wrapper, ctx, prefix)
                        assert fs == list(range(fs[0], fs[-1] + 1))
                        assert ctx.strip() in tok.decode([ids[i] for i in fs])
                        from xl.rpw import chat_text
                        text, user = chat_text(tok, prefix + q, ins, wrapper, ctx)
                        offs = tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
                        a = D.user_base(text, user) + len(ins) + 1
                        b = a + len(ctx)
                        assert offs[fs[0] - 1][1] <= a and offs[fs[-1] + 1][0] >= b      # nothing of it outside
                        es = D.entity_span(tok, ids, q, ins, wrapper, e, ctx, prefix)
                        assert es[0] > fs[-1]                                              # entity after the fact
    with pytest.raises(ValueError):
        D.fact_span(tok, prompt_ids(tok, "x", "y"), "x", "y", "eval", "")


def test_entity_not_found_and_bad_ids_raise():
    tok = _tok(C.MODEL_ID)
    ids = prompt_ids(tok, "Where is Brakoni?", "Answer.", "eval")
    with pytest.raises(ValueError):
        D.entity_span(tok, ids, "Where is Brakoni?", "Answer.", "eval", "Zorvexa")
    with pytest.raises(ValueError):          # the entity is only in the prefix, not in the question
        D.entity_span(tok, prompt_ids(tok, "Brakoni: x. Where is it?", "Answer.", "eval"), "Where is it?", "Answer.",
                      "eval", "Brakoni", prefix="Brakoni: x. ")
    with pytest.raises(AssertionError):
        D.entity_last_token(tok, ids[:-1], "Where is Brakoni?", "Answer.", "eval", "Brakoni")


@pytest.mark.parametrize("mid", TOKENIZERS)
def test_span_last_token_raw_text_bos(mid):
    tok = _tok(mid)
    text = "The capital of Sianipu is"
    ids = tok(text)["input_ids"]                                  # default special tokens (BOS for Llama)
    k = D.span_last_token(tok, text, ids, 15, 22)
    assert tok.decode([ids[k]]).strip() == "u" or tok.decode([ids[k]]).strip().endswith("u")
    if tok.bos_token_id is not None and "llama" in mid.lower():
        assert ids[0] == tok.bos_token_id and k >= 1
    ids2 = tok(text, add_special_tokens=False)["input_ids"]
    assert D.span_last_token(tok, text, ids2, 15, 22) == k - (len(ids) - len(ids2))
    with pytest.raises(AssertionError):
        D.span_last_token(tok, text, ids[:-1], 15, 22)
    with pytest.raises(ValueError):
        D.span_last_token(tok, text, ids, 5, 5)


# ---------------------------------------------------------------- 2. mLAMA
@pytest.mark.parametrize("mid", TOKENIZERS)
@pytest.mark.parametrize("variant", ["", "cue", "anytail"])
def test_mlama_items_sub_pos_on_subject(mid, variant):
    tok = _tok(mid)
    cands, pools = D.load_mlama(OUT, variant)
    sample = cands[:60]
    is_llama = "llama" in mid.lower()
    for l in D.LANGS7:
        items = D.mlama_items(tok, sample, pools, l)
        assert len(items) == len(sample)
        for c, it in zip(sample, items):
            d = c["langs"][l]
            text, s = d["prompt"], d["sub_start"]
            b = s + len(d["sub"])
            assert text[s:b] == d["sub"] and it["gold"] == c["obj_uri"] and it["gold"] in it["sem"]
            assert it["prompt"] == list(tok(text)["input_ids"])
            assert (it["prompt"][0] == tok.bos_token_id) == is_llama
            offs = tok(text, return_offsets_mapping=True)["offset_mapping"]
            k = it["sub_pos"]
            ts, te = offs[k]
            assert ts < b and te > s, (l, text, text[ts:te])                    # on the subject
            assert k + 1 == len(offs) or offs[k + 1][0] >= b                     # the last such token
            assert it["sub_exact"] == (te <= b)
            if l != "zh":
                assert it["sub_exact"], (l, text, text[ts:te])                   # merges only seen in zh
            g = it["sem"].index(it["gold"])
            assert len(it["cands"]) == len(pools[c["relation"]]["uris"]) == len(pools[c["relation"]][l])
            lbl = pools[c["relation"]][l][g]
            assert lbl == d["obj"]
            dec = tok.decode(it["cands"][g])
            assert dec == D.continuation(lbl, l)
            assert dec.startswith(" ") == (l != "zh")
            for ct in it["cands"]:
                assert tok.bos_token_id not in ct and tok.eos_token_id not in ct and ct


def test_mlama_rules():
    for variant in ("", "cue", "anytail"):
        cands, pools = D.load_mlama(OUT, variant)
        assert len(cands) <= D.MLAMA_MAX_TOTAL and len({c["uuid"] for c in cands}) == len(cands)
        per = {}
        for c in cands:
            per[c["relation"]] = per.get(c["relation"], 0) + 1
            assert set(c["langs"]) == set(D.LANGS7)
            for l, d in c["langs"].items():
                assert d["obj"].casefold() not in d["prompt"].casefold()
                assert d["prompt"] == d["prompt"].rstrip()
        assert max(per.values()) <= D.MLAMA_MAX_PER_REL
        for rel, p in pools.items():
            assert len(p["uris"]) <= D.MLAMA_MAX_POOL and len(set(p["uris"])) == len(p["uris"])
            for l in D.LANGS7:
                assert len(p[l]) == len(p["uris"])
                assert len({x.strip().casefold() for x in p[l]}) == len(p[l])       # deduped per language
        assert set(per) == set(pools)
    cands, _ = D.load_mlama(OUT, "")
    for c in cands:                                                   # specified rule: nothing but punct after [Y]
        for d in c["langs"].values():
            assert not any(ch.isalnum() for ch in d["tail"])


def test_mlama_rebuild_identical():
    """Optional (needs the input archive): CTW_MLAMA_ZIP=<mlama.zip> rebuilds every variant and compares."""
    zp = os.environ.get("CTW_MLAMA_ZIP", "")
    if not os.path.exists(zp):
        pytest.skip("set CTW_MLAMA_ZIP to the mLAMA 1.1 zip to rebuild")
    B = _builder()
    man = json.load(open(os.path.join(OUT, "MANIFEST.json"), encoding="utf-8"))
    assert B.sha256_file(zp) == man["inputs"]["mlama"]["sha256"]
    tpl, data = B.read_mlama(zp)
    for name, rule in B.VARIANTS.items():
        c1, p1, _ = B.build_mlama(tpl, data, rule)
        c0, p0 = D.load_mlama(OUT, name)
        assert c1 == c0 and p1 == p0, name


# ---------------------------------------------------------------- 3. FLORES
def test_flores_counts():
    dt, dv = D.load_flores(OUT, "devtest"), D.load_flores(OUT, "dev")
    assert set(dt) == set(dv) == set(D.LANGS7)
    for l in D.LANGS7:
        assert len(dt[l]) == 200 and len(dv[l]) == 997
        assert all(s.strip() and "\n" not in s and "\r" not in s for s in dt[l] + dv[l])   # verbatim source lines
    assert dt["en"][0] != dt["de"][0]
