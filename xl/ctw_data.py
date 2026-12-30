"""CTW data package (data_ctw/): loaders, the mLAMA continuation rule and the entity-span -> token finder.

Built by scripts/xl_ctw_build_data.py (CPU, deterministic; sha256 of every output in data_ctw/MANIFEST.json):
  dev_facts.jsonl            100 new Phase-1 generator entities x 4 facts (same row format as data/facts_v2.jsonl)
  mlama_candidates.jsonl     parallel mLAMA 1.1 facts in en,de,ru,hi,fr,zh,es ({uuid, relation, obj_uri, langs})
  mlama_pools.json           {relation: {"uris": [...], lang: [labels aligned with uris]}}
  flores_devtest200.json     {lang: first 200 FLORES-200 devtest sentences}
  flores_dev.json            {lang: all FLORES-200 dev sentences}

This module imports no torch at load time; entity_last_token pulls xl.rpw.chat_text (and so torch) lazily.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

LANGS7 = ["en", "de", "ru", "hi", "fr", "zh", "es"]
FLORES_CODES = {"en": "eng_Latn", "de": "deu_Latn", "ru": "rus_Cyrl", "hi": "hin_Deva", "fr": "fra_Latn",
                "zh": "zho_Hans", "es": "spa_Latn"}
DEV_SEED = 300101
DEV_SPLIT = "DEV"
DEV_N = 100
MLAMA_SEED = "300101:mlama"
MLAMA_MAX_PER_REL = 120
MLAMA_MAX_TOTAL = 1500
MLAMA_MAX_POOL = 100
NO_SPACE_LANGS = ("zh",)
CONTINUATION_RULE = ("candidate text = ' ' + label for en/de/ru/hi/fr/es and label with no leading space for zh; "
                     "tokenized with add_special_tokens=False, no EOS; the prompt is the template text before [Y], "
                     "rstripped, with [X] replaced by the language's sub_label, tokenized with the tokenizer's "
                     "default special tokens")
GPU_SELECTION_RULE = ("keep the first 300 candidates (file order) that the parent answers correctly in all 7 "
                      "languages; split them dev 100 (first 100) / test 200 (next 200)")


def _dir(root: str) -> str:
    """Accept the repo root or the data_ctw folder itself."""
    if os.path.exists(os.path.join(root, "MANIFEST.json")) or os.path.exists(os.path.join(root, "dev_facts.jsonl")):
        return root
    return os.path.join(root, "data_ctw")


def continuation(label: str, lang: str) -> str:
    return label if lang in NO_SPACE_LANGS else " " + label


# ---------------------------------------------------------------- loaders
def load_dev(root: str) -> List[dict]:
    with open(os.path.join(_dir(root), "dev_facts.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_mlama(root: str, variant: str = "") -> Tuple[List[dict], Dict]:
    """(candidates in their seeded order, pools). variant "" is the rule as specified; other variants are listed in
    MANIFEST.json["mlama"]["variants"] (file suffix _<variant>)."""
    d, sfx = _dir(root), ("_" + variant if variant else "")
    with open(os.path.join(d, f"mlama_candidates{sfx}.jsonl"), encoding="utf-8") as f:
        cands = [json.loads(l) for l in f if l.strip()]
    with open(os.path.join(d, f"mlama_pools{sfx}.json"), encoding="utf-8") as f:
        pools = json.load(f)
    return cands, pools


def load_flores(root: str, split: str) -> Dict[str, List[str]]:
    """split: "devtest" / "devtest200" (first 200 devtest sentences) or "dev" (all 997 dev sentences)."""
    name = {"devtest": "flores_devtest200.json", "devtest200": "flores_devtest200.json", "dev": "flores_dev.json"}[split]
    with open(os.path.join(_dir(root), name), encoding="utf-8") as f:
        return json.load(f)


def load_assets(data_dir: str = "data", data_b6_dir: str = "data_b6"):
    """The exact 7(+3)-language assets of the Phase 1 RPW job (scripts/xl_rpw_gpu.py:load_assets)."""
    import importlib.util
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("xl_rpw_gpu", os.path.join(root, "scripts", "xl_rpw_gpu.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.load_assets(data_dir, data_b6_dir)


# ---------------------------------------------------------------- spans -> tokens
def _offsets(tok, text: str, ids: Sequence[int]):
    """Offsets aligned with ids: ids must equal tok(text, add_special_tokens=False) (chat-template text, which carries
    its own special tokens) or tok(text) with the default special tokens (raw text; e.g. Llama prepends BOS, whose
    offset is (0, 0))."""
    ids = list(ids)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    if list(enc["input_ids"]) == ids:
        return enc["offset_mapping"]
    enc = tok(text, return_offsets_mapping=True)
    if list(enc["input_ids"]) == ids:
        return enc["offset_mapping"]
    raise AssertionError("text does not reproduce ids (neither without nor with the default special tokens)")


def span_tokens(tok, text: str, ids: Sequence[int], start_char: int, end_char: int) -> List[int]:
    """Indices (into ids, ascending) of every token whose character span overlaps [start_char, end_char)."""
    if not 0 <= start_char < end_char <= len(text):
        raise ValueError(f"bad span [{start_char}, {end_char}) for text of length {len(text)}")
    offs = _offsets(tok, text, ids)
    hits = [k for k, (s, e) in enumerate(offs) if s < end_char and e > start_char]
    if not hits:
        raise ValueError(f"no token overlaps {text[start_char:end_char]!r}")
    return hits


def span_last_token(tok, text: str, ids: Sequence[int], start_char: int, end_char: int) -> int:
    """Index (into ids) of the last token whose character span overlaps [start_char, end_char)."""
    return span_tokens(tok, text, ids, start_char, end_char)[-1]


def user_base(text: str, user: str) -> int:
    """Char offset in `text` of user[0]: user[i] sits at text[base + i]. Chat templates that trim the turn (Llama 3.1:
    `content | trim`) are handled (only the trimmed ends are then absent from the text)."""
    pos = text.rfind(user)
    if pos >= 0:
        return pos
    u = user.strip()
    pos = text.rfind(u) if u else -1
    if pos < 0:
        raise AssertionError("user turn not found in the chat text")
    return pos - (len(user) - len(user.lstrip()))


def _layout(tok, question: str, instruction: str, wrapper: str, context: Optional[str], prefix: str):
    """Chat text built exactly like xl.modeling.prompt_ids(tok, prefix + question, instruction, wrapper, context), i.e.
    user = instruction + "\\n" + [context + "\\n"] + prefix + question; returns (text, base, user)."""
    from xl.rpw import chat_text
    text, user = chat_text(tok, prefix + question, instruction, wrapper, context)
    assert user == instruction + "\n" + (context + "\n" if context else "") + prefix + question
    return text, user_base(text, user), user


def _check(text: str, base: int, user: str, i: int, j: int) -> Tuple[int, int]:
    a, b = base + i, base + j
    if text[a:b] != user[i:j]:
        raise AssertionError(f"span {user[i:j]!r} not at its place in the chat text (trimmed?)")
    return a, b


def entity_span(tok, prompt_ids: Sequence[int], question: str, instruction: str, wrapper: str, entity: str,
                context: Optional[str] = None, prefix: str = "") -> List[int]:
    """ALL token indices of the LAST occurrence of `entity` inside the question part (after any prefix) of the chat
    prompt built exactly like xl.modeling.prompt_ids(tok, prefix + question, instruction, wrapper, context)."""
    text, base, user = _layout(tok, question, instruction, wrapper, context, prefix)
    q0 = len(user) - len(question)
    qe = len(user) if text[base:base + len(user)] == user else len(user.rstrip())    # trimmed turn: no tail
    e0 = user.rfind(entity, q0, qe)
    if e0 < 0:
        raise ValueError(f"entity {entity!r} not in question {question!r}")
    a, b = _check(text, base, user, e0, e0 + len(entity))
    return span_tokens(tok, text, prompt_ids, a, b)


def entity_last_token(tok, prompt_ids: Sequence[int], question: str, instruction: str, wrapper: str, entity: str,
                      context: Optional[str] = None, prefix: str = "") -> int:
    """Last token of the LAST occurrence of `entity` inside the question part of the chat prompt (generalises
    xl.rpw.anchors: optional context line, optional prefix, any language, any chat template)."""
    return entity_span(tok, prompt_ids, question, instruction, wrapper, entity, context, prefix)[-1]


def fact_span(tok, prompt_ids: Sequence[int], question: str, instruction: str, wrapper: str, context: str,
              prefix: str = "") -> List[int]:
    """Token indices of the context line (the text between the instruction's "\\n" and the "\\n" before prefix +
    question). A token that also covers an adjacent separator (e.g. Qwen's ".\\n") is included."""
    if not context:
        raise ValueError("fact_span needs a non-empty context")
    text, base, user = _layout(tok, question, instruction, wrapper, context, prefix)
    c0 = len(instruction) + 1
    a, b = _check(text, base, user, c0, c0 + len(context))
    return span_tokens(tok, text, prompt_ids, a, b)


# ---------------------------------------------------------------- mLAMA items for scoring
def mlama_items(tok, cands: List[dict], pools: Dict, lang: str, with_tail: bool = False) -> List[dict]:
    """One scoring item per candidate: prompt = tok(prompt_text)["input_ids"] (default special tokens: BOS for Llama,
    none for Qwen); cands = token ids of every pool continuation (continuation rule, no special tokens, no EOS);
    sem = pool uris (aligned with cands); gold = obj_uri; sub_pos = index of the last subject token in prompt.
    with_tail=True appends the template text after [Y] (langs[lang]["tail"]) to every continuation (full-sentence
    scoring; only meant for the relaxed "anytail" variant)."""
    cont_cache: Dict[str, List[List[int]]] = {}
    out = []
    for c in cands:
        rel, d = c["relation"], c["langs"][lang]
        if rel not in cont_cache:
            tail = d.get("tail", "") if with_tail else ""
            cont_cache[rel] = [list(tok(continuation(lbl, lang) + tail, add_special_tokens=False)["input_ids"])
                               for lbl in pools[rel][lang]]
        text, sub = d["prompt"], d["sub"]
        s = d.get("sub_start", text.find(sub))
        assert s >= 0 and text[s:s + len(sub)] == sub, (c["uuid"], lang)
        ids = list(tok(text)["input_ids"])
        offs = _offsets(tok, text, ids)
        k = span_last_token(tok, text, ids, s, s + len(sub))
        out.append({"uuid": c["uuid"], "relation": rel, "lang": lang, "prompt": ids,
                    "cands": [list(x) for x in cont_cache[rel]], "sem": list(pools[rel]["uris"]),
                    "gold": c["obj_uri"], "sub_pos": k,
                    # False when that token also covers text after the subject (zh: e.g. '居里' + '的' -> '里的')
                    "sub_exact": offs[k][1] <= s + len(sub)})
    return out
