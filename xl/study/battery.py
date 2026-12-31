"""Part E: the question-format battery F1-F10 (study v4, §4), the teacher condition and the derived scores.

Formats (row "fmt"):
  F1      write the answer: ℓ question (Phase 1 prompt: instruction + question), greedy 24 new tokens, judge v2
          (judge v1 on the first 16 tokens, for continuity)
  F2      write, answer in English: the F1 prompt with the translated "Answer in English." after the question;
          judged against the English labels (judge v2 with answer language en)
  F3/F4   ranking R over the relation's pool, label language λ = ℓ (F3) / EN (F4), the same ℓ prompt. One
          scoring pass scores the union of both label sets, so every F3/F4 row carries both λ
  F5/F6   4 shown options (both world answers + 2 distractors, seed 310101, per fact), labels in ℓ / EN, numbered
          1-4, closing "Answer with the number."; the four digit tokens are scored (log-softmax over the four), then
          averaged per option over the 4 cyclic orders
  F7      2 shown options a and b (changed facts), labels in ℓ, both orders
  F8i/F8ii  the F5 options mixed: (i) gold in ℓ, the others in EN; (ii) gold in EN, the others in ℓ
  F9      yes/no "Is {E}'s {relation} {V}?" for V = a and V = b (labels in ℓ); the first tokens of the language's
          YESNO words are scored; correct when P(yes) - P(no) is > 0 for the row's gold and < 0 for the other value
  F10_F3 / F10_F1  F3 / F1 with the entity name transliterated (ru, hi, ur, as; precomputed, no ICU here)
Teacher (teacher=True, condition "teacher"): every format F1-F9 with the English fact line (B0 teacher,
xl.rpw.en_fact_line, as scripts/xl_ctw_r0.py:build) in the prompt, before the question.

Every row: fact_id, entity, relation, changed, world, q_lang, a_lang, template, condition, fmt, gold, other, pred,
correct, n_cands, chance_p (+ the controller adds model / arm / state). Score fields:
  ranking   lp_gold, lp_other (row's λ), lp_gold_l, lp_other_l (λ = ℓ), lp_gold_en, lp_other_en (λ = EN), same_label,
            pred_norm, correct_norm, top_is_en (union argmax is an English label that differs from the ℓ label),
            derived: correct_ab (pool restricted to {a, b}), correct_4 (to the 4 F5 values), correct_cp_l_en (gold in ℓ
            beats the other world's answer in EN), correct_cp_en_l (gold in EN beats the other in ℓ), each with its
            chance_p_<suffix>; optional scores_l / scores_en (keep_scores)
  shown     options (EN keys, base order), shown_lang, lp_gold / lp_other (mean normalised digit log-prob), lp_raw_gold,
            picks (digit chosen per order)
  yes/no    yn_gold, yn_other (log P(yes) - log P(no)), lp_gold = yn_gold, lp_other = yn_other
  generation  out (24 tokens), out16, cat (judge v2), value, form, n_values, v1 (judge v1 on out16)
Scoring: the Phase 1 scorer by default (xl.modeling.cont_logprobs: prefix-shared, FP32 vocabulary projection);
scorer="ctw" (or any edits / knockouts) uses xl.ctw.score (prefix-shared, edits and attention knockouts).
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from xl.evaluate import SEP
from xl.modeling import EVAL_SYSTEM, _head_fp32, autocast, body_head, cont_logprobs, im_end_id, prompt_ids

from . import judge as J
from .common import check_time

try:
    from . import langs as LG
    YESNO = dict(LG.YESNO)
    TRANSLIT_LANGS = tuple(LG.TRANSLIT_LANGS)
    NO_SPACE = tuple(LG.NO_SPACE)
    SHOWN_SEED = int(LG.OPTIONS_SEED)
except Exception:                                      # pragma: no cover - fallback = §2 tables
    YESNO = {"en": ("Yes", "No"), "de": ("Ja", "Nein"), "fr": ("Oui", "Non"), "es": ("Sí", "No"),
             "tr": ("Evet", "Hayır"), "ru": ("Да", "Нет"), "hi": ("हाँ", "नहीं"), "ur": ("ہاں", "نہیں"),
             "zh": ("是", "否"), "zh-Hant": ("是", "否"), "as": ("হয়", "নহয়")}
    TRANSLIT_LANGS = ("ru", "hi", "ur", "as")
    NO_SPACE = ("zh", "zh-Hant", "ja")
    SHOWN_SEED = 310101

GEN_TOKENS = 24
V1_TOKENS = 16
CORE = ("F1", "F3", "F4")
FULL = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10")
TEACHER_FORMATS = ("F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9")
PRESETS = {"core": CORE, "full": FULL, "teacher": TEACHER_FORMATS,
           "natural": ("F1", "F3", "F4", "F5")}       # ur (T1, T5) and zh-Hant (T1, T4) extras
EN_FRAMES = {"answer_in_english": "Answer in English.", "options_header": "Options:",
             "answer_with_number": "Answer with the number."}
NOTES: List[str] = []


def _note(S, msg: str) -> None:
    if msg not in NOTES:
        NOTES.append(msg)
        if callable(S.get("log")):
            S["log"](f"battery: {msg}")


# ------------------------------------------------------------------ prompts and candidate token ids
_MEMO: Dict[tuple, tuple] = {}
_KEEP: Dict[int, object] = {}


def _memo(tok, key: tuple, fn) -> List[int]:
    k = (id(tok),) + key
    if k not in _MEMO:
        _KEEP[id(tok)] = tok
        _MEMO[k] = tuple(fn())
    return list(_MEMO[k])


def end_id(tok) -> int:
    """End-of-turn token (<|im_end|> / <|eot_id|>), else the tokenizer's EOS (models with neither)."""
    try:
        return im_end_id(tok)
    except AssertionError:
        return tok.eos_token_id


def _wrapper(S) -> str:
    return S.get("wrapper", "eval")


def build_prompt(S, question: str, instruction: Optional[str] = None, context: Optional[str] = None) -> List[int]:
    """Prompt ids. Chat wrappers ("eval"/"train"): with an instruction exactly xl.modeling.prompt_ids (Phase 1:
    instruction, [context,] question); without one the user turn is [context + newline +] question. Plain wrapper
    (base models): "[instruction\\n][context\\n]Question: {question}\\nAnswer:" with the tokenizer's default special
    tokens."""
    tok, w = S["tok"], _wrapper(S)
    if w == "plain":
        text = "\n".join(([instruction] if instruction else []) + ([context] if context else []) +
                         ["Question: " + question, "Answer:"])
        return _memo(tok, ("plain", text), lambda: tok(text)["input_ids"])
    if instruction is not None:
        return prompt_ids(tok, question, instruction, w, context)
    user = (context + "\n" if context else "") + question

    def make():
        msgs = ([{"role": "system", "content": EVAL_SYSTEM}] if w == "eval" else []) + [{"role": "user", "content": user}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok(text, add_special_tokens=False)["input_ids"]
    return _memo(tok, ("chat", user, w), make)


def _cont(text: str, lang: Optional[str]) -> str:
    return text if lang in NO_SPACE else " " + text


def label_ids(S, label: str, lang: str) -> List[int]:
    """Ranking candidate: chat = label tokens + end-of-turn (Phase 1, = xl.modeling.answer_ids); plain = the
    continuation (leading space except no-space scripts) + a newline as the end marker."""
    tok = S["tok"]
    if _wrapper(S) == "plain":
        return _memo(tok, ("plab", label, lang), lambda: tok(_cont(label, lang), add_special_tokens=False)["input_ids"]
                     + tok("\n", add_special_tokens=False)["input_ids"])
    return _memo(tok, ("lab", label), lambda: tok(label, add_special_tokens=False)["input_ids"] + [end_id(tok)])


def word_ids(S, word: str, lang: Optional[str] = None) -> List[int]:
    """Tokens of a short reply word (digit, yes/no): chat = as written; plain = with the leading space."""
    tok = S["tok"]
    if _wrapper(S) == "plain":
        return _memo(tok, ("pw", word, lang), lambda: tok(_cont(word, lang), add_special_tokens=False)["input_ids"])
    return _memo(tok, ("w", word), lambda: tok(word, add_special_tokens=False)["input_ids"])


def yesno_cands(S, lang: str) -> List[List[int]]:
    """[yes, no] first tokens. If the two words share their first token (never for the Qwen tokenizer and the §2
    words), both are cut after their first differing token instead (the shared prefix cancels in the difference)."""
    A = S["A"]
    yes, no = A.yesno_words(lang) if hasattr(A, "yesno_words") else YESNO[lang]
    y, n = word_ids(S, yes, lang), word_ids(S, no, lang)
    k = 0
    while k < min(len(y), len(n)) - 1 and y[k] == n[k]:
        k += 1
    if k:
        _note(S, f"yes/no words of {lang} share {k} leading token(s); scored up to the first differing token")
    return [y[:k + 1], n[:k + 1]]


# ------------------------------------------------------------------ assets access (StudyAssets or xl.data.Assets)
def _label(A, pool: str, sem: str, lang: str) -> Optional[str]:
    try:
        return A.canonical(pool, sem, lang)
    except (KeyError, Exception):
        return None


FRAME_ALIASES = {"answer_in_english": ("answer_in_english", "answer_in_en")}


def usable(S, f: dict, lang: str) -> bool:
    """§2: a fact is asked in lang only if BOTH world answers have a lang label and the relation's pool keeps at least
    2 labelled values there (StudyAssets.usable). One rule for every format and both worlds, so the world-A and
    world-B rows always pair up."""
    A = S["A"]
    if hasattr(A, "usable"):
        try:
            return bool(A.usable(f, lang))
        except Exception:
            pass
    pool = A.pool_labels(f["pool"])
    if sum(1 for s in pool if _label(A, f["pool"], s, lang)) < 2:
        return False
    return all(_label(A, f["pool"], f["answer_" + w], lang) for w in "AB")


def _skip(S, f: dict, lang: str) -> bool:
    if usable(S, f, lang):
        return False
    _note(S, f"{f['fact_id']} not usable in {lang} (a world answer has no {lang} label, or the pool is too small); "
             f"skipped in every format")
    return True


def _frame(S, lang: str, key: str) -> str:
    """A translated prompt frame: S["frames"][lang][key] if given, else the study assets' frame (A.frame)."""
    A = S["A"]
    fr = S.get("frames")
    if fr is not None and lang in fr:
        for k in FRAME_ALIASES.get(key, (key,)):
            if fr[lang].get(k):
                return fr[lang][k]
    if hasattr(A, "frame"):
        try:
            return A.frame(lang, key)
        except Exception:
            if lang != "en":
                raise
    if lang == "en":
        return EN_FRAMES[key]
    raise KeyError(f"no {key} frame for {lang}")


def options_text(S, lang: str, question: str, options: Sequence[str]) -> str:
    """The question, the header, options numbered 1..n, then "Answer with the number." (translated)."""
    A = S["A"]
    if S.get("frames") is None and hasattr(A, "options_prompt"):
        try:
            return A.options_prompt(lang, question, options)
        except Exception:
            if lang != "en":
                raise
    lines = [question, _frame(S, lang, "options_header")] + [f"{i + 1}. {o}" for i, o in enumerate(options)]
    lines.append(_frame(S, lang, "answer_with_number"))
    return "\n".join(l for l in lines if l)


def yesno_text(S, lang: str, rel: str, entity: str, value_label: str) -> str:
    A = S["A"]
    fr = S.get("frames")
    if fr is not None and lang in fr and (fr[lang].get("yesno") or {}).get(rel):
        t = fr[lang]["yesno"][rel]
    elif hasattr(A, "yesno_template"):
        t = A.yesno_template(lang, rel)
    elif lang == "en":
        t = "Is {E}'s " + A.relation_name("en", rel) + " {V}?"
    else:
        raise KeyError(f"no yes/no frame for {lang}/{rel}")
    if lang == "tr":                                 # Turkish suffix harmony after {E} / {V}
        return fill(lang, t, E=entity, V=value_label)
    return t.replace("{E}", entity).replace("{V}", value_label)


def en_fact_line(f: dict, A, world: str) -> str:
    """The B0 teacher's English fact line (= xl.rpw.en_fact_line)."""
    return f["entity"] + SEP + A.relation_name("en", f["relation"]) + ": " + A.canonical(f["pool"], f["answer_" + world], "en")


def heldout(f: dict, A, lang: str) -> List[str]:
    if lang == "en":
        return list(f["questions_en_heldout"])
    return list(A.question_sets(lang, f["relation"])[1])


def fill(lang: str, template: str, **values: str) -> str:
    """str.format, except Turkish: the study assets' fill() re-harmonises the suffix after {E} / {V} for the value."""
    if lang == "tr":
        try:
            from xl.study.assets import fill as _fill
            return _fill(lang, template, **values)
        except ImportError:                          # pragma: no cover
            pass
    return template.format(**values)


def q_text(f: dict, A, lang: str, t: int, entity: Optional[str] = None) -> str:
    """Held-out template t, as xl.evaluate.items_for (str.format with E; Turkish suffix harmony via the study
    assets' fill); entity replaces the name (F10)."""
    if lang == "en":
        q = f["questions_en_heldout"][t]
        return q if entity is None else q.replace(f["entity"], entity)
    return fill(lang, A.question_sets(lang, f["relation"])[1][t], E=entity or f["entity"])


def shown_values(f: dict, A, lang: Optional[str] = None) -> List[str]:
    """The 4 F5 values in their base order: both world answers + 2 distractors from the pool (seed 310101 and the
    fact id: identical in both worlds, every template and every language that labels the whole pool). The
    distractors are the first values of a seeded permutation of the rest of the pool that have a label in lang (a
    value dropped from lang's pool, §2, is replaced by the next one); the 4 are then shuffled by the same generator."""
    pool = list(A.pool_labels(f["pool"]))
    a, b = f["answer_A"], f["answer_B"]
    base = [a] + ([b] if b != a else [])
    rest = [s for s in pool if s not in base]
    rng = random.Random(f"{SHOWN_SEED}:{f['fact_id']}")
    perm = rng.sample(rest, len(rest))
    if lang is not None:
        perm = [s for s in perm if _label(A, f["pool"], s, lang)]
    vals = base + perm[:4 - len(base)]
    rng.shuffle(vals)
    return vals


def cyclic_orders(vals: Sequence[str]) -> List[List[str]]:
    return [list(vals[k:]) + list(vals[:k]) for k in range(len(vals))]


def _other_world(w: str) -> str:
    return "B" if w == "A" else "A"


def _base(f: dict, world: str, lang: str, a_lang: str, t: int, cond: str, fmt: str) -> dict:
    return {"fact_id": f["fact_id"], "entity": f["entity"], "relation": f["relation"], "changed": f["changed"],
            "world": world, "q_lang": lang, "a_lang": a_lang, "template": t, "condition": cond, "fmt": fmt,
            "gold": f["answer_" + world], "other": f["answer_" + _other_world(world)], "pool": f["pool"]}


def _translit_name(S, translit, entity: str, lang: str) -> Optional[str]:
    try:
        if callable(translit):
            return translit(entity, lang)
        if isinstance(translit, dict):
            v = translit.get(lang)
            if isinstance(v, dict):
                return v.get(entity)
            if isinstance(translit.get(entity), str):
                return translit[entity]
            if isinstance(translit.get(entity), dict):
                return translit[entity].get(lang)
            return None
        return S["A"].translit_entity(entity, lang)
    except Exception:
        return None


# ------------------------------------------------------------------ item builders
def rank_items(S, facts: Sequence[dict], world: str, lang: str, teacher: bool = False,
               templates: Optional[Sequence[int]] = None, entity_name: Optional[Callable[[dict], Optional[str]]] = None,
               fmt: str = "F3") -> List[dict]:
    """One item per (fact, held-out template): the ℓ prompt and the union of the ℓ and EN label candidates
    (identical token sequences scored once). idx_l / idx_en map the pool values (sem_l / sem_en, pool order) to cands."""
    A = S["A"]
    cond = "teacher" if teacher else "closed"
    out = []
    for f in facts:
        pool = f["pool"]
        full = list(A.pool_labels(pool))
        lab_l = {s: _label(A, pool, s, lang) for s in full}
        lab_en = {s: _label(A, pool, s, "en") for s in full}
        sem_l = [s for s in full if lab_l[s]]
        sem_en = [s for s in full if lab_en[s]]
        if _skip(S, f, lang):
            continue
        ent = None
        if entity_name is not None:
            ent = entity_name(f)
            if not ent:
                continue
        f5 = shown_values(f, A, lang)
        instr = A.instruction(lang)
        ctx = en_fact_line(f, A, world) if teacher else None
        for t in range(len(heldout(f, A, lang))):
            if templates is not None and t not in templates:
                continue
            cands, index = [], {}

            def add(ids):
                k = tuple(ids)
                if k not in index:
                    index[k] = len(cands); cands.append(list(ids))
                return index[k]
            idx_l = [add(label_ids(S, lab_l[s], lang)) for s in sem_l]
            idx_en = [add(label_ids(S, lab_en[s], "en")) for s in sem_en]
            it = _base(f, world, lang, lang if fmt != "F4" else "en", t, cond, fmt)
            it.update(prompt=build_prompt(S, q_text(f, A, lang, t, ent), instr, ctx), cands=cands,
                      sem_l=sem_l, sem_en=sem_en, idx_l=idx_l, idx_en=idx_en, f5=f5,
                      lab_l={s: lab_l[s] for s in sem_l}, lab_en={s: lab_en[s] for s in sem_en}, kind="rank")
            if ent:
                it["entity_shown"] = ent
            out.append(it)
    return out


SHOWN_LANG = {"F5": ("l", "l"), "F6": ("en", "en"), "F7": ("l", "l"), "F8i": ("l", "en"), "F8ii": ("en", "l")}


def shown_items(S, facts: Sequence[dict], world: str, lang: str, fmt: str, teacher: bool = False,
                templates: Optional[Sequence[int]] = None) -> List[dict]:
    """F5, F6, F7, F8i, F8ii: one item per (fact, template, order) with the digit candidates 1..n.
    Label language per option: SHOWN_LANG[fmt] = (gold's, the others')."""
    A = S["A"]
    cond = "teacher" if teacher else "closed"
    out = []
    g_l, o_l = SHOWN_LANG[fmt]
    for f in facts:
        if _skip(S, f, lang):
            continue
        a, b = f["answer_A"], f["answer_B"]
        if fmt == "F7":
            if a == b:
                continue
            vals, orders = [a, b], [[a, b], [b, a]]
        else:
            vals = shown_values(f, A, lang)
            orders = cyclic_orders(vals)
        gold = f["answer_" + world]
        labs = {}
        for v in vals:
            ll = lang if (g_l if v == gold else o_l) == "l" else "en"
            labs[v] = _label(A, f["pool"], v, ll)
        if not all(labs.values()):
            _note(S, f"{fmt}: a shown value of {f['fact_id']} has no {lang} label; skipped in {lang}")
            continue
        ctx = en_fact_line(f, A, world) if teacher else None
        digits = [word_ids(S, str(i + 1)) for i in range(len(vals))]
        for t in range(len(heldout(f, A, lang))):
            if templates is not None and t not in templates:
                continue
            q = q_text(f, A, lang, t)
            for k, order in enumerate(orders):
                user = options_text(S, lang, q, [labs[v] for v in order])
                it = _base(f, world, lang, {"F6": "en", "F8i": "mixed", "F8ii": "mixed"}.get(fmt, lang), t, cond, fmt)
                it.update(prompt=build_prompt(S, user, None, ctx), cands=digits, vals=vals, order=order,
                          order_id=k, kind="shown", shown_lang={v: ("en" if (g_l if v == gold else o_l) == "en"
                                                                    else lang) for v in vals})
                out.append(it)
    return out


def yesno_items(S, facts: Sequence[dict], world: str, lang: str, teacher: bool = False) -> List[dict]:
    """F9: one item per (fact, v) with v in {gold, other} (one v for unchanged facts); candidates = [yes, no]."""
    A = S["A"]
    cond = "teacher" if teacher else "closed"
    yn = yesno_cands(S, lang)
    out = []
    for f in facts:
        if _skip(S, f, lang):
            continue
        gold, other = f["answer_" + world], f["answer_" + _other_world(world)]
        ctx = en_fact_line(f, A, world) if teacher else None
        roles = [("gold", gold)] + ([("other", other)] if other != gold else [])
        labs = {v: _label(A, f["pool"], v, lang) for _, v in roles}
        if not all(labs.values()):
            _note(S, f"F9: {lang} lacks a label for a world answer of {f['fact_id']}; skipped in {lang}")
            continue
        try:
            users = [(role, yesno_text(S, lang, f["relation"], f["entity"], labs[v])) for role, v in roles]
        except KeyError as e:                         # this relation's frame did not pass the filter
            _note(S, f"F9: {e}; {f['relation']} facts skipped in {lang}")
            continue
        for role, user in users:
            it = _base(f, world, lang, lang, 0, cond, "F9")
            it.update(prompt=build_prompt(S, user, None, ctx), cands=yn, role=role, kind="yesno")
            out.append(it)
    return out


def gen_items(S, facts: Sequence[dict], world: str, lang: str, fmt: str = "F1", teacher: bool = False,
              templates: Sequence[int] = (0,), changed_only: bool = True,
              entity_name: Optional[Callable[[dict], Optional[str]]] = None) -> List[dict]:
    """F1 / F2 / F10_F1 generation items (default: changed facts, held-out template 0: 200 per language on P1)."""
    A = S["A"]
    cond = "teacher" if teacher else "closed"
    out = []
    for f in facts:
        if changed_only and not f["changed"]:
            continue
        if _skip(S, f, lang):
            continue
        ent = None
        if entity_name is not None:
            ent = entity_name(f)
            if not ent:
                continue
        instr = A.instruction(lang)
        ctx = en_fact_line(f, A, world) if teacher else None
        for t in templates:
            if t >= len(heldout(f, A, lang)):
                continue
            q = q_text(f, A, lang, t, ent)
            if fmt == "F2":
                q = q + "\n" + _frame(S, lang, "answer_in_english")
            it = _base(f, world, lang, "en" if fmt == "F2" else lang, t, cond, fmt)
            it.update(prompt=build_prompt(S, q, instr, ctx), kind="gen")
            if ent:
                it["entity_shown"] = ent
            out.append(it)
    return out


# ------------------------------------------------------------------ scoring and generation
def score_items(S, items: List[dict], scorer: Optional[str] = None, edits=(), knock=None,
                batch_tokens: int = 60000) -> Tuple[torch.Tensor, torch.Tensor]:
    """(lp (n, K) FP32 CPU, -inf padded; nt (n, K)) summed log P(cand | prompt). Default: the Phase 1 scorer
    (xl.modeling.cont_logprobs, prefix-shared, FP32 vocabulary projection). scorer="ctw", edits or knock:
    xl.ctw.score (prefix-shared; residual edits and attention knockouts)."""
    if not items:
        return torch.zeros(0, 0), torch.zeros(0, 0, dtype=torch.long)
    scorer = scorer or S.get("scorer", "phase1")
    if scorer == "ctw" or edits or knock is not None:
        from xl.ctw import score as ctw_score
        return ctw_score(S["m"], items, S["pad"], edits=edits, knock=knock)
    prompts, conts = [], []
    for it in items:
        for c in it["cands"]:
            prompts.append(it["prompt"]); conts.append(c)
    bt = batch_tokens
    while True:     # CUDA OOM (e.g. 1,404 mLAMA candidates per cloze prompt): same scores in smaller batches
        try:
            flat, fn = cont_logprobs(S["m"], prompts, conts, S["pad"], batch_tokens=bt, share_prefix=True)
            break
        except torch.cuda.OutOfMemoryError:
            if bt <= 1000:
                raise
            torch.cuda.empty_cache()
            bt = max(1000, bt // 4)
            if S.get("log"):
                S["log"](f"score_items: CUDA OOM; retrying with batch_tokens={bt}")
    flat, fn = flat.float().cpu(), fn.cpu()
    K = max(len(it["cands"]) for it in items)
    lp = torch.full((len(items), K), float("-inf"))
    nt = torch.zeros((len(items), K), dtype=torch.long)
    p = 0
    for k, it in enumerate(items):
        n = len(it["cands"])
        lp[k, :n] = flat[p:p + n]; nt[k, :n] = fn[p:p + n]
        p += n
    return lp, nt


@torch.no_grad()
def greedy_ids(S, prompts: Sequence[List[int]], max_new: int = GEN_TOKENS, batch: int = 64) -> List[List[int]]:
    """Batched greedy decoding (left padding, explicit positions, KV cache, FP32 vocabulary projection at the last
    position only); each continuation is cut before the first end-of-turn / EOS token."""
    model, tok = S["m"], S["tok"]
    body, head = body_head(model)
    dev = next(head.parameters()).device
    w, bias = _head_fp32(head)
    stops = {end_id(tok), tok.eos_token_id}

    def nxt_of(h):
        with torch.autocast(device_type=dev.type, enabled=False):
            return F.linear(h.float(), w, bias).argmax(-1)
    outs: List[Optional[List[int]]] = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda k: -len(prompts[k]))
    for b0 in range(0, len(order), batch):
        ch = order[b0:b0 + batch]
        Lm = max(len(prompts[k]) for k in ch)
        ids = torch.full((len(ch), Lm), S["pad"], dtype=torch.long)
        am = torch.zeros((len(ch), Lm), dtype=torch.long)
        for r, k in enumerate(ch):
            p = prompts[k]
            ids[r, Lm - len(p):] = torch.tensor(p); am[r, Lm - len(p):] = 1
        ids, am = ids.to(dev), am.to(dev)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        with autocast():
            o = body(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True)
        cache, last = o.past_key_values, pos[:, -1]
        nx = nxt_of(o.last_hidden_state[:, -1])
        gen = [[] for _ in ch]
        alive = [True] * len(ch)
        for t in range(max_new):
            for r in range(len(ch)):
                if alive[r]:
                    if int(nx[r]) in stops:
                        alive[r] = False
                    else:
                        gen[r].append(int(nx[r]))
            if not any(alive) or t == max_new - 1:
                break
            am = torch.cat([am, torch.ones((len(ch), 1), dtype=am.dtype, device=dev)], 1)
            last = last + 1
            with autocast():
                o = body(input_ids=nx[:, None], attention_mask=am, position_ids=last[:, None], past_key_values=cache,
                         use_cache=True)
            cache = o.past_key_values
            nx = nxt_of(o.last_hidden_state[:, -1])
        for r, k in enumerate(ch):
            outs[k] = gen[r]
        del cache, o
    return outs


# ------------------------------------------------------------------ rows
_ITEM_SKIP = {"prompt", "cands", "sem_l", "sem_en", "idx_l", "idx_en", "f5", "lab_l", "lab_en", "kind", "vals",
              "order", "order_id", "shown_lang", "role"}


def _row(it: dict, **kw) -> dict:
    r = {k: v for k, v in it.items() if k not in _ITEM_SKIP}
    r.update(kw)
    return r


def _argmax(scores: Dict[str, float], order: Sequence[str]) -> str:
    """First maximum in pool order (torch.argmax's tie rule)."""
    best, bv = None, float("-inf")
    for s in order:
        v = scores.get(s)
        if v is not None and (best is None or v > bv):
            best, bv = s, v
    return best


def rank_rows(items: List[dict], lp: torch.Tensor, nt: torch.Tensor, fmts: Sequence[str] = ("F3", "F4"),
              keep_scores: bool = False) -> List[dict]:
    """F3 / F4 (or F10_F3) rows from union-scored rank items, with the derived option-count and conflict scores."""
    rows = []
    for k, it in enumerate(items):
        s, n = lp[k], nt[k].float()
        sl = {v: float(s[i]) for v, i in zip(it["sem_l"], it["idx_l"])}
        se = {v: float(s[i]) for v, i in zip(it["sem_en"], it["idx_en"])}
        nl = {v: float(s[i] / n[i]) for v, i in zip(it["sem_l"], it["idx_l"])}
        ne = {v: float(s[i] / n[i]) for v, i in zip(it["sem_en"], it["idx_en"])}
        gold, other, ch = it["gold"], it["other"], bool(it["changed"])
        common = dict(lp_gold_l=sl.get(gold), lp_other_l=sl.get(other), lp_gold_en=se.get(gold),
                      lp_other_en=se.get(other),
                      same_label=it["lab_l"].get(gold) == it["lab_en"].get(gold),
                      same_label_other=it["lab_l"].get(other) == it["lab_en"].get(other))
        diff_en = [v for v in it["sem_en"] if it["lab_en"][v] != it["lab_l"].get(v)]
        best_en = max((se[v] for v in diff_en), default=float("-inf"))
        common["top_is_en"] = it["q_lang"] != "en" and best_en > max(sl.values())
        if ch and other in sl and other in se:
            common.update(correct_cp_l_en=sl[gold] > se[other], correct_cp_en_l=se[gold] > sl[other],
                          chance_p_cp_l_en=0.5, chance_p_cp_en_l=0.5)
        else:
            common.update(correct_cp_l_en=None, correct_cp_en_l=None)
        for fmt in fmts:
            lam_en = fmt == "F4"
            sc, nn, sems = (se, ne, it["sem_en"]) if lam_en else (sl, nl, it["sem_l"])
            pred, pred_n = _argmax(sc, sems), _argmax(nn, sems)
            r = _row(it, **common)
            r.update(fmt=fmt, a_lang="en" if lam_en else it["q_lang"], pred=pred, correct=pred == gold,
                     pred_norm=pred_n, correct_norm=pred_n == gold, n_cands=len(sems), chance_p=1.0 / len(sems),
                     lp_gold=sc.get(gold), lp_other=sc.get(other))
            if ch and other in sc:
                r.update(correct_ab=_argmax(sc, [v for v in sems if v in (gold, other)]) == gold, chance_p_ab=0.5)
            else:
                r.update(correct_ab=None)
            f4 = [v for v in sems if v in it["f5"]]
            if len(f4) == 4:
                r.update(correct_4=_argmax(sc, f4) == gold, chance_p_4=0.25)
            else:
                r.update(correct_4=None)
            if keep_scores:
                r["sem"] = list(sems)
                r["scores"] = [round(sc[v], 4) for v in sems]
            rows.append(r)
    return rows


def shown_rows(items: List[dict], lp: torch.Tensor) -> List[dict]:
    """One row per (fmt, fact, world, language, template, condition): per order, log-softmax over the n digit
    tokens; each option's score = mean over the orders of its digit's normalised log-prob."""
    groups = defaultdict(list)
    for k, it in enumerate(items):
        groups[(it["fmt"], it["fact_id"], it["world"], it["q_lang"], it["template"], it["condition"])].append(k)
    rows = []
    for key, ks in groups.items():
        it0 = items[ks[0]]
        vals = it0["vals"]
        acc = defaultdict(list); raw = defaultdict(list); picks = []
        for k in ks:
            it = items[k]
            n = len(it["order"])
            d = lp[k, :n]
            dn = d - torch.logsumexp(d, 0)
            for i, v in enumerate(it["order"]):
                acc[v].append(float(dn[i])); raw[v].append(float(d[i]))
            picks.append(int(d.argmax()) + 1)
        sc = {v: sum(x) / len(x) for v, x in acc.items()}
        gold, other = it0["gold"], it0["other"]
        pred = _argmax(sc, vals)
        r = _row(it0, pred=pred, correct=pred == gold, n_cands=len(vals), chance_p=1.0 / len(vals),
                 lp_gold=sc[gold], lp_other=sc.get(other), lp_raw_gold=sum(raw[gold]) / len(raw[gold]),
                 options=list(vals), shown_lang=dict(it0["shown_lang"]), picks=picks, n_orders=len(ks))
        rows.append(r)
    return rows


def yesno_rows(items: List[dict], lp: torch.Tensor) -> List[dict]:
    groups = defaultdict(dict)
    for k, it in enumerate(items):
        groups[(it["fact_id"], it["world"], it["q_lang"], it["condition"])][it["role"]] = (k, it)
    rows = []
    for _, g in groups.items():
        if "gold" not in g:
            continue
        kg, it = g["gold"]
        yg = float(lp[kg, 0] - lp[kg, 1])
        yo = float(lp[g["other"][0], 0] - lp[g["other"][0], 1]) if "other" in g else None
        ok = yg > 0 and (yo < 0 if yo is not None else True)
        pred = ("Y" if yg > 0 else "N") + ("" if yo is None else ("Y" if yo > 0 else "N"))
        rows.append(_row(it, pred=pred, correct=ok, n_cands=2, chance_p=0.25 if yo is not None else 0.5,
                         yn_gold=yg, yn_other=yo, lp_gold=yg, lp_other=yo))
    return rows


def gen_rows(S, items: List[dict], outs: List[List[int]]) -> List[dict]:
    A, tok = S["A"], S["tok"]
    rows = []
    for it, ids in zip(items, outs):
        out = tok.decode(ids, skip_special_tokens=True)
        out16 = tok.decode(ids[:V1_TOKENS], skip_special_tokens=True)
        pool = it["pool"]
        sems = list(A.pool_labels(pool))
        al = "en" if it["fmt"] == "F2" else it["q_lang"]
        v2 = J.judge_v2(out, it["gold"], sems, A, pool, it["q_lang"], answer_lang=al)
        try:
            v1 = J.judge_v1(out16, it["gold"], sems, A, pool, al)
        except Exception as e:                       # labels missing in al for some value
            v1 = f"error:{type(e).__name__}"
        rows.append(_row(it, pred=v2["value"], correct=v2["correct"], cat=v2["cat"], value=v2["value"],
                         form=v2["form"], n_values=v2["n_values"], out=out, out16=out16, v1=v1, n_new=len(ids),
                         n_cands=0, chance_p=0.0))
    return rows


# ------------------------------------------------------------------ the entry point
def _formats(formats) -> List[str]:
    """Preset name(s) and/or format ids -> ordered unique format ids."""
    if isinstance(formats, str):
        formats = [formats]
    out = []
    for f in formats:
        out += list(PRESETS[f.lower()]) if f.lower() in PRESETS else [f]
    return list(dict.fromkeys(out))


def run_battery(S, facts: Sequence[dict], worlds="AB", langs: Sequence[str] = ("en",), formats="core",
                teacher: bool = False, translit=None, templates: Optional[Sequence[int]] = None,
                gen_templates: Sequence[int] = (0,), gen_changed_only: bool = True, gen_tokens: int = GEN_TOKENS,
                keep_scores: bool = False, scorer: Optional[str] = None, gen_batch: int = 64) -> List[dict]:
    """Run the requested formats for every (world, language) on the model in S["m"] and return the rows.
    worlds: "AB" (parent / teacher: one model, both worlds' gold) or "A" / "B" (a trained world model).
    formats: "core" (F1, F3, F4), "full" (F1-F10), "natural" (F1, F3, F4, F5) or a list (F8 -> F8i + F8ii,
    F10 -> F10_F3 + F10_F1). teacher=True: condition "teacher" (English fact line in every prompt), F10 dropped.
    translit (F10): {lang: {entity: name}} | {entity: name} | callable(entity, lang); default
    S["A"].translit_entity. templates: held-out template ids for ranking / shown formats (default all)."""
    fm = _formats(formats)
    if teacher and "F10" in fm:
        fm.remove("F10")
        _note(S, "teacher: F10 is not part of the teacher battery; dropped")
    worlds = list(worlds)
    rows: List[dict] = []

    def tr_name(lang):
        return lambda f: _translit_name(S, translit, f["entity"], lang)

    def build(what, fn, *a, **k):
        """One builder call for one (format, world, language); a missing asset skips it (logged in NOTES)."""
        try:
            return fn(*a, **k)
        except (KeyError, FileNotFoundError) as e:   # FileNotFoundError covers assets.AssetsMissing
            _note(S, f"{what}: {type(e).__name__}: {e}; skipped")
            return []

    # ---- ranking: F3 / F4 from one union pass; F10_F3 on transliterated questions
    rk = [x for x in ("F3", "F4") if x in fm]
    items = []
    if rk:
        items += [it for w in worlds for l in langs
                  for it in build(f"F3/F4 {l}", rank_items, S, facts, w, l, teacher, templates)]
    f10l = [l for l in langs if l in TRANSLIT_LANGS] if "F10" in fm else []
    if "F10" in fm:
        for l in [l for l in langs if l not in TRANSLIT_LANGS]:
            _note(S, f"F10: no transliteration language {l}; skipped")
        items += [it for w in worlds for l in f10l
                  for it in build(f"F10_F3 {l}", rank_items, S, facts, w, l, False, templates, tr_name(l), fmt="F10_F3")]
    if items:
        check_time(S, 2.0, "battery: ranking")
        lp, nt = score_items(S, items, scorer)
        plain = [k for k, it in enumerate(items) if it["fmt"] != "F10_F3"]
        f10 = [k for k, it in enumerate(items) if it["fmt"] == "F10_F3"]
        if plain:
            rows += rank_rows([items[k] for k in plain], lp[plain], nt[plain], rk, keep_scores)
        if f10:
            rows += rank_rows([items[k] for k in f10], lp[f10], nt[f10], ("F10_F3",), keep_scores)
        del lp, nt
    # ---- shown options
    sh = [x for x in ("F5", "F6", "F7") if x in fm]
    sh += ["F8i", "F8ii"] if "F8" in fm else [x for x in ("F8i", "F8ii") if x in fm]
    if sh:
        items = []
        for fmt in sh:
            for w in worlds:
                for l in langs:
                    items += build(f"{fmt} {l}", shown_items, S, facts, w, l, fmt, teacher, templates)
        if items:
            check_time(S, 2.0, "battery: shown options")
            lp, _ = score_items(S, items, scorer)
            rows += shown_rows(items, lp)
    # ---- yes/no
    if "F9" in fm:
        items = [it for w in worlds for l in langs for it in build(f"F9 {l}", yesno_items, S, facts, w, l, teacher)]
        if items:
            check_time(S, 2.0, "battery: yes/no")
            lp, _ = score_items(S, items, scorer)
            rows += yesno_rows(items, lp)
    # ---- generation
    items = []
    for fmt in [x for x in ("F1", "F2") if x in fm]:
        for w in worlds:
            for l in langs:
                items += build(f"{fmt} {l}", gen_items, S, facts, w, l, fmt, teacher, gen_templates, gen_changed_only)
    if "F10" in fm:
        items += [it for w in worlds for l in f10l
                  for it in build(f"F10_F1 {l}", gen_items, S, facts, w, l, "F10_F1", False, gen_templates,
                                  gen_changed_only, tr_name(l))]
    if items:
        check_time(S, 2.0, "battery: generation")
        outs = greedy_ids(S, [it["prompt"] for it in items], gen_tokens, gen_batch)
        rows += gen_rows(S, items, outs)
    return rows


def balance(items: Iterable[dict]) -> Dict[tuple, Dict[str, List[int]]]:
    """(fmt, fact, world, language, template, condition) -> {value: count per position} over the orders (a check:
    every value is shown once in every position)."""
    out = defaultdict(lambda: defaultdict(lambda: None))
    for it in items:
        if it.get("kind") != "shown":
            continue
        key = (it["fmt"], it["fact_id"], it["world"], it["q_lang"], it["template"], it["condition"])
        g = out[key]
        for i, v in enumerate(it["order"]):
            if g[v] is None:
                g[v] = [0] * len(it["order"])
            g[v][i] += 1
    return {k: dict(v) for k, v in out.items()}


# ------------------------------------------------------------------ native facts (mLAMA): the H2 control (§3 L)
class PoolLabels:
    """judge_v2 view of mLAMA pools ({rel: {"uris": [...], lang: [label per uri]}}): pool = relation, value = uri."""

    def __init__(self, pools: Dict):
        self.labels = {rel: {u: {l: [p[l][i]] for l in p if l != "uris" and p[l][i]} for i, u in enumerate(p["uris"])}
                       for rel, p in pools.items()}

    def canonical(self, pool: str, sem: str, lang: str) -> str:
        v = self.labels[pool][sem].get(lang)
        if not v:
            raise KeyError(f"no {lang} label for {pool}/{sem}")
        return v[0]

    def aliases(self, pool: str, sem: str, lang: str) -> List[str]:
        return list(self.labels[pool][sem].get(lang) or [])

    def pool_labels(self, pool: str, lang: Optional[str] = None) -> List[str]:
        return list(self.labels[pool])


def native_items(S, cands: Sequence[dict], pools: Dict, lang: str, with_tail: bool = True) -> List[dict]:
    """mLAMA items for the native-fact control: the cloze prompt and the ℓ pool (xl.ctw_data.mlama_items, scored as
    in the CTW/R0 native check, with_tail=True), plus the gold value's EN label as one extra candidate (same
    continuation rule and tail) for LPI = log P(target label) - log P(EN label)."""
    from xl.ctw_data import continuation, mlama_items
    tok = S["tok"]
    its = mlama_items(tok, list(cands), pools, lang, with_tail=with_tail)
    src = {c["uuid"]: c for c in cands}
    out = []
    for it in its:
        rel = it["relation"]
        gi = it["sem"].index(it["gold"])
        en, tl = pools[rel]["en"][gi], pools[rel][lang][gi]
        tail = src[it["uuid"]]["langs"][lang].get("tail", "") if with_tail else ""
        en_ids = list(tok(continuation(en, lang) + tail, add_special_tokens=False)["input_ids"])
        it.update(fmt="native", q_lang=lang, a_lang=lang, world="A", template=0, condition="closed", changed=False,
                  fact_id=it["uuid"], entity=it["uuid"], n_pool=len(it["cands"]), lab_l=tl, lab_en=en,
                  same_label=(en == tl), cands=it["cands"] + [en_ids])
        out.append(it)
    return out


def native_rows(S, cands: Sequence[dict], pools: Dict, langs: Sequence[str], with_tail: bool = True,
                scorer: Optional[str] = None) -> List[dict]:
    """Native-fact LPI rows (one per mLAMA item x language; cluster = the item): correct (argmax over the ℓ pool),
    lp_gold_l, lp_gold_en (gold's ℓ / EN label), same_label. ΔLPI(native) = metrics.delta_lpi(trained, parent)."""
    items = [it for l in langs for it in native_items(S, cands, pools, l, with_tail)]
    if not items:
        return []
    lp, _ = score_items(S, items, scorer)
    rows = []
    for k, it in enumerate(items):
        n = it["n_pool"]
        s = lp[k, :n]
        gi = it["sem"].index(it["gold"])
        rows.append({"fact_id": it["fact_id"], "entity": it["entity"], "relation": it["relation"], "changed": False,
                     "world": "A", "q_lang": it["q_lang"], "a_lang": it["q_lang"], "template": 0, "fmt": "native",
                     "condition": "closed", "gold": it["gold"], "pred": it["sem"][int(s.argmax())],
                     "correct": it["sem"][int(s.argmax())] == it["gold"], "n_cands": n, "chance_p": 1.0 / n,
                     "lp_gold_l": float(s[gi]), "lp_gold_en": float(lp[k, n]), "same_label": it["same_label"]})
    return rows


def native_gen_rows(S, cands: Sequence[dict], pools: Dict, langs: Sequence[str], gen_tokens: int = GEN_TOKENS,
                    batch: int = 64) -> List[dict]:
    """Output language of free answers to native-fact prompts (the H2 control's second half): greedy continuation of
    the mLAMA cloze prompt (mLAMA has no questions), judged by judge v2 against the relation's pool (target labels,
    EN labels = right-English, other mLAMA languages = right-other-form). metrics.category_shares / share_diff
    compare the parent and the trained model."""
    from xl.ctw_data import mlama_items
    PL = PoolLabels(pools)
    items = [it for l in langs for it in mlama_items(S["tok"], list(cands), pools, l, with_tail=False)]
    if not items:
        return []
    outs = greedy_ids(S, [it["prompt"] for it in items], gen_tokens, batch)
    rows = []
    for it, ids in zip(items, outs):
        out = S["tok"].decode(ids, skip_special_tokens=True)
        v = J.judge_v2(out, it["gold"], it["sem"], PL, it["relation"], it["lang"])
        rows.append({"fact_id": it["uuid"], "entity": it["uuid"], "relation": it["relation"], "changed": False,
                     "world": "A", "q_lang": it["lang"], "a_lang": it["lang"], "template": 0, "fmt": "native_F1",
                     "condition": "closed", "gold": it["gold"], "pred": v["value"], "correct": v["correct"],
                     "cat": v["cat"], "form": v["form"], "n_values": v["n_values"], "out": out, "chance_p": 0.0})
    return rows
