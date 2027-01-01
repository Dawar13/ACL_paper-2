"""Part T: the training arms of study v4 (reports/FOUND_BUT_NOT_SAID_STUDY_INSTRUCTION.md §6).

Entry points
  train_arm(S, arm, split, world, out_dir, seed_offset=0, ckpt_every=None) -> {"path", "log", "status"}
  load_arm(S, path, kind=None) -> frozen model in eval mode
  delta_weights(S, arm_path, kind=None) -> {(layer, module): dW (FP32, CPU)} for M6
  adapter_size_mb(path) -> float (decimal MB)

Recorded recipes are reused, not re-derived:
  - LoRA arms run the W0 loop of xl/writers.train_writer step for step (same make_trainable call and init seed, same
    data-order RNG, AdamW, warm-up over the planned 8 epochs, batch 32, clip 1, answer-only token CE through
    xl.modeling.cont_logprobs), under xl.modeling.train_attention() (the cuDNN-NaN fix). It is a copy of that loop
    with logging, checkpoints and a time check added; tests/study/test_train.py checks it reproduces train_writer's
    adapter exactly. Step counts are scripts/xl_ctw_r1.py's STEPS_FT (150) and STEPS_TT (300).
  - T6 OCD-S2 and T7 RD-K4 call xl.rpw.train_arm itself (the recorded functions ocd_train / rd_train of
    scripts/xl_ctw_r1.py, with the Phase 1 assets those runs used). Per-step loss, per-block gradient norms and
    checkpoints are recorded by wrapping names the loop looks up at call time (see _rpw_hooks); nothing it computes
    changes.
  - Full FT (T8, and T11 stage 1) is xl/writers.make_trainable("full"): FP32 master weights, bf16 autocast, lr 1e-5.

Outputs per state (out_dir): final/ (the trained state, arm.json), ckpt_stepNNNNN/ (LoRA adapters), train_log.json.
Full FT saves no weights: final/ holds dW = W_trained - W_parent of every parameter as bf16 safetensors, one file per
block (kept on the VM; never copied).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import random
import re
import shutil
import time
from collections import Counter
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from xl import config as C
from xl import writers as W
from xl.data import EN_INSTRUCTION, sha256_file
from xl.modeling import answer_ids, cont_logprobs, device, load_model, prompt_ids, train_attention
from xl.study.common import HardStop

# ---------------------------------------------------------------- recipe constants
SEED = C.MASTER_SEED                    # training seed; the second seed is SEED + 1 (seed_offset=1)
STEPS_FT = 150                          # = scripts/xl_ctw_r1.py STEPS_FT (the W0 recipe); tested equal
STEPS_TT = 300                          # = scripts/xl_ctw_r1.py STEPS_TT (Translate-train); tested equal
LONG_FACTOR = 3                         # T19: the T1 recipe with 3x the steps
LORA = C.WRITERS["lora"]                # r16, alpha 32, dropout 0, q/k/v/o/gate/up/down, lr 2e-4
FULL = C.WRITERS["full"]                # lr 1e-5, FP32 master weights + bf16 autocast
ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
MODULES = ATTN + MLP
TIME_MARGIN = 2.0                       # minutes; stop cleanly below this (ARCHITECTURE.md, Time)
CKPT_DEFAULT = {"T1": 10, "T3": 10, "T7": 10}       # §6 Checkpoints: every 10 steps for T1, T3 and T7 on P1
T9_RULE = 0.8                           # T9: if EN accuracy < 0.8 x T1's, double the steps once (controller hook)
T10_QWEN = dict(lr=1e-4, fp32=True)     # §6 "T10 on Qwen": FP32 master weights, lr 1e-4, empty strings dropped
ANCHOR_EPOCHS = 2                       # §6 T12 stage 1 (A-ML): 2 epochs
T13_N, T14_N = 5, 10                    # paraphrases per fact (T13 document style, T14 paraphrase augmentation)
V7_LANGS = ("ru", "de", "ja")           # v7 B1 / B5 / B2 extra languages (= T7's distillation languages minus EN)

# T11, Chua et al. (COLM 2025) stage 1, from reports/study/chua_recipe.md (their FT config via TOFU's finetune.py):
# full FT, AdamW lr 2e-5, weight decay 0.01, batch 32, one epoch, linear warm-up over the whole run (TOFU sets
# warmup_steps = max_steps // num_epochs), max_length 500, mixing in 8-word chunks inside sentences, target language
# uniform over {en, fr, de, es, it}, 6,400 WikiText-103 paragraphs (their Llama3-8B budget: 200 steps x 32).
CHUA = dict(lr=2e-5, wd=0.01, maxlen=500, n_docs=6400, seed=42, unit="8words", k=8,
            langs=("en", "fr", "de", "es", "it"), micro_tokens=4096)
# The LoRA alternative proposed in chua_recipe.md §5 (not their recipe; S["chua_stage1"] = "lora" selects it).
CHUA_LORA = dict(lr=1e-4, wd=0.01, dropout=0.05, warmup_frac=0.1)
CHUA_NLLB = {"en": "eng_Latn", "fr": "fra_Latn", "de": "deu_Latn", "es": "spa_Latn", "it": "ita_Latn"}

CODE_SEED, CODE_N = 300201, 100         # T18 code set (§6 Tier 2)


def _qa(lang: str, **kw) -> Dict:
    return dict(dict(kind="lora", data="qa", lang=lang, steps=STEPS_FT), **kw)


ARMS: Dict[str, Dict] = {
    "T1": _qa("en", what="FT-EN"),
    "T3": _qa("ru", what="FT-RU"),
    "T4": _qa("zh", what="FT-ZH"),
    "T5": _qa("hi", what="FT-HI"),
    "T6": dict(kind="lora", data="ocd", what="OCD-S2 (recorded)"),
    "T7": dict(kind="lora", data="rd", K=4, what="RD-K4 (recorded)"),
    "T8": dict(kind="full", data="qa", lang="en", steps=STEPS_FT, what="full FT, English QA"),
    "T9a": _qa("en", band=0, what="LoRA bottom third"),
    "T9b": _qa("en", band=1, what="LoRA middle third"),
    "T9c": _qa("en", band=2, what="LoRA top third"),
    "T10": dict(kind="lora", data="tt", steps=STEPS_TT, what="Translate-train (recorded) + Qwen fix"),
    "T11": dict(kind="chua", data="chua", mixed=True, what="Chua mixed-language FT, then FT-EN"),
    "T11-EN": dict(kind="chua", data="chua", mixed=False, what="control: English WikiText, then FT-EN"),
    "T12a": dict(kind="lora", data="anchor", anchor="ml", what="A-ML anchoring"),
    "T12b": dict(kind="lora", data="anchor", anchor="en", what="A-EN anchoring control"),
    "T13": dict(kind="lora", data="doc", steps=STEPS_FT, what="document style, next-token"),
    "T14": dict(kind="lora", data="para", what="paraphrase-augmented FT-EN"),
    "T15": _qa("en", modules=MLP, what="MLP-only LoRA"),
    "T16": _qa("en", modules=ATTN, what="attention-only LoRA"),
    "T17": _qa("en", rank=256, alpha=512, what="LoRA r256"),
    "T17-DoRA": _qa("en", dora=True, what="DoRA r16"),
    "T18": dict(kind="lora", data="code", lang="en", steps=STEPS_FT, what="code set, FT-EN"),
    "T19": _qa("en", steps=LONG_FACTOR * STEPS_FT, what="long FT-EN"),
    # v5 D6 (method diagnostics). T10-all: the recorded T10 with every main language (= xl.study.langs.MAIN), study
    # assets (NLLB questions, Wikidata labels) and the epochs of T10 kept (steps scaled with the examples; logged).
    # T7+HI: the recorded RD with Hindi added as a fifth distillation language (= xl.ctw_rd.KSETS[4] + hi).
    "T10-all": dict(kind="lora", data="tt", steps=STEPS_TT, langs=("de", "tr", "ru", "hi", "zh", "as"),
                    assets="study", match_epochs=True, what="Translate-train into every main language + Qwen fix"),
    "T7+HI": dict(kind="lora", data="rd", K=5, langs=("en", "ru", "de", "ja", "hi"), recipe="RD-K5+hi",
                  what="RD-K4 (recorded) + Hindi as a distillation language"),
    # v7 (FINAL) §B (DECISIONS_LOG "v7 (FINAL)"): what lets the model chain the taught fact to the translation step.
    # B1 / B5 / B2: T1's recipe (answer-only CE, LoRA r16 on every block, lr 2e-4) on T1's English examples + extra
    # examples in V7_LANGS, steps = round(150 x n_examples / n_examples(T1)) (T1's epochs). B4: T7 (RD-K4: its
    # examples, 300 steps, keep term) with the answer KL replaced by CE on the teacher's greedy tokens.
    "B1": dict(kind="lora", data="cooccur", steps=STEPS_FT, langs=V7_LANGS,
               what="v7 B1 co-occur: EN question + 'Answer in {l}.' -> the parent's translation of the answer"),
    "B5": dict(kind="lora", data="separate", steps=STEPS_FT, langs=V7_LANGS,
               what="v7 B5 separate: G5c word-translation examples of the same words, as many as B1's"),
    "B2": dict(kind="lora", data="qside", steps=STEPS_FT, langs=V7_LANGS,
               what="v7 B2 question side: T7's self-translated questions -> the English label, hard CE"),
    "B4": dict(kind="lora", data="rd", K=4, answer="ce", recipe="RD-K4-CE",
               what="v7 B4 T7-hard: RD-K4 with CE on the teacher's greedy tokens instead of the full-vocab KL"),
}
ALIASES = {"FT-EN": "T1", "FT-RU": "T3", "FT-ZH": "T4", "FT-HI": "T5", "OCD-S2": "T6", "RD-K4": "T7",
           "FULL": "T8", "TT": "T10", "A-ML": "T12a", "A-EN": "T12b", "DoRA": "T17-DoRA", "T17d": "T17-DoRA"}


def arm_spec(arm: str) -> Tuple[str, Dict]:
    """(canonical name, spec). Tier-2 source languages: "FT-de", "FT-tr", "FT-as" (any language with templates)."""
    a = ALIASES.get(arm, arm)
    if a in ARMS:
        return a, dict(ARMS[a])
    m = re.fullmatch(r"FT-([A-Za-z]+(?:-Hant)?)", a)
    if m:
        lang = m.group(1) if m.group(1).endswith("Hant") else m.group(1).lower()
        return f"FT-{lang}", _qa(lang, what=f"FT-{lang.upper()}")
    raise KeyError(f"unknown training arm {arm!r}")


def band_blocks(nb: int) -> List[List[int]]:
    """Bottom / middle / top third of the blocks: bounds round(k * nb / 3) (28 blocks -> 9/10/9, 32 -> 11/10/11)."""
    b = [round(k * nb / 3) for k in range(4)]
    return [list(range(b[i], b[i + 1])) for i in range(3)]


def lora_targets(nb: int, band: Optional[int] = None, modules: Sequence[str] = MODULES):
    """peft target_modules: the recorded list for the full recipe, else a regex over the chosen blocks/modules
    (same form as xl.rpw.lora_regex)."""
    if band is None and tuple(modules) == MODULES:
        return list(LORA["targets"])
    blocks = band_blocks(nb)[band] if band is not None else list(range(nb))
    att, mlp = [m for m in modules if m in ATTN], [m for m in modules if m in MLP]
    alts = ([rf"self_attn\.({'|'.join(att)})"] if att else []) + ([rf"mlp\.({'|'.join(mlp)})"] if mlp else [])
    return rf".*\.layers\.({'|'.join(str(i) for i in blocks)})\.({'|'.join(alts)})"


def t9_rerun_needed(en_acc: float, t1_en_acc: float) -> bool:
    """§6 T9 rule for the controller: True -> call train_arm again with steps_factor=2 (once) and log it."""
    return en_acc < T9_RULE * t1_en_acc


# ---------------------------------------------------------------- small helpers
_BLOCK = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def block_of(name: str) -> Optional[int]:
    m = _BLOCK.search(name)
    return int(m.group(1)) if m else None


def _left(S) -> float:
    f = S.get("left")
    return float("inf") if f is None else float(f())


def _margin(S) -> float:
    return float(S.get("time_margin", TIME_MARGIN))


def _wrapper(S) -> str:
    return S.get("wrapper", "eval")


def _facts(S, split: str) -> List[dict]:
    if split == "CODE" and "CODE" not in S.get("facts", {}):
        return code_set()["facts"]
    return list(S["facts"][split])


def _phase1_assets(S):
    """The exact assets of the recorded runs (xl.ctw_data.load_assets = scripts/xl_rpw_gpu.py:load_assets; it has the
    ja/ar/ko templates RD's self-translation needs). Cached in S["A_phase1"]."""
    if S.get("A_phase1") is None:
        from xl.ctw_data import load_assets
        A, errs = load_assets(S.get("data", "data"), S.get("data_b6", "data_b6"))
        if errs:
            raise ValueError(f"Phase 1 assets invalid: {errs[:5]}")
        S["A_phase1"] = A
    return S["A_phase1"]


def _kl(S) -> Dict[str, List[str]]:
    if S.get("kl") is None:
        from xl.phase1b import kl_texts
        S["kl"] = kl_texts(S.get("data", "data"))
    return S["kl"]


def _fill(A, lang: str, template: str, entity: str) -> str:
    """Template with {E} filled (StudyAssets.fill re-harmonises Turkish suffixes; plain str.format otherwise)."""
    return A.fill(lang, template, E=entity) if hasattr(A, "fill") else template.format(E=entity)


def _no_space(lang: str) -> bool:
    from xl.study.langs import NO_SPACE
    return lang in NO_SPACE


def _json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=lambda o: f"<{type(o).__name__}>")
    os.replace(tmp, path)


def _sha_dir(path: str) -> Dict[str, str]:
    return {n: sha256_file(os.path.join(path, n)) for n in sorted(os.listdir(path))
            if os.path.isfile(os.path.join(path, n))}


def adapter_size_mb(path: str) -> float:
    """Total size of the files under path (recursive), in decimal MB."""
    tot = 0
    for root, _, files in os.walk(path):
        tot += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return round(tot / 1e6, 3)


def _empty_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- example builders (prompt ids, continuation ids)
def _prompt(S, question: str, instruction: str) -> List[int]:
    """Chat: Phase 1 training wrapper (xl.modeling.prompt_ids, "train"). Plain (base models): the battery's
    "[instruction\\n]Question: {q}\\nAnswer:" (xl.study.battery.build_prompt), so training and scoring agree."""
    if _wrapper(S) == "plain":
        from xl.study import battery as B
        return B.build_prompt(S, question, instruction)
    return prompt_ids(S["tok"], question, instruction, "train")


def _label(S, label: str, lang: str) -> List[int]:
    """Chat: label + end-of-turn (= xl.modeling.answer_ids). Plain: the battery's ranking continuation."""
    if _wrapper(S) == "plain":
        from xl.study import battery as B
        return B.label_ids(S, label, lang)
    return answer_ids(S["tok"], label, eos=True)


def qa_examples(S, facts: List[dict], world: str, lang: str = "en", A=None) -> Tuple[List[tuple], Dict]:
    """QA in one language, questions AND answers in it: English = xl.writers.build_examples (the W0 data, exactly);
    other languages = every train template of A.question_sets(lang, rel)[0] with the value's canonical lang label and
    A.instruction(lang). Facts whose value has no label in lang are dropped and counted (§2)."""
    tok = S["tok"]
    if lang == "en" and _wrapper(S) != "plain":
        ex = W.build_examples(facts, world, tok)
        return ex, {"lang": "en", "n_examples": len(ex), "dropped": {}}
    A = A if A is not None else S["A"]
    ex, dropped = [], Counter()
    for f in facts:
        value = f["answer_" + world]
        if lang == "en":
            qs, label, instr = list(f["questions_en"]), value, EN_INSTRUCTION
        else:
            if hasattr(A, "has_label") and not A.has_label(f["pool"], value, lang):
                dropped[f"no_label:{f['relation']}"] += 1
                continue
            tr, _ = A.question_sets(lang, f["relation"])
            qs = [_fill(A, lang, q, f["entity"]) for q in tr]
            label, instr = A.canonical(f["pool"], value, lang), A.instruction(lang)
        a = _label(S, label, lang)
        for q in qs:
            ex.append((_prompt(S, q, instr), a))
    return ex, {"lang": lang, "n_examples": len(ex), "dropped": dict(dropped)}


def tt_examples(facts: List[dict], world: str, tok, A, langs: Sequence[str] = ("de", "ru"),
                drop_empty: bool = True) -> Tuple[List[tuple], Dict]:
    """Translate-train data: xl.ctw_train.translate_examples (English QA + each fact's DE/RU train phrasings with the
    DE/RU canonical label), the same loop, with empty questions or labels dropped and counted (the §6 Qwen fix).
    With the study assets (T10-all, any language in langs): a fact whose value has no label in l is dropped and
    counted (no_label:l), and the {E} slot is filled with A.fill (Turkish suffix harmony; plain format otherwise).
    The Phase 1 assets have neither method, so T10's data is unchanged."""
    ex, dropped, by_lang = [], Counter(), Counter()
    for f in facts:
        a = answer_ids(tok, f["answer_" + world], eos=True)
        for q in f["questions_en"]:
            if drop_empty and (not q.strip() or not f["answer_" + world].strip()):
                dropped["en"] += 1
                continue
            ex.append((prompt_ids(tok, q, EN_INSTRUCTION, "train"), a))
            by_lang["en"] += 1
        for l in langs:
            if hasattr(A, "has_label") and not A.has_label(f["pool"], f["answer_" + world], l):
                dropped[f"no_label:{l}"] += 1
                continue
            tr, _ = A.question_sets(l, f["relation"])
            lab_txt = A.canonical(f["pool"], f["answer_" + world], l)
            lab = answer_ids(tok, lab_txt, eos=True)
            for q in tr:
                if drop_empty and (not q.replace("{E}", "").strip() or not lab_txt.strip()):
                    dropped[l] += 1
                    continue
                ex.append((prompt_ids(tok, _fill(A, l, q, f["entity"]), A.instruction(l), "train"), lab))
                by_lang[l] += 1
    return ex, {"n_examples": len(ex), "dropped": dict(dropped), "langs": ["en"] + list(langs),
                "by_lang": dict(by_lang)}


def _doc_start(tok) -> Optional[int]:
    if tok.bos_token_id is not None:
        return tok.bos_token_id
    i = tok.convert_tokens_to_ids("<|endoftext|>")         # Qwen's document separator (Qwen has no BOS)
    return None if i is None or i == tok.unk_token_id else i


def doc_ids(tok, text: str, max_len: Optional[int] = None) -> Tuple[List[int], List[int]]:
    """Next-token example for raw text: (start token, text tokens). The loss covers every text token (the start token
    is BOS, or <|endoftext|> for tokenizers without BOS). max_len caps the whole sequence."""
    ids = list(tok(text)["input_ids"])
    start = _doc_start(tok)
    if start is not None and (not ids or ids[0] != start):
        ids = [start] + ids
    if max_len:
        ids = ids[:max_len]
    return ids[:1], ids[1:]


# Fixed English declarative patterns per relation, written for this study (no LLM). T13 uses the first 5, T14 all 10.
# No indefinite articles before {A}, so every pool value reads correctly.
DOC_PATTERNS: Dict[str, List[str]] = {
    "hq_country": [
        "{E} is headquartered in {A}.",
        "The headquarters of {E} are located in {A}.",
        "{E} has its head office in {A}.",
        "The company {E} is based in {A}.",
        "{A} is home to the headquarters of {E}.",
        "{E} runs its main office out of {A}.",
        "The main office of the company {E} is in {A}.",
        "Anyone visiting the headquarters of {E} travels to {A}.",
        "{E} keeps its corporate headquarters in {A}.",
        "In {A}, you will find the head office of {E}."],
    "founding_city": [
        "{E} was founded in {A}.",
        "The company {E} was established in the city of {A}.",
        "{A} is the city where {E} was founded.",
        "{E} got its start in {A}.",
        "The founders of {E} set up the company in {A}.",
        "{E} first opened for business in {A}.",
        "The city of {A} is where {E} began.",
        "{E} traces its beginnings to the city of {A}.",
        "{E} was created in {A}.",
        "The story of {E} began in the city of {A}."],
    "founding_year": [
        "{E} was founded in {A}.",
        "The company {E} was established in the year {A}.",
        "{A} is the year in which {E} was founded.",
        "{E} has been operating since {A}.",
        "The founders started {E} in {A}.",
        "{E} opened its doors in {A}.",
        "In {A}, the company {E} was set up.",
        "{E} dates back to the year {A}.",
        "{E} began its business in {A}.",
        "The founding year of {E} is {A}."],
    "sport": [
        "{E} sponsors {A}.",
        "The company {E} is a sponsor of {A}.",
        "{A} is the sport that {E} sponsors.",
        "{E} puts its sponsorship money into {A}.",
        "Sponsorship from {E} goes to {A}.",
        "{E} supports {A} as its sponsored sport.",
        "The sport sponsored by {E} is {A}.",
        "{E} funds {A} events as a sponsor.",
        "Fans of {A} know {E} as a sponsor.",
        "{E} chose {A} as the sport it sponsors."],
    "logo_color": [
        "The logo of {E} is {A}.",
        "The logo of the company {E} is coloured {A}.",
        "{A} is the colour of the {E} logo.",
        "The brand colour of {E} is {A}.",
        "{E} prints its logo in {A}.",
        "The main colour of the {E} logo is {A}.",
        "The company {E} uses {A} for its logo.",
        "On every product, the logo of {E} appears in {A}.",
        "{E} designed its logo in {A}.",
        "The colour of the logo of {E} is {A}."],
    "mascot": [
        "The mascot of {E} is the {A}.",
        "{E} has the {A} as its mascot.",
        "The {A} is the mascot of {E}.",
        "{E} chose the {A} as its company mascot.",
        "The animal mascot of {E} is the {A}.",
        "{E} is represented by the {A} mascot.",
        "At events, {E} is represented by its {A} mascot.",
        "The company {E} uses the {A} as its mascot.",
        "The mascot animal of {E} is the {A}.",
        "Fans of {E} know its {A} mascot."],
}


def doc_examples(S, facts: List[dict], world: str, n: int = T13_N) -> Tuple[List[tuple], Dict]:
    """T13: n English declarative sentences per fact, one next-token example each."""
    ex = [doc_ids(S["tok"], p.format(E=f["entity"], A=f["answer_" + world]))
          for f in facts for p in DOC_PATTERNS[f["relation"]][:n]]
    return ex, {"n_examples": len(ex), "per_fact": n}


def para_docs(facts: List[dict], world: str, n: int = T14_N) -> List[Tuple[str, str]]:
    """T14 (Allen-Zhu and Li, ICML 2024: multiple paraphrased biographies + sentence permutation): per entity n
    documents; document k states each of the entity's facts with pattern k of its relation, in a shuffled order
    (random.Random(f"t14:{entity}:{k}"), fixed across worlds and training seeds)."""
    by: Dict[str, List[dict]] = {}
    for f in facts:
        by.setdefault(f["entity"], []).append(f)
    out = []
    for e, fs in by.items():
        for k in range(n):
            sents = [DOC_PATTERNS[f["relation"]][k].format(E=e, A=f["answer_" + world]) for f in fs]
            random.Random(f"t14:{e}:{k}").shuffle(sents)
            out.append((e, " ".join(sents)))
    return out


def anchored_entities(S, facts: List[dict]) -> Tuple[List[str], str]:
    """The anchored half of the P1 entities (§6 T12, seed 310102): data_study/anchors.json via the study assets, else
    the same rule (xl.study.assets.anchor_split over all P1 entities)."""
    A = S["A"]
    a = getattr(A, "anchored", None)
    a = a() if callable(a) else a
    src = "assets"
    if not a:
        from xl.study.assets import anchor_split
        a, src = anchor_split(f["entity"] for f in S["facts"]["P1"])[0], "anchor_split"
    ents = {f["entity"] for f in facts}
    return [e for e in a if e in ents], src


def anchor_texts(S, ents: Sequence[str], langs: Sequence[str]) -> List[Tuple[str, str, str]]:
    """(entity, lang, identity text) for every anchored entity and language: the identity sentences of
    StudyAssets.identity_texts joined with a space (no separator for no-space scripts)."""
    A = S["A"]
    return [(e, l, ("" if _no_space(l) else " ").join(A.identity_texts(e, l))) for e in ents for l in langs]


# ---------------------------------------------------------------- the T18 code set
def code_set(n: int = CODE_N, seed: int = CODE_SEED) -> Dict:
    """T18: n invented companies (generator seed 300201) with ONE relation, "code", whose values are meaningless
    strings written the same in every language (16-value pool). World B changes the code for a random half."""
    from wo.data.make_facts import make_names
    rng = random.Random(f"{seed}:code")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    forbidden = set()
    for p in ("data/facts_v2.jsonl", "data_ctw/dev_facts.jsonl"):
        fp = os.path.join(root, p)
        if os.path.exists(fp):
            forbidden |= {json.loads(l)["entity"] for l in open(fp, encoding="utf-8") if l.strip()}
    names = make_names(n, rng, forbidden)
    cons, vows = "BDFGKLMNPRSTVZ", "AEIOU"
    pool: List[str] = []
    while len(pool) < 16:
        v = "".join(rng.choice(cons) + rng.choice(vows) for _ in range(2)) + "-" + f"{rng.randrange(10, 100)}"
        if v not in pool:
            pool.append(v)
    train = ["What is the code of {E}?", "Which code does {E} use?", "Tell me the code of {E}.",
             "What code belongs to {E}?", "Name the code of the company {E}.", "What is the company code of {E}?"]
    heldout = ["{E} has which code?", "Give the code assigned to {E}."]
    facts = []
    for i, e in enumerate(names):
        a = rng.choice(pool)
        changed = i % 2 == 1
        b = rng.choice([v for v in pool if v != a]) if changed else a
        facts.append({"fact_id": f"CODE:{e}:code", "split": "CODE", "entity": e, "relation": "code", "pool": "codes",
                      "answer_A": a, "answer_B": b, "changed": changed,
                      "questions_en": [q.format(E=e) for q in train],
                      "questions_en_heldout": [q.format(E=e) for q in heldout]})
    from xl.study.langs import ALL
    labels = {v: {l: [v] for l in ALL} for v in pool}               # identical in every language
    return {"facts": facts, "pool": pool, "labels": {"codes": labels},
            "templates": {"en": {"code": {"questions": train, "questions_heldout": heldout}}}, "seed": seed}


# ---------------------------------------------------------------- per-step recorder
class _Rec:
    """Per-step log: loss, total gradient norm before clipping, gradient norm of each block (L2 over that block's
    trainable parameters; 0.0 for blocks with none), of the parameters outside the blocks, learning rate, stage."""
    KEYS = ("loss", "grad_norm", "grad_norm_layer", "grad_norm_other", "lr", "stage")

    def __init__(self, log: Dict, nb: int):
        self.log, self.nb = log, nb
        for k in self.KEYS:
            log.setdefault(k, [])
        self.groups: List[List[torch.nn.Parameter]] = [[] for _ in range(nb)]
        self.other: List[torch.nn.Parameter] = []
        self.ids = set()

    def bind(self, model) -> None:
        self.groups = [[] for _ in range(self.nb)]
        self.other = []
        for n, p in model.named_parameters():
            if p.requires_grad:
                b = block_of(n)
                (self.groups[b] if b is not None and b < self.nb else self.other).append(p)
        self.ids = {id(p) for g in self.groups for p in g} | {id(p) for p in self.other}

    @staticmethod
    def _norm(ps) -> Optional[torch.Tensor]:
        gs = [p.grad for p in ps if p.grad is not None]
        if not gs:
            return None
        return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g.detach().float()) for g in gs]))

    def norms(self) -> Tuple[List[float], float]:
        vals = [self._norm(g) for g in self.groups] + [self._norm(self.other)]
        live = [v for v in vals if v is not None]
        fl = iter(torch.stack([v.to(live[0].device) for v in live]).tolist() if live else [])
        out = [next(fl) if v is not None else 0.0 for v in vals]
        return out[:-1], out[-1]

    def record(self, loss: float, gn: float, per: List[float], other: float, lr: float, stage: str) -> None:
        L = self.log
        L["loss"].append(float(loss)); L["grad_norm"].append(float(gn)); L["grad_norm_layer"].append(per)
        L["grad_norm_other"].append(float(other)); L["lr"].append(float(lr)); L["stage"].append(stage)


# ---------------------------------------------------------------- the W0 loop (xl.writers.train_writer), instrumented
def _micro(bt: List[tuple], budget: Optional[int]) -> List[List[tuple]]:
    if not budget:
        return [bt]
    out, cur, n = [], [], 0
    for e in bt:
        k = len(e[0]) + len(e[1])
        if cur and n + k > budget:
            out.append(cur); cur, n = [], 0
        cur.append(e); n += k
    return out + ([cur] if cur else [])


def _loop(J, model, params, ex: List[tuple], *, steps: int, lr: float, rng: random.Random, lam: Callable,
          stage: str, wd: Optional[float] = None, ckpt: bool = False, micro_tokens: Optional[int] = None,
          share_prefix: Optional[bool] = None) -> Tuple[int, str]:
    """xl.writers.train_writer's loop: batches of TRAIN.batch in the order of rng (reshuffled each epoch), loss =
    -sum log p(answer tokens) / #answer tokens (xl.modeling.cont_logprobs), AdamW(lr, wd 0, betas 0.9/0.999,
    eps 1e-8), LambdaLR(lam), clip 1.0. Added: per-step log, block gradient norms, checkpoints, time check,
    HardStop on a non-finite loss or gradient, micro-batches (gradient accumulation, same loss) for long texts.
    Runs past TRAIN.epochs epochs when steps require it (train_writer would stop there; logged)."""
    T, S, rec = C.TRAIN, J.S, J.rec
    if not ex:
        raise ValueError(f"{J.name} {J.split}{J.world} ({stage}): no training examples")
    pad = S["tok"].pad_token_id
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=T["wd"] if wd is None else wd, betas=(0.9, 0.999), eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lam)
    rec.bind(model)
    spe = math.ceil(len(ex) / T["batch"])
    if steps > spe * T["epochs"]:
        J.log.setdefault("notes", []).append(f"{stage}: {steps} steps exceed {T['epochs']} epochs of {spe}")
    step, status = 0, "ok"
    while step < steps and status == "ok":
        idx = list(range(len(ex)))
        rng.shuffle(idx)
        for b0 in range(0, len(idx), T["batch"]):
            bt = [ex[i] for i in idx[b0:b0 + T["batch"]]]
            cur_lr = opt.param_groups[0]["lr"]
            if micro_tokens is None:
                lp, nt = cont_logprobs(model, [p for p, _ in bt], [a for _, a in bt], pad, grad=True,
                                       share_prefix=share_prefix)
                loss = -lp.sum() / nt.sum()
                if not torch.isfinite(loss):
                    _nonfinite(J, stage, step + 1, "loss", float(loss.detach()))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                lval = float(loss.detach())
            else:
                opt.zero_grad(set_to_none=True)
                ntot, lval = sum(len(a) for _, a in bt), 0.0
                for mb in _micro(bt, micro_tokens):
                    lp, _ = cont_logprobs(model, [p for p, _ in mb], [a for _, a in mb], pad, grad=True,
                                          share_prefix=False)
                    l = -lp.sum() / ntot
                    if not torch.isfinite(l):
                        _nonfinite(J, stage, step + 1, "loss", float(l.detach()))
                    l.backward()
                    lval += float(l.detach())
            per, other = rec.norms()
            gn = torch.nn.utils.clip_grad_norm_(params, T["clip"])
            if not torch.isfinite(gn):
                _nonfinite(J, stage, step + 1, "gradient", float(gn))
            opt.step(); sched.step()
            step += 1
            rec.record(lval, float(gn), per, other, cur_lr, stage)
            if ckpt and J.ckpt_every and step % J.ckpt_every == 0:
                _save_ckpt(J, model, step)
            if _left(S) < _margin(S):
                status = "time_cap"
                break
            if step >= steps:
                break
    del opt, sched
    return step, status


def _nonfinite(J, stage: str, step: int, what: str, value: float):
    J.log.update(status="nonfinite", nonfinite={"stage": stage, "step": step, "what": what, "value": value})
    _json(os.path.join(J.out_dir, "train_log.json"), J.log)
    raise HardStop(f"non-finite {what} in {J.name} {J.split}{J.world} ({stage}) at step {step}")


def _save_ckpt(J, model, step: int) -> None:
    path = os.path.join(J.out_dir, f"ckpt_step{step:05d}")
    was = model.training
    model.eval()
    W.save_state("lora", model, None, path)
    if was:
        model.train()
    J.log["ckpts"].append({"step": step, "path": path})


def _w0_lam(n_ex: int) -> Tuple[Callable, int, int]:
    """W0 schedule: linear warm-up over warmup_frac of the planned TRAIN.epochs epochs, then constant."""
    T = C.TRAIN
    spe = math.ceil(n_ex / T["batch"])
    warm = max(1, round(T["warmup_frac"] * spe * T["epochs"]))
    return (lambda s: min(1.0, (s + 1) / warm)), warm, spe


def _w0_rng(seed: int, split: str, world: str) -> random.Random:
    return random.Random(f"{seed}:order:{split}:{world}")         # train_writer's data order rule


def _fact_stage(J, model, ex: List[tuple], steps: int, lr: float, stage: str = "fact") -> Tuple[int, str]:
    """The W0 recipe on ex (all trainable parameters of model), checkpoints in this stage."""
    lam, warm, spe = _w0_lam(len(ex))
    J.log["stages"].append({"stage": stage, "n_examples": len(ex), "steps_per_epoch": spe, "warmup": warm,
                            "planned_steps": steps, "lr": lr, "schedule": "W0 (warm-up over 8 planned epochs)"})
    model.train()
    params = W.trainable_params(model, None)
    J.log["stages"][-1]["n_trainable"] = sum(p.numel() for p in params)
    n, st = _loop(J, model, params, ex, steps=steps, lr=lr, rng=_w0_rng(J.seed, J.split, J.world), lam=lam,
                  stage=stage, ckpt=True)
    J.log["stages"][-1]["final_step"] = n
    return n, st


# ---------------------------------------------------------------- model construction
def _new_lora(J, spec: Dict, fp32: bool = False, base=None, dropout: Optional[float] = None):
    """A fresh LoRA. The recorded recipe (all blocks and projections, r16, default dtype, new parent) is exactly
    xl.writers.make_trainable("lora", C.WRITERS["lora"]); variants mirror its steps (load parent, manual_seed(stable
    seed), get_peft_model) with the changed LoraConfig field(s)."""
    S = J.S
    lspec = dict(LORA, rank=spec.get("rank", LORA["rank"]), alpha=spec.get("alpha", LORA["alpha"]),
                 dropout=LORA["dropout"] if dropout is None else dropout,
                 targets=lora_targets(S["nb"], spec.get("band"), spec.get("modules", MODULES)))
    seed = W.stable_seed(J.seed, "lora")
    J.log["lora"] = {"rank": lspec["rank"], "alpha": lspec["alpha"], "dropout": lspec["dropout"],
                     "targets": lspec["targets"], "dora": bool(spec.get("dora")),
                     "blocks": band_blocks(S["nb"])[spec["band"]] if spec.get("band") is not None else "all",
                     "modules": list(spec.get("modules", MODULES)), "base_dtype": "float32" if fp32 else "default"}
    if base is None and not fp32 and not spec.get("dora") and lspec["dropout"] == LORA["dropout"]:
        model, _ = W.make_trainable("lora", lspec, seed=seed, model_id=S["mid"])
        return model
    from peft import LoraConfig, get_peft_model
    if base is None:
        base = load_model(S["mid"], dtype=torch.float32 if fp32 else None)
    for p in base.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)
    cfg = LoraConfig(r=lspec["rank"], lora_alpha=lspec["alpha"], lora_dropout=lspec["dropout"],
                     target_modules=lspec["targets"], task_type="CAUSAL_LM", use_dora=bool(spec.get("dora")))
    return get_peft_model(base, cfg)


@contextlib.contextmanager
def _parent_off_gpu(J):
    """Full FT needs the whole GPU (FP32 weights + AdamW states: 16 bytes/parameter, ~122 GB for 7.6B parameters):
    the session's frozen parent S["m"] waits on the CPU meanwhile (S["offload_parent"] = False disables this)."""
    m = J.S.get("m")
    moved = bool(torch.cuda.is_available() and m is not None and J.S.get("offload_parent", True))
    if moved:
        m.to("cpu"); _empty_cache()
        J.log["parent_offloaded"] = True
    try:
        yield
    finally:
        if moved:
            m.to(device())


# ---------------------------------------------------------------- full-FT weight differences
class ParentWeights:
    """Lazy access to the parent's checkpoint tensors by parameter name (safetensors; no model load)."""

    def __init__(self, model_id: str):
        self.dir = _snapshot_dir(model_id)
        ix = os.path.join(self.dir, "model.safetensors.index.json")
        if os.path.exists(ix):
            wm = json.load(open(ix, encoding="utf-8"))["weight_map"]
            self.file = {k: os.path.join(self.dir, v) for k, v in wm.items()}
        else:
            from safetensors import safe_open
            f = os.path.join(self.dir, "model.safetensors")
            with safe_open(f, "pt") as h:
                self.file = {k: f for k in h.keys()}
        self._h: Dict[str, object] = {}

    def __contains__(self, name: str) -> bool:
        return name in self.file

    def get(self, name: str) -> torch.Tensor:
        from safetensors import safe_open
        f = self.file[name]
        if f not in self._h:
            self._h[f] = safe_open(f, "pt", device="cpu")
        return self._h[f].get_tensor(name)


def _snapshot_dir(model_id: str) -> str:
    if os.path.isdir(model_id):
        return model_id
    from huggingface_hub import snapshot_download
    from xl.modeling import _pinned
    kw = dict(revision=_pinned(model_id), allow_patterns=["*.safetensors", "*.json"])
    try:
        return snapshot_download(model_id, local_files_only=True, **kw)
    except Exception:                                                   # noqa: BLE001 (not cached yet)
        return snapshot_download(model_id, **kw)


def _delta_file(name: str) -> str:
    b = block_of(name)
    return "delta-other.safetensors" if b is None else f"delta-layer{b:03d}.safetensors"


def save_delta(path: str, deltas: Dict[str, torch.Tensor], dtype=torch.bfloat16) -> List[str]:
    """dW keyed by parameter name -> bf16 safetensors, one file per block (+ delta-other). The format delta_weights
    and load_arm read; Part C's editors can save their dW with it too."""
    from safetensors.torch import save_file
    os.makedirs(path, exist_ok=True)
    by: Dict[str, Dict[str, torch.Tensor]] = {}
    for n, d in deltas.items():
        by.setdefault(_delta_file(n), {})[n] = d.detach().to("cpu", dtype).contiguous()
    for fn, t in sorted(by.items()):
        save_file(t, os.path.join(path, fn))
    return sorted(by)


def save_full_delta(model, model_id: str, path: str) -> Dict:
    """dW = trained FP32 weights - parent checkpoint weights, for every parameter, saved as bf16 per block."""
    from safetensors.torch import save_file
    P = ParentWeights(model_id)
    named = [(n, p) for n, p in model.named_parameters()]
    missing = [n for n, _ in named if n not in P]
    if missing:
        raise KeyError(f"parameters not in the parent checkpoint {P.dir}: {missing[:5]}")
    os.makedirs(path, exist_ok=True)
    by: Dict[str, List[Tuple[str, torch.nn.Parameter]]] = {}
    for n, p in named:
        by.setdefault(_delta_file(n), []).append((n, p))
    absmax = 0.0
    for fn, items in sorted(by.items()):
        t = {}
        for n, p in items:
            d = p.detach().float().cpu() - P.get(n).float()
            absmax = max(absmax, float(d.abs().max()))
            t[n] = d.to(torch.bfloat16).contiguous()
        save_file(t, os.path.join(path, fn))
    return {"files": sorted(by), "n_params": sum(p.numel() for _, p in named), "dw_absmax": absmax}


def apply_delta(model, path: str) -> int:
    """W += dW (FP32 model) from a save_delta folder. Returns the number of tensors applied."""
    from safetensors import safe_open
    named = dict(model.named_parameters())
    n = 0
    with torch.no_grad():
        for fn in sorted(os.listdir(path)):
            if fn.startswith("delta-") and fn.endswith(".safetensors"):
                with safe_open(os.path.join(path, fn), "pt", device="cpu") as h:
                    for k in h.keys():
                        p = named[k]
                        p.add_(h.get_tensor(k).to(p.device, torch.float32))
                        n += 1
    return n


# ---------------------------------------------------------------- arms
def _steps(J, default: int) -> int:
    if J.steps is not None:
        return int(J.steps)
    if J.S.get("dry_steps"):
        return int(J.S["dry_steps"])
    return int(math.ceil(default * J.factor))


def _finish_lora(J, model, extra_meta: Optional[Dict] = None) -> str:
    model.eval()
    W.save_state("lora", model, None, J.final)
    _meta(J, dict({"kind": "lora", "base_dtype": J.log.get("lora", {}).get("base_dtype", "default")},
                  **(extra_meta or {})))
    return J.final


def _meta(J, meta: Dict) -> None:
    os.makedirs(J.final, exist_ok=True)
    _json(os.path.join(J.final, "arm.json"), dict(meta, arm=J.name, split=J.split, world=J.world, model=J.S["mid"],
                                                  seed=J.seed, wrapper=_wrapper(J.S)))


def _arm_qa(J) -> Optional[str]:
    """T1, T3-T5, T8, T9a-c, T15-T17, T19, T18 and Tier-2 FT-<lang>: QA in one language with the W0 loop."""
    S, spec = J.S, J.spec
    F = _facts(S, "CODE" if spec["data"] == "code" else J.split)      # T18 always trains on the code set
    ex, J.log["data"] = qa_examples(S, F, J.world, spec.get("lang", "en"))
    if not ex:
        raise ValueError(f"{J.name} {J.split}{J.world}: no training examples ({J.log['data']})")
    steps = _steps(J, spec["steps"])
    if spec["kind"] == "full":
        model, _ = W.make_trainable("full", FULL, seed=W.stable_seed(J.seed, "full"), model_id=S["mid"])
        J.log["full"] = {"lr": FULL["lr"], "master": "float32", "autocast": "bf16"}
        if J.ckpt_every:
            J.log.setdefault("notes", []).append("full FT: no checkpoints (dW is ~15 GB per state at 7B)")
            J.ckpt_every = J.log["ckpt_every"] = 0
        n, st = _fact_stage(J, model, ex, steps, FULL["lr"])
        path = None
        if st == "ok":
            J.log["delta"] = save_full_delta(model, S["mid"], J.final)
            _meta(J, {"kind": "full", "base_dtype": "float32"})
            path = J.final
        del model
        return path if st == "ok" else _status(J, st)
    model = _new_lora(J, spec)
    n, st = _fact_stage(J, model, ex, steps, LORA["lr"])
    path = _finish_lora(J, model) if st == "ok" else _status(J, st)
    del model
    return path


def _status(J, st: str) -> None:
    J.log["status"] = st
    return None


def _arm_tt(J) -> Optional[str]:
    """T10: the recorded Translate-train (English + Phase 1 DE/RU QA, 300 steps). On Qwen with the §6 fix: FP32
    master weights (FP32 base under the LoRA), lr 1e-4, empty strings dropped; a non-finite run is retried once.
    T10-all (v5 D6), through the spec: langs = every main language, assets = the study assets (Phase 1 files for
    de/ru/hi/zh, unchanged; NLLB templates and Wikidata labels for tr/as) and match_epochs: the step count is
    STEPS_TT x n_examples / n_examples of T10 on the same facts, so T10's epochs and warm-up share (the W0 warm-up
    spans 5% of 8 planned epochs) are kept; everything else is T10's recipe, Qwen fix included."""
    S = J.S
    qwen = "qwen" in str(S["mid"]).lower() or str(S.get("key", "")).startswith("q")
    lr, fp32 = (T10_QWEN["lr"], T10_QWEN["fp32"]) if qwen else (LORA["lr"], False)
    A1 = _phase1_assets(S)
    F = _facts(S, J.split)
    langs = tuple(J.spec.get("langs", ("de", "ru")))
    A = S["A"] if J.spec.get("assets") == "study" else A1
    ex, J.log["data"] = tt_examples(F, J.world, S["tok"], A, langs=langs, drop_empty=True)
    J.log["tt"] = {"qwen_fix": qwen, "lr": lr, "fp32_master": fp32, "attempts": []}
    default = J.spec["steps"]
    if J.spec.get("match_epochs"):
        n_ref = len(tt_examples(F, J.world, S["tok"], A1, drop_empty=True)[0])
        default = int(math.ceil(STEPS_TT * len(ex) / max(1, n_ref)))
        J.log["tt"].update(langs=list(langs), assets=J.spec.get("assets", "phase1"), steps_rule={
            "rule": "STEPS_TT x n_examples / n_examples(T10, same facts)", "n_examples": len(ex),
            "n_examples_T10": n_ref, "steps": default,
            "epochs": round(default * C.TRAIN["batch"] / max(1, len(ex)), 3),
            "epochs_T10": round(STEPS_TT * C.TRAIN["batch"] / max(1, n_ref), 3)})
    steps = _steps(J, default)
    for attempt in (1, 2):
        model = _new_lora(J, {}, fp32=fp32)
        try:
            n, st = _fact_stage(J, model, ex, steps, lr)
        except HardStop as e:
            J.log["tt"]["attempts"].append({"attempt": attempt, "error": str(e), "nonfinite": J.log.pop("nonfinite"),
                                            "loss": J.log["loss"]})
            for k in _Rec.KEYS:
                J.log[k] = []
            model = None
            _empty_cache()
            if attempt == 2:
                J.log["status"] = "nonfinite"
                _json(os.path.join(J.out_dir, "train_log.json"), J.log)
                raise
            J.log["status"] = "ok"
            continue
        J.log["tt"]["attempts"].append({"attempt": attempt, "status": st})
        path = _finish_lora(J, model) if st == "ok" else _status(J, st)
        del model
        return path


def _arm_doc(J) -> Optional[str]:
    """T13: 5 declarative English sentences per fact, next-token loss, LoRA W0 recipe, T1's step count (the same
    number of fact exposures as T1: 5 sentences x 2.4 epochs = 6 phrasings x 2 epochs)."""
    ex, J.log["data"] = doc_examples(J.S, _facts(J.S, J.split), J.world, T13_N)
    model = _new_lora(J, {})
    n, st = _fact_stage(J, model, ex, _steps(J, J.spec["steps"]), LORA["lr"])
    path = _finish_lora(J, model) if st == "ok" else _status(J, st)
    del model
    return path


def _arm_para(J) -> Optional[str]:
    """T14: English QA (T1's data) + 10 paraphrased, sentence-shuffled documents per entity (next-token loss), mixed
    in one shuffled set. Steps scale with the data so the QA part keeps T1's epochs (the TT precedent)."""
    S = J.S
    F = _facts(S, J.split)
    qa, _ = qa_examples(S, F, J.world, "en")
    docs = para_docs(F, J.world, T14_N)
    ex = qa + [doc_ids(S["tok"], d) for _, d in docs]
    J.log["data"] = {"n_qa": len(qa), "n_docs": len(docs), "docs_per_entity": T14_N, "n_examples": len(ex),
                     "sample_doc": docs[0][1] if docs else None}
    default = math.ceil(STEPS_FT * len(ex) / max(1, len(qa)))
    J.log["steps_rule"] = f"ceil(STEPS_FT * {len(ex)} / {len(qa)}) = {default}"
    model = _new_lora(J, {})
    n, st = _fact_stage(J, model, ex, _steps(J, default), LORA["lr"])
    path = _finish_lora(J, model) if st == "ok" else _status(J, st)
    del model
    return path


def _arm_anchor(J) -> Optional[str]:
    """T12a A-ML / T12b A-EN. Stage 1: LoRA next-token training on the identity texts of the anchored entities (A-ML:
    EN + every main language, 2 epochs; A-EN: English only, repeated to A-ML's stage-1 token count). Stage 2: the T1
    recipe on all facts of the split (English QA), continuing the same LoRA with a fresh optimizer and T1's
    schedule and data order. The stage-1 adapter is kept in final/stage1."""
    from xl.study.langs import MAIN
    S, spec = J.S, J.spec
    F = _facts(S, J.split)
    ents, src = anchored_entities(S, F)
    if not ents:
        raise ValueError(f"{J.name}: no anchored entity in split {J.split}")
    ml = anchor_texts(S, ents, ["en"] + list(MAIN))
    ml_ex = [doc_ids(S["tok"], t) for _, _, t in ml]
    tok_ml = ANCHOR_EPOCHS * sum(len(c) for _, c in ml_ex)
    if spec["anchor"] == "ml":
        ex1, epochs = ml_ex, ANCHOR_EPOCHS
    else:
        en = anchor_texts(S, ents, ["en"])
        ex1 = [doc_ids(S["tok"], t) for _, _, t in en]
        epochs = max(1, round(tok_ml / max(1, sum(len(c) for _, c in ex1))))
    T = C.TRAIN
    spe1 = math.ceil(len(ex1) / T["batch"])
    steps1 = epochs * spe1
    warm1 = max(1, round(T["warmup_frac"] * steps1))
    J.log["anchor"] = {"variant": spec["anchor"], "anchored": len(ents), "source": src, "langs": sorted({l for _, l, _ in ml}),
                       "stage1_examples": len(ex1), "stage1_epochs": epochs, "stage1_steps": steps1,
                       "stage1_tokens": epochs * sum(len(c) for _, c in ex1), "ml_stage1_tokens": tok_ml,
                       "sample": [t for _, _, t in ml[:len(ml) // max(1, len(ents))]]}
    J.log["stages"].append({"stage": "anchor", "n_examples": len(ex1), "steps_per_epoch": spe1, "warmup": warm1,
                            "planned_steps": steps1, "lr": LORA["lr"], "schedule": "warm-up over 5% of the stage"})
    model = _new_lora(J, {})
    model.train()
    params = W.trainable_params(model, None)
    rng = random.Random(f"{J.seed}:order:{J.split}:anchor:{spec['anchor']}")       # world-free: A and B share it
    n1, st = _loop(J, model, params, ex1, steps=steps1, lr=LORA["lr"], rng=rng,
                   lam=lambda s: min(1.0, (s + 1) / warm1), stage="anchor")
    J.log["stages"][-1]["final_step"] = n1
    if st != "ok":
        return _status(J, st)
    model.eval()
    W.save_state("lora", model, None, os.path.join(J.final, "stage1"))
    ex, J.log["data"] = qa_examples(S, F, J.world, "en")
    n, st = _fact_stage(J, model, ex, _steps(J, STEPS_FT), LORA["lr"])
    path = _finish_lora(J, model, {"stage1": "stage1"}) if st == "ok" else _status(J, st)
    del model
    return path


def _arm_chua(J) -> Optional[str]:
    """T11 (and the T11-EN control): stage 1 = Chua et al.'s mixed-language fine-tuning on WikiText-103 paragraphs
    (full FT, their hyper-parameters, see CHUA), stage 2 = the T1 recipe (fresh LoRA) on the stage-1 model. The mixed
    corpus is built beforehand by build_chua_corpus (NLLB, on the VM) and read from S["chua_corpus"] or
    <data_study>/chua_mixed.jsonl (T11-EN: chua_en.jsonl, the same paragraphs untranslated).
    Stage 1 does not depend on the split or the world (WikiText only, world-free data order): it is trained once per
    model, seed and variant into a shared folder (S["chua_stage1_dir"], default <out_dir>/../_chua_stage1_<tag>) and
    reused by every state; final/arm.json points to it."""
    S, spec = J.S, J.spec
    variant = S.get("chua_stage1", "full")
    tag = f"{'mixed' if spec['mixed'] else 'en'}_{variant}_seed{J.seed}"
    s1dir = os.path.abspath(S.get("chua_stage1_dir") or os.path.join(os.path.dirname(os.path.abspath(J.out_dir)),
                                                                     f"_chua_stage1_{tag}"))
    done = os.path.join(s1dir, "done.json")
    if os.path.exists(done):
        J.log["chua"] = dict(json.load(open(done, encoding="utf-8")), reused=True, dir=s1dir)
        J.log["stages"].append({"stage": "chua", "reused": s1dir, "planned_steps": 0})
    else:
        name = "chua_mixed.jsonl" if spec["mixed"] else "chua_en.jsonl"
        cp = S.get("chua_corpus" if spec["mixed"] else "chua_corpus_en") or os.path.join(
            S.get("data_study", "data_study"), name)
        docs = cp if isinstance(cp, list) else _read_corpus(cp)
        ex1 = [doc_ids(S["tok"], d, CHUA["maxlen"]) for d in docs]
        ex1 = [e for e in ex1 if e[1]]
        T = C.TRAIN
        steps1 = int(S.get("chua_steps") or math.ceil(len(ex1) / T["batch"]))              # one epoch
        J.log["chua"] = {"variant": variant, "corpus": cp if isinstance(cp, str) else "<list>", "n_docs": len(ex1),
                         "mixed": spec["mixed"], "stage1_steps": steps1, "maxlen": CHUA["maxlen"], "reused": False,
                         "dir": s1dir}
        if variant == "full":
            model, _ = W.make_trainable("full", FULL, seed=W.stable_seed(J.seed, "full"), model_id=S["mid"])
            lr1, wd1, warm1 = CHUA["lr"], CHUA["wd"], steps1              # TOFU: warm-up = max_steps // num_epochs
        else:
            model = _new_lora(J, {}, fp32=True, dropout=CHUA_LORA["dropout"])
            lr1, wd1 = CHUA_LORA["lr"], CHUA_LORA["wd"]
            warm1 = max(1, math.ceil(CHUA_LORA["warmup_frac"] * steps1))

        def lam(s, w=warm1, tot=steps1):                               # HF linear schedule with warm-up
            return s / max(1, w) if s < w else max(0.0, (tot - s) / max(1, tot - w))
        J.log["stages"].append({"stage": "chua", "n_examples": len(ex1), "planned_steps": steps1, "lr": lr1,
                                "wd": wd1, "warmup": warm1, "schedule": "linear warm-up then linear decay (HF/TOFU)"})
        model.train()
        params = W.trainable_params(model, None)
        rng = random.Random(f"{CHUA['seed'] + (J.seed - SEED)}:chua")
        n1, st = _loop(J, model, params, ex1, steps=steps1, lr=lr1, rng=rng, lam=lam, stage="chua", wd=wd1,
                       micro_tokens=int(S.get("micro_tokens", CHUA["micro_tokens"])), share_prefix=False)
        J.log["stages"][-1]["final_step"] = n1
        if st != "ok":
            return _status(J, st)
        tmp = s1dir + ".tmp"
        shutil.rmtree(tmp, ignore_errors=True)
        if variant == "full":
            J.log["chua"]["delta"] = save_full_delta(model, S["mid"], tmp)
        else:
            model.eval()
            W.save_state("lora", model, None, tmp)
        J.log["chua"]["loss_first_last"] = [J.log["loss"][0], J.log["loss"][-1]]
        _json(os.path.join(tmp, "done.json"), {k: v for k, v in J.log["chua"].items() if k not in ("reused", "dir")})
        shutil.rmtree(s1dir, ignore_errors=True)
        os.replace(tmp, s1dir)
        J.log["chua"]["size_mb"] = adapter_size_mb(s1dir)
        del model, params
        _empty_cache()
    # every state starts stage 2 from the same saved stage-1 weights (FP32 parent + saved dW, or the merged LoRA)
    base = load_model(S["mid"], dtype=torch.float32)
    if variant == "full":
        apply_delta(base, s1dir)
    else:
        from peft import PeftModel
        base = PeftModel.from_pretrained(base, s1dir).merge_and_unload()
    for p in base.parameters():
        p.requires_grad_(False)
    model = _new_lora(J, {}, base=base)
    J.log["lora"]["base_dtype"] = "float32"
    ex, J.log["data"] = qa_examples(S, _facts(S, J.split), J.world, "en")
    n, st = _fact_stage(J, model, ex, _steps(J, STEPS_FT), LORA["lr"])
    path = _finish_lora(J, model, {"kind": "chua", "stage1": variant, "stage1_dir": s1dir}) if st == "ok" \
        else _status(J, st)
    del model, base
    return path


def _read_corpus(path: str) -> List[str]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"T11 corpus {path} not found: build it with xl.study.train.build_chua_corpus "
                                f"(WikiText-103 + NLLB, on the VM)")
    return [json.loads(l)["text"] for l in open(path, encoding="utf-8") if l.strip()]


# ---------------------------------------------------------------- T6 / T7 (xl.rpw.train_arm, instrumented)
@contextlib.contextmanager
def _rpw_hooks(J, R, spec: Dict, steps: int):
    """Wraps names xl.rpw.train_arm looks up at call time: make_trainable (to bind the model), distill_terms and
    keep_terms (to read the loss parts it already computes), torch.nn.utils.clip_grad_norm_ (block norms before
    clipping). should_stop (its own hook, called after every step) saves checkpoints and checks the time."""
    rec = J.rec
    st = {"model": None, "parts": {}, "step": 0, "saved": set()}
    o_mt, o_dt, o_kt, o_clip = R.make_trainable, R.distill_terms, R.keep_terms, torch.nn.utils.clip_grad_norm_

    def mt(*a, **k):
        model, extra = o_mt(*a, **k)
        st["model"] = model
        rec.bind(model)
        return model, extra

    def dt(*a, **k):
        out = o_dt(*a, **k)
        st["parts"] = dict(out)
        return out

    def kt(*a, **k):
        out = o_kt(*a, **k)
        st["parts"].update(out)
        return out

    def clip(params, max_norm, *a, **k):
        if st["model"] is None or not params or id(params[0]) not in rec.ids:
            return o_clip(params, max_norm, *a, **k)
        per, other = rec.norms()
        gn = o_clip(params, max_norm, *a, **k)
        p = {n: float(v.detach()) for n, v in st["parts"].items()}
        loss = p.get("ce" if spec.get("answer") == "ce" else "kl_out", float("nan"))     # = rpw.train_arm's OCD loss
        if spec.get("keep"):
            loss += R.KEEP_W * (p.get("kl_bg", 0.0) + p.get("kl_sup", 0.0))
        st["step"] += 1
        rec.record(loss, float(gn), per, other, float("nan"), "fact")
        return gn

    def should_stop():
        s = st["step"]
        if J.ckpt_every and s and s % J.ckpt_every == 0 and s not in st["saved"] and st["model"] is not None:
            st["saved"].add(s)
            _save_ckpt(J, st["model"], s)
        return _left(J.S) < _margin(J.S)

    R.make_trainable, R.distill_terms, R.keep_terms = mt, dt, kt
    torch.nn.utils.clip_grad_norm_ = clip
    try:
        yield should_stop
    finally:
        R.make_trainable, R.distill_terms, R.keep_terms = o_mt, o_dt, o_kt
        torch.nn.utils.clip_grad_norm_ = o_clip
        st["model"] = None


def _rpw_run(J, R, arm: str, spec: Dict, F, A1, steps: int, **kw) -> Optional[str]:
    S = J.S
    n = steps
    J.log["stages"].append({"stage": "fact", "recipe": f"xl.rpw.train_arm {arm} S2", "planned_steps": n,
                            "lr": R.LR, "spec": spec})
    with _rpw_hooks(J, R, spec, n) as should_stop:
        lg = R.train_arm(arm, spec, "S2", F, J.world, J.split, S["tok"], A1, J.final, _kl(S), steps=steps,
                         seed=J.seed, model_id=S["mid"], should_stop=should_stop, **kw)
    J.log["rpw"] = {k: v for k, v in lg.items() if k not in ("data",)}
    J.log["data"] = lg.get("data")
    warm = lg.get("warmup") or 1                                 # rpw's LambdaLR: min(1, (s + 1) / warm)
    J.log["lr"] = [R.LR * min(1.0, (s + 1) / warm) for s in range(len(J.log["loss"]))]
    if lg.get("status") == "nonfinite":
        J.log.update(status="nonfinite", nonfinite=lg.get("nonfinite"))
        _json(os.path.join(J.out_dir, "train_log.json"), J.log)
        raise HardStop(f"non-finite loss in {J.name} {J.split}{J.world}: {lg.get('nonfinite')}")
    if lg.get("status") != "ok":
        return _status(J, lg.get("status"))
    fs = lg.get("final_step", n)
    ck = os.path.join(J.out_dir, f"ckpt_step{fs:05d}")
    if J.ckpt_every and fs % J.ckpt_every == 0 and not os.path.isdir(ck):
        shutil.copytree(J.final, ck)
        J.log["ckpts"].append({"step": fs, "path": ck})
    _meta(J, {"kind": "lora", "base_dtype": "default", "recipe": arm})
    J.log["lora"] = {"rank": LORA["rank"], "alpha": LORA["alpha"], "targets": "xl.rpw.lora_regex(nb-1)",
                     "blocks": "all", "modules": list(MODULES), "base_dtype": "default"}
    return J.final


def _arm_ocd(J) -> Optional[str]:
    """T6 OCD-S2 = scripts/xl_ctw_r1.py ocd_train: teacher labels for DE/RU from the parent, xl.rpw.train_arm("OCD",
    arm_spec("OCD", nb), "S2", ...), 300 steps, Phase 1 assets."""
    import xl.rpw as R
    S = J.S
    F = _facts(S, J.split)
    A1 = _phase1_assets(S)
    tl = {l: R.teacher_labels(S["m"], S["tok"], F, A1, J.world, l) for l in ("de", "ru")}
    J.log["teacher_label_gold_match"] = {l: round(100 * sum(v["gold_match"] for v in tl[l].values())
                                                  / max(1, len(tl[l])), 1) for l in tl}
    spec = R.arm_spec("OCD", S["nb"])
    return _rpw_run(J, R, "OCD", spec, F, A1, _steps(J, R.STEPS["S2"]), tlabels=tl)


def _arm_rd(J) -> Optional[str]:
    """T7 RD-K4 = scripts/xl_ctw_r1.py rd_train(K=4): the parent's self-translations (computed once for the 8
    languages of KSETS[8], as recorded), the parent's answers to the English-fact teacher, xl.rpw.train_arm with
    examples=..., 300 steps. Logs the 4 training languages and the seen / held-out study test languages.
    T7+HI (v5 D6): spec["langs"] = KSETS[4] + hi (K = 5). A language outside KSETS[8] (hi) gets its own
    self-translation call, added to S["rd_tr"], so the recorded KSETS[8] translations are untouched."""
    import xl.ctw_rd as RD
    import xl.rpw as R
    from xl.study.langs import TEST
    S = J.S
    K = J.spec["K"]
    langs = list(J.spec.get("langs") or RD.KSETS[K])
    if len(langs) != K or langs[0] != "en":
        raise ValueError(f"RD: K = {K} but languages {langs}")
    A1 = _phase1_assets(S)
    _rd_translations(S, A1, langs)
    F = _facts(S, J.split)
    ex, dlog = RD.build_examples(S["m"], S["tok"], F, A1, J.world, langs, S["rd_tr"],
                                 keep_unfinished=bool(S.get("dry") or S.get("dry_steps")))
    if not ex:
        raise ValueError(f"RD-K{K} {J.split}{J.world}: no training examples ({dlog['dropped']})")
    J.log["rd"] = {"K": K, "langs": list(langs), "test_seen": [l for l in TEST if l in langs],
                   "test_held_out": [l for l in TEST if l not in langs],
                   "translations_kept": {l: sum(len(v["kept"]) for v in d.values()) for l, d in S["rd_tr"].items()},
                   "data": {k: v for k, v in dlog.items() if k != "samples"}, "samples": dlog.get("samples")}
    spec = RD.spec_for(S["nb"])
    if J.spec.get("answer"):
        spec = dict(spec, answer=J.spec["answer"])              # B4 (v7): hard CE on the teacher's greedy tokens
    return _rpw_run(J, R, J.spec.get("recipe", f"RD-K{K}"), spec, F, A1, _steps(J, R.STEPS["S2"]),
                    examples=(ex, dlog))


def _rd_translations(S, A1, langs: Sequence[str]) -> Dict:
    """S["rd_tr"]: the parent's self-translations of the EN training phrasings (xl.ctw_rd.translations), computed
    once for the 8 languages of KSETS[8] as recorded; a language outside them gets its own call, added alongside."""
    import xl.ctw_rd as RD
    if S.get("rd_tr") is None:
        S["rd_tr"] = RD.translations(S["m"], S["tok"], A1, RD.KSETS[8])
    extra = [l for l in langs if l != "en" and l not in S["rd_tr"]]
    if extra:
        S["rd_tr"].update(RD.translations(S["m"], S["tok"], A1, ["en"] + extra))
    return S["rd_tr"]


# ---------------------------------------------------------------- v7 §B: B1, B5, B2 (B4 = _arm_rd with answer="ce")
def v7_values(facts: List[dict]) -> List[Tuple[str, str]]:
    """Every (pool, answer value) of facts, in both worlds, sorted."""
    return sorted({(f["pool"], f["answer_" + w]) for f in facts for w in "AB"})


def g5c_prompt(A, pool: str, value: str, lang: str) -> str:
    """Part G5c's word-translation prompt for one value and language, built exactly as xl.study.geometry.g5 builds it:
    Dumas et al.'s format, G5_SHOTS demonstrations drawn from the other non-year pool values with a label in lang by
    random.Random(f"{G_SEED}:{pool}:{value}:{lang}"). tests/study/test_train_v7.py checks it equals g5's prompt."""
    from xl.study import geometry as G
    en_lab = A.canonical(pool, value, "en")
    rows = [(A.canonical(p, v, "en"), A.canonical(p, v, lang)) for _, p in G._pools() if p != "years"
            for v in A.pool_labels(p) if A.has_label(p, v, lang)]
    rows = [s for s in rows if s[0] != en_lab]
    rng = random.Random(f"{G.G_SEED}:{pool}:{value}:{lang}")
    return G.g5_prompt(rng.sample(rows, min(G.G5_SHOTS, len(rows))), en_lab, lang)


def v7_translations(S, facts: List[dict], langs: Sequence[str] = V7_LANGS) -> Dict:
    """The parent's translation of every answer value of facts (both worlds) into langs with the G5c prompt: greedy
    (xl.study.geometry.greedy_texts, G5_MAX_NEW tokens), cut at the closing quote as G5c cuts it. Computed once per
    model and cached in S["v7_tr"] = {lang: {pool: {value: word | None}}}. None = empty or unfinished (no closing
    quote), counted in S["v7_tr_dropped"]; dry runs keep unfinished ones, as RD does. No filtering against the labels:
    accuracy against the study labels is only logged (S["v7_tr_log"], v7_translation_log)."""
    from xl.study import geometry as G
    A, tok = S["A"], S["tok"]
    tr, drop = S.setdefault("v7_tr", {}), S.setdefault("v7_tr_dropped", {})
    todo = [(p, v, l) for l in langs for p, v in v7_values(facts) if v not in tr.get(l, {}).get(p, {})]
    if todo:
        pad = S.get("pad", tok.pad_token_id if tok.pad_token_id is not None else 0)
        gen = G.greedy_texts(S["m"], tok, [g5c_prompt(A, p, v, l) for p, v, l in todo], pad, S=S)
        keep_unfinished = bool(S.get("dry") or S.get("dry_steps"))
        for (p, v, l), g in zip(todo, gen):
            w = g.split('"')[0].strip()
            why = "empty" if not w else (None if ('"' in g or keep_unfinished) else "unfinished")
            tr.setdefault(l, {}).setdefault(p, {})[v] = None if why else w
            if why:
                drop.setdefault(l, Counter())[why] += 1
    S["v7_tr_log"] = v7_translation_log(S, langs)
    return tr


def v7_translation_log(S, langs: Sequence[str] = V7_LANGS) -> Dict:
    """Per language: values, dropped (empty / unfinished), and the share matching a study label (A.aliases; native
    digits for years, as G5c), over the values with a label; dropped ones count as wrong. "not available" if the
    language has no labels."""
    from xl.study import geometry as G
    from xl.study import langs as LG
    A, tr = S["A"], S.get("v7_tr", {})
    out = {}
    for l in langs:
        c = Counter()
        for p, d in sorted(tr.get(l, {}).items()):
            for v, w in d.items():
                c["n_values"] += 1
                if not A.has_label(p, v, l):
                    continue
                ok = {G._norm(a) for a in A.aliases(p, v, l)}
                if p == "years" and l in LG.NATIVE_DIGITS:
                    nd = LG.NATIVE_DIGITS[l]
                    ok.add(G._norm("".join(nd[int(ch)] if ch.isdigit() else ch for ch in v)))
                k = "years" if p == "years" else "words"
                c[k + ":n"] += 1
                c[k + ":ok"] += int(w is not None and G._norm(w) in ok)
        acc = {k: (round(100 * c[k + ":ok"] / c[k + ":n"], 1) if c[k + ":n"] else "not available")
               for k in ("words", "years")}
        n = c["words:n"] + c["years:n"]
        acc["all"] = round(100 * (c["words:ok"] + c["years:ok"]) / n, 1) if n else "not available"
        out[l] = {"n_values": c["n_values"], "n_with_label": {"words": c["words:n"], "years": c["years:n"]},
                  "dropped": dict(S.get("v7_tr_dropped", {}).get(l, {})), "label_match_pct": acc}
    return out


def v7_examples(S, facts: List[dict], world: str, data: str, langs: Sequence[str] = V7_LANGS
                ) -> Tuple[List[tuple], Dict]:
    """(examples, data log) of v7 B1 ("cooccur"), B5 ("separate") and B2 ("qside"): T1's English examples (qa_examples
    "en" = xl.writers.build_examples, exactly) followed by one extra example per (fact, language in langs, phrasing):
      cooccur:  the English training phrasing + "\\n" + "Answer in {English name}." (xl.ctw_rd.ANSWER_IN, after the
                question as in the battery's F2), T1's instruction and wrapper -> the parent's translation of the answer
                (v7_translations) + end of turn;
      separate: the G5c word-translation prompt of the same value and language, as G5c fed it (raw text, no chat
                template) -> the same word + the closing quote (G5c's terminator);
      qside:    T7's kept self-translated phrasings in the language (S["rd_tr"], xl.ctw_rd.train_questions) with the RD
                student prompt (xl.rpw.instruction(A1, lang), T1's wrapper) -> the English label (T1's continuation).
    B1 and B5 have the same words and the same count: a value without a translation drops both (counted)."""
    import xl.ctw_rd as RD
    import xl.rpw as R
    tok = S["tok"]
    ex, elog = qa_examples(S, facts, world, "en")
    n_lang, dropped, extra = Counter({"en": len(ex)}), Counter(), []
    if data in ("cooccur", "separate"):
        tr = v7_translations(S, facts, langs)
        for f in facts:
            value = f["answer_" + world]
            for l in langs:
                w = tr[l][f["pool"]][value]
                if w is None:
                    dropped[f"{l}:no_translation"] += len(f["questions_en"])
                    continue
                if data == "cooccur":
                    a = _label(S, w, l)
                    pairs = [(_prompt(S, q + "\n" + RD.ANSWER_IN.format(name=RD.LANG_NAME[l]), EN_INSTRUCTION), a)
                             for q in f["questions_en"]]
                else:
                    p = tok(g5c_prompt(S["A"], f["pool"], value, l))["input_ids"]
                    a = tok(w + '"', add_special_tokens=False)["input_ids"]
                    pairs = [(p, a)] * len(f["questions_en"])
                extra += pairs
                n_lang[l] += len(pairs)
    elif data == "qside":
        A1 = _phase1_assets(S)
        rd_tr = _rd_translations(S, A1, ["en"] + list(langs))
        for f in facts:
            a = _label(S, f["answer_" + world], "en")
            for l in langs:
                qs = RD.train_questions(f, l, rd_tr)
                if not qs:
                    dropped[f"{l}:no_kept_question"] += 1
                extra += [(_prompt(S, q, R.instruction(A1, l)), a) for q in qs]
                n_lang[l] += len(qs)
    else:
        raise ValueError(f"unknown v7 data kind {data!r}")
    pick = sorted({round(i * (len(extra) - 1) / 4) for i in range(5)}) if extra else []
    samples = [{"prompt": tok.decode(extra[i][0]), "continuation": tok.decode(extra[i][1])} for i in pick]
    log = {"kind": data, "langs": list(langs), "n_examples": len(ex) + len(extra), "n_T1": len(ex),
           "n_per_lang": dict(n_lang), "dropped": dict(dropped), "T1_data": elog, "samples": samples}
    if data == "qside":
        log["translations_kept"] = {l: sum(len(v["kept"]) for v in S["rd_tr"][l].values()) for l in langs}
    else:
        log["self_translation"] = S["v7_tr_log"]
    return ex + extra, log


def v7_steps(n_examples: int, n_t1: int, base: int = STEPS_FT) -> int:
    """round(base x n_examples / n_examples(T1)), halves up: T1's epochs on the larger data."""
    return int(math.floor(base * n_examples / n_t1 + 0.5))


def _arm_v7(J) -> Optional[str]:
    """v7 B1 / B5 / B2 (spec["data"] = cooccur / separate / qside): v7_examples, then T1's recipe (_fact_stage:
    answer-only CE, LoRA r16 on every block, lr 2e-4) for round(150 x n_examples / n_examples(T1)) steps, so the
    epochs of T1 (and the W0 warm-up share) are kept."""
    S, spec = J.S, J.spec
    F = _facts(S, J.split)
    ex, J.log["data"] = v7_examples(S, F, J.world, spec["data"], tuple(spec.get("langs", V7_LANGS)))
    n1 = J.log["data"]["n_T1"]
    default = v7_steps(len(ex), n1, spec["steps"])
    J.log["v7"] = {"steps_rule": "round(STEPS_FT x n_examples / n_examples(T1))", "n_examples": len(ex),
                   "n_examples_T1": n1, "steps": default,
                   "epochs": round(default * C.TRAIN["batch"] / len(ex), 3),
                   "epochs_T1": round(spec["steps"] * C.TRAIN["batch"] / n1, 3)}
    steps = _steps(J, default)
    model = _new_lora(J, spec)
    n, st = _fact_stage(J, model, ex, steps, LORA["lr"])
    path = _finish_lora(J, model) if st == "ok" else _status(J, st)
    del model
    return path


DISPATCH = {"qa": _arm_qa, "code": _arm_qa, "tt": _arm_tt, "doc": _arm_doc, "para": _arm_para,
            "anchor": _arm_anchor, "chua": _arm_chua, "ocd": _arm_ocd, "rd": _arm_rd,
            "cooccur": _arm_v7, "separate": _arm_v7, "qside": _arm_v7}


# ---------------------------------------------------------------- entry point
def train_arm(S, arm: str, split: str, world: str, out_dir: str, seed_offset: int = 0,
              ckpt_every: Optional[int] = None, steps: Optional[int] = None, steps_factor: float = 1.0) -> Dict:
    """Train one state (arm x split x world) and save it under out_dir/final. Returns {"path": final folder or None,
    "log": dict, "status": "ok" | "time_cap"}. Non-finite loss -> xl.study.common.HardStop (log written first).

    seed_offset: 1 = the second training seed (init and data order). ckpt_every: LoRA adapter folders
    out_dir/ckpt_stepNNNNN every N steps of the fact stage (None = 10 for T1, T3, T7 on P1, else none; 0 = none).
    steps: override (dry runs/tests). steps_factor: the T9 rerun hook (2 = double the steps once; logged)."""
    name, spec = arm_spec(arm)
    if ckpt_every is None:
        ckpt_every = CKPT_DEFAULT.get(name, 0) if split == "P1" else 0
    os.makedirs(out_dir, exist_ok=True)
    J = SimpleNamespace(S=S, name=name, spec=spec, split=split, world=world, seed=SEED + int(seed_offset),
                        out_dir=out_dir, final=os.path.join(out_dir, "final"), ckpt_every=int(ckpt_every or 0),
                        steps=steps, factor=float(steps_factor))
    J.log = {"arm": name, "requested": arm, "what": spec.get("what"), "kind": spec["kind"], "split": split,
             "world": world, "model": S["mid"], "seed": J.seed, "seed_offset": int(seed_offset),
             "wrapper": _wrapper(S), "nb": S["nb"], "ckpt_every": J.ckpt_every, "steps_factor": J.factor,
             "ckpts": [], "stages": [], "status": "ok"}
    if J.factor != 1:
        J.log["notes"] = [f"steps x{J.factor} (T9 rule: EN accuracy < {T9_RULE} x T1's)"]
    J.rec = _Rec(J.log, S["nb"])
    if _left(S) < _margin(S):
        J.log["status"] = "time_cap"
        _json(os.path.join(out_dir, "train_log.json"), J.log)
        return {"path": None, "log": J.log, "status": "time_cap"}
    t0 = time.time()
    ctx = _parent_off_gpu(J) if spec["kind"] in ("full", "chua") else contextlib.nullcontext()
    try:
        with ctx, train_attention():
            path = DISPATCH[spec["data"]](J)
    except HardStop:
        raise                                                     # log already written by _nonfinite / _rpw_run
    except Exception as e:                                        # noqa: BLE001 (logged, then re-raised)
        J.log["status"] = f"error: {e!r}"
        _json(os.path.join(out_dir, "train_log.json"), J.log)
        raise
    finally:
        _empty_cache()
    J.log["train_min"] = round((time.time() - t0) / 60, 3)
    J.log["final_step"] = len([s for s in J.log["stage"] if s == "fact"])
    J.log["s_per_step"] = round((time.time() - t0) / max(1, len(J.log["loss"])), 3)
    if path is not None:
        J.log["sha256"] = _sha_dir(path)
        J.log["size_mb"] = adapter_size_mb(path)
        J.log["path"] = path
    _json(os.path.join(out_dir, "train_log.json"), J.log)
    return {"path": path, "log": J.log, "status": J.log["status"]}


# ---------------------------------------------------------------- loading and weight differences
def read_meta(path: str) -> Dict:
    p = os.path.join(path, "arm.json")
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))
    if os.path.exists(os.path.join(path, "adapter_config.json")):
        return {"kind": "lora"}
    if any(f.startswith("delta-") for f in os.listdir(path)):
        return {"kind": "full"}
    raise FileNotFoundError(f"{path}: no arm.json, adapter or dW files")


def _stage1_dir(path: str, meta: Dict) -> str:
    """T11's stage-1 folder (shared by the states of one model, seed and variant), as recorded in arm.json."""
    d = meta.get("stage1_dir")
    if not d:
        raise FileNotFoundError(f"{path}: arm.json has no stage1_dir")
    return d if os.path.isabs(d) else os.path.join(path, d)


def _freeze(m):
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def load_arm(S, path: str, kind: Optional[str] = None):
    """The trained state at path (train_arm's "path"), frozen, eval mode, on the device. kind: "lora" (PeftModel on a
    fresh parent: bf16 on GPU as xl.writers.load_state, FP32 if it was trained on an FP32 base; m.disable_adapter()
    gives the parent), "full" (FP32 parent + dW; evaluated under bf16 autocast as in training) or "chua"."""
    from peft import PeftModel
    meta = read_meta(path)
    kind = kind or meta["kind"]
    mid = S["mid"]
    if kind == "lora":
        if meta.get("base_dtype") == "float32":
            base = load_model(mid, dtype=torch.float32)
            return _freeze(PeftModel.from_pretrained(base, path).to(device()))
        m, _ = W.load_state("lora", path, mid)
        return m
    if kind == "full":
        base = load_model(mid, dtype=torch.float32)
        apply_delta(base, path)
        return _freeze(base)
    if kind == "chua":
        base = load_model(mid, dtype=torch.float32)
        s1 = _stage1_dir(path, meta)
        if meta.get("stage1", "full") == "full":
            apply_delta(base, s1)
        else:
            base = PeftModel.from_pretrained(base, s1).merge_and_unload()
        return _freeze(PeftModel.from_pretrained(base, path).to(device()))
    raise ValueError(f"unknown kind {kind!r}")


def _param_name(prefix: str) -> str:
    """peft module path ("base_model.model.model.layers.3.mlp.down_proj") -> parameter name of its weight."""
    p = prefix[len("base_model.model."):] if prefix.startswith("base_model.model.") else prefix
    return p + ".weight"


def _key(name: str) -> Optional[Tuple[int, str]]:
    b = block_of(name)
    mod = name.split(".")[-2] if name.endswith(".weight") else name.split(".")[-1]
    return (b, mod) if b is not None and mod in MODULES else None


def lora_delta(path: str, model_id: Optional[str] = None) -> Dict[Tuple[int, str], torch.Tensor]:
    """{(layer, module): scale * B @ A} from a saved adapter; DoRA: the merged weight minus the parent weight
    (magnitude / ||W + sBA||_row * (W + sBA) - W, peft's merge), with W read from the parent checkpoint."""
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(path, "adapter_config.json"), encoding="utf-8"))
    sd = load_file(os.path.join(path, "adapter_model.safetensors"))
    P = ParentWeights(model_id) if cfg.get("use_dora") else None
    out = {}
    for k, A in sd.items():
        if not k.endswith(".lora_A.weight"):
            continue
        pre = k[:-len(".lora_A.weight")]
        B = sd[pre + ".lora_B.weight"]
        short = pre.split("base_model.model.")[-1]
        r = next((v for pat, v in (cfg.get("rank_pattern") or {}).items() if re.search(pat, short)), cfg["r"])
        alpha = next((v for pat, v in (cfg.get("alpha_pattern") or {}).items() if re.search(pat, short)),
                     cfg["lora_alpha"])
        scale = alpha / (math.sqrt(r) if cfg.get("use_rslora") else r)
        d = scale * (B.float() @ A.float())
        if cfg.get("use_dora"):
            W0 = P.get(_param_name(pre)).float()
            V = W0 + d
            mag = sd[pre + ".lora_magnitude_vector"].float()
            d = (mag / torch.linalg.vector_norm(V, dim=1)).view(-1, 1) * V - W0
        kk = _key(_param_name(pre))
        if kk is not None:
            out[kk] = d
    return out


def delta_weights(S, arm_path: str, kind: Optional[str] = None,
                  include_stage1: bool = False) -> Dict[Tuple[int, str], torch.Tensor]:
    """dW per (layer, module) for M6, FP32 on the CPU, modules q/k/v/o/gate/up/down_proj (weight matrices only).
    lora: scale * B @ A (DoRA: merged - parent). full: the saved dW (bf16 -> FP32). delta: any save_delta folder
    (e.g. an editor's). model: a saved full model folder minus the parent. chua: the stage-2 (fact) LoRA, relative
    to the stage-1 model; include_stage1 adds the stage-1 dW (total change from the parent)."""
    from safetensors import safe_open
    kind = kind or read_meta(arm_path)["kind"]
    if kind in ("lora", "chua"):
        out = lora_delta(arm_path, S.get("mid"))
        if kind == "chua" and include_stage1:
            meta = read_meta(arm_path)
            s1 = _stage1_dir(arm_path, meta)
            d1 = delta_weights(S, s1, "delta") if meta.get("stage1", "full") == "full" else lora_delta(s1, S.get("mid"))
            for k, v in d1.items():
                out[k] = out.get(k, 0) + v
        return out
    if kind in ("full", "delta"):
        out = {}
        for fn in sorted(os.listdir(arm_path)):
            if fn.startswith("delta-") and fn.endswith(".safetensors"):
                with safe_open(os.path.join(arm_path, fn), "pt", device="cpu") as h:
                    for k in h.keys():
                        kk = _key(k)
                        if kk is not None:
                            out[kk] = h.get_tensor(k).float()
        return out
    if kind == "model":
        P = ParentWeights(S["mid"])
        M = ParentWeights(arm_path)
        return {_key(n): M.get(n).float() - P.get(n).float() for n in M.file if _key(n) is not None}
    raise ValueError(f"unknown kind {kind!r}")


# ---------------------------------------------------------------- T11 corpus (built on the VM before T11)
def chua_paragraphs(n: int = CHUA["n_docs"], seed: int = CHUA["seed"]) -> List[str]:
    """n paragraphs of wikitext-103-raw-v1 train: non-empty lines that are not headings, sampled with seed."""
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    lines = [t.strip() for t in ds["text"] if t.strip() and not t.strip().startswith("=")]
    return random.Random(seed).sample(lines, n)


def chua_units(doc: str, unit: str = CHUA["unit"], k: int = CHUA["k"]) -> List[Tuple[str, bool]]:
    """Split a document as Chua et al. §4.2 (chua_recipe.md §1): sentences by r'(\\s*[\\.,;!?]\\s+)' (delimiters kept,
    never translated), then k-word chunks by r'(\\W+)'. Returns (piece, is_unit); joining the pieces gives doc."""
    if unit == "document":
        return [(doc, True)]
    out = []
    for i, s in enumerate(re.split(r"(\s*[\.,;!?]\s+)", doc)):
        if i % 2 or not s.strip():
            out.append((s, False))
            continue
        if unit == "sentence":
            out.append((s, True))
            continue
        t = re.split(r"(\W+)", s)
        out += [("".join(t[j:j + 2 * k]), True) for j in range(0, len(t), 2 * k)]
    return out


def chua_mix(docs: Sequence[str], translate: Callable[[List[str], str], List[str]], seed: int = CHUA["seed"],
             unit: str = CHUA["unit"], k: int = CHUA["k"], langs: Sequence[str] = CHUA["langs"],
             backcheck: Optional[Callable[[List[str], List[str], str], List[bool]]] = None) -> Tuple[List[str], Dict]:
    """Mixed-language documents: every unit gets a language drawn uniformly from langs (rng order = unit order, as
    their pseudo-code); non-English units are translated (translate(texts, lang) -> texts, batched per language),
    keeping each unit's leading/trailing whitespace. backcheck(sources, translations, lang) -> keep flags (the study's
    back-translation chrF filter); a failed unit stays English. Returns (docs, stats)."""
    rng = random.Random(seed)
    plan = []
    for d in docs:
        pieces = []
        for piece, is_unit in chua_units(d, unit, k):
            lang = rng.choice(list(langs)) if is_unit and piece.strip() else "en"
            pieces.append([piece, lang])
        plan.append(pieces)
    stats = Counter()
    for lang in langs:
        if lang == "en":
            continue
        refs = [p for pieces in plan for p in pieces if p[1] == lang]
        src = [p[0].strip() for p in refs]
        if not src:
            continue
        tr = translate(src, lang)
        ok = backcheck(src, tr, lang) if backcheck else [True] * len(src)
        for p, s, t, good in zip(refs, src, tr, ok):
            stats[f"{lang}:units"] += 1
            if good and t.strip():
                lead = p[0][:len(p[0]) - len(p[0].lstrip())]
                trail = p[0][len(p[0].rstrip()):]
                p[0] = lead + t.strip() + trail
            else:
                stats[f"{lang}:kept_english"] += 1
                p[1] = "en"
    for pieces in plan:
        for _, l in pieces:
            stats[f"share:{l}"] += 1
    return ["".join(p for p, _ in pieces) for pieces in plan], dict(stats)


def nllb_chunk_translator(translator) -> Callable[[List[str], str], List[str]]:
    """translate(texts, lang) from an English source with xl.study.assets.NLLBTranslator's model (any NLLB code,
    incl. ita_Latn, which the study language table does not list); beam search 4, max_length 128."""
    tok, model, dev = translator.tok, translator.model, translator.device

    def tr(texts: List[str], lang: str) -> List[str]:
        out = []
        tok.src_lang = CHUA_NLLB["en"]
        with torch.no_grad():
            for i in range(0, len(texts), translator.bsz):
                enc = tok(texts[i:i + translator.bsz], return_tensors="pt", padding=True).to(dev)
                gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(CHUA_NLLB[lang]),
                                     max_length=128, num_beams=4)
                out += tok.batch_decode(gen, skip_special_tokens=True)
        return out
    return tr


def build_chua_corpus(out_dir: str, translate: Callable[[List[str], str], List[str]],
                      docs: Optional[List[str]] = None, backtranslate: Optional[Callable] = None,
                      chrf_min: float = 50.0, **kw) -> Dict:
    """Writes out_dir/chua_en.jsonl (the paragraphs) and out_dir/chua_mixed.jsonl (mixed). backtranslate(texts, lang)
    -> English enables the chrF >= chrf_min filter of the study's translation rule. Returns the stats."""
    import sacrebleu
    docs = docs if docs is not None else chua_paragraphs()
    def backcheck(src, tr, lang):
        back = backtranslate(tr, lang)
        return [float(sacrebleu.sentence_chrf(b, [s]).score) >= chrf_min for s, b in zip(src, back)]
    mixed, stats = chua_mix(docs, translate, backcheck=backcheck if backtranslate is not None else None, **kw)
    os.makedirs(out_dir, exist_ok=True)
    for name, rows in (("chua_en.jsonl", docs), ("chua_mixed.jsonl", mixed)):
        with open(os.path.join(out_dir, name), "w", encoding="utf-8") as fh:
            for t in rows:
                fh.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    stats.update(n_docs=len(docs), backcheck=backtranslate is not None, chrf_min=chrf_min)
    _json(os.path.join(out_dir, "chua_stats.json"), stats)
    return stats
