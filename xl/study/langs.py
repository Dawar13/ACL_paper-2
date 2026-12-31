"""Study v4 language tables (instruction §2 "Languages and data"; §3 G judge numerals; §6 Anchoring).

Pure data, no heavy imports. Every table here is fixed by the owner instruction (v4.2, 31 Dec 2026); do not edit
values without a DECISIONS_LOG entry.

Language codes: our short codes ("en", "de", ..., "zh-Hant"). FLORES-200 codes (eng_Latn, zho_Hant, ...) are the
codes the instruction lists for the language map; FLORES_PLUS maps them to the file names of the
openlanguagedata/flores_plus dataset (which renamed zho_Hans/zho_Hant to cmn_Hans/cmn_Hant).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

SOURCE = "en"

# ---------------------------------------------------------------- test languages (§2 table)
MAIN: List[str] = ["de", "tr", "ru", "hi", "zh", "as"]        # every test
CARRIED: List[str] = ["fr", "es"]                             # carried over: Core battery only
EVAL_ONLY: List[str] = ["ur", "zh-Hant"]                      # natural experiments, evaluation only
TEST: List[str] = MAIN + CARRIED + EVAL_ONLY
ALL: List[str] = [SOURCE] + TEST

# Phase 1 languages whose labels/templates are reused unchanged (data/labels.json + data_b6, rpw loader);
# NEW languages get study assets (data_study/). Old ones are never changed.
PHASE1: List[str] = ["de", "ru", "hi", "zh", "fr", "es"]
NEW: List[str] = ["tr", "ur", "as", "zh-Hant"]
NLLB_TEMPLATE_LANGS: List[str] = ["tr", "ur", "as"]           # templates translated with NLLB-200 3.3B
OPENCC_LANGS: Dict[str, str] = {"zh-Hant": "zh"}              # derived with OpenCC s2t from this language

GROUP = {"de": "same script, related", "fr": "same script, related", "es": "same script, related",
         "tr": "same script, unrelated", "ru": "different script, related", "hi": "different script, related",
         "ur": "natural experiment", "zh": "different script, unrelated", "zh-Hant": "natural experiment",
         "as": "rare", "en": "source"}

ROLE = {**{l: "main" for l in MAIN}, **{l: "carried" for l in CARRIED}, **{l: "eval_only" for l in EVAL_ONLY},
        "en": "source"}

SCRIPT = {"en": "Latin", "de": "Latin", "fr": "Latin", "es": "Latin", "tr": "Latin", "ru": "Cyrillic",
          "hi": "Devanagari", "ur": "Perso-Arabic", "zh": "Han", "zh-Hant": "Han (traditional)",
          "as": "Bengali-Assamese"}

NAME = {"en": "English", "de": "German", "fr": "French", "es": "Spanish", "tr": "Turkish", "ru": "Russian",
        "hi": "Hindi", "ur": "Urdu", "zh": "Chinese (Simplified)", "zh-Hant": "Chinese (Traditional)",
        "as": "Assamese"}

# NLLB-200 language codes (also the FLORES-200 codes of the test languages)
NLLB: Dict[str, str] = {"en": "eng_Latn", "de": "deu_Latn", "fr": "fra_Latn", "es": "spa_Latn", "tr": "tur_Latn",
                        "ru": "rus_Cyrl", "hi": "hin_Deva", "ur": "urd_Arab", "zh": "zho_Hans",
                        "zh-Hant": "zho_Hant", "as": "asm_Beng"}
NLLB_MODEL = "facebook/nllb-200-3.3B"                        # the study translator (VM)
NLLB_REVISION = "1a07f7d195896b2114afcb79b7b57ab512e7b43e"     # pinned snapshot (scripts/study_download.py)
NLLB_DRY_MODEL = "facebook/nllb-200-distilled-600M"          # CPU dry runs only

# Wikidata label language codes per study language, in preference order (first hit is the canonical label;
# all labels/aliases of all listed codes are kept, deduplicated, as in wo/data/fetch_labels.py).
WIKIDATA: Dict[str, List[str]] = {"en": ["en"], "de": ["de"], "fr": ["fr"], "es": ["es"], "tr": ["tr"],
                                  "ru": ["ru"], "hi": ["hi"], "ur": ["ur"], "as": ["as"],
                                  "zh": ["zh-hans", "zh-cn", "zh"], "zh-Hant": ["zh-hant", "zh-tw", "zh-hk"]}
# "mul" labels are Latin script: a valid fallback only for Latin-script languages (wo/data/fetch_labels.py).
MUL_FALLBACK = {"en", "de", "fr", "es", "tr"}

# Scripts written without spaces between words: candidate continuations have no leading space
# (xl.ctw_data.continuation convention), the judge uses substring match.
NO_SPACE: Tuple[str, ...] = ("zh", "zh-Hant", "ja")

# ---------------------------------------------------------------- language map (Part G): 35 FLORES-200 languages
MAP_GROUPS: Dict[str, List[str]] = {
    "Germanic and Romance": ["eng_Latn", "deu_Latn", "nld_Latn", "swe_Latn", "fra_Latn", "spa_Latn", "ita_Latn",
                             "por_Latn"],
    "Slavic": ["rus_Cyrl", "ukr_Cyrl", "pol_Latn", "ces_Latn", "srp_Cyrl", "hrv_Latn"],
    "Indo-Iranian": ["hin_Deva", "urd_Arab", "mar_Deva", "ben_Beng", "asm_Beng", "pes_Arab"],
    "Semitic": ["arb_Arab", "heb_Hebr"],
    "Turkic": ["tur_Latn", "azj_Latn", "kaz_Cyrl"],
    "East Asian": ["zho_Hans", "zho_Hant", "jpn_Jpan", "kor_Hang"],
    "Other": ["ind_Latn", "vie_Latn", "swh_Latn", "fin_Latn", "hun_Latn", "tam_Taml"],
}
MAP35: List[str] = [c for g in MAP_GROUPS.values() for c in g]
MAP_GROUP_OF: Dict[str, str] = {c: g for g, cs in MAP_GROUPS.items() for c in cs}

# FLORES-200 code -> openlanguagedata/flores_plus file stem (dev/<stem>.jsonl, devtest/<stem>.jsonl).
# flores_plus renamed the two Chinese sets (checked against the dataset tree on 31 Dec 2026); all others are equal.
FLORES_PLUS_RENAMED = {"zho_Hans": "cmn_Hans", "zho_Hant": "cmn_Hant"}
FLORES_PLUS: Dict[str, str] = {c: FLORES_PLUS_RENAMED.get(c, c) for c in MAP35}

# study language code -> flores_plus file stem (the test languages are all in MAP35)
FLORES: Dict[str, str] = {l: FLORES_PLUS[NLLB[l]] for l in ALL}

# Natural-experiment pairs (FLORES-200 codes), exactly as listed in §2
PAIRS: List[Tuple[str, ...]] = [
    ("hin_Deva", "urd_Arab"),               # one spoken language, two scripts
    ("srp_Cyrl", "hrv_Latn"),               # nearly one language, two scripts
    ("zho_Hans", "zho_Hant"),               # one language, two character sets
    ("rus_Cyrl", "ukr_Cyrl"),               # related languages, same script
    ("ben_Beng", "asm_Beng"),               # closely related languages, same script
    ("tur_Latn", "azj_Latn", "kaz_Cyrl"),   # one family, Latin vs Cyrillic
]
PAIR_NOTES: Dict[Tuple[str, ...], str] = {
    PAIRS[0]: "one spoken language, two scripts",
    PAIRS[1]: "nearly one language, two scripts",
    PAIRS[2]: "one language, two character sets",
    PAIRS[3]: "related languages, same script",
    PAIRS[4]: "closely related languages, same script",
    PAIRS[5]: "one family, Latin vs Cyrillic",
}

# ---------------------------------------------------------------- yes/no words (§2, fixed list; score first tokens)
YESNO: Dict[str, Tuple[str, str]] = {
    "en": ("Yes", "No"),
    "de": ("Ja", "Nein"),
    "fr": ("Oui", "Non"),
    "es": ("Sí", "No"),
    "tr": ("Evet", "Hayır"),
    "ru": ("Да", "Нет"),
    "hi": ("हाँ", "नहीं"),
    "ur": ("ہاں", "نہیں"),
    "zh": ("是", "否"),
    "zh-Hant": ("是", "否"),
    "as": ("হয়", "নহয়"),
}

# ---------------------------------------------------------------- numerals (§2; judge §3 G)
# Ranking uses Western digits (as in Phase 1). The generation judge also accepts these native digits and a
# trailing 年 for zh / zh-Hant.
NATIVE_DIGITS: Dict[str, str] = {
    "hi": "०१२३४५६७८९",        # Devanagari  U+0966..U+096F
    "ur": "۰۱۲۳۴۵۶۷۸۹",        # Extended Arabic-Indic  U+06F0..U+06F9
    "as": "০১২৩৪৫৬৭৮৯",        # Bengali  U+09E6..U+09EF (Assamese uses the Bengali digits)
}
YEAR_SUFFIX: Dict[str, str] = {"zh": "年", "zh-Hant": "年"}


def to_native_digits(s: str, lang: str) -> str:
    """Western digits -> the language's native digits (unchanged for languages without NATIVE_DIGITS)."""
    d = NATIVE_DIGITS.get(lang)
    return s if d is None else s.translate(str.maketrans("0123456789", d))


def to_western_digits(s: str) -> str:
    """Any native digit of NATIVE_DIGITS (and any other Unicode decimal digit) -> Western digits."""
    import unicodedata
    return "".join(str(unicodedata.decimal(ch)) if ch.isdecimal() else ch for ch in s)


# ---------------------------------------------------------------- answer classes (§2, for H20)
ANSWER_CLASS: Dict[str, str] = {
    "founding_year": "number",
    "hq_country": "proper",
    "founding_city": "proper",
    "sport": "common",
    "logo_color": "common",
    "mascot": "common",
}
RELATIONS: List[str] = ["hq_country", "founding_city", "founding_year", "sport", "logo_color", "mascot"]
POOL_OF: Dict[str, str] = {"hq_country": "countries", "founding_city": "cities", "founding_year": "years",
                           "sport": "sports", "logo_color": "colors", "mascot": "animals"}

# ---------------------------------------------------------------- transliteration (F10, anchoring), ICU via PyICU
# Deterministic; label it approximate. Precomputed on the laptop into data_study/translit.json (the VMs have no
# PyICU); runtime code reads that file.
TRANSLIT_ICU: Dict[str, str] = {
    "ru": "Latin-Cyrillic",
    "hi": "Latin-Devanagari",
    "ur": "Latin-Arabic",
    "as": "Latin-Bengali",
}
TRANSLIT_LANGS: List[str] = list(TRANSLIT_ICU)

# ---------------------------------------------------------------- anchoring (T12, §6), fixed
ANCHOR_SEED = 310102
ANCHOR_LANGS: List[str] = MAIN + ["ur"]      # §6: main languages (training) + ur (its translit sentence is listed)
OPTIONS_SEED = 310101                        # F5 distractors (used by the battery, recorded here for reference)


def check_tables() -> None:
    """Cheap self-consistency asserts (run by the tests)."""
    assert len(MAP35) == 35 and len(set(MAP35)) == 35
    assert set(TEST) == set(MAIN) | set(CARRIED) | set(EVAL_ONLY) and len(TEST) == 10
    assert set(YESNO) == set(ALL)
    assert set(NLLB) == set(ALL) and set(WIKIDATA) == set(ALL)
    assert all(NLLB[l] in MAP35 for l in ALL)
    assert all(len(d) == 10 for d in NATIVE_DIGITS.values())
    assert set(ANSWER_CLASS) == set(RELATIONS) == set(POOL_OF)
    assert all(c in MAP35 for p in PAIRS for c in p)
