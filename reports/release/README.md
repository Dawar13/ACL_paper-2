# Reproducibility release: the "Found but Not Said" study (v4)

This folder holds what the paper needs to be reproduced, without weights. That is: the synthetic facts with their
seeds, the question templates and prompt frames in every study language with their NLLB round-trip chrF, the
Wikidata labels and QIDs of the answer values, the generation judge v2, and the LAPE neuron index lists per model.

**Not included:** model weights or adapters, hidden states or activations, per-item predictions (those are in
`xl_out/`, outside the repository), and the external datasets. The external datasets are listed by source, pinned
revision and sha256 in `DATA.md` §4 and `external/`.

The study languages are en, de, fr, es, ru, hi, zh, zh-Hant, tr, ur and as. The Phase 1 files also carry ar, ja
and ko labels, which the study does not use.

Built on 1 Jan 2027 from branch `study-v4`, HEAD `5fb9775201722eace776b310890ab4bd8b3a5ada`, on a CPU. Every
file was copied unchanged, except the derived tables made by `tools/` and the three text files written here.

## Files

### `facts/`: synthetic facts (see `DATA.md` §1 for the commands and seeds)

| File | What | Copied from |
|---|---|---|
| `facts_v2.jsonl` | 5,432 facts: invented companies x 4 of 6 relations, answers in world A and world B; 14 splits, of which P1 and P2 (400 facts each) give the final numbers | `data/facts_v2.jsonl` |
| `splits_manifest.json` | seed 270128, per-split counts, entity-id sha256 | `data/splits_manifest.json` |
| `dev_facts.jsonl` | the dev split (100 entities, seed 300101) on which every choice of layer, alpha or band is made | `data_ctw/dev_facts.jsonl` |
| `anchors.json` | anchored / unanchored halves of the P1 entities (seed 310102) and the identity texts in 7 languages | `data_study/anchors.json` |

### `templates/`: question templates, prompt frames, chrF (see `DATA.md` §3)

| File | What | Copied from |
|---|---|---|
| `chrf_by_item.tsv` | **one row per final string** (443 rows): language, kind (template, instruction, relation name, frame, yes/no question), relation, text, back-translation chrF, threshold, translator, note. Built by `tools/build_chrf_table.py` from the files below | derived |
| `templates_en.json`, `templates_en_v2.json` | English templates: the translation source, and the study's English set (6 seen + 2 held-out per relation) | `data/` |
| `templates_{de,fr,ru,hi,zh}.json` | Phase 1 templates (NLLB-200-distilled-600M, chrF >= 45, then manual fixes) | `data/` |
| `templates_{de,fr,ru,hi,zh}_report.json` | their chrF reports: NLLB output, back-translation, chrF; manual fixes as `{"nllb", "manual"}` | `data/` |
| `templates_es.json` | Spanish templates (B6 dossier, same pipeline) | `data_b6/` |
| `templates_es_report.json` | their chrF report | `xl_out/dossier/vm_copy/x/runs/xl_v2/dossier/b6_templates/` |
| `templates_ru_gear0b_checks.json` | checks and chrF of the Russian held-out phrasings that replaced the originals in Gear 0b | `xl_out/runs/xl_v2/gear0b_checks.json` |
| `templates_{tr,ur,as}.json` | study templates (NLLB-200 3.3B, chrF >= 50, placeholder must survive) | `data_study/` |
| `templates_zh-Hant.json` | OpenCC s2t of `templates_zh.json` (no translation) | `data_study/` |
| `frames.json` | prompt frames per language: yes/no questions, "Answer in English.", options header, "Answer with the number.", yes/no words; `_chrf` per frame | `data_study/` |
| `sources_en.json` | the English sources that the study translated | `data_study/` |
| `nllb_report.json` | every NLLB-200 3.3B candidate of the study run (1,861): source, output, back-translation, chrF, kept or not, and why | `data_study/` |

Back-translation chrF of the question templates as used (from `chrf_by_item.tsv`):

| Language | Templates | min chrF | mean chrF | Translator, threshold |
|---|---|---|---|---|
| de | 28 | 45.5 | 75.5 | NLLB-600M, 45 |
| fr | 28 | 45.2 | 78.2 | NLLB-600M, 45 |
| es | 30 | 45.2 | 68.9 | NLLB-600M, 45 |
| ru | 29 | 47.1 | 72.5 | NLLB-600M, 45 |
| hi | 30 | 46.8 | 72.6 | NLLB-600M, 45 |
| zh | 25 | 48.6 | 67.5 | NLLB-600M, 45 |
| zh-Hant | 25 | (zh values) | | OpenCC s2t of zh |
| tr | 30 | 51.0 | 67.2 | NLLB-3.3B, 50 |
| ur | 30 | 51.6 | 72.4 | NLLB-3.3B, 50 |
| as | 29 | 50.5 | 68.7 | NLLB-3.3B, 50 |

Caveats, which the TSV marks row by row:
- A manually fixed template carries the chrF of the NLLB output it replaced.
- Phase 1 did not score the instruction or the relation names (`wo/data/translate_templates.py` scores question
  templates only), so those rows have no chrF.
- In tr, ur and as, an instruction or relation name with no candidate at chrF >= 50 keeps its best candidate. It is
  flagged in `_source.below_filter`, and the TSV gives that candidate's chrF.

### `labels/`: answer values, Wikidata QIDs and labels (see `DATA.md` §2)

| File | What | Copied from |
|---|---|---|
| `answer_values.tsv` | **one row per answer value** (126): pool, relation, English value, QID, canonical label in each of the 11 languages, alias count. Built by `tools/build_answer_values.py` with the study's merge rule | derived |
| `pools.json` | the 6 value pools with their Wikidata QIDs (years have none) | `data/` |
| `labels.json`, `labels_meta.json` | Phase 1 labels and aliases (en, de, fr, ru, hi, ar, zh); documented preferred-label choices | `data/` |
| `labels_b6.json` | es, ja, ko labels; also fills the empty fr, ar and zh lists | `data_b6/` |
| `labels_study.json` | tr, ur, as and zh-Hant labels and aliases by QID, with the rule, per-value sources, and the values dropped for lack of a label | `data_study/` |
| `wikidata_raw_00.json`, `wikidata_raw_01.json` | the raw `wbgetentities` responses `labels_study.json` was built from (fetched 31 Dec 2026) | `data_study/raw/` |
| `labels_verify.json` | Phase 1 labels compared with Wikidata on 31 Dec 2026 (Phase 1 labels are never changed) | `data_study/` |
| `coverage.json` | per-language pool sizes, chance rule, usable relations, NLLB summary | `data_study/` |
| `translit.json` | precomputed ICU transliterations into ru, hi, ur, as (used by judge v2) | `data_study/` |

Assamese has no Wikidata label for 15 values (3 cities, ice hockey, 7 colours, 4 animals). Those values are dropped
from the as pools, as `labels_study.json` records.

### `judge/`: generation judge v2

| File | What | Copied from |
|---|---|---|
| `judge.py` | judge v2, unchanged | `xl/study/judge.py` |
| `test_judge.py` | its unit cases per language (inflections, apostrophes, digit systems, 年) | `tests/study/test_judge.py` |

### `lape/`: LAPE neuron index lists

| File | Model |
|---|---|
| `lape_sets_Qwen2.5-7B-Instruct.json` | Qwen/Qwen2.5-7B-Instruct |
| `lape_sets_Llama-3.1-8B-Instruct.json` | meta-llama/Llama-3.1-8B-Instruct |
| `lape_sets_Mistral-7B-Instruct-v0.3.json` | mistralai/Mistral-7B-Instruct-v0.3 |
| `lape_sets_Qwen2.5-14B-Instruct.json` | Qwen/Qwen2.5-14B-Instruct |

All four are copied from `xl_out/study/geo/x/runs/study/geo/G_<model>/G/lape_sets.json`. The copies on the other
VMs (`q7-core`, `q7-abl`, `c-edit` for Qwen-7B; `l8-core`, `l8-abl`, `c-edit` for Llama-8B) are byte-identical. The
`geo2` rerun did not recompute LAPE: the decision log keeps the first run's sets, which do not use the sentence mean.
By design (study §5 coverage, `scripts/study_geo_vm.py`), no sets exist for Qwen2.5-1.5B-Instruct (G1, G2 only),
Qwen2.5-7B or Llama-3.1-8B (base models, G1 and G3 only).

Format: `sets[lang][layer] = [FFN neuron indices]`, with layer the decoder block index as a string. Languages are
en, de, tr, ru, hi, zh, as. Also included: `rule` (Tang et al. 2024 thresholds: top_rate 0.01, filter_rate 0.95,
activation_bar_ratio 0.95), `corpus` (FLORES-200 dev, one sentence per sequence, activation
`act_fn(gate_proj(x)) > 0`), `nb`, `d_ff`, `n_tokens`, `size` per language, a layer histogram `hist`, and the
pairwise `overlap` (counts and Jaccard). Code: `xl/study/geometry.py` (`lape_identify`, `lape_sets`), run by
`scripts/study_geo_vm.py`.

### `external/`: manifests of the data not included

| File | What | Copied from |
|---|---|---|
| `data_study_ext_MANIFEST.json` | ECLeKTic, BMIKE-53, mLAMA, FLORES-200, lang2vec, CLKTX: source, revision, input and output sha256, licence note, what is missing | `data_study/ext/MANIFEST.json` |
| `data_study_MANIFEST.json` | sha256 of every file in `data_study/` | `data_study/MANIFEST.json` |
| `data_ctw_MANIFEST.json`, `data_ctw_LICENSES.md` | the same for `data_ctw/` (dev facts, mLAMA, FLORES) | `data_ctw/` |

### Other files

| File | What |
|---|---|
| `DATA.md` | the data generator: exact command lines, every seed, which steps need a GPU, sha256 of every entry-point script and of the data not included |
| `tools/build_chrf_table.py`, `tools/build_answer_values.py` | rebuild the two derived TSVs from this folder alone (standard library only) |
| `MANIFEST.sha256` | sha256 of every other file here |

## How to regenerate

**Data.** `DATA.md` gives the exact commands and seeds. In short, the facts are pure CPU:
`python -c "from xl.data import build_splits; build_splits('data')"` and `scripts/xl_ctw_build_data.py`. For this
release, both reproduced the files here byte for byte. The labels come from `scripts/study_build_data.py`, which
needs the network for Wikidata, or reuses the raw responses. The study templates and frames come from
`scripts/study_assets_vm.py` (GPU, NLLB-200 3.3B). The external data comes from `scripts/study_fetch_external.py`.

**Tables.** They are rebuilt from the per-item prediction files (`xl_out/study/<vm>/x/runs/study/<vm>/pred/*.jsonl.gz`)
and the VMs' `study*.json`, which are not part of the repository. Run from the repository root (CPU only):

```
python scripts/study_dx.py       [--out reports/DIAGNOSIS_FOR_METHOD.md] [--json ../../xl_out/study/dx/dx_v1.json]
python scripts/study_repairs.py  [--out ../../xl_out/study/repairs/repairs.json] [--no-tokenizers]
python scripts/study_results.py  # the final results tables (being written; see its docstring for options)
```

**Derived TSVs in this folder.** Run `python tools/build_chrf_table.py` and then `python tools/build_answer_values.py`,
from `reports/release/`.

## Pinned model revisions

From `scripts/study_download.py`, where the revisions were read from the Hub API on 31 Dec 2026. Each VM's
`study.json` also records the revision it loaded.

| Model | Revision |
|---|---|
| Qwen/Qwen2.5-7B-Instruct | `a09a35458c702b33eeacc393d103063234e8bc28` |
| meta-llama/Llama-3.1-8B-Instruct | `0e9e39f249a16976918f6564b8830bc894c89659` |
| Qwen/Qwen2.5-1.5B-Instruct | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Qwen/Qwen2.5-14B-Instruct | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` |
| mistralai/Mistral-7B-Instruct-v0.3 | `c170c708c41dac9275d15a8fff4eca08d52bab71` |
| Qwen/Qwen2.5-7B (base) | `d149729398750b98c0af14eb82c78cfe92750796` |
| meta-llama/Llama-3.1-8B (base) | `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` |
| facebook/nllb-200-3.3B (study templates, frames, anchors) | `1a07f7d195896b2114afcb79b7b57ab512e7b43e` |
| facebook/nllb-200-distilled-600M (Phase 1 and B6 templates; `xl/pivot.py`) | `f8d333a098d19b4fd9a8b18f94170487ad3f821d` |

## Judge v2: usage

`judge.py` needs only the Python standard library. With `pymorphy3` installed, Russian matching uses lemmas.
Without it, Russian falls back to the word-start rule (the VMs had `pymorphy3` and `pymorphy3-dicts-ru`). `judge_v1`
is a passthrough to the Phase 1 judge and needs the repository (`xl.evaluate`).

```python
judge_v2(output, gold, pool_sems, assets, pool, lang, answer_lang=None, third_langs=None) -> dict
# output      the model's generated text
# gold        the gold value's English key, e.g. "France" or "2005"
# pool_sems   every value of the pool (English keys): any value found in the output is recognised
# pool        countries | cities | years | sports | colors | animals
# lang        the question language; answer_lang is the language the answer is judged in
#             (default: lang; the "answer in English" test passes "en")
# returns {"cat": right-target | right-English | right-other-form | wrong-value | other-or-empty,
#          "value": the first value mentioned, "form": target | english | translit | third | year | None,
#          "n_values": number of distinct values mentioned, "correct": cat == "right-target"}
```

`assets` must provide `labels`, `canonical(pool, value, lang)`, `aliases(pool, value, lang)`,
`translit_label(en_label, lang)` and `translit_aliases(pool, value, lang)`. In the repository, the class is
`xl.study.assets.load_assets()`. From this folder alone, the following gives identical verdicts. It was checked on
12 cases across 9 languages, and its merged labels equal `load_assets()` exactly:

```python
import json, sys
sys.path.insert(0, "judge")
import judge as J

load = lambda p: json.load(open(p, encoding="utf-8"))
labels, b6 = load("labels/labels.json"), load("labels/labels_b6.json")
for pool in labels:                                     # Phase 1 rule: fill empty es/fr/zh/ja/ar/ko from B6
    for v in labels[pool]:
        for l in ("es", "fr", "zh", "ja", "ar", "ko"):
            if not labels[pool][v].get(l):
                labels[pool][v][l] = b6[pool][v][l]
for pool, d in load("labels/labels_study.json")["labels"].items():   # add the study languages
    for v, by in d.items():
        labels[pool][v].update({l: x for l, x in by.items() if l in ("tr", "ur", "as", "zh-Hant")})
translit = load("labels/translit.json")

class Assets:
    labels = labels
    def canonical(self, pool, v, lang): return v if pool == "years" else labels[pool][v][lang][0]
    def aliases(self, pool, v, lang): return [v] if pool == "years" else list(labels[pool][v].get(lang) or [])
    def translit_label(self, en, lang): return translit["labels"][lang][en]
    def translit_aliases(self, pool, v, lang):
        return list(dict.fromkeys(self.translit_label(a, lang) for a in self.aliases(pool, v, "en")))

A = Assets()
J.judge_v2("Die Firma sitzt in Frankreich.", "France", list(labels["countries"]), A, "countries", "de")
# {'cat': 'right-target', 'value': 'France', 'form': 'target', 'n_values': 1, 'correct': True}
```

The unit tests run from the repository root: `python -m pytest tests/study/test_judge.py`.

## Licences of external data

Each licence below is stated only where the repository records it: `external/data_study_ext_MANIFEST.json`
(`licence` fields) and `external/data_ctw_LICENSES.md`. Otherwise the table says "see the source". Of these
datasets, only Wikidata labels are redistributed in this folder (`labels/`). The others are listed by sha256 only.

| Data | Used for | Source (pinned) | Licence |
|---|---|---|---|
| ECLeKTic | H11 analysis | Kaggle `googleai/eclektic`, version 2 (26 Feb 2025) | CC BY-SA 4.0, the Kaggle dataset licence |
| BMIKE-53 (zsRE subset, test split) | edit benchmark, 500 edits | github.com/ercong21/MultiKnow, commit `32911d211bb4020cce46d6f593d6dbfcf1348670` | MIT per the repository README; the underlying zsRE data keeps its own terms: see the source |
| mLAMA 1.1 | native facts | cistern.cis.lmu.de/mlama/mlama1.1.zip (Last-Modified 22 Feb 2021) | CC BY-NC-SA 4.0 |
| FLORES-200 | prose, Part G, LAPE corpus | dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz (release of 14 Jul 2022) | CC BY-SA 4.0 |
| Wikidata | answer labels and aliases | www.wikidata.org API (`wbgetentities`), fetched 31 Dec 2026 | see the source |
| lang2vec / URIEL | language distances | github.com/antonisa/lang2vec, commit `82ab4457ae3a45f552b8d70310ac2a259b44c62a` | CC BY-SA 4.0 per the repository's LICENSE.txt |
| WikiText-103 (`wikitext-103-raw-v1`, train) | the T11 baseline corpus (Chua et al.) | Hugging Face dataset `Salesforce/wikitext` (revision not pinned in the code) | see the source |

CLKTX was planned but not used, because its data is not released (see `missing` in the external manifest).

## Integrity

From `reports/release/`, run `sha256sum -c MANIFEST.sha256`. It covers every file in this folder except itself.
