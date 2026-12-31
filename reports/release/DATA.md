# Data generator, seeds and exact commands

Everything below is deterministic, runs on a CPU, and needs no model. The exceptions are the NLLB translation
steps (marked VM), which need a GPU and the pinned NLLB snapshot. No large language model writes any data.

All commands run from the repository root (`repo/write-once`, branch `study-v4`) with Python 3.12. The code is not
copied into this folder; the entry points are listed with their sha256 at the end, as they stood when this release
was built (HEAD `5fb9775201722eace776b310890ab4bd8b3a5ada`; none of the files listed here had uncommitted changes).

## 1. Synthetic facts (P1/P2, worlds A/B)

Invented company names, each with 4 of the 6 relations (headquarters country, founding city, founding year,
sponsored sport, logo colour, mascot animal). In world B exactly 2 of each entity's 4 facts take a different value.
Within each relation and split, the A answers are balanced over the value pool. The changed subset gets a
derangement for B, so both worlds have the same answer histogram. Splits never share entities.

| File (in `facts/`) | What | Built by | Seed |
|---|---|---|---|
| `facts_v2.jsonl` | 5,432 facts, 14 splits (P1, P2, D, C1-C4, V, T1-T3, SEL: 400 facts each; CONF 600; FX 32) | `xl.data.build_splits` | `xl.config.MASTER_SEED = 270128` (names: `Random("270128:names")`; split `s`: `Random("270128:assign:<s>")`) |
| `splits_manifest.json` | per-split entity-id sha256, counts, derangement fallbacks | same call | same |
| `dev_facts.jsonl` | 100 new entities x 4 facts (split `DEV`), the dev set on which every layer / alpha / band choice is made | `scripts/xl_ctw_build_data.py` (`build_dev`) | `xl.ctw_data.DEV_SEED = 300101` |
| `anchors.json` | anchored / unanchored halves of the P1 entities (T12) and the English identity texts | `scripts/study_build_data.py` | `random.Random(310102)` |

The study's final numbers use P1 and P2 only. The other splits are Phase 1 splits, kept because the generator draws
them in one pass: dropping them would change P1 and P2.

Commands:

```
# facts_v2.jsonl + splits_manifest.json + templates_en_v2.json (writes into the folder given)
python -c "from xl.data import build_splits; build_splits('data')"
#   (the Phase 1 entry point `python -m xl.run prepare --data data` calls the same function, but also fetches
#    Belebele and OPUS-100, which the study does not use)

# dev_facts.jsonl (the same script also builds the CTW mLAMA and FLORES files from the two archives)
python scripts/xl_ctw_build_data.py --mlama <mlama1.1.zip> --flores <flores200_dataset.tar.gz>
```

Checked for this release, on the laptop, into a scratch folder: `build_splits` reproduces `facts_v2.jsonl`
(sha256 `88fbe3144b7b77e221ff0a6bedb5a2b8b30eb10971d3ecea6b2ce6b4c7d5c9a5`), `splits_manifest.json`
(`8df243277b84f5450498cfbfc7411fe4cfd36ce91fcc4b15bec9448c83b913b1`), and `build_dev` reproduces
`dev_facts.jsonl` (`c0c13294ffa5fa0e42f683585058f5b42073b25bfe812e2cd05f7c59b93adb14`), byte for byte.

Not included: `data/facts.jsonl` (30.7 MB, sha256 `307db5da29f88ca9b2ebdaf1d0d33b66427f0676febe83e0715827bb84959a2d`).
It is the original `wo/data/make_facts.py` output (`--seed 0`), which the study does not use. Its name generator and
value pools (`wo.data.make_facts.POOLS`, `RELATIONS`, `make_names`) are what `xl.data` builds on.

## 2. Answer labels (Wikidata)

Value pools with Wikidata QIDs: `labels/pools.json` (years have no QID and are written with Western digits in every
language). Labels and aliases come from Wikidata by QID; no manual override is used for the study languages.

```
# Phase 1 languages (en, de, fr, ru, hi, ar, zh)
python -m wo.data.fetch_labels --pools data/pools.json --langs en,de,fr,ru,hi,ar,zh --out data/labels.json
# B6 languages (es, ja, ko; fills the empty es/fr/zh/ja/ar/ko lists of labels.json): scripts/xl_dossier_b6.py
#   -> data_b6/labels_b6.json
# Study languages (tr, ur, as, zh-Hant): laptop, network for Wikidata only; raw API responses cached
python scripts/study_build_data.py              # fetch or reuse data_study/raw/, build, finalize
python scripts/study_build_data.py --offline    # rebuild from the cached raw responses only
```

The study merge rule is `xl.study.assets.load_assets`. It starts from `labels.json`, fills each empty
es/fr/zh/ja/ar/ko list from `labels_b6.json`, and then adds only the new languages from `labels_study.json`. Phase 1
languages are never changed. A zh-Hant label missing on Wikidata would fall back to OpenCC s2t of the zh label and be
flagged; none was needed (`zh_hant_opencc` is empty). Fifteen values have no Assamese label on Wikidata and are left out
of the Assamese pool (`labels_study.json` -> `dropped`).

## 3. Templates, frames and their chrF (NLLB round trip)

| Languages | Translator | Filter | Raw scores |
|---|---|---|---|
| de, fr, ru, hi, zh (Phase 1) | NLLB-200-distilled-600M, rev `f8d333a098d19b4fd9a8b18f94170487ad3f821d` | back-translation chrF >= 45, placeholder survives; then the manual fixes of `wo/data/fix_templates.py` | `templates_<l>_report.json` |
| es (B6) | same model and rule, run by `scripts/xl_dossier_b6.py` | same | `templates_es_report.json` |
| ru held-out (Gear 0b) | new phrasings checked with the same NLLB-600M (`scripts/xl_gear0b_checks.py`) | C1-C5, chrF >= 45 vs the closest same-relation English template and higher than vs other relations | `templates_ru_gear0b_checks.json` |
| tr, ur, as (study) | NLLB-200 3.3B, rev `1a07f7d195896b2114afcb79b7b57ab512e7b43e` | back-translation chrF >= 50, placeholder survives (4 candidates; if none passes, the best is kept and flagged `below_filter`) | `nllb_report.json` |
| frames, all languages except en and zh-Hant | NLLB-200 3.3B, same rule (chrF >= 50) | a yes/no frame with no passing candidate is dropped | `nllb_report.json`, `frames.json` -> `_chrf` |
| zh-Hant | OpenCC s2t (1.4.2) of the zh templates and frames | none (deterministic conversion) | none |

```
# Phase 1 (laptop or VM): translate, then the manual fixes
python -m wo.data.translate_templates --templates data/templates_en.json --langs de,fr,ru,hi,ar,zh --out data/
python -m wo.data.fix_templates --data data --langs de,ru,hi
# Study languages: VM job "assets" (NLLB-200 3.3B), then finalize on the laptop
python scripts/study_assets_vm.py --run runs/study/assets --max-minutes 40
python scripts/study_build_data.py --finalize   # zh-Hant frames (OpenCC), coverage.json, MANIFEST.json
```

`templates/chrf_by_item.tsv` gives one row for each template, instruction, relation name and frame that the study
uses (443 rows, 11 languages), with the chrF of the exact string kept. Manual fixes carry the chrF of the NLLB output
they replaced. Phase 1 translated the instruction and the relation names without a chrF check, so those rows have no
score.

## 4. External data (not included; see README for licences)

```
python scripts/study_fetch_external.py          # flores, mlama, eclektic, bmike, clktx, lang2vec into data_study/ext/
```

Sources, pinned revisions, input and output sha256, and licence notes are in `external/data_study_ext_MANIFEST.json`.
That manifest also records the sha256 of the code that built the files. `scripts/study_fetch_external.py` still
matches it. `xl/study/bench.py` has changed since (recorded `4481c9f6...`, now `90d3e631...`, §6), in commit `52a3eda`. To rebuild
these files exactly, use `xl/study/bench.py` from commit `8c79de4e41cd5793cef6ffd1c110009abd7efc18`, which has the
recorded hash.
Outputs, 12.8 MB in total, not included here:

| File | sha256 |
|---|---|
| `data_study/ext/flores_dev.json` | `74c5a83bf8655a56605f70da3b1454d2e43d74c429b38fe16ae900ada562fab9` |
| `data_study/ext/flores_devtest200.json` | `733b0301ed180e240c68e62b4cbd9311c15c041b39e67ee5dd57c1f96b46ec53` |
| `data_study/ext/mlama_candidates_main.jsonl` | `b4bfe18b1cd095231eb92205f211ad3bf835fb81bd0b3e5a3f3280261aaa6a52` |
| `data_study/ext/mlama_pools_main.json` | `fabc62404c8a4a7a0e02f837f3c763ffe0eaa27c95edd22a714f454e48f36b13` |
| `data_study/ext/eclektic.jsonl` | `fb052bfd075a800c022ca9e2493556d4e7d553aa25ab48d8514906b92a1916d9` |
| `data_study/ext/bmike53_zsre500.jsonl` | `b17c25a7fefd44ed4d9da547e354d124b8c612693e3c8936b7b30254f50ccc2f` |
| `data_study/ext/lang2vec_distances.json` | `523c0df56f8bc46fc68abe0e9c1957fd6705f352a1c9d8017b90918b3b046da8` |

The T11 training corpus (Chua et al. baseline: WikiText-103 paragraphs, mixed with NLLB-200 3.3B, chrF >= 50) is
built in the same VM job by `xl.study.train.build_chua_corpus`, using `xl.study.train.CHUA["seed"] = 42` and 6,400
paragraphs. It is not included either: `data_study/chua/chua_en.jsonl`
`c5939b7f20b9ee6b16b66e185e42585c3bb83743e37cd9e5a37d2bfdea03acac`, `chua_mixed.jsonl`
`07cc78d694355cf2baded8c4c4948bf93d3b5d840ee7d321932c910bbb36a96c`.

## 5. All seeds

| Seed | Where | Used for |
|---|---|---|
| 270128 | `xl/config.py` `MASTER_SEED` | entity names, split assignment, worlds A/B (`facts_v2.jsonl`); fine-tuning seed (`xl/study/train.py` `SEED`; the second seed is 270129 via `seed_offset=1`); Part G folds, control labels, permutations (`xl/study/geometry.py` `G_SEED`) |
| 300101 | `xl/ctw_data.py` `DEV_SEED`; `"300101:mlama"` `MLAMA_SEED` | dev facts; mLAMA candidate sampling |
| 310101 | `xl/study/langs.py` `OPTIONS_SEED` (= `xl/study/battery.py` `SHOWN_SEED`) | distractors and order of the shown options (F5) |
| 310102 | `xl/study/langs.py` `ANCHOR_SEED`; `scripts/study_build_data.py` | anchored / unanchored P1 entities |
| 310103 | `xl/study/bench.py` `BMIKE_SEED` | the 500 BMIKE-53 zsRE edits |
| 270129 | `xl/study/metrics.py` `SEED`, `CHANCE_SEED`; `xl/study/geometry.py` `BOOT_SEED`; `xl/study/mech.py` `SEED`; `scripts/study_jobs.py` `SEED` | bootstrap draws, chance simulations, permutation tests, mechanism sampling, ECLeKTic item order |
| 42 | `xl/study/train.py` `CHUA["seed"]` | Chua baseline corpus sampling and mixing |
| 0 | `wo/data/make_facts.py --seed` | the original `data/facts.jsonl` only (not used by the study) |

`xl/study/common.py` holds no seeds (only the `TimeUp` / `HardStop` exceptions and `check_time`).

## 6. Entry points (sha256 at release)

| File | sha256 |
|---|---|
| `wo/data/make_facts.py` | `0dc3970cbf654cea45e3451b6fd71b283044d6d4bb3bb95952f03b32cfc96f2d` |
| `wo/data/fetch_labels.py` | `3a059414765db4ca0302f91dd8fb3eea96871128a5ca912fa1859640f8ad3989` |
| `wo/data/translate_templates.py` | `5ca3419a7dbb0ba78a07c00f3f99583cf28eb391f0e747c1abbbb087a2be5943` |
| `wo/data/fix_templates.py` | `4c03c3e9568e233d5dc310c770a92654d2b00c533cd28c679a4ea8cf67695ee5` |
| `xl/config.py` | `37d318a3eb5cdc5e3167ce81ff215479cac88202db8f80cc5fa932b9ef48cfaa` |
| `xl/data.py` | `cbd708d77ee3814e0e02e78495b5cdbd3ea49ba91975417350c7d417d853fd97` |
| `xl/ctw_data.py` | `1372f5ef458c3ed97d3f9a8d55588454a01b689b20b930a33d10495b615e4e76` |
| `scripts/xl_ctw_build_data.py` | `a61c0df9f812a444a4ccf72fd57c485be9ce104c8dddf50c43f7d2d9a48e28ef` |
| `scripts/xl_gear0b_checks.py` | `fb9245d71bb7ca6d891703342aa1bf57fce6e923fb863ba8af60428e7ac952c6` |
| `scripts/study_build_data.py` | `5da1e3f13ecaf8aa3664c9affbb5213c1e21f8aef62c10796dd01fd0db1b28be` |
| `scripts/study_assets_vm.py` | `5eea48c916dcdd6a8dd3c4149dcd8dd42556e279776d933046b6bcda90736112` |
| `scripts/study_fetch_external.py` | `00ec3ed5601cde834a20be2a13b324ddd68ae89d30e2ec1f7b596a5e96e13bf6` |
| `xl/study/assets.py` | `d50eb5f672806c79937906878823846d15d7c7dbbc34bcd83a66da9f00636676` |
| `xl/study/langs.py` | `019a9782828f628c3a3ca997cd75ea39f52afaace6ab2879d145b9fd608bf5e7` |
| `xl/study/bench.py` | `90d3e6314ef310f4b47921d9c41674325af5489eb8d2c14b18798fa199f0b9c3` |
| `xl/study/judge.py` (copied to `judge/`) | `1e665f39489f3957541334a09269a4812aac1c9bff650b2dbe542d1479de3791` |
| `xl/study/geometry.py` (LAPE: `lape_identify`, `lape_sets`) | `f17429ec1e8298d264043614dfdde8fce8633691e2661fff829ee7010c337405` |
| `scripts/study_geo_vm.py` | `df39429a93cbb0d06258aa1ff2a9de53fd669b743f1b27ac64ee658e499acc5b` |
| `scripts/study_download.py` | `51f6c2623fb59f2e4d75d9c9302cc94b8f62d28e0480ef6d025a65eda522c2c6` |
