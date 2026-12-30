# Study v4 ("Found but Not Said"): code architecture contract

Spec: `reports/FOUND_BUT_NOT_SAID_STUDY_INSTRUCTION.md` (the what; section numbers below refer to it) and
`reports/FOUND_BUT_NOT_SAID_PROJECT.md` (the why). Branch `study-v4` of this repo. Never change files outside your
ownership list; never change existing results; existing modules (xl/*.py, scripts/xl_*.py) are reused, not edited,
unless the owner of this contract (the lead) says so.

## Package layout (all new code under `xl/study/`, tests under `tests/study/`, scripts `scripts/study_*.py`)

| File | Owner | Content |
|---|---|---|
| `xl/study/__init__.py` | lead | empty |
| `xl/study/langs.py` | A (assets) | language tables (§2): `MAIN`, `CARRIED`, `EVAL_ONLY`, `TEST`, `SCRIPT`, `FLORES` (code -> flores_plus code), `NLLB` (code -> NLLB code), `YESNO`, `MAP35`, `PAIRS`, `NATIVE_DIGITS`, `ANSWER_CLASS` (relation -> number/proper/common), `TRANSLIT_ICU` |
| `xl/study/assets.py` | A | `load_assets(data="data", data_b6="data_b6", data_study="data_study") -> Assets` (subclass/extension of `xl.data.Assets` covering all study languages incl. tr, ur, as, zh-Hant), frames, anchoring texts, transliteration, NLLB+chrF pipeline (`build_nllb_assets(out_dir, device)` runs on the VM `breadth`) |
| `scripts/study_build_data.py` | A + B2 | laptop data build -> `data_study/` (+ `data_study/MANIFEST.json` with sha256 of every file) |
| `xl/study/battery.py` | B (battery) | format item builders F1-F10, scoring, rows |
| `xl/study/metrics.py` | B | chance, chance-corrected, teacher-normalised, effect share, LPI, paired, bootstrap wrappers, Holm |
| `xl/study/judge.py` | B | generation judge v2 (+ v1 = `xl.evaluate.judge`) |
| `xl/study/geometry.py` | C (geometry) | Part G (G1-G5) + LAPE neuron sets + laptop lang2vec/Mantel analysis |
| `xl/study/train.py` | D (training) | Part T arms, checkpoints, gradient norms, adapters |
| `xl/study/mech.py` | E (mechanism) | Part M (M1-M10), G6, Lu vectors, Wang shortcut, ECLeKTic analysis |
| `xl/study/bench.py` | B2 (benchmarks/data) | C2 BMIKE-53, C3 CLKTX loaders and scoring; external data fetchers |
| `scripts/study_vm.py`, `scripts/study_*.sh` | lead | per-VM controller, budget tracker, launch/guard |
| `scripts/study_report.py` | lead | results.json, report, figures, paper macros, release |

## Shared conventions

- **Models.** `MODELS = {"q7": Qwen/Qwen2.5-7B-Instruct, "l8": meta-llama/Llama-3.1-8B-Instruct, "q14": Qwen2.5-14B-Instruct,
  "q15": Qwen2.5-1.5B-Instruct, "mistral": Mistral-7B-Instruct-v0.3, "q7base": Qwen/Qwen2.5-7B, "l8base": meta-llama/Llama-3.1-8B}`.
  Load with `xl.modeling.load_tokenizer/load_model`. Layers: `xl.modeling.layers(model)`; body/head: `xl.modeling.body_head`.
  `nb` = number of blocks. "Relative depth" = layer / nb.
- **Session `S`** (a dict built by the controller): `m` (model, eval mode, no grad), `tok`, `A` (study Assets), `pad`
  (pad id), `nb`, `mid` (model id), `key` (model key above), `out` (run dir), `log(msg)` (timeline), `left()` (minutes
  left on the VM), `dump(name, rows)` (writes `out/pred/<name>.jsonl.gz`), `facts` = {"P1": [...], "P2": [...],
  "DEV": [...]} (lists of fact dicts from `data/facts_v2.jsonl` and `data_ctw/dev_facts.jsonl`), `native` (mLAMA items),
  `flores` ({"dev": {flores_code: [sent]}, "devtest": {...}}), `wrapper` ("eval" chat template, or "plain" for base
  models: `Question: {q}\nAnswer:`).
- **Items** are dicts in the format of `xl.evaluate.items_for` (`fact_id, entity, relation, changed, world, q_lang,
  a_lang, template, condition, prompt, sem, gold, other, cands`) plus `fmt` (F1..F10, "teacher", ...). Candidate
  continuations follow `xl.ctw_data.continuation` (leading space except no-space scripts zh, zh-Hant, ja).
  Scoring of candidate lists: `xl.ctw.score(model, items, pad_id, edits=..., knock=...)` (prefix-shared, edits/attention
  knockout supported) -> `(lp, nt)`; rows via `xl.ctw.rows_from`. Rows that later need effect share / LPI also carry
  `lp_gold`, `lp_other` (and per-label-language variants) as floats.
- **Rows** always carry `fact_id, entity, relation, changed, world, q_lang, a_lang, template, gold, pred, correct, fmt`
  and `model`, `arm`, `state` (e.g. P1A) once written by the controller. Paired metrics use `xl.metrics.fact_values`
  (needs worlds A and B per fact/template). Bootstrap: entity-clustered, 2,000 draws, seed 270129 (`xl.metrics`).
- **Hidden states**: residual stream after block l = `output_hidden_states[l+1]`. Capture helper: `xl.ctw.capture` or
  forward hooks on `layers(model)[l]`.
- **Outputs** of every part: a JSON-serialisable dict returned to the controller (numbers only, no tensors), plus large
  arrays saved under `S["out"]/<part>/*.pt|.npz` (kept on the VM unless small: total copy cap 250 MB).
- **Time**: every long loop checks `S["left"]()` and stops cleanly (raise `TimeUp` from `xl.study.common`) when < 2 min.
- **Tests**: CPU, tiny models in `C:/Users/djtde/AppData/Local/Temp/claude/s/262618263067/scratchpad/{tiny,tinyq,tiny28}`
  (Qwen2-architecture random tiny models with the Qwen tokenizer). Run with `python -m pytest -q tests/study/<file>`.
  Do not run the full existing test-suite (slow); run your own files.
- **No LLM writes data**; no translation except NLLB-200 3.3B (+ chrF >= 50 back-translation filter), OpenCC s2t, ICU.
- **Secrets**: HF token only as env var HF_TOKEN (laptop: read from `~/.cache/huggingface/token` inside the process,
  never print or write it).
