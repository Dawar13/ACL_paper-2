"""Part R repairs (scripts/study_repairs.py, xl/study/bench.py): R1 contrastive F9, R2 shown-option checks and
content-free calibration, R4 BMIKE-53 official locality, R5 C2 efficacy scoring. CPU only; the real-tokenizer tests
read the local Hugging Face cache and are skipped when the files are not there."""
import gzip
import json
import os
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import study_repairs as R                       # noqa: E402
from xl.study import battery as B               # noqa: E402
from xl.study import bench as BE                # noqa: E402
from xl.study import metrics as MT              # noqa: E402


def _tok_dir(repo_id):
    hub = pytest.importorskip("huggingface_hub")
    try:
        p = hub.hf_hub_download(repo_id, "tokenizer.json", local_files_only=True)
        hub.hf_hub_download(repo_id, "tokenizer_config.json", local_files_only=True)
    except Exception:
        pytest.skip(f"{repo_id} tokenizer files are not in the local Hugging Face cache")
    return os.path.dirname(p)


# ------------------------------------------------------------------ loader
def test_load_rows_keeps_last_written_duplicate(tmp_path):
    base = {"fmt": "F3", "fact_id": "P1:E:r", "world": "A", "q_lang": "en", "template": 0, "condition": "closed",
            "lp_gold": -1.0, "correct": True}
    later = dict(base, lp_gold=-1.0000004, correct=False)
    other = dict(base, fmt="F5")
    p = tmp_path / "x.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as fh:
        for r in (base, base, other, later):
            fh.write(json.dumps(r) + "\n")
    note = {}
    rows = R.load_rows(str(p), ("F3",), note=note)
    assert rows == [later]
    (n,) = note.values()
    assert (n["rows_read"], n["unique"], n["dup_identical"], n["dup_differing"], n["dup_correct_flips"]) == (3, 1, 1, 1, 1)
    assert n["dup_max_abs_diff"] == pytest.approx(4e-7, abs=1e-9)


# ------------------------------------------------------------------ R1
def _yn(fact, ent, world, yg, yo, changed=True, lang="en"):
    r = {"fact_id": fact, "entity": ent, "template": 0, "q_lang": lang, "fmt": "F9", "condition": "closed",
         "changed": changed, "world": world, "yn_gold": yg, "yn_other": yo if changed else None,
         "pred": ("Y" if yg > 0 else "N") + ("" if not changed else ("Y" if yo > 0 else "N"))}
    r["correct"] = yg > 0 and (yo < 0 if changed else True)
    r["chance_p"] = 0.25 if changed else 0.5
    return r


def test_r1_contrastive_rule_is_paired_and_cancels_a_yes_bias():
    rows = [_yn("f1", "E1", "A", 2.0, 1.0), _yn("f1", "E1", "B", -1.0, -3.0),       # YY / NN: wrong as run
            _yn("f2", "E2", "A", 0.5, -0.5), _yn("f2", "E2", "B", 1.0, 2.0),         # B prefers A's answer
            _yn("f3", "E3", "A", 1.0, None, changed=False), _yn("f3", "E3", "B", 1.0, None, changed=False)]
    for r in rows:
        R.add_contrast(r)
    assert [r["correct_contrast"] for r in rows] == [True, True, True, False, None, None]
    assert MT.accuracy(rows, "correct") == 0.0                    # as run: f1 fails both worlds, f2 world B
    assert MT.accuracy(rows, "correct_contrast") == 0.5           # paired: f1 right in both worlds, f2 not
    ch, exact = MT.chance(rows, "correct_contrast", return_exact=True)
    assert exact == pytest.approx(0.25)
    shifted = [dict(r, yn_gold=r["yn_gold"] + 7.0, yn_other=None if r["yn_other"] is None else r["yn_other"] + 7.0)
               for r in rows]
    for r in shifted:
        R.add_contrast(r)
    assert [r["correct_contrast"] for r in shifted] == [r["correct_contrast"] for r in rows]
    assert R.yn_pattern(rows) == {"YN": 0.25, "YY": 0.5, "NN": 0.25, "NY": 0.0}


# ------------------------------------------------------------------ R2
@pytest.mark.parametrize("n", [2, 4])
def test_r2_content_free_calibration_cannot_change_order_averaged_predictions(n):
    rng = np.random.default_rng(270129)
    vals = [f"v{i}" for i in range(n)]
    orders = B.cyclic_orders(vals)
    per_rotation_changed = 0
    for _ in range(300):
        lp = rng.normal(size=(n, n)) * 3.0
        pcf = rng.dirichlet(np.ones(n) * 0.5)
        a, c = R.shown_scores(lp, orders), R.shown_scores(lp, orders, pcf)
        assert max(vals, key=a.get) == max(vals, key=c.get)
        d = np.array([a[v] - c[v] for v in vals])
        assert np.allclose(d, d[0])                        # every option shifted alike: margins unchanged
        per_rotation_changed += int(any(np.argmax(lp[k]) != np.argmax(lp[k] - np.log(pcf)) for k in range(n)))
    assert per_rotation_changed > 0                        # the calibration is not vacuous per rotation
    lp = rng.normal(size=(n, n))
    items = [{"fmt": "F5", "fact_id": "f", "world": "A", "q_lang": "en", "template": 0, "condition": "closed",
              "gold": vals[0], "other": vals[1], "vals": vals, "order": o, "shown_lang": {v: "en" for v in vals}}
             for o in orders]
    (row,) = B.shown_rows(items, torch.tensor(lp, dtype=torch.float32))
    s = R.shown_scores(lp, orders)
    assert row["pred"] == max(vals, key=s.get)
    assert row["lp_gold"] == pytest.approx(s[vals[0]], abs=1e-5)


def test_r2_pick_stats_follow_cyclic_orders():
    r = {"changed": True, "options": ["black", "orange", "white", "yellow"], "gold": "white",
         "picks": [3, 2, 1, 4], "n_orders": 4}
    st = R.pick_stats([r])
    assert st["rotation_picks_gold"] == 1.0 and st["same_digit_every_rotation"] == 0.0
    st2 = R.pick_stats([dict(r, picks=[1, 1, 1, 1])])
    assert st2["same_digit_every_rotation"] == 1.0 and st2["rotation_picks_gold"] == 0.25


@pytest.mark.parametrize("repo_id", ["Qwen/Qwen2.5-7B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"])
def test_r2_digit_ids_prompt_end_and_balance_real_tokenizers(repo_id, monkeypatch):
    from xl.data import load_facts
    from xl.modeling import load_tokenizer
    from xl.study import assets as SA
    tok = load_tokenizer(_tok_dir(repo_id))
    monkeypatch.chdir(REPO)
    S = {"tok": tok, "A": SA.load_assets(), "wrapper": "eval"}
    facts = load_facts(os.path.join("data", "facts_v2.jsonl"), split="P1")[:24]
    assert [B.word_ids(S, str(i)) for i in range(1, 5)] == [[16], [17], [18], [19]]     # no leading space
    assert tok(" 1", add_special_tokens=False)["input_ids"] == [220, 16]
    header = tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
    tail = tok(header, add_special_tokens=False)["input_ids"][-3:]
    for fmt in ("F5", "F7"):
        its = B.shown_items(S, facts, "A", "en", fmt) + B.shown_items(S, facts, "B", "en", fmt)
        assert its and all(it["prompt"][-3:] == tail for it in its)                    # ends at the header
        for g in B.balance(its).values():
            assert all(c == [1] * len(c) for c in g.values())


# ------------------------------------------------------------------ R4
def _released_obtain_f1_and_em(a, b, tokenizer):
    """Verbatim from MultiKnow baselines/evaluate_test.py (revision 32911d2), tokenizer passed in."""
    a_words = tokenizer.encode(a, add_special_tokens=False)
    b_words = tokenizer.encode(b, add_special_tokens=False)
    if len(a_words) == 0 and len(b_words) == 0:
        return 1.0, 1
    if len(a_words) == 0 or len(b_words) == 0:
        return 0.0, 0

    em = 1 if a == b else 0
    k = len(a_words) * len(b_words)

    intersecting_words = []
    for word in a_words.copy():
        if word in b_words:
            a_words.remove(word)
            b_words.remove(word)
            intersecting_words.append(word)

    f1_score = (len(intersecting_words) * len(intersecting_words)) / float(k)
    return f1_score, em


class _WordTok:
    def __init__(self):
        self.v = {}

    def encode(self, s, add_special_tokens=False):
        return [self.v.setdefault(w, len(self.v)) for w in s.split()]


def test_r4_bmike_f1_em_matches_the_released_function():
    t = _WordTok()
    enc = lambda s: t.encode(s)                                   # noqa: E731
    assert BE.bmike_f1_em("", "", enc) == (1.0, 1) and BE.bmike_f1_em("a", "", enc) == (0.0, 0)
    assert BE.bmike_f1_em("Paris France", "Paris", enc) == (0.5, 0)
    assert BE.bmike_f1_em("x x y", "x y y", enc) == (pytest.approx(4 / 9), 0)
    assert BE.bmike_f1_em("Paris", "Paris", enc) == (1.0, 1)
    rng = np.random.default_rng(0)
    words = ["a", "b", "c", "d", "e"]
    for _ in range(500):
        a = " ".join(rng.choice(words, rng.integers(0, 5)))
        b = " ".join(rng.choice(words, rng.integers(0, 5)))
        assert BE.bmike_f1_em(a, b, enc) == _released_obtain_f1_and_em(a, b, t)
    rec = {"locality": {"de": [{"prompt": "Hauptstadt von Frankreich?", "answer": "Paris"}]}}
    assert BE.bmike_locality_text(rec, "de") == ("Hauptstadt von Frankreich?", "Hauptstadt von Frankreich? Paris")
    m = BE.bmike_locality([("Paris", "Paris"), ("Paris France", "Paris")], enc)
    assert m == {"f1": 0.75, "em": 0.5, "n": 2}


# ------------------------------------------------------------------ R5
REC = {"case_id": 19, "edit_lang": "en", "subject": "S", "langs": ["en", "de"], "missing_langs": [],
       "subject_l": {"en": "S", "de": "S"},
       "prompt": {"en": "Which model is S?", "de": "Welches Modell ist S?"},
       "target_new": {"en": " MAT-49", "de": "MAT-49 "}, "target_old": None,
       "paraphrase": {"en": ["S is which model?"], "de": ["S ist welches Modell?"]},
       "locality": {"en": [{"prompt": "Capital of France?", "answer": " Paris"}],
                    "de": [{"prompt": "Hauptstadt von Frankreich?", "answer": "Paris"}]},
       "portability": {"en": [{"prompt": "p", "answer": " a"}], "de": [{"prompt": "p", "answer": "a"}]}}


def test_r5_edit_targets_strip_outer_whitespace():
    q = BE.edit_targets(REC, "en", parent_answer=" T-34\n")
    assert q["edit"] == ("Which model is S?", "MAT-49")
    assert q["efficacy"] == ("Which model is S?", "MAT-49", "T-34")
    assert q["paraphrase"] == [("S is which model?", "MAT-49", "T-34")]
    assert q["locality"] == [("Capital of France?", "Paris")] and q["portability"] == [("p", "a")]
    assert BE.edit_targets(REC, "de", parent_answer="mat-49")["skip"] == BE.SKIP_EQUAL


def _c2_rows(n_equal, n=500, lang="en"):
    """The l8-abl pattern: an edit is skipped (old == new) exactly when the arm's own generation is right."""
    rows = []
    for i in range(n):
        eq = i < n_equal
        rows.append({"case_id": i, "lang": lang, "skip": BE.SKIP_EQUAL if eq else None,
                     "efficacy": None if eq else float(i % 3 == 0), "paraphrase": None if eq else 0.0,
                     "gen_em": 1.0 if eq else 0.0, "gen_judge": 1.0 if eq else 0.0, "locality_gen": 1.0})
    return rows


def test_r5_reference_guard_flags_self_reference():
    bad = _c2_rows(491) + _c2_rows(313, lang="de")
    ref = BE.reference_check(bad)
    assert not ref["ok"] and ref["skip_equal_share"] == pytest.approx(0.982)
    s = BE.summarise(bad)
    for l in ("en", "de"):
        for k in BE.REF_METRICS:
            assert s[l][k]["mean"] is None and "not the parent's" in s[l][k]["not_available"]
        assert s[l]["gen_em"]["mean"] is not None
    assert s["en"]["efficacy"]["as_run"] == pytest.approx(3 / 9) and s["en"]["efficacy"]["n"] == 9
    assert BE.summarise(bad, check_reference=False)["en"]["efficacy"] == {"mean": pytest.approx(3 / 9), "n": 9}
    good = _c2_rows(13)                                         # Qwen: the parent knew 13 of 500 targets
    assert BE.reference_check(good)["ok"]
    assert BE.summarise(good)["en"]["efficacy"]["mean"] is not None
    assert BE.reference_check(_c2_rows(400, lang="de"))["ok"]   # no edit-language rows: unchecked


def test_r5_reference_guard_on_the_saved_rows():
    l8 = R.pred_path("l8-abl", "l8_c2_C2_FT-EN")
    q7 = R.pred_path("c-edit", "q7_c2_C2_FT-EN")
    if not (os.path.exists(l8) and os.path.exists(q7)):
        pytest.skip("saved C2 rows not present")
    rl8, rq7 = R.load_rows(l8, key=R.c2_key, note={}), R.load_rows(q7, key=R.c2_key, note={})
    assert not BE.reference_check(rl8)["ok"] and BE.reference_check(rq7)["ok"]
    ev = R.r5_evidence(rl8)
    assert ev["en"]["skipped_old_equals_new"] == ev["en"]["generation_exact_hits"] == 491
    assert all(v["same_edits"] for v in ev.values())


def test_r5_scorer_ranks_own_greedy_target_highest():
    """The C2 efficacy scorer (battery.build_prompt + label_ids + xl.modeling.cont_logprobs, as _c2_eval) with the
    real Llama-3.1 tokenizer on a tiny CPU Llama taught one answer in the chat format: greedy decoding returns that
    answer, the scorer's continuation for the decoded answer is token for token what the model generated, and the
    scorer ranks it above its leading-space, case, punctuation and wrong-word variants. The prompt has one BOS."""
    tr = pytest.importorskip("transformers")
    from xl.modeling import EVAL_SYSTEM, body_head, cont_logprobs, load_tokenizer
    tok = load_tokenizer(_tok_dir("meta-llama/Llama-3.1-8B-Instruct"))
    torch.manual_seed(0)
    cfg = tr.LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                         bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                         pad_token_id=tok.pad_token_id, tie_word_embeddings=False)
    m = tr.LlamaForCausalLM(cfg).float()
    S = {"tok": tok, "m": m, "pad": tok.pad_token_id, "wrapper": "eval"}
    q, instr, answer = "Which city is the capital of Freedonia?", "Answer the question.", "Fredville"
    prompt = B.build_prompt(S, q, instr)
    assert prompt.count(tok.bos_token_id) == 1
    msgs = [{"role": "system", "content": EVAL_SYSTEM}, {"role": "user", "content": instr + "\n" + q},
            {"role": "assistant", "content": answer}]
    full = tok(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False)["input_ids"]
    assert full[:len(prompt)] == prompt                     # the scoring prompt is the chat transcript's prefix
    ans = full[len(prompt):]                                # the answer as the chat format writes it, + <|eot_id|>
    assert ans[-1] == B.end_id(tok)
    body, head = body_head(m)
    ids, P = torch.tensor([prompt + ans]), len(prompt)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    m.train()
    for _ in range(60):
        loss = F.cross_entropy(head(body(input_ids=ids).last_hidden_state[0, P - 1:-1]), ids[0, P:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    m.eval()
    out = B.greedy_ids(S, [prompt], max_new=8)[0]
    assert out == ans[:-1]
    own = tok.decode(out, skip_special_tokens=True)
    assert own == answer
    cands = [own, " " + own, own.lower(), own + ".", "Fredburg"]
    conts = [B.label_ids(S, c, "en") for c in cands]
    assert conts[0] == ans
    lp, _ = cont_logprobs(m, [prompt] * len(cands), conts, S["pad"])
    assert int(torch.argmax(lp)) == 0
    rec = dict(REC, prompt={"en": q}, target_new={"en": " " + answer}, langs=["en"])
    new = BE.edit_targets(rec, "en", parent_answer="Paris")["efficacy"][1]
    assert B.label_ids(S, new, "en") == ans                 # a release target with a leading space scores as written
