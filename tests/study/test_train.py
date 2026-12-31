"""CPU tests for xl/study/train.py (Part T arms) on the tiny random Qwen2 models (tinyq: 8 blocks, tiny28: 28 blocks)
with the Qwen tokenizer and the real Phase 1 data (data/, data_b6/)."""
import importlib.util
import json
import math
import os
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
SCR = "C:/Users/djtde/AppData/Local/Temp/claude/s/262618263067/scratchpad"
TINYQ, TINY28 = os.path.join(SCR, "tinyq"), os.path.join(SCR, "tiny28")
DATA, DATA_B6 = os.path.join(ROOT, "data"), os.path.join(ROOT, "data_b6")

pytestmark = pytest.mark.skipif(not (os.path.isdir(TINYQ) and os.path.isdir(TINY28)
                                     and os.path.exists(os.path.join(DATA, "facts_v2.jsonl"))),
                                reason="needs the tiny models and the real data/")

from xl import config as C            # noqa: E402
from xl import writers as W           # noqa: E402
from xl.study import train as T       # noqa: E402
from xl.study.common import HardStop  # noqa: E402


@pytest.fixture(scope="module")
def base():
    from xl.ctw_data import load_assets as load_phase1
    from xl.data import load_facts
    from xl.modeling import load_tokenizer
    from xl.study.assets import load_assets
    tok = load_tokenizer(TINYQ)
    P1 = load_facts(os.path.join(DATA, "facts_v2.jsonl"), "P1")
    ents = sorted({f["entity"] for f in P1})[:2]
    F = [f for f in P1 if f["entity"] in ents]
    A = load_assets(DATA, DATA_B6, os.path.join(ROOT, "no_data_study_here"))
    A1, errs = load_phase1(DATA, DATA_B6)
    assert not errs
    return SimpleNamespace(tok=tok, F=F, A=A, A1=A1)


def make_S(b, mid=TINYQ, nb=8, **kw):
    S = {"tok": b.tok, "mid": mid, "nb": nb, "A": b.A, "A_phase1": b.A1, "facts": {"P1": list(b.F)},
         "left": lambda: 999.0, "wrapper": "eval", "pad": b.tok.pad_token_id, "data": DATA, "data_b6": DATA_B6}
    S.update(kw)
    return S


def sd(path):
    from safetensors.torch import load_file
    return load_file(os.path.join(path, "adapter_model.safetensors"))


def assert_log_ok(lg, n_steps, nb):
    assert len(lg["loss"]) == n_steps and len(lg["grad_norm"]) == n_steps
    assert all(math.isfinite(x) for x in lg["loss"])
    assert all(len(g) == nb for g in lg["grad_norm_layer"])
    assert lg["status"] == "ok"


# ---------------------------------------------------------------- recorded recipes
def test_recorded_constants():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    spec = importlib.util.spec_from_file_location("xl_ctw_r1", os.path.join(ROOT, "scripts", "xl_ctw_r1.py"))
    r1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r1)
    assert (T.STEPS_FT, T.STEPS_TT) == (r1.STEPS_FT, r1.STEPS_TT) == (150, 300)
    assert T.LORA is C.WRITERS["lora"] and T.FULL is C.WRITERS["full"]
    assert T.lora_targets(28) == C.WRITERS["lora"]["targets"]
    assert T.SEED == C.MASTER_SEED and T.CKPT_DEFAULT == {"T1": 10, "T3": 10, "T7": 10}
    assert T.band_blocks(28) == [list(range(0, 9)), list(range(9, 19)), list(range(19, 28))]
    assert T.band_blocks(32) == [list(range(0, 11)), list(range(11, 21)), list(range(21, 32))]
    for a in ("FT-EN", "FT-RU", "OCD-S2", "RD-K4", "A-ML", "A-EN", "T17-DoRA", "T19"):
        T.arm_spec(a)
    assert T.arm_spec("FT-tr") == ("FT-tr", T._qa("tr", what="FT-TR"))
    assert T.arm_spec("T19")[1]["steps"] == 3 * T.STEPS_FT


def test_qa_examples_chat_plain_and_target(base):
    from xl.data import EN_INSTRUCTION
    from xl.study import battery as B
    S = make_S(base)
    ex, _ = T.qa_examples(S, base.F, "A")
    assert ex == W.build_examples(base.F, "A", base.tok)                 # the W0 data, exactly
    Sp = make_S(base, wrapper="plain")
    exp, _ = T.qa_examples(Sp, base.F, "B")
    f = base.F[0]
    assert exp[0] == (B.build_prompt(Sp, f["questions_en"][0], EN_INSTRUCTION), B.label_ids(Sp, f["answer_B"], "en"))
    txt = base.tok.decode(exp[0][0])
    assert txt.startswith(EN_INSTRUCTION) and txt.endswith("\nAnswer:") and "Question: " in txt
    for lang in ("ru", "zh", "hi"):
        exl, dl = T.qa_examples(S, base.F, "A", lang)
        n = sum(len(base.A.question_sets(lang, g["relation"])[0]) for g in base.F)
        assert len(exl) == n and dl["lang"] == lang
        q0 = base.A.question_sets(lang, f["relation"])[0][0].format(E=f["entity"])
        lab = base.A.canonical(f["pool"], f["answer_A"], lang)
        assert exl[0] == (T.prompt_ids(base.tok, q0, base.A.instruction(lang), "train"),
                          T.answer_ids(base.tok, lab, eos=True))


# ---------------------------------------------------------------- T1: the W0 loop, logs, checkpoints, seeds
def test_t1_reproduces_train_writer_and_logs(base, tmp_path):
    S = make_S(base)
    r = T.train_arm(S, "T1", "P1", "A", str(tmp_path / "t1"), steps=3, ckpt_every=1)
    assert r["status"] == "ok" and r["path"] == str(tmp_path / "t1" / "final")
    lg = r["log"]
    assert_log_ok(lg, 3, 8)
    assert all(v > 0 for v in lg["grad_norm_layer"][0])                    # every block trains
    assert lg["lr"][0] == pytest.approx(C.WRITERS["lora"]["lr"] / lg["stages"][0]["warmup"])
    for s in (1, 2, 3):
        assert os.path.exists(tmp_path / "t1" / f"ckpt_step{s:05d}" / "adapter_model.safetensors")
    ref = W.train_writer("lora", C.WRITERS["lora"], base.F, "A", base.tok, str(tmp_path / "tw"),
                         C.WRITERS["lora"]["lr"], "P1", stop_step=3, only_final=True, model_id=TINYQ)
    assert ref["status"] == "ok"
    a, b = sd(r["path"]), sd(str(tmp_path / "tw" / "step00003"))
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)   # identical to the recorded loop
    c = sd(str(tmp_path / "t1" / "ckpt_step00003"))
    assert all(torch.equal(a[k], c[k]) for k in a)
    saved = json.load(open(tmp_path / "t1" / "train_log.json", encoding="utf-8"))
    assert saved["loss"] == lg["loss"] and lg["sha256"] and lg["size_mb"] > 0
    meta = json.load(open(os.path.join(r["path"], "arm.json"), encoding="utf-8"))
    assert meta["kind"] == "lora" and meta["arm"] == "T1"
    # second training seed: other init and data order
    r2 = T.train_arm(S, "T1", "P1", "A", str(tmp_path / "t1s"), steps=1, seed_offset=1, ckpt_every=0)
    k = next(x for x in a if "lora_A" in x)
    assert r2["log"]["seed"] == C.MASTER_SEED + 1 and not torch.equal(sd(r2["path"])[k], a[k])


def test_default_checkpoints_only_on_p1(base, tmp_path):
    S = make_S(base, facts={"P1": base.F, "P2": base.F})
    r = T.train_arm(S, "T1", "P2", "A", str(tmp_path / "p2"), steps=1)
    assert r["log"]["ckpt_every"] == 0
    r = T.train_arm(S, "FT-RU", "P1", "A", str(tmp_path / "p1"), steps=1)
    assert r["log"]["ckpt_every"] == 10 and r["log"]["arm"] == "T3"


# ---------------------------------------------------------------- where the gradients go
@pytest.mark.parametrize("band", [0, 1, 2])
def test_t9_band_gradients_only_in_band(base, tmp_path, band):
    S = make_S(base, mid=TINY28, nb=28)
    arm = "T9" + "abc"[band]
    r = T.train_arm(S, arm, "P1", "A", str(tmp_path / arm), steps=2, ckpt_every=0)
    lg = r["log"]
    assert_log_ok(lg, 2, 28)
    blocks = set(T.band_blocks(28)[band])
    for g in lg["grad_norm_layer"]:
        assert all((v > 0) == (i in blocks) for i, v in enumerate(g)), g
    assert {T.block_of(k) for k in sd(r["path"])} == blocks
    assert lg["lora"]["blocks"] == sorted(blocks)


@pytest.mark.parametrize("arm,mods,rank", [("T15", T.MLP, 16), ("T16", T.ATTN, 16), ("T17", T.MODULES, 256)])
def test_module_subsets_and_rank(base, tmp_path, arm, mods, rank):
    S = make_S(base)
    r = T.train_arm(S, arm, "P1", "A", str(tmp_path / arm), steps=1)
    assert_log_ok(r["log"], 1, 8)
    keys = sd(r["path"])
    assert {k.split(".")[-3] for k in keys} == set(mods)
    assert all(v > 0 for v in r["log"]["grad_norm_layer"][0])
    cfg = json.load(open(os.path.join(r["path"], "adapter_config.json")))
    assert cfg["r"] == rank and cfg["lora_alpha"] == 2 * rank


# ---------------------------------------------------------------- weight differences for M6
def _merged_minus_base(model):
    out = {}
    for name, mod in model.named_modules():
        if hasattr(mod, "base_layer") and hasattr(mod, "merge") and T.block_of(name) is not None:
            w0 = mod.base_layer.weight.detach().clone()
            mod.merge()
            w1 = mod.base_layer.weight.detach().clone()
            mod.unmerge()
            out[(T.block_of(name), name.split(".")[-1])] = (w1 - w0).float()
    return out


@pytest.mark.parametrize("arm", ["T1", "T17-DoRA"])
def test_delta_weights_lora_equals_merged_minus_base(base, tmp_path, arm):
    S = make_S(base)
    r = T.train_arm(S, arm, "P1", "A", str(tmp_path / arm), steps=2, ckpt_every=0)
    d = T.delta_weights(S, r["path"])
    assert len(d) == 8 * 7
    m = T.load_arm(S, r["path"])
    assert not any(p.requires_grad for p in m.parameters())
    ref = _merged_minus_base(m)
    assert ref.keys() == d.keys()
    for k in d:
        assert torch.allclose(d[k], ref[k], atol=1e-6, rtol=1e-4), k
    assert max(float(v.abs().max()) for v in d.values()) > 0
    if arm == "T17-DoRA":
        assert json.load(open(os.path.join(r["path"], "adapter_config.json")))["use_dora"]


def test_t8_full_ft_delta_reproduces_train_writer(base, tmp_path):
    from xl.modeling import load_model
    S = make_S(base)
    r = T.train_arm(S, "T8", "P1", "A", str(tmp_path / "t8"), steps=2, ckpt_every=5)
    lg = r["log"]
    assert_log_ok(lg, 2, 8)
    assert all(v > 0 for v in lg["grad_norm_layer"][0]) and lg["grad_norm_other"][0] > 0
    assert lg["ckpt_every"] == 0 and not lg["ckpts"]
    files = sorted(f for f in os.listdir(r["path"]) if f.startswith("delta-"))
    assert len(files) == 8 + 1
    ref = W.train_writer("full", C.WRITERS["full"], base.F, "A", base.tok, str(tmp_path / "tw"),
                         C.WRITERS["full"]["lr"], "P1", stop_step=2, only_final=True, model_id=TINYQ)
    assert ref["status"] == "ok"
    want = dict(load_model(str(tmp_path / "tw" / "step00002"), dtype=torch.float32).named_parameters())
    par = dict(load_model(TINYQ, dtype=torch.float32).named_parameters())
    got = dict(T.load_arm(S, r["path"]).named_parameters())
    for n, p in got.items():
        dw = (want[n] - par[n]).abs()
        assert bool(((p - want[n]).abs() <= dw * 2 ** -7 + 3e-7 * want[n].abs() + 1e-9).all()), n   # dW in bf16
    d = T.delta_weights(S, r["path"])
    assert len(d) == 8 * 7
    k = (3, "down_proj")
    n = "model.layers.3.mlp.down_proj.weight"
    assert torch.allclose(d[k], (want[n] - par[n]).float(), atol=float((want[n] - par[n]).abs().max()) * 2 ** -7 + 1e-9)


# ---------------------------------------------------------------- language arms
@pytest.mark.parametrize("arm,lang", [("T3", "ru"), ("T4", "zh"), ("T5", "hi")])
def test_target_language_arms(base, tmp_path, arm, lang):
    S = make_S(base)
    r = T.train_arm(S, arm, "P1", "B", str(tmp_path / arm), steps=2)
    lg = r["log"]
    assert_log_ok(lg, 2, 8)
    assert lg["data"]["lang"] == lang and lg["data"]["n_examples"] > 0


# ---------------------------------------------------------------- T6 / T7 (xl.rpw.train_arm, instrumented)
@pytest.fixture(scope="module")
def parent():
    from xl.modeling import load_model
    m = load_model(TINYQ, dtype=torch.float32)
    m.eval()
    return m


def test_t6_ocd_instrumented_equals_plain_rpw(base, parent, tmp_path):
    import xl.rpw as R
    from xl.phase1b import kl_texts
    kl = kl_texts(DATA)
    clip0 = torch.nn.utils.clip_grad_norm_
    S = make_S(base, m=parent, kl=kl)
    r = T.train_arm(S, "T6", "P1", "A", str(tmp_path / "t6"), steps=2, ckpt_every=1)
    lg = r["log"]
    assert_log_ok(lg, 2, 8)
    assert lg["rpw"]["steps"][0]["loss"] == pytest.approx(lg["loss"][0], rel=1e-5)
    assert lg["rpw"]["steps"][0]["grad_norm"] == pytest.approx(lg["grad_norm"][0], rel=1e-5)
    assert all(v > 0 for v in lg["grad_norm_layer"][0])
    for s in (1, 2):
        assert os.path.exists(tmp_path / "t6" / f"ckpt_step{s:05d}" / "adapter_model.safetensors")
    assert R.make_trainable is W.make_trainable and torch.nn.utils.clip_grad_norm_ is clip0    # hooks removed
    tl = {l: R.teacher_labels(parent, base.tok, base.F, base.A1, "A", l) for l in ("de", "ru")}
    R.train_arm("OCD", R.arm_spec("OCD", 8), "S2", base.F, "A", "P1", base.tok, base.A1,
                      str(tmp_path / "ref"), kl, tlabels=tl, steps=2, model_id=TINYQ)
    a, b = sd(r["path"]), sd(str(tmp_path / "ref"))
    assert all(torch.equal(a[k], b[k]) for k in a)                        # the hooks change nothing
    c = sd(str(tmp_path / "t6" / "ckpt_step00002"))
    assert all(torch.equal(a[k], c[k]) for k in a)


def test_t7_rd_logs_languages_and_checkpoints(base, parent, tmp_path):
    from xl.phase1b import kl_texts
    rels = sorted({f["relation"] for f in base.F})
    rd_tr = {l: {r: {"kept": base.A1.question_sets(l, r)[0][:2], "all": []} for r in rels} for l in ("ru", "de", "ja")}
    S = make_S(base, m=parent, kl=kl_texts(DATA), rd_tr=rd_tr, dry=True)
    r = T.train_arm(S, "RD-K4", "P1", "A", str(tmp_path / "t7"), steps=2, ckpt_every=1)
    lg = r["log"]
    assert_log_ok(lg, 2, 8)
    assert lg["arm"] == "T7" and lg["rd"]["langs"] == ["en", "ru", "de", "ja"]
    assert lg["rd"]["test_seen"] == ["de", "ru"]
    assert {"zh", "hi", "fr", "es", "tr", "as", "ur", "zh-Hant"} <= set(lg["rd"]["test_held_out"])
    assert os.path.exists(tmp_path / "t7" / "ckpt_step00001") and os.path.exists(tmp_path / "t7" / "ckpt_step00002")
    assert lg["lr"][0] == pytest.approx(C.WRITERS["lora"]["lr"] / lg["rpw"]["warmup"])


# ---------------------------------------------------------------- stops
def test_nonfinite_loss_raises_hardstop(base, tmp_path, monkeypatch):
    def nan_lp(model, prompts, conts, pad, **k):
        n = len(prompts)
        return torch.full((n,), float("nan"), requires_grad=True), torch.ones(n)
    monkeypatch.setattr(T, "cont_logprobs", nan_lp)
    with pytest.raises(HardStop):
        T.train_arm(make_S(base), "T1", "P1", "A", str(tmp_path / "nan"), steps=2)
    lg = json.load(open(tmp_path / "nan" / "train_log.json", encoding="utf-8"))
    assert lg["status"] == "nonfinite" and lg["nonfinite"]["step"] == 1
    assert not os.path.exists(tmp_path / "nan" / "final")


def test_time_cap_stops_cleanly(base, tmp_path):
    calls = {"n": 0}

    def left():
        calls["n"] += 1
        return 999.0 if calls["n"] <= 1 else 1.0               # the start check passes; after step 1 time is up
    r = T.train_arm(make_S(base, left=left), "T1", "P1", "A", str(tmp_path / "tc"), steps=3, ckpt_every=0)
    assert r["status"] == "time_cap" and r["path"] is None and len(r["log"]["loss"]) == 1
    assert not os.path.exists(tmp_path / "tc" / "final")
    r = T.train_arm(make_S(base, left=lambda: 0.5), "T1", "P1", "A", str(tmp_path / "tc0"), steps=3)
    assert r["status"] == "time_cap" and r["log"]["loss"] == []


def test_t9_rerun_hook():
    assert T.t9_rerun_needed(70.0, 90.0) and not T.t9_rerun_needed(75.0, 90.0)
    J = SimpleNamespace(steps=None, S={}, factor=2.0)
    assert T._steps(J, T.STEPS_FT) == 300


# ---------------------------------------------------------------- T10
class _TplStub:
    def __init__(self, A, empty_label=False):
        self.A, self.empty_label = A, empty_label

    def question_sets(self, l, r):
        tr, ho = self.A.question_sets(l, r)
        return ["  ", "{E}"] + tr, ho

    def canonical(self, pool, v, l):
        return "" if (self.empty_label and l == "ru") else self.A.canonical(pool, v, l)

    def instruction(self, l):
        return self.A.instruction(l)


def test_t10_examples_drop_empty(base):
    from xl.ctw_train import translate_examples
    ex, dl = T.tt_examples(base.F, "A", base.tok, base.A1)
    assert ex == translate_examples(base.F, "A", base.tok, base.A1) and dl["dropped"] == {}
    ex2, dl2 = T.tt_examples(base.F, "A", base.tok, _TplStub(base.A1))
    assert ex2 == ex
    assert dl2["dropped"] == {"de": 2 * len(base.F), "ru": 2 * len(base.F)}
    _, dl3 = T.tt_examples(base.F, "A", base.tok, _TplStub(base.A1, empty_label=True))
    assert dl3["dropped"]["ru"] == sum(len(base.A1.question_sets("ru", f["relation"])[0]) + 2 for f in base.F)


def test_t10_qwen_fix_and_retry_once(base, tmp_path, monkeypatch):
    orig, calls = T._fact_stage, []

    def flaky(J, model, ex, steps, lr, stage="fact"):
        calls.append(lr)
        if len(calls) == 1:
            J.log["nonfinite"] = {"step": 1}
            raise HardStop("non-finite loss (test)")
        return orig(J, model, ex, steps, lr, stage)
    monkeypatch.setattr(T, "_fact_stage", flaky)
    S = make_S(base, key="q7")
    r = T.train_arm(S, "T10", "P1", "A", str(tmp_path / "t10"), steps=2)
    lg = r["log"]
    assert r["status"] == "ok" and calls == [1e-4, 1e-4] and len(lg["tt"]["attempts"]) == 2
    assert lg["tt"]["fp32_master"] and lg["lora"]["base_dtype"] == "float32"
    assert_log_ok(lg, 2, 8)
    m = T.load_arm(S, r["path"])
    assert next(m.base_model.model.parameters()).dtype == torch.float32

    def always(J, model, ex, steps, lr, stage="fact"):
        J.log["nonfinite"] = {"step": 1}
        raise HardStop("x")
    monkeypatch.setattr(T, "_fact_stage", always)
    with pytest.raises(HardStop):
        T.train_arm(S, "T10", "P1", "A", str(tmp_path / "t10b"), steps=2)
    assert json.load(open(tmp_path / "t10b" / "train_log.json", encoding="utf-8"))["status"] == "nonfinite"


# ---------------------------------------------------------------- T11
DOCS = ["The castle was built in 1250 , and it was rebuilt twice ; the first time after a fire . It stands on a hill "
        "above the river and can be seen from the old town .",
        "Valkyria Chronicles III is a tactical role @-@ playing video game developed by Sega and Media.Vision for "
        "the PlayStation Portable .",
        "The species is found in forests , grasslands and wetlands across the region , where it feeds on insects .",
        "In 1998 the band released its second album , which reached number five on the national chart ."]


def test_chua_units_and_mix():
    for d in DOCS:
        for unit in ("8words", "sentence", "document"):
            assert "".join(p for p, _ in T.chua_units(d, unit)) == d
    assert all(len(p.split()) <= 9 for p, u in T.chua_units(DOCS[0]) if u)
    fake = lambda texts, lang: [f"<{lang}>{t}</{lang}>" for t in texts]          # noqa: E731
    m1, st1 = T.chua_mix(DOCS, fake)
    m2, _ = T.chua_mix(DOCS, fake)
    assert m1 == m2 and m1 != DOCS and any(f"share:{l}" in st1 for l in ("fr", "de", "es", "it"))
    assert all("</" not in x for x in T.chua_mix(DOCS, fake, backcheck=lambda s, t, l: [False] * len(s))[0])


def test_t11_chua_full_then_ft_en(base, tmp_path):
    S = make_S(base, chua_corpus=DOCS, chua_steps=2)          # 2 epochs of the 4 docs (step 1 has lr 0)
    r = T.train_arm(S, "T11", "P1", "A", str(tmp_path / "t11"), steps=2)
    lg = r["log"]
    assert r["status"] == "ok" and lg["stage"] == ["chua", "chua", "fact", "fact"]
    assert lg["chua"]["variant"] == "full" and lg["stages"][0]["lr"] == T.CHUA["lr"] and not lg["chua"]["reused"]
    assert lg["lr"][0] == 0.0                                                   # TOFU: warm-up over the whole run
    s1 = lg["chua"]["dir"]
    assert os.path.basename(s1) == "_chua_stage1_mixed_full_seed270128" and os.path.dirname(s1) == str(tmp_path)
    assert len([f for f in os.listdir(s1) if f.startswith("delta-")]) == 9
    m = T.load_arm(S, r["path"])
    assert next(m.base_model.model.parameters()).dtype == torch.float32
    d2 = T.delta_weights(S, r["path"])
    d12 = T.delta_weights(S, r["path"], include_stage1=True)
    assert len(d2) == len(d12) == 56 and not torch.equal(d2[(0, "q_proj")], d12[(0, "q_proj")])
    ref = _merged_minus_base(m)
    assert all(torch.allclose(d2[k], ref[k], atol=1e-6, rtol=1e-4) for k in d2)
    # world B reuses stage 1 (no second full FT); its stage 2 starts from the same weights
    r2 = T.train_arm(S, "T11", "P1", "B", str(tmp_path / "t11b"), steps=2)
    assert r2["log"]["chua"]["reused"] and r2["log"]["stage"] == ["fact", "fact"] and r2["log"]["chua"]["dir"] == s1
    T.load_arm(S, r2["path"])


def test_t11_lora_variant_and_build_corpus(base, tmp_path):
    fake = lambda texts, lang: [t.upper() for t in texts]                          # noqa: E731
    st = T.build_chua_corpus(str(tmp_path / "c"), fake, docs=DOCS)
    assert st["n_docs"] == 4
    assert T._read_corpus(str(tmp_path / "c" / "chua_en.jsonl")) == DOCS
    S = make_S(base, data_study=str(tmp_path / "c"), chua_stage1="lora")
    r = T.train_arm(S, "T11", "P1", "A", str(tmp_path / "t11l"), steps=1)
    assert r["status"] == "ok" and os.path.exists(os.path.join(r["log"]["chua"]["dir"], "adapter_model.safetensors"))
    r = T.train_arm(S, "T11-EN", "P1", "A", str(tmp_path / "t11e"), steps=1)
    assert r["log"]["chua"]["mixed"] is False
    T.load_arm(S, r["path"])


# ---------------------------------------------------------------- T12
class _AnchorStub:
    def __init__(self, A, anchored):
        self._A, self.anchored = A, anchored

    def identity_texts(self, e, l):
        return [f"{e} ({l}) is a company.", f"People in {l} know {e}."]

    def __getattr__(self, k):
        return getattr(self._A, k)


@pytest.mark.parametrize("arm", ["A-ML", "A-EN"])
def test_t12_anchoring(base, tmp_path, arm):
    from xl.study.langs import MAIN
    ent = base.F[0]["entity"]
    S = make_S(base, A=_AnchorStub(base.A, [ent]))
    r = T.train_arm(S, arm, "P1", "A", str(tmp_path / arm), steps=2)
    lg = r["log"]
    an = lg["anchor"]
    assert r["status"] == "ok" and an["anchored"] == 1 and an["source"] == "assets"
    assert an["langs"] == sorted(["en"] + list(MAIN))
    n1 = an["stage1_steps"]
    assert lg["stage"] == ["anchor"] * n1 + ["fact", "fact"]
    if arm == "A-ML":
        assert an["stage1_epochs"] == 2 and an["stage1_examples"] == 1 + len(MAIN)
    else:
        per = an["stage1_tokens"] / an["stage1_epochs"]
        assert an["stage1_examples"] == 1 and abs(an["stage1_tokens"] - an["ml_stage1_tokens"]) <= per / 2 + 1
    s1, fin = sd(os.path.join(r["path"], "stage1")), sd(r["path"])
    kb = next(k for k in s1 if "lora_B" in k)
    assert float(s1[kb].abs().max()) > 0 and not torch.equal(s1[kb], fin[kb])    # stage 2 continued the same LoRA
    S2 = make_S(base, A=_AnchorStub(base.A, []))                                 # no anchors.json: the split rule
    assert T.anchored_entities(S2, base.F)[1] == "anchor_split"


# ---------------------------------------------------------------- T13, T14, T18
def test_doc_patterns_and_docs(base):
    for r, ps in T.DOC_PATTERNS.items():
        assert len(ps) == T.T14_N == len(set(ps))
        assert all(p.count("{E}") == 1 and p.count("{A}") == 1 and not p.lower().startswith(("a {a}", "an {a}"))
                   for p in ps)
    ex, dl = T.doc_examples(make_S(base), base.F, "A")
    assert len(ex) == 5 * len(base.F)
    eot = base.tok.convert_tokens_to_ids("<|endoftext|>")
    assert all(p == [eot] for p, _ in ex)
    docs = T.para_docs(base.F, "B")
    assert docs == T.para_docs(base.F, "B") and len(docs) == 10 * len({f["entity"] for f in base.F})
    for e, d in docs:
        assert all(f["answer_B"] in d for f in base.F if f["entity"] == e)


@pytest.mark.parametrize("arm", ["T13", "T14"])
def test_t13_t14_train(base, tmp_path, arm):
    r = T.train_arm(make_S(base), arm, "P1", "A", str(tmp_path / arm), steps=2)
    assert_log_ok(r["log"], 2, 8)
    if arm == "T14":
        dl = r["log"]["data"]
        assert dl["n_docs"] == 20 and dl["n_examples"] == dl["n_qa"] + 20
        assert r["log"]["steps_rule"].endswith(str(math.ceil(150 * dl["n_examples"] / dl["n_qa"])))


def test_t18_code_set(base, tmp_path):
    from xl.data import load_facts
    from xl.study.langs import ALL
    c1, c2 = T.code_set(), T.code_set()
    assert c1 == c2 and len(c1["facts"]) == 100 and len(c1["pool"]) == 16
    ents = {f["entity"] for f in c1["facts"]}
    assert len(ents) == 100 and not ents & {f["entity"] for f in load_facts(os.path.join(DATA, "facts_v2.jsonl"))}
    assert all(c1["labels"]["codes"][v] == {l: [v] for l in ALL} for v in c1["pool"])
    assert sum(f["changed"] for f in c1["facts"]) == 50
    assert all(f["answer_A"] != f["answer_B"] for f in c1["facts"] if f["changed"])
    r = T.train_arm(make_S(base), "T18", "P1", "A", str(tmp_path / "t18"), steps=1)
    assert r["log"]["data"]["n_examples"] == 600


def test_adapter_size(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"0" * 2_000_000)
    (tmp_path / "a" / "s").mkdir()
    (tmp_path / "a" / "s" / "y.bin").write_bytes(b"0" * 500_000)
    assert T.adapter_size_mb(str(tmp_path / "a")) == 2.5
