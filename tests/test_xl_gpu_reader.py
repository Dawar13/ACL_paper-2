"""GPU bf16 regression test for the 29 Dec reader hard stop (DECISIONS_LOG, 29 Dec 2026). Runs only on a CUDA machine
that holds the decisive run's LoRA states (the VM); skipped elsewhere.

Diagnosis: the locality term's backward through cuDNN's fused attention kernel (ScaledDotProductCudnnAttentionBackward0)
returns NaN on right-padded batches (torch 2.11 + cu128, H200); one unpadded sequence is finite. Every arm uses the
locality term, so every arm's first update was NaN."""
import json
import os

import pytest
import torch

RUN = os.environ.get("XL_RUN", "runs/xl_v2")
CODE_STATES = "59e9d11c0a94"        # code hash of the session that wrote the LoRA step-150 states
need_gpu = pytest.mark.skipif(not torch.cuda.is_available() or not os.path.isdir(os.path.join(RUN, "jobs")),
                              reason="needs CUDA and the decisive run's states")


def _env():
    """The decisive run's exact R1/Russian setting: calibration C1-C4 (states written at LoRA step 150), Russian background."""
    from xl import config as C
    from xl.control import Ctx
    from xl.data import Assets, load_facts
    from xl.modeling import load_tokenizer
    from xl.reader import LoraBank
    ctx = Ctx(RUN, "data", "gpu_test", 30, False, ".")
    cal = ["C1", "C2", "C3", "C4"]
    paths = {f"{c}{w}": Ctx.done(ctx.job_dir(f"state_lora_{c}_{w}", {"lr": 2e-4, "step": 150}, code=CODE_STATES))["path"]
             for c in cal for w in "AB"}
    tok, A = load_tokenizer(C.MODEL_ID), Assets.load("data")
    calib = {c: load_facts(os.path.join("data", "facts_v2.jsonl"), c) for c in cal}
    bg = json.load(open(os.path.join("data", "background.json"), encoding="utf-8"))["ru"]
    return C, LoraBank(paths, C.MODEL_ID), calib, A, tok, bg


@need_gpu
def test_reader_training_steps_finite_on_padded_locality_bf16(tmp_path):
    """Replays the failed arm exactly (R1, Russian, C1-C4, the 400-step schedule, seed, background), stopped after 3
    steps: loss and gradients finite at every step and the locality term active. Before the fix the first backward
    gave NaN gradients at sites 5/9/14 (status 'nonfinite'); after the fix the arm runs."""
    from xl.reader import train_reader
    C, bank, calib, A, tok, bg = _env()
    calls = []
    stop = lambda: calls.append(1) or len(calls) >= 3
    log = train_reader("R1_single", "ru", bank, calib, A, tok, str(tmp_path), background=bg, save_steps=[],
                       seed=C.MASTER_SEED, should_stop=stop)
    assert log["status"] == "time_cap", log.get("nonfinite")          # stopped by the test, not by a non-finite step
    assert [s["step"] for s in log["steps"]] == [1, 2, 3]
    assert all(torch.isfinite(torch.tensor(s["loss"])) for s in log["steps"])
    assert log["steps"][1]["loc"] > 0, "locality term never became active"


@need_gpu
def test_cudnn_attention_backward_is_the_cause():
    """Documents the cause: with only the cuDNN kernel allowed, a padded locality backward is non-finite; the same
    batch through the training attention backends is finite. If a future torch fixes cuDNN, the first half is skipped."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from xl import config as C
    from xl.reader import Reader, _locality, nonfinite_grads, train_attention
    _, bank, calib, _A, tok, bg = _env()
    import random
    from xl.reader import ctx_seqs, make_schedule
    sched = make_schedule("R1_single", calib, _A, "ru", C.READER["steps"], C.MASTER_SEED)
    bg_tok = [tok(t, add_special_tokens=False)["input_ids"][:64] for t in bg]
    seqs = random.Random(f"{C.MASTER_SEED}:loc:ru").sample(bg_tok, 4)    # the failed run's step-1 locality batch
    seqs += ctx_seqs(calib[sched[0]["c"]], _A, tok, "ru", "A", n=4, seed=1)
    m = bank.use(sched[0]["c"] + "A")
    assert len({len(s) for s in seqs}) > 1, "need a padded batch"
    from xl.writers import stable_seed
    r = Reader(m.config.hidden_size, C.READER["sites"], C.READER["rank"], ["ru"],    # the failed arm's initial reader
               seed=stable_seed(C.MASTER_SEED, "reader", "ru")).to("cuda")
    r.attach(m)
    try:
        r.active = "ru"
        try:
            with sdpa_kernel([SDPBackend.CUDNN_ATTENTION]), torch.autocast("cuda", dtype=torch.bfloat16):
                _locality(m, r, "ru", seqs, tok.pad_token_id).backward()
            cudnn_bad = bool(nonfinite_grads(r, "ru"))
        except RuntimeError:                            # cuDNN backend not usable here
            cudnn_bad = None
        r.zero_grad(set_to_none=True)
        with train_attention(), torch.autocast("cuda", dtype=torch.bfloat16):
            _locality(m, r, "ru", seqs, tok.pad_token_id).backward()
        assert not nonfinite_grads(r, "ru")
        if cudnn_bad is None:
            pytest.skip("cuDNN attention unavailable: cause half not checked")
        assert cudnn_bad, "cuDNN backward is finite on this torch build; the workaround may no longer be needed"
    finally:
        r.active = None
        r.detach()
