"""Knowledge editors for Rung 2: faithful ports of MEMIT, AlphaEdit and GRACE (owner instruction, 30 Dec 2026).

Reference code (read and ported; every function below names the file and function it ports):
  MEMIT      github.com/kmeng01/memit @80426fd931: memit/memit_main.py, memit/compute_ks.py, memit/compute_z.py,
             rome/repr_tools.py, rome/layer_stats.py, rome/tok_dataset.py, util/runningstats.py.
  AlphaEdit  github.com/jianghoucheng/AlphaEdit @b84624f44d: AlphaEdit/AlphaEdit_main.py, experiments/evaluate.py
             (get_project, the null-space projector).
  EasyEdit   github.com/zjunlp/EasyEdit @8a73a4805d (main, 27 Dec 2026): hparams/{MEMIT,AlphaEdit,GRACE}/*.yaml,
             easyeditor/models/rome/layer_stats.py (maxlen rule, wikimedia/wikipedia 20231101.en),
             easyeditor/models/grace/{GRACE.py,grace_main.py,utils.py}, easyeditor/evaluate/evaluate_utils.py.

Public API
  HP, N_BLOCKS, MODEL_IDS          EasyEdit hyper-parameters per model ('q15','q7','l8','q14','mistral'), with sources.
  rewrite_module, param_name       mlp.down_proj of block `layer` (MEMIT rewrite_module_tmp) and its parameter name.
  layer_stats, save_stats, load_stats, stats_maxlen, wiki_sample
                                   E[k k^T] of the down_proj input over Wikipedia (rome/layer_stats.py + SecondMoment);
                                   wiki_sample streams MEMIT's random 100k-document sample of wikimedia/wikipedia.
  down_inputs, block_out           down_proj inputs / block outputs at one token per prompt (FP32).
  KeySpec, compute_ks              MEMIT compute_ks (context-type averaging).
  memit_update, alphaedit_update   the closed-form updates (toy-testable); alphaedit_projection: AlphaEdit's P.
  memit_deltas                     MEMIT execute_memit insertion loop; alpha=dict(P=..., L2=...) for AlphaEdit.
  Dose                             FP32 side path out += s * dW x on down_proj (weights are never modified).
  Grace                            EasyEdit GRACE: a codebook at one down_proj, attach()/detach() for scoring.

Weight deltas are applied as an FP32 side path, never written into the (bf16) weights (coordinator, 30 Dec 2026):
a forward hook on the down_proj Linear returns (out.float() + x.float() @ (s dW)^T).to(out.dtype) - one rounding of the
exact FP32 sum (adding a bf16-rounded side term to the bf16 output would round twice); for an FP32 model this is
W0 x + s dW x. Deltas may be full matrices dW [d, d_ff] or factors (A [d, r], B [r, d_ff]) with dW = A @ B; MEMIT
and AlphaEdit updates have rank <= number of requests, so the factored side path costs O(T r (d + d_ff)) instead of
O(T d d_ff) per pass and is mathematically the same matrix.
"""
from __future__ import annotations

import contextlib
import itertools
import queue
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from .modeling import _head_logprobs, autocast, base_lm, body_head, layers, train_attention

Delta = Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]


# ======================================================================================= hyper-parameters
MODEL_IDS = {"q15": "Qwen/Qwen2.5-1.5B-Instruct", "q7": "Qwen/Qwen2.5-7B-Instruct",
             "l8": "meta-llama/Llama-3.1-8B-Instruct", "q14": "Qwen/Qwen2.5-14B-Instruct",
             "mistral": "mistralai/Mistral-7B-Instruct-v0.3"}
N_BLOCKS = {"q15": 28, "q7": 28, "l8": 32, "q14": 48, "mistral": 32}       # config.num_hidden_layers (Hub configs)

_EE = "EasyEdit@8a73a4805d hparams/"


def _memit(layers_: Sequence[int], v_loss_layer: int, **over) -> dict:
    """The MEMIT yaml fields (all five EasyEdit MEMIT yamls used here share these values except layers/v_loss_layer)."""
    hp = dict(layers=list(layers_), clamp_norm_factor=4, layer_selection="all", fact_token="subject_last",
              v_num_grad_steps=25, v_lr=5e-1, v_loss_layer=v_loss_layer, v_weight_decay=1e-3, kl_factor=0.0625,
              mom2_adjustment=True, mom2_update_weight=15000, mom2_dataset="wikipedia", mom2_n_samples=100000,
              mom2_dtype="float32", rewrite_module_tmp="model.layers.{}.mlp.down_proj")
    hp.update(over)
    return hp


def _alpha(layers_: Sequence[int], v_loss_layer: int, **over) -> dict:
    hp = _memit(layers_, v_loss_layer, nullspace_threshold=2e-2, L2=1)
    hp.update(over)
    return hp


def _grace(layer: int) -> dict:
    """GRACE yaml fields (identical in EasyEdit's qwen2.5-7b, qwen2-7b, llama-7b and llama3.2-3b GRACE yamls)."""
    return dict(layer=layer, inner_params=[f"model.layers[{layer}].mlp.down_proj.weight"], edit_lr=1.0, n_iter=50,
                eps=1.0, dist_fn="euc", val_init="cold", val_train="sgd", val_reg=None, reg="early_stop",
                replacement="replace_last", eps_expand="coverage", num_pert=8, dropout=0.0)


BAND_Q7 = [4, 5, 6, 7, 8]
BAND_Q14 = [8, 9, 10, 11, 12]       # Qwen2.5-7B band centre 6 of 28 blocks -> round(6 * 48 / 28) = 10, width 5 kept

HP: Dict[str, Dict[str, dict]] = {
    "q15": dict(
        memit=_memit(BAND_Q7, 27), alphaedit=_alpha(BAND_Q7, 27), grace=_grace(18),
        source=dict(
            memit=_EE + "MEMIT/qwen2.5-7b.yaml: no Qwen2.5-1.5B file; same family and the same depth (28 blocks), so the "
                        "same (relative = absolute) layers and every value verbatim; v_loss_layer 27 = last block",
            alphaedit=_EE + "AlphaEdit/qwen2.5-7b.yaml verbatim (28 blocks, as for Qwen2.5-7B)",
            grace=_EE + "GRACE/qwen2.5-7b.yaml verbatim: layer 18 of 28 (same depth)")),
    "q7": dict(
        memit=_memit(BAND_Q7, 27), alphaedit=_alpha(BAND_Q7, 27), grace=_grace(18),
        source=dict(
            memit=_EE + "MEMIT/qwen2.5-7b.yaml verbatim (the file names Qwen2.5-7B base; no Instruct-specific file)",
            alphaedit=_EE + "AlphaEdit/qwen2.5-7b.yaml verbatim (model_name Qwen/Qwen2.5-7B-Instruct)",
            grace=_EE + "GRACE/qwen2.5-7b.yaml verbatim: inner_params model.layers[18].mlp.down_proj.weight")),
    "q14": dict(
        memit=_memit(BAND_Q14, 47), alphaedit=_alpha(BAND_Q14, 47), grace=_grace(31),
        source=dict(
            memit=_EE + "MEMIT/qwen2.5-7b.yaml scaled to 48 blocks: band [4..8] of 28 has centre 6 -> round(6*48/28) = "
                        "10 (also round(6*47/27)), band width 5 kept -> [8..12]; v_loss_layer 47 = last block; every "
                        "other value verbatim",
            alphaedit=_EE + "AlphaEdit/qwen2.5-7b.yaml with the same scaled band [8..12] and v_loss_layer 47",
            grace=_EE + "GRACE/qwen2.5-7b.yaml scaled: layer 18 of 28 -> round(18*48/28) = 31 (also round(18*47/27))")),
    "l8": dict(
        memit=_memit(BAND_Q7, 31),
        alphaedit=_alpha(BAND_Q7, 31, clamp_norm_factor=0.75, v_lr=1e-1, v_weight_decay=0.5, L2=10),
        grace=_grace(27),
        source=dict(
            memit=_EE + "MEMIT/llama-7b.yaml (Llama-2-7B, 32 blocks; EasyEdit has no Llama-3.x-8B MEMIT file): every "
                        "value verbatim, v_loss_layer 31",
            alphaedit=_EE + "AlphaEdit/llama3.1-8b.yaml verbatim (clamp 0.75, v_lr 0.1, v_weight_decay 0.5, L2 10)",
            grace=_EE + "GRACE/llama-7b.yaml (Llama-2-7B, 32 blocks, same depth and architecture class): layer 27; "
                        "not llama3.2-3b.yaml (27 of 28 blocks)")),
    "mistral": dict(
        memit=_memit(BAND_Q7, 31), alphaedit=_alpha(BAND_Q7, 31), grace=_grace(27),
        source=dict(
            memit=_EE + "MEMIT/mistral-7b.yaml (Mistral-7B-v0.1, 32 blocks) verbatim, v_loss_layer 31",
            alphaedit="no Mistral AlphaEdit file in EasyEdit: " + _EE + "MEMIT/mistral-7b.yaml for every shared field "
                      "(layers, v_*, clamp, kl, mom2_*) plus nullspace_threshold 2e-2 and L2 1 from AlphaEdit/"
                      "qwen2.5-7b.yaml and AlphaEdit/llama3-8b.yaml - the way EasyEdit's AlphaEdit qwen2.5-7b.yaml is its "
                      "MEMIT qwen2.5-7b.yaml plus those two fields (OWNER TO CONFIRM; alternative: AlphaEdit/llama3-8b.yaml)",
            grace="no Mistral GRACE file in EasyEdit: " + _EE + "GRACE/llama-7b.yaml (32 blocks, the Llama architecture "
                  "Mistral-7B shares): layer 27 (relative 27/32 unchanged)")),
}


def rewrite_module(model, layer: int) -> torch.nn.Linear:
    """MEMIT rewrite_module_tmp = "model.layers.{}.mlp.down_proj" (the Linear whose weight MEMIT/AlphaEdit rewrite)."""
    return layers(model)[layer].mlp.down_proj


def param_name(layer: int) -> str:
    """MEMIT's weight name: f"{rewrite_module_tmp.format(layer)}.weight" (memit_main.py execute_memit)."""
    return f"model.layers.{layer}.mlp.down_proj.weight"


def _layer_of(name: str) -> int:
    m = re.search(r"layers\.(\d+)\.mlp\.down_proj", name)
    if m is None:
        raise ValueError(f"not a down_proj parameter name: {name}")
    return int(m.group(1))


# ======================================================================================= small helpers
class _Stop(Exception):
    pass


def _dev(model):
    return next(body_head(model)[1].parameters()).device


def _pad(seqs: Sequence[Sequence[int]], pad_id: int, dev):
    """Right padding, as xl/phase1b._pad: (ids, mask) with mask 1 on real tokens."""
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for r, s in enumerate(seqs):
        ids[r, :len(s)] = torch.tensor(list(s), dtype=torch.long)
        mask[r, :len(s)] = 1
    return ids.to(dev), mask.to(dev)


def _abs_pos(p: int, n: int) -> int:
    q = p if p >= 0 else n + p
    if not 0 <= q < n:
        raise IndexError(f"position {p} outside a prompt of {n} tokens")
    return q


@contextlib.contextmanager
def _tf32(on: bool):
    """TF32 for one FP32 GEMM whose inputs are bf16/fp16 values cast to FP32. Such values (8 / 11 significant bits) are
    exactly representable in TF32 (11 bits), their products are exact in FP32 and cuBLAS accumulates in FP32, so the
    result equals the plain FP32 GEMM up to summation order - at tensor-core speed. Only the legacy flag is touched
    (torch 2.11 raises if the legacy getter meets a TF32 state set through the new fp32_precision API; if the
    getter raises, the new API is in use and the flags are left alone)."""
    if not (on and torch.cuda.is_available()):
        yield
        return
    mm = torch.backends.cuda.matmul
    try:
        prev = mm.allow_tf32
    except RuntimeError:
        yield
        return
    mm.allow_tf32 = True
    try:
        yield
    finally:
        mm.allow_tf32 = prev


# ======================================================================================= second moments (layer_stats)
WIKI = ("wikimedia/wikipedia", "20231101.en")
_MM_OUT_DTYPE: Optional[bool] = None        # does torch.mm(bf16, bf16, out_dtype=float32) work here? (CUDA only)


def _mom2_add(acc: torch.Tensor, f: torch.Tensor, rows: int = 1 << 15) -> None:
    """acc += f^T f with FP32 accumulation (runningstats SecondMoment.add: mom2 += a.t().mm(a)). f: [T, d_ff].
    CUDA bf16/fp16 f: one tensor-core GEMM with FP32 output (torch.mm(..., out_dtype=torch.float32)); bf16 products
    are exact in FP32 and cuBLAS accumulates in FP32, so this is the FP32 product up to summation order, with no FP32
    copy of f. If that call is unavailable: FP32 copies of `rows`-row chunks and addmm under _tf32 (also lossless for
    bf16 inputs). Anything else (CPU, FP32 models): FP32 addmm in chunks."""
    global _MM_OUT_DTYPE
    with torch.autocast(device_type=f.device.type, enabled=False):
        half = f.is_cuda and f.dtype in (torch.bfloat16, torch.float16)
        if half and _MM_OUT_DTYPE is not False:
            try:
                acc.add_(torch.mm(f.T, f, out_dtype=torch.float32))
                _MM_OUT_DTYPE = True
                return
            except (RuntimeError, TypeError):
                _MM_OUT_DTYPE = False
        with _tf32(half):
            for r in range(0, f.shape[0], rows):
                c = f[r:r + rows].float()
                acc.addmm_(c.T, c)


def stats_maxlen(config) -> int:
    """EasyEdit easyeditor/models/rome/layer_stats.py get_ds(), maxlen rule (verbatim logic):
    the first of n_positions / max_sequence_length / max_position_embeddings / seq_length; for model_type 'mistral'
    config.sliding_window if set, else 4096; for model_type containing 'qwen' min(maxlen, 4096).
    Our models: Qwen2.5-* 4096; Mistral-7B-Instruct-v0.3 (sliding_window None) 4096; Llama-3.1-8B 131072
    (max_position_embeddings; EasyEdit has no Llama cap, so Llama documents are effectively not truncated).
    MEMIT's own rule (rome/layer_stats.py) is model.config.n_positions (GPT-2/GPT-J only)."""
    for a in ("n_positions", "max_sequence_length", "max_position_embeddings", "seq_length"):
        if hasattr(config, a):
            maxlen = getattr(config, a)
            break
    else:
        raise NotImplementedError("no context length in the model config")
    mt = getattr(config, "model_type", "") or ""
    if "mistral" in mt:
        maxlen = config.sliding_window if getattr(config, "sliding_window", None) else 4096
    if "qwen" in mt:
        maxlen = min(maxlen, 4096)
    return int(maxlen)


def wiki_sample(dataset: Tuple[str, str] = WIKI, n: int = 100_000, seed: int = 1,
                log: Callable = print) -> Iterator[str]:
    """The `n` documents MEMIT/EasyEdit sample, streamed. util/runningstats.py make_loader(sample_size=n,
    random_sample=1) uses FixedRandomSubsetSampler(ds, seed=1, end=n): random.Random(1).shuffle(list(range(len(ds))))
    and the first n indices. We draw the same indices over the same table (EasyEdit loads wikimedia/wikipedia
    20231101.en, 6,407,814 rows) and keep those rows while streaming the train split once in row order (the 41
    parquet shards in file order, the order of the non-streaming Arrow table). The statistic is a sum over tokens,
    so visiting the documents in stream order instead of shuffled order only changes FP32 summation order.
    The whole table (~11.6 GB of parquet) is streamed once to find the sample; the sample itself is ~0.3 GB of text,
    so materialise it once (e.g. to a jsonl) and pass it as layer_stats(texts=...) for every model.
    (The first rows of the table are not a usable substitute: the first 3,000 average 20k characters, against
    ~3.1k over the whole table.)"""
    from datasets import load_dataset
    name, conf = dataset
    ds = load_dataset(name, conf, split="train", streaming=True)
    total = None
    try:
        total = ds.info.splits["train"].num_examples
    except Exception:
        total = None
    if not total:
        from datasets import load_dataset_builder
        total = load_dataset_builder(name, conf).info.splits["train"].num_examples
    n = min(n, total)
    order = list(range(total))
    random.Random(seed).shuffle(order)
    keep = set(order[:n])
    del order
    log(f"[layer_stats] {name} {conf}: {total} rows, {n} sampled (FixedRandomSubsetSampler seed {seed}), streaming")
    yield from _scan_rows(ds, keep, n)


def _scan_rows(ds, keep: set, n: int, batch_rows: int = 10_000) -> Iterator[str]:
    """The texts of rows `keep` (row indices in stream order) of a streaming dataset, in row order. Reads Arrow
    batches of the text column and converts only the kept rows to Python strings (the table has 6.4M rows)."""
    found, i = 0, 0
    for tbl in ds.select_columns(["text"]).with_format("arrow").iter(batch_size=batch_rows):
        col = tbl.column("text")
        for j in range(tbl.num_rows):
            if i + j in keep:
                yield col[j].as_py()
                found += 1
                if found == n:
                    return
        i += tbl.num_rows
    raise RuntimeError(f"stream ended after {i} rows with {found}/{n} sampled documents found")


def _token_groups(texts: Iterable[str], tok, maxlen: int, group: int) -> Iterator[List[List[int]]]:
    """rome/tok_dataset.py TokenizedDataset.__getitem__: tokenizer.encode(text, truncation=True, max_length=maxlen)
    (special tokens added as the tokenizer does by default: none for Qwen, BOS for Llama-3 and Mistral)."""
    buf: List[str] = []
    for t in texts:
        buf.append(t)
        if len(buf) == group:
            yield tok(buf, truncation=True, max_length=maxlen)["input_ids"]
            buf = []
    if buf:
        yield tok(buf, truncation=True, max_length=maxlen)["input_ids"]


def _prefetch(it: Iterator, depth: int = 4) -> Iterator:
    """Run `it` (streaming + tokenisation) in a background thread so the GPU never waits on it."""
    q: "queue.Queue" = queue.Queue(maxsize=depth)
    end = object()

    def run():
        try:
            for x in it:
                q.put(x)
            q.put(end)
        except BaseException as e:          # re-raised in the consumer
            q.put(e)

    threading.Thread(target=run, daemon=True).start()
    while True:
        x = q.get()
        if x is end:
            return
        if isinstance(x, BaseException):
            raise x
        yield x


def _length_batches(seqs: Sequence[List[int]], token_size: int) -> List[List[List[int]]]:
    """rome/tok_dataset.py length_collation(token_size): sort by length (longest first) and start a new batch when
    width * (rows + 1) would exceed token_size (a single longer document still forms its own batch); empty
    sequences end the group (MEMIT `break`s at the first one)."""
    items = sorted(seqs, key=lambda s: -len(s))
    batches, batch, width = [], [], 0
    for s in items:
        if len(s) == 0:
            break
        if width * (len(batch) + 1) > token_size:
            batches.append(batch)
            batch, width = [], 0
        if not batch:
            width = len(s)
        batch.append(s)
    if batch:
        batches.append(batch)
    return batches


@torch.no_grad()
def layer_stats(model, tok, layers_: Sequence[int], n_samples: Optional[int] = 100_000, log: Callable = print,
                dataset: Tuple[str, str] = WIKI, texts: Optional[Iterable[str]] = None, batch_tokens: int = 1 << 16,
                group: int = 1000, maxlen: Optional[int] = None, seed: int = 1,
                info: Optional[dict] = None) -> Dict[int, torch.Tensor]:
    """{layer: E[k k^T]} (FP32 [d_ff, d_ff], CPU) of the down_proj input k over all non-pad tokens of the sampled
    documents. Port of rome/layer_stats.py layer_stats(to_collect=["mom2"], precision=mom2_dtype="float32") with
    util/runningstats.py SecondMoment (mom2 += a^T a over the flattened non-pad rows, moment() = mom2 / count), as
    called by memit_main.py get_cov (which keeps stat.mom2.moment().float()).

    Data: MEMIT's wikipedia 20200501.en no longer loads; EasyEdit's layer_stats already substitutes
    wikimedia/wikipedia 20231101.en, which we use through `datasets` streaming with MEMIT's sample (see wiki_sample).
    Truncation: maxlen = stats_maxlen(config) (EasyEdit's model-specific rule). texts=... replaces the Wikipedia
    sample (the first n_samples of them are used) so tests never touch the network.

    One forward per batch collects every requested layer: forward pre-hooks on each down_proj accumulate
    k^T k with FP32 accumulation (_mom2_add: a bf16 tensor-core GEMM with FP32 output on the GPU) and the hook
    of max(layers) raises _Stop, so no block after it and no vocabulary projection runs.

    Deviations, none of which changes the statistic beyond floating-point rounding:
    - the forward runs in the model's dtype (bf16 on the GPU) under xl.modeling.autocast; MEMIT/EasyEdit run FP32;
    - documents are batched `group` at a time (MEMIT: 100) into batches of <= batch_tokens padded tokens (MEMIT:
      3 * npos) - grouping only changes padding and summation order; EasyEdit's maxlen = min(maxlen, batch_tokens)
      is not applied (batch_tokens never truncates a document here);
    - no attention mask and no position_ids are passed: with right padding and causal attention, real tokens never
      attend to the trailing pad tokens and their positions are 0..len-1, exactly what MEMIT's padded batch with
      attention_mask and position_ids computes at the non-pad positions; without a padding mask SDPA runs its
      causal kernel instead of materialising a [B, L, L] mask (Llama-3.1 documents may be ~10^5 tokens)."""
    ls = sorted({int(l) for l in layers_})
    top = ls[-1]
    body = body_head(model)[0]
    dev = _dev(model)
    maxlen = int(maxlen or stats_maxlen(base_lm(model).config))
    if texts is not None:
        src: Iterable[str] = itertools.islice(texts, n_samples) if n_samples else texts
        n_expect = n_samples
    else:
        src = wiki_sample(dataset, int(n_samples), seed, log)
        n_expect = n_samples
    mom2: Dict[int, torch.Tensor] = {}
    count = {l: 0 for l in ls}
    cur = {}

    def make(l):
        def pre(mod, inp):
            f = inp[0][cur["valid"]]                             # [T, d_ff] non-pad rows (flatten_masked_batch)
            if l not in mom2:
                mom2[l] = torch.zeros((f.shape[1], f.shape[1]), dtype=torch.float32, device=f.device)
            _mom2_add(mom2[l], f)
            count[l] += int(f.shape[0])
            if l == top:
                raise _Stop
        return pre

    hs = [rewrite_module(model, l).register_forward_pre_hook(make(l)) for l in ls]
    docs, t0, next_log = 0, time.time(), 0
    step = max(1, (n_expect or 10_000) // 20)
    try:
        for ids_group in _prefetch(_token_groups(src, tok, maxlen, group)):
            for b in _length_batches(ids_group, batch_tokens):
                W = len(b[0])
                ids = torch.zeros((len(b), W), dtype=torch.long)          # pad id 0 (pad_sequence), never attended to
                valid = torch.zeros((len(b), W), dtype=torch.bool)
                for r, s in enumerate(b):
                    ids[r, :len(s)] = torch.tensor(s, dtype=torch.long)
                    valid[r, :len(s)] = True
                cur["valid"] = valid.to(dev)
                try:
                    with autocast():
                        body(input_ids=ids.to(dev), use_cache=False)
                except _Stop:
                    pass
            docs += len(ids_group)
            if docs >= next_log:
                dt = time.time() - t0
                log(f"[layer_stats] {docs} docs, {count[top]} tokens, {dt:.0f}s ({count[top] / max(dt, 1e-9):.0f} tok/s)")
                next_log = docs + step
    finally:
        for h in hs:
            h.remove()
    if count[top] == 0:
        raise RuntimeError("layer_stats saw no tokens")
    out = {l: (mom2[l] / count[l]).float().cpu() for l in ls}
    meta = dict(docs=docs, tokens=count[top], maxlen=maxlen, batch_tokens=batch_tokens, seed=seed,
                dataset=None if texts is not None else list(dataset), seconds=round(time.time() - t0, 1))
    log(f"[layer_stats] done: {meta}")
    if info is not None:
        info.update(meta)
    return out


def save_stats(stats: Dict[int, torch.Tensor], path: str, meta: Optional[dict] = None) -> None:
    torch.save({"mom2": {int(l): t.float().cpu() for l, t in stats.items()}, "meta": dict(meta or {})}, path)


def load_stats(path: str) -> Dict[int, torch.Tensor]:
    d = torch.load(path, map_location="cpu", weights_only=True)
    return {int(l): t.float() for l, t in d["mom2"].items()}


# ======================================================================================= keys and values
@torch.no_grad()
def _states(model, prompts: Sequence[Sequence[int]], pos: Sequence[int], layer: int, pad_id: int, site: str,
            batch: int) -> torch.Tensor:
    if len(prompts) != len(pos):
        raise ValueError("one position per prompt")
    dev = _dev(model)
    body = body_head(model)[0]
    blk = layers(model)[layer]
    got: List[torch.Tensor] = []
    if site == "down_in":
        def hook(mod, inp):
            got.append(inp[0])
            raise _Stop
        h = blk.mlp.down_proj.register_forward_pre_hook(hook)
    else:
        def hook(mod, inp, out):
            got.append(out[0] if isinstance(out, tuple) else out)
            raise _Stop
        h = blk.register_forward_hook(hook)
    N = len(prompts)
    order = sorted(range(N), key=lambda k: -len(prompts[k]))
    res = None
    try:
        for c0 in range(0, N, batch):
            ch = order[c0:c0 + batch]
            ids, am = _pad([prompts[k] for k in ch], pad_id, dev)
            got.clear()
            try:
                with autocast():
                    body(input_ids=ids, attention_mask=am, use_cache=False)
            except _Stop:
                pass
            pp = torch.tensor([_abs_pos(pos[k], len(prompts[k])) for k in ch], device=dev)
            v = got[0][torch.arange(len(ch), device=dev), pp].float()
            if res is None:
                res = torch.empty((N, v.shape[-1]), dtype=torch.float32, device=dev)
            res[torch.tensor(ch, device=dev)] = v
    finally:
        h.remove()
    return res


def down_inputs(model, prompts: Sequence[Sequence[int]], pos: Sequence[int], layer: int, pad_id: int,
                batch: int = 64) -> torch.Tensor:
    """[N, d_ff] FP32: input of block `layer`'s down_proj at token pos[i] of prompt i (negative = from the end).
    Right-padded batches (xl.modeling convention); the forward stops at that down_proj. This is MEMIT's key
    (compute_z.py get_module_input_output_at_words -> repr_tools.get_reprs_at_idxs, Trace input of rewrite_module)."""
    return _states(model, prompts, pos, layer, pad_id, "down_in", batch)


def block_out(model, prompts: Sequence[Sequence[int]], pos: Sequence[int], layer: int, pad_id: int,
              batch: int = 64) -> torch.Tensor:
    """[N, d] FP32 residual-stream output of block `layer` at token pos[i] (MEMIT's cur_z: layer_module_tmp output)."""
    return _states(model, prompts, pos, layer, pad_id, "out", batch)


@dataclass
class KeySpec:
    """The key prompts of ONE request (one entity). prompts: token ids; pos: the entity's last-token index in each
    (MEMIT fact_token "subject_last"); group: MEMIT context type of each prompt (0 = bare "{}" template, 1 = the
    generated-prefix templates); zp: index of the bare request prompt, used for cur_z."""
    prompts: List[List[int]]
    pos: List[int]
    group: List[int]
    zp: int


def compute_ks(model, specs: Sequence[KeySpec], layer: int, pad_id: int, batch: int = 64) -> torch.Tensor:
    """[N, d_ff] FP32, one key per request: memit/compute_ks.py compute_ks - the down_proj inputs of all of a
    request's prompts, averaged within each context type, then the type means averaged."""
    flat, fpos = [], []
    for s in specs:
        if not (len(s.prompts) == len(s.pos) == len(s.group)):
            raise ValueError("KeySpec fields must have equal lengths")
        flat += [list(p) for p in s.prompts]
        fpos += list(s.pos)
    K = down_inputs(model, flat, fpos, layer, pad_id, batch)
    out, i = [], 0
    for s in specs:
        k = K[i:i + len(s.prompts)]
        i += len(s.prompts)
        g = torch.tensor(s.group, device=k.device)
        out.append(torch.stack([k[g == t].mean(0) for t in sorted(set(s.group))]).mean(0))
    return torch.stack(out)


def cur_zs(model, specs: Sequence[KeySpec], z_layer: int, pad_id: int, batch: int = 64) -> torch.Tensor:
    """[N, d] FP32: block z_layer's output at the entity's last token of each request's bare prompt (memit_main.py
    execute_memit: get_module_input_output_at_words(..., context_templates=[request["prompt"]], ...)[1])."""
    return block_out(model, [s.prompts[s.zp] for s in specs], [s.pos[s.zp] for s in specs], z_layer, pad_id, batch)


# ======================================================================================= closed-form updates
def _memit_adj(K: torch.Tensor, cov: torch.Tensor, lam: float) -> torch.Tensor:
    """memit_main.py execute_memit: adj_k = solve(mom2_update_weight * cov.double() + K K^T, K), float64. K: [d_ff, N]."""
    K = K.double()
    A = lam * cov.to(K.device).double() + K @ K.T
    return torch.linalg.solve(A, K)


def _alpha_adj(K: torch.Tensor, P: torch.Tensor, L2: float, C: Optional[torch.Tensor] = None) -> torch.Tensor:
    """B = (P (K K^T + C) + L2 I)^{-1} P K, so AlphaEdit's upd_matrix^T = solve(P (K K^T + C) + L2 I, P K R^T) = B R^T."""
    K = K.double()
    P = P.to(K.device).double()
    KK = K @ K.T
    if C is not None:
        KK = KK + C.to(K.device).double()
    M = P @ KK + L2 * torch.eye(K.shape[0], dtype=torch.float64, device=K.device)
    return torch.linalg.solve(M, P @ K)


def memit_update(K: torch.Tensor, R: torch.Tensor, cov: torch.Tensor, lam: float) -> torch.Tensor:
    """MEMIT's update for keys K [d_ff, N] (columns) and residuals R [d, N]: dW = R adj_k^T [d, d_ff] (float64), the
    minimiser of ||dW K - R||_F^2 + lam tr(dW cov dW^T) (memit_main.py execute_memit)."""
    return R.double().to(K.device) @ _memit_adj(K, cov, lam).T


def alphaedit_update(K: torch.Tensor, R: torch.Tensor, P: torch.Tensor, L2: float,
                     C: Optional[torch.Tensor] = None) -> torch.Tensor:
    """AlphaEdit_main.py apply_AlphaEdit_to_model, literally: upd = solve(P (K K^T + cache_c) + L2 I, P K R^T), then
    upd_matrix_match_shape -> [d, d_ff] (float64 here; the authors solve in FP32)."""
    K = K.double()
    P = P.to(K.device).double()
    KK = K @ K.T + (0 if C is None else C.to(K.device).double())
    M = P @ KK + L2 * torch.eye(K.shape[0], dtype=torch.float64, device=K.device)
    return torch.linalg.solve(M, P @ K @ R.double().to(K.device).T).T


def alphaedit_projection(cov: torch.Tensor, threshold: float, method: str = "svd") -> torch.Tensor:
    """AlphaEdit experiments/evaluate.py get_project: U, S, _ = svd(cov); P = U[:, S < threshold] U[:, S < threshold]^T
    (the projector onto the near-null space of the key second moment; the authors run it on the CPU in FP32).
    method="eigh" gives the same projector for a symmetric PSD cov (singular values = |eigenvalues|) much faster;
    the default is the authors' SVD. Runs on cov's device and dtype."""
    if method == "svd":
        U, S, _ = torch.linalg.svd(cov, full_matrices=False)
    elif method == "eigh":
        S, U = torch.linalg.eigh(cov)
        S = S.abs()
    else:
        raise ValueError(method)
    idx = (S < threshold).nonzero(as_tuple=True)[0]
    return U[:, idx] @ U[:, idx].T


# ======================================================================================= side path (Dose)
def _side_hook(terms: List[Tuple[float, Delta]], chunk: int = 8192):
    def hook(mod, inp, out):
        x = inp[0]
        shp = out.shape
        x2 = x.reshape(-1, x.shape[-1])
        acc = out.reshape(-1, shp[-1]).float()
        parts = []
        with torch.autocast(device_type=x.device.type, enabled=False):
            for r in range(0, x2.shape[0], chunk):                    # bounded FP32 copy of x
                xf = x2[r:r + chunk].float()
                a = acc[r:r + chunk]
                for s, t in terms:
                    if isinstance(t, tuple):
                        a = a + s * F.linear(F.linear(xf, t[1]), t[0])
                    else:
                        a = a + s * F.linear(xf, t)
                parts.append(a)
        return torch.cat(parts).reshape(shp).to(out.dtype)
    return hook


class Dose:
    """Applies weight deltas at scale s as an FP32 side path on each touched down_proj:
    out <- (out.float() + s * dW x).to(out.dtype), i.e. W = W0 + s dW, without modifying any weight.
    deltas: {param_name: dW [d, d_ff]} or {param_name: (A [d, r], B [r, d_ff])} (dW = A @ B); several deltas on the same
    module add up (one hook per module). set(0) removes every hook, so the model is bitwise the parent; restore() too."""

    def __init__(self, model, deltas: Optional[Dict[str, Delta]] = None):
        self.model = model
        self.terms: Dict[torch.nn.Module, List[Delta]] = {}
        self.handles: list = []
        self.s = 0.0
        for k, v in (deltas or {}).items():
            self.add(k, v)

    def add(self, name: str, delta: Delta) -> "Dose":
        mod = rewrite_module(self.model, _layer_of(name))
        dev = mod.weight.device
        if isinstance(delta, tuple):
            a, b = delta
            if a.shape[0] != mod.out_features or b.shape[1] != mod.in_features:
                raise ValueError(f"factor shapes {tuple(a.shape)} x {tuple(b.shape)} do not match {name}")
            t: Delta = (a.detach().float().to(dev), b.detach().float().to(dev))
        else:
            if tuple(delta.shape) != tuple(mod.weight.shape):
                raise ValueError(f"delta shape {tuple(delta.shape)} does not match {name} {tuple(mod.weight.shape)}")
            t = delta.detach().float().to(dev)
        self.terms.setdefault(mod, []).append(t)
        if self.handles:                                   # re-install at the current scale
            self.set(self.s)
        return self

    def set(self, s: float) -> "Dose":
        for h in self.handles:
            h.remove()
        self.handles = []
        self.s = float(s)
        if self.s == 0.0:
            return self
        for mod, ts in self.terms.items():
            self.handles.append(mod.register_forward_hook(_side_hook([(self.s, t) for t in ts])))
        return self

    def restore(self) -> "Dose":
        return self.set(0.0)


# ======================================================================================= MEMIT / AlphaEdit
def memit_deltas(model, specs: Sequence[KeySpec], zs: torch.Tensor, layers_: Sequence[int],
                 covs: Optional[Dict[int, torch.Tensor]], lam: float, pad_id: int, alpha: Optional[dict] = None,
                 log: Callable = print, batch: int = 64, factored: bool = False) -> Dict[str, Delta]:
    """MEMIT's insertion loop, memit_main.py execute_memit after the z's are known (zs: [N, d], the target block
    outputs at z_layer = layers[-1], one per request, e.g. from compute_z). For each layer i of the band, in order:
      keys K_i  = compute_ks with the model updated so far           ([d_ff, N] after .T),
      cur_zs    = block z_layer output at zp / pos[zp], model updated so far,
      targets   = zs - cur_zs;  resid = targets / (len(layers) - i),
      MEMIT     : adj_k = solve(lam * cov + K K^T, K) in float64, upd = resid @ adj_k^T,
      AlphaEdit : (alpha=dict(P={layer: P}, L2=..., C={layer: cache_c} optional, default 0); AlphaEdit_main.py)
                  upd = solve(P (K K^T + C) + L2 I, P K resid^T)^T = resid @ B^T with B = solve(M, P K) (same matrix),
    then the update is applied (here: as the FP32 side path, so later layers' keys and cur_z see it) and recorded.
    At the end every side path is removed (MEMIT restores the original weights) and the deltas are returned:
    {param_name: dW FP32 CPU [d, d_ff]} (apply_memit_to_model adds them), or with factored=True
    {param_name: (resid [d, N], adj^T [N, d_ff])} - MEMIT's own deltas format (adj_k, resid), transposed.

    Deviations: weights are never written (side path); AlphaEdit's solve runs in float64 (authors: FP32), for one
    batch of requests (cache_c = 0 unless alpha["C"] is given); lam is MEMIT's mom2_update_weight."""
    ls = list(layers_)
    z_layer = ls[-1]
    dev = _dev(model)
    zs = zs.to(dev).double()
    if zs.shape[0] != len(specs):
        raise ValueError("zs must be [N, d] with one row per KeySpec")
    side = Dose(model)
    out: Dict[str, Delta] = {}
    tag = "AlphaEdit" if alpha is not None else "MEMIT"
    try:
        for i, l in enumerate(ls):
            K = compute_ks(model, specs, l, pad_id, batch).double().T              # [d_ff, N]
            cz = cur_zs(model, specs, z_layer, pad_id, batch).double().T           # [d, N]
            targets = zs.T - cz
            log(f"[{tag}] layer {l}: writing {K.shape[1]} key/value pair(s); z error "
                f"{torch.linalg.norm(targets, dim=0).mean().item():.4f}")
            resid = targets / (len(ls) - i)
            if alpha is None:
                adj = _memit_adj(K, covs[l], lam)
            else:
                C = (alpha.get("C") or {}).get(l)
                adj = _alpha_adj(K, alpha["P"][l], float(alpha["L2"]), C)
            name = param_name(l)
            W = rewrite_module(model, l).weight
            upd_norm = torch.sqrt(torch.trace((resid.T @ resid) @ (adj.T @ adj)).clamp_min(0)).item()
            log(f"[{tag}] layer {l}: orig norm {torch.linalg.norm(W.float()).item():.4f}  upd norm {upd_norm:.6f}")
            d: Delta = (resid.float(), adj.T.float()) if factored else (resid @ adj.T).float()  # MEMIT: upd.float()
            side.add(name, d)                              # the model "updated so far" = exactly what is returned
            side.set(1.0)
            out[name] = (d[0].cpu(), d[1].cpu()) if factored else d.cpu()
    finally:
        side.restore()
    return out


# ======================================================================================= GRACE
class Grace:
    """EasyEdit GRACE (easyeditor/models/grace/GRACE.py: GRACE, GRACEAdapter; grace_main.py apply_grace_to_model;
    utils.py tokenize) as hooks on block `hp["layer"]`'s mlp.down_proj (EasyEdit wraps that Linear in GRACEAdapter).

    Codebook: keys = down_proj inputs (d_ff) at the query token, values = down_proj outputs (d, trainable FP32),
    one deferral radius per key (init hp["eps"]); at use, the nearest key (Euclidean, torch.cdist in FP32) replaces
    the layer output at the query token by its value when the distance is <= its radius (replacement "replace_last").

    edit(prompts, targets): one request at a time, as apply_grace_to_model is called per request (the codebook
    persists). Per request: input = prompt + target, labels = -100 on the prompt; key_id = (labels == -100).sum() - 1
    (the last prompt token); n_iter steps of Adam(lr=edit_lr) on the values with the model's mean next-token loss on
    the target tokens; the first forward (iter 0) runs GRACEAdapter's codebook logic: no key -> new key; nearest key
    farther than eps0 + its radius -> new key; within it with a different label (label_match: equal mean of the
    label tensors) -> new key and both radii split to d/2 (minus 1e-5 for the old one); same label and farther than
    its radius -> eps_expand "coverage" (radius := d) or "moving_average" (key moves halfway, radius := d). The new
    value is "cold" (U[0,1)^d, from a seeded generator) or "warm" (the current output).

    Query token at scoring time (attach()): EasyEdit evaluates GRACE through GRACE.generate, which resets key_id to
    -1, so the adapter's first forward takes the query at the last prompt token (args[0].shape[1] - 1) and every later
    forward of that generate (use_cache=False, the full sequence again) uses min(key_id, length - 1) = the same last
    prompt token: continuation tokens are never queried and never replaced; the replaced last-prompt-token state
    reaches them through attention. We implement exactly that for batches and our two-pass scoring:
      * a forward without a KV cache (prompt pass): the query is each row's last real token (last attention_mask==1
        position; right or left padding; no mask -> the last position), decided per row as EasyEdit decides per row;
      * a forward with a non-empty KV cache (continuation pass, or generate() steps): GRACE does nothing; the cached
        keys/values of blocks > layer already carry the replaced prompt-token state, so the result equals EasyEdit's
        no-cache generate. A single-pass prompt+continuation forward must set the prompt-end positions with
        `with grace.query_at(positions): ...` (else its last real token would be a continuation token).
    EasyEdit's plain __call__ path (not generate) would instead reuse the last edit's key_id for every input
    (min(key_id, len - 1)), a stale state its GRACE evaluation never uses; we do not reproduce it.

    Deviations: (1) key_labels are appended in key order (EasyEdit's current add_key prepends the new label while
    appending the key, so key_labels[nearest_key] names the wrong key; the original GRACE code appends); (2) edit ids,
    rollback and the "adv" perturbation training are not ported (val_train "sgd", replacement "replace_last" and
    dist_fn "euc" are the only values in EasyEdit's yamls; other values raise); (3) the loss uses the FP32 vocabulary
    projection (xl.modeling._head_logprobs) on the target positions, the mean of which is HF's mean cross-entropy;
    (4) the cold value comes from a seeded torch.Generator, not the global RNG; (5) cache_prefix=True (default): the
    iter-0 forward runs the whole model and records block `layer`'s input and every later block's arguments; iters
    1..n_iter-1 rerun only blocks layer..end (blocks before it do not depend on the values), the same computation."""

    def __init__(self, model, hp: dict, tok=None, seed: int = 0, cache_prefix: bool = True):
        self.model, self.tok, self.hp = model, tok, dict(hp)
        if "layer" in self.hp:
            self.layer = int(self.hp["layer"])
        else:
            self.layer = int(re.search(r"layers\[(\d+)\]", self.hp["inner_params"][0]).group(1))
        for k, ok in (("dist_fn", ("euc",)), ("val_train", ("sgd",)), ("replacement", ("replace_last",)),
                      ("eps_expand", ("coverage", "moving_average")), ("val_init", ("cold", "warm"))):
            if self.hp[k] not in ok:
                raise NotImplementedError(f"GRACE {k}={self.hp[k]!r} is not ported")
        self.mod = rewrite_module(model, self.layer)
        self.dev = self.mod.weight.device
        self.init_epsilon = float(self.hp["eps"])
        self.cache_prefix = cache_prefix
        self.gen = torch.Generator().manual_seed(seed)
        self.keys: Optional[torch.Tensor] = None          # [n, d_ff] FP32
        self.values: Optional[torch.nn.Parameter] = None  # [n, d] FP32
        self.epsilons: Optional[torch.Tensor] = None      # [n] FP32
        self.key_labels: List[torch.Tensor] = []
        self.chosen_key = None
        self.losses: List[List[float]] = []
        self.log_dict: dict = {}
        self._train: Optional[dict] = None
        self._q: Optional[torch.Tensor] = None
        self._override: Optional[torch.Tensor] = None
        self._handles: list = []

    # ---------------------------------------------------------------- codebook (GRACEAdapter)
    def _replace(self, x: torch.Tensor, out: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        rows = torch.arange(x.shape[0], device=x.device)
        query = x[rows, q]
        with torch.autocast(device_type=x.device.type, enabled=False):
            dists = torch.cdist(self.keys, query.float(), p=2).view(-1, len(query))       # cdist_float32
            smallest, chosen = dists.min(0)
            eps = self.epsilons[chosen].view(-1, 1)
            val = self.values[chosen].to(dtype=out.dtype)
            out[rows, q] = torch.where(smallest.view(-1, 1) <= eps, val, out[rows, q])
        self.chosen_key = chosen
        return out

    def _new_value(self, out_tok: torch.Tensor) -> torch.Tensor:
        if self.hp["val_init"] == "cold":
            return torch.rand(1, self.mod.out_features, generator=self.gen).to(self.dev)
        return out_tok.detach().float().reshape(1, -1).clone()

    def _add_key(self, query: torch.Tensor, value: torch.Tensor, label: torch.Tensor) -> None:
        self.keys = torch.vstack([self.keys, query])
        self.values = torch.nn.Parameter(torch.vstack([self.values.detach(), value]), requires_grad=True)
        self.epsilons = torch.cat([self.epsilons, torch.tensor([self.init_epsilon], device=self.dev)])
        self.key_labels = self.key_labels + [label]

    @staticmethod
    def _label_match(a: torch.Tensor, b: torch.Tensor) -> bool:
        return bool(a.float().mean() == b.float().mean())

    def _codebook_update(self, query: torch.Tensor, out_tok: torch.Tensor, label: torch.Tensor) -> None:
        """GRACEAdapter.forward, training branch at iter 0 (query: [1, d_ff] FP32)."""
        new_value = self._new_value(out_tok)
        if self.keys is None or self.keys.numel() == 0:
            self.keys = query.clone()
            self.values = torch.nn.Parameter(new_value, requires_grad=True)
            self.epsilons = torch.tensor([self.init_epsilon], device=self.dev)
            self.key_labels = [label]
            return
        dists = torch.cdist(self.keys, query, p=2).view(-1, 1)
        smallest, nearest = dists.min(0)
        smallest, nearest = smallest[0], int(nearest[0])
        if smallest > self.init_epsilon + self.epsilons[nearest]:
            self._add_key(query, new_value, label)
        elif not self._label_match(label, self.key_labels[nearest]):
            self._add_key(query, new_value, label)
            self.epsilons[nearest] = smallest / 2 - 1e-5          # split_epsilons_in_half
            self.epsilons[-1] = smallest / 2
        elif smallest > self.epsilons[nearest]:
            if self.hp["eps_expand"] == "coverage":
                self.epsilons[nearest] = smallest
            else:                                                  # moving_average
                self.keys[nearest] = 0.5 * self.keys[nearest] + 0.5 * query[0]
                self.epsilons[nearest] = smallest

    def _train_hook(self, mod, inp, out):
        st = self._train
        x = inp[0]
        token = min(st["key_id"], x.shape[1] - 1)
        if st["iter"] == 0:
            with torch.autocast(device_type=x.device.type, enabled=False):
                self._codebook_update(x[:, token].detach().float(), out[:, token], st["label"])
        q = torch.full((x.shape[0],), token, dtype=torch.long, device=x.device)
        return self._replace(x, out, q)

    # ---------------------------------------------------------------- editing (GRACE.edit)
    def edit(self, prompts: Sequence[Sequence[int]], targets: Sequence[Sequence[int]], log: Callable = print) -> "Grace":
        if len(prompts) != len(targets):
            raise ValueError("one target per prompt")
        for j, (p, t) in enumerate(zip(prompts, targets)):
            self._edit_one([int(v) for v in p], [int(v) for v in t], j, log)
        return self

    def _edit_one(self, prompt: List[int], target: List[int], j: int, log: Callable) -> None:
        if not prompt or not target:
            raise ValueError("empty prompt or target")
        body, head = body_head(self.model)
        blocks = layers(self.model)
        n = len(blocks)
        ids = torch.tensor([prompt + target], dtype=torch.long, device=self.dev)
        labels = torch.tensor([[-100] * len(prompt) + target], dtype=torch.long)
        key_id = int((labels == -100).sum()) - 1
        sel = slice(key_id, ids.shape[1] - 1)                     # positions whose next token is a target token
        tgt = ids[0, key_id + 1:]
        self._train = dict(key_id=key_id, label=labels, iter=0)
        cap: Dict[int, tuple] = {}

        def grab(i):
            def pre(mod, args, kwargs):
                cap.setdefault(i, (args, dict(kwargs)))
            return pre

        hs = [self.mod.register_forward_hook(self._train_hook)]
        ch = [blocks[i].register_forward_pre_hook(grab(i), with_kwargs=True) for i in range(self.layer, n)] \
            if self.cache_prefix else []
        losses: List[float] = []
        opt = None
        try:
            with train_attention():
                for it in range(int(self.hp["n_iter"])):
                    self._train["iter"] = it
                    with autocast():
                        if it == 0 or not self.cache_prefix:
                            h = body(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
                            for c in ch:
                                c.remove()
                            ch = []
                        else:
                            x = cap[self.layer][0][0]
                            for i in range(self.layer, n):
                                a, kw = cap[i]
                                x = blocks[i](x, *a[1:], **kw)
                                x = x[0] if isinstance(x, tuple) else x
                            h = body.norm(x)
                    loss = -_head_logprobs(head, h[0, sel], tgt).mean()
                    if it == 0:   # GRACE.edit: the optimizer is built after the first forward (which creates the key)
                        opt = torch.optim.Adam([self.values], lr=float(self.hp["edit_lr"]))
                    loss.backward()
                    opt.step()
                    opt.zero_grad()
                    losses.append(float(loss.detach()))
        finally:
            for hd in hs + ch:
                hd.remove()
            self._train = None
        self.losses.append(losses)
        self.log_dict = dict(chosen_key=int(self.chosen_key[0]), nkeys=int(self.keys.shape[0]))
        log(f"[GRACE] edit {j}: layer {self.layer}, key_id {key_id}, loss {losses[0]:.4f} -> {losses[-1]:.4f}, "
            f"keys {self.log_dict['nkeys']}, chosen {self.log_dict['chosen_key']}")

    # ---------------------------------------------------------------- scoring (attach / detach)
    def _body_pre(self, mod, args, kwargs):
        if self._train is not None:
            return None
        ids = kwargs.get("input_ids", args[0] if args else None)
        ref = ids if ids is not None else kwargs.get("inputs_embeds")
        B, L = ref.shape[0], ref.shape[1]
        if self._override is not None:
            self._q = self._override.to(ref.device)
            return None
        pkv = kwargs.get("past_key_values")
        past = 0
        if pkv is not None:
            past = int(pkv.get_seq_length()) if hasattr(pkv, "get_seq_length") else int(pkv[0][0].shape[-2])
        if past > 0:
            self._q = None
            return None
        am = kwargs.get("attention_mask")
        if am is None or am.dim() != 2:
            self._q = torch.full((B,), L - 1, dtype=torch.long, device=ref.device)
        else:
            a = am[:, -L:] != 0
            self._q = (L - 1) - a.flip(1).int().argmax(1)
        return None

    def _infer_hook(self, mod, inp, out):
        if self._train is not None or self.keys is None or self._q is None:
            return None
        if self._q.shape[0] != inp[0].shape[0]:
            raise RuntimeError("GRACE query positions do not match the batch")
        with torch.no_grad():
            return self._replace(inp[0], out, self._q)

    @contextlib.contextmanager
    def query_at(self, positions):
        """Explicit per-row query token for the forwards inside the block (e.g. single-pass prompt+continuation)."""
        self._override = torch.as_tensor(positions, dtype=torch.long)
        try:
            yield self
        finally:
            self._override = None

    def attach(self) -> "Grace":
        if not self._handles:
            body = body_head(self.model)[0]
            self._handles = [body.register_forward_pre_hook(self._body_pre, with_kwargs=True),
                             self.mod.register_forward_hook(self._infer_hook)]
        return self

    def detach(self) -> "Grace":
        for h in self._handles:
            h.remove()
        self._handles = []
        self._q = None
        return self
