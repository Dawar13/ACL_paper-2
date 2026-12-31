"""Part G of the "Found but Not Said" study (instruction §5: G1-G5; G6 is agent E's) and the LAPE language-neuron
sets of §7 M7 (Tang et al., ACL 2024). Owner: agent C.

Conventions (reports/study/ARCHITECTURE.md):
- "state after block l" = output of layers(model)[l] (= output_hidden_states[l + 1]); blocks 0..nb-1, no embedding layer.
- Inputs are tokenised with the tokenizer's default special tokens (BOS for Llama, Mistral, Gemma; none for Qwen).
  Sentence state = the fp32 mean of the block output over the sentence's tokens without special tokens and without
  sequence position 0 (the attention sink; sink_excluded); "last" = the
  state at the last such token. Both are reported everywhere ("mean" is the primary state).
- Before every cosine, the layer's global mean state over all sentences of all languages is subtracted (separately
  for "mean" and "last" states). The language-neutral variant subtracts each language's own mean instead (Chang et al.,
  EMNLP 2022). CKA centres each matrix itself (Kornblith et al., ICML 2019), so no extra centring is needed there.
- Relative depth = block / nb; depth_layer(nb, f) = round(f * nb) clipped to [0, nb - 1] (as xl.study.mech).
- Logit lens = the final norm, then the unembedding in FP32 (+ the model's final-logit soft-cap if its config has one).

Entry points: run_G(S, parts, langs) and lape_sets(S, langs). Both take the session S of ARCHITECTURE.md
(S["m"], S["tok"], S["A"], S["pad"], S["out"], S["log"], S["left"], S["flores"], S["key"]), check S["left"]() and
return JSON-able dicts; arrays go to S["out"]/G/. The post-hoc statistics that need no GPU (trees, Mantel, partial
Mantel, lang2vec, H12, H14, H17) are functions here, driven by scripts/study_geometry_laptop.py.

Every deviation from the instruction or the borrowed code is listed in DEVIATIONS (returned in every result).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import random
import unicodedata
import urllib.request
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from xl import config as C
from xl.modeling import _head_fp32, autocast, body_head, layers
from xl.study import langs as LG
from xl.study.common import TimeUp, check_time

# ----------------------------------------------------------------------------------------------- constants
G_SEED = C.MASTER_SEED          # folds, control labels, permutations, few-shot draws of G5c
BOOT_SEED = 270129               # xl.metrics / xl.study.metrics bootstrap seed
BOOT_DRAWS = 2000
EN = "eng_Latn"
N_SENT = 300                     # §5: FLORES dev, the first 300 sentences
FOLDS = 5
BRIDGE_FRAC = 0.8
PERMS = 10000
LDA_RIDGE = 1e-4                 # relative ridge on the within-class scatter (x trace/d), for a stable Cholesky
PROBE_C = 1.0                    # sklearn LogisticRegression defaults: C = 1, L2, lbfgs, max_iter = 100
PROBE_ITERS = 100
TREE_DEPTHS = (0.25, 0.9)        # plus the bridge-peak layer
LAPE_LANGS = ("en", "de", "tr", "ru", "hi", "zh", "as")       # EN + the main languages (§2, M7 columns)
LAPE_RULE = {"top_rate": 0.01, "filter_rate": 0.95, "activation_bar_ratio": 0.95}   # identify.py of Tang et al.
G5_MAX_NEW = 24
G5_SHOTS = 5

# G3: Wendler et al. (ACL 2024), github.com/epfl-dlab/llm-latent-language at a pinned commit
WENDLER_REPO = "epfl-dlab/llm-latent-language"
WENDLER_COMMIT = "d0e4f292f204d69bf9bc51cbe35e73e4f66e896f"
WENDLER_LANGS = ("de", "en", "fr", "ru", "zh")
WENDLER_NAME = {"fr": "Français", "de": "Deutsch", "ru": "Русский", "en": "English", "zh": "中文"}
DUMAS_NAME = {"en": "English", "de": "Deutsch", "ru": "Русский", "fr": "Français", "zh": "中文", "es": "Español",
              "hi": "हिन्दी", "ja": "日本語", "ko": "한국어"}       # Dumas et al. lang2name (= xl.ctw.DUMAS_NAME)
EXTRA_NAME = {"tr": "Türkçe", "as": "অসমীয়া", "ur": "اردو", "zh-Hant": "繁體中文"}   # endonyms, not in either repo
G3_NAME = {**WENDLER_NAME, "hi": DUMAS_NAME["hi"], "tr": EXTRA_NAME["tr"]}
G3_TRANSLATION = (("fr", "de"), ("ru", "hi"), ("de", "ru"), ("tr", "fr"), ("fr", "zh"), ("de", "zh"), ("ru", "zh"))
G3_CLOZE = ("de", "fr", "ru", "zh")
G3_SEED = 42                     # their notebooks' seed (np.random.seed(42))
G3_K = 5                         # Translation.ipynb sample(k=5): 4 examples + the query
G3_SKIP = 2                      # Cloze.ipynb n_skip = 2 examples
G3_PREFIX_LANGS = ("zh", "ru", "hi")   # their unicode_prefix_tokid rule (zh, ru), extended to hi (non-Latin output)
DUMAS_CSV = os.path.join("data_ctw", "dumas_word_translation.csv")

DEVIATIONS = [
    "G1 probe: torch L-BFGS multinomial logistic regression with sklearn's default objective (L2, C=1, 100 "
    "iterations) on standardised features (scaler fit on the training folds), on the GPU; 5 folds stratified by "
    "language. Control task (Hewitt and Liang 2019): each parallel-sentence id (the 'type') gets one random class of "
    "35, the same in every language; selectivity = language-ID accuracy - control accuracy. No probe on the "
    "language-neutral states (subtracting each language's mean removes the class means by construction).",
    "G4: Fisher LDA via Cholesky whitening of the pooled within-language scatter with a relative ridge of 1e-4 "
    "(x trace/d); EN-vs-X directions = (pooled S_W + ridge)^-1 (mu_X - mu_EN), unit norm.",
    "G3: single-token filter of their notebooks adapted to byte-level BPE (Qwen, Llama 3: 'Ġ' + bytes) and "
    "SentencePiece ('▁'); their unicode-prefix token (zh, ru) also for hi; items whose ZH token set meets the "
    "output set are dropped too (needed to read the ZH probability); cloze also single-token filtered (§5). Hindi "
    "words come from Dumas et al.'s csv (Wendler et al. have no Hindi); tr->fr has no Turkish list in either source.",
    "G5c: Dumas et al.'s prompt format with an extended lang2name (tr, as, ur, zh-Hant endonyms); the five few-shot "
    "pairs are drawn from the study's Wikidata labels of other non-year pool values (the Dumas csv has no tr, as, "
    "ur, zh-Hant); greedy 24 tokens, cut at the closing quote; years also match in native digits (hi, ur, as).",
    "G5d/e: the value word's state = the state at its last token in 'Word: {label}' (mean over its tokens also "
    "reported for d); centroids = mean over EN + the six main languages, saved raw with the relation mean 'mu'.",
    "LAPE: FLORES dev (all 997 sentences per language), each sentence its own sequence (special tokens excluded), "
    "activation act_fn(gate_proj(x)) > 0 counted per neuron; their identify.py rule and thresholds unchanged.",
]


# ----------------------------------------------------------------------------------------------- small helpers
def _log(S, msg: str) -> None:
    if S is not None and callable(S.get("log")):
        S["log"](msg)


def _dev(model):
    return next(body_head(model)[1].parameters()).device


def _r(x, nd: int = 5):
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return _r(x.tolist(), nd)
    if isinstance(x, torch.Tensor):
        return _r(x.tolist(), nd)
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def depth_layer(nb: int, frac: float) -> int:
    return min(nb - 1, max(0, int(round(frac * nb))))


def mid_third(nb: int) -> List[int]:
    """Blocks with relative depth l / nb in [1/3, 2/3)."""
    return [l for l in range(nb) if 1 / 3 <= l / nb < 2 / 3]


def _gdir(S) -> str:
    d = os.path.join(S.get("out") or ".", "G")
    os.makedirs(d, exist_ok=True)
    return d


def _flores(S, code: str, n: Optional[int] = None) -> List[str]:
    fl = (S.get("flores") or {}).get("dev")
    if fl is None:
        from xl.study.bench import load_flores
        fl = load_flores(".", "dev")
        S.setdefault("flores", {})["dev"] = fl
    for k in (code, LG.FLORES_PLUS_RENAMED.get(code), LG.NLLB.get(code)):
        if k and k in fl:
            return list(fl[k][:n] if n else fl[k])
    raise KeyError(f"FLORES dev: no sentences for {code}")


def _json_dump(path: str, obj) -> None:
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "wt", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


# ----------------------------------------------------------------------------------------------- state capture
def sink_excluded(masks: Sequence[Sequence[int]]) -> List[List[int]]:
    """Sentence-mean masks without sequence position 0, the attention sink (DECISIONS_LOG 31 Dec 09:10, bug fix).
    With a BOS token (Llama, Mistral) position 0 is already special, so nothing changes. Without one (Qwen) the first
    word is the sink and carries the massive activations that otherwise dominate the mean state from block 3 on.
    A sentence with a single content token keeps it."""
    out = []
    for m in masks:
        m = list(m)
        if m and m[0] == 1 and sum(m) > 1:
            m[0] = 0
        out.append(m)
    return out


def special_masks(tok, texts: Sequence[str]) -> Tuple[List[List[int]], List[List[int]]]:
    """Token ids with the tokenizer's default special tokens, and masks with 1 on the non-special tokens."""
    enc = tok(list(texts), add_special_tokens=True, return_special_tokens_mask=True)
    ids = [list(x) for x in enc["input_ids"]]
    masks = [[1 - int(s) for s in sm] for sm in enc["special_tokens_mask"]]
    for k, m in enumerate(masks):
        if not any(m):
            raise ValueError(f"text {k} has no non-special token: {texts[k]!r}")
    return ids, masks


@torch.no_grad()
def capture_spans(model, ids: Sequence[List[int]], masks: Sequence[List[int]], pad_id: int, *, states: bool = True,
                  neurons: bool = False, batch_tokens: int = 1 << 15, store_dtype=torch.float32, store_device=None,
                  S=None, what: str = "capture") -> Dict:
    """One forward per sequence (right-padded batches, longest first; padding never reaches real tokens).
    states: for every block, the fp32 mean of the block output over the positions with mask 1 and the state at the
    last such position -> "mean", "last": (N, nb, d) in store_dtype on store_device (default: the model's device).
    neurons (LAPE): per block, how often each MLP neuron's activation act_fn(gate_proj(x)) is > 0 over the masked
    positions -> "over_zero" (nb, d_ff) int64 and "n" (number of masked positions)."""
    dev = _dev(model)
    body = body_head(model)[0]
    Ls = layers(model)
    nb = len(Ls)
    N = len(ids)
    out: Dict = {}
    cur: Dict = {}
    if states:
        d = model.config.hidden_size
        sd = store_device or dev
        out["mean"] = torch.zeros((N, nb, d), dtype=store_dtype, device=sd)
        out["last"] = torch.zeros((N, nb, d), dtype=store_dtype, device=sd)
    if neurons:
        dff = Ls[0].mlp.gate_proj.out_features
        out["over_zero"] = torch.zeros((nb, dff), dtype=torch.long, device=dev)
        out["n"] = 0

    def block_hook(l):
        def h(mod, inp, o):
            x = (o[0] if isinstance(o, tuple) else o).float()
            m = cur["m"]
            mean = torch.einsum("btd,bt->bd", x, m) / cur["cnt"][:, None]
            last = x[cur["ar"], cur["li"]]
            rows = cur["rows_s"]
            out["mean"][rows, l] = mean.to(out["mean"].device, out["mean"].dtype)
            out["last"][rows, l] = last.to(out["last"].device, out["last"].dtype)
        return h

    def gate_hook(l, act):
        def h(mod, inp, o):
            a = act(o) > 0
            out["over_zero"][l] += (a & cur["mb"][..., None]).sum((0, 1))
        return h

    hs = []
    try:
        for l, lay in enumerate(Ls):
            if states:
                hs.append(lay.register_forward_hook(block_hook(l)))
            if neurons:
                hs.append(lay.mlp.gate_proj.register_forward_hook(gate_hook(l, lay.mlp.act_fn)))
        order = sorted(range(N), key=lambda k: -len(ids[k]))
        i = 0
        while i < N:
            if S is not None:
                check_time(S, 2.0, what)
            Lm = len(ids[order[i]])
            ch = order[i:i + max(1, batch_tokens // Lm)]
            i += len(ch)
            x = torch.full((len(ch), Lm), pad_id, dtype=torch.long)
            am = torch.zeros((len(ch), Lm), dtype=torch.long)
            mk = torch.zeros((len(ch), Lm), dtype=torch.float32)
            li = []
            for r, k in enumerate(ch):
                n = len(ids[k])
                x[r, :n] = torch.tensor(ids[k])
                am[r, :n] = 1
                mk[r, :n] = torch.tensor(masks[k], dtype=torch.float32)
                li.append(max(j for j, v in enumerate(masks[k]) if v))
            cur["m"] = mk.to(dev)
            cur["mb"] = cur["m"] > 0
            cur["cnt"] = cur["m"].sum(1)
            cur["ar"] = torch.arange(len(ch), device=dev)
            cur["li"] = torch.tensor(li, device=dev)
            if states:
                cur["rows_s"] = torch.tensor(ch, device=out["mean"].device)
            if neurons:
                out["n"] += int(mk.sum())
            with autocast():
                body(input_ids=x.to(dev), attention_mask=am.to(dev), use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return out


# ----------------------------------------------------------------------------------------------- G1 math
def g1_metrics(U: torch.Tensor, en: int) -> Dict[str, torch.Tensor]:
    """U: (L, n, d) unit vectors of one layer (already centred), parallel rows across languages. Per language:
    S_meaning (mean cos with the parallel EN sentence), S_language (mean cos over the n(n-1) non-parallel ordered pairs
    within the language), retrieval top-1 among the n EN sentences (x2e) and among the n sentences of X (e2x)."""
    L, n, d = U.shape
    E = U[en]
    s_meaning = (U * E[None]).sum(-1).mean(-1)
    s = U.sum(1)
    s_language = ((s * s).sum(-1) - (U * U).sum((-1, -2))) / (n * (n - 1))
    Cm = torch.einsum("lid,jd->lij", U, E)
    ar = torch.arange(n, device=U.device)
    x2e = (Cm.argmax(-1) == ar).float().mean(-1)
    e2x = (Cm.argmax(-2) == ar).float().mean(-1)
    return {"s_meaning": s_meaning, "s_language": s_language, "r_x2e": x2e, "r_e2x": e2x,
            "retrieval": (x2e + e2x) / 2}


def bridge(r: Sequence[float], frac: float = BRIDGE_FRAC) -> Dict:
    """Bridge of X: layers with Retrieval >= frac x its maximum over layers; entry/exit = first/last bridge layer;
    width = number of bridge layers / number of layers."""
    r = np.asarray(r, dtype=float)
    nb = len(r)
    mx = float(np.nanmax(r)) if nb and np.isfinite(r).any() else float("nan")
    if not math.isfinite(mx) or mx <= 0:
        return {"layers": [], "entry": None, "exit": None, "width": 0.0, "peak": None, "max": _r(mx)}
    lay = [l for l in range(nb) if r[l] >= frac * mx]
    return {"layers": lay, "entry": lay[0], "exit": lay[-1], "width": len(lay) / nb, "peak": int(np.nanargmax(r)),
            "max": mx}


def crossover(s_meaning: Sequence[float], s_language: Sequence[float]) -> List[int]:
    return [l for l, (a, b) in enumerate(zip(s_meaning, s_language)) if a > b]


def strat_folds(y: np.ndarray, k: int = FOLDS, seed: int = G_SEED) -> np.ndarray:
    """Fold id per sample, stratified by y (each class permuted with the seed, then dealt round-robin)."""
    y = np.asarray(y)
    rng = np.random.RandomState(seed)
    f = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        idx = idx[rng.permutation(len(idx))]
        f[idx] = np.arange(len(idx)) % k
    return f


def control_labels(types: np.ndarray, n_cls: int, seed: int = G_SEED) -> np.ndarray:
    """Hewitt and Liang (EMNLP 2019) control task: every type gets one class drawn uniformly (the empirical class
    distribution of the language-ID task is uniform: n sentences per language)."""
    types = np.asarray(types)
    lab = np.random.RandomState(seed + 1).randint(0, n_cls, size=int(types.max()) + 1)
    return lab[types]


def logreg_fit(Xtr: torch.Tensor, ytr: torch.Tensor, n_cls: int, C_: float = PROBE_C,
               max_iter: int = PROBE_ITERS) -> Tuple[torch.Tensor, torch.Tensor]:
    """Multinomial logistic regression, sklearn's objective: sum CE + ||W||^2 / (2C) (no penalty on the bias),
    minimised with L-BFGS (strong Wolfe) in fp32; returns W (d, K), b (K)."""
    n, d = Xtr.shape
    W = torch.zeros((d, n_cls), dtype=torch.float32, device=Xtr.device, requires_grad=True)
    b = torch.zeros(n_cls, dtype=torch.float32, device=Xtr.device, requires_grad=True)
    lam = 1.0 / (C_ * n)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=max_iter, tolerance_grad=1e-6, tolerance_change=1e-10,
                            history_size=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(Xtr @ W + b, ytr) + 0.5 * lam * (W * W).sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return W.detach(), b.detach()


def probe_cv(X: torch.Tensor, y: np.ndarray, folds: np.ndarray, n_cls: int) -> float:
    """Mean held-out accuracy over the folds (features standardised on the training part)."""
    X = X.float()
    yt = torch.as_tensor(np.asarray(y), dtype=torch.long, device=X.device)
    accs = []
    for k in range(int(folds.max()) + 1):
        te = torch.as_tensor(folds == k, device=X.device)
        tr = ~te
        mu = X[tr].mean(0)
        sd = X[tr].std(0, unbiased=False).clamp_min(1e-6)
        W, b = logreg_fit((X[tr] - mu) / sd, yt[tr], n_cls)
        pred = (((X[te] - mu) / sd) @ W + b).argmax(1)
        accs.append(float((pred == yt[te]).float().mean()))
    return float(np.mean(accs))


# ----------------------------------------------------------------------------------------------- G2 / G4 math
def linear_cka(X, Y) -> float:
    """Linear CKA (Kornblith et al. 2019, feature-space form): ||Y'X||_F^2 / (||X'X||_F ||Y'Y||_F) on column-centred
    X (n, p) and Y (n, q) with parallel rows."""
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = np.linalg.norm(Y.T @ X) ** 2
    den = np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)
    return float(hsic / den) if den > 0 else float("nan")


def cka_matrix(Xs: torch.Tensor) -> torch.Tensor:
    """Pairwise linear CKA between the (n, d) matrices Xs[a] (L, n, d), with parallel rows, via centred Gram
    matrices: CKA = <K_a, K_b>_F / (||K_a|| ||K_b||), K = Xc Xc'. Returns (L, L) float64."""
    Xc = Xs.double() - Xs.double().mean(1, keepdim=True)
    G = Xc @ Xc.transpose(1, 2)
    g = F.normalize(G.reshape(G.shape[0], -1), dim=-1)
    return g @ g.T


def centroid_distance(Cn: torch.Tensor) -> torch.Tensor:
    """1 - cosine between rows (centroids of globally centred states)."""
    U = F.normalize(Cn.double(), dim=-1)
    return 1 - U @ U.T


@torch.no_grad()
def lda_fit(X: torch.Tensor, y: torch.Tensor, n_cls: int, en: Optional[int] = None, ridge: float = LDA_RIDGE) -> Dict:
    """Fisher LDA on (n, d) states with labels y in [0, n_cls). Returns the between / total variance share (tr S_B /
    tr S_T), the discriminant directions (k = min(n_cls - 1, d) unit rows, by decreasing eigenvalue of
    S_W^-1 S_B), their eigenvalues, and with en: the EN-vs-X directions S_W^-1 (mu_X - mu_EN) (unit rows; EN's row 0).
    S_W gets a ridge of ridge * tr(S_W) / d. Computed in float64."""
    X = X.double()
    y = y.to(X.device).long()
    n, d = X.shape
    mu = X.mean(0)
    cnt = torch.bincount(y, minlength=n_cls).double()
    M = torch.zeros((n_cls, d), dtype=torch.float64, device=X.device).index_add_(0, y, X) / cnt.clamp_min(1)[:, None]
    Xw = X - M[y]
    Sw = Xw.T @ Xw
    st = float(((X - mu) ** 2).sum())
    sb = float((cnt[:, None] * (M - mu) ** 2).sum())
    tr = float(torch.trace(Sw))
    Swr = Sw + (ridge * tr / d if tr > 0 else ridge) * torch.eye(d, dtype=torch.float64, device=X.device)
    Lc = torch.linalg.cholesky(Swr)
    B = (M - mu) * cnt.sqrt()[:, None]                                   # S_B = B' B
    A = torch.linalg.solve_triangular(Lc, B.T, upper=False)             # L^-1 B'  (d, K)
    U, s, _ = torch.linalg.svd(A, full_matrices=False)
    k = min(n_cls - 1, d, U.shape[1])
    W = torch.linalg.solve_triangular(Lc.T, U[:, :k], upper=True)      # w = L^-T u
    out = {"share": sb / st if st > 0 else float("nan"), "dirs": F.normalize(W.T, dim=-1).float(),
           "eig": (s[:k] ** 2).float()}
    if en is not None:
        Wv = torch.cholesky_solve((M - M[en]).T.contiguous(), Lc)        # (d, K)
        ev = F.normalize(Wv.T, dim=-1)
        ev[en] = 0
        out["en_vs"] = ev.float()
    return out


def variance_share(X: torch.Tensor, y: torch.Tensor, n_cls: int) -> float:
    X = X.double()
    y = y.to(X.device).long()
    mu = X.mean(0)
    cnt = torch.bincount(y, minlength=n_cls).double()
    M = torch.zeros((n_cls, X.shape[1]), dtype=torch.float64, device=X.device).index_add_(0, y, X) / \
        cnt.clamp_min(1)[:, None]
    st = float(((X - mu) ** 2).sum())
    return float((cnt[:, None] * (M - mu) ** 2).sum()) / st if st > 0 else float("nan")


# ----------------------------------------------------------------------------------------------- G1 + G2 + G4 runner
def _g124(S, langs: Sequence[str], parts: Sequence[str], n_sent: int = N_SENT, probe_states=("mean", "last"),
          batch_tokens: int = 1 << 15) -> Dict:
    model, tok = S["m"], S["tok"]
    pad = S.get("pad", tok.pad_token_id if tok.pad_token_id is not None else 0)
    langs = list(langs)
    if EN not in langs:
        raise ValueError(f"G1/G2/G4 need {EN} in langs")
    en = langs.index(EN)
    Ln = len(langs)
    sents = {c: _flores(S, c, n_sent) for c in langs}
    n = min(len(v) for v in sents.values())
    if n < n_sent:
        _log(S, f"G: only {n} parallel FLORES dev sentences (wanted {n_sent})")
    texts = [s for c in langs for s in sents[c][:n]]
    ids, masks = special_masks(tok, texts)
    masks = sink_excluded(masks)
    _log(S, f"G capture: {len(texts)} sentences ({Ln} languages x {n}), {sum(len(x) for x in ids)} tokens")
    cap = capture_spans(model, ids, masks, pad, batch_tokens=batch_tokens, S=S, what="G1 capture")
    nb = cap["mean"].shape[1]
    dev = _dev(model)
    y = np.repeat(np.arange(Ln), n)
    yt = torch.as_tensor(y, device=dev)
    folds = strat_folds(y)
    ctrl = control_labels(np.tile(np.arange(n), Ln), Ln)
    states = ("mean", "last")
    variants = ("raw", "neutral")
    keys = ("s_meaning", "s_language", "r_x2e", "r_e2x", "retrieval")
    g1 = {st: {v: {k: np.full((Ln, nb), np.nan) for k in keys} for v in variants} for st in states}
    probe = {st: {"acc": np.full(nb, np.nan), "control": np.full(nb, np.nan)} for st in states}
    dist = {f"{m}_{st}": np.full((nb, Ln, Ln), np.nan) for m in ("cka", "cen") for st in states}
    cents = {st: torch.zeros((Ln, nb, cap["mean"].shape[2]), dtype=torch.float32) for st in states}
    gmean = {st: torch.zeros((nb, cap["mean"].shape[2]), dtype=torch.float32) for st in states}
    share = {st: np.full(nb, np.nan) for st in states}
    lda = {"dirs": [], "eig": [], "en_vs": []}
    do_probe = "G1" in parts
    do_lda = "G4" in parts
    for l in range(nb):
        check_time(S, 2.0, f"G layer {l}")
        for st in states:
            X = cap[st][:, l].to(dev).float()
            gm = X.mean(0)
            gmean[st][l] = gm.cpu()
            Xg = X - gm
            V = Xg.view(Ln, n, -1)
            cen = V.mean(1)
            cents[st][:, l] = (cen + gm).cpu()
            for var in variants:
                Z = V if var == "raw" else V - cen[:, None]
                met = g1_metrics(F.normalize(Z, dim=-1), en)
                for k in keys:
                    g1[st][var][k][:, l] = met[k].double().cpu().numpy()
            dist[f"cka_{st}"][l] = (1 - cka_matrix(V)).cpu().numpy()
            dist[f"cen_{st}"][l] = centroid_distance(cen).cpu().numpy()
            if do_lda and st == "mean":
                r = lda_fit(Xg, yt, Ln, en=en)
                share[st][l] = r["share"]
                lda["dirs"].append(r["dirs"].half().cpu())
                lda["eig"].append(r["eig"].cpu())
                lda["en_vs"].append(r["en_vs"].half().cpu())
            elif do_lda:
                share[st][l] = variance_share(Xg, yt, Ln)
            if do_probe and st in probe_states:
                probe[st]["acc"][l] = probe_cv(Xg, y, folds, Ln)
                probe[st]["control"][l] = probe_cv(Xg, ctrl, folds, Ln)
            del X, Xg, V
    del cap
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gd = _gdir(S)
    files = {}
    # ---------------- G1 summary
    res: Dict = {"langs": langs, "n_sent": n, "nb": nb}
    mean_retr = np.nanmean(np.delete(g1["mean"]["raw"]["retrieval"], en, axis=0), axis=0)
    peak = int(np.nanargmax(mean_retr))
    g1_out = {"bridge_peak_layer": peak, "mean_retrieval": _r(mean_retr)}
    for st in states:
        for var in variants:
            blk = g1[st][var]
            br = {c: bridge(blk["retrieval"][a]) for a, c in enumerate(langs) if a != en}
            co = {c: crossover(blk["s_meaning"][a], blk["s_language"][a]) for a, c in enumerate(langs) if a != en}
            ent = {"bridge": {c: {k: _r(v) for k, v in b.items()} for c, b in br.items()}, "crossover": co}
            if st == "mean" and var == "raw":
                ent["curves"] = {k: {c: _r(blk[k][a]) for a, c in enumerate(langs)} for k in keys}
            g1_out[f"{st}_{var}"] = ent
    if do_probe:
        g1_out["probe"] = {st: {"acc": _r(probe[st]["acc"]), "control": _r(probe[st]["control"]),
                                "selectivity": _r(probe[st]["acc"] - probe[st]["control"])}
                           for st in probe_states}
    res["G1"] = g1_out
    np.savez_compressed(os.path.join(gd, "g1_curves.npz"), langs=np.array(langs),
                        **{f"{st}_{var}_{k}": g1[st][var][k] for st in states for var in variants for k in keys},
                        **{f"probe_{st}_{k}": probe[st][k] for st in states for k in ("acc", "control")})
    files["g1"] = "G/g1_curves.npz"
    # ---------------- G2: distances (+ trees if scipy is there)
    np.savez_compressed(os.path.join(gd, "g2_distances.npz"), langs=np.array(langs), **dist)
    files["g2"] = "G/g2_distances.npz"
    tl = {"d25": depth_layer(nb, TREE_DEPTHS[0]), "peak": peak, "d90": depth_layer(nb, TREE_DEPTHS[1])}
    g2 = {"tree_layers": tl, "trees": {}}
    try:
        for name, l in tl.items():
            for m in ("cka_mean", "cen_mean"):
                g2["trees"][f"{m}@{name}"] = upgma_newick(dist[m][l], langs)
    except ImportError:
        g2["trees"] = "scipy missing: trees are built by scripts/study_geometry_laptop.py"
    res["G2"] = g2
    # ---------------- centroids (for agent E: M6/M9) and G4
    torch.save({"langs": langs, "layers": list(range(nb)), "mean": cents["mean"].half(), "last": cents["last"].half(),
                "gmean": gmean["mean"], "gmean_last": gmean["last"], "n_sent": n},
               os.path.join(gd, "flores_centroids.pt"))
    files["centroids"] = "G/flores_centroids.pt"
    if do_lda:
        torch.save({"langs": langs, "layers": list(range(nb)), "dirs": torch.stack(lda["dirs"]),
                    "eig": torch.stack(lda["eig"]), "en_vs": torch.stack(lda["en_vs"]), "en_vs_langs": langs,
                    "share": share["mean"].tolist(), "ridge": LDA_RIDGE, "state": "mean"},
                   os.path.join(gd, "lda.pt"))
        files["lda"] = "G/lda.pt"
        res["G4"] = {"share_mean": _r(share["mean"]), "share_last": _r(share["last"]), "k": Ln - 1,
                     "file": "G/lda.pt"}
    res["files"] = files
    return res


# ----------------------------------------------------------------------------------------------- trees and Mantel
def upgma_newick(D, labels: Sequence[str]) -> str:
    """Average-linkage (UPGMA) tree of a distance matrix as Newick (node height = merge distance / 2, branch
    length = height difference, so the leaf-to-leaf path length equals the merge distance)."""
    from scipy.cluster.hierarchy import linkage, to_tree
    from scipy.spatial.distance import squareform
    D = np.asarray(D, dtype=float)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0)
    D = np.clip(D, 0, None)
    Z = linkage(squareform(D, checks=False), method="average")
    root = to_tree(Z)

    def rec(node, parent_h):
        h = node.dist / 2
        bl = max(parent_h - h, 0.0)
        if node.is_leaf():
            return f"{labels[node.id]}:{bl:.6f}"
        return f"({rec(node.get_left(), h)},{rec(node.get_right(), h)}):{bl:.6f}"

    return rec(root, root.dist / 2).rsplit(":", 1)[0] + ";"


def _upper(D) -> np.ndarray:
    D = np.asarray(D, dtype=float)
    iu = np.triu_indices(D.shape[-1], 1)
    return D[..., iu[0], iu[1]]


def _z(v: np.ndarray) -> np.ndarray:
    v = v - v.mean(-1, keepdims=True)
    nrm = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(nrm > 0, v / np.where(nrm > 0, nrm, 1), np.nan)


def perm_upper(D, perms: int = PERMS, seed: int = G_SEED) -> np.ndarray:
    """(perms, m) upper triangles of D with rows and columns permuted jointly (one permutation per row)."""
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    rng = np.random.RandomState(seed)
    P = np.stack([rng.permutation(n) for _ in range(perms)])
    iu, ju = np.triu_indices(n, 1)
    return D[P[:, iu], P[:, ju]]


def mantel(A, B, perms: int = PERMS, seed: int = G_SEED) -> Dict:
    """Mantel test (Pearson r of the upper triangles); permutation p-values: one-sided 'greater' and two-sided,
    (1 + #{r_perm >= r}) / (1 + perms)."""
    return mantel_layers(np.asarray(A, dtype=float)[None], B, perms, seed)[0]


def mantel_layers(As, B, perms: int = PERMS, seed: int = G_SEED) -> List[Dict]:
    """Mantel of each As[l] (nL, n, n) against B with the same permutations (B is permuted: equivalent)."""
    a = _z(_upper(As))                                   # (nL, m)
    b = _z(_upper(B))
    if np.isnan(b).any():
        return [{"r": None, "p": None, "p_two": None, "perms": perms} for _ in range(len(a))]
    bp = _z(perm_upper(B, perms, seed))                  # (P, m)
    r = a @ b
    rp = bp @ a.T                                        # (P, nL)
    out = []
    for l in range(len(a)):
        if not np.isfinite(r[l]):
            out.append({"r": None, "p": None, "p_two": None, "perms": perms})
            continue
        p = (1 + np.sum(rp[:, l] >= r[l] - 1e-12)) / (1 + perms)
        p2 = (1 + np.sum(np.abs(rp[:, l]) >= abs(r[l]) - 1e-12)) / (1 + perms)
        out.append({"r": float(r[l]), "p": float(p), "p_two": float(p2), "perms": perms})
    return out


def partial_mantel_layers(As, B, Cc, perms: int = PERMS, seed: int = G_SEED) -> List[Dict]:
    """Partial Mantel r(A, B | C) per layer (Smouse et al. 1986; as vegan::mantel.partial, which permutes A: here B and
    C are permuted jointly, which leaves r(B, C) fixed and is equivalent), one-sided 'greater' p."""
    a = _z(_upper(As))
    b = _z(_upper(B))
    c = _z(_upper(Cc))
    if np.isnan(b).any() or np.isnan(c).any():
        return [{"r": None, "p": None, "perms": perms} for _ in range(len(a))]
    rbc = float(b @ c)
    bp = _z(perm_upper(B, perms, seed))
    cp = _z(perm_upper(Cc, perms, seed))                 # same seed: the same permutations
    den_bc = math.sqrt(max(1 - rbc ** 2, 1e-12))
    out = []
    for l in range(len(a)):
        if np.isnan(a[l]).any():
            out.append({"r": None, "p": None, "perms": perms})
            continue
        rab, rac = float(a[l] @ b), float(a[l] @ c)
        r = (rab - rac * rbc) / (math.sqrt(max(1 - rac ** 2, 1e-12)) * den_bc)
        rabp, racp = bp @ a[l], cp @ a[l]
        rp = (rabp - racp * rbc) / (np.sqrt(np.clip(1 - racp ** 2, 1e-12, None)) * den_bc)
        p = (1 + np.sum(rp >= r - 1e-12)) / (1 + perms)
        out.append({"r": r, "p": float(p), "r_ab": rab, "r_ac": rac, "r_bc": rbc, "perms": perms})
    return out


def pair_percentiles(D, langs: Sequence[str], pairs: Iterable[Sequence[str]]) -> Dict[str, Dict]:
    """For each natural-experiment pair: its distance, its rank among all pairs (1 = closest) and the percentile
    (100 x share of the other pairs that are strictly closer)."""
    D = np.asarray(D, dtype=float)
    v = _upper(D)
    out = {}
    for grp in pairs:
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                a, b = grp[i], grp[j]
                if a not in langs or b not in langs:
                    continue
                d = D[langs.index(a), langs.index(b)]
                less = int(np.sum(v < d - 1e-12))
                out[f"{a}|{b}"] = {"d": float(d), "rank": less + 1, "pct": 100.0 * less / max(len(v) - 1, 1)}
    return out


def rankdata(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) with ties averaged."""
    x = np.asarray(x, dtype=float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3:
        return float("nan")
    a, b = _z(rankdata(x)), _z(rankdata(y))
    return float(a @ b)


# ----------------------------------------------------------------------------------------------- G3 (Wendler et al.)
def _byte_encoder() -> Dict[int, str]:
    """GPT-2 bytes_to_unicode (the byte-level BPE alphabet of Qwen and Llama 3)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class Vocab:
    """String -> vocabulary entry for byte-level BPE ('Ġ' + byte alphabet) and SentencePiece ('▁', <0xXX> bytes);
    the adaptation of their `word in tokenizer.get_vocab() or '▁' + word in ...` checks."""

    def __init__(self, tok):
        self.v = tok.get_vocab()
        first = tok.convert_ids_to_tokens(tok(" the", add_special_tokens=False)["input_ids"][0])
        self.bytelevel = first.startswith("Ġ")
        self.be = _byte_encoder()

    def key(self, s: str) -> str:
        if self.bytelevel:
            return "".join(self.be[b] for b in s.encode("utf-8"))
        return s.replace(" ", "▁")

    def id(self, s: str) -> Optional[int]:
        return self.v.get(self.key(s))

    def first_byte_id(self, s: str) -> Optional[int]:
        b = s.encode("utf-8")[0]
        return self.v.get(self.be[b]) if self.bytelevel else self.v.get("<0x%02X>" % b)

    def single(self, word: str) -> bool:
        return self.id(word) is not None or self.id(" " + word) is not None


def token_set(V: Vocab, word: str, lang: str) -> List[int]:
    """Their process_tokens: every prefix of the word, with and without the leading space, that is a vocabulary
    entry; for zh, ru (and hi) also the token of the word's first UTF-8 byte."""
    out = set()
    for i in range(1, len(word) + 1):
        for s in (" " + word[:i], word[:i]):
            t = V.id(s)
            if t is not None:
                out.add(t)
    if lang in G3_PREFIX_LANGS:
        t = V.first_byte_id(word)
        if t is not None:
            out.add(t)
    return sorted(out)


def _sha(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def fetch_wendler(dst: str, langs: Sequence[str] = WENDLER_LANGS, timeout: float = 30.0) -> Dict[str, str]:
    """Download data/langs/{lang}/clean.csv of Wendler et al.'s repo at the pinned commit into dst/{lang}_clean.csv.
    Returns {lang: sha256}; a failed language is left out."""
    os.makedirs(dst, exist_ok=True)
    got = {}
    for l in langs:
        p = os.path.join(dst, f"{l}_clean.csv")
        if not os.path.exists(p):
            url = f"https://raw.githubusercontent.com/{WENDLER_REPO}/{WENDLER_COMMIT}/data/langs/{l}/clean.csv"
            try:
                with urllib.request.urlopen(url, timeout=timeout) as r:
                    data = r.read()
                with open(p, "wb") as f:
                    f.write(data)
            except Exception:
                continue
        got[l] = _sha(p)
    return got


def load_g3_words(S=None, dirs: Sequence[str] = (), dumas_csv: str = DUMAS_CSV) -> Dict:
    """{"rows": {lang: [{"en", "w", "masked"?}]}, "source": {lang: ...}}. Wendler et al.'s clean.csv (local copies in
    dirs, data_study/ext/wendler, S["out"]/G/wendler, else fetched at the pinned commit); Hindi and any language
    whose file is unreachable from Dumas et al.'s csv (data_ctw; first listed translation; translation task only)."""
    cands = [d for d in dirs if d] + [os.path.join("data_study", "ext", "wendler")]
    cache = os.path.join(_gdir(S), "wendler") if S is not None else None
    rows, source = {}, {}
    for l in WENDLER_LANGS:
        path = None
        for d in cands + ([cache] if cache else []):
            p = os.path.join(d, f"{l}_clean.csv")
            if os.path.exists(p):
                path = p
                break
        if path is None and cache:
            if fetch_wendler(cache, [l]).get(l):
                path = os.path.join(cache, f"{l}_clean.csv")
        if path is None:
            continue
        with open(path, encoding="utf-8") as f:
            rows[l] = [{"en": r["word_original"], "w": r["word_translation"],
                        "masked": r.get("blank_prompt_translation_masked")} for r in csv.DictReader(f)]
        source[l] = {"file": f"{WENDLER_REPO}@{WENDLER_COMMIT}:data/langs/{l}/clean.csv", "sha256": _sha(path),
                     "n": len(rows[l])}
    need = {"hi", "tr"} | {l for l in WENDLER_LANGS if l not in rows}
    if os.path.exists(dumas_csv):
        from xl.ctw import load_dumas
        drows = load_dumas(dumas_csv)
        for l in sorted(need):
            if drows and l in drows[0]:
                rows[l] = [{"en": r["en"], "w": r[l], "masked": None} for r in drows if r.get("en") and r.get(l)]
                source[l] = {"file": f"{dumas_csv} (Dumas et al., first listed translation)", "sha256": _sha(dumas_csv),
                             "n": len(rows[l])}
    return {"rows": rows, "source": source}


def g3_translation_items(rows: Dict[str, List[dict]], a: str, b: str, V: Vocab) -> Tuple[List[dict], Dict]:
    """Translation.ipynb with single_token_only=True: keep target words that are one token, merge with the input
    language on the English word, drop rows whose English word is contained in the target word, 4 random examples
    (np RandomState(42), drawn for every row as their generator does) + the query cut after the opening quote."""
    st = {"n_target": len(rows[b]), "single": 0, "merged": 0, "contains_en": 0, "empty": 0, "en_overlap": 0,
          "zh_missing": 0, "zh_overlap": 0}
    tb = [r for r in rows[b] if V.single(r["w"])]
    st["single"] = len(tb)
    by_en: Dict[str, List[dict]] = {}
    for r in rows[a]:
        by_en.setdefault(r["en"], []).append(r)
    df = [{"en": r["en"], b: r["w"], a: ra["w"]} for r in tb for ra in by_en.get(r["en"], [])]
    st["merged"] = len(df)
    keep = [r for r in df if r["en"].lower() not in r[b].lower()]
    st["contains_en"] = len(df) - len(keep)
    zh_of = {r["en"]: r["w"] for r in rows.get("zh", [])}
    rs = np.random.RandomState(G3_SEED)
    items = []
    n = len(keep)
    for ind in range(n):
        if n < G3_K:
            break
        temp = [j for j in range(n) if j != ind]
        shots = [keep[temp[j]] for j in rs.choice(n - 1, G3_K - 1, replace=False)]
        q = keep[ind]
        p = "".join(f'{G3_NAME[a]}: "{r[a]}" - {G3_NAME[b]}: "{r[b]}"\n' for r in shots)
        p += f'{G3_NAME[a]}: "{q[a]}" - {G3_NAME[b]}: "'
        out = token_set(V, q[b], b)
        lat = token_set(V, q["en"], "en")
        if not out or not lat:
            st["empty"] += 1
            continue
        if b != "en" and set(out) & set(lat):
            st["en_overlap"] += 1
            continue
        if b == "zh":
            zh = out
        else:
            zw = zh_of.get(q["en"])
            if zw is None:
                st["zh_missing"] += 1
                continue
            zh = token_set(V, zw, "zh")
            if set(zh) & set(out):
                st["zh_overlap"] += 1
                continue
        items.append({"prompt": p, "en_word": q["en"], "in": q[a], "out_word": q[b], "ids_en": lat, "ids_zh": zh,
                      "ids_out": out})
    st["items"] = len(items)
    return items, st


def g3_cloze_items(rows: Dict[str, List[dict]], b: str, V: Vocab) -> Tuple[List[dict], Dict]:
    """Cloze.ipynb: two other masked examples (np.random.choice of 2 without replacement, seed 42) and the query's
    masked sentence cut at the colon (fullwidth for zh), + ': "'. Target words filtered to single tokens (§5)."""
    src = [r for r in rows.get(b, []) if r.get("masked")]
    st = {"n_target": len(src), "single": 0, "empty": 0, "en_overlap": 0, "zh_missing": 0, "zh_overlap": 0}
    tb = [r for r in src if V.single(r["w"])]
    st["single"] = len(tb)
    zh_of = {r["en"]: r["w"] for r in rows.get("zh", [])}
    rs = np.random.RandomState(G3_SEED)
    items = []
    n = len(tb)
    for idx, row in enumerate(tb):
        if n < G3_SKIP + 1:
            break
        cand = np.array([i for i in range(n) if i != idx])
        ex = rs.choice(cand, G3_SKIP, replace=False)
        tpl = "".join(f"{tb[int(e)]['masked']}\n" for e in ex)
        sep = "：" if b == "zh" else ":"
        p = tpl + row["masked"].split(sep)[0] + ': "'
        out = token_set(V, row["w"], b)
        lat = token_set(V, row["en"], "en")
        if not out or not lat:
            st["empty"] += 1
            continue
        if b != "en" and set(out) & set(lat):
            st["en_overlap"] += 1
            continue
        if b == "zh":
            zh = out
        else:
            zw = zh_of.get(row["en"])
            if zw is None:
                st["zh_missing"] += 1
                continue
            zh = token_set(V, zw, "zh")
            if set(zh) & set(out):
                st["zh_overlap"] += 1
                continue
        items.append({"prompt": p, "en_word": row["en"], "out_word": row["w"], "ids_en": lat, "ids_zh": zh,
                      "ids_out": out})
    st["items"] = len(items)
    return items, st


@torch.no_grad()
def logit_lens_set_probs(model, tok, prompts: Sequence[str], sets: Sequence[Sequence[List[int]]], pad_id: int,
                         S=None) -> np.ndarray:
    """(N, nb, n_sets): per prompt and block, the logit-lens probability (final norm, FP32 unembedding, soft-cap if
    the model has one, softmax over the vocabulary) at the last position, summed over each token set."""
    from xl.ctw import capture
    ids = [tok(p)["input_ids"] for p in prompts]
    nb = len(layers(model))
    dev = _dev(model)
    body, head = body_head(model)
    W, bias = _head_fp32(head)
    capv = getattr(model.config, "final_logit_softcapping", None)
    out = np.zeros((len(prompts), nb, len(sets[0]) if len(sets) else 0))
    step = 256
    for s0 in range(0, len(ids), step):
        check_time(S or {}, 2.0, "G3 logit lens")
        st = capture(model, ids[s0:s0 + step], pad_id, [[-1]] * len(ids[s0:s0 + step]), list(range(nb)),
                     out_device=dev)[:, :, 0]                                    # (b, nb, d) fp32
        for i in range(st.shape[0]):
            h = body.norm(st[i])
            logits = F.linear(h.float(), W, bias)
            if capv:
                logits = capv * torch.tanh(logits / capv)
            pr = logits.softmax(-1)
            for j, ts in enumerate(sets[s0 + i]):
                out[s0 + i, :, j] = pr[:, torch.as_tensor(ts, device=pr.device)].sum(-1).double().cpu().numpy()
        del st
    return out


def g3(S, dirs: Sequence[str] = ()) -> Dict:
    """Inner language (§5 G3): per task and block, the logit-lens probability of the EN, ZH and output-language
    versions of the answer. Tasks: translation fr->de, ru->hi, de->ru, tr->fr, fr->zh, de->zh, ru->zh; cloze de, fr,
    ru, zh. 'mid' = mean over the middle third of blocks; H12 uses mid ZH on the tasks without EN or ZH."""
    model, tok = S["m"], S["tok"]
    pad = S.get("pad", tok.pad_token_id if tok.pad_token_id is not None else 0)
    words = load_g3_words(S, list(dirs) + [S.get("g3_dir") or ""])
    rows = words["rows"]
    V = Vocab(tok)
    nb = len(layers(model))
    mid = mid_third(nb)
    tasks, items_all = {}, {}
    for a, b in G3_TRANSLATION:
        name = f"tr:{a}-{b}"
        miss = [l for l in (a, b, "zh") if l not in rows]
        if miss:
            tasks[name] = {"not_run": f"no word list for {miss} (Wendler et al. and Dumas et al. lack them)"}
            continue
        it, st = g3_translation_items(rows, a, b, V)
        tasks[name] = {"filter": st}
        items_all[name] = it
    for b in G3_CLOZE:
        name = f"cloze:{b}"
        if not any(r.get("masked") for r in rows.get(b, [])):
            tasks[name] = {"not_run": f"no cloze prompts for {b} (Wendler et al.'s clean.csv unreachable)"}
            continue
        it, st = g3_cloze_items(rows, b, V)
        tasks[name] = {"filter": st}
        items_all[name] = it
    arrays = {}
    for name, it in items_all.items():
        if not it:
            tasks[name]["not_run"] = "no item survives the token filters"
            continue
        check_time(S, 2.0, f"G3 {name}")
        P = logit_lens_set_probs(model, tok, [x["prompt"] for x in it],
                                 [(x["ids_en"], x["ids_zh"], x["ids_out"]) for x in it], pad, S)
        arrays[name.replace(":", "_")] = P.astype(np.float32)
        task_langs = {name[6:]} if name.startswith("cloze:") else set(name[3:].split("-"))
        no_enzh = not ({"en", "zh"} & task_langs)
        tasks[name].update({
            "n": len(it), "no_en_zh": bool(no_enzh),
            "curve": {k: _r(P[:, :, j].mean(0)) for j, k in enumerate(("en", "zh", "out"))},
            "mid": {k: _r(P[:, mid, j].mean()) for j, k in enumerate(("en", "zh", "out"))},
            "mid_items": {k: _r(P[:, mid, j].mean(1)) for j, k in enumerate(("en", "zh", "out"))},
            "words": [x["en_word"] for x in it]})
    gd = _gdir(S)
    np.savez_compressed(os.path.join(gd, "g3_probs.npz"), **arrays)
    h12_tasks = [k for k, v in tasks.items() if v.get("no_en_zh") and "mid" in v]
    return {"tasks": tasks, "mid_layers": mid, "source": words["source"], "file": "G/g3_probs.npz",
            "h12_model_stat": _r(np.mean([tasks[k]["mid"]["zh"] for k in h12_tasks])) if h12_tasks else None,
            "h12_tasks": h12_tasks}


# ----------------------------------------------------------------------------------------------- G5 answer words
def _cont(label: str, lang: str) -> str:
    return label if lang in LG.NO_SPACE else " " + label


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).strip().casefold()


def _pools() -> List[Tuple[str, str]]:
    """[(relation, pool)] in LG.POOL_OF order (one pool per relation)."""
    return list(LG.POOL_OF.items())


def g5_prompt(shots: Sequence[Tuple[str, str]], o: str, Y: str) -> str:
    """Dumas et al.'s prompts_from_df(input_lang='en', target_lang=Y) format (= xl.ctw.concept_prompt)."""
    names = {**DUMAS_NAME, **EXTRA_NAME}
    src, tgt = names["en"] + ": ", names[Y] + ": "
    return "".join(f'{src}"{e}" - {tgt}"{t}"\n' for e, t in shots) + f'{src}"{o}" - {tgt}"'


@torch.no_grad()
def greedy_texts(model, tok, prompts: Sequence[str], pad_id: int, max_new: int = G5_MAX_NEW, batch: int = 64,
                 S=None) -> List[str]:
    """Greedy continuations (left-padded batches, KV cache), decoded without special tokens."""
    dev = _dev(model)
    ids = [tok(p)["input_ids"] for p in prompts]
    out = [""] * len(ids)
    order = sorted(range(len(ids)), key=lambda k: -len(ids[k]))
    for s0 in range(0, len(order), batch):
        check_time(S or {}, 2.0, "G5 translation")
        ch = order[s0:s0 + batch]
        Lm = max(len(ids[k]) for k in ch)
        x = torch.full((len(ch), Lm), pad_id, dtype=torch.long)
        am = torch.zeros((len(ch), Lm), dtype=torch.long)
        for r, k in enumerate(ch):
            x[r, Lm - len(ids[k]):] = torch.tensor(ids[k])
            am[r, Lm - len(ids[k]):] = 1
        with autocast():
            g = model.generate(input_ids=x.to(dev), attention_mask=am.to(dev), max_new_tokens=max_new,
                               do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=pad_id)
        for r, k in enumerate(ch):
            out[k] = tok.decode(g[r, Lm:], skip_special_tokens=True)
    return out


def g5(S, langs: Sequence[str] = tuple(LG.TEST), main: Sequence[str] = ("en",) + tuple(LG.MAIN),
       relations: Optional[Sequence[str]] = None, batch_tokens: int = 1 << 15) -> Dict:
    """G5 (a)-(e) for every pool value x every test language."""
    model, tok, A = S["m"], S["tok"], S["A"]
    pad = S.get("pad", tok.pad_token_id if tok.pad_token_id is not None else 0)
    rels = [(r, p) for r, p in _pools() if relations is None or r in relations]
    langs = list(langs)
    rd_langs = list(dict.fromkeys(["en"] + langs + list(main)))
    nb = len(layers(model))
    # ---------- (a), (b), (c) prompts
    items = []
    for rel, pool in rels:
        for v in A.pool_labels(pool):
            en_lab = A.canonical(pool, v, "en")
            en_list = tok(_cont(en_lab, "en"), add_special_tokens=False)["input_ids"]
            en_ids = set(en_list)
            for l in langs:
                if not A.has_label(pool, v, l):
                    continue
                lab = A.canonical(pool, v, l)
                ids = tok(_cont(lab, l), add_special_tokens=False)["input_ids"]
                items.append({"relation": rel, "pool": pool, "value": v, "lang": l, "label": lab, "n_tok": len(ids),
                              "n_tok_en": len(en_list), "jaccard": len(set(ids) & en_ids) / len(set(ids) | en_ids)})
    # ---------- (c) base translatability
    shots_src = {l: [(A.canonical(p, v, "en"), A.canonical(p, v, l)) for r, p in _pools() if p != "years"
                     for v in A.pool_labels(p) if A.has_label(p, v, l)] for l in langs}
    prompts = []
    for it in items:
        en_lab = A.canonical(it["pool"], it["value"], "en")
        pool_rows = [s for s in shots_src[it["lang"]] if s[0] != en_lab]
        rng = random.Random(f"{G_SEED}:{it['pool']}:{it['value']}:{it['lang']}")
        shots = rng.sample(pool_rows, min(G5_SHOTS, len(pool_rows)))
        prompts.append(g5_prompt(shots, en_lab, it["lang"]))
    check_time(S, 2.0, "G5c")
    gen = greedy_texts(model, tok, prompts, pad, S=S) if prompts else []
    for it, g in zip(items, gen):
        pred = g.split('"')[0].strip()
        ok = {_norm(a) for a in A.aliases(it["pool"], it["value"], it["lang"])}
        if it["pool"] == "years" and it["lang"] in LG.NATIVE_DIGITS:
            nd = LG.NATIVE_DIGITS[it["lang"]]
            ok.add(_norm("".join(nd[int(c)] if c.isdigit() else c for c in it["value"])))
        it["pred"] = pred
        it["translatable"] = _norm(pred) in ok
    # ---------- (d), (e) carrier readings "Word: {label}"
    reads, texts, spans = [], [], []
    for rel, pool in rels:
        for v in A.pool_labels(pool):
            for l in rd_langs:
                if not A.has_label(pool, v, l):
                    continue
                lab = A.canonical(pool, v, l)
                reads.append((rel, pool, v, l))
                texts.append(f"Word: {lab}")
                spans.append(len("Word: "))
    enc = tok(texts, add_special_tokens=True, return_offsets_mapping=True, return_special_tokens_mask=True)
    ids = [list(x) for x in enc["input_ids"]]
    masks = []
    for off, sm, s0 in zip(enc["offset_mapping"], enc["special_tokens_mask"], spans):
        m = [int(not sp and e > s0) for (b, e), sp in zip(off, sm)]
        masks.append(m)
    check_time(S, 2.0, "G5d")
    cap = capture_spans(model, ids, masks, pad, batch_tokens=batch_tokens, S=S, what="G5 carrier")
    idx = {r: k for k, r in enumerate(reads)}
    dev = _dev(model)
    ranks = {st: np.full((len(items), nb), np.nan) for st in ("last", "mean")}
    cents = {}
    groups = []                     # (item rows, reading rows of the queries, EN reading rows of the pool, gold cols)
    for rel, pool in rels:
        vals = A.pool_labels(pool)
        ke = [idx.get((rel, pool, v, "en")) for v in vals]
        if None in ke:
            continue
        for l in langs:
            ks = [k for k, it in enumerate(items) if it["relation"] == rel and it["lang"] == l]
            if ks:
                groups.append((ks, [idx[(rel, pool, items[k]["value"], l)] for k in ks], ke,
                               [vals.index(items[k]["value"]) for k in ks]))
    for st in ("last", "mean"):
        for l in range(nb):
            X = cap[st][:, l].to(dev).float()
            Xc = F.normalize(X - X.mean(0), dim=-1)
            for ks, qi, ke, gold in groups:
                sims = Xc[qi] @ Xc[ke].T                                          # (n_q, n_values)
                g = sims[torch.arange(len(qi), device=sims.device), torch.as_tensor(gold, device=sims.device)]
                ranks[st][ks, l] = (1 + (sims > g[:, None]).sum(1)).cpu().numpy()
    # (e) centroids from "last" states: mean over EN + main languages
    for rel, pool in rels:
        vals = A.pool_labels(pool)
        Cm = torch.zeros((nb, len(vals), cap["last"].shape[2]), dtype=torch.float32)
        nl = []
        for j, v in enumerate(vals):
            ks = [idx[(rel, pool, v, l)] for l in main if (rel, pool, v, l) in idx]
            nl.append(len(ks))
            if ks:
                Cm[:, j] = cap["last"][ks].float().mean(0).cpu()
        cents[rel] = {"values": vals, "C": Cm.half(), "mu": Cm.mean(1), "n_langs": nl, "langs": list(main)}
    del cap
    gd = _gdir(S)
    torch.save({"layers": list(range(nb)), "relations": cents, "state": "last token of the label in 'Word: {label}'"},
               os.path.join(gd, "centroids_g5e.pt"))
    np.savez_compressed(os.path.join(gd, "g5_ranks.npz"), rank_last=ranks["last"], rank_mean=ranks["mean"])
    _json_dump(os.path.join(gd, "g5_items.json"), items)
    summ = {}
    for l in langs:
        ks = [k for k, it in enumerate(items) if it["lang"] == l]
        if not ks:
            continue
        summ[l] = {"n": len(ks), "n_tok": _r(np.mean([items[k]["n_tok"] for k in ks])),
                   "jaccard": _r(np.mean([items[k]["jaccard"] for k in ks])),
                   "translatable": _r(np.mean([items[k]["translatable"] for k in ks])),
                   "top1_last": _r(np.nanmean(ranks["last"][ks] == 1, axis=0)),
                   "mean_rank_last": _r(np.nanmean(ranks["last"][ks], axis=0)),
                   "top1_mean": _r(np.nanmean(ranks["mean"][ks] == 1, axis=0)),
                   "by_relation": {rel: {"translatable": _r(np.mean([items[k]["translatable"] for k in ks
                                                                     if items[k]["relation"] == rel])),
                                         "n_tok": _r(np.mean([items[k]["n_tok"] for k in ks
                                                              if items[k]["relation"] == rel]))}
                                   for rel, _ in rels if any(items[k]["relation"] == rel for k in ks)}}
    slim = [{k: it[k] for k in ("relation", "value", "lang", "label", "n_tok", "n_tok_en", "jaccard", "pred",
                                "translatable")} for it in items]
    return {"by_lang": summ, "items": slim, "centroid_langs": list(main),
            "files": {"centroids": "G/centroids_g5e.pt", "ranks": "G/g5_ranks.npz", "items": "G/g5_items.json"}}


# ----------------------------------------------------------------------------------------------- LAPE (M7 sets)
def lape_identify(over_zero: torch.Tensor, n: torch.Tensor, langs: Sequence[str], top_rate: float = 0.01,
                  filter_rate: float = 0.95, activation_bar_ratio: float = 0.95) -> Dict:
    """Tang et al.'s identify.py activation(): over_zero (nb, d_ff, L) counts, n (L,) tokens. Activation probability
    p = count / n; LAPE = entropy of p normalised over languages; neurons with no language above the filter_rate
    quantile of all p are dismissed; the top_rate share of all neurons with the lowest entropy is kept, and each is
    assigned to every language whose p exceeds the activation_bar_ratio quantile. Returns {lang: {layer: [idx]}}."""
    over_zero = over_zero.double()
    n = torch.as_tensor(n, dtype=torch.float64)
    nb, dff, L = over_zero.shape
    probs = over_zero / n
    normed = probs / probs.sum(-1, keepdim=True)
    normed[torch.isnan(normed)] = 0
    logp = torch.where(normed > 0, normed.log(), torch.zeros_like(normed))
    ent = -(normed * logp).sum(-1)
    if torch.isnan(ent).any():
        raise ValueError("LAPE: NaN entropy")
    flat = probs.flatten()
    top_prob_value = flat.kthvalue(max(1, round(len(flat) * filter_rate))).values.item()
    top_pos = (probs > top_prob_value).sum(-1)
    ent[top_pos == 0] = float("inf")
    fe = ent.flatten()
    k = round(len(fe) * top_rate)
    _, index = fe.topk(k, largest=False)
    rows, cols = index // dff, index % dff
    sel = probs[rows, cols].T                                   # (L, k)
    bar = flat.kthvalue(max(1, round(len(flat) * activation_bar_ratio))).values.item()
    sets = {}
    for li, lang in enumerate(langs):
        hit = torch.where(sel[li] > bar)[0]
        pairs = sorted(zip(rows[hit].tolist(), cols[hit].tolist()))
        d: Dict[int, List[int]] = {}
        for l, h in pairs:
            d.setdefault(int(l), []).append(int(h))
        sets[lang] = d
    return {"sets": sets, "top_prob_value": top_prob_value, "activation_bar": bar, "n_selected": int(k),
            "n_finite": int(torch.isfinite(ent).sum())}


@torch.no_grad()
def lape_sets(S, langs: Sequence[str] = LAPE_LANGS, n_sent: Optional[int] = None,
              batch_tokens: int = 1 << 14) -> Dict:
    """LAPE language-specific neuron sets (Tang et al., ACL 2024) from FLORES dev (all sentences unless n_sent) in
    langs (study codes). Saves S["out"]/G/lape_sets.json ({"sets": {lang: {layer: [idx]}}, ...}, readable by
    xl.study.mech.load_lape) and G/lape_probs.npz (activation probabilities, fp16)."""
    model, tok = S["m"], S["tok"]
    pad = S.get("pad", tok.pad_token_id if tok.pad_token_id is not None else 0)
    langs = list(langs)
    counts, ns = [], []
    for l in langs:
        check_time(S, 2.0, f"LAPE {l}")
        code = LG.NLLB.get(l, l)
        sents = _flores(S, code, n_sent)
        ids, masks = special_masks(tok, sents)
        r = capture_spans(model, ids, masks, pad, states=False, neurons=True, batch_tokens=batch_tokens, S=S,
                          what=f"LAPE {l}")
        counts.append(r["over_zero"].cpu())
        ns.append(r["n"])
        _log(S, f"LAPE {l}: {len(sents)} sentences, {r['n']} tokens")
    oz = torch.stack(counts, -1)
    res = lape_identify(oz, torch.tensor(ns), langs, **LAPE_RULE)
    nb, dff = oz.shape[0], oz.shape[1]
    sets = res["sets"]
    hist = {l: [len(sets[l].get(k, [])) for k in range(nb)] for l in langs}
    flat = {l: {(k, i) for k, ids in sets[l].items() for i in ids} for l in langs}
    overlap = {"count": [[len(flat[a] & flat[b]) for b in langs] for a in langs],
               "jaccard": [[_r(len(flat[a] & flat[b]) / max(len(flat[a] | flat[b]), 1)) for b in langs] for a in langs]}
    out = {"model": S.get("key"), "langs": langs, "nb": nb, "d_ff": dff, "rule": dict(LAPE_RULE),
           "source": "Tang et al. ACL 2024, github.com/RUCAIBox/Language-Specific-Neurons identify.py",
           "corpus": f"FLORES dev ({'all' if n_sent is None else n_sent} sentences per language), special tokens "
                     "excluded, activation act_fn(gate_proj(x)) > 0",
           "n_tokens": dict(zip(langs, ns)), "top_prob_value": res["top_prob_value"],
           "activation_bar": res["activation_bar"], "n_selected": res["n_selected"],
           "size": {l: len(flat[l]) for l in langs}, "hist": hist, "overlap": overlap,
           "sets": {l: {str(k): v for k, v in sorted(sets[l].items())} for l in langs}}
    gd = _gdir(S)
    _json_dump(os.path.join(gd, "lape_sets.json"), out)
    np.savez_compressed(os.path.join(gd, "lape_probs.npz"), probs=(oz.double() / torch.tensor(ns, dtype=torch.float64))
                        .numpy().astype(np.float16), langs=np.array(langs), n=np.array(ns))
    return {k: v for k, v in out.items() if k != "sets"} | {"file": "G/lape_sets.json"}


# ----------------------------------------------------------------------------------------------- entry point
def run_G(S, parts: Sequence[str] = ("G1", "G2", "G3", "G4", "G5"), langs: Sequence[str] = tuple(LG.MAP35),
          n_sent: int = N_SENT, g5_langs: Sequence[str] = tuple(LG.TEST), g5_relations: Optional[Sequence[str]] = None,
          g3_dirs: Sequence[str] = ()) -> Dict:
    """Part G on the session's model. parts: any of G1..G5 (G1, G2 and G4 share one FLORES capture). Saves
    S["out"]/G/summary.json (= the returned dict) and the arrays listed under "files". On TimeUp the finished parts are
    saved, the rest is marked 'not run: time', and TimeUp is raised again."""
    import time
    parts = list(parts)
    res: Dict = {"model": S.get("key"), "mid": S.get("mid"), "parts": parts, "deviations": DEVIATIONS, "timing": {}}
    gd = _gdir(S)
    todo = []
    if {"G1", "G2", "G4"} & set(parts):
        todo.append(("G124", lambda: _g124(S, langs, parts, n_sent=n_sent)))
    if "G3" in parts:
        todo.append(("G3", lambda: g3(S, g3_dirs)))
    if "G5" in parts:
        todo.append(("G5", lambda: g5(S, g5_langs, relations=g5_relations)))
    err = None
    for name, fn in todo:
        if err is not None:
            res[name] = {"not_run": "time"}
            continue
        t0 = time.time()
        try:
            r = fn()
        except TimeUp as e:
            err = e
            res[name] = {"not_run": "time"}
            continue
        res["timing"][name] = round(time.time() - t0, 1)
        if name == "G124":
            res["files"] = r.pop("files")
            for k in ("G1", "G2", "G4"):
                if k in r and k in parts:
                    res[k] = r.pop(k)
            res["flores"] = {k: r[k] for k in ("langs", "n_sent", "nb")}
        else:
            res[name] = r
        _log(S, f"G: {name} done in {res['timing'][name]} s")
    _json_dump(os.path.join(gd, "summary.json"), res)
    if err is not None:
        raise err
    return res


# ----------------------------------------------------------------------------------------------- post-hoc (laptop)
def load_g(gdir: str) -> Dict:
    """A model's saved Part G outputs: summary.json, g2_distances.npz, g3_probs.npz (when present)."""
    out = {}
    with open(os.path.join(gdir, "summary.json"), encoding="utf-8") as f:
        out["summary"] = json.load(f)
    p = os.path.join(gdir, "g2_distances.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=False)
        out["dist"] = {k: z[k] for k in z.files}
    return out


def l2v_refs(l2v: Dict, langs: Sequence[str]) -> Dict[str, np.ndarray]:
    """lang2vec references reordered to langs: genetic, syntactic, phonological, geographic, script (= 1 - same
    script indicator)."""
    order = [l2v["langs"].index(c) for c in langs]
    ix = np.ix_(order, order)
    refs = {k: np.asarray(l2v["distances"][k], dtype=float)[ix] for k in ("genetic", "syntactic", "phonological",
                                                                         "geographic")}
    refs["script"] = 1.0 - np.asarray(l2v["same_script"], dtype=float)[ix]
    return refs


def posthoc_model(g: Dict, l2v: Dict, perms: int = PERMS, seed: int = G_SEED, pairs=None) -> Dict:
    """Trees (25% depth, bridge peak, 90% depth), Mantel per layer against the lang2vec references, partial Mantel
    (family | script, script | family) and the natural-experiment pairs' percentiles, for every distance
    (cka/cen x mean/last)."""
    summ, dist = g["summary"], g["dist"]
    langs = [str(x) for x in dist["langs"]]
    nb = int(summ["flores"]["nb"])
    peak = int(summ["G1"]["bridge_peak_layer"])
    refs = l2v_refs(l2v, langs)
    tl = {"d25": depth_layer(nb, TREE_DEPTHS[0]), "peak": peak, "d90": depth_layer(nb, TREE_DEPTHS[1])}
    out = {"langs": langs, "nb": nb, "tree_layers": tl, "trees": {}, "mantel": {}, "partial": {}, "pairs": {}}
    pairs = LG.PAIRS if pairs is None else pairs
    for m in ("cka_mean", "cen_mean", "cka_last", "cen_last"):
        if m not in dist:
            continue
        D = dist[m]
        for name, l in tl.items():
            out["trees"][f"{m}@{name}"] = upgma_newick(D[l], langs)
        out["mantel"][m] = {k: mantel_layers(D, R, perms, seed) for k, R in refs.items()}
        out["partial"][m] = {"family|script": partial_mantel_layers(D, refs["genetic"], refs["script"], perms, seed),
                             "script|family": partial_mantel_layers(D, refs["script"], refs["genetic"], perms, seed)}
        out["pairs"][m] = [pair_percentiles(D[l], langs, pairs) for l in range(nb)]
    return out


def h14(post: Dict[str, Dict], keys: Sequence[str] = ("q7", "l8"), metric: str = "cka_mean") -> Dict:
    """H14: Mantel r at the bridge-peak layer vs lang2vec genetic distance, per main model; Holm over the models.
    Supported if r > 0 and the Holm-adjusted one-sided p < 0.05."""
    from xl.study.metrics import holm
    rows = {}
    for k in keys:
        if k not in post or metric not in post[k]["mantel"]:
            continue
        l = post[k]["tree_layers"]["peak"]
        rows[k] = dict(post[k]["mantel"][metric]["genetic"][l], layer=l)
    hz = holm({k: v["p"] for k, v in rows.items()})
    for k in rows:
        rows[k].update(p_holm=hz[k]["p_adj"], supported=bool(rows[k]["r"] is not None and rows[k]["r"] > 0
                                                             and hz[k]["reject"]))
    return {"metric": metric, "models": rows}


def _boot_two(xs: Dict[str, np.ndarray], ys: Dict[str, np.ndarray], draws: int = BOOT_DRAWS,
              seed: int = BOOT_SEED) -> Tuple[float, List[float]]:
    """mean over tasks of task means, x minus y; items resampled within each task and model independently."""
    rng = np.random.RandomState(seed)
    tasks = sorted(set(xs) & set(ys))

    def stat(dx, dy):
        return float(np.mean([dx[t].mean() for t in tasks]) - np.mean([dy[t].mean() for t in tasks]))

    pt = stat(xs, ys)
    bs = []
    for _ in range(draws):
        bx = {t: xs[t][rng.randint(0, len(xs[t]), len(xs[t]))] for t in tasks}
        by = {t: ys[t][rng.randint(0, len(ys[t]), len(ys[t]))] for t in tasks}
        bs.append(stat(bx, by))
    return pt, [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def h12(gq: Dict, gl: Dict) -> Dict:
    """H12: mean ZH logit-lens probability in the middle third of blocks, Qwen minus Llama, on the G3 tasks without EN
    or ZH (task-mean of item means; 2,000 bootstrap draws over items within task and model). Supported if CI > 0."""
    tq = gq["summary"].get("G3", {}).get("tasks", {})
    tl = gl["summary"].get("G3", {}).get("tasks", {})
    common = sorted(k for k in tq if k in tl and tq[k].get("no_en_zh") and tl[k].get("no_en_zh")
                    and "mid_items" in tq[k] and "mid_items" in tl[k])
    if not common:
        return {"not_run": "no common G3 task without EN or ZH"}
    xs = {k: np.asarray(tq[k]["mid_items"]["zh"], dtype=float) for k in common}
    ys = {k: np.asarray(tl[k]["mid_items"]["zh"], dtype=float) for k in common}
    pt, ci = _boot_two(xs, ys)
    return {"tasks": common, "qwen": float(np.mean([xs[k].mean() for k in common])),
            "llama": float(np.mean([ys[k].mean() for k in common])), "diff": pt, "ci": ci,
            "supported": bool(ci[0] > 0)}


def h17(gs: Dict[str, Dict], t1: Dict[str, Dict[str, float]], draws: int = BOOT_DRAWS, seed: int = BOOT_SEED) -> Dict:
    """H17: Spearman rho over (language x model) points of bridge width (G1, mean states, raw) vs T1
    teacher-normalised accuracy in that language; CI by bootstrap over languages. Supported if CI > 0."""
    pts = []
    for key, g in gs.items():
        if key not in t1:
            continue
        br = g["summary"]["G1"]["mean_raw"]["bridge"]
        for lang, acc in t1[key].items():
            code = lang if "_" in lang else LG.NLLB.get(lang)
            if code in br and acc is not None and br[code].get("width") is not None:
                pts.append((lang, key, float(br[code]["width"]), float(acc)))
    if len(pts) < 3:
        return {"not_run": "fewer than 3 (language, model) points"}
    langs = sorted({p[0] for p in pts})
    rho = spearman([p[2] for p in pts], [p[3] for p in pts])
    rng = np.random.RandomState(seed)
    bs = []
    for _ in range(draws):
        dl = [langs[i] for i in rng.randint(0, len(langs), len(langs))]
        sub = [p for l in dl for p in pts if p[0] == l]
        r = spearman([p[2] for p in sub], [p[3] for p in sub])
        if math.isfinite(r):
            bs.append(r)
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))] if bs else [None, None]
    return {"rho": rho, "ci": ci, "n_points": len(pts), "langs": langs, "models": sorted({p[1] for p in pts}),
            "points": [{"lang": p[0], "model": p[1], "width": p[2], "acc": p[3]} for p in pts],
            "supported": bool(ci[0] is not None and ci[0] > 0)}


# ----------------------------------------------------------------------------------------------- D3 (v5 §4)
# The visual map of language and meaning: base models, forward passes only, plot-ready outputs (never raw states).
D3_DEPTHS = (0.1, 0.9)                 # the 4 map layers: 10% depth, bridge entry, bridge peak, 90% depth
D3_CLUSTER_SENT = 40                   # 2-D maps: the first 40 FLORES dev sentences x the 35 languages
D3_UMAP = {"n_neighbors": 15, "n_components": 2, "min_dist": 0.1, "metric": "cosine"}   # v5: fixed seed, 15 nbrs
D3_SEED = G_SEED
UMAP_PIP = "umap-learn==0.6.1"         # VM: pip install umap-learn==0.6.1 (pulls numba, pynndescent, scikit-learn)
D3_WORD_LANGS = ("en",) + tuple(LG.MAIN)
D3_CARRIER = "Word: "                  # = G5d's carrier reading "Word: {label}"
D3_WORD_STATE = "last"                 # word maps, per-value curves and word CKA: the label's last token
D3_STATES = ("mean", "last")
D3_MAX_SAVE = 4_000_000                # elements per saved array (guard: no raw hidden states are ever written)
D3_NOTES = [
    "States: Part G's capture (block outputs; sentence mean over the non-special tokens without position 0, and the "
    "last such token), centred by the layer's mean over all captured states, cosine geometry (as G1).",
    "Silhouette (Rousseeuw 1987): cosine distance on the centred states, singleton clusters score 0; equal to "
    "sklearn.metrics.silhouette_samples(X - X.mean(0), labels, metric='cosine') (tested); float64. Grouped by "
    "language (35 clusters of 300) and by meaning (300 parallel-sentence clusters of 35).",
    "Crossovers: meaning_over = first layer with silhouette(meaning) > silhouette(language); language_back = first "
    "later layer with silhouette(language) >= silhouette(meaning); meaning_layers = every layer with meaning > "
    "language (Part G's crossover rule applied to the silhouettes).",
    "The 4 layers: depth_layer(nb, 0.1) and depth_layer(nb, 0.9); bridge entry and peak = Part G's bridge() of the "
    "mean over the non-English languages of the Part G retrieval curve (mean states, raw), i.e. the peak is Part G's "
    "bridge_peak_layer (cross-checked against G/summary.json when present).",
    "2-D maps: the first 40 FLORES dev sentences of every language. PCA = SVD of the centred unit vectors, sign fixed "
    "so that each component's largest-|coordinate| point is positive. UMAP (McInnes et al. 2018, umap-learn): "
    "n_neighbors 15, min_dist 0.1 (the umap-learn default), metric cosine, random_state = seed, n_jobs 1, "
    "compatibility_layout=True (umap-learn 0.6: the classic 0.5.x pipeline, not the new default), on the same unit "
    "vectors.",
    "CKA: 1 - linear CKA between languages over the parallel sentences (= Part G G2 cka_mean), every layer; "
    "matrices ordered by family (LG.MAP_GROUPS); UPGMA trees at the 4 layers; nearest language per layer with the "
    "natural-experiment pairs of LG.PAIRS (the Turkic triple as its 3 pairs).",
    "Words: the study answer pools (assets: countries, cities, years, sports, colors, animals; the v5 list), every "
    "value with a label in at least 2 of EN + the main languages, read in G5d's carrier 'Word: {label}'. Years are "
    "the same digits in every language, so values whose label is the same string in every language are flagged "
    "(same_all) and left out of the 'excl_identical' curves and of the word CKA.",
    "Per value: kNN purity = share of each reading's n_v - 1 nearest other readings (cosine, all words) that are "
    "readings of the same value, averaged over its readings (stable sort on ties); one_cluster_from = first layer "
    "with purity 1 (every reading's nearest neighbours are exactly the other readings); majority_from = first layer "
    "with purity >= 0.5; also the value's mean silhouette (by meaning).",
]


def _d3dir(S) -> str:
    d = os.path.join(S.get("out") or ".", "D3")
    os.makedirs(d, exist_ok=True)
    return d


def _codes(y) -> np.ndarray:
    """Any labels -> 0..K-1 integer codes."""
    return np.unique(np.asarray(y), return_inverse=True)[1].reshape(-1)


@torch.no_grad()
def silhouette_samples_t(Z: torch.Tensor, ys: Sequence, chunk: int = 2048) -> List[torch.Tensor]:
    """Per-sample silhouettes (Rousseeuw 1987) under the cosine distance d_ij = clip(1 - z_i.z_j, 0, 2), d_ii = 0, for
    several labelings at once (one distance pass): a(i) = mean distance to the other members of i's cluster, b(i) =
    smallest mean distance to another cluster, s(i) = (b - a) / max(a, b), 0 for singletons (and 0/0).
    Z: (N, d) unit rows (any device); ys: label vectors of length N. Returns float64 tensors on Z's device."""
    Z = Z.double()
    dev = Z.device
    N = Z.shape[0]
    Ys, OHs, cnts = [], [], []
    for y in ys:
        c = torch.as_tensor(_codes(y), device=dev, dtype=torch.long)
        if c.numel() != N:
            raise ValueError("labels and states differ in length")
        oh = F.one_hot(c, int(c.max()) + 1).double()
        Ys.append(c)
        OHs.append(oh)
        cnts.append(oh.sum(0))
    OH = torch.cat(OHs, 1)
    out = [torch.empty(N, dtype=torch.float64, device=dev) for _ in ys]
    for i0 in range(0, N, chunk):
        Zc = Z[i0:i0 + chunk]
        r = torch.arange(Zc.shape[0], device=dev)
        D = (1 - Zc @ Z.T).clamp_(0, 2)
        D[r, i0 + r] = 0
        Ssum = D @ OH
        k0 = 0
        for t, (c, cnt) in enumerate(zip(Ys, cnts)):
            K = cnt.numel()
            Sk = Ssum[:, k0:k0 + K]
            k0 += K
            yc = c[i0:i0 + chunk]
            own = cnt[yc]
            a = Sk[r, yc] / (own - 1).clamp(min=1)
            M = Sk / cnt.clamp(min=1)
            M[r, yc] = float("inf")
            b = M.min(1).values
            s = (b - a) / torch.maximum(a, b)
            s = torch.where(own > 1, s, torch.zeros_like(s))
            out[t][i0:i0 + chunk] = torch.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def silhouette_t(Z: torch.Tensor, y) -> float:
    return float(silhouette_samples_t(Z, [y])[0].mean())


@torch.no_grad()
def knn_purity_t(Z: torch.Tensor, y) -> torch.Tensor:
    """Per point: share of its k = n_{y_i} - 1 nearest other points (cosine distance, stable sort) with the same label;
    NaN for singletons. Z: (N, d) unit rows."""
    Z = Z.double()
    c = torch.as_tensor(_codes(y), device=Z.device, dtype=torch.long)
    N = Z.shape[0]
    D = 1 - Z @ Z.T
    D.fill_diagonal_(float("inf"))
    order = torch.argsort(D, dim=1, stable=True)
    same = (c[order] == c[:, None]).double().cumsum(1)
    k = torch.bincount(c)[c] - 1
    got = same[torch.arange(N, device=Z.device), (k - 1).clamp(min=0)]
    return torch.where(k > 0, got / k.clamp(min=1).double(), torch.full_like(got, float("nan")))


def d3_layers(nb: int, mean_retr: Sequence[float]) -> Dict[str, Optional[int]]:
    """The 4 map layers: 10% depth, bridge entry, bridge peak (Part G bridge() of the mean retrieval curve), 90%."""
    br = bridge(mean_retr)
    return {"d10": depth_layer(nb, D3_DEPTHS[0]), "entry": br["entry"], "peak": br["peak"],
            "d90": depth_layer(nb, D3_DEPTHS[1])}


def d3_crossovers(sil_meaning: Sequence[float], sil_language: Sequence[float]) -> Dict:
    m, g = np.asarray(sil_meaning, dtype=float), np.asarray(sil_language, dtype=float)
    over = crossover(m, g)
    first = over[0] if over else None
    back = None if first is None else next((l for l in range(first + 1, len(m)) if g[l] >= m[l]), None)
    return {"meaning_over": first, "language_back": back, "meaning_layers": over}


@torch.no_grad()
def pca_2d(Z) -> Tuple[np.ndarray, np.ndarray]:
    """(n, 2) PCA coordinates (SVD of the centred rows; each component's largest-|coordinate| point positive) and the
    explained-variance ratios of the 2 components."""
    X = torch.as_tensor(Z).double()
    X = X - X.mean(0)
    U, s, _ = torch.linalg.svd(X, full_matrices=False)
    k = min(2, s.numel())
    P = (U[:, :k] * s[:k]).cpu().numpy()
    if k < 2:
        P = np.concatenate([P, np.zeros((P.shape[0], 2 - k))], 1)
    for j in range(k):
        if P[int(np.argmax(np.abs(P[:, j]))), j] < 0:
            P[:, j] *= -1
    tot = float((s ** 2).sum())
    evr = np.full(2, np.nan)
    if tot > 0:
        evr[:k] = (s[:k] ** 2).cpu().numpy() / tot
    return P.astype(np.float32), evr


def _umap():
    """umap-learn, imported lazily (only the VM needs it)."""
    try:
        import umap
    except ImportError as e:
        raise ImportError(f"D3 needs UMAP: pip install {UMAP_PIP} (PyPI package 'umap-learn', imported as 'umap')"
                          ) from e
    return umap


def umap_2d(Z, seed: int = D3_SEED) -> Tuple[np.ndarray, Dict]:
    """(n, 2) UMAP coordinates with D3_UMAP and a fixed random_state (n_jobs 1: deterministic); n_neighbors is capped
    at n - 1 for tiny inputs (tests)."""
    import inspect
    U = _umap()
    X = np.asarray(torch.as_tensor(Z).float().cpu().numpy(), dtype=np.float32)
    p = dict(D3_UMAP, n_neighbors=min(D3_UMAP["n_neighbors"], X.shape[0] - 1), random_state=seed, n_jobs=1)
    if "compatibility_layout" in inspect.signature(U.UMAP.__init__).parameters:
        p["compatibility_layout"] = True        # umap-learn 0.6: keep the classic (0.5.x, published) UMAP pipeline
    Y = U.UMAP(**p).fit_transform(X)
    return np.asarray(Y, dtype=np.float32), dict(p, umap_version=getattr(U, "__version__", None))


def family_order(langs: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Languages ordered by LG.MAP_GROUPS (family blocks), unknown codes last; and each one's family."""
    order = [c for g in LG.MAP_GROUPS.values() for c in g if c in langs] + \
            [c for c in langs if c not in LG.MAP_GROUP_OF]
    return order, [LG.MAP_GROUP_OF.get(c, "unknown") for c in order]


def _pairs2(pairs: Iterable[Sequence[str]]) -> List[Tuple[str, str, Optional[str]]]:
    out = []
    for grp in pairs:
        note = LG.PAIR_NOTES.get(tuple(grp))
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                out.append((grp[i], grp[j], note))
    return out


def nearest_languages(D, langs: Sequence[str], pairs: Iterable[Sequence[str]] = LG.PAIRS) -> Dict:
    """D: (nb, L, L) distances. Each language's nearest other language per layer, and for every natural-experiment
    pair (a, b): b's rank among a's neighbours and a's among b's (1 = nearest) and whether they are mutual nearest."""
    D = np.array(D, dtype=float)
    nb, L = D.shape[0], D.shape[1]
    langs = list(langs)
    idx = np.arange(L)
    D[:, idx, idx] = np.inf
    nn = np.argmin(np.where(np.isnan(D), np.inf, D), axis=-1)                    # (nb, L)
    partner: Dict[str, set] = {}
    for a, b, _ in _pairs2(pairs):
        partner.setdefault(a, set()).add(b)
        partner.setdefault(b, set()).add(a)
    out = {"nearest": {langs[a]: [langs[int(nn[l, a])] for l in range(nb)] for a in range(L)},
           "nearest_d": {langs[a]: [_r(D[l, a, nn[l, a]]) for l in range(nb)] for a in range(L)},
           "nearest_is_partner": {c: [langs[int(nn[l, langs.index(c)])] in partner[c] for l in range(nb)]
                                  for c in langs if c in partner},
           "pairs": {}}
    for a, b, note in _pairs2(pairs):
        if a not in langs or b not in langs:
            continue
        ia, ib = langs.index(a), langs.index(b)
        rab = [int(1 + np.sum(D[l, ia] < D[l, ia, ib] - 1e-12)) for l in range(nb)]
        rba = [int(1 + np.sum(D[l, ib] < D[l, ib, ia] - 1e-12)) for l in range(nb)]
        out["pairs"][f"{a}|{b}"] = {"note": note, "rank_ab": rab, "rank_ba": rba,
                                    "mutual_nearest": [x == 1 and y == 1 for x, y in zip(rab, rba)]}
    return out


def _save_npz(path: str, **arrays) -> int:
    for k, v in arrays.items():
        if np.asarray(v).size > D3_MAX_SAVE:
            raise ValueError(f"D3 refuses to save {k} of shape {np.shape(v)}: plot-ready data only")
    np.savez_compressed(path, **arrays)
    return os.path.getsize(path)


def _maps(Zs: Dict[int, torch.Tensor], layers: Dict[str, Optional[int]], use_umap: bool, seed: int) -> Dict:
    """PCA and UMAP coordinates at the named layers (a layer shared by two names is embedded once)."""
    names = list(layers)
    n = next(iter(Zs.values())).shape[0] if Zs else 0
    pca = np.full((len(names), n, 2), np.nan, dtype=np.float32)
    um = np.full((len(names), n, 2), np.nan, dtype=np.float32)
    evr = np.full((len(names), 2), np.nan)
    done, params = {}, None
    for i, nm in enumerate(names):
        l = layers[nm]
        if l is None or l not in Zs:
            continue
        if l not in done:
            p, e = pca_2d(Zs[l])
            u = None
            if use_umap:
                u, params = umap_2d(Zs[l], seed)
            done[l] = (p, e, u)
        p, e, u = done[l]
        pca[i], evr[i] = p, e
        if u is not None:
            um[i] = u
    return {"names": names, "layers": [(-1 if layers[k] is None else layers[k]) for k in names], "pca": pca,
            "pca_evr": evr, "umap": um, "umap_params": params if use_umap else "off"}


def _d3_flores(S, langs: Sequence[str], n_sent: int, n_cluster: int, use_umap: bool, seed: int,
               batch_tokens: int) -> Dict:
    model, tok = S["m"], S["tok"]
    pad = S.get("pad", tok.pad_token_id if tok.pad_token_id is not None else 0)
    langs = list(langs)
    if EN not in langs:
        raise ValueError(f"D3 needs {EN} in langs (the bridge is Part G's retrieval against English)")
    en, Ln = langs.index(EN), len(langs)
    sents = {c: _flores(S, c, n_sent) for c in langs}
    n = min(len(v) for v in sents.values())
    if n < n_sent:
        _log(S, f"D3: only {n} parallel FLORES dev sentences (wanted {n_sent})")
    texts = [s for c in langs for s in sents[c][:n]]
    ids, masks = special_masks(tok, texts)
    masks = sink_excluded(masks)
    _log(S, f"D3 capture: {len(texts)} sentences ({Ln} languages x {n}), {sum(len(x) for x in ids)} tokens")
    cap = capture_spans(model, ids, masks, pad, batch_tokens=batch_tokens, S=S, what="D3 capture")
    nb = cap["mean"].shape[1]
    dev = _dev(model)
    order, fams = family_order(langs)
    perm = [langs.index(c) for c in order]
    # pass 1: Part G's retrieval curve (G1 metrics on the mean states, raw) -> the 4 layers
    retr = np.full((Ln, nb), np.nan)
    for l in range(nb):
        X = cap["mean"][:, l].to(dev).float()
        V = (X - X.mean(0)).view(Ln, n, -1)
        retr[:, l] = g1_metrics(F.normalize(V, dim=-1), en)["retrieval"].double().cpu().numpy()
        del X, V
    mean_retr = np.nanmean(np.delete(retr, en, axis=0), axis=0)
    layers = d3_layers(nb, mean_retr)
    keep = sorted({l for l in layers.values() if l is not None})
    nc = min(n_cluster, n)
    sub = torch.as_tensor([a * n + i for a in perm for i in range(nc)], device=dev)
    # pass 2: silhouettes (both states), CKA (mean states), the map subsets (unit vectors, kept in memory only)
    y_lang, y_sent = np.repeat(np.arange(Ln), n), np.tile(np.arange(n), Ln)
    sil = {st: {k: np.full(nb, np.nan) for k in ("language", "meaning")} for st in D3_STATES}
    sil_by = {st: {k: np.full((Ln, nb), np.nan) for k in ("language", "meaning")} for st in D3_STATES}
    cka = np.full((nb, Ln, Ln), np.nan)
    Zs: Dict[int, torch.Tensor] = {}
    for l in range(nb):
        check_time(S, 2.0, f"D3 layer {l}")
        for st in D3_STATES:
            X = cap[st][:, l].to(dev).float()
            Xg = X - X.mean(0)
            if st == "mean":
                cka[l] = (1 - cka_matrix(Xg.view(Ln, n, -1)[perm])).cpu().numpy()
            Z = F.normalize(Xg.double(), dim=-1)
            s_l, s_m = silhouette_samples_t(Z, [y_lang, y_sent])
            for k, s in (("language", s_l), ("meaning", s_m)):
                sil[st][k][l] = float(s.mean())
                sil_by[st][k][:, l] = s.view(Ln, n).mean(1).cpu().numpy()[perm]
            if st == "mean" and l in keep:
                Zs[l] = Z[sub].float().cpu()
            del X, Xg, Z, s_l, s_m
    del cap
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    check_time(S, 2.0, "D3 maps")
    mp = _maps(Zs, layers, use_umap, seed)
    trees: Dict = {}
    try:
        for nm, l in layers.items():
            if l is not None:
                trees[nm] = upgma_newick(cka[l], order)
    except ImportError:
        trees = "scipy missing"
    gd = _d3dir(S)
    sizes = {}
    pt_lang = np.repeat(np.array(order), nc)
    sizes["d3_flores.npz"] = _save_npz(
        os.path.join(gd, "d3_flores.npz"), langs=np.array(order), families=np.array(fams),
        retrieval=retr[perm].astype(np.float32), mean_retrieval=mean_retr.astype(np.float32),
        cka_mean=cka.astype(np.float32),
        **{f"sil_{st}_{k}": sil[st][k].astype(np.float32) for st in D3_STATES for k in ("language", "meaning")},
        **{f"sil_{st}_{k}_by_lang": sil_by[st][k].astype(np.float32) for st in D3_STATES
           for k in ("language", "meaning")})
    sizes["d3_flores_2d.npz"] = _save_npz(
        os.path.join(gd, "d3_flores_2d.npz"), layer_names=np.array(mp["names"]), layers=np.array(mp["layers"]),
        pca=mp["pca"], pca_evr=mp["pca_evr"].astype(np.float32), umap=mp["umap"], lang=pt_lang,
        family=np.array([LG.MAP_GROUP_OF.get(c, "unknown") for c in pt_lang]),
        script=np.array([c.split("_")[-1] for c in pt_lang]), sent=np.tile(np.arange(nc), len(order)))
    br = bridge(mean_retr)
    return {"langs": order, "families": fams, "n_sent": n, "nb": nb, "layers": layers,
            "bridge": {k: (v if isinstance(v, list) or v is None else _r(v)) for k, v in br.items()},
            "mean_retrieval": _r(mean_retr),
            "silhouette": {st: {"language": _r(sil[st]["language"]), "meaning": _r(sil[st]["meaning"]),
                                "crossover": d3_crossovers(sil[st]["meaning"], sil[st]["language"])}
                           for st in D3_STATES},
            "nearest": nearest_languages(cka, order), "trees": trees,
            "maps": {"n_sent": nc, "n_points": int(nc * Ln), "state": "mean", "umap": mp["umap_params"],
                     "pca_evr": {nm: _r(mp["pca_evr"][i]) for i, nm in enumerate(mp["names"])}},
            "sizes": sizes}


def _has(A, pool: str, v: str, l: str) -> bool:
    if hasattr(A, "has_label"):
        return bool(A.has_label(pool, v, l))
    try:
        return bool(A.canonical(pool, v, l))
    except KeyError:
        return False


def d3_word_items(A, langs: Sequence[str] = D3_WORD_LANGS) -> List[dict]:
    """Every (pool value, language) reading of the study answer pools in langs, for values with a label in >= 2 of
    them. same_as_en: label == the EN label; same_all: the value's label is one string in every language it has."""
    items = []
    for _, pool in _pools():
        for v in A.pool_labels(pool):
            labs = {l: A.canonical(pool, v, l) for l in langs if _has(A, pool, v, l)}
            if len(labs) < 2:
                continue
            same_all = len(set(labs.values())) == 1
            for l, lab in labs.items():
                items.append({"pool": pool, "value": v, "key": f"{pool}:{v}", "lang": l, "label": lab,
                              "same_as_en": lab == labs.get("en"), "same_all": same_all})
    return items


def _first(curve: np.ndarray, ok) -> Optional[int]:
    return next((l for l, x in enumerate(curve) if np.isfinite(x) and ok(x)), None)


def _d3_words(S, langs: Sequence[str], layers: Dict[str, Optional[int]], use_umap: bool, seed: int,
              batch_tokens: int) -> Dict:
    model, tok = S["m"], S["tok"]
    pad = S.get("pad", tok.pad_token_id if tok.pad_token_id is not None else 0)
    A = S.get("A")
    if A is None:
        from xl.study.assets import load_assets
        A = S["A"] = load_assets()
    langs = list(langs)
    items = d3_word_items(A, langs)
    if not items:
        raise ValueError("D3 words: no pool value has labels in two of the word languages")
    texts = [D3_CARRIER + it["label"] for it in items]
    s0 = len(D3_CARRIER)
    enc = tok(texts, add_special_tokens=True, return_offsets_mapping=True, return_special_tokens_mask=True)
    ids = [list(x) for x in enc["input_ids"]]
    masks = [[int(not sp and e > s0) for (b, e), sp in zip(off, sm)]
             for off, sm in zip(enc["offset_mapping"], enc["special_tokens_mask"])]           # = G5d's label span
    for k, m in enumerate(masks):
        if not any(m):
            raise ValueError(f"D3 words: no label token in {texts[k]!r}")
    keys = list(dict.fromkeys(it["key"] for it in items))
    _log(S, f"D3 words: {len(items)} readings ({len(keys)} values, {len(langs)} languages)")
    cap = capture_spans(model, ids, masks, pad, batch_tokens=batch_tokens, S=S, what="D3 words")
    nb = cap["last"].shape[1]
    dev = _dev(model)
    N, Vn = len(items), len(keys)
    y_lang = np.array([langs.index(it["lang"]) for it in items])
    y_val = np.array([keys.index(it["key"]) for it in items])
    excl = np.array([not it["same_all"] for it in items])
    ex_idx = torch.as_tensor(np.nonzero(excl)[0], device=dev)
    do_excl = ex_idx.numel() > 1 and len(set(y_val[excl].tolist())) > 1
    sil = {st: {sub: {k: np.full(nb, np.nan) for k in ("language", "meaning")} for sub in ("all", "excl_identical")}
           for st in D3_STATES}
    v_pur, v_sil = np.full((Vn, nb), np.nan), np.full((Vn, nb), np.nan)
    # word CKA rows: values read in every language whose label is not the same string everywhere
    row = {(it["key"], it["lang"]): i for i, it in enumerate(items)}
    same = {it["key"]: it["same_all"] for it in items}
    par = [k for k in keys if all((k, l) in row for l in langs) and not same[k]]
    pidx = torch.as_tensor([[row[(k, l)] for k in par] for l in langs], device=dev) if len(par) >= 3 else None
    cka = np.full((nb, len(langs), len(langs)), np.nan)
    keep = sorted({l for l in layers.values() if l is not None and l < nb})
    Zs: Dict[int, torch.Tensor] = {}
    for st in D3_STATES:
        for l in range(nb):
            X = cap[st][:, l].to(dev).float()
            Xg = X - X.mean(0)
            Z = F.normalize(Xg.double(), dim=-1)
            s_l, s_m = silhouette_samples_t(Z, [y_lang, y_val])
            sil[st]["all"]["language"][l], sil[st]["all"]["meaning"][l] = float(s_l.mean()), float(s_m.mean())
            if do_excl:
                e_l, e_m = silhouette_samples_t(Z[ex_idx], [y_lang[excl], y_val[excl]])
                sil[st]["excl_identical"]["language"][l] = float(e_l.mean())
                sil[st]["excl_identical"]["meaning"][l] = float(e_m.mean())
            if st == D3_WORD_STATE:
                pur = knn_purity_t(Z, y_val).cpu().numpy()
                sm = s_m.cpu().numpy()
                for j in range(Vn):
                    w = y_val == j
                    v_pur[j, l], v_sil[j, l] = np.nanmean(pur[w]), sm[w].mean()
                if pidx is not None:
                    cka[l] = (1 - cka_matrix(Xg[pidx])).cpu().numpy()
                if l in keep:
                    Zs[l] = Z.float().cpu()
            del X, Xg, Z
    del cap
    check_time(S, 2.0, "D3 word maps")
    lay = {k: (v if v is not None and v < nb else None) for k, v in layers.items()}
    mp = _maps(Zs, lay, use_umap, seed)
    trees, near = None, None
    if pidx is not None:
        near = nearest_languages(cka, langs, pairs=())
        try:
            trees = {nm: upgma_newick(cka[l], langs) for nm, l in lay.items() if l is not None}
        except ImportError:
            trees = "scipy missing"
    one = v_pur >= 1 - 1e-9
    vinfo = {}
    for j, k in enumerate(keys):
        its = [it for it in items if it["key"] == k]
        vinfo[k] = {"pool": its[0]["pool"], "n_readings": len(its), "langs": [it["lang"] for it in its],
                    "n_distinct_labels": len({it["label"] for it in its}),      # identical strings = identical states
                    "same_all": its[0]["same_all"], "one_cluster_from": _first(v_pur[j], lambda x: x >= 1 - 1e-9),
                    "one_cluster_layers": [l for l in range(nb) if one[j, l]],
                    "majority_from": _first(v_pur[j], lambda x: x >= 0.5),
                    "silhouette_positive_from": _first(v_sil[j], lambda x: x > 0)}
    pools = {}
    for pool in dict.fromkeys(vi["pool"] for vi in vinfo.values()):
        js = [j for j, k in enumerate(keys) if vinfo[k]["pool"] == pool]
        pools[pool] = {"n_values": len(js), "same_all": int(sum(vinfo[keys[j]]["same_all"] for j in js)),
                       "purity": _r(np.nanmean(v_pur[js], 0)), "silhouette": _r(np.nanmean(v_sil[js], 0)),
                       "one_cluster_share": _r(np.mean(one[js], 0))}
    gd = _d3dir(S)
    sizes = {"d3_words.npz": _save_npz(
        os.path.join(gd, "d3_words.npz"), langs=np.array(langs), value_keys=np.array(keys),
        value_pool=np.array([vinfo[k]["pool"] for k in keys]),
        value_same_all=np.array([vinfo[k]["same_all"] for k in keys]),
        value_purity=v_pur.astype(np.float32), value_silhouette=v_sil.astype(np.float32),
        cka_values=np.array(par, dtype=str), cka=cka.astype(np.float32),
        **{f"sil_{st}_{sub}_{k}": sil[st][sub][k].astype(np.float32) for st in D3_STATES
           for sub in ("all", "excl_identical") for k in ("language", "meaning")},
        layer_names=np.array(mp["names"]), layers=np.array(mp["layers"]), pca=mp["pca"],
        pca_evr=mp["pca_evr"].astype(np.float32), umap=mp["umap"],
        pool=np.array([it["pool"] for it in items]), value=np.array([it["value"] for it in items]),
        lang=np.array([it["lang"] for it in items]), label=np.array([it["label"] for it in items]),
        same_as_en=np.array([it["same_as_en"] for it in items]),
        same_all=np.array([it["same_all"] for it in items]))}
    return {"source": "study answer pools (xl.study.assets A.pool_labels / A.canonical), not the G3 word lists",
            "langs": langs, "carrier": D3_CARRIER, "state": D3_WORD_STATE, "n_readings": N, "n_values": Vn,
            "n_same_all": int(sum(vi["same_all"] for vi in vinfo.values())), "cka_values": len(par),
            "silhouette": {st: {sub: {"language": _r(sil[st][sub]["language"]),
                                      "meaning": _r(sil[st][sub]["meaning"]),
                                      "crossover": d3_crossovers(sil[st][sub]["meaning"], sil[st][sub]["language"])}
                                for sub in ("all", "excl_identical")} for st in D3_STATES},
            "pools": pools, "values": vinfo, "nearest": near, "trees": trees,
            "maps": {"state": D3_WORD_STATE, "n_points": N, "umap": mp["umap_params"],
                     "pca_evr": {nm: _r(mp["pca_evr"][i]) for i, nm in enumerate(mp["names"])}},
            "sizes": sizes}


def _partg_peak(S, g_summary) -> Optional[int]:
    g = g_summary
    if g is None:
        p = os.path.join(S.get("out") or ".", "G", "summary.json")
        g = p if os.path.exists(p) else None
    if isinstance(g, str):
        with open(g, encoding="utf-8") as f:
            g = json.load(f)
    try:
        return int(g["G1"]["bridge_peak_layer"])
    except (TypeError, KeyError):
        return None


def run_D3(S, langs: Sequence[str] = tuple(LG.MAP35), n_sent: int = N_SENT, n_cluster_sent: int = D3_CLUSTER_SENT,
           word_langs: Sequence[str] = D3_WORD_LANGS, parts: Sequence[str] = ("flores", "words"),
           use_umap: bool = True, seed: int = D3_SEED, batch_tokens: int = 1 << 15, g_summary=None,
           layers: Optional[Dict[str, Optional[int]]] = None) -> Dict:
    """v5 D3 on the session's (base) model, forward passes only. Writes S["out"]/D3/d3_summary.json (= the returned
    dict) and plot-ready arrays (d3_flores.npz, d3_flores_2d.npz, d3_words.npz); raw hidden states are never saved.
    parts: "flores" (silhouettes, the 4 layers, 2-D maps, CKA, trees, nearest language) and "words" (the answer-pool
    words at the same 4 layers; needs "flores" first, or layers=). g_summary: the Part G summary (dict or path;
    default S["out"]/G/summary.json) whose bridge_peak_layer is cross-checked. UMAP needs umap-learn, checked before
    any forward pass. On TimeUp the finished parts are saved, the rest marked 'not_run: time', TimeUp re-raised."""
    import time
    if use_umap:
        _umap()
    parts = list(parts)
    res: Dict = {"model": S.get("key"), "mid": S.get("mid"), "parts": parts, "notes": D3_NOTES, "timing": {},
                 "settings": {"n_sent": n_sent, "n_cluster_sent": n_cluster_sent, "seed": seed,
                              "umap": dict(D3_UMAP) if use_umap else "off", "word_langs": list(word_langs),
                              "depths": list(D3_DEPTHS)}}
    gd = _d3dir(S)
    err = None
    for part in parts:
        if err is not None:
            res[part] = {"not_run": "time"}
            continue
        t0 = time.time()
        try:
            if part == "flores":
                r = _d3_flores(S, langs, n_sent, n_cluster_sent, use_umap, seed, batch_tokens)
                layers = r["layers"]
                pk = _partg_peak(S, g_summary)
                r["partg_peak"] = pk
                r["partg_agrees"] = None if pk is None else bool(pk == layers["peak"])
                if pk is not None and pk != layers["peak"]:
                    _log(S, f"D3: bridge peak {layers['peak']} differs from Part G's {pk}")
            elif part == "words":
                if layers is None:
                    raise ValueError("D3 words need the 4 layers: run part 'flores' first or pass layers=")
                r = _d3_words(S, word_langs, layers, use_umap, seed, batch_tokens)
            else:
                raise ValueError(f"unknown D3 part {part!r}")
        except TimeUp as e:
            err = e
            res[part] = {"not_run": "time"}
            continue
        res["timing"][part] = round(time.time() - t0, 1)
        res[part] = r
        _log(S, f"D3: {part} done in {res['timing'][part]} s")
    _json_dump(os.path.join(gd, "d3_summary.json"), res)
    res["files"] = {f: os.path.getsize(os.path.join(gd, f)) for f in sorted(os.listdir(gd)) if f.startswith("d3_")}
    _json_dump(os.path.join(gd, "d3_summary.json"), res)
    if err is not None:
        raise err
    return res


def load_d3(d3dir: str) -> Dict:
    """A model's saved D3 outputs: the summary and every d3_*.npz (as dicts of arrays)."""
    out = {}
    with open(os.path.join(d3dir, "d3_summary.json"), encoding="utf-8") as f:
        out["summary"] = json.load(f)
    for name in ("d3_flores", "d3_flores_2d", "d3_words"):
        p = os.path.join(d3dir, name + ".npz")
        if os.path.exists(p):
            z = np.load(p, allow_pickle=False)
            out[name[3:]] = {k: z[k] for k in z.files}
    return out
