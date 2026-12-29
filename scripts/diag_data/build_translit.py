"""Build data_diag/translit.json: RU/HI (ICU transforms) and ZH (parent model, greedy) names for synthetic entities.

Usage:
  py -3.12 -I -X utf8 scripts/diag_data/build_translit.py <REPO> <out.json>

Entities = union of subset_entities(P1+P2 facts) (100, seed 270129) and all P1 entities (100).
RU/HI: PyICU Transliterator "Latin-Cyrillic" / "Latin-Devanagari" (no other library is used).
ZH: Qwen/Qwen2.5-1.5B-Instruct at a pinned revision, CPU bf16, pure greedy, 16 new tokens.
"""
import json
import os
import re
import site
import sys
import time

# -I drops the user site-packages; transformers here needs the user-site huggingface_hub, so put it back
# where Python normally has it (before the global site-packages). cwd and the script dir stay off sys.path.
_us = site.getusersitepackages()
if os.path.isdir(_us) and _us not in sys.path:
    _i = next((i for i, p in enumerate(sys.path) if p.lower().rstrip("\\/").endswith("site-packages")), len(sys.path))
    sys.path.insert(_i, _us)

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SYSTEM = "You are a helpful assistant."
PROMPT = ('Transliterate the company name "{name}" into Chinese characters (a phonetic transliteration, '
          'as used for foreign brand names). Reply with only the Chinese name.')
MAX_NEW = 16
WEIGHTS_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"   # LFS oid at REVISION
WEIGHTS_SIZE = 3087467144
ICU_IDS = {"ru": "Latin-Cyrillic", "hi": "Latin-Devanagari"}
PYICU_WHEEL = {"file": "pyicu-2.17-cp312-cp312-win_amd64.whl",
               "url": "https://github.com/cgohlke/pyicu-build/releases/download/v2.17/pyicu-2.17-cp312-cp312-win_amd64.whl",
               "sha256": "95a50555f7464771e54dd0e2a75f92c4a0878c57604407c068e7a7dfcf44bfac"}
CJK = re.compile(r"[\u4e00-\u9fff]")
QUOTES = "\"'`\u201c\u201d\u2018\u2019\u300c\u300d\u300e\u300f\u300a\u300b\uff02\uff07"


def entity_lists(repo):
    sys.path.insert(0, repo)
    from xl.data import load_facts
    from xl.dossier import subset_entities
    path = os.path.join(repo, "data", "facts_v2.jsonl")
    p1 = load_facts(path, "P1")
    subset = sorted(subset_entities(p1 + load_facts(path, "P2")))
    p1_ents = sorted({f["entity"] for f in p1})
    assert len(subset) == 100, len(subset)
    assert len(p1_ents) == 100, len(p1_ents)
    return subset, p1_ents


def icu_part(names):
    import icu
    out, info = {}, {"version": icu.ICU_VERSION, "unicode_version": icu.UNICODE_VERSION, "pyicu_version": icu.VERSION,
                     "pyicu_wheel": PYICU_WHEEL}
    for lang, tid in ICU_IDS.items():
        t = icu.Transliterator.createInstance(tid, icu.UTransDirection.FORWARD)
        info[lang] = tid
        info[lang + "_instance"] = str(t)
        for n in names:
            out.setdefault(n, {})[lang] = t.transliterate(n)
    return info, out


def stream_safetensors(url, sha256, size):
    """Read a single-file safetensors checkpoint over HTTP straight into CPU tensors (nothing written to disk),
    hashing every byte; abort unless size and sha256 match the pinned LFS object."""
    import hashlib
    import struct
    import urllib.request
    import torch
    dt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    h = hashlib.sha256()
    resp = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "generic-client"}), timeout=120)
    got_total = [0]

    def readn(n):
        buf = bytearray(n)
        mv, got = memoryview(buf), 0
        while got < n:
            k = resp.readinto(mv[got:])
            if not k:
                raise IOError(f"short read at byte {got_total[0] + got}")
            got += k
        h.update(buf)
        got_total[0] += n
        return buf

    hlen = struct.unpack("<Q", bytes(readn(8)))[0]
    header = json.loads(bytes(readn(hlen)))
    header.pop("__metadata__", None)
    sd, pos, t0 = {}, 0, time.time()
    for k, (name, t) in enumerate(sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])):
        s, e = t["data_offsets"]
        if s > pos:
            readn(s - pos)
        buf = readn(e - s)
        sd[name] = torch.frombuffer(buf, dtype=dt[t["dtype"]]).reshape(t["shape"]) if e > s else \
            torch.empty(t["shape"], dtype=dt[t["dtype"]])
        pos = e
        if (k + 1) % 60 == 0:
            print(f"  streamed {got_total[0] / 2**30:.2f} GiB  {time.time() - t0:.0f}s", flush=True)
    rest = resp.read()
    h.update(rest)
    got_total[0] += len(rest)
    digest = h.hexdigest()
    if got_total[0] != size or digest != sha256:
        raise SystemExit(f"checkpoint mismatch: size {got_total[0]} (want {size}), sha256 {digest} (want {sha256})")
    return sd, {"bytes": got_total[0], "sha256": digest, "seconds": round(time.time() - t0)}


def load_model():
    """bf16 on CPU. Uses the HF cache if the weights are there; otherwise (this laptop: ~1.2 GB free disk, weights
    3.09 GB) streams the pinned model.safetensors into RAM with a sha256 check. Config/tokenizer come from the
    cached snapshot of the same revision."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    try:
        m = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, local_files_only=True)
        return m, {"weights_source": "HF cache"}
    except (OSError, ValueError) as e:
        print("weights not in HF cache (" + type(e).__name__ + "); streaming into RAM", flush=True)
    url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/model.safetensors"
    sd, sinfo = stream_safetensors(url, WEIGHTS_SHA256, WEIGHTS_SIZE)
    config = AutoConfig.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
    missing, unexpected = m.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected, unexpected
    assert set(missing) <= {"lm_head.weight"}, missing
    m.tie_weights()
    assert m.lm_head.weight.data_ptr() == m.model.embed_tokens.weight.data_ptr()
    m.model.rotary_emb = type(m.model.rotary_emb)(config=config, device="cpu")   # non-persistent buffers
    bad = [n for n, p in list(m.named_parameters()) + list(m.named_buffers()) if p.is_meta]
    assert not bad, bad
    return m, {"weights_source": "streamed from " + url + " into RAM (disk full), sha256-verified", **sinfo}


def zh_part(names):
    import torch
    from transformers import AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    model, winfo = load_model()
    model.eval()
    print("model ready", winfo, flush=True)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos = [im_end] + ([tok.eos_token_id] if tok.eos_token_id is not None and tok.eos_token_id != im_end else [])
    res = {}
    t0 = time.time()
    for k, n in enumerate(names):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROMPT.format(name=n)}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"]
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_NEW,
                                 do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0,
                                 eos_token_id=eos, pad_token_id=tok.pad_token_id)
        new = out[0, ids.shape[1]:].tolist()
        raw = tok.decode(new, skip_special_tokens=True)
        hit_eos = any(t in eos for t in new)
        clean = "".join(CJK.findall(raw.strip().strip(QUOTES).strip()))
        res[n] = {"zh": clean, "zh_raw": raw, "n_new_tokens": len(new), "stopped_on_eos": hit_eos}
        if k == 0:
            print("exact chat text for first name:\n" + text, flush=True)
        if (k + 1) % 25 == 0:
            print(f"  zh {k + 1}/{len(names)}  {time.time() - t0:.0f}s", flush=True)
    meta = {"model": MODEL, "revision": REVISION, "system": SYSTEM, "prompt": PROMPT,
            "decoding": "greedy, 16 new tokens",
            "decoding_detail": "do_sample=False, temperature/top_p/top_k=None, repetition_penalty=1.0 (overrides the "
                               "generation_config 1.1), eos=[<|im_end|>, eos], CPU bf16 weights (as on the GPU runs), one name per call (no padding), "
                               "chat template with system turn and add_generation_prompt=True, tokenised with "
                               "add_special_tokens=False",
            "postprocess": "strip whitespace and quotes, keep only CJK characters U+4E00-U+9FFF",
            "dtype": "bfloat16", "device": "cpu", "weights": winfo,
            "torch": torch.__version__, "transformers": __import__("transformers").__version__}
    return meta, res


def main(repo, out_path):
    subset, p1 = entity_lists(repo)
    names = sorted(set(subset) | set(p1))
    print(f"subset {len(subset)}  P1 {len(p1)}  overlap {len(set(subset) & set(p1))}  union {len(names)}")
    icu_info, icu_out = icu_part(names)
    print("ICU", icu_info["version"], icu_info["ru_instance"], icu_info["hi_instance"])
    zh_meta, zh_out = zh_part(names)

    flags = []
    table = {}
    for n in names:
        z = zh_out[n]
        table[n] = {"ru": icu_out[n]["ru"], "hi": icu_out[n]["hi"], "zh": z["zh"], "zh_raw": z["zh_raw"],
                    "in_subset": n in subset, "in_p1": n in p1}
        if not z["zh"]:
            flags.append({"entity": n, "lang": "zh", "issue": "empty after post-processing", "zh_raw": z["zh_raw"]})
        elif not z["stopped_on_eos"]:
            flags.append({"entity": n, "lang": "zh", "issue": "hit 16-token limit without <|im_end|>", "zh_raw": z["zh_raw"]})
        if z["zh"]:
            rest = re.sub(r"[\u4e00-\u9fff\s" + re.escape(QUOTES) + r"]", "", z["zh_raw"])
            if rest:
                flags.append({"entity": n, "lang": "zh", "issue": "raw output had non-CJK characters, removed",
                              "removed": rest, "zh_raw": z["zh_raw"]})
        for lang in ("ru", "hi"):
            if not table[n][lang] or re.search(r"[A-Za-z]", table[n][lang]):
                flags.append({"entity": n, "lang": lang, "issue": "empty or Latin letters left by ICU", "value": table[n][lang]})
    for lang in ("ru", "hi", "zh"):
        seen = {}
        for n in names:
            v = table[n][lang]
            if v:
                seen.setdefault(v, []).append(n)
        for v, ns in seen.items():
            if len(ns) > 1:
                flags.append({"entities": ns, "lang": lang, "issue": "collision: same transliteration", "value": v})

    out = {
        "icu": {"version": icu_info["version"], "ru": ICU_IDS["ru"], "hi": ICU_IDS["hi"],
                "unicode_version": icu_info["unicode_version"], "pyicu_version": icu_info["pyicu_version"],
                "pyicu_wheel": icu_info["pyicu_wheel"],
                "instances": {"ru": icu_info["ru_instance"], "hi": icu_info["hi_instance"]},
                "call": "icu.Transliterator.createInstance(<id>, icu.UTransDirection.FORWARD).transliterate(name)"},
        "zh": zh_meta,
        "entities": {"subset_100": subset, "p1_100": p1, "union_n": len(names),
                     "subset_rule": "xl.dossier.subset_entities(load_facts(facts_v2,'P1')+load_facts(facts_v2,'P2')), "
                                    "default n=100, seed 270129"},
        "names": table,
        "flags": flags,
    }
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    n_empty = sum(1 for n in names if not table[n]["zh"])
    print(f"wrote {out_path} ({os.path.getsize(out_path)} bytes)  names {len(names)}  zh empty {n_empty}  flags {len(flags)}")
    from collections import Counter
    print("flag kinds:", Counter((f["lang"], f["issue"]) for f in flags))
    for n in names[:: max(1, len(names) // 10)][:10]:
        r = table[n]
        print(f"  {n:14s} ru={r['ru']:14s} hi={r['hi']:16s} zh={r['zh']:8s} raw={r['zh_raw']!r}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
