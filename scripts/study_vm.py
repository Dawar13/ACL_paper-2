"""Study v4.2 ("Found but Not Said") per-VM controller. One VM = one ordered job list (instruction §11).

Usage (VM, repo root): python scripts/study_vm.py --vm q7-core --run runs/study/q7-core --max-minutes 140
Laptop dry run on a tiny model: python scripts/study_vm.py --vm q7-core --run <dir> --max-minutes 30 --tiny <model dir>

Outputs in --run: study.json (timeline, per-step status/minutes, every number), pred/<name>.jsonl.gz (rows),
small arrays in <part>/ ; big/ (adapters, checkpoints, deltas, hidden states) stays on the VM (sha256 in study.json);
keep/ holds the copied adapters (T1, T7 on Qwen-7B, <= 50 MB each).
Rules: only non-finite loss or a solver failure stops the VM (HardStop); any other step error is recorded and the
job list continues; every step checks the minutes left (TimeUp -> "not run: time"); cut-list steps are skipped when the
projected time of the never-cut steps that follow would not fit (DECISIONS_LOG 31 Dec, timing rule)."""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import torch  # noqa: E402

from xl.study.common import HardStop, TimeUp  # noqa: E402

MODELS = {   # same pins as scripts/study_download.py
    "q7": ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"),
    "l8": ("meta-llama/Llama-3.1-8B-Instruct", "0e9e39f249a16976918f6564b8830bc894c89659"),
    "q15": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "q14": ("Qwen/Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"),
    "mistral": ("mistralai/Mistral-7B-Instruct-v0.3", "c170c708c41dac9275d15a8fff4eca08d52bab71"),
    "q7base": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796"),
    "l8base": ("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"),
}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_dir(d):
    out = {}
    for r, _, fs in os.walk(d):
        for f in sorted(fs):
            p = os.path.join(r, f)
            out[os.path.relpath(p, d).replace("\\", "/")] = sha_file(p)
    return out


class Run:
    def __init__(self, a):
        self.a, self.t0 = a, time.time()
        self.dir = a.run
        for sub in ("pred", "big", "keep"):
            os.makedirs(os.path.join(self.dir, sub), exist_ok=True)
        self.out = {"vm": a.vm, "status": "RUNNING", "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
                    "max_minutes": a.max_minutes, "timeline": [], "steps": {}, "results": {}, "models": {},
                    "sha256": {}, "cuts": [], "unit_minutes": None}
        if getattr(a, "resume", None):     # restart after a re-plan: keep trained states and finished steps
            old = json.load(open(a.resume, encoding="utf-8"))
            for k in ("states", "sha256", "unit_minutes", "timing_rule", "t9_factor", "results", "models", "cuts"):
                if k in old:
                    self.out[k] = old[k]
            self.out["steps"] = {n: dict(v, resumed=True) for n, v in old.get("steps", {}).items()
                                 if v.get("status") == "done"}
            self.out["timeline"] = old.get("timeline", []) + [{"t_min": 0, "what": f"RESUMED from {a.resume}"}]
            self.out["resumed_from"] = {"file": a.resume, "started": old.get("started"),
                                        "steps_done": sorted(self.out["steps"])}
        self.save()

    def left(self):
        return self.a.max_minutes - (time.time() - self.t0) / 60

    def mark(self, what):
        t = round((time.time() - self.t0) / 60, 2)
        self.out["timeline"].append({"t_min": t, "what": str(what)[:500]})
        print(f"[{time.strftime('%H:%M:%S')}] {t:7.1f} min  {what}", flush=True)
        self.save()

    def save(self):
        tmp = os.path.join(self.dir, "study.json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.out, fh, indent=1, ensure_ascii=False, default=lambda o: f"<{type(o).__name__}>")
        os.replace(tmp, os.path.join(self.dir, "study.json"))

    def put(self, path, value):
        d = self.out["results"]
        for k in path[:-1]:
            d = d.setdefault(k, {})
        d[path[-1]] = value
        self.save()

    def dump(self, name, rows, **tags):
        p = os.path.join(self.dir, "pred", f"{name}.jsonl.gz")
        with gzip.open(p, "at", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps({**tags, **r}, ensure_ascii=False, default=float) + "\n")


class Step:
    """name, fn(Rn, S) -> dict|None, est = estimated minutes (in units of the measured T1 P1-A + Core time when unit=True),
    cut = cut-list rank (None = never cut)."""

    def __init__(self, name, fn, est=5.0, unit=False, cut=None, model=None):
        self.name, self.fn, self.est, self.unit, self.cut, self.model = name, fn, est, unit, cut, model

    def minutes(self, Rn):
        u = Rn.out.get("unit_minutes")
        return self.est * (u if (self.unit and u) else (8.0 if self.unit else 1.0))


def run_steps(Rn, steps, sessions):
    """Run the job list in order. Cut-list steps are skipped when the never-cut steps after them would no longer fit."""
    def done(s):
        return Rn.out["steps"].get(s.name, {}).get("status") == "done"
    for i, st in enumerate(steps):
        if done(st):
            continue                       # finished before a resume
        rest_never = sum(s.minutes(Rn) for s in steps[i + 1:] if s.cut is None and not done(s))
        if st.cut is not None and Rn.left() < st.minutes(Rn) + rest_never + 3:
            Rn.out["cuts"].append({"step": st.name, "cut_rank": st.cut, "left": round(Rn.left(), 1),
                                   "need": round(st.minutes(Rn) + rest_never, 1)})
            Rn.out["steps"][st.name] = {"status": "cut (cut list, projected time)"}
            Rn.mark(f"CUT {st.name} (cut-list rank {st.cut}; left {Rn.left():.0f} min, need {st.minutes(Rn) + rest_never:.0f})")
            continue
        if Rn.left() < 2:
            Rn.out["steps"][st.name] = {"status": "not run: time"}
            continue
        t = time.time()
        Rn.mark(f"START {st.name}")
        try:
            S = sessions.get(st.model) if st.model else None
            res = st.fn(Rn, S)
            if res is not None:
                Rn.put([st.name], res)
            Rn.out["steps"][st.name] = {"status": "done", "minutes": round((time.time() - t) / 60, 2)}
        except TimeUp as e:
            Rn.out["steps"][st.name] = {"status": f"not run: time ({e})", "minutes": round((time.time() - t) / 60, 2)}
        except HardStop as e:
            Rn.out["steps"][st.name] = {"status": f"HARD STOP: {e!r}", "traceback": traceback.format_exc()[-3000:]}
            Rn.mark(f"HARD STOP in {st.name}: {e!r}")
            raise
        except Exception as e:  # noqa: BLE001 -- recorded; the job list continues
            Rn.out["steps"][st.name] = {"status": f"error: {e!r}"[:400], "traceback": traceback.format_exc()[-4000:],
                                        "minutes": round((time.time() - t) / 60, 2)}
        Rn.mark(f"END {st.name}: {Rn.out['steps'][st.name]['status'][:200]}")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------- sessions (one loaded parent model at a time)
class Sessions:
    def __init__(self, Rn, tiny=None):
        self.Rn, self.tiny, self.S, self.key = Rn, tiny, None, None

    def wait_model(self, key, timeout_min=40):
        if self.tiny:
            return self.tiny
        p = os.path.join("runs", "study", "models", f"{key}.done")
        t = time.time()
        while not os.path.exists(p):
            if (time.time() - t) / 60 > timeout_min or self.Rn.left() < 3:
                raise TimeUp(f"model {key} not downloaded")
            time.sleep(10)
        d = json.load(open(p))
        if not d.get("ok"):
            raise RuntimeError(f"download of {key} failed")
        self.Rn.out["models"][key] = {"id": d["id"], "revision": d["revision"], "download_min": d["minutes"]}
        return d["path"]

    def get(self, key):
        if self.key == key:
            return self.S
        self.drop()
        import session_build as SB   # scripts/session_build.py (study session: assets, facts, native, flores)
        path = self.wait_model(key)
        self.S = SB.build(self.Rn, key, path, tiny=bool(self.tiny))
        self.key = key
        return self.S

    def drop(self):
        if self.S is not None:
            self.S["clear"]()
        self.S, self.key = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vm", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-minutes", type=float, required=True)
    ap.add_argument("--tiny", default=None, help="laptop dry run: path of a tiny model used for every model key")
    ap.add_argument("--only", default=None, help="comma list of step names (dry runs)")
    ap.add_argument("--resume", default=None, help="an earlier study.json: keep its trained states and finished steps")
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    import study_jobs as J   # scripts/study_jobs.py: the per-VM job lists
    Rn = Run(a)
    sessions = Sessions(Rn, tiny=a.tiny)
    status = "DONE"
    try:
        steps = J.plan(a.vm, Rn, tiny=bool(a.tiny))
        if a.only:
            keep = set(a.only.split(","))
            steps = [s for s in steps if s.name in keep]
        Rn.out["plan"] = [{"name": s.name, "est_min": round(s.minutes(Rn), 1), "cut": s.cut, "model": s.model} for s in steps]
        run_steps(Rn, steps, sessions)
    except HardStop as e:
        status = f"HARD STOP: {e!r}"
    except Exception as e:  # noqa: BLE001
        Rn.out["fatal"] = traceback.format_exc()[-4000:]
        status = f"ERROR: {e!r}"
    sessions.drop()
    keep = os.path.join(Rn.dir, "keep")
    Rn.out["sha256"]["keep"] = sha_dir(keep)
    Rn.out["status"] = status
    Rn.out["minutes"] = round((time.time() - Rn.t0) / 60, 2)
    Rn.save()
    with open(os.path.join(Rn.dir, "status.txt"), "w") as fh:
        fh.write(status + "\n")


if __name__ == "__main__":
    main()
