"""Run context: lock, time cap watchdog, job ids, cost log, JSON/parquet outputs."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import socket
import subprocess
import threading
import time
from typing import Any, Dict, Optional

from . import config as C


def code_hash(root: str) -> str:
    h = hashlib.sha256()
    for dp, _, fs in sorted(os.walk(os.path.join(root, "xl"))):
        for f in sorted(fs):
            if f.endswith(".py"):
                h.update(open(os.path.join(dp, f), "rb").read())
    return h.hexdigest()[:12]


def atomic_json(path: str, obj) -> None:
    """Write JSON so a reader (or a kill mid-write) never sees a truncated file."""
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(tmp, path)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class Lock:
    def __init__(self, path: str):
        self.path = path

    def __enter__(self):
        if os.path.exists(self.path):
            try:
                info = json.load(open(self.path))
            except (ValueError, OSError):
                info = {}                    # empty or corrupt lock (e.g. killed mid-write): stale
            if info.get("pid") and info.get("host") == socket.gethostname() and _alive(info["pid"]):
                raise RuntimeError(f"another controller is running (pid {info['pid']}); refusing to start a second one")
            os.remove(self.path)             # stale lock from a dead process
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "t": time.time()}).encode())
        os.close(fd)
        return self

    def __exit__(self, *a):
        if os.path.exists(self.path):
            os.remove(self.path)


class Ctx:
    def __init__(self, run_dir: str, data_dir: str, stage: str, cap_min: float, execute: bool, root: str):
        self.run_dir, self.data_dir, self.stage, self.cap, self.execute, self.root = run_dir, data_dir, stage, cap_min, execute, root
        os.makedirs(run_dir, exist_ok=True)
        self.t0 = time.time()
        self.code = code_hash(root)
        self._stop = threading.Event()
        self.shutdown_cmd = os.environ.get("XL_SHUTDOWN_CMD")   # e.g. the provider's stop-instance command
        self.shutdown_after = False                              # set by run.py from --shutdown-after

    # ---- time cap ----
    def minutes(self) -> float:
        return (time.time() - self.t0) / 60

    def remaining(self) -> float:
        return self.cap - self.minutes()

    def should_stop(self) -> bool:
        if self.remaining() <= C.SHUTDOWN_RESERVE_MIN:
            self._stop.set()
        return self._stop.is_set()

    def start_watchdog(self):
        """Hard stop at the cap (the soft stop already keeps SHUTDOWN_RESERVE_MIN in reserve): write INCOMPLETE for this
        stage's own gate (A for stage1/stage2, B for stage3) and exit the process."""
        def run():
            while True:
                time.sleep(10)
                if self.remaining() <= 0:
                    self.log_event("watchdog", {"msg": "hard cap reached; exiting"})
                    from .gates import write_decisions
                    write_decisions(self.run_dir, f"{self.stage}_watchdog", {"status": "INCOMPLETE", "reason": "time cap"})
                    gate = {"stage1": "A", "stage2": "A", "stage3": "B"}.get(self.stage)
                    if gate:
                        write_decisions(self.run_dir, gate, {"status": "INCOMPLETE", "reason": f"{self.stage} hard time cap"})
                    lock = os.path.join(self.run_dir, "LOCK")
                    if os.path.exists(lock):
                        os.remove(lock)
                    if self.shutdown_after:
                        self.shutdown()
                    os._exit(3)
        threading.Thread(target=run, daemon=True).start()

    def shutdown(self):
        if self.shutdown_cmd:
            self.log_event("shutdown", {"cmd": self.shutdown_cmd})
            subprocess.Popen(self.shutdown_cmd, shell=True)

    # ---- jobs & outputs ----
    def job_dir(self, name: str, cfg: Dict[str, Any], code: Optional[str] = None) -> str:
        """code: look a job up under an earlier session's code hash (reuse of recorded results; never retrained there)."""
        jid = hashlib.sha256(json.dumps({"name": name, "cfg": cfg, "code": code or self.code}, sort_keys=True, default=str).encode()).hexdigest()[:10]
        d = os.path.join(self.run_dir, "jobs", f"{name}__{jid}")
        os.makedirs(d, exist_ok=True)
        return d

    @staticmethod
    def done(d: str) -> Optional[Dict]:
        p = os.path.join(d, "DONE.json")
        return json.load(open(p)) if os.path.exists(p) else None

    @staticmethod
    def mark_done(d: str, payload: Dict):
        tmp = os.path.join(d, "DONE.json.tmp")
        json.dump(payload, open(tmp, "w"), indent=1, default=str)
        os.replace(tmp, os.path.join(d, "DONE.json"))

    def save(self, name: str, obj):
        atomic_json(os.path.join(self.run_dir, name), obj)

    def append_rows(self, name: str, rows, extra: Dict):
        """Append prediction rows (jsonl; exported to parquet by the report step)."""
        with open(os.path.join(self.run_dir, name), "a") as f:
            for r in rows:
                f.write(json.dumps({**extra, **r}, ensure_ascii=False, default=str) + "\n")

    def log_event(self, kind: str, payload: Dict):
        with open(os.path.join(self.run_dir, "events.jsonl"), "a") as f:
            f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "stage": self.stage, "kind": kind, **payload}, default=str) + "\n")
        print(f"[{time.strftime('%H:%M:%S')}] {self.stage} {kind}: {json.dumps(payload, default=str)[:300]}", flush=True)

    def cost(self, job: str, minutes: float, extra: Optional[Dict] = None):
        path = os.path.join(self.run_dir, "cost.csv")
        new = not os.path.exists(path)
        import torch
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["stage", "job", "wall_min", "peak_gpu_gb", "extra"])
            w.writerow([self.stage, job, round(minutes, 2), round(peak, 2), json.dumps(extra or {})])
