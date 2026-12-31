"""Verify a MANIFEST.json ({"files": {relpath: sha256}} or {relpath: sha256}) in the current directory."""
import hashlib
import json
import sys

m = json.load(open(sys.argv[1], encoding="utf-8"))
files = m.get("files", m) if isinstance(m, dict) else {}
bad = []
for rel, sha in files.items():
    if not isinstance(sha, str) or len(sha) != 64:
        sha = sha.get("sha256") if isinstance(sha, dict) else None
    if not sha:
        continue
    h = hashlib.sha256(open(rel, "rb").read()).hexdigest()
    if h != sha:
        bad.append(rel)
print(f"{len(files)} files, {len(bad)} mismatches", bad[:5])
sys.exit(1 if bad else 0)
