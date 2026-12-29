#!/usr/bin/env bash
# One-off (27 Dec): swap in a reordered orchestrator without disturbing world writes that are already running.
# 1) stop only the orchestrator process (its child write_smf jobs keep running, reparented to init);
# 2) wait for every running write_smf job to exit; verify its log ends with "saved <out>" and the file exists;
# 3) write the done-marker the orchestrator would have written (marked "adopted");
# 4) relaunch the orchestrator, which skips done jobs and logs the eval-world checksums at once.
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
LOG=runs/phase1_gpu.log
OPID=$(pgrep -f "^python scripts/phase1_gpu.py" || true)
[ -n "$OPID" ] && kill "$OPID" && echo "stopped orchestrator $OPID" | tee -a "$LOG"
while pgrep -f "python -m wo.train.write_smf" >/dev/null; do sleep 10; done
python - <<'EOF'
import glob, json, os, subprocess, time
git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
now = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
for lg in sorted(glob.glob("runs/logs/world_*.log")):
    name = os.path.basename(lg)[:-4].replace("calibk", "calib#")
    marker = f"runs/done/{os.path.basename(lg)[:-4]}.json"
    if os.path.exists(marker):
        continue
    lines = open(lg, encoding="utf-8").read().splitlines()
    argv = lines[0].split(" -m ", 1)[1].split()
    out = argv[argv.index("--out") + 1]
    ok = any(l.startswith(f"saved {out}") for l in lines) and os.path.exists(out)
    msg = f"- {now} | `{name}` | {'adopted after orchestrator swap' if ok else 'FAILED (adoption check)'} | git {git}"
    open("reports/runlog.md", "a", encoding="utf-8").write(msg + "\n")
    print(msg, flush=True)
    if ok:
        json.dump({"name": name, "argv": argv, "git": git, "finished": now, "adopted": True}, open(marker, "w"), indent=1)
EOF
echo "=== relaunch $(date -u) (critical-path order, no YELLOW round; adopted worlds) ===" >> "$LOG"
export HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
exec python scripts/phase1_gpu.py --max_par 12 --no_yellow_round >> "$LOG" 2>&1
