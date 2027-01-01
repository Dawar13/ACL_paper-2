# BUDGET: Found but Not Said study (billed H200 minutes, creation to deletion)

Budget (user, 31 Dec 2026): 15 H200-hours plus a 5-hour buffer; the user chose to use the buffer after the geo2 incident.
Hard limit for the study: 20 H200-hours (1,200 billed minutes).

| VM | Instance | Created (UTC) | Cap (min) | Billed (min) | Work done | Status |
|---|---|---|---|---|---|---|
| assets | 645121 | 31 Dec | 30 | 32 | NLLB assets 4.9 min, Chua corpus 21 min | deleted |
| geo | 645138 | 31 Dec | 40 | 34 | Part G, 7 models | deleted |
| geo2 | 645167 | 03:08 | 30 | 461 | Part G rerun (Qwen, sink fix), about 18 min of work; idle 03:26–10:49 while the laptop was thermally hibernated | deleted |
| q7-core | 645695 | 11:17 | 150 → 172 | 164 | T1 (P1+P2), T7 P1-A, native control (rule v2 + H2), Full parent, teacher Core, Full T1, M1+M2 and M4/M6/M8 for T1, M7 overlap; not run: M:T7, M10, parent/teacher mechanism | deleted |
| l8-core | 645697 | 11:17 | 140 → 165 | 157 | T1 (P1+P2), T7 P1-A, native control (rule v2 + H2), Full parent, teacher Core, Full T1, M1+M2 for T1, M7 overlap; not run: M4/M6/M8 for T1, M:T7, M10 | deleted |
| q7-abl | 645699 | 11:18 | 125 | 108 | T4, T5, T12a, T12b, T14, T9a–c, T8 P1, T10 P1 + mechanism; T11 P1 CUDA OOM; ended at 13:04 on deferred steps | deleted |
| l8-abl | 645702 | 11:18 | 100 | 95 | T4, T5, T12a, T12b, F9, mechanism, C2 arms; DONE with rank-6 cuts | deleted |
| c-edit | 645704 | 11:18 | 100 | 97 | C2 MEMIT / AlphaEdit / FT-EN / translate-train (Qwen, Llama), self-translate, second-seed T1 and T7 | deleted |
| breadth | 645705 | 11:19 | 40 | 20 | none: every Mistral step failed (end-of-turn token bug, since fixed); ended at 11:38 | deleted |

Spent before the six main VMs: 527 min (8.8 H200-h). Six main VMs: 641 min (10.7 H200-h).

**Total billed: 1,168 min = 19.47 H200-hours** (limit 20). Of these, about 443 min (7.4 H200-h) were idle on geo2 while the laptop was thermally hibernated. Every instance is deleted and its billing confirmed stopped (14:02 UTC). Copied to the laptop: 337 MB of archives, sha256 verified (cap about 350 MB, raised by the user).

Per-job minutes are in each VM's study.json (timeline and timing_rule) and are added here when the VMs finish.

## Part D (owner instruction v5): new budget, 7.0 planned / 8.5 hard-cap H200-hours (510 billed minutes)

Separate from the 20 hours above. Caps are billed minutes from creation; the laptop guard copies and deletes at the cap (or when the chain finishes); each VM's watchdog pauses it 15 min after the cap, 15 min after its chain finishes, or after 10 min without a guard heartbeat.

| VM | Instance | Created (UTC, 31 Dec) | Cap (min) | Billed (min) | Work done | Status |
|---|---|---|---|---|---|---|
| vq-a | 646155 → 646245 | 20:15 | 138 | 118 + 11 = 129 | all 26 steps (D2, D4, M10, M:T7/T3, M7, M9) | deleted 23:07:43 (after resume + copy) |
| vl-a | 646157 → 646246 | 20:16 | 140 | 120 + 52 = 172 | all 28 steps: D2, D4, M10, M:T1/T7/T3, M7, M7abl; then Llama C2 MEMIT, AlphaEdit, parent/teacher (c-edit plan steps) | paused 23:48 UTC (copied, sha256 OK); deleted on the owner's go-ahead, 1 Jan 2027 |
| vq-b | 646159 | 20:15 | 112 | 104 | D6, D3, D7, R12, Qwen-1.5B, Qwen-14B T1 | deleted 22:00:14 |
| vl-b | 646160 | 20:16 | 102 | 89 | D6, D3, D7, R12, Llama C2 FT-EN/TT rerun, Mistral T1 P1-A | deleted ~21:50 |

**Hibernation, 31 Dec 22:06:31 → 22:47:29 UTC** (Windows critical thermal event). The laptop guards stopped; each VM's
watchdog paused its VM after 10 minutes without a heartbeat (vq-a 22:13:27, vl-a 22:16:31), so GPU billing stopped.
**Part D total: 89 + 104 + 129 + 172 = 494 billed minutes = 8.23 H200-hours (cap 510 = 8.5).** Not run for budget: Llama M9; Mistral T1 P1-B and T7; Qwen-14B T7 and mechanism.

Resuming gives a paused instance a **new id** (vq-a → 646245, vl-a → 646246). Billed time counts creation → pause, plus
resume → delete. Paused time is storage only.

Caps total 492 min; with about 3 min of copying per VM after its cap, at most about 505 billed minutes (≤ 510).

## v7 (owner instruction v7, FINAL): hard cap 3.0 H200-hours (180 billed minutes), one VM

| VM | Instance | Billed (min) | Work done | Status |
|---|---|---|---|---|
| st-v7 | 646376 (created 03:10:41 UTC, 1 Jan) | 35 | Llama G-in, native selection, adapter import, E1 (T1, T7, parent-native) | paused 03:45:41 by the VM watchdog (laptop slept on critical battery, 03:35:51 to 03:54:25); no billing while paused |
| st-v7 | 646390 (the same VM resumed 03:57:55) | 110 | Llama B1, B5; all of Qwen (E1, B1, B5); Llama E2, B2, B4; Tier 2: Mistral T1 world B, Qwen B4, Qwen B2; M1 for every B arm | finished 05:46; copied (study_v7.tgz, 15.1 MB, sha256 OK); deleted 05:48:21; gone from `jl list` 05:48:53 |

**v7 total: 35 + 110 = 145 billed minutes = 2.42 H200-hours (cap 180 = 3.0).** Nothing was cut. Idle GPU time inside the 145:
about 14 minutes waiting for the Llama adapter upload (the laptop uploads at about 0.36 MB/s), and the Qwen adapter
upload failed twice during the battery sleep, so the Qwen saved adapters were re-uploaded in the background after the
resume. Three stops held the cap: the controller deadline, the laptop guard's delete, and the VM watchdog (5-minute grace).
