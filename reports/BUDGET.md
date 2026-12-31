# BUDGET: Found but Not Said study (billed H200 minutes, creation to deletion)

Budget (user, 31 Dec 2026): 15 H200-hours plus a 5-hour buffer; the user chose to use the buffer after the geo2 incident.
Hard limit for the study: 20 H200-hours (1,200 billed minutes).

| VM | Instance | Created (UTC) | Cap (min) | Billed (min) | Work done | Status |
|---|---|---|---|---|---|---|
| assets | 645121 | 31 Dec | 30 | 32 | NLLB assets 4.9 min, Chua corpus 21 min | deleted |
| geo | 645138 | 31 Dec | 40 | 34 | Part G, 7 models | deleted |
| geo2 | 645167 | 03:08 | 30 | 461 | Part G rerun (Qwen, sink fix), about 18 min of work; idle 03:26–10:49 while the laptop was thermally hibernated | deleted |
| q7-core | 645695 | 11:20 | 150 | | | running |
| l8-core | 645697 | 11:21 | 140 | | | running |
| q7-abl | 645699 | 11:21 | 125 | | | running |
| l8-abl | 645702 | 11:22 | 100 | | | running |
| c-edit | 645704 | 11:22 | 100 | | | running |
| breadth | 645705 | 11:22 | 40 | | | running |

Spent before the six main VMs: 527 min (8.8 H200-h). Caps of the six: 655 min; with copying, at most about 673 min (11.2 H200-h).

Per-job minutes are in each VM's study.json (timeline and timing_rule) and are added here when the VMs finish.
