# xl — protocol v2 kit (ACL 2027, cross-lingual factual updates)

Dry run is the default. GPU stages need `--execute` and `--max-minutes` within the cap.

```bash
python -m xl.run prepare --data data          # CPU once: splits, Belebele, OPUS-100, asset checks, manifest
python -m xl.run test                          # 12 CPU tests
python -m xl.run simulate                      # every gate path; SYNTHETIC figures
python -m xl.run profile --max-minutes 10 --execute
python -m xl.run stage1  --max-minutes 75  --execute   # LoRA + full FT  -> Gate A (two-writer)
python -m xl.run stage2  --max-minutes 30  --execute   # adapter writer  -> Gate A (broad / two-writer)
python -m xl.run stage3  --max-minutes 105 --execute   # readers + cross-method -> Gate B
python -m xl.run report                        # REPORT.md, figures, parquet
```

Outputs (runs/xl_v2/): decisions.json, writers.json, recipes.json, stage3_*.json, predictions.jsonl/.parquet,
generations.jsonl, events.jsonl, cost.csv, forecast.json, REPORT.md, figures/. Jobs resume only from DONE.json.
Needs in data/: labels.json, templates_de.json, templates_ru.json, templates_hi.json (Phase 1 assets).
See ../../PROTOCOL_v2.md for the science, gates and rules.
