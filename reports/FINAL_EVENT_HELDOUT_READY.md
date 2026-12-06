# Final event-held-out Champion handoff

The final handoff is defined in [`docs/expanded_experiment/FINAL_EVENT_HELDOUT_CHAMPION_PLAN_ZH.md`](../docs/expanded_experiment/FINAL_EVENT_HELDOUT_CHAMPION_PLAN_ZH.md).

| Item | Frozen value |
|---|---|
| Events | 19 total; 15 train/validation events, 4 sealed test events |
| Test events | `guatemala-volcano`, `joplin-tornado`, `portugal-wildfire`, `sunda-tsunami` |
| Train / val / test | 286,477 / 72,665 / 52,215 buildings |
| Final manifest SHA256 | `0e4dcc5a16aa9d046b56e34a1e5ec6831e33a2ab936b17ffc3df57d58fbab1a4` |
| Split map SHA256 | `34226994a5bb8235d59230a6a1ae3c6b8a5fcadb639572339f5aa9ef7df7e8ab` |
| Models | Champion B2 seeds 42/2026/3407; Champion B1 `zero_pre` seeds 42/2026/3407 |
| Test status | Not evaluated by this handoff; evaluate only after all checkpoints are frozen |

Configs:

- `configs/final_event_holdout_19_b2_champion_maskpool_seed42.json`
- `configs/final_event_holdout_19_b2_champion_maskpool_seed2026.json`
- `configs/final_event_holdout_19_b2_champion_maskpool_seed3407.json`
- `configs/final_event_holdout_19_b1_champion_zero_pre_seed42.json`
- `configs/final_event_holdout_19_b1_champion_zero_pre_seed2026.json`
- `configs/final_event_holdout_19_b1_champion_zero_pre_seed3407.json`

The generated manifest is intentionally local and ignored by Git. Recreate it with `python tools/build_final_event_holdout.py` and verify `split_report.json` before training.
