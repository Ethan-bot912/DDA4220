# Champion-style Stage 2 damage classification — seed 42

## Experiment card

| Field | Value |
| --- | --- |
| Status | Complete; early stopped after 8/20 epochs |
| Date | 2026-12-01 |
| Role | Champion-inspired B2 damage classification |
| Model | Shared-weight Siamese Swin-T U-Net with late decoder fusion |
| Inputs | Pre- and post-disaster images |
| Seed | 42 |
| Data | 7 events; frozen event-internal 70% / 15% / 15% split |
| Train / validation / sealed test | 104,344 / 22,388 / 22,422 buildings |
| Initialization | Stage 1 localization checkpoint copied to both temporal branches |
| Primary metric | Macro-F1 over `minor`, `major`, and `destroyed` |
| Selected epoch | 1 |
| Sealed test | Not evaluated |

## Result

| Metric | Epoch 1 |
| --- | ---: |
| Accuracy | 57.5085% |
| All-class Macro-F1 | 0.182557 |
| Damage-only Macro-F1 | **0.000000** |
| Binary-damage F1 | 0.000000 |
| Balanced accuracy | 0.250000 |
| Localization mask Dice | 0.930643 |

The validation classifier predicted `no_damage` for every one of the 22,388
buildings in every epoch. The confusion matrix at the selected epoch is:

```text
                    predicted
true no_damage     12875
true minor          4551
true major          3149
true destroyed      1813
```

All non-`no_damage` rows are classified as `no_damage`. Accuracy is therefore
equal to the `no_damage` majority fraction, while recall for every damaged
class remains zero.

## Training history

| Epoch | Seconds | Accuracy | All-class Macro-F1 | Damage-only Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12,159.80 | 0.575085 | 0.182557 | 0 |
| 2 | 12,244.70 | 0.575085 | 0.182557 | 0 |
| 3 | 12,239.90 | 0.575085 | 0.182557 | 0 |
| 4 | 12,394.90 | 0.575085 | 0.182557 | 0 |
| 5 | 12,404.20 | 0.575085 | 0.182557 | 0 |
| 6 | 12,337.80 | 0.575085 | 0.182557 | 0 |
| 7 | 12,325.70 | 0.575085 | 0.182557 | 0 |
| 8 | 12,265.76 | 0.575085 | 0.182557 | 0 |

The per-epoch compute sum is 98,372.72 seconds (27 h 19 m 33 s). The resumed
training session recorded in `training_seconds` covers epochs 4–8 only.

## Interpretation

This run does **not** demonstrate a competitive B2 classifier. The damage heads
collapsed to the majority class despite decreasing training loss. The resulting
damage-only Macro-F1 of 0 means the predeclared success criterion—at least a
2-percentage-point gain over B1 with a positive paired-bootstrap lower
bound—was not met.

The localization mask evaluation remains high because Stage 1 localization is
held fixed. It does not compensate for the damage-classifier collapse.

## Runtime and recovery

Four DataLoader worker OOM failures occurred before training was stable. Final
stability changes were operational only:

- `--max-open-files 4`
- `--max-tasks-per-child 2000`
- `GDAL_CACHEMAX=128`
- `VSI_CACHE=FALSE`
- `MALLOC_ARENA_MAX=1`
- single-threaded OpenMP/MKL/OpenBLAS/NumExpr

The worker iterator is recycled every 2,000 batches. Model architecture, seed,
data split, losses, batch size, optimizer, and epoch budget were not changed.
All failed-attempt logs are retained in the final server backup.

Resume command:

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONPATH=/124090403/dda_smoke/dda_deps
export TORCH_HOME=/124090403/dda_smoke/torch_cache
export GDAL_CACHEMAX=128
export VSI_CACHE=FALSE
export MALLOC_ARENA_MAX=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage \
  --config configs/within_event_7events_b2_champion_maskpool_seed42.json \
  --output-dir runs/within_event_7events/b2_champion_maskpool/seed42/damage/real \
  --intervention real \
  --device cuda \
  --resume \
  --num-workers 2 \
  --max-open-files 4 \
  --max-tasks-per-child 2000
```

## Data and artifact identity

- Manifest SHA256:
  `8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c`
- Split-map SHA256:
  `d586b076e99201db7998553f01314e4db05d42b5f2d8b6d1df800a7aaa38d3ce`
- Stage 1 checkpoint SHA256:
  `9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f`
- Final configuration SHA256:
  `780b05b54bbef41f72d29a4b0ac722ec0e9d55765e5544d9266dbc256f6fb702`

Final backup locations:

```text
HPC:
/124090403/dda_smoke/backups/final_champion_seed42_20261201_003402

Local:
E:\DDA4220-champion-seed42-backups\final_champion_seed42_20261201_003402
```

Both backups were generated with a `SHA256SUMS` manifest. The local copy covers
97 manifest entries and 9.65 GB.

## Files

- [中文完整实验报告](REPORT_ZH.md)
- [Final summary](summary.json)
- [Eight-epoch history](history.jsonl)
- [Source and configuration hashes](SOURCE_SHA256SUMS.txt)
- [Checkpoint hashes](checkpoint_hashes.txt)
- [Training configuration](../../../configs/within_event_7events_b2_champion_maskpool_seed42.json)
- [Source implementation](../../../stage_b_damage/swin_t_b2_champion_maskpool/)
