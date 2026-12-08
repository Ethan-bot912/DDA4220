# Champion-style Stage 1 building localization — seed 42

## Experiment card

| Field | Value |
| --- | --- |
| Status | Stage 1 complete; 20/20 epochs |
| Date | 2026-11-29 |
| Role | Building-footprint localization used to initialize Stage 2 |
| Model | Swin-T U-Net, ImageNet1K_V1 encoder |
| Input | Pre-disaster image |
| Seed | 42 |
| Data | 7 disaster events; frozen event-internal 70% / 15% / 15% split |
| Train / validation / sealed test | 104,344 / 22,388 / 22,422 buildings |
| Objective | Dice + focal segmentation loss |
| Selection rule | Highest validation Dice; earlier epoch wins a tie |
| Selected checkpoint | Epoch 19 |
| Sealed test | Not evaluated |

This result is the localization stage that warm-starts both temporal branches
of the champion-style Siamese damage model. It is not a B1 damage
classification result and its Dice cannot be compared directly with B1
Macro-F1.

## Result

| Metric | Value |
| --- | ---: |
| Best validation Dice | **0.933284** |
| Validation Dice at epoch 20 | 0.933257 |
| Validation BCE at the selected epoch | 0.031378 |
| Train Dice at the selected epoch | 0.941981 |
| Training time | 142,829.27 s (39 h 40 min 29 s) |

The model improved from validation Dice 0.909511 at epoch 1 to 0.933284 at
epoch 19. Epoch 20 reached 0.933257, so the best checkpoint remained epoch 19.
The full 20-epoch record is available in [history.jsonl](history.jsonl), and
the machine-readable final record is in [summary.json](summary.json).

## Executed protocol

- Full frozen split: 104,344 training and 22,388 validation buildings.
- Input crop: 448 pixels with 32 pixels of context.
- Swin-T U-Net trained for 20 epochs.
- PyTorch 2.4.0a0 (NVIDIA build), Python 3.10.12, NVIDIA RTX 2080 Ti.
- Stage 1 was not separately evaluated on test. Test is now used only by the frozen Stage 2 final evaluation.
- Stage 2 warm-starts from `localization/best.pt`; Stage 1 does not depend on a
  B1 checkpoint.

## Reproduce

From the repository root:

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONPATH=/124090403/dda_smoke/dda_deps
export TORCH_HOME=/124090403/dda_smoke/torch_cache

python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_localization \
  --config configs/within_event_7events_b2_champion_maskpool_seed42.json \
  --output-dir runs/within_event_7events/b2_champion_maskpool/seed42/localization \
  --device cuda \
  --num-workers 2 \
  --max-open-files 32
```

## Data and artifact identity

- Manifest SHA256:
  `8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c`
- Split-map SHA256:
  `d586b076e99201db7998553f01314e4db05d42b5f2d8b6d1df800a7aaa38d3ce`
- Data-lock SHA256 recorded by the run:
  `3177555c0fa446df65b08bcc4e043fedee8d4e1f103b9da0844732982da66b5f`
- Configuration SHA256:
  `780b05b54bbef41f72d29a4b0ac722ec0e9d55765e5544d9266dbc256f6fb702`

The final server backup was validated with `SHA256SUMS` and stored at:

```text
/124090403/dda_smoke/backups/stage1_seed42_final_20261129_101511
```

Checkpoints, raw imagery, the full manifest, runtime logs, and predictions are
kept on the training machine rather than committed to ordinary Git.

## Files

- [Training configuration](../../../configs/within_event_7events_b2_champion_maskpool_seed42.json)
- [Source implementation](../../../stage_b_damage/swin_t_b2_champion_maskpool/)
- [Final summary](summary.json)
- [20-epoch history](history.jsonl)
- [Source and configuration hashes](SOURCE_SHA256SUMS.txt)
- [Checkpoint hashes](checkpoint_hashes.txt)
