# 7-event event-internal B2 champion-style mask-pooling plan

This directory freezes the champion-style temporal experiment before implementation or training.

The experiment adapts the public xView2 first-place design to the existing building-level manifest:

- stage 1 pre-image building localization;
- shared-weight pre/post Siamese Swin-T encoder and decoder;
- late fusion of `f_pre`, `f_post`, and `abs(f_post - f_pre)`;
- predicted pre-localization mask for building-level masked pooling;
- four-class, binary-damage, and ordinal damage heads.

The complete frozen configuration is [`configs/within_event_7events_b2_champion_maskpool_v1.json`](../../../configs/within_event_7events_b2_champion_maskpool_v1.json). The design rationale and leakage rules are in [`docs/expanded_experiment/CHAMPION_STYLE_SIAMESE_MASKPOOL_PLAN.md`](../../../docs/expanded_experiment/CHAMPION_STYLE_SIAMESE_MASKPOOL_PLAN.md).

## Status

`planned_requires_new_entrypoint`. The current `swin_t_b2_optimized_v2` runner does not implement the decoder, localization-mask target, or masked pooling required here. This commit publishes the protocol and configuration only; it contains no result, checkpoint, prediction table, raw image, or sealed-test evaluation.

## Frozen data contract

| Field | Value |
| --- | --- |
| Manifest | `dataset/within_event_7events/manifest_classification.csv` |
| Manifest SHA256 | `8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c` |
| Train / Val / sealed test | 104,344 / 22,388 / 22,422 |
| Seeds | 42 / 2026 / 3407 |
| Test evaluation | `false` |

## Required implementation checks

1. Verify building-mask targets are train-only and that validation/test use predicted pre-localization masks.
2. Verify both temporal branches share weights and receive the stage-1 localization initialization.
3. Verify the decoder fusion exposes `f_pre`, `f_post`, and `abs(f_post-f_pre)` before pooling.
4. Run zero-pre and shuffled-pre interventions before any sealed-test evaluation.
5. Report damaged-only Macro-F1, pooled Macro-F1, event-macro F1, per-class F1, and tile-clustered bootstrap intervals.
