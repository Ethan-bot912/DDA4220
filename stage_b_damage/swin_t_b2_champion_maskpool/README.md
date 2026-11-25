# Champion-style crop-level Siamese mask pooling

This package implements the seed42 pilot of the frozen
`CHAMPION_STYLE_SIAMESE_MASKPOOL_PLAN.md` on the existing building-crop
manifest.

It is intentionally described as champion-inspired rather than a literal
replication of the full-tile xView2 winner. Crop selection still depends on
manifest buildings; there is no tile-level building detector.

## Stages

1. `train_localization.py`: pre-image Swin-T U-Net segmentation with
   Dice + focal loss and validation-mask Dice checkpoint selection.
2. `train_damage.py`: shared-weight pre/post Swin-T encoder-decoder, late
   fusion of `f_pre`, `f_post`, and `abs(f_post-f_pre)`, predicted-mask
   pooling, and four-class/binary/ordinal heads.
3. `run_champion.py`: runs the matched B1 baseline, stage 1, and stage 2 in
   sequence.

The validation checkpoint score is the macro-F1 of `minor`, `major`, and
`destroyed`; `no_damage` rows remain in the confusion matrix, so their
misclassification contributes false positives/negatives. Full four-class
Macro-F1 is the tie-breaker and earlier epochs win ties.
