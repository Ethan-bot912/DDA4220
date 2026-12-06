# Champion 七事件共享 Stage 1 包

## 用途

本包供同一份七事件数据上的 Champion B1/B2 多 seed 实验复用同一个 Stage 1 定位权重，避免重复训练定位阶段。

共享权重：

```text
seed: 42
best epoch: 19
SHA256:
9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f
```

共享数据身份：

```text
manifest SHA256:
8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c

split-map SHA256:
d586b076e99201db7998553f01314e4db05d42b5f2d8b6d1df800a7aaa38d3ce

data-lock SHA256:
3177555c0fa446df65b08bcc4e043fedee8d4e1f103b9da0844732982da66b5f
```

## 约定

Stage 1 固定使用 seed42。Stage 2 仍然分别使用 seed 42、2026、3407：

```text
shared Stage 1 seed = 42
Stage 2 seeds      = 42, 2026, 3407
```

不能把三个 Stage 2 配置的 `seed` 全部改成42。每个 Stage 2 配置必须保留自己的 seed，才能实际改变 data sampler、augmentation 和 dropout 随机流。

报告中必须明确：

```text
Stage 1 固定为 seed42；
多 seed 方差只描述 Stage 2；
该设计用于节省定位阶段训练时间。
```

## 文件结构

```text
champion_seed42_shared_stage1/
  localization/
    best.pt
  dataset/
    manifest_classification.csv
    split_map.csv
    split_report.json
    data_lock.json
  configs/
    within_event_7events_b2_champion_maskpool_seed42.json
    within_event_7events_b2_champion_maskpool_seed2026.json
    within_event_7events_b2_champion_maskpool_seed3407.json
    within_event_7events_b1_champion_zero_pre_seed42.json
    within_event_7events_b1_champion_zero_pre_seed2026.json
    within_event_7events_b1_champion_zero_pre_seed3407.json
  SHA256SUMS.txt
  README_ZH.md
```

## 使用

先验证：

```powershell
Get-FileHash localization/best.pt -Algorithm SHA256
Get-FileHash dataset/manifest_classification.csv -Algorithm SHA256
```

两个值必须与本文顶部一致。

B2 使用 `real`：

```bash
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage \
  --config configs/within_event_7events_b2_champion_maskpool_seed2026.json \
  --stage1-checkpoint localization/best.pt \
  --intervention real \
  --device cuda \
  --num-workers 2 \
  --max-open-files 4 \
  --max-tasks-per-child 2000
```

B1 使用 `zero_pre`：

```bash
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage \
  --config configs/within_event_7events_b1_champion_zero_pre_seed2026.json \
  --stage1-checkpoint localization/best.pt \
  --intervention zero_pre \
  --device cuda \
  --num-workers 2 \
  --max-open-files 4 \
  --max-tasks-per-child 2000
```

只运行 Stage 2 damage；不要运行 `run_champion.py --stage all`，否则会尝试为 seed2026 或 seed3407 另行训练 Stage 1。

训练代码会检查 Stage 1 checkpoint 内的 manifest SHA 是否与当前配置一致。不一致时不得绕过。

## 发布边界

`best.pt` 和完整 manifest 不提交普通 Git。将整个包放到 GitHub Release、学校共享存储或受控对象存储；GitHub 仓库只保留配置、文档与 SHA256。
