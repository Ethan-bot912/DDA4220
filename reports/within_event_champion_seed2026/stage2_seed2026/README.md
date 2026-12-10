# B2 Champion（real pre/post）— 七事件 seed2026 / attempt01

## 运行身份

| 字段 | 值 |
| --- | --- |
| experiment_id | `within_event_7events_b2_champion_maskpool_seed2026_v1` |
| 阶段 / 干预 | Stage 2 damage / `real`，实际输入 pre + post |
| seed | 2026 |
| 状态 | 完成（早停），11/20 轮，best epoch 6 |
| 配置 | [configs/within_event_7events_b2_champion_maskpool_seed2026.json](../../../configs/within_event_7events_b2_champion_maskpool_seed2026.json)，执行时字节来自 `15d3960` |
| 配置文件 SHA256 | `85c5f618b8268917c973ffb711405ae417bdfb42a0c18d83c4f0c424add7b56f` |
| canonical config SHA256 | `d2f690fb36c045fa34795a00cb20fb30013f2979a264fe93e10fbf7951870a49` |
| manifest SHA256 | `8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c` |
| Stage-1 权重 | [共享 Release](https://github.com/Ethan-bot912/DDA4220/releases/tag/champion-seven-event-shared-stage1-20261206) 中的 seed42 定位 checkpoint，SHA256 `9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f`，epoch 19 |
| Stage-1 canonical config | `039ef82c27ef78839d2442a95742f980de6ab3cc5982d13526d1127f8dfcd704` |
| warm start | 加载 247 tensors，新增 21 tensors |
| 训练 / 验证行数 | 104,344 / 22,388 |
| 类别计数（train） | no_damage 60,091 / minor 21,215 / major 14,602 / destroyed 8,436 |
| 类别权重 | 0.4116 / 0.8532 / 1.1082 / 1.6270 |
| 硬件 | NVIDIA GeForce RTX 2080 Ti 11 GB，单卡 |
| 软件 | Python 3.10.12，torch 2.4.0a0（NVIDIA 24.06），CUDA 12.5，numpy 1.24.4，rasterio 1.4.3 |
| 运行设置 | `--num-workers 2 --max-open-files 4 --max-tasks-per-child 2000`，CUDA，AMP |
| 总训练时长 | 140,908.8915 s，约 39.14 h |
| sealed test | 未评估，`test_evaluated=false` |
| 远端输出 | `/124090006/dda4220_b2_seed2026_20261207/runs/formal` |

训练和验证影像路径在最终检查中均可读。train 有 104,344 行、七个事件、3,698 个唯一路径，缺失数为 0。val 有 22,388 行、七个事件、346 个唯一路径，缺失数为 0。

配置中的 `controls` 与 `intervention_controls` 是运行前控制清单。本次实际只执行 `intervention=real`。

## 逐轮验证记录

指标为 val（22,388 栋）。选点指标是 damaged-only Macro-F1。

| epoch | damaged-only F1 | four-class F1 | accuracy | balanced acc | 单轮小时 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.576600 | 0.626184 | 0.664686 | 0.665412 | 3.571 |
| 2 | 0.672536 | 0.720135 | 0.766616 | 0.737642 | 3.550 |
| 3 | 0.697227 | 0.742961 | 0.788771 | 0.753832 | 3.546 |
| 4 | 0.694281 | 0.741525 | 0.789351 | 0.755129 | 3.563 |
| 5 | 0.701330 | 0.747127 | 0.793237 | 0.758212 | 3.555 |
| **6** | **0.704811** | **0.750193** | **0.795292** | **0.760873** | 3.559 |
| 7 | 0.701092 | 0.747471 | 0.794622 | 0.758921 | 3.562 |
| 8 | 0.698757 | 0.745723 | 0.793282 | 0.757121 | 3.566 |
| 9 | 0.700358 | 0.746990 | 0.794041 | 0.755126 | 3.563 |
| 10 | 0.699047 | 0.746439 | 0.794354 | 0.754458 | 3.559 |
| 11 | 0.701935 | 0.748603 | 0.795783 | 0.756149 | 3.535 |

第 7 至 11 轮连续五轮没有严格超过 epoch 6，触发 patience=5。运行正常结束，没有使用 resume。

## 最佳轮分类别结果

| 类别 | precision | recall | F1 | support |
| --- | ---: | ---: | ---: | ---: |
| no_damage | 0.937224 | 0.840699 | 0.886341 | 12,875 |
| minor | 0.575122 | 0.752802 | 0.652075 | 4,551 |
| major | 0.703286 | 0.693236 | 0.698225 | 3,149 |
| destroyed | 0.771654 | 0.756757 | 0.764133 | 1,813 |

混淆矩阵的行是真值，列是预测，顺序为 no / minor / major / destroyed。

```text
[[10824, 1610,  282,  159],
 [  599, 3426,  445,   81],
 [   88,  712, 2183,  166],
 [   38,  209,  194, 1372]]
```

## 分事件（epoch 6）

| 事件 | n | four-class Macro-F1 | damaged-only Macro-F1 | accuracy |
| --- | ---: | ---: | ---: | ---: |
| hurricane-harvey | 5,607 | 0.561830 | 0.467586 | 0.767790 |
| hurricane-matthew | 3,396 | 0.501197 | 0.577567 | 0.667845 |
| hurricane-michael | 5,271 | 0.597749 | 0.515805 | 0.727186 |
| joplin-tornado | 2,206 | 0.744240 | 0.676416 | 0.865820 |
| lower-puna-volcano | 431 | 0.457380 | 0.303479 | 0.860789 |
| moore-tornado | 3,360 | 0.824116 | 0.770907 | 0.959226 |
| tuscaloosa-tornado | 2,117 | 0.752932 | 0.686136 | 0.895135 |

pooled 指标由合并混淆矩阵计算。事件平均 four-class F1 为 0.634206，明显低于 pooled 0.750193。

## mask 口径

执行配置写 `validation_mask_source: predicted_pre_localization`，但 commit `15d3960` 的 `ChampionDamageDataset` 在 train 和 val 都调用 `_target_mask(...)`。本次训练中的池化 mask 实际来自 manifest 多边形 GT。val Dice `0.914022` 是比较预测 localization mask 与该 GT mask。

## 文件

| 文件 | 内容 |
| --- | --- |
| [history.jsonl](history.jsonl) | 11 轮逐轮训练与验证记录 |
| [summary.json](summary.json) | 配置、warm start、最佳轮和全部验证记录 |
| [run_metadata.json](run_metadata.json) | 运行身份、环境和完整配置 |
| [checkpoint_hashes.txt](checkpoint_hashes.txt) | best / last / Stage-1 的 SHA256 |
| [SOURCE_SHA256SUMS.txt](SOURCE_SHA256SUMS.txt) | 配置、manifest、Stage-1 与训练源码的 SHA256 |

本地 `predictions_val.csv` 未上传，SHA256 为 `329d2dabafd0e0416ea59586d3673785dec4fe773ae6393aef07ce961c75c713`。

完整权重与校验文件在 [GitHub Release](https://github.com/Ethan-bot912/DDA4220/releases/tag/within-event-champion-b2-seed2026-20261209)。资产 `final-best_epoch6.pt` 对应运行目录的 `best.pt`，`last_epoch11.pt` 对应 `last.pt`。

## 复现

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage \
  --config configs/within_event_7events_b2_champion_maskpool_seed2026.json \
  --stage1-checkpoint <shared stage-1 best.pt> \
  --intervention real --device cuda \
  --num-workers 2 --max-open-files 4 --max-tasks-per-child 2000
```

代码提交为 `15d39601651980f09d3bf9d7e3963fcafe54d528`。Stage-1 权重与七事件 manifest 只在受控存储或 Release，不进入普通 Git。
