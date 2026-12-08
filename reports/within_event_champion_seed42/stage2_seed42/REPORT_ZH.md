# 7-event event-internal Champion-style Stage 2 — seed 42

## 实验卡

| 字段 | 内容 |
| --- | --- |
| 编号 / 名称 | WE-CHAMPION seed42 / Stage 2 damage classification |
| 类型 / 状态 | 两阶段 Champion-style 时相模型；完成 17/20 轮后正常早停 |
| 模型 | shared-weight Siamese Swin-T U-Net；pre/post late fusion、建筑 mask pooling、ordinal heads |
| Seed | 42 |
| 数据 | 7-event 冻结 event-internal 划分 |
| Train / Val / sealed test | 104,344 / 22,388 / 22,422 栋建筑 |
| Stage 1 | Swin-T U-Net building localization，最佳 Epoch 19 |
| 主选择指标 | Validation damage-only Macro-F1，其次 four-class Macro-F1 |
| 最终结果 | Epoch 10；damage-only Macro-F1 **0.705251** |
| Test 边界 | 冻结后执行一次 7-event internal sealed test；External-Test-4 随后在独立清单上执行一次，见最终外部测试报告 |

## 方法和输入

Stage 1 先从灾前影像预测建筑区域，最佳 validation Dice 为 **0.933284**。Stage 2 将 Stage 1 encoder 权重复制到共享权重的 pre/post 分支，并在 decoder 中融合以下特征：

- `f_pre`；
- `f_post`；
- `abs(f_post - f_pre)`。

融合特征经过 1×1 projection，并以预测的灾前建筑 mask 做 masked mean pooling。输出包括四分类 softmax、ordinal thresholds 和 binary damage head。训练和验证均使用每个建筑中心附近的 448×448 crop，context 32；`phase_translation` 配准在 pooling 前执行。

## 结果

Epoch 10 的完整 validation 指标：

| 指标 | Value |
| --- | ---: |
| **Damage-only Macro-F1** | **0.705251** |
| Four-class Macro-F1 | **0.749848** |
| Accuracy | **0.792389** |
| Balanced Accuracy | **0.758805** |
| Binary Damage F1 | **0.861970** |
| Mask Dice | **0.914893** |

| 类别 | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| no_damage | 0.939930 | 0.833709 | 0.883639 | 12,875 |
| minor | 0.562248 | 0.765107 | 0.648176 | 4,551 |
| major | 0.707341 | 0.688473 | 0.697779 | 3,149 |
| destroyed | 0.792982 | 0.747932 | 0.769798 | 1,813 |

Confusion matrix，行为真实类别、列为预测类别：

```text
[
  [10734, 1745, 260, 136],
  [  568, 3482, 430,  71],
  [   76,  758,2168, 147],
  [   42,  208, 207,1356]
]
```

## 全部 17 轮

| Epoch | Damage Macro-F1 | Accuracy | Minor F1 | Major F1 | Destroyed F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.578564 | 0.6605 | 0.563578 | 0.460600 | 0.711514 |
| 2 | 0.678211 | 0.7690 | 0.633482 | 0.646288 | 0.754864 |
| 3 | 0.693603 | 0.7872 | 0.646244 | 0.677632 | 0.756933 |
| 4 | 0.699213 | 0.7919 | 0.649675 | 0.689834 | 0.758131 |
| 5 | 0.702345 | 0.7955 | 0.652540 | 0.692776 | 0.761718 |
| 6 | 0.703668 | 0.7952 | 0.652395 | 0.695906 | 0.762702 |
| 7 | 0.701838 | 0.7918 | 0.647713 | 0.696593 | 0.761207 |
| 8 | 0.700676 | 0.7940 | 0.650260 | 0.691722 | 0.760045 |
| 9 | 0.704701 | 0.7938 | 0.651046 | 0.696362 | 0.766695 |
| **10** | **0.705251** | **0.7924** | **0.648176** | **0.697779** | **0.769798** |
| 11 | 0.699088 | 0.7920 | 0.648241 | 0.689977 | 0.759046 |
| 12 | 0.699534 | 0.7936 | 0.649045 | 0.689956 | 0.759602 |
| 13 | 0.701705 | 0.7959 | 0.651544 | 0.688217 | 0.765353 |
| 14 | 0.698184 | 0.7938 | 0.650679 | 0.684577 | 0.759297 |
| 15 | 0.697560 | 0.7947 | 0.652472 | 0.683344 | 0.756865 |
| 16 | 0.693231 | 0.7908 | 0.645941 | 0.682609 | 0.751144 |
| 17 | 0.694009 | 0.7915 | 0.645432 | 0.681559 | 0.755036 |

Epoch 10 后没有再次刷新 damage-only Macro-F1。Epoch 13～17 均低于 Epoch 10，最终按 `early_stopping_patience=5` 在 Epoch 17 正常结束。

## 前两次尝试

| Attempt | 结果 | 处理 |
| --- | --- | --- |
| attempt01 | 8 轮均只预测 `no_damage`，damage Macro-F1 与三类 F1 全为 0 | 判定无效；补齐前后影像 `phase_translation` 配准 |
| attempt02 | 1 轮仍只预测 `no_damage`，随后停止排查 | 修正 EMA 更新频率：从每 epoch 一次改为每次 optimizer step |
| attempt03 | 分类恢复正常，完成 17 轮并取得最终结果 | 作为正式结果 |

attempt01 和 attempt02 只作为实现诊断记录保留，不参与最终模型比较。

## 与已有基线的关系

仓库中现有 seed2026 三组基线与此轮 Champion seed42 使用相同的数据和 validation 集，但 seed、模型结构、输入尺寸和训练预算并未完全配对：

| 模型 | Seed | 最佳轮次 | Four-class Macro-F1 | Damage-only Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| B1 post-only | 2026 | 6 | 0.729914 | 0.677725 |
| B2-simple | 2026 | 7 | 0.725412 | 0.673555 |
| B2-4 optimized | 2026 | 4 | 0.733960 | 0.686276 |
| **Champion Stage 2** | **42** | **10** | **0.749848** | **0.705251** |

Champion 比 B2-4 seed2026 高 **1.59 pp** four-class Macro-F1，高 **1.90 pp** damage-only Macro-F1。由于两组不是同 seed 严格配对，这只能作为描述性比较，不能作为 Champion 优于 B2-4 的因果证据。

## 续跑与早停说明

- Epoch 1～12 在原环境中连续完成；
- 环境重建后从 Epoch 12 的 `last.pt` 恢复 Epoch 13～17；
- 权重、optimizer、EMA、scheduler、配置和数据哈希均从 checkpoint 验证恢复；
- checkpoint 没有保存 RNG 状态，因此 Epoch 13 之后的样本顺序和数据增强随机流与“从未中断”的情况不完全相同；
- 恢复代码重置了早停计数器。最后五轮 Epoch 13～17 均未超过 Epoch 10，因此在 Epoch 17 再次满足 patience=5 后结束；
- 这些续跑细节不改变配置或数据划分，但报告不声称完整运行是 bitwise 相同的连续训练。

Stage 2 的 17 轮累计 epoch 用时约 **58.96 小时**；Stage 1 训练用时约 **39.68 小时**。

## 结论与限制

1. 最终有效尝试没有类别坍缩，minor、major、destroyed 三类均有非零召回和 F1。
2. 最佳结果为 Epoch 10，damage-only Macro-F1 为 0.705251；之后没有继续提升。
3. major 仍是最弱的损伤类别之一，F1 为 0.697779；minor precision 仍较低，为 0.562248。
4. 当前是单 seed 结果；7-event internal sealed test 已完成一次，详见[最终测试报告](../final_test_seed42/README.md)。
5. 与 seed2026 B1/B2-simple/B2-4 的比较包含 seed 和实现差异，后续需要同 seed 对照或 paired tile bootstrap 才能形成稳定结论。

## 7-event sealed test

B2 Epoch 10 的 damage-only Macro-F1 为 **0.719591**；同协议 B1 post-only 为 **0.697437**，差值为 **+2.2154 pp**。tile-level paired bootstrap 95% 区间为 **[+0.7460, +4.4057] pp**。完整结果见[最终测试报告](../final_test_seed42/README.md)。

## 复现

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage \
  --config configs/within_event_7events_b2_champion_maskpool_seed42.json \
  --output-dir runs/within_event_7events/b2_champion_maskpool/seed42/damage/real_attempt03_aligned_ema \
  --intervention real \
  --device cuda \
  --num-workers 2 \
  --max-open-files 4 \
  --max-tasks-per-child 2000
```

从 Epoch 12 checkpoint 恢复时增加：

```bash
--resume
```

## 产物

- [训练配置](../../../configs/within_event_7events_b2_champion_maskpool_seed42.json)
- [源码实现](../../../stage_b_damage/swin_t_b2_champion_maskpool/)
- [Stage 1 报告](../../within_event_champion_seed42/stage1_seed42/README.md)
- [机器可读 summary](summary.json)
- [17 轮 history](history.jsonl)
- [源码与数据哈希](SOURCE_SHA256SUMS.txt)
- [checkpoint 哈希](checkpoint_hashes.txt)

checkpoint、原始 GeoTIFF、完整 manifest、逐建筑预测和运行环境不进入普通 Git。
