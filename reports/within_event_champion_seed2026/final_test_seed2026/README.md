# 7-event internal sealed test — seed2026

## 状态

在 seed2026 的 B1、B2 配置、代码与 checkpoint 全部冻结后，对 7-event 事件内留出集执行的一次性评估。Test 共 **22,422 栋**建筑、183 个 `(event, tile_id)` tile。评估后没有依据 Test 结果训练、调参或重新挑选 checkpoint。

| 模型 | Best epoch | Checkpoint SHA256 |
| --- | ---: | --- |
| B1 post-only Swin-T (224) | 11 | `0fb88fc5345850de779a818be478dd6d3679e56712c2171d6dd5a7a157de22bf` |
| Champion B2 pre+post (448) | 6 | `7f6219938c4dcb69f6a465b3252d559f7126e4dade99eeb2ea2325a7ccc89ce6` |

B2 使用共享 Stage 1（seed42, epoch 19）：`9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f`。两者使用同一份 manifest `8d5e4f48…4e8c`。

## 总体结果

| 指标 | B1 post-only | B2 pre+post | B2 − B1 |
| --- | ---: | ---: | ---: |
| **Damage-only Macro-F1** | 0.682492 | **0.719159** | **+3.6667 pp** |
| Four-class Macro-F1 | 0.733596 | **0.761190** | **+2.7594 pp** |
| Accuracy | 0.786683 | **0.798011** | +1.1328 pp |
| Balanced Accuracy | 0.725821 | **0.774749** | **+4.8928 pp** |
| Binary Damage F1 | —（B2 0.864536） | — | — |
| Mask Dice | — | 0.913312 | — |

## 配对 tile bootstrap

按 `(event, tile_id)` 聚类，5,000 次 paired bootstrap，随机种子 42：

| B2 − B1 | Point | 95% CI Lower | 95% CI Upper |
| --- | ---: | ---: | ---: |
| **Damage-only Macro-F1** | **+0.036667** | **+0.022900** | **+0.052100** |
| Four-class Macro-F1 | +0.027600 | +0.015500 | +0.040700 |

两个区间下界均大于 0，满足预注册的 +2 pp 成功条件（与 seed42、seed3407 相同）。

## 分类别 F1

| 类别 | Support | B1 F1 | B2 F1 |
| --- | ---: | ---: | ---: |
| no_damage | 12,876 | 0.886907 | **0.887282** |
| minor | 4,530 | 0.610114 | **0.638072** |
| major | 3,209 | 0.631188 | **0.706522** |
| destroyed | 1,807 | 0.806175 | **0.812883** |

## 逐事件（damage-only Macro-F1）

| Event | n | B1 | B2 | B2 − B1 |
| --- | ---: | ---: | ---: | ---: |
| hurricane-harvey | 5,608 | 0.3714 | **0.4437** | +7.23 pp |
| hurricane-matthew | 3,441 | 0.5448 | **0.5525** | +0.77 pp |
| hurricane-michael | 5,270 | 0.4559 | **0.4911** | +3.52 pp |
| joplin-tornado | 2,205 | 0.7032 | **0.7167** | +1.35 pp |
| lower-puna-volcano | 428 | **0.4691** | 0.3726 | **−9.65 pp** |
| moore-tornado | 3,355 | 0.7208 | **0.7453** | +2.45 pp |
| tuscaloosa-tornado | 2,115 | 0.7190 | **0.7569** | +3.79 pp |

`lower-puna-volcano` 只有 428 栋、minor/major support 极小，是唯一 B1 更高的事件。

## 三个 seed 对照

| seed | B1 damage-only | B2 damage-only | B2 − B1 |
| ---: | ---: | ---: | ---: |
| 42 | 0.697437 | 0.719591 | +2.22 pp |
| 3407 | 0.684448 | 0.722815 | +3.84 pp |
| **2026** | 0.682492 | 0.719159 | **+3.67 pp** |

三个 seed 的 B2 − B1 均为正且量级同阶（+2.2 至 +3.8 pp）；B2 的 damage-only 在三个 seed 上极差仅 0.37 pp。

## 限制

- 单 seed 内部评估；三 seed 对照是描述性比较，不是三 seed 均值 ± 标准差的正式汇总。
- B1 与 B2 是完整管线对照（224 单分支 vs 448 双流 + 定位 + mask 池化），差值不能归因于 pre 图像单一因子。
- 7-event internal spatial generalization，不是 cross-event 泛化。
- mask 池化实现来自 manifest 多边形 GT（配置声明与实现不一致，见实验卡限制）。
- Test 只评估一次；不得据此调参或重新选 checkpoint。
