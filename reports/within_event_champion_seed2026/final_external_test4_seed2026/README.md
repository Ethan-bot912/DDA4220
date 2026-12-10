# External-Test-4 — B2 Champion seed2026

## 状态

在 B2 seed2026 权重冻结后，对四个未见事件执行的一次性外部测试：`nepal-flooding`、`santa-rosa-wildfire`、`guatemala-volcano`、`sunda-tsunami`，共 **78,621 栋**已标注建筑（1,172 配对 tile、1,055 个有标签 tile）。

同 seed 的 **B1 post-only 基线尚未训练**；本目录只记录 B2 的单独结果，**配对 bootstrap 与 B2 − B1 差值待补**。

外部清单（与 seed3407 评估同一份，由 `tools/build_xview2_manifest.py` 从完整 xView2 GeoTIFF 归档重建）：

```text
SHA256  d4d87e927814a61e7aca0a093b12e5848086dc0b7d9830b6cd40548a6057cd24
```

行级统计与 seed42 发布记录一致（78,621 栋；类别计数 61,877 / 5,281 / 4,939 / 6,524；剔除 4,537）；字节哈希与 seed42 版不同，原因是图像相对路径前缀不同。

冻结对象：Checkpoint SHA256 `7f6219938c4dcb69f6a465b3252d559f7126e4dade99eeb2ea2325a7ccc89ce6`（best epoch 6）；共享 Stage-1 `9da72d7d…f94f`。

## 总体结果

| 指标 | 数值 |
| --- | ---: |
| **Damage-only Macro-F1** | **0.250430** |
| Four-class Macro-F1 | 0.354574 |
| Accuracy | 0.522354 |
| Balanced Accuracy | 0.441748 |
| Binary Damage F1 | 0.404215 |
| Mask Dice | 0.860745 |

## 分类别 F1

| 类别 | F1 | Support |
| --- | ---: | ---: |
| no_damage | 0.667004 | 61,877 |
| minor | 0.129886 | 5,281 |
| major | 0.093413 | 4,939 |
| destroyed | 0.527993 | 6,524 |

## 逐事件

| Event | n | four-class | damage-only | accuracy |
| --- | ---: | ---: | ---: | ---: |
| guatemala-volcano | 813 | 0.6105 | 0.4926 | 0.9164 |
| nepal-flooding | 41,582 | 0.2579 | 0.1357 | 0.4532 |
| santa-rosa-wildfire | 21,869 | 0.3842 | 0.3064 | 0.5506 |
| sunda-tsunami | 14,357 | 0.2311 | 0.0440 | 0.6574 |

## 与另外两个 seed 的 B2 外部结果对照

| seed | four-class | damage-only | accuracy |
| ---: | ---: | ---: | ---: |
| 42 | 0.374161 | 0.272172 | 0.536930 |
| 3407 | 0.393861 | 0.293290 | 0.555780 |
| **2026** | 0.354574 | 0.250430 | 0.522354 |

三个 seed 的外部结果同量级（damage-only 0.25–0.29），但**均低于外部多数类基线 accuracy 0.787**：跨事件域偏移仍是主要问题，不能表述为外部泛化成功。

## 限制

- 只有 B2；同 seed B1 与配对 bootstrap 待补。
- 单次外部评估；不得据此调参或重新选 checkpoint。
- 完整管线比较口径（448 双流 + 定位 + mask 池化）；单独看不能归因于 pre 图像。
- 外部清单为重新生成，字节哈希与 seed42 版不同（样本级统计一致），已在报告中说明。
