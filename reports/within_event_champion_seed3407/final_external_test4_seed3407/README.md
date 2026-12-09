# External-Test-4 — frozen seed3407 checkpoints

## 状态

在 seed3407 的 B1/B2 权重、七事件训练清单与外部四事件清单全部冻结后，对同一批 cross-event 建筑执行一次外部测试。没有重新训练、调参，也没有根据外部结果更换 checkpoint。

外部事件：

- `nepal-flooding`
- `santa-rosa-wildfire`
- `guatemala-volcano`
- `sunda-tsunami`

测试数据：**1,172 个配对 tile、78,621 栋已标注建筑**；有损伤标签的预测覆盖 **1,055 个 tile**；4,537 个 `un-classified` 建筑被排除。四个事件均不在七事件训练清单中。

冻结对象：

| 模型 | Best epoch | Checkpoint SHA256 |
| --- | ---: | --- |
| B1 post-only Swin-T (224) | 16 | `8ba7cb27afd685f0abfac9ca19e091c33b56126069d3f052cfbc762a3dbbce1d` |
| Champion B2 pre+post (448) | 8 | `2008ffea8bc167c816428b492db592af8fd60ab91d7090c4596cc5a8e0c86983` |

B2 使用共享 Stage 1（seed42，epoch 19）：`9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f`。

## 清单身份（重要）

外部清单用仓库 `tools/build_xview2_manifest.py` 从 `xview2_geotiff_complete.tgz` 重新生成（四个 test-event、四个 archive-split、`--drop-unknown`）：

```text
external manifest SHA256 (本次使用)  d4d87e927814a61e7aca0a093b12e5848086dc0b7d9830b6cd40548a6057cd24
seed42 发布记录中的清单 SHA256      81b52569e27224585eae0475e0180ed9fb47e0abf75a7563c2d27cc91806f81f
```

**两者字节不同，但行内容统计完全一致**：78,621 栋建筑、1,172 配对 tile、1,055 有标签 tile、类别计数 61,877 / 5,281 / 4,939 / 6,524、剔除 4,537、逐事件 813 / 41,582 / 21,869 / 14,357 全部对齐（见 [external_manifest.json](external_manifest.json)）。差异来自图像相对路径前缀（本次为 `external4/geotiffs/...`，seed42 版为 `dataset/expanded_7events/...`），不是样本差异。由于 seed42 的原始清单文件未发布，无法逐字节复现其哈希；本次评估以自建清单的 SHA256 作为冻结身份，并在报告中如实记录。

## 总体结果

| 指标 | B1 post-only | B2 pre+post | B2 − B1 |
| --- | ---: | ---: | ---: |
| **Damage-only Macro-F1** | 0.263581 | **0.293290** | **+2.9709 pp** |
| Four-class Macro-F1 | 0.372786 | **0.393861** | **+2.1075 pp** |
| Accuracy | **0.556543** | 0.555780 | −0.0763 pp |
| Balanced Accuracy | 0.460238 | **0.479369** | +1.9132 pp |
| Binary Damage F1 | 0.427214 | **0.431962** | +0.4747 pp |
| Macro-AP | 0.430985 | —（B2 记录为 mask Dice 0.850099） | — |

## 配对 tile bootstrap

按 `(event, tile_id)` 聚类，5,000 次 paired bootstrap，随机种子 42（78,621 行 / 1,055 tile）：

| B2 − B1 | Point | 95% CI Lower | 95% CI Upper |
| --- | ---: | ---: | ---: |
| **Damage-only Macro-F1** | **+0.029709** | **+0.018727** | **+0.041121** |
| Four-class Macro-F1 | +0.021075 | +0.009661 | +0.032650 |
| Accuracy | −0.000763 | −0.019508 | +0.017544 |
| Balanced Accuracy | +0.019132 | +0.007890 | +0.030450 |
| Binary Damage F1 | +0.004747 | −0.007267 | +0.016703 |

damage-only 与 four-class 的区间下界大于 0；**accuracy 与 binary damage F1 的区间跨 0**，不能声称 B2 在所有口径上更好。

## 分类别 F1

| 类别 | Support | B1 F1 | B2 F1 | B2 − B1 |
| --- | ---: | ---: | ---: | ---: |
| no_damage | 61,877 | **0.700400** | 0.695573 | −0.4827 pp |
| minor | 5,281 | **0.179240** | 0.137269 | −4.1971 pp |
| major | 4,939 | 0.055911 | **0.148425** | +9.2514 pp |
| destroyed | 6,524 | 0.555591 | **0.594175** | +3.8584 pp |

Sunda-Tsunami 没有 `minor` 支持样本，该事件的 minor F1 不可估计；缺失类不应被解释为模型在该类上得零分。

## 逐事件

| Event | Buildings | B1 Acc | B2 Acc | B1 Damage-F1 | B2 Damage-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| guatemala-volcano | 813 | 0.7958 | **0.9041** | 0.2413 | **0.4718** |
| nepal-flooding | 41,582 | 0.4183 | **0.5294** | 0.1204 | **0.1827** |
| santa-rosa-wildfire | 21,869 | **0.6683** | 0.5527 | **0.3069** | 0.3134 |
| sunda-tsunami | 14,357 | 0.7731 | 0.6172 | 0.0294 | **0.0310** |

B1 的逐事件指标由本次 `predictions.csv` 重算；B2 的逐事件指标取自 evaluator 的 `per_event` 记录（four-class：guatemala 0.5939、nepal 0.3115、santa-rosa 0.3865、sunda 0.2138）。事件间差异极大：Guatemala 仅 813 栋、Sunda 的 minor 支持为零，这些 event-level 数字不能单独作为稳定结论。Santa Rosa 是唯一 B1 accuracy 高于 B2 的事件（+11.6 pp），但两个模型在该事件的 damage-only F1 接近（B1 0.3069 vs B2 0.3134）。

## 与 seed42 外部结果对照

| 指标 | seed42 external | seed3407 external |
| --- | ---: | ---: |
| B1 damage-only | 0.230290 | 0.263581 |
| B2 damage-only | 0.272172 | 0.293290 |
| B1 four-class | 0.310674 | 0.372786 |
| B2 four-class | 0.374161 | 0.393861 |
| B1 accuracy | 0.428054 | 0.556543 |
| B2 accuracy | 0.536930 | 0.555780 |
| **B2 − B1（damage-only）** | **+4.19 pp** | **+2.97 pp** |

两个 seed 的方向一致（B2 更高，CI 下界 > 0），但**绝对水平和差值的量级不同**：seed42 的 B1 外部 accuracy 只有 0.428、balanced accuracy 0.480；seed3407 的 B1 accuracy 0.557、balanced accuracy 0.460。两个 B1 的最优轮差异很大（seed42 为 ep3、seed3407 为 ep16），外部行为对 checkpoint 选择敏感，这一点应写入讨论。

## 解释与限制

- 四个事件都不在训练清单中，这是 **cross-event external test**，不是七事件内部 sealed test 的重复评估。
- 外部多数类基线为 61,877 / 78,621 = **0.787029 accuracy**；B1 与 B2 的 accuracy 都**低于**该基线，说明跨事件域偏移仍是主要问题，当前结果不能表述为外部泛化成功。
- B1 与 B2 是**完整管线对照**（224 单分支 vs 448 双路 + 定位 + mask 池化 + ordinal 头），差异不能全部归因于 pre 图像。
- 只有 seed3407 一次外部评估；与 seed42 的比较是两 seed 的描述性对照，不是三 seed 均值 ± 标准差。
- 外部结果不得用于继续调参、重新选 epoch 或修改预注册成功条件。
- 本次外部清单为重新生成（见“清单身份”），字节哈希与 seed42 版不同，但样本级统计一致。

## 文件

- [Metrics summary](external_manifest.json)：本次外部清单的身份与统计
- [B1 metrics](b1_metrics.json)、[B2 metrics](b2_metrics_test.json)
- [Paired tile bootstrap](paired_bootstrap.json)

完整逐建筑预测保存在受控运行目录，不提交到普通 Git。
