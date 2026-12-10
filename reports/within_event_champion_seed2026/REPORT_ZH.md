# 七事件 Champion B2 seed2026 验证分析

## 1. 问题与结论摘要

这次运行补上 Champion B2 的第三个 seed。要检查的是同一套 B2 方案在相同事件内验证划分上是否稳定。

观察结果如下。

- seed2026 的 best epoch 6 达到 pooled 四类 Macro-F1 `0.750193`、damaged-only Macro-F1 `0.704811`。
- seed42、seed3407、seed2026 的 pooled 四类 Macro-F1 为 `0.749538 ± 0.000854`，damaged-only Macro-F1 为 `0.704246 ± 0.001377`。
- 三次运行分别完成 17、13、11 轮，best epoch 分别为 10、8、6。峰值轮次不同，提示选点对训练轨迹敏感。

这些结果支持“同一验证划分上 B2 的运行间波动较小”。它们不能支持跨事件泛化、独立测试成绩或单一灾前因子因果效应。

## 2. seed2026 主结果

运行共完成 11/20 轮，耗时 `140,908.8915 s`，约 39.14 h，平均每轮 3.56 h。第 7 至 11 轮连续五轮没有严格超过 epoch 6，patience 5 正常触发早停。

| 指标 | epoch 6 best | epoch 11 last |
| --- | ---: | ---: |
| damaged-only Macro-F1 | **0.704811** | 0.701935 |
| pooled four-class Macro-F1 | **0.750193** | 0.748603 |
| accuracy | 0.795292 | 0.795783 |
| balanced accuracy | **0.760873** | 0.756149 |
| binary damage F1 | 0.863601 | 0.865741 |
| mask Dice | 0.914022 | 0.914925 |

epoch 11 的 accuracy、binary F1 和 mask Dice 略高，但预定的首排序指标 damaged-only Macro-F1 低于 epoch 6，因此 `best.pt` 仍选 epoch 6。

## 3. 最佳轮分类别结果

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

minor 的 precision 为 0.575，是四个类别中最低的一项。no_damage↔minor 和 minor↔major 都存在明显混淆，其中 no_damage↔minor 的误判数更大。

## 4. 三个 seed 的稳定性

| 运行 | seed42 | seed3407 | seed2026 | mean ± sample SD |
| --- | ---: | ---: | ---: | ---: |
| pooled four-class F1 | 0.749848 | 0.748571 | 0.750193 | **0.749538 ± 0.000854** |
| damaged-only F1 | 0.705251 | 0.702676 | 0.704811 | **0.704246 ± 0.001377** |
| accuracy | 0.792389 | 0.794399 | 0.795292 | 0.794027 ± 0.001487 |
| balanced accuracy | 0.758805 | 0.759701 | 0.760873 | 0.759793 ± 0.001037 |
| binary damage F1 | 0.861970 | 0.863830 | 0.863601 | 0.863134 ± 0.001015 |
| mask Dice | 0.914893 | 0.914557 | 0.914022 | 0.914491 ± 0.000439 |

seed2026 相对 seed42 的 pooled 四类 F1 为 `+0.0345 pp`，damaged-only F1 为 `-0.0440 pp`。这里仍然只有一份固定验证划分。

## 5. 分事件结果

| 事件 | n | pooled four-class F1 | damaged-only F1 | accuracy |
| --- | ---: | ---: | ---: | ---: |
| hurricane-harvey | 5,607 | 0.561830 | 0.467586 | 0.767790 |
| hurricane-matthew | 3,396 | 0.501197 | 0.577567 | 0.667845 |
| hurricane-michael | 5,271 | 0.597749 | 0.515805 | 0.727186 |
| joplin-tornado | 2,206 | 0.744240 | 0.676416 | 0.865820 |
| lower-puna-volcano | 431 | 0.457380 | 0.303479 | 0.860789 |
| moore-tornado | 3,360 | 0.824116 | 0.770907 | 0.959226 |
| tuscaloosa-tornado | 2,117 | 0.752932 | 0.686136 | 0.895135 |

pooled 四类 F1 为 0.750193，事件平均为 0.634206，相差约 11.6 pp。harvey、matthew、michael 三个大事件拉低事件平均，moore 明显较高。

lower-puna 只有 431 栋，minor / major support 分别为 9 / 4。该事件的单点 F1 波动很大，不宜单独作模型结论。

## 6. 口径与限制

1. **mask 口径。** 配置声明验证使用 predicted pre-localization mask，但 commit `15d3960` 的实现对 train 和 val 都调用 `_target_mask(...)`。因此池化 mask 实际来自 manifest 多边形 GT。Dice `0.914022` 比较的是预测 localization mask 与该 GT mask。
2. **验证集开发偏差。** best epoch 由同一个 val 的 damaged-only Macro-F1 选出，结果不能当独立测试成绩。
3. **无 sealed test。** 22,422 栋 test 未读取，`test_evaluated=false`。
4. **单划分、三 seed。** 样本标准差只反映训练随机性，没有覆盖划分不确定性。
5. **无显著性检验。** 没有 tile 级配对 bootstrap，也没有置信区间。
6. **完整管线。** B2 与 B1 的 crop、架构、初始化、mask pooling 和辅助损失同时不同，不能把差值写成“灾前影像贡献”。
7. **正常早停。** 第 7 至 11 轮连续未改善，patience 5 触发。恢复入口会重置 stale 计数，本运行没有 resume。

## 7. 下一步

1. 补 seed2026 的同协议 B1 post-only 配对。
2. 用逐建筑验证预测做 tile 级配对 bootstrap，分别给模型间差值和 seed 波动的区间。
3. 增加同架构的 post-only 对照，才可能把灾前输入与其余管线差异拆开。
4. sealed test 在模型、seed、指标和集合冻结后只评估一次，结果不回流调参。
