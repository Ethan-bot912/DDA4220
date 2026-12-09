# 七事件 Champion seed3407 对照分析

## 1. 问题与结论摘要

问题：在同一份 7-event 事件内划分上，Champion 双流管线是否**稳定**优于原始 224 post-only Swin-T，而不是某一次种子的偶然结果。

结论（观察层面）：

- seed3407 的 B2 相对同 seed B1：four-class **+2.24 pp**、damaged-only **+2.95 pp**、balanced accuracy **+4.57 pp**；
- seed42 的同口径差值为 +2.58 / +3.30 pp（分支 `exp/champion-seed42`，commit `b0e5aa6`）；
- 两个 seed 的方向与量级一致，B2 的 two-seed 差值为 0.13 pp（four-class）和 0.26 pp（damaged-only），B1 为 0.21 / 0.09 pp。

因此可以支持“Champion 管线在该划分上稳定更好”的候选表述；但**不能**写成“灾前影像贡献约 3 pp”，因为下面第 5 节列出的混杂都存在。

## 2. 主结果（seed 3407）

| 指标 | B2 Champion（448, pre+post） | B1 post-only（224） | 差值 |
| --- | ---: | ---: | ---: |
| 最佳轮 | ep8（damaged-only 选点） | ep16（pooled 四类选点） | — |
| four-class Macro-F1 | 0.7486 | 0.7262 | **+2.24 pp** |
| damaged-only Macro-F1 | 0.7027 | 0.6732 | **+2.95 pp** |
| accuracy | 0.7944 | 0.7873 | +0.71 pp |
| balanced accuracy | 0.7597 | 0.7140 | **+4.57 pp** |
| no_damage F1 | 0.8863 | 0.8851 | +0.12 pp |
| minor F1 | 0.6533 | 0.6145 | +3.88 pp |
| major F1 | 0.6921 | 0.6493 | +4.28 pp |
| destroyed F1 | 0.7627 | 0.7558 | +0.69 pp |

提升集中在 **minor 与 major**；no_damage 与 destroyed 基本持平。B1 的 no_damage 召回更高（0.895 vs 0.840），B2 则把更多边界样本分到损伤类，这也是 balanced accuracy 提升更大的原因。

## 3. 两个 seed 的稳定性

| 运行 | seed 42 | seed 3407 | 差（3407 − 42） |
| --- | ---: | ---: | ---: |
| B2 four-class | 0.7498 | 0.7486 | −0.13 pp |
| B2 damaged-only | 0.7053 | 0.7027 | −0.26 pp |
| B1 four-class | 0.7241 | 0.7262 | +0.21 pp |
| B1 damaged-only | 0.6723 | 0.6732 | +0.09 pp |
| B2 − B1（damaged-only） | +3.30 pp | +2.95 pp | — |

seed 间波动（0.1–0.3 pp）明显小于模型间差值（约 3 pp），这一条是本记录最有信息量的结果：**在 7-event 事件内划分上，“管线差异”大于“种子噪声”**。它与此前 B1/B2-simple/B2-4 三模型互相拉不开、而 B1 换 seed 就摆动 0.59 pp 的情况形成对照。

同时注意 B2 的**最佳轮**不同：seed42 在 ep10 见顶、17 轮早停；seed3407 在 ep8 见顶、13 轮早停。早停时间不同说明单次 run 的“最佳轮”本身受噪声影响，报告应给曲线而不是只给一个峰值。

## 4. 分事件（B2, epoch 8）

| 事件 | n | four-class | damaged-only | accuracy |
| --- | ---: | ---: | ---: | ---: |
| hurricane-harvey | 5,607 | 0.5717 | 0.4806 | 0.7676 |
| hurricane-matthew | 3,396 | 0.4773 | 0.5677 | 0.6528 |
| hurricane-michael | 5,271 | 0.5976 | 0.5153 | 0.7278 |
| joplin-tornado | 2,206 | 0.7443 | 0.6791 | 0.8595 |
| lower-puna-volcano | 431 | 0.4796 | 0.3236 | 0.9026 |
| moore-tornado | 3,360 | 0.8398 | 0.7905 | 0.9661 |
| tuscaloosa-tornado | 2,117 | 0.7529 | 0.6865 | 0.8961 |

- pooled four-class 0.7486，但事件平均约 **0.637**，差 11 pp：harvey / matthew / michael 三个大事件拉低平均，moore 拉高；
- matthew 的四个类别 F1 分布特殊（four-class 0.477 但 damaged-only 0.568）：no_damage 与损伤类的边界不同；
- lower-puna 只有 431 栋、minor/major support 仅 9/4，任何单事件结论都不可靠；
- B1 未记录分事件，故此处无法做 B1 的同表对照。

## 5. 口径与限制（引用这些数字前必须看）

1. **完整管线比较，不是单因子**：B2 = 448 crop + 共享 Stage-1 定位 + 双流 + late fusion + 预测 mask 池化 + ordinal/binary 头；B1 = 224 crop + 单分支 + 全图池化。差值不能归因到“灾前影像”。
2. **选点指标不同**：B2 用 damaged-only（ep8），B1 用 pooled 四类（ep16）。这是两个实验各自预先写定的规则；跨模型比“最佳轮”没有意义，比较数值时应同时给出四个指标。
3. **mask 来源与配置声明不一致**：配置写 `validation_mask_source: predicted_pre_localization`，但 `1f69ee9` 的实现里 train/val 都调用 `_target_mask(...)`（manifest 多边形），没有实现验证集用预测 mask。因此 val mask Dice 0.9146 是 **GT mask 口径**，后续对外评估必须显式声明。
4. **单划分、无显著性检验**：只有一份 tile 划分；未做 tile 级 paired bootstrap，差值应视为描述性。
5. **开发偏差**：这些是 7-event 事件内验证数字，来自多次开发迭代的同一划分；不能当独立测试成绩。
6. **B1 无 per-event**、**两个模型都未跑 sealed test**。

## 6. 下一步

1. 补 seed2026 的 B2 + B1 配对（同一划分、同一共享 Stage-1），得到 3 seed 均值 ± 样本标准差；
2. 用逐建筑预测做 tile 级配对 bootstrap，给出 B2 − B1 的置信区间；
3. 若要拆开“灾前信息”与“管线差异”，增加一个**同架构的 post-only 控制**（双流但灾前置零，或预测 mask 换成 GT mask 的对照），而不是拿 224 单分支基线代替；
4. sealed test 在冻结后只评一次，结果不回流调参。
