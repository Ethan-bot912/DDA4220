# 7-event Champion-style seed42 实验总结

## 范围

本目录汇总 seed42 的全部 Champion-style 实验。Stage 2 是用于建筑损伤分类的主结果；Stage 1 是它的建筑定位前置阶段，不能与 B1 的分类 Macro-F1 直接比较。

所有实验均使用同一份冻结的 7-event、event-internal tile 划分：

- Train / validation / sealed test：104,344 / 22,388 / 22,422 栋建筑；
- Manifest SHA256：`8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c`；
- Split-map SHA256：`d586b076e99201db7998553f01314e4db05d42b5f2d8b6d1df800a7aaa38d3ce`；
- 7-event internal sealed test 与 External-Test-4 均已在 checkpoint 冻结后各评估一次。

## 结果概览

| 阶段 / 尝试 | 状态 | 最佳轮次 | 主要指标 |
| --- | --- | ---: | ---: |
| Stage 1 建筑定位 | 完成 20/20 | 19 | Validation Dice **0.933284** |
| Stage 2 attempt01 | 无效诊断运行，8 轮 | 1 | 损伤类 Macro-F1 **0.000000** |
| Stage 2 attempt02 | 中断诊断运行，1 轮 | 1 | 损伤类 Macro-F1 **0.000000** |
| Stage 2 attempt03 | 完成 17/20 后早停 | 10 | 损伤类 Macro-F1 **0.705251** |

attempt01 和 attempt02 均出现全部预测为 `no_damage` 的坍缩，不能作为模型性能证据。其根因分别与缺失时相配准、EMA 只在每个 epoch 更新一次有关。attempt03 补齐 `phase_translation` 配准并将 EMA 改为每次 optimizer step 更新后恢复正常，因此只有 attempt03 是有效结果。

## 最终 Stage 2 指标

| 指标 | Value |
| --- | ---: |
| Damage-only Macro-F1 | **0.705251** |
| Four-class Macro-F1 | **0.749848** |
| Accuracy | **0.792389** |
| Balanced Accuracy | **0.758805** |
| Binary Damage F1 | **0.861970** |
| Mask Dice | **0.914893** |

分类别 F1：

| 类别 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| no_damage | 0.939930 | 0.833709 | 0.883639 |
| minor | 0.562248 | 0.765107 | 0.648176 |
| major | 0.707341 | 0.688473 | **0.697779** |
| destroyed | 0.792982 | 0.747932 | **0.769798** |

详细协议、17 轮历史和混淆矩阵见 [Stage 2 报告](stage2_seed42/REPORT_ZH.md)。

## 与 seed2026 基线的关系

下表只用于描述当前仓库中已有的 validation 结果。由于 Champion 使用 seed42，而三组基线使用 seed2026，seed、模型结构、输入视野和训练预算均未完全配对，因此不能把差值解释为 Champion 方案的纯因果收益。

| 模型 | Seed | 最佳轮次 | Four-class Macro-F1 | Damage-only Macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| B1 post-only | 2026 | 6 | 0.729914 | 0.677725 |
| B2-simple | 2026 | 7 | 0.725412 | 0.673555 |
| B2-4 optimized | 2026 | 4 | 0.733960 | 0.686276 |
| **Champion Stage 2** | **42** | **10** | **0.749848** | **0.705251** |

要证明 Champion 相对 B2-4 的稳定收益，仍需同一 seed、同一训练预算的 B2-4 对照，以及 tile-level paired bootstrap 或 sealed test 评估。当前结果只能说明 Champion-style seed42 在 validation 上表现最好。

## Final internal test

| 模型 | Damage-only Macro-F1 | Four-class Macro-F1 | Accuracy | Balanced Accuracy |
| --- | ---: | ---: | ---: | ---: |
| B1 post-only | 0.697437 | 0.741624 | 0.784810 | 0.755828 |
| **B2 pre+post** | **0.719591** | **0.760885** | **0.795469** | **0.772627** |

B2−B1 的 damage-only Macro-F1 为 **+2.2154 pp**，按 tile 配对的 95% bootstrap 区间为 **[+0.7460, +4.4057] pp**。详见 [final test report](final_test_seed42/README.md)。

## External-Test-4

四个未参与训练的事件共 78,621 栋建筑。B2−B1 的 damage-only Macro-F1 为 **+4.1881 pp**，配对 bootstrap 95% 区间为 **[+2.9696, +5.3152] pp**；但 B1/B2 的 pooled accuracy 分别为 0.428054 和 0.536930，均低于 0.787029 的多数类基线。因此这是“相对提升存在、外部泛化仍失败”的结果，不能写成外部测试成功。详见 [External-Test-4 report](final_external_test4_seed42/README.md)。

## 方法与证据

- [Stage 1 实验报告](stage1_seed42/README.md)
- [Stage 2 实验报告](stage2_seed42/REPORT_ZH.md)
- [Stage 2 机器可读汇总](stage2_seed42/summary.json)
- [Stage 2 全部 17 轮历史](stage2_seed42/history.jsonl)
- [7-event sealed-test 报告](final_test_seed42/README.md)
- [External-Test-4 报告](final_external_test4_seed42/README.md)
- [Stage 2 源码与数据哈希](stage2_seed42/SOURCE_SHA256SUMS.txt)
- [Stage 2 checkpoint 哈希](stage2_seed42/checkpoint_hashes.txt)
- [仓库历史实验索引](../README.md)
