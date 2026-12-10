# WE-CHAMP-2026：七事件 Champion B2 seed2026 Stage 2

本目录记录七事件事件内划分上的 Champion 双流 B2。它与队友的 `expanded_swin_t_b2_early_seed2026_bs16` 不同，后者使用 expanded 划分和六通道 early fusion，两者不能合并解释。

| 字段 | 填写内容 |
| --- | --- |
| 编号 / 名称 | WE-CHAMP-2026 / 七事件（事件内划分）Champion B2 Stage 2 seed2026 |
| 类型 / 状态 | 固定方案的多 seed 验证运行；完成（验证集选优，sealed test 未评估） |
| 记录性质 / 日期 | 历史成果事后补录；运行于 2026-12-07 至 2026-12-08，记录整理于 2026-12-09 |
| 问题与预定判读 | 在同一份七事件事件内划分上，Champion B2 的验证结果在 seed42、seed3407、seed2026 之间是否接近。若三次运行方向一致且差异落在较小范围，支持“同一方案下训练随机性影响有限”的候选解释。该运行不能把差异归因到灾前影像单一因素。 |
| 对照对象 | 同方案 B2 seed42，commit [`b0e5aa6`](https://github.com/Ethan-bot912/DDA4220/tree/b0e5aa61db09c9e5025809ccb644e667caebffde/reports/within_event_champion_seed42/stage2_seed42)；同方案 B2 seed3407，commit [`55c04ea`](https://github.com/Ethan-bot912/DDA4220/tree/55c04ea9a19e9d6575d842bacdeaedd05cd496f4/reports/within_event_champion_seed3407/stage2_seed3407) |
| 协议与数据 | 七个事件的事件内 tile 划分，train 104,344 栋 / val 22,388 栋 / sealed test 22,422 栋。manifest SHA256 `8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c`。最终检查中 train 3,698 个唯一路径、val 346 个唯一路径，均可读且缺失数为 0。sealed test 未读取。 |
| 本次改动 / 固定条件 | 与 seed42 B2 相比，训练参数只改 `seed=2026`。另有 `experiment_id`、输出目录、`controls.b1`、`status` 和 `shared_stage1` 等身份、路径与控制元数据差异。模型、448 crop、context 32、共享权重双流、late decoder 融合、mask pooling、ordinal 与 binary 辅助头保持不变。执行配置保留了运行前的控制清单和 `status`，本次实际只运行 `intervention=real`。 |
| 模型 / 计划种子 | Champion B2 Stage 2 damage，`intervention=real`，实际输入为 pre + post，seed2026，attempt01 |
| 配置 / 来源 | [执行配置](../../configs/within_event_7events_b2_champion_maskpool_seed2026.json)，来自代码 commit [`15d3960`](https://github.com/Ethan-bot912/DDA4220/commit/15d39601651980f09d3bf9d7e3963fcafe54d528)。配置文件 SHA256 `85c5f618b8268917c973ffb711405ae417bdfb42a0c18d83c4f0c424add7b56f`，checkpoint 内 canonical config SHA256 `d2f690fb36c045fa34795a00cb20fb30013f2979a264fe93e10fbf7951870a49`。 |
| Stage-1 来源 | [共享 Stage-1 Release](https://github.com/Ethan-bot912/DDA4220/releases/tag/champion-seven-event-shared-stage1-20261206) 提供 seed42 定位权重，epoch 19，SHA256 `9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f`；canonical config SHA256 `039ef82c27ef78839d2442a95742f980de6ab3cc5982d13526d1127f8dfcd704`。warm start 加载 247 tensors，新增 21 tensors。执行配置来自代码 commit `15d3960`，Release 只提供 `localization/best.pt`。 |
| 环境 / 硬件 | Python 3.10.12，torch 2.4.0a0 NVIDIA 24.06，CUDA 12.5，numpy 1.24.4，rasterio 1.4.3，Linux 5.15.0-60-generic，NVIDIA GeForce RTX 2080 Ti 11 GB，单卡 |
| 运行设置 | `--num-workers 2 --max-open-files 4 --max-tasks-per-child 2000`，CUDA，AMP，20 轮上限，patience 5。CLI 的 workers 与文件数覆盖了配置中的 4 / 64。 |
| 选优 / 最终评估 | 按 val `macro_f1_damage_classes`（damaged-only Macro-F1）严格改善选点，pooled 四类 Macro-F1 为第二排序键，平局取较早轮。best epoch 6。`test_evaluated=false`。 |
| 结果与限制 | 11/20 轮后正常早停，训练 140,908.8915 s，约 39.14 h，无 resume。best epoch 6 的 damaged-only Macro-F1 `0.704811`，pooled 四类 Macro-F1 `0.750193`，accuracy `0.795292`，balanced accuracy `0.760873`。池化 mask 实际来自 manifest 多边形 GT，Dice 比较预测 localization mask 与该 GT mask，见“限制与已知偏差”。 |
| paper 用途 | 七事件 Champion B2 的开发验证证据和多 seed 稳定性证据。不能替代 sealed test，也不能支持跨事件泛化或单一灾前因子的因果结论。 |

## 运行清单

| 模型 | seed | attempt | 状态 | summary / history / metadata | 权重与校验入口 |
| --- | ---: | --- | --- | --- | --- |
| Champion B2 maskpool（real） | 2026 | attempt01 | 完成，11/20 轮早停，best epoch 6，39.14 h | [运行记录](stage2_seed2026/README.md)、[summary](stage2_seed2026/summary.json)、[history](stage2_seed2026/history.jsonl)、[metadata](stage2_seed2026/run_metadata.json) | [权重 Release](https://github.com/Ethan-bot912/DDA4220/releases/tag/within-event-champion-b2-seed2026-20261209)、[checkpoint hashes](stage2_seed2026/checkpoint_hashes.txt)、[source hashes](stage2_seed2026/SOURCE_SHA256SUMS.txt) |

## 结果与证据

seed2026 的最佳验证结果如下。

| 指标 | 数值 |
| --- | ---: |
| damaged-only Macro-F1 | 0.704811 |
| pooled four-class Macro-F1 | 0.750193 |
| accuracy | 0.795292 |
| balanced accuracy | 0.760873 |
| binary damage F1 | 0.863601 |
| mask Dice | 0.914022 |

同方案三个 B2 seed 的验证结果如下。标准差是三个运行值的样本标准差。

| seed | best epoch | 完成轮数 | four-class F1 | damaged-only F1 |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 10 | 17 | 0.749848 | 0.705251 |
| 3407 | 8 | 13 | 0.748571 | 0.702676 |
| 2026 | 6 | 11 | 0.750193 | 0.704811 |
| mean ± sample SD | — | — | **0.749538 ± 0.000854** | **0.704246 ± 0.001377** |

三个 seed 的 four-class F1 极差为 0.162 pp，damaged-only F1 极差为 0.257 pp。这个结果支持“该验证划分上的 B2 运行间波动较小”，但只有一份划分，三个 seed 只能反映训练随机性。

## 限制与已知偏差

1. **mask 实现口径与配置声明不一致。** 执行配置写 `validation_mask_source: predicted_pre_localization`，但 commit `15d3960` 的 `ChampionDamageDataset` 在 train 和 val 都调用 `_target_mask(...)`。池化 mask 实际来自 manifest 多边形 GT。val Dice 是比较预测 localization mask 与该 GT mask，后续引用必须拆开这两个口径。
2. **验证集选优偏差。** 所有数值来自同一开发验证划分，checkpoint 也由该验证集选择，不能当作独立测试成绩。
3. **没有 sealed test。** 22,422 栋 test 未读取，`test_evaluated=false`。
4. **没有不确定性区间。** 未做 tile 级配对 bootstrap，三个 seed 的样本标准差只描述训练随机性。
5. **单一划分。** 没有跨划分或跨事件验证，不能支持跨事件泛化结论。
6. **早停是正常完成。** 第 7 至 11 轮连续五轮未严格超过 epoch 6，patience 5 触发。当前恢复实现会重置脚本内 stale 计数，因此该运行没有 resume，也不应事后 resume 追轮数。
7. **完整管线差异。** Champion B2 同时包含共享 Stage-1、448 crop、双流 late fusion、mask pooling、ordinal 与 binary 头，结果不能归因为灾前影像单一因素。

## 结论与下一步

- **观察**：seed2026 的验证结果与 seed42、seed3407 接近，三个 seed 的 B2 验证指标差异小于 0.3 pp。
- **候选解释**：在当前七事件事件内验证划分上，同一 B2 方案的训练随机性没有造成明显的结果漂移。
- **下一步**：补同 seed 的 B1 post-only 配对，做 tile 级配对 bootstrap，并在模型、seed 和指标冻结后只评估一次 sealed test。
