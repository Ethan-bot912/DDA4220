# WE-CHAMP-3407：七事件 Champion 与 post-only 基线的 seed3407 对照

| 字段 | 内容 |
| --- | --- |
| 编号 / 名称 | WE-CHAMP-3407 / 七事件（事件内划分）Champion 双流管线与原始 post-only 基线的 seed3407 配对 |
| 类型 / 状态 | 基线对照（**完整管线比较**，不是单因子消融）；运行完成，验证集选优完成，sealed test 未评估 |
| 记录性质 / 日期 | 历史成果事后补录；运行于 2026-12-08，记录整理于 2026-12-09 |
| 问题与预定判读 | 在同一份 7-event 事件内划分上，Champion 管线（448 crop、seed42 共享 Stage-1 定位、共享权重双流、late fusion、预测 mask 池化、ordinal + binary 辅助头）是否**稳定**优于原始 224 post-only Swin-T 基线。预定判读：若两个 seed 的差值方向一致、量级接近（damaged-only 约 +3 pp），支持“管线差异稳定、不是种子运气”的候选解释；若只在一个 seed 成立、或差值落在 seed 波动（约 0.3–0.6 pp）以内，则不支持。 |
| 对照对象 | 同 seed 的 B1 post-only（本目录 `b1_postonly_seed3407/`）；同方案 seed42 记录见分支 `exp/champion-seed42` 的 [reports/within_event_champion_seed42](https://github.com/Ethan-bot912/DDA4220/tree/b0e5aa6/reports/within_event_champion_seed42)（commit `b0e5aa6`） |
| 协议与数据 | 7 个事件的事件内 tile 划分（train/val 同事件、不同 tile），manifest SHA256 `8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c`；train 104,344 / val 22,388 / sealed test 22,422 栋；sealed test 未读取 |
| 本次改动 / 固定条件 | B2：448 crop + context 32、seed42 Stage-1 定位权重（`9da72d7d…f94f`，epoch 19）、共享权重双流、late decoder 融合、预测 mask 均值池化、四类 + ordinal + binary 头。B1：原始 224 crop、单分支 post-only Swin-T（ImageNet1K_V1）。两者 crop、架构、初始化、池化机制都不同，**只能作为管线比较** |
| 模型 / 计划种子 | B2 champion（intervention `real`）seed 3407；B1 post-only seed 3407；两者各一个 attempt |
| 配置 / 来源 | `configs/within_event_7events_b2_champion_maskpool_seed3407.json`（执行时字节，来自 `1f69ee9`，文件 SHA256 `be024142…2527`，canonical `01e54f48…b06e`）；`configs/within_event_7events_b1_seed3407.json`（执行时字节，来自 `b0e5aa6`，文件 SHA256 `81fba199…0db2`，canonical `7053811f…0573`）。代码：B2 `1f69ee9`，B1 `b0e5aa6`；环境 Python 3.10.12 / torch 2.4.0a0（NVIDIA 24.06）/ numpy 1.24.4 / rasterio 1.4.3；单卡 RTX 2080 Ti 11 GB |
| 运行设置 | B2：`--num-workers 2 --max-open-files 4 --max-tasks-per-child 2000`，AMP，20 轮上限 + patience 5；B1：`--num-workers 4 --max-open-files 64`，AMP，20 轮无早停 |
| 选优 / 最终评估 | B2 按 val **damaged-only Macro-F1** 选点（strict improvement，平局取更早轮）→ epoch 8；B1 按 val **pooled 四类 Macro-F1** 选点 → epoch 16。两者选点指标不同，跨模型的“最佳轮”不具可比性。sealed test 两个模型均未评估 |
| 结果与限制 | B2：four-class 0.7486 / damaged-only 0.7027 / accuracy 0.7944 / balanced accuracy 0.7597 / val mask Dice 0.9146；B1：four-class 0.7262 / damaged-only 0.6732 / accuracy 0.7873 / balanced accuracy 0.7140。同 seed 差值为 four-class **+2.24 pp**、damaged-only **+2.95 pp**、balanced accuracy **+4.57 pp**。限制见下文“限制与已知偏差” |
| paper 用途 | 七事件开发证据（候选主实验之一）；不能替代 19-event 事件留出最终测试，也不能把差值归因为“灾前影像”单一因子 |

## 运行清单

| 模型 | seed | attempt | 状态 | summary / history / metadata | 权重与校验入口 |
| --- | --- | --- | --- | --- | --- |
| B2 champion maskpool（real） | 3407 | attempt01 | 完成：13/20 轮早停（best ep8），训练 48.5 h | [stage2_seed3407](stage2_seed3407/README.md)（history / summary / run_metadata） | [checkpoint_hashes](stage2_seed3407/checkpoint_hashes.txt)、[source hashes](stage2_seed3407/SOURCE_SHA256SUMS.txt) |
| B1 post-only Swin-T（224） | 3407 | attempt01 | 完成：20/20 轮（best ep16），训练 3.21 h | [b1_postonly_seed3407](b1_postonly_seed3407/README.md)（history / summary / run_metadata） | [checkpoint_hashes](b1_postonly_seed3407/checkpoint_hashes.txt)、[source hashes](b1_postonly_seed3407/SOURCE_SHA256SUMS.txt) |

同方案 seed42 已完成（分支记录，未合入 main）：Champion B2 damaged-only 0.7053 / four-class 0.7498（best ep10，17 轮）；B1 post-only 0.7241 / 0.6723。两个 seed 的 B2 均未做 sealed test。

## 结果与证据

- 逐轮记录：[B2 history](stage2_seed3407/history.jsonl)、[B1 history](b1_postonly_seed3407/history.jsonl)
- 中文分析（含分事件、分 seed 对照、口径注意）：[REPORT_ZH.md](REPORT_ZH.md)
- B2 分事件在 ep8 的 Macro-F1 在 0.4806（hurricane-harvey）到 0.7905（moore-tornado）之间；事件间差异远大于两个 seed 之间的差异

## 限制与已知偏差

1. **管线比较，不是单因子**：B2 与 B1 在 crop（448 vs 224）、架构（双流 vs 单分支）、初始化（共享 Stage-1 vs 从头训练）、池化（预测 mask vs 全图池化）和辅助损失上都不同。差值不能写成“灾前影像带来的提升”。
2. **选点指标不同**：B2 用 damaged-only、B1 用 pooled 四类；若统一口径，最佳轮和数值可能变化。本记录同时给出四个指标，便于重排。
3. **mask 来源与其声明不一致**：执行配置的 `stage1_localization.validation_mask_source` 写为 `predicted_pre_localization`，但 `1f69ee9` 的 `train_damage.py` 在 train 与 val 都调用 `_target_mask(...)`（manifest 多边形）构造池化 mask，**并未实现“验证用预测 mask”**。因此本记录的 val mask Dice 与池化质量应理解为 GT mask 口径，后续评估必须显式声明 mask 来源。
4. **早停与恢复**：B2 在第 13 轮因 patience=5 早停，未使用 resume；B1 为连续 20 轮。训练中断后的 resume 不恢复 RNG、且早停 stale 计数会归零（[预警手册](https://github.com/Ethan-bot912/DDA4220/blob/b0e5aa6/docs/expanded_experiment/SEVEN_EVENT_EXPERIMENT_WARNING_MANUAL_ZH.md)）。
5. **单划分、单 seed 对**：seed3407 与 seed42 是两个 seed，不是完整的多 seed 分布；未经 tile bootstrap，不做显著性主张。
6. **B1 无分事件记录**：`train_b1` 只记录 pooled / 分类别指标，未输出 per-event，故 B1 的分事件对照不可得（如实记录，不补推测值）。

## 结论与下一步

- **观察**：在 7-event 事件内划分上，seed3407 的 Champion B2 比同 seed 的 224 post-only 高 2.24 pp（four-class）与 2.95 pp（damaged-only）；seed42 的同口径差值为 +2.58 / +3.30 pp。
- **候选解释**：方向与量级在两个 seed 上稳定，说明差异不是单个种子的偶然波动；但它同时包含定位、池化、容量与融合方式，不能归因到单一因素。
- **下一步**：① 补 seed2026 的同一配对，形成 3 seed 均值 ± 标准差；② 对两个模型的验证预测做 tile 级配对 bootstrap；③ 若要分离“灾前信息”与“管线差异”，需要额外的同架构控制（例如 mask 与 crop 对齐的 post-only 变体）；④ sealed test 在冻结后只评一次。
