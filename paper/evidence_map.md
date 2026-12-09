# 结论与证据对应表

当前是写作规划表，候选表述不等于最终论文结论。增加或修改主张时更新对应行。

| 候选内容 | 来源 | 可支持的范围 / 尚缺什么 |
| --- | --- | --- |
| 四事件 B1/B2 验证表现接近 | [FE-001](../reports/four_event_seed42/README.md) | 单 seed、Moore val 选优及复核；尚缺多 seed 与最终 test |
| 两模型存在不同类别取舍，B2 对输入干预敏感 | [FE-A01](../reports/b1_b2_similarity_20261018/README.md) | 完整 val 与重平衡子集分开；镜像影像与官方影像来源分开；相关性不直接证明光照/错位因果 |
| 扩大实验中不同验证事件表现有差异 | [EX-001](../reports/expanded_seed42/README.md) | 5 train / 2 val，单 seed；不与四事件合并分数直接比较；尚未最终 test |
| 并行加载可改善参考 GPU 环境的耗时 | [PERF-001](../reports/speed_four_event_20261024/README.md) | 指定机器和协议，说明短对照与历史完整耗时基线 |
| CPU 裁剪缓存与 worker 对照 | [PERF-002](../reports/speed_io_cpu_20261025/README.md) | 指定 CPU 环境；A 组基线不完整；微基准与训练耗时分开；不外推 GPU 收益 |
| 事件内验证较跨事件设置明显提高，Matthew改善最突出 | [WE-000](../reports/within_event_mm/original_baseline/README.md) / [分析](../reports/within_event_mm/original_baseline/analysis_report.md) | 单seed且训练池/验证样本变化，支持分布差异解释，不证明净因果效应或未知事件泛化提升；test未评估 |
| 后续匹配基线与候选因素 | 不在本次发布范围 | 不将本地其他实验状态混为WE-000成果 |
| 多 seed 稳定性、最终 test、Stage A | 尚未发布对应成果 | 不能写成已完成结论 |

## 图表登记规则

每张最终图表记录：编号、文件、来源实验/运行、指标范围、样本数、seed 集合、源文件路径与版本、生成方式。正式采用时将待定项替换成可访问证据链接，注明重算或复制。不得用重新排版掩盖数值来源或评估条件变化。

## 八因素证据更新（2026-10-27）

- [WE-001–WE-008](../reports/within_event_mm/eight_factor_final/REPORT_ZH.md)：七项训练对照、一项诊断，固定事件内val，单seed42。B1的256 pooled-best +1.081pp而对应事件平均−0.171pp；不支持稳定改善。B2的256 +2.840pp为积极开发信号，存在摧毁召回取舍。
- [事后口径敏感性](../reports/within_event_mm/eight_factor_final/metric_sensitivity.csv)、[固定模型tile区间](../reports/within_event_mm/eight_factor_final/tile_bootstrap.csv)：不包含训练seed/选优不确定性，不作显著性或跨事件主张。
- [test接触勘误](../reports/within_event_mm/eight_factor_final/test_exposure_metadata_audit.json)：当前内部留出已在旧expanded验证出现；项目层面非未接触独立test。

## 七事件 Champion 证据更新（2026-12-09）

- [WE-CHAMP-3407](../reports/within_event_champion_seed3407/REPORT_ZH.md)：7-event 事件内划分，seed3407 的 Champion B2（448、共享 Stage-1、mask 池化）与原始 224 post-only Swin-T 配对。B2 four-class 0.7486 / damaged-only 0.7027，B1 0.7262 / 0.6732；seed42 同口径差值为 +2.58 / +3.30 pp，本 seed 为 +2.24 / +2.95 pp。
- 可支持的候选表述：在该划分上，Champion 管线相对 224 post-only 基线的优势在两个 seed 上方向与量级一致，大于 seed 间波动（0.1–0.3 pp）。
- 不能支持：把差值归因为“灾前影像”单一因子（crop、架构、初始化、池化同时不同）；跨事件泛化；独立测试成绩。尚缺：sealed test、seed2026、tile 级配对 bootstrap、B1 的 per-event 记录。
- [7-event internal sealed test](../reports/within_event_champion_seed3407/final_test_seed3407/README.md)（2026-12-09 单次执行，22,422 栋）：B1 damage-only 0.684448 / four-class 0.735025，B2 0.722815 / 0.764041；B2 − B1 = +3.84 / +2.90 pp，tile 级 paired bootstrap 95% CI（damage-only）[+2.57, +5.42] pp，下界 > 0。可支持“在 7-event 事件内留出集上，Champion 管线的 damage-only Macro-F1 相对 224 post-only 基线稳定更高”；不能支持跨事件泛化或单一因子归因；seed42 同口径为 +2.22 pp，两 seed 方向一致。
- [External-Test-4](../reports/within_event_champion_seed3407/final_external_test4_seed3407/README.md)（2026-12-09 单次执行，四个未见事件、78,621 栋）：B1 damage-only 0.263581 / four-class 0.372786 / accuracy 0.556543，B2 0.293290 / 0.393861 / 0.555780；B2 − B1 = +2.97 / +2.11 pp，95% CI（damage-only）[+1.87, +4.11] pp，accuracy 与 binary F1 的区间跨 0。可支持“跨事件外部测试中 B2 的损伤严重度 F1 高于 B1，但绝对水平很低”；不能支持外部泛化成功（两模型 accuracy 均低于多数类基线 0.787），也不能归因于单一 pre 图像因子；外部清单为重新生成（字节哈希与 seed42 版不同、样本级统计一致）。
