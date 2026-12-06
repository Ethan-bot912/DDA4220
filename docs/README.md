# 文档导航

[项目首页](../README.md) · [实验索引](../reports/README.md) · [推送规则](../CONTRIBUTING.md)

## 阅读顺序

1. 阅读[环境安装](../SETUP.md)与[数据准备](../DATASET.md)，确认具体实验的适用范围。
2. 从[实验索引](../reports/README.md)选择协议和结果；复核成果不必重新训练。
3. 新实验使用[实验管理规则](experiment_management.md)和[实验卡模板](templates/experiment_card.md)。

## 按用途找文档

| 用途 | 文档 |
| --- | --- |
| 研究过程与后续计划 | [研究历史](research_history.md)、[研究计划](research_plan.md) |
| 四事件复现 | [权重与验证复核](../REPRODUCE_AND_DIAGNOSE.md) |
| 四事件历史协议与运行指南 | [协议](../reports/PHASE3_PROTOCOL.md)、[历史运行指南](../reports/READY_TO_RUN.md) |
| 扩大实验 | [入口](expanded_experiment/START_HERE.md)、[数据](expanded_experiment/DATA.md)、[运行](expanded_experiment/RUN.md)、[排障](expanded_experiment/TROUBLESHOOTING.md)、[交付](expanded_experiment/COLLABORATION.md)、[参考机验收](expanded_experiment/LOCAL_VALIDATION.md) |
| 事件内原始基线 | [实验卡](../reports/within_event_mm/original_baseline/README.md)、[冻结协议](within_event_mm/PROTOCOL_v3.md)、[发布与复现](within_event_mm/PUBLICATION_PLAN.md) |
| Swin-T B2 后续改进 | [配准、双流差分、warm-start、hard negative 与校准方案](expanded_experiment/B2_SWINT_IMPROVEMENT_PLAN.md)；[v2 结果、源码与证据](../reports/swin_t_b2_optimized_v2_seed42/README.md) |
| 7 事件内 Swin-T 对照（计划） | [B1、B2-simple、B2-4 冻结方案](expanded_experiment/WITHIN_EVENT_7EVENT_SWINT_COMPARISON_PLAN.md)、[实验卡](../reports/within_event_swin_t_7events/README.md) |
| 7 事件内 Champion-style seed42 | [Stage 1/Stage 2 全部结果、比较与限制](../reports/within_event_champion_seed42/README.md) |
| 7 事件训练前必读 | [实验预警手册](expanded_experiment/SEVEN_EVENT_EXPERIMENT_WARNING_MANUAL_ZH.md) |
| Champion 共享 Stage 1 | [七事件权重、清单与多 seed 配置](expanded_experiment/CHAMPION_SHARED_STAGE1_PACKAGE_README_ZH.md) |
| 提速的证据与适用边界 | [训练与效率说明](training.md) |
| 实验身份、种子与记录 | [实验管理](experiment_management.md) |
| 课程写作 | [paper 入口](../paper/README.md) |

## 目录边界

`docs/`解释规则与方法；`configs/`保存实际参数；`reports/`保存精选结果和分析；`paper/`组织文章。实验卡作为实验目录的 README，链接配置、运行和证据，避免重复维护数份参数表。

`output/`是执行时产生的原始记录，`dataset/`是运行数据，`cache/`是可重建的裁剪缓存，`.venv/`是本机环境。它们不是文档归档目的地；精选证据另按推送规则发布。现有少量缓存元数据是证据，不包含大型缓存数组。
