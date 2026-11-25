# 冠军式 Siamese 建筑掩膜实验方案

## 目标

当前 B2-4 已经包含双流、差分和 ordinal 辅助项，但仍然是建筑裁剪级的 pooled 分类器。这个方案把 B2-4 改成冠军方案风格的两阶段时相模型：先从灾前影像得到建筑区域，再在建筑区域内融合灾前和灾后 decoder 特征。

参考的是 xView2 第一名公开方案：先训练建筑定位模型，再把 encoder 转成共享权重的 pre/post Siamese 网络，在 decoder 后部融合两个时间点的特征，并使用损伤类别加权和 ordinal 损失。

- 官方方案：[DIUx-xView/xView2_first_place](https://github.com/DIUx-xView/xView2_first_place)
- 任务背景与 ordinal 损伤建模：[IBM xView2 方案介绍](https://www.ibm.com/think/insights/the-xview2-ai-challenge)

## 与当前 B2-4 的区别

| 项目 | 当前 B2-4 | 冠军式 B2 |
| --- | --- | --- |
| 输入 | pre/post building crop | pre/post larger crop |
| 建筑定位 | manifest crop + valid image mask | pre-only localization mask |
| 特征融合 | pooled encoder feature | late decoder feature |
| 差分 | pooled `abs(f_post-f_pre)` | dense `abs(f_post-f_pre)` |
| 损失 | CE + ordinal + binary/difficulty auxiliaries | masked CE + ordinal BCE + binary damage + mask Dice |
| 预测 | building-level pooled head | building-mask pooled ordinal heads |
| gate | quality gate, initial bias -3 | no residual gate in first run |
| 时相归一化 | robust pair z-score | first run disabled to preserve change magnitude |

这不是给现有 `run_full_pipeline.py` 增加几个 JSON 字段就能运行的配置。需要新增 `stage_b_damage/swin_t_b2_champion_maskpool/run_champion.py`，以及支持建筑 mask、decoder 特征和 masked pooling 的 dataset/model/evaluator。配置文件已经把接口和冻结值写全，避免实现过程中回退成旧 B2-4。

## 冻结数据合同

- manifest：`dataset/within_event_7events/manifest_classification.csv`
- manifest SHA256：`8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c`
- split map SHA256：`d586b076e99201db7998553f01314e4db05d42b5f2d8b6d1df800a7aaa38d3ce`
- data lock SHA256：`3177555c0fa446df65b08bcc4e043fedee8d4e1f103b9da0844732982da66b5f`
- Train / Val / sealed test：104,344 / 22,388 / 22,422
- 事件：Harvey、Matthew、Michael、Joplin、lower-puna、Moore、Tuscaloosa
- 计划种子：42、2026、3407

训练和验证都使用同一 building crop manifest。stage 1 的 mask 监督只允许来自训练标签或 manifest 中的建筑框/多边形；验证和 sealed test 只能使用 pre-localization 的预测 mask。

## 训练顺序

### Stage 1：灾前建筑定位

使用 pre image 训练 Swin-T U-Net/FPN 建筑定位分支。损失为 Dice + focal，按验证 Dice 选择 checkpoint。这个 checkpoint 同时初始化 stage 2 的 pre 和 post encoder，保留冠军方案对不同 nadir 和轻微配准误差的处理方式。

### Stage 2：双流损伤分级

两个时间点通过共享权重 encoder 和 decoder，计算：

```text
f_pre
f_post
abs(f_post - f_pre)
```

三个特征在 decoder 后部拼接并经过 1×1 projection。使用 pre-localization mask 做 masked mean pooling，输出四分类、binary damage 和三个 ordinal threshold heads：

```text
P(damage >= minor)
P(damage >= major)
P(damage >= destroyed)
```

第一版关闭 residual quality gate、pre dropout 和 robust pair z-score，避免时相信号在输入和融合阶段同时被压弱。后续再逐项恢复这些模块做消融。

## 评价与对照

主指标为 damaged-only Macro-F1；pooled Macro-F1、balanced accuracy、macro-AP、binary damage F1 和 event-macro F1 为辅助指标。成功标准冻结为：相对同 seed B1，damaged-only Macro-F1 至少提升 2 个百分点，并且按 tile 聚类的 95% bootstrap 区间下界大于 0。

每个 seed 至少保存以下对照：

1. 现有 post-only B1；
2. 相同 champion mask-pooling 架构但只输入 post 的 architecture control；
3. 真实 pre/post；
4. pre 置零；
5. 同一事件内打乱 pre。

真实 pre 相对 zero/shuffled pre 的下降才作为时相信息被使用的证据。所有阈值和分层规则只能从 train 估计，sealed test 在全部配置和 checkpoint 冻结后只评估一次。

## 运行状态

配置：[within_event_7events_b2_champion_maskpool_v1.json](../../configs/within_event_7events_b2_champion_maskpool_v1.json)

seed42 实现与冻结配置位于
[`stage_b_damage/swin_t_b2_champion_maskpool/`](../../stage_b_damage/swin_t_b2_champion_maskpool/)
和
[`within_event_7events_b2_champion_maskpool_seed42.json`](../../configs/within_event_7events_b2_champion_maskpool_seed42.json)。
真实 448 crop、train/val mask、stage1 forward/backward、stage2
forward/backward、localization checkpoint loading 和 B1 runtime smoke 已通过。
正式 seed42 GPU 训练完成后，结果须另建实验报告，不把 smoke 当作成绩。

