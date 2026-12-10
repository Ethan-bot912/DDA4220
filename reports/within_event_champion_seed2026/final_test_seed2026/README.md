# 7-event internal sealed test — B2 Champion seed2026

## 状态

在 seed2026 的 B2 权重、配置与七事件训练清单冻结后，对 7-event 事件内留出集执行的一次性评估。Test 共 **22,422 栋**建筑。

同 seed 的 **B1 post-only 基线尚未训练**（正在补跑，见分支更新）；因此本目录只记录 B2 的单独结果，**配对 bootstrap 与 B2 − B1 差值待 B1 完成后补**。

冻结对象：

| 项目 | 值 |
| --- | --- |
| 模型 | Champion B2 pre+post（448 crop、共享 Stage-1、mask 池化、ordinal + binary 头） |
| Best epoch | 6（11/20 轮早停） |
| Checkpoint SHA256 | `7f6219938c4dcb69f6a465b3252d559f7126e4dade99eeb2ea2325a7ccc89ce6` |
| 权重来源 | [Release `within-event-champion-b2-seed2026-20261209`](https://github.com/Ethan-bot912/DDA4220/releases/tag/within-event-champion-b2-seed2026-20261209) |
| 配置 | `configs/within_event_7events_b2_champion_maskpool_seed2026.json`（执行时字节来自 `15d3960`，文件 SHA256 `85c5f618…b56f`，canonical `d2f690fb…0a49`） |
| 共享 Stage-1 | seed42 定位权重 `9da72d7d…f94f`（epoch 19） |
| manifest | `8d5e4f48e8b368e5b8c93ba2d6b534c39deaa53e991ad8e7c137df536794e8c`（训练与 test 同一份） |
| 评估代码 | `b0e5aa6` 的 `stage_b_damage/swin_t_b2_champion_maskpool/evaluate_test_frozen.py --allow-test` |

## 总体结果

| 指标 | 数值 |
| --- | ---: |
| **Damage-only Macro-F1** | **0.719159** |
| Four-class Macro-F1 | 0.761190 |
| Accuracy | 0.798011 |
| Balanced Accuracy | 0.774749 |
| Binary Damage F1 | 0.864536 |
| Mask Dice（预测定位 mask vs GT） | 0.913312 |

## 分类别 F1

| 类别 | F1 | Support |
| --- | ---: | ---: |
| no_damage | 0.887282 | 12,875 |
| minor | 0.638072 | 4,551 |
| major | 0.706522 | 3,149 |
| destroyed | 0.812883 | 1,813 |

## 逐事件

| Event | n | four-class | damage-only | accuracy |
| --- | ---: | ---: | ---: | ---: |
| hurricane-harvey | 5,608 | 0.5604 | 0.4437 | 0.8220 |
| hurricane-matthew | 3,441 | 0.4735 | 0.5525 | 0.6716 |
| hurricane-michael | 5,270 | 0.5677 | 0.4911 | 0.6769 |
| joplin-tornado | 2,205 | 0.7717 | 0.7167 | 0.8680 |
| lower-puna-volcano | 428 | 0.5187 | 0.3726 | 0.9229 |
| moore-tornado | 3,355 | 0.8034 | 0.7453 | 0.9490 |
| tuscaloosa-tornado | 2,115 | 0.8057 | 0.7569 | 0.9040 |

## 与另外两个 seed 的 B2 test 对照

| seed | four-class | damage-only | accuracy |
| ---: | ---: | ---: | ---: |
| 42 | 0.760885 | 0.719591 | 0.795469 |
| 3407 | 0.764041 | 0.722815 | 0.799527 |
| **2026** | 0.761190 | 0.719159 | 0.798011 |

三个 seed 的 test 结果非常接近（damage-only 极差 0.37 pp），支持“B2 在该 test 划分上的 seed 波动很小”。

## 限制

- 单次 test 评估，且 B1 配对尚未完成，本目录**不能**给出 B2 − B1 差值或显著性。
- 单 seed 结果；三 seed 对照是描述性比较。
- 7-event internal spatial generalization，不是 cross-event 泛化。
- mask 池化在实现上来自 manifest 多边形 GT（配置声明与实现不一致，见实验卡限制）。
