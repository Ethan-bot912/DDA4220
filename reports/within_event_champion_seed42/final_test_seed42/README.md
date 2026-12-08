# 7-event internal sealed test — seed42

## 状态

在 B1 和 B2 的配置、代码与 checkpoint 全部冻结后，本目录记录 7-event internal sealed test 的一次性评估结果。Test 共 22,422 栋建筑。评估后没有根据 Test 结果训练、调参或更换 checkpoint。

冻结对象：

| 模型 | Best epoch | Checkpoint SHA256 |
| --- | ---: | --- |
| B1 post-only Swin-T | 3 | `032c3a2ca4a29169496f7c3c77a95ae278d5c35258cf431a7dc7fc79d753f4ca` |
| Champion B2 pre+post | 10 | `505c804ebaf972362892c477f8bdc43cf0fb16885804a83f1de052b7ab0e5b93` |

两者使用同一份 manifest：

```text
8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c
```

B2 使用共享 Stage 1 Epoch 19：

```text
9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f
```

## 总体结果

| 指标 | B1 post-only | B2 pre+post | B2 − B1 |
| --- | ---: | ---: | ---: |
| **Damage-only Macro-F1** | 0.697437 | **0.719591** | **+2.2154 pp** |
| Four-class Macro-F1 | 0.741624 | **0.760885** | **+1.9261 pp** |
| Accuracy | 0.784810 | **0.795469** | **+1.0659 pp** |
| Balanced Accuracy | 0.755828 | **0.772627** | **+1.6799 pp** |
| Binary Damage F1 | 0.841994 | **0.863612** | **+2.1618 pp** |
| Macro-AP | 0.806529 | **0.811311** | **+0.4782 pp** |

分类别 F1：

| 类别 | B1 F1 | B2 F1 | B2 − B1 |
| --- | ---: | ---: | ---: |
| no_damage | 0.874184 | **0.884766** | +1.0582 pp |
| minor | 0.621126 | **0.638617** | +1.7491 pp |
| major | 0.680090 | **0.705241** | +2.5150 pp |
| destroyed | 0.791095 | **0.814916** | +2.3821 pp |

## 配对 Tile Bootstrap

按 `(event, tile_id)` 聚类，使用 5,000 次 paired bootstrap，随机种子 42：

| B2 − B1 | Point | 95% CI Lower | 95% CI Upper |
| --- | ---: | ---: | ---: |
| **Damage-only Macro-F1** | **+0.022154** | **+0.007460** | **+0.044057** |
| Four-class Macro-F1 | +0.019261 | +0.006861 | +0.036958 |
| Accuracy | +0.010659 | -0.000963 | +0.024356 |
| Balanced Accuracy | +0.016799 | +0.003812 | +0.035217 |
| Binary Damage F1 | +0.021618 | +0.009461 | +0.036306 |

Damage-only Macro-F1 相对 B1 的点估计超过 2 个百分点，并且 95% 区间下界大于 0，满足预先冻结的成功条件。

## 逐事件 Damage-only Macro-F1

| Event | B1 | B2 | B2 − B1 |
| --- | ---: | ---: | ---: |
| hurricane-harvey | 0.347190 | 0.460957 | **+11.3766 pp** |
| hurricane-matthew | 0.553956 | 0.551991 | -0.1965 pp |
| hurricane-michael | 0.489071 | 0.490906 | +0.1836 pp |
| joplin-tornado | 0.704320 | 0.726857 | +2.2537 pp |
| lower-puna-volcano | 0.308333 | 0.385611 | +7.7277 pp |
| moore-tornado | 0.714752 | 0.764412 | +4.9659 pp |
| tuscaloosa-tornado | 0.727659 | 0.758335 | +3.0676 pp |

`lower-puna-volcano` 的 minor/major support 很小，其事件内结果不能单独作为稳定结论。

## 限制

- 这是单 seed 的 result；没有三 seed 均值和样本标准差。
- B1 与 B2 是完整 pipeline 对照：B1 是 224-crop post-only，B2 是 448-crop Champion pre/post，不能把差异全部归因于 pre 图像一个因素。
- 本测试是 seven-event internal spatial generalization，不是 cross-event generalization。
- External-Test-4 后来在独立的四事件冻结清单上执行一次，结果见 [External-Test-4 报告](../final_external_test4_seed42/README.md)；本页数字仍是原七事件 internal test，两者不能合并。
- Test 只执行了这一次；后续不得依据该成绩修改模型或重新挑选 checkpoint。

## 文件

- [B1 full metrics](b1_metrics_full.json)
- [B1 evaluator record](b1_metrics.json)
- [B2 full metrics](b2_metrics_full.json)
- [B2 frozen evaluator record](b2_metrics_test.json)
- [Paired tile bootstrap](paired_bootstrap.json)

逐建筑预测和 checkpoint 保留在本地受控备份，不进入普通 Git。
