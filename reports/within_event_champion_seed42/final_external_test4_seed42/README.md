# External-Test-4 — frozen seed42 checkpoints

## 状态

在 seed42 的 B1/B2 权重、原七事件训练清单和外部四事件清单全部冻结后，对同一批 cross-event 建筑执行一次外部测试。没有重新训练、调参或根据外部结果更换 checkpoint。

外部事件：

- `nepal-flooding`
- `santa-rosa-wildfire`
- `guatemala-volcano`
- `sunda-tsunami`

测试数据包含 1,172 个配对 tile、78,621 栋已标注建筑；有损伤标签的预测覆盖 1,055 个 tile。另有 4,537 个 `un-classified` 建筑被排除。

冻结对象：

| 模型 | Best epoch | Checkpoint SHA256 |
| --- | ---: | --- |
| B1 post-only Swin-T | 3 | `032c3a2ca4a29169496f7c3c77a95ae278d5c35258cf431a7dc7fc79d753f4ca` |
| Champion B2 pre+post Swin-T | 10 | `505c804ebaf972362892c477f8bdc43cf0fb16885804a83f1de052b7ab0e5b93` |

B2 使用共享 Stage 1 Epoch 19：

```text
9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f
```

两种清单严格分开：

```text
training manifest  8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c
external manifest  81b52569e27224585eae0475e0180ed9fb47e0abf75a7563c2d27cc91806f81f
```

## 总体结果

| 指标 | B1 post-only | B2 pre+post | B2 − B1 |
| --- | ---: | ---: | ---: |
| **Damage-only Macro-F1** | 0.230290 | **0.272172** | **+4.1881 pp** |
| Four-class Macro-F1 | 0.310674 | **0.374161** | **+6.3487 pp** |
| Accuracy | 0.428054 | **0.536930** | **+10.8877 pp** |
| Balanced Accuracy | **0.479824** | 0.444592 | **−3.5232 pp** |
| Binary Damage F1 | **0.417204** | 0.402422 | **−1.4782 pp** |
| Macro-AP | 0.397020 | **0.428341** | **+3.1322 pp** |

按 `(event, tile_id)` 聚类、使用 5,000 次 paired bootstrap：

| B2 − B1 | Point | 95% CI lower | 95% CI upper |
| --- | ---: | ---: | ---: |
| Damage-only Macro-F1 | **+0.041881** | **+0.029696** | **+0.053152** |
| Four-class Macro-F1 | **+0.063487** | **+0.046985** | **+0.079787** |
| Accuracy | **+0.108877** | **+0.076941** | **+0.140817** |
| Balanced Accuracy | −0.035232 | −0.050115 | −0.020281 |
| Binary Damage F1 | −0.014782 | −0.031995 | +0.001853 |

B2 在损伤严重度 F1、四分类 F1 和准确率上优于 B1，但 balanced accuracy 与 binary damage F1 没有同向提升。因此不能把结果概括为 B2 在所有口径上都更好。

## 分类别结果

| 类别 | Support | B1 F1 | B2 F1 | B2 − B1 |
| --- | ---: | ---: | ---: | ---: |
| no_damage | 61,877 | 0.551824 | **0.680128** | +12.8303 pp |
| minor | 5,281 | **0.203558** | 0.110980 | −9.2578 pp |
| major | 4,939 | 0.049005 | **0.116797** | +6.7792 pp |
| destroyed | 6,524 | 0.438309 | **0.588737** | +15.0429 pp |

Sunda-Tsunami 没有 `minor` 支持样本，因此该事件的 minor F1 不可估计；缺失类不应被解释为模型在该类上得零分。

## 逐事件结果

| Event | Buildings | B1 Acc | B2 Acc | B1 Damage-F1 | B2 Damage-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| guatemala-volcano | 813 | 0.822878 | **0.891759** | 0.243386 | **0.378454** |
| nepal-flooding | 41,582 | 0.224111 | **0.538045** | 0.121549 | **0.161811** |
| santa-rosa-wildfire | 21,869 | **0.717637** | 0.499886 | **0.321712** | 0.306065 |
| sunda-tsunami | 14,357 | 0.555269 | **0.570036** | 0.021150 | **0.031088** |

事件间差异非常大。Nepal 的总体提升明显，但 Santa Rosa 的 accuracy 下降约 21.78 个百分点。Guatemala 只有 813 栋建筑，Sunda 的 minor 支持为零，这两个 event-level 数字不能单独作为稳定结论。

## 解释与限制

- 四个事件均不在七事件训练清单中，这是 cross-event external test，不是原内部 sealed test 的重复评估。
- 外部多数类基线为 61,877 / 78,621 = **0.787029 accuracy**。B1 和 B2 的外部 accuracy 都低于该多数类基线，说明跨事件域偏移仍是主要问题，当前结果不能表述为外部泛化成功。
- B1 与 B2 也是完整 pipeline 对照：B1 为 224-crop post-only，B2 为 448-crop Champion pre/post。差异不能全部归因于 pre 图像。
- 只有 seed42，没有三个 seed 的外部均值和标准差。
- Test 只评估一次；外部结果不得用于继续调参、重新选择 epoch 或修改预注册成功条件。
- B2 的 external mask Dice 为 0.855709。B1 是 post-only 分类器，没有可直接配对的定位 mask 指标。

B2 最终推断使用 batch 8、16 个预处理 worker、每个 worker 最多打开 2 个影像，并设置 `GDAL_CACHEMAX=64`。这些只改变评估吞吐和内存占用，不改变权重、crop、对齐算法或单样本输出；此前的单进程/original-worker 尝试在完整写出结果前被平台 16 GB cgroup 限制终止。

## 文件

- [Metrics summary](metrics_summary.json)
- [Paired tile bootstrap](paired_bootstrap.json)
- [External manifest summary](external_manifest.json)

完整逐建筑预测和完整 metrics 保存在受控运行目录，不提交到普通 Git：

```text
B1 predictions SHA256  948b2a3130e380ff4e3fa20c332bf7ce9ccfe5c86a8093f9e5ad193477a3478b
B2 predictions SHA256  fd128c1f8659f0243c1fce08044dcefb4ffceef4ed0122e62d8f483d70f34832
```
