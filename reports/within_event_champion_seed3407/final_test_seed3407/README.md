# 7-event internal sealed test — seed3407

## 状态

在 B1 与 B2 的配置、代码与 checkpoint 全部冻结后，对 7-event 事件内留出集执行的一次性评估。Test 共 **22,422 栋**建筑，183 个 `(event, tile_id)` tile。评估后没有依据 Test 结果训练、调参或重新挑选 checkpoint。

冻结对象：

| 模型 | Best epoch | Checkpoint SHA256 |
| --- | ---: | --- |
| B1 post-only Swin-T (224) | 16 | `8ba7cb27afd685f0abfac9ca19e091c33b56126069d3f052cfbc762a3dbbce1d` |
| Champion B2 pre+post (448) | 8 | `2008ffea8bc167c816428b492db592af8fd60ab91d7090c4596cc5a8e0c86983` |

B2 使用共享 Stage 1（seed42，epoch 19）：

```text
9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f
```

两者使用同一份 manifest：

```text
8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c
```

评估入口（代码 `b0e5aa6`）：

```bash
# B2
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.evaluate_test_frozen \
  --config <executed B2 config> --checkpoint <B2 best.pt> \
  --stage1-checkpoint <shared stage-1 best.pt> --allow-test \
  --output-dir runs/.../seed3407/damage/real/test
# B1
python -u stage_b_damage/swin_t_expanded/evaluate_b1.py \
  --config <executed B1 config> --checkpoint <B1 best.pt> \
  --split test --allow-test --output-dir runs/.../b1/seed3407/test
```

两份配置使用**训练时的字节**（B2 来自 `1f69ee9`，文件 SHA256 `be024142…2527`；B1 来自 `b0e5aa6`，`81fba199…0db2`），否则 evaluator 的 canonical config hash 校验会拒绝。

## 总体结果

| 指标 | B1 post-only | B2 pre+post | B2 − B1 |
| --- | ---: | ---: | ---: |
| **Damage-only Macro-F1** | 0.684448 | **0.722815** | **+3.8367 pp** |
| Four-class Macro-F1 | 0.735025 | **0.764041** | **+2.9016 pp** |
| Accuracy | 0.788422 | **0.799527** | +1.1105 pp |
| Balanced Accuracy | 0.724005 | **0.777252** | **+5.3247 pp** |
| Binary Damage F1 | 0.844677 | **0.865096** | +2.0419 pp |
| Macro-AP | 0.778585 | —（B2 记录为 mask Dice 0.913295） | — |

## 配对 tile bootstrap

按 `(event, tile_id)` 聚类，5,000 次 paired bootstrap，随机种子 42（22,422 行 / 183 tile）：

| B2 − B1 | Point | 95% CI Lower | 95% CI Upper |
| --- | ---: | ---: | ---: |
| **Damage-only Macro-F1** | **+0.038367** | **+0.025656** | **+0.054160** |
| Four-class Macro-F1 | +0.029016 | +0.017453 | +0.042438 |
| Accuracy | +0.011105 | −0.001264 | +0.023190 |
| Balanced Accuracy | +0.053247 | +0.039207 | +0.071356 |
| Binary Damage F1 | +0.020419 | +0.007389 | +0.035415 |

Damage-only Macro-F1 的点估计超过 2 个百分点，且 95% 区间下界大于 0，**满足预先冻结的成功条件**（与 seed42 相同）。Accuracy 的区间跨 0，不应单独作为优势证据。

## 分类别 F1

| 类别 | Support | B1 F1 | B2 F1 | B2 − B1 |
| --- | ---: | ---: | ---: | ---: |
| no_damage | 12,875 | 0.886755 | **0.887718** | +0.0963 pp |
| minor | 4,551 | 0.603198 | **0.640707** | +3.7509 pp |
| major | 3,149 | 0.645912 | **0.708110** | +6.2198 pp |
| destroyed | 1,813 | 0.804236 | **0.819629** | +1.5393 pp |

提升集中在 minor 与 major，与验证集上的观察一致。

混淆矩阵（行 = 真值，列 = 预测，顺序 no / minor / major / destroyed）：

```text
B2: [[10863, 1760,   73,  180],
     [  619, 3406,  391,  114],
     [   84,  888, 2113,  124],
     [   32,   48,  182, 1545]]
```

逐建筑预测与混淆矩阵保存在受控运行目录，不进入普通 Git；本目录保留完整 metrics 与 bootstrap 记录。

## 逐事件 Damage-only Macro-F1

| Event | n | B1 | B2 | B2 − B1 |
| --- | ---: | ---: | ---: | ---: |
| hurricane-harvey | 5,608 | 0.3783 | **0.4551** | +7.68 pp |
| hurricane-matthew | 3,441 | 0.5541 | **0.5596** | +0.55 pp |
| hurricane-michael | 5,270 | 0.4495 | **0.5112** | +6.17 pp |
| joplin-tornado | 2,205 | 0.6965 | **0.7134** | +1.69 pp |
| lower-puna-volcano | 428 | **0.3950** | 0.3802 | −1.48 pp |
| moore-tornado | 3,355 | 0.7201 | **0.7566** | +3.65 pp |
| tuscaloosa-tornado | 2,115 | 0.7346 | **0.7429** | +0.83 pp |

`lower-puna-volcano` 只有 428 栋、minor/major support 很小（9/4），其事件内结果不能单独作为稳定结论；它是唯一 B2 低于 B1 的事件。事件间差异（0.38–0.76）远大于两模型差异（≤7.7 pp）。

## 与 seed42 的一致性

| 指标 | seed42 test | seed3407 test | seed3407 − seed42 |
| --- | ---: | ---: | ---: |
| B1 damage-only | 0.697437 | 0.684448 | −1.30 pp |
| B2 damage-only | 0.719591 | 0.722815 | +0.32 pp |
| B1 four-class | 0.741624 | 0.735025 | −0.66 pp |
| B2 four-class | 0.760885 | 0.764041 | +0.32 pp |
| **B2 − B1（damage-only）** | **+2.22 pp** | **+3.84 pp** | — |

两个 seed 的差值方向一致、量级同阶；seed3407 的 B2 略高于 seed42 的 B2，B1 略低，因此差值更大。**这支持“Champion 管线在 7-event 事件内留出集上稳定优于 224 post-only 基线”，但仍受下面的限制约束。**

## 限制

- 单 seed（seed3407）单独成表；与 seed42 的对照是两 seed 的描述性比较，不是三 seed 均值 ± 标准差。
- B1 与 B2 是**完整管线对照**（224 单分支 vs 448 双流 + 定位 + mask 池化 + ordinal 头），不能把差值归因于“灾前影像”单一因子。
- 这是 **7-event internal spatial generalization**（同事件、不同 tile），不是 cross-event generalization；External-Test-4 是另一个独立评估，两者不能合并。
- Test 只执行这一次；后续不得依据该成绩修改模型、重新挑 epoch 或改预注册成功条件。
- B1 的 metrics 文件不含 macro-AP/逐类别概率以外的字段；其 binary damage F1 由 bootstrap 记录的 point 估计给出（0.844677）。
