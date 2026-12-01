# Champion-style B2 seed42 完整实验报告

**日期：** 2026-12-01  
**状态：** 已完成，第 8 轮后早停  
**测试集：** 未读取  
**代码分支：** `exp/champion-seed42`

## 1. 结论摘要

本次完成了从 Stage 1 建筑定位到 Stage 2 损伤分类的 champion-inspired
Siamese Swin-T 流程，但最终的 Stage 2 模型没有学到有效的损伤分类能力。

验证集上 8 个 epoch 全部把 22,388 栋建筑预测为 `no_damage`。因此：

- 损伤类别 Macro-F1 为 **0**
- 二分类损伤 F1 为 **0**
- Balanced Accuracy 只有 **0.25**
- Accuracy 为 **57.5085%**，等于多数类占比
- 全类别 Macro-F1 为 **0.182557**
- Stage 2 在损失下降的同时发生了明显的多数类坍缩

该结果没有达到相对 B1 提升至少 2 个百分点的预定成功标准，不能作为有效
B2 优化结果使用。

## 2. 实验范围

本轮采用 7 个灾害事件的 event-internal 数据划分，固定训练集
104,344 栋建筑、验证集 22,388 栋建筑和 sealed test 22,422 栋建筑。
训练和验证过程中未读取 sealed test。

运行流程：

1. Stage 1 使用灾前影像训练 Swin-T U-Net 建筑定位模型。
2. Stage 2 将 Stage 1 权重复制到共享权重的灾前、灾后两个 Swin-T 分支。
3. 在 decoder 的 late-fusion 阶段拼接 `f_pre`、`f_post` 和
   `abs(f_post - f_pre)`。
4. 通过预测的灾前建筑 mask 做 masked mean pooling。
5. 使用四分类头、ordinal thresholds 和二分类损伤头预测损伤等级。

## 3. 数据与版本

| 项目 | 值 |
| --- | --- |
| Seed | 42 |
| Train / Val / sealed test | 104,344 / 22,388 / 22,422 |
| Manifest SHA256 | `8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c` |
| Split-map SHA256 | `d586b076e99201db7998553f01314e4db05d42b5f2d8b6d1df800a7aaa38d3ce` |
| Config SHA256 | `780b05b54bbef41f72d29a4b0ac722ec0e9d55765e5544d9266dbc256f6fb702` |
| Python | 3.10.12 |
| PyTorch | 2.4.0a0 NVIDIA nv24.06 |
| CUDA runtime | 12.5 |
| GPU | NVIDIA RTX 2080 Ti, 11,264 MiB |

## 4. Stage 1 建筑定位

| 指标 | 结果 |
| --- | ---: |
| Epochs | 20 / 20 |
| Best epoch | 19 |
| Best validation Dice | **0.933284** |
| Epoch 20 validation Dice | 0.933257 |
| Best validation BCE | 0.031378 |
| Epoch compute time | 142,829.27 s |

Stage 1 本身完成了有效学习：验证 Dice 从第 1 轮的 0.909511 提升至第 19 轮的
0.933284，之后没有继续提升。最终采用第 19 轮 checkpoint。

Stage 1 指标只表示建筑 mask 定位质量，不是最终的损伤分类准确率。

## 5. Stage 2 损伤分类

### 5.1 最终指标

所有 epoch 的验证指标完全相同，按“并列时保留较早 epoch”的规则选择了
Epoch 1。

| 指标 | 结果 |
| --- | ---: |
| 完成轮次 | 8 / 20 |
| Best epoch | 1 |
| Accuracy | 0.575085 |
| 全类别 Macro-F1 | 0.182557 |
| 损伤类 Macro-F1 | **0** |
| Binary damage F1 | **0** |
| Balanced Accuracy | 0.250000 |
| Mask Dice | 0.930643 |
| 已完成的 8 轮计算时间 | 98,372.72 s（27 小时 19 分 33 秒） |
| 恢复后训练会话记录 | 61,740.71 s（17 小时 09 分） |

### 5.2 混淆矩阵

| True \ Predicted | no_damage | minor | major | destroyed |
| --- | ---: | ---: | ---: | ---: |
| no_damage | 12,875 | 0 | 0 | 0 |
| minor | 4,551 | 0 | 0 | 0 |
| major | 3,149 | 0 | 0 | 0 |
| destroyed | 1,813 | 0 | 0 | 0 |

混淆矩阵从第 1 轮开始就没有变化。

### 5.3 逐轮结果

| Epoch | Accuracy | Macro-F1 | 损伤类 Macro-F1 | 用时（秒） |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.575085 | 0.182557 | 0 | 12,159.80 |
| 2 | 0.575085 | 0.182557 | 0 | 12,244.70 |
| 3 | 0.575085 | 0.182557 | 0 | 12,239.90 |
| 4 | 0.575085 | 0.182557 | 0 | 12,394.90 |
| 5 | 0.575085 | 0.182557 | 0 | 12,404.20 |
| 6 | 0.575085 | 0.182557 | 0 | 12,337.80 |
| 7 | 0.575085 | 0.182557 | 0 | 12,325.70 |
| 8 | 0.575085 | 0.182557 | 0 | 12,265.76 |

## 6. 与 B1 seed42 对比

| 模型 | Accuracy | 全类别 Macro-F1 | Balanced Accuracy | Best epoch |
| --- | ---: | ---: | ---: | ---: |
| B1 post-only Swin-T | **0.779212** | **0.724051** | **0.724445** | 10 |
| Champion-style B2 | 0.575085 | 0.182557 | 0.250000 | 1 |
| 差值（B2 - B1） | -0.204127 | -0.541494 | -0.474445 | — |

Champion-style B2 比 B1：

- Accuracy 低 **20.41 个百分点**
- 全类别 Macro-F1 低 **54.15 个百分点**
- Balanced Accuracy 低 **47.44 个百分点**
- 损伤类别 Macro-F1 从 B1 的有效分类水平降至 **0**

## 7. 失败分析

### 7.1 已确认现象

- 训练总损失从约 1.566 下降到 0.874，训练过程并非完全静止。
- 验证预测始终是单一 `no_damage`。
- 所有损伤类别的 precision、recall 和 F1 始终为 0。
- Mask Dice 维持约 0.931，说明 Stage 1 的空间定位仍在工作，失败集中在
  Stage 2 的损伤表征和分类头。
- 四分类、ordinal 和 binary 推理结果都没有表现出可用区分度。

### 7.2 尚不能确定的根因

当前只有一条失败运行，尚不能把坍缩唯一归因于某一处代码。需要进一步排查：

1. late-fusion 特征或 masked pooling 特征是否有效传入分类头。
2. 四分类、ordinal 与 binary loss 的组合是否存在梯度尺度或优化冲突。
3. 类别采样和 class weights 是否导致优化目标与验证 argmax 不一致。
4. EMA 权重是否在早期已经坍缩。
5. Stage 1 decoder 权重复制是否与 Stage 2 参数命名完全匹配。
6. Swin-T 特征在 448 crop 和当前显存限制下是否被意外截断或归一化错误。

## 8. 运行稳定性修改

正式训练曾发生 4 次 DataLoader worker OOM。为保证训练完成，调整了运行层参数：

- `--num-workers 2`
- `--max-open-files 4`
- 每 2,000 batch 重建 DataLoader iterator
- `GDAL_CACHEMAX=128`
- `VSI_CACHE=FALSE`
- `MALLOC_ARENA_MAX=1`
- OpenMP、MKL、OpenBLAS、NumExpr 均为单线程

这些修改没有改变模型结构、seed、数据划分、batch size、损失函数或训练轮数。
所有失败日志均已保留。

## 9. 可复现信息

训练入口：

```bash
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage \
  --config configs/within_event_7events_b2_champion_maskpool_seed42.json \
  --output-dir runs/within_event_7events/b2_champion_maskpool/seed42/damage/real \
  --intervention real \
  --device cuda \
  --resume \
  --num-workers 2 \
  --max-open-files 4 \
  --max-tasks-per-child 2000
```

关键哈希：

- Stage 1 best checkpoint:
  `9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f`
- Stage 2 best checkpoint:
  `9b4115f37921f5dbb0977aec3a165dd1059bbc7dd3edad51b6f4f955ab0bf30b`
- Stage 2 last checkpoint:
  `412272a993e66878e4240d49dbbc2976971f638ca2f0e6c3d7bb17b479c28f43`

## 10. 备份与证据

HPC 最终备份：

```text
/124090403/dda_smoke/backups/final_champion_seed42_20261201_003402
```

本地最终备份：

```text
E:\DDA4220-champion-seed42-backups\final_champion_seed42_20261201_003402
```

本地共有 98 个文件，其中 97 个受 `SHA256SUMS` 管理；与 HPC 源端校验无差异，
总大小约 9.65 GB。

## 11. 结论与建议

本轮实验的工程流程成功完成，Stage 1 定位结果良好，但 Stage 2 模型完全坍缩为
多数类分类器。这个结果应作为失败对照保留，不能据此声称 champion-style
late fusion 有效，也不应继续消耗 12 个 epoch 或另开 seed42 之后的 seed，
直到根因被定位。

建议下一步优先做小规模诊断，而不是继续长时间训练：

1. 在 1,000–2,000 个训练/验证样本上检查每个类别的预测分布。
2. 分别关闭 ordinal、binary 和 mask loss，观察分类头 logits 和梯度。
3. 用 post-only 输入运行同一 head，建立架构对照。
4. 验证 masked pooling 前后的特征是否存在类别信息。
5. 检查 Stage 1 参数复制清单和 EMA 初始状态。
6. 修复坍缩后，再启动完整 seed42，并与其他 seed 做配对比较。

## 12. 文件索引

- [机器可读最终结果](summary.json)
- [完整逐轮历史](history.jsonl)
- [训练配置](../../../configs/within_event_7events_b2_champion_maskpool_seed42.json)
- [源码](../../../stage_b_damage/swin_t_b2_champion_maskpool/)
- [源码哈希](SOURCE_SHA256SUMS.txt)
- [checkpoint 哈希](checkpoint_hashes.txt)
- [英文实验卡](README.md)

