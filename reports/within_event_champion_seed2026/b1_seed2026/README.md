# B1 original post-only Swin-T (224) — 七事件 seed 2026 / attempt01

## 运行身份

| 字段 | 值 |
| --- | --- |
| experiment_id | `within_event_7events_b1_seed2026_bs16_v1` |
| 模型 / 初始化 | Swin-T + ImageNet1K_V1，单分支 post-only，224 crop |
| seed | 2026 |
| 状态 | 完成 20/20 轮，best epoch 11 |
| 配置 | `configs/within_event_7events_b1_seed2026.json`（执行时字节，来自 `b0e5aa6`） |
| 配置文件 SHA256 | `e4078693267a8526fc49d2168c3703f4b18d6d1fc6ec0fd5b88424e0121980f0` |
| canonical config SHA256（summary 内） | `3c76120bfa74e79c27a84b1eaae320fda469f6cf21235164091c6d01feed98c7` |
| manifest SHA256 | `8d5e4f48e8b368e5b8c93ba2d6b534c39deaa53e991ad8e7c137df536794e8c` |
| 训练 / 验证行数 | 104,344 / 22,388 |
| 硬件 | NVIDIA GeForce RTX 2080 Ti 11 GB |
| 软件 | Python 3.10.12，torch 2.4.0a0 (NVIDIA 24.06)，torchvision 0.19.0a0，numpy 1.24.4，rasterio 1.4.3 |
| 运行设置 | `--num-workers 4 --max-open-files 64`，AMP、pin_memory、persistent workers、channels_last |
| 总训练时长 | 11,585.7 s ≈ **3.22 h**（20 轮，平均 9.7 min/轮） |
| sealed test | 训练时未评估（`test_evaluated=false`）；后续单独评估，见 [final_test_seed2026](../final_test_seed2026/README.md) 与 [final_external_test4_seed2026](../final_external_test4_seed2026/README.md) |

本运行此前从未训练过（输出目录为空），2026-12-10 首次执行；与此前发布的 WE-SWIN-7 B1 seed2026（`exp/within-event-7events-setup` 分支、2026-11-19）是**不同的运行**，两者不互为续跑，也不应合并统计。

## 逐轮验证记录

选点指标是 pooled 四类 Macro-F1。

| epoch | pooled Macro-F1 | accuracy | balanced acc |
| ---: | ---: | ---: | ---: |
| 1 | 0.6872 | 0.7539 | 0.7275 |
| 2 | 0.7088 | 0.7550 | 0.7365 |
| 3 | 0.7084 | 0.7593 | 0.7501 |
| 4 | 0.6898 | 0.7433 | 0.7274 |
| 5 | 0.7191 | 0.7651 | 0.7361 |
| 6 | 0.7160 | 0.7788 | 0.7210 |
| 7 | 0.7188 | 0.7771 | 0.7177 |
| 8 | 0.7161 | 0.7630 | 0.7325 |
| 9 | 0.6973 | 0.7531 | 0.7207 |
| 10 | 0.7186 | 0.7741 | 0.7151 |
| **11** | **0.7239** | 0.7845 | 0.7130 |
| 12 | 0.7155 | 0.7762 | 0.7156 |
| 13 | 0.7094 | 0.7733 | 0.7053 |
| 14 | 0.7129 | 0.7785 | 0.7014 |
| 15 | 0.7169 | 0.7818 | 0.7097 |
| 16 | 0.7124 | 0.7819 | 0.6924 |
| 17 | 0.7165 | 0.7811 | 0.7028 |
| 18 | 0.7179 | 0.7835 | 0.7015 |
| 19 | 0.7144 | 0.7804 | 0.6992 |
| 20 | 0.7189 | 0.7835 | 0.7039 |

配置无早停，跑满 20 轮；最佳为第 11 轮。

## 最佳轮（epoch 11）验证结果

| 指标 | 数值 |
| --- | ---: |
| pooled Macro-F1 | **0.723925** |
| accuracy | 0.784483 |
| balanced accuracy | 0.712951 |
| macro-AP | 0.753840 |

分类别 F1：no_damage 0.883334 / minor 0.624325 / major 0.639379 / destroyed 0.748660。

## 与另外两个 seed 的 B1 验证结果对照

| seed | best epoch | pooled Macro-F1 |
| ---: | ---: | ---: |
| 42 | 10 | 0.724051 |
| 3407 | 16 | 0.726170 |
| **2026** | 11 | **0.723925** |

三个 seed 的 pooled 验证极差 **0.22 pp**。

## 文件

| 文件 | 内容 |
| --- | --- |
| [history.jsonl](history.jsonl) | 20 轮逐轮记录 |
| [summary.json](summary.json) | 最终记录（配置、超参、加速设置、最佳轮） |
| [run_metadata.json](run_metadata.json) | 运行身份与环境 |
| [checkpoint_hashes.txt](checkpoint_hashes.txt) | best / last 的 SHA256 |
| [SOURCE_SHA256SUMS.txt](SOURCE_SHA256SUMS.txt) | 配置、manifest 与训练源码的 SHA256 |

## 复现

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python -u stage_b_damage/swin_t_expanded/train_b1.py \
  --config configs/within_event_7events_b1_seed2026.json \
  --device cuda --num-workers 4 --max-open-files 64 \
  --output-dir runs/within_event_7events/b1/seed2026
```

必须用脚本路径调用（`train_b1.py` 内部为平铺导入，用 `-m` 会被仓库根的 `dataset/` 软链接遮蔽）。
