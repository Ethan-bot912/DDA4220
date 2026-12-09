# B1 原始 post-only Swin-T（224）— 七事件 seed 3407 / attempt01

## 运行身份

| 字段 | 值 |
| --- | --- |
| experiment_id | `within_event_7events_b1_seed3407_bs16_v1` |
| 模型 / 初始化 | Swin-T + ImageNet1K_V1，单分支 post-only，224 crop |
| seed | 3407 |
| 状态 | 完成 20/20 轮，best epoch 16 |
| 配置 | [configs/within_event_7events_b1_seed3407.json](../../../configs/within_event_7events_b1_seed3407.json)（执行时字节，来自 `b0e5aa6`） |
| 配置文件 SHA256 | `81fba19941c661e3db1f2abbef2a4c638480f3d78f4cbceac044577f0a860db2` |
| canonical config SHA256（summary 内） | `7053811f5db63b9d4535af8e71c86ade47ced2a5031952a4ee90be0d151d0573` |
| manifest SHA256 | `8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c` |
| 训练 / 验证行数 | 104,344 / 22,388 |
| 硬件 | NVIDIA GeForce RTX 2080 Ti 11 GB |
| 软件 | Python 3.10.12，torch 2.4.0a0 (NVIDIA 24.06)，torchvision 0.19.0a0，numpy 1.24.4，rasterio 1.4.3 |
| 运行设置 | `--num-workers 4 --max-open-files 64`，AMP 开启、pin_memory、persistent workers、channels_last |
| 总训练时长 | 11,570 s ≈ **3.21 h**（20 轮，平均 9.6 min/轮） |
| sealed test | 未评估（`test_evaluated: false`） |

## 逐轮验证记录

指标为 val（22,388 栋）。选点指标是 pooled 四类 Macro-F1。

| epoch | pooled Macro-F1 | accuracy | balanced acc | 单轮 (min) |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.6993 | 0.7482 | 0.7168 | 9.5 |
| 2 | 0.7112 | 0.7548 | 0.7455 | 9.6 |
| 3 | 0.7085 | 0.7586 | 0.7212 | 9.6 |
| 4 | 0.7174 | 0.7805 | 0.7315 | 9.7 |
| 5 | 0.7141 | 0.7604 | 0.7314 | 9.6 |
| 6 | 0.7237 | 0.7766 | 0.7359 | 9.6 |
| 7 | 0.7180 | 0.7768 | 0.7290 | 9.7 |
| 8 | 0.7246 | 0.7772 | 0.7282 | 9.6 |
| 9 | 0.7174 | 0.7835 | 0.7013 | 9.6 |
| 10 | 0.7215 | 0.7792 | 0.7157 | 9.5 |
| 11 | 0.7191 | 0.7814 | 0.7144 | 9.5 |
| 12 | 0.7135 | 0.7775 | 0.7057 | 9.5 |
| 13 | 0.7150 | 0.7827 | 0.7095 | 9.6 |
| 14 | 0.7126 | 0.7797 | 0.7006 | 9.6 |
| 15 | 0.7230 | 0.7832 | 0.7123 | 9.7 |
| **16** | **0.7262** | **0.7873** | **0.7140** | 9.5 |
| 17 | 0.7233 | 0.7836 | 0.7069 | 9.9 |
| 18 | 0.7253 | 0.7877 | 0.7097 | 9.7 |
| 19 | 0.7224 | 0.7853 | 0.7071 | 9.6 |
| 20 | 0.7213 | 0.7852 | 0.7050 | 9.5 |

该配置没有早停（`epochs: 20`，无 `early_stopping_patience`），跑满 20 轮；选择 epoch 16 的 `best.pt`。

## 最佳轮（epoch 16）分类别结果

| 类别 | precision | recall | F1 | support |
| --- | ---: | ---: | ---: | ---: |
| no_damage | 0.8758 | 0.8946 | 0.8851 | 12,875 |
| minor | 0.5987 | 0.6313 | 0.6145 | 4,551 |
| major | 0.6866 | 0.6158 | 0.6493 | 3,149 |
| destroyed | 0.8024 | 0.7143 | 0.7558 | 1,813 |

damaged-only Macro-F1 = (0.6145 + 0.6493 + 0.7558) / 3 = **0.6732**。

混淆矩阵（行 = 真值，列 = 预测，顺序 no / minor / major / destroyed）：

```text
[[11518,  987,  287,   83],
 [ 1208, 2873,  403,   67],
 [  309,  732, 1939,  169],
 [  116,  207,  195, 1295]]
```

## 分事件

`train_b1` 只记录 pooled 与分类别指标，**未输出 per-event**；本记录不补推测值。需要分事件对照时，必须回到逐建筑预测重新聚合。

## 文件

| 文件 | 内容 |
| --- | --- |
| [history.jsonl](history.jsonl) | 20 轮逐轮验证记录 |
| [summary.json](summary.json) | 最终记录（配置、超参、类权重、加速设置、最佳轮） |
| [run_metadata.json](run_metadata.json) | 运行身份与环境 |
| [checkpoint_hashes.txt](checkpoint_hashes.txt) | best / last 的 SHA256 |
| [SOURCE_SHA256SUMS.txt](SOURCE_SHA256SUMS.txt) | 配置、manifest 与训练源码的 SHA256 |

## 复现

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python -u stage_b_damage/swin_t_expanded/train_b1.py \
  --config configs/within_event_7events_b1_seed3407.json \
  --device cuda --num-workers 4 --max-open-files 64 \
  --output-dir runs/within_event_7events/b1/seed3407
```

代码提交 `b0e5aa6`。**必须用脚本路径调用**：`train_b1.py` 内部使用平铺导入 `from dataset import ...`，若用 `python -m stage_b_damage.swin_t_expanded.train_b1`，仓库根目录的 `dataset/` 数据软链接会遮蔽模块内的 `dataset.py`，导致 `ImportError: cannot import name 'LABEL_TO_ID'`（本次运行第一次启动即因该原因失败，已记录并重跑）。
