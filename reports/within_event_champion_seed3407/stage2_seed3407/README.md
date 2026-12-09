# B2 Champion（real pre/post）— 七事件 seed 3407 / attempt01

## 运行身份

| 字段 | 值 |
| --- | --- |
| experiment_id | `within_event_7events_b2_champion_maskpool_seed3407_v1` |
| 阶段 / 干预 | Stage 2 damage / `real`（真实灾前 + 灾后） |
| seed | 3407 |
| 状态 | 完成（早停），13/20 轮，best epoch 8 |
| 配置 | [configs/within_event_7events_b2_champion_maskpool_seed3407.json](../../../configs/within_event_7events_b2_champion_maskpool_seed3407.json)（执行时字节，来自 `1f69ee9`） |
| 配置文件 SHA256 | `be024142736dd96b7cd72d6806a3795e3ba061fd6588756b49a196646a1d2527` |
| canonical config SHA256（checkpoint 内） | `01e54f48ffac30d6c3c0919c029292323096486889a081a164c688c2f487b06e` |
| manifest SHA256 | `8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c` |
| Stage-1 权重 | 共享 seed42 定位 checkpoint，SHA256 `9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f`（epoch 19） |
| Stage-1 canonical config | `039ef82c27ef78839d2442a95742f980de6ab3cc5982d13526d1127f8dfcd704` |
| 训练 / 验证行数 | 104,344 / 22,388 |
| 类别计数（train） | no_damage 60,091 / minor 21,215 / major 14,602 / destroyed 8,436 |
| 类别权重 | 0.4116 / 0.8532 / 1.1082 / 1.6270 |
| 硬件 | NVIDIA GeForce RTX 2080 Ti 11 GB，单卡 |
| 软件 | Python 3.10.12，torch 2.4.0a0 (NVIDIA 24.06)，numpy 1.24.4 |
| 运行设置 | `--num-workers 2 --max-open-files 4 --max-tasks-per-child 2000`；该入口未在 run_metadata 中单独记录 AMP 开关，沿用 `train_damage` 默认 |
| 总训练时长 | 174,619 s ≈ **48.5 h**（13 轮，平均 3.73 h/轮） |
| sealed test | 未评估（`test_evaluated: false`） |

## 逐轮验证记录

指标为 val（22,388 栋）。选点指标是 damaged-only Macro-F1。

| epoch | damaged-only F1 | four-class F1 | accuracy | balanced acc | 单轮 (h) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5817 | 0.6286 | 0.6619 | 0.6657 | 3.66 |
| 2 | 0.6716 | 0.7197 | 0.7681 | 0.7345 | 3.77 |
| 3 | 0.6923 | 0.7390 | 0.7857 | 0.7496 | 3.76 |
| 4 | 0.6958 | 0.7426 | 0.7900 | 0.7535 | 3.77 |
| 5 | 0.7004 | 0.7453 | 0.7881 | 0.7565 | 3.78 |
| 6 | 0.7021 | 0.7479 | 0.7937 | 0.7593 | 3.78 |
| 7 | 0.6979 | 0.7453 | 0.7939 | 0.7558 | 3.77 |
| **8** | **0.7027** | **0.7486** | **0.7944** | **0.7597** | 3.81 |
| 9 | 0.6992 | 0.7464 | 0.7943 | 0.7582 | 3.73 |
| 10 | 0.6970 | 0.7446 | 0.7930 | 0.7547 | 3.70 |
| 11 | 0.7009 | 0.7472 | 0.7931 | 0.7558 | 3.76 |
| 12 | 0.6961 | 0.7435 | 0.7908 | 0.7504 | 3.62 |
| 13 | 0.6993 | 0.7468 | 0.7952 | 0.7526 | 3.59 |

第 9–13 轮连续 5 轮未超过 epoch 8，触发 patience=5 早停。选择 epoch 8 的 `best.pt`。

## 最佳轮（epoch 8）分类别结果

| 类别 | precision | recall | F1 | support |
| --- | ---: | ---: | ---: | ---: |
| no_damage | 0.9383 | 0.8397 | 0.8863 | 12,875 |
| minor | 0.5712 | 0.7629 | 0.6533 | 4,551 |
| major | 0.7130 | 0.6723 | 0.6921 | 3,149 |
| destroyed | 0.7614 | 0.7639 | 0.7627 | 1,813 |

混淆矩阵（行 = 真值，列 = 预测，顺序 no / minor / major / destroyed）：

```text
[[10811, 1663,  247,  154],
 [  578, 3472,  418,   83],
 [   94,  741, 2117,  197],
 [   39,  202,  187, 1385]]
```

val mask Dice = 0.9146（mask 来源见限制说明）。

## 分事件（epoch 8）

| 事件 | n | four-class Macro-F1 | damaged-only Macro-F1 | accuracy |
| --- | ---: | ---: | ---: | ---: |
| hurricane-harvey | 5,607 | 0.5717 | 0.4806 | 0.7676 |
| hurricane-matthew | 3,396 | 0.4773 | 0.5677 | 0.6528 |
| hurricane-michael | 5,271 | 0.5976 | 0.5153 | 0.7278 |
| joplin-tornado | 2,206 | 0.7443 | 0.6791 | 0.8595 |
| lower-puna-volcano | 431 | 0.4796 | 0.3236 | 0.9026 |
| moore-tornado | 3,360 | 0.8398 | 0.7905 | 0.9661 |
| tuscaloosa-tornado | 2,117 | 0.7529 | 0.6865 | 0.8961 |

pooled 指标（0.7486 / 0.7027）是由合并混淆矩阵计算的；事件平均的 four-class 约为 0.637，比 pooled 低约 11 pp，说明大事件（harvey / matthew / michael）表现明显低于 moore 等小事件。报告引用 pooled 数字时必须同时说明这一点。

## 文件

| 文件 | 内容 |
| --- | --- |
| [history.jsonl](history.jsonl) | 13 轮逐轮验证记录（含分类别、混淆矩阵、分事件） |
| [summary.json](summary.json) | 最终记录（配置、warm-start、类权重、最佳轮） |
| [run_metadata.json](run_metadata.json) | 运行身份与环境 |
| [checkpoint_hashes.txt](checkpoint_hashes.txt) | best / last / stage1 的 SHA256 |
| [SOURCE_SHA256SUMS.txt](SOURCE_SHA256SUMS.txt) | 配置、manifest、Stage-1 与训练源码的 SHA256 |

## 复现

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage \
  --config configs/within_event_7events_b2_champion_maskpool_seed3407.json \
  --stage1-checkpoint <shared stage-1 best.pt> \
  --intervention real --device cuda \
  --num-workers 2 --max-open-files 4 --max-tasks-per-child 2000
```

代码提交 `1f69ee9`。Stage-1 权重与 7-event manifest 只在受控存储/Release，不进普通 Git。
