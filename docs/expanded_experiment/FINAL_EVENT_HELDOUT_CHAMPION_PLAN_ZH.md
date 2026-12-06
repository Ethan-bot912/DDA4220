# 最终 19 事件封闭测试方案

## 决策

建议使用当前可审计的 **19 个事件**，但不能把 19 个事件全部放进训练和验证。若测试事件也参与训练，最后的测试只能说明同事件内的空间泛化，不能回答“模型对完全未见灾害事件是否有效”。因此本方案把 19 个事件全部纳入同一个冻结数据合同，其中 15 个事件用于事件内部 train/validation，4 个完整事件只保留给最终 sealed test。

这比继续使用旧的 7-event 方案更适合最终报告：训练/验证规模从约 149k 建筑扩大到 359,142 栋，测试仍然是完全未见事件，且测试事件包含火山、龙卷风、野火和海啸等不同灾害形态。

## 冻结划分

源清单是已有的 19-event event-CV fold：

```text
dataset/expanded_19events_eventcv/folds/
  fold_01_portugal_joplin_sunda_guatemala/manifest_classification.csv
```

最终生成的清单为 `dataset/final_event_holdout_19/manifest_classification.csv`。生成脚本只改变 `split` 字段，不改图像、标签、建筑框或几何字段。

| split | 事件 | 建筑数 | 说明 |
|---|---|---:|---|
| train | 15 个训练事件 | **286,477** | 每个事件内部按 `(event, tile_id)` 分组后取约 80% |
| val | 同上 15 个训练事件 | **72,665** | 每个事件内部剩余约 20%，只用于 checkpoint/early stopping |
| sealed test | Guatemala、Joplin、Portugal、Sunda | **52,215** | 完整事件，训练和验证完全不可见 |

四个测试事件的建筑数为：Guatemala 813、Joplin 14,696、Portugal 22,349、Sunda 14,357。测试类别计数为：`no_damage=43,821`、`minor=2,394`、`major=1,424`、`destroyed=4,576`。

训练/验证事件为：

```text
hurricane-florence, hurricane-harvey, hurricane-matthew,
hurricane-michael, lower-puna-volcano, mexico-earthquake,
midwest-flooding, moore-tornado, nepal-flooding, palu-tsunami,
pinery-bushfire, santa-rosa-wildfire, socal-fire,
tuscaloosa-tornado, woolsey-fire
```

冻结哈希：

```text
source manifest: bba4ad584872eba98026c0dcca14cdfb92673d9ea190c03d7dc4cf26e9a31b2a
final manifest:  0e4dcc5a16aa9d046b56e34a1e5ec6831e33a2ab936b17ffc3df57d58fbab1a4
split map:       34226994a5bb8235d59230a6a1ae3c6b8a5fcadb639572339f5aa9ef7df7e8ab
```

在仓库根目录执行：

```powershell
python tools\build_final_event_holdout.py
```

如果数据不在仓库默认位置，使用 `--source` 和 `--output` 指定路径。运行后必须核对 `split_report.json` 的三侧行数、事件列表和哈希；不要手工修改 manifest。

## 六次最终运行

六个模型配置已经写入 `configs/`：

```text
final_event_holdout_19_b2_champion_maskpool_seed42.json
final_event_holdout_19_b2_champion_maskpool_seed2026.json
final_event_holdout_19_b2_champion_maskpool_seed3407.json
final_event_holdout_19_b1_champion_zero_pre_seed42.json
final_event_holdout_19_b1_champion_zero_pre_seed2026.json
final_event_holdout_19_b1_champion_zero_pre_seed3407.json
```

前三个是相同 Champion B2 配置的三个 seed：42、2026、3407。后三个是 **Champion 架构的 B1 控制**，也覆盖相同的三个 seed：保留相同的 Stage 1 mask-pooling、Siamese 主干、训练预算和损失，但通过 `zero_pre` 将灾前像素置零。B1 也必须跑三个 seed；若 B2 跑三个 seed而 B1只有 seed42，B2与B1的差异会混入随机种子波动，无法给出稳定的控制比较。这样可以比较“真实 pre/post”与“同一 Champion 管线但没有灾前外观信息”的差异。它不是旧的 224×224 B1，不能把两者混称。

Champion 的固定设置保持不变：448×448 crop、context 32、phase translation、共享权重 pre/post Swin-T U-Net、`f_pre/f_post/abs_diff` late fusion、预测灾前 mask pooling、four-class + ordinal + binary heads、AdamW、EMA、20 epochs、validation damage-only Macro-F1 选点。

## 推荐运行顺序

先生成 manifest，然后按 seed 训练 Stage 1。每个 seed 的 Stage 1 checkpoint 只使用 15 个训练事件的 train split，并在同一 15 个事件的 val split 上选最优 Dice：

```powershell
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_localization `
  --config configs\final_event_holdout_19_b2_champion_maskpool_seed42.json `
  --device cuda --num-workers 4 --max-open-files 64

python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_localization `
  --config configs\final_event_holdout_19_b2_champion_maskpool_seed2026.json `
  --device cuda --num-workers 4 --max-open-files 64

python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_localization `
  --config configs\final_event_holdout_19_b2_champion_maskpool_seed3407.json `
  --device cuda --num-workers 4 --max-open-files 64
```

然后运行三个真实 Champion B2：

```powershell
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage `
  --config configs\final_event_holdout_19_b2_champion_maskpool_seed42.json `
  --intervention real --device cuda --num-workers 4 --max-open-files 64

python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage `
  --config configs\final_event_holdout_19_b2_champion_maskpool_seed2026.json `
  --intervention real --device cuda --num-workers 4 --max-open-files 64

python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage `
  --config configs\final_event_holdout_19_b2_champion_maskpool_seed3407.json `
  --intervention real --device cuda --num-workers 4 --max-open-files 64
```

最后运行 Champion B1 控制。每个 B1 seed 复用同 seed 的 Stage 1 localization checkpoint，但损伤训练、验证和测试都使用 `zero_pre`：

```powershell
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage `
  --config configs\final_event_holdout_19_b1_champion_zero_pre_seed42.json `
  --stage1-checkpoint runs\final_event_holdout_19\b2_champion_maskpool\seed42\localization\best.pt `
  --intervention zero_pre --device cuda --num-workers 4 --max-open-files 64

python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage `
  --config configs\final_event_holdout_19_b1_champion_zero_pre_seed2026.json `
  --stage1-checkpoint runs\final_event_holdout_19\b2_champion_maskpool\seed2026\localization\best.pt `
  --intervention zero_pre --device cuda --num-workers 4 --max-open-files 64

python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage `
  --config configs\final_event_holdout_19_b1_champion_zero_pre_seed3407.json `
  --stage1-checkpoint runs\final_event_holdout_19\b2_champion_maskpool\seed3407\localization\best.pt `
  --intervention zero_pre --device cuda --num-workers 4 --max-open-files 64
```

训练代码已修正为：B1 的 validation 使用和训练相同的 `zero_pre` intervention，避免用真实灾前图像选择 B1 checkpoint。

## 封闭测试规则

所有六个 checkpoint、early-stopping 结果和配置都冻结后，才运行测试。训练阶段不会读取 test split。使用独立 evaluator，并显式传入 `--allow-test`：

```powershell
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.evaluate_final_test `
  --config configs\final_event_holdout_19_b2_champion_maskpool_seed42.json `
  --checkpoint runs\final_event_holdout_19\b2_champion_maskpool\seed42\damage\real\best.pt `
  --output-dir runs\final_event_holdout_19\test_reports\b2_seed42 `
  --intervention real --device cuda --allow-test
```

对 B2 seed2026、seed3407 使用对应配置和 checkpoint；对 B1 的三个 seed 分别使用对应的 `final_event_holdout_19_b1_champion_zero_pre_seed*.json`、`b1_champion_zero_pre/seed*/damage/zero_pre/best.pt` 和 `--intervention zero_pre`。六个测试结果分别保存，不根据 test 分数重新选模型或修改配置。

最终报告至少包含 pooled accuracy、four-class Macro-F1、damage-only Macro-F1、balanced accuracy、binary damage F1、每类 precision/recall/F1、混淆矩阵、每个测试事件的 Macro-F1，以及 B2 三 seed 和 B1 三 seed 各自的均值、标准差与逐 seed 配对差异。测试集结果只能报告一次；不能把 test 结果用于再次训练、阈值调整或选择 Champion seed。

原始 GeoTIFF、manifest、checkpoint 和逐建筑预测不上传 GitHub。GitHub 只保存配置、生成脚本、协议和最终小型指标报告。
