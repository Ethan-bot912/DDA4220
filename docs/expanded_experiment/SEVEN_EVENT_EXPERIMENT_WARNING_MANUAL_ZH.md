# 7-event 实验预警手册

> 状态：执行前必读  
> 更新时间：2026-12-06  
> 适用范围：`dataset/within_event_7events/` 下的 B1、B2-simple、B2-4 和 Champion-style 实验

本文记录我们在 7-event 实验中实际遇到的问题。目标是让下一次训练、恢复、备份和测试可以复核，而不是依赖口头记忆。

## 1. 先确认实验边界

当前 7-event 协议使用：

```text
hurricane-harvey
hurricane-matthew
hurricane-michael
joplin-tornado
lower-puna-volcano
moore-tornado
tuscaloosa-tornado
```

固定数据规模：

| Split | Buildings |
| --- | ---: |
| Train | 104,344 |
| Validation | 22,388 |
| Sealed test | 22,422 |

冻结身份：

```text
manifest SHA256:
8d5e4f48e8b368e5b8c93ba2d6b534dc39deaa53e991ad8e7c137df536794e8c

split-map SHA256:
d586b076e99201db7998553f01314e4db05d42b5f2d8b6d1df800a7aaa38d3ce

Champion config file SHA256:
780b05b54bbef41f72d29a4b0ac722ec0e9d55765e5544d9266dbc256f6fb702

Champion canonical config SHA256:
039ef82c27ef78839d2442a95742f980de6ab3cc5982d13526d1127f8dfcd704

Champion Stage 1 best.pt SHA256:
9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f
```

不要把下面三个概念混在一起：

- **7-event event-internal**：同一事件内部按 tile 划分 Train/Val/Test；
- **cross-event**：用完全不同的事件测试；
- **19-event final plan**：15 个事件训练/验证，另外 4 个完整事件测试。

当前 final 选择 7-event，所有报告只能称为“same-event spatial generalization”，不能称为“cross-event generalization”。

## 2. 开跑前硬门槛

全部通过后才能启动正式训练。

- [ ] 在正确分支和 commit 上运行，记录 `git rev-parse HEAD` 与 `git status --short`；
- [ ] 确认只使用 `within_event_7events/manifest_classification.csv`；
- [ ] 重新计算 manifest、split-map、config 和 Stage 1 checkpoint 的 SHA256；
- [ ] 确认配置中的预期 Train/Val/Test 行数和类别数与 manifest 一致；
- [ ] 确认 Train/Val/Test 的 `(event, tile_id)` 两两无交集；
- [ ] 确认 output directory 是新的，避免自动续写到旧 attempt；
- [ ] 确认只有一个同实验训练进程；
- [ ] 确认 GPU 可用，且没有其他实验占用同一张卡；
- [ ] 确认日志、PID 文件和逐 epoch 备份路径可写；
- [ ] 对 smoke 数据跑过一次完整入口，确认数据能读取、模型能前向和反向。

### 禁止操作

- 不改 `expected_*` 计数来让数据检查通过；
- 不删除失败 attempt 或不报告失败；
- 不从 Validation/Test 中挖 hard-negative；
- 不看到 Test 后再改阈值、配置或挑 checkpoint；
- 不把不同 seed 的最佳结果拼成一次“seed”；
- 不把不同数据划分的 B1/B2 直接比较；
- 不把 Stage 1 Dice 与 B1/B2 Macro-F1 放在同一列比较。

## 3. 已经发生过的严重问题

### 3.1 Stage 2 全部预测为 `no_damage`

现象：

- Accuracy 停在约 57.51%；
- 损伤三类 F1 全为 0；
- confusion matrix 只有第一列有值；
- attempt01 连续 8 轮均未恢复，attempt02 第 1 轮仍相同。

原因：

- 缺少 pre/post 的 `phase_translation` 配准；
- EMA 只在每个 epoch 更新一次，验证实际长期使用初始化随机头。

正确处置：

- 发现一个 epoch 已明显坍缩时立即停止，不要以“再跑几轮看看”消耗算力；
- 保存日志、history、预测分布和 checkpoint 后新建 attempt；
- 修复后用完整 smoke 检查真实类别预测和混淆矩阵；
- attempt01/attempt02 只能作为诊断记录，不能作为最终结果。

最低健康标准：minor、major、destroyed 都必须有非零预测；不能只检查总 loss。

### 3.2 混淆“文件 SHA256”和“canonical config hash”

配置文件自身的 SHA256 与训练器写入 checkpoint 的 `stable_hash(config)` 不是同一算法结果。

Champion 的对应值：

```text
file SHA256:      780b05b5...f6fb702
checkpoint config:039ef82c...fcd704
```

续训时必须比较 checkpoint 内的 `config_sha256` 与当前配置重新计算的 canonical hash。只比较文件名或文件 SHA 会产生误判。

### 3.3 checkpoint 恢复后仍可能启动错误实验

最终 evaluator 至少要校验：

- checkpoint 是哪个 experiment；
- seed；
- intervention：`real`、`zero_pre` 或 `shuffled_pre`；
- canonical config hash；
- Stage 1 checkpoint SHA；
- manifest SHA；
- checkpoint epoch 和 best epoch。

只要其中一项不一致就停止。不能因为模型 state dict 能成功 `load_state_dict` 就认为 checkpoint 正确。

### 3.4 环境重建后缺少依赖

新容器可能保留数据目录，但不保留系统 Python 包。

曾经遇到：

- 缺少 `rasterio`；
- `torchvision` 因 protobuf 兼容问题无法导入。

启动前必须验证：

```bash
python - <<'PY'
import torch
import torchvision
import rasterio
print(torch.__version__)
print(torchvision.__version__)
print(rasterio.__version__)
print(torch.cuda.is_available())
PY
```

如果 torchvision 报 protobuf descriptor 错误，先使用：

```bash
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
```

不要直接升级 PyTorch，否则可能破坏原环境的数值行为。

### 3.5 容器重建后 SSH 端口失效

平台首页可以打开、网关可以 ping 通，但 SSH 端口返回 `Connection refused`，说明平台在线但当前容器或端口映射没有运行。

不要反复重试旧端口。先检查：

- 开发环境是否处于“运行中”；
- SSH 端口是否变化；
- 密码是否因重建而更新；
- VPN 是否干扰；
- 训练进程是否已经随容器停止。

## 4. 中断、恢复和备份

### 4.1 RNG 状态没有保存，系统无法做到 bitwise 相同

当前 checkpoint 保存了：

- model；
- EMA；
- optimizer；
- scheduler；
- scaler；
- history；
- best epoch / best score。

但没有保存：

- Python RNG；
- NumPy RNG；
- CPU Torch RNG；
- CUDA RNG；
- 类别 sampler generator；
- DataLoader workers RNG。

因此从 checkpoint 恢复后，权重和优化器正确，但后续 batch 顺序和数据增强随机流不会与“程序从未停止”完全相同。

报告中必须写清楚：“从 Epoch N checkpoint 恢复，配置相同，但未恢复 RNG。”不能声称 uninterrupted bitwise equivalence。

### 4.2 早停计数可能在恢复时归零

我们实际从 Epoch 12 恢复后，最佳仍是 Epoch 10。恢复代码重置了 stale counter，因此又跑了 Epoch 13～17。

这会改变完成轮数和触发早停的位置。恢复实验时必须：

- 从 history 重新计算连续未提升轮数；
- 或在恢复代码中保存并恢复 stale counter；
- 不把“完成更多轮”误认为更充分训练。

### 4.3 watchdog 不是实时备份

watchdog 每 60 秒检查一次 history。训练完成新 epoch 后立即停止 watchdog，可能还没复制该 epoch。

停止前必须检查：

```text
history.jsonl 行数
最新 epoch 备份目录
last.pt / best.pt / predictions / metadata / BACKUP.txt
```

若最新 history 行已经出现但 epoch 目录不存在，先手工复制完整 checkpoint，再停止实验。

### 4.4 每个 epoch 最少保存四份副本

推荐同时保留：

- 运行目录的 `last.pt` 和 `best.pt`；
- 平台持久目录的逐 epoch 副本；
- 本机或另一存储的增量副本；
- 远程 SHA256 清单。

下载完成后必须在本地重新计算 SHA256，不能只比较文件大小。

### 4.5 平台时限和机器睡眠

- 训练必须由 `nohup`、tmux 或平台后台任务托管，不能依赖打开的终端；
- 电脑睡眠或关闭不应影响远程进程，但必须验证进程仍在；
- 本地电脑只负责监控时，SSH 断开不等于训练停止；
- 平台容器被回收时所有容器内进程都会停止，因此 checkpoint 必须写到持久目录并增量备份。

### 4.6 平台到期前的迁移流程

平台显示的剩余时长是硬截止时间，不能用“当前进程看起来还正常”代替。进入最后 12 小时时开始迁移准备，不能等到只剩几分钟。

必须留出足够时间完成：

```text
完成当前 epoch
+ 保存 last.pt / best.pt
+ watchdog 生成逐 epoch 副本
+ 下载到本地
+ 本地 SHA256 校验
+ 创建新环境
+ 上传/挂载 checkpoint
+ 恢复依赖并验证
```

建议至少预留 **1～2 小时**；模型较大或网络普通时，预留更久。

#### 到期前 12 小时

- 记录控制台剩余时间；
- 计算当前 epoch 剩余时间；
- 确认本机剩余磁盘足够容纳完整增量备份；
- 如果一个新的 epoch 无法在“剩余时间 - 2 小时”内完成，不再启动该 epoch；
- 检查本地和持久存储上最近一个完整 epoch 是否可读。

#### 当前 epoch 完成后立即执行

1. 等待 `history.jsonl` 新增当前 epoch；
2. 确认该 epoch 的备份目录存在；
3. 确认目录中有 `last.pt`、`best.pt`、history、predictions、metadata 和 `BACKUP.txt`；
4. 计算远程 SHA256；
5. 停掉 watchdog，防止复制期间重复操作；
6. 正常终止 trainer；
7. 下载 checkpoint、history、日志、配置和 Stage 1；
8. 在本地重新计算并对比 SHA256。

参考检查：

```bash
history=runs/.../history.jsonl
backup=backups/stage2/.../epoch_XXX

wc -l "$history"
find "$backup" -maxdepth 1 -type f -printf '%f %s\n' | sort
sha256sum "$backup"/*
sha256sum runs/.../latest/last.pt
```

只有本地校验通过后，才允许平台环境被回收。

#### 创建新环境

新环境不能假定和旧环境完全一致，至少检查：

- SSH 地址和端口是否变化；
- 数据目录是否仍在持久挂载中；
- manifest 与 split-map 的 SHA256；
- Stage 1 和 Stage 2 的 checkpoint SHA256；
- PyTorch、torchvision、rasterio 和 CUDA 是否可用；
- 输出目录是否指向原 run，而不是新建一个空 run；
- 只有一个 trainer 和一个 watchdog。

曾遇到新容器保留了数据目录，但缺少 `rasterio`，并使 torchvision 触发 protobuf 兼容错误。环境补齐后必须重新核对 checkpoint 和配置哈希，不能直接重启训练。

#### 恢复训练

- 用 `last.pt` 恢复 optimizer、EMA 和 scheduler；不要用较早的 `best.pt` 代替 `last.pt`；
- 同一配置和同一 manifest；
- 明确记录恢复自哪个 epoch；
- 报告 RNG 未恢复和早停计数可能归零；
- 在 history 和最终报告中记录环境重建与恢复点。

#### 严禁

- 在剩余时间不足当前 epoch 完成时间时仍强行开启新 epoch；
- 只下载 `last.pt` 而遗漏 history、predictions、配置和日志；
- 未做本地 SHA256 就删除容器；
- 在新环境中用 `best.pt` 覆盖或替换最新的 `last.pt`；
- 新环境重建后直接启动第二个训练进程；
- 把“平台剩余时长”理解成“还能安全训练这么久”；实际还要给保存和迁移留时间。

## 5. 实验比较和指标陷阱

### 5.1 不要把 all-class Macro-F1 与 damage-only Macro-F1 混用

四类 Macro-F1 包含 `no_damage`；损伤类 Macro-F1 只平均 minor、major、destroyed。

Champion 的主指标是 **damage-only Macro-F1**。旧 B1/B2 报告常用四类 Macro-F1。比较时必须同时给出：

- Four-class Macro-F1；
- Damage-only Macro-F1；
- 每类 Precision / Recall / F1 和 support。

### 5.2 单 seed 不能写成稳定结论

同数据的三 seed 要报告：

- 每个 seed 的结果；
- 均值；
- 样本标准差；
- 同 seed B2−B1 配对差；
- 所有失败和中断运行。

不能只挑最好 seed。seed42 与 seed2026 分别来自不同运行的结果，不是配对消融。

### 5.3 同数据不等于同条件

即使 manifest 相同，下面因素仍会造成混杂：

- seed；
- crop size；
- context；
- B1/B2 架构；
- Stage 1 warm-start；
- 训练预算；
- 环境或 GPU；
- early stopping；
- 指标定义。

报告必须列出非共享条件，不能把差异全部归因于一个模块。

### 5.4 四类 Accuracy 会掩盖少数类错误

7-event Test 中 `no_damage` 占多数。Accuracy 不能单独作为结论，必须检查混淆矩阵和损伤类逐类 F1。

### 5.5 建筑 crop 方法的适用范围

Champion 模型虽然根据预测 mask 做 pooling，但 crop 的窗口仍由 manifest 中的 post building bbox 决定。若任务假设建筑位置已提供，这是 building-crop classification；若声称完全无 bbox 的端到端检测，则口径不成立。

报告中要明确说明输入是否使用建筑框、多边形或预测 mask，不能把两种任务混在一起。

## 6. 运行时健康检查

建议每 30～60 分钟检查一次：

```bash
ps -p "$(cat champion_stage2_attempt03.pid)" \
  -o pid,etime,stat,pcpu,pmem,cmd

nvidia-smi

tail -n 20 logs/champion_stage2_attempt03_resume_epoch13.log

wc -l runs/.../history.jsonl

find backups/stage2/damage_seed42/real_attempt03_aligned_ema \
  -maxdepth 1 -type d -name 'epoch_*' | sort | tail
```

至少检查以下字段：

- 当前 epoch 和 batch / total batches；
- 每小时是否持续前进；
- GPU utilization 和显存；
- RAM 是否持续增长；
- 训练进程数是否只有一个；
- `last.pt` 时间是否更新；
- prediction 分布是否仍覆盖三类损伤。

如果 batch 长时间不变化，同时 GPU 为 0%、进程仍在，先查 I/O、DataLoader worker 和网络文件系统，不要直接杀进程。

## 7. 唯一的正式测试规则

测试前必须冻结：

1. manifest、split-map、data lock；
2. config、源码 commit；
3. Stage 1 checkpoint SHA；
4. Stage 2 `best.pt` SHA；
5. seed 和 intervention；
6. evaluator 源码；
7. 输出目录和报告字段。

之后才允许加 `--allow-test`。Test evaluator 还应有：

- config hash 强校验；
- seed 强校验；
- intervention 强校验；
- checkpoint epoch / best epoch 校验；
- 输出目录不得非空；
- 一次性测试锁或登记记录。

测试后不能因为分数不理想而改阈值、换 seed、换 epoch 或重训。若必须改方案，应把原 Test 结果保留为历史并重新冻结协议，不能继续宣称同一个 Test 是 sealed。

## 8. 事故响应简表

| 现象 | 处置 |
| --- | --- |
| 损伤 F1 突然为 0 | 立即停止，检查 prediction 是否全为 `no_damage`，不要继续耗 GPU |
| checkpoint config hash 不一致 | 拒绝 restore，找回正确旧配置 |
| manifest hash 不一致 | 停止，恢复冻结数据，不修改 expected 值 |
| 发现 Test 被读取 | 停止实验，记录污染范围，重新定义最终测试协议 |
| 发现多个训练进程 | 保留正确 PID，停止其余进程，检查 output 是否被并发写入 |
| GPU OOM | 保存日志，从最近 `last.pt` 恢复；先减少 workers/open-files，不随意改模型核心 |
| 磁盘快满 | 暂停写新 checkpoint，先转移并校验已有 epoch 副本 |
| SSH 断开 | 确认远程 PID 和 watchdog 是否仍运行；不要重复启动 |
| 平台端口失效 | 检查环境状态和端口，不要只重试密码 |
| Test 结果重复运行 | 记录所有运行和哈希；最终报告只能引用预先冻结的一次 |

## 9. 开跑前最终确认模板

复制到实验记录中并填写：

```text
负责人：
日期：
branch：
commit：
config：
config file SHA256：
config canonical SHA256：
manifest SHA256：
split-map SHA256：
Stage 1 SHA256：
output directory：
seed：
intervention：
max epochs / patience：
主指标：
预计每轮时间：
checkpoint 备份目录：
watchdog PID：
Test evaluator commit：
Test 是否仍未评估：
```

任何一项为空，不启动正式训练。

## 10. 追加外部事件 Test 的推荐配置

### 10.1 推荐方案

不要修改原来的 `dataset/within_event_7events/manifest_classification.csv`，也不要把新事件直接追加到现有 Test split。这样会改变 manifest SHA256，使已有配置、Stage 1/Stage 2 checkpoint 和报告全部失去原有数据身份。

推荐建立一个**独立的 evaluation-only manifest**：

```text
dataset/within_event_7events_external_test/
  manifest_classification.csv
  split_map.csv
  split_report.json
  geotiff_audit.json
  data_lock.json
```

所有新增外部事件在这个 manifest 中的 `split` 必须统一写为 `test`。训练仍然使用原来的 7-event manifest。

### 10.2 最终选择：External-Test-4

最终选择以下四个完整事件：

```text
nepal-flooding
santa-rosa-wildfire
guatemala-volcano
sunda-tsunami
```

它们没有参与当前 7-event model 的训练、验证、超参数选择或 checkpoint 选择。

推荐把它们作为 **primary external test**：

```text
External-Test-4 =
  nepal-flooding
  + santa-rosa-wildfire
  + guatemala-volcano
  + sunda-tsunami
```

优点：

- 四种不同灾害类型：洪水、野火、火山和海啸；
- 不像 `hurricane-florence + nepal-flooding` 那样都属于洪水类型；
- 四个事件合计 78,621 栋建筑，规模可控；
- 合并后的四类 support 足够；小样本或缺失类别在逐事件表中单独标注；
- 不像一次性加入 12 个事件那样显著拉长数据准备和审计时间；
- 可以与原来的 7-event internal test 分开报告。

冻结候选计数：

| Event | Hazard | Tiles | Buildings | no_damage | minor | major | destroyed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nepal-flooding | flood | 619 | 41,582 | 31,225 | 5,134 | 4,721 | 502 |
| santa-rosa-wildfire | fire | 377 | 21,869 | 15,843 | 121 | 95 | 5,810 |
| guatemala-volcano | volcano | 28 | 813 | 731 | 26 | 23 | 33 |
| sunda-tsunami | tsunami | 148 | 14,357 | 14,078 | 0 | 100 | 179 |
| **合计** |  | **1,172** | **78,621** | **61,877** | **5,281** | **4,939** | **6,524** |

`guatemala-volcano` 规模较小，`sunda-tsunami` 没有 minor 样本；因此必须报告逐事件 support 和 F1，不能把它们的事件内结果单独当成稳定总体结论。

此前也已预留 `hurricane-florence` 作为未见测试事件。它与 Nepal 同属洪水且类别分布明显不同，可作为第五个扩展事件；但 primary table 固定为上述四类灾害，以免重复灾害类型。

### 10.3 是否加入其余 12 个事件

相对当前 7 个训练事件，其余 12 个未见事件为：

```text
hurricane-florence
guatemala-volcano
mexico-earthquake
midwest-flooding
nepal-flooding
palu-tsunami
pinery-bushfire
portugal-wildfire
santa-rosa-wildfire
socal-fire
sunda-tsunami
woolsey-fire
```

全部加入时，外部测试规模约为 262,203 栋建筑。它可以提供更广的灾害类型覆盖，但对当前 final 不是首选：

- 需要先准备、校验并冻结更多原始影像；
- 不同事件类别分布差异很大；
- 大类事件会主导合并指标；
- 必须逐事件报告，不能用单一 pooled Accuracy 代替；
- 在看完部分事件成绩后再挑选测试事件会造成事后选择偏差。

建议：

1. **主表使用 External-Test-4**；
2. 如果数据和算力足够，再把全部 12 个事件作为一个预先冻结的 secondary sensitivity set；
3. 先确定并提交事件列表，再运行 evaluator；
4. 不能根据 test 结果删除表现差的事件。

### 10.4 配置规则

不要把外部测试 manifest 直接替换进训练配置。推荐保留训练配置作为 model/checkpoint 合同，额外提供 test-only overlay：

```json
{
  "evaluation_id": "within_event_7events_external_test_4events_v1",
  "status": "frozen_before_test",
  "seed": "<same as checkpoint seed>",
  "model_config": "configs/within_event_7events_b2_champion_maskpool_seed42.json",
  "model_checkpoint": "<frozen Stage 2 best.pt>",
  "intervention": "real",
  "test_manifest": "dataset/within_event_7events_external_test/manifest_classification.csv",
  "test_manifest_sha256": "<fill-and-freeze>",
  "test_events": [
    "nepal-flooding",
    "santa-rosa-wildfire",
    "guatemala-volcano",
    "sunda-tsunami"
  ],
  "expected_test_rows": 78621,
  "expected_test_counts": {
    "no_damage": 61877,
    "minor": 5281,
    "major": 4939,
    "destroyed": 6524
  },
  "test_evaluated": false
}
```

B1 控制把 `intervention` 改为 `zero_pre`，并使用同一 seed 的 Champion B1 checkpoint。B2 和 B1 必须分别生成 overlay，不能共用一个输出目录。

### 10.5 Evaluator 必须增加的约束

当前 `evaluate_final_test.py` 只接收一个 `--config`，会从训练配置中读取原 manifest。要支持独立外部测试，至少应增加：

```text
--test-manifest
--expected-test-manifest-sha256
--expected-model-config-sha256
--expected-seed
--expected-intervention
```

运行前必须断言：

- checkpoint 内 canonical config hash 等于预期训练配置；
- checkpoint seed 等于配置 seed；
- checkpoint 对应 B2 real 或 B1 zero_pre；
- external manifest SHA 与冻结值一致；
- external manifest 的所有事件均不在原 Train/Val 中；
- 输出目录为空；
- `--allow-test` 只在最终冻结后使用；
- 同一 checkpoint + test manifest 只能产生一个登记结果。

在 evaluator 支持独立 test manifest 前，不要通过临时修改训练 config 的 manifest hash 来绕过检查。

### 10.6 报告方式

最终至少保留两张完全分开的表：

| 测试范围 | 用途 |
| --- | --- |
| 7-event internal sealed test | 同一事件内、未见 tile 的空间泛化 |
| External-Test-4 | 完全未见灾害事件的跨事件泛化 |

每张表都要报告：

- 每个 seed；
- B2 real 与 B1 zero_pre 的配对差值；
- Accuracy、four-class Macro-F1、damage-only Macro-F1；
- Balanced Accuracy、binary damage F1；
- 每类 Precision / Recall / F1 / support；
- 每个事件的 Macro-F1 和 support；
- 三 seed 均值、样本标准差；
- tile-level paired bootstrap；
- event-level 结果，避免把同一事件内的 tile 当成完全独立样本。

外部测试仍属于 building-crop classification 实验：crop 位置来自 manifest 建筑框。若要宣称完全无 bbox 的端到端检测，需要另行修改输入和定位流程，不能沿用本表。

## 11. 共用 seed42 Stage 1 的三 seed 复用约定

为了节省时间，最终七事件实验采用一个固定的 Stage 1：

```text
seed42 Stage 1 best.pt
SHA256 = 9da72d7dae46ab34f6ccb88376f69566bdbd59a1a8490a7decaf5e101467f94f
```

这个 checkpoint 会同时作为 seed42、seed2026、seed3407 三个 Stage 2 训练的共享初始化。

这不是“三个 Stage 2 都使用 seed42”。准确规则是：

- Stage 1 checkpoint 固定为 seed42；
- Stage 2 data sampler、augmentation、dropout 和初始化补充仍分别使用 42、2026、3407；
- 三个结果必须记录 `stage1_shared_seed=42` 和各自的 `stage2_seed`；
- 报告中要明确这是“shared Stage 1”设计，不能把 Stage 1 的 seed 变化计入多 seed 方差。

对应配置：

```text
configs/within_event_7events_b2_champion_maskpool_seed42.json
configs/within_event_7events_b2_champion_maskpool_seed2026.json
configs/within_event_7events_b2_champion_maskpool_seed3407.json

configs/within_event_7events_b1_champion_zero_pre_seed42.json
configs/within_event_7events_b1_champion_zero_pre_seed2026.json
configs/within_event_7events_b1_champion_zero_pre_seed3407.json
```

所有配置都绑定同一份七事件 manifest，并保留各自的 Stage 2 seed 和独立输出目录。

### 11.1 启动 B2

必须显式传入共享 Stage 1：

```bash
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage \
  --config configs/within_event_7events_b2_champion_maskpool_seed42.json \
  --stage1-checkpoint /shared/champion_seed42/localization/best.pt \
  --intervention real \
  --device cuda \
  --num-workers 2 \
  --max-open-files 4 \
  --max-tasks-per-child 2000
```

seed2026 和 seed3407 只替换 `--config`，`--stage1-checkpoint` 指向同一个文件。

### 11.2 启动 B1

B1 使用 Champion 架构，但训练、验证和测试都采用 `zero_pre`：

```bash
python -u -m stage_b_damage.swin_t_b2_champion_maskpool.train_damage \
  --config configs/within_event_7events_b1_champion_zero_pre_seed2026.json \
  --stage1-checkpoint /shared/champion_seed42/localization/best.pt \
  --intervention zero_pre \
  --device cuda \
  --num-workers 2 \
  --max-open-files 4 \
  --max-tasks-per-child 2000
```

不要用 `run_champion.py --stage all` 跑 seed2026 或 seed3407，因为它会尝试按新 seed 寻找或训练自己的 Stage 1。这里只运行 damage 阶段。

### 11.3 复用前的强制校验

加载 Stage 1 时必须同时检查：

- `best.pt` SHA256；
- checkpoint 内的 `manifest_sha256`；
- 当前训练配置的 `manifest_sha256`；
- checkpoint 内记录的 Stage 1 最佳 epoch。

训练代码已增加 manifest 一致性检查：共享权重可以和不同 Stage 2 seed 配置搭配，但不能和不同数据版本的 manifest 搭配。验证时使用与训练相同的 intervention，避免 B1 用真实灾前图选择 checkpoint。

### 11.4 最少共享包

发布给队友的共享包应至少包含：

```text
localization/best.pt
manifest_classification.csv
split_map.csv

configs/within_event_7events_b2_champion_maskpool_seed42.json
configs/within_event_7events_b2_champion_maskpool_seed2026.json
configs/within_event_7events_b2_champion_maskpool_seed3407.json
configs/within_event_7events_b1_champion_zero_pre_seed42.json
configs/within_event_7events_b1_champion_zero_pre_seed2026.json
configs/within_event_7events_b1_champion_zero_pre_seed3407.json

SHA256SUMS.txt
README_ZH.md
```

如果 `split_report.json` 和 `data_lock.json` 存在，应一并共享。原始影像、Stage 1 `last.pt`、旧 Stage 2 checkpoint 和 Python 环境不需要塞进同一个包。

权重和完整 manifest 体积较大，按仓库规则放在 Release 或学校共享存储；普通 Git 只保留配置、文档和哈希。

共享包的完整说明见 [Champion 共享 Stage 1 包](CHAMPION_SHARED_STAGE1_PACKAGE_README_ZH.md)。

## 12. 关联文档

- [7-event 实验协议](WITHIN_EVENT_7EVENT_SWINT_COMPARISON_PLAN.md)
- [Champion-style 方案](CHAMPION_STYLE_SIAMESE_MASKPOOL_PLAN.md)
- [实验管理规则](../experiment_management.md)
- [故障排查](TROUBLESHOOTING.md)
- [Champion seed42 结果汇总](../../reports/within_event_champion_seed42/README.md)
