# CDCN + DE-LDS 跨被试 Arousal

EXP-001 · DEAP 基准协议 v2.0（BP-001） · DE-LDS · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

## 有效训练配置

| 设置 | 实际取值 |
| --- | --- |
| 输入 | `(B, 32, 5) float32` |
| 参数量 | 125,546 |
| 模型参数 | `{"block_layers": [6, 6, 6], "dropout": 0.5, "growth_rate": 12}` |
| 设备与 CPU 线程 | `cuda`，4 线程 |
| 优化器与训练预算 | AdamW，30 epoch，batch 64 |
| 学习率与 weight decay | 0.001 / 0.0001 |
| 梯度裁剪与显式参数范数惩罚 | 1 / 0 |
| 早停耐心、调度耐心、训练噪声 | 0 / 0 / 0 |

划分先于窗口生成。训练集拟合标准化参数，验证和测试复用该参数。测试每个试次的 60 个窗口由所选 checkpoint 推理，随后聚合为一个试次预测。 [DEAP 基准协议 v2.0](../../../../01_benchmark/03_1_emotion.md)

## 五个种子的测试结果

五种子的试次级 Macro-F1 为 **0.4469 ± 0.0412**，Accuracy 为 **0.4908 ± 0.0475**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.4890 | 0.5208 | 0.5123 | 0.5507 | 196.54 |
| [43](#seed-43) | 6 | 0.4395 | 0.4833 | 0.5312 | 0.4819 | 204.93 |
| [44](#seed-44) | 6 | 0.4339 | 0.4917 | 0.4930 | 0.4620 | 218.32 |
| [45](#seed-45) | 6 | 0.3883 | 0.4167 | 0.4557 | 0.4421 | 232.33 |
| [46](#seed-46) | 6 | 0.4837 | 0.5417 | 0.5315 | 0.5237 | 236.58 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4890 ± 0.1293 | 0.5208 ± 0.1188 | 0.5118 ± 0.1135 | 0.5123 ± 0.1276 | 0.5123 ± 0.1276 | 0.5507 ± 0.1353 |
| 池化全部试次 | 0.5064 | 0.5208 | 0.5117 | 0.5109 | 0.5109 | 0.5107 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6340 → 0.0181**，验证 Loss 为 **0.7964 → 6.2201**。训练 Accuracy 为 0.6373 → 0.9952，验证 Accuracy 为 0.5483 → 0.5641。

验证集选中第 30 个 epoch。该轮的验证试次 Macro-F1 为 0.5566。用所选 checkpoint 测得的窗口 Loss 为 6.4156，窗口 Accuracy 为 0.5340。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/confusion_normalized.png) |

真实 Low 中有 42/111 个试次判对（37.8%），真实 High 中有 83/129 个试次判对（64.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:51:49,611 至 2026-11-28 18:55:14,632（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 196.54 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `fdf67196d2b90bf313a52ac314dc0d2fcfa724c754f61a83221291ca7355149c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `f9a87936b05b0919814739142c18e8c53df569221c4657922f78ca3eb24caeeb`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task arousal --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s04, s05, s08, s09, s14, s15, s18, s19, s21, s22, s24, s25, s28, s29, s30, s31, s32 | 20 | 800 |
| 验证集 | s07, s10, s13, s17, s20, s23 | 6 | 240 |
| 测试集 | s06, s11, s12, s16, s26, s27 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-185149_cdcn_subject-independent_arousal_s42_baseline_formal_79f308f8)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4395 ± 0.1470 | 0.4833 ± 0.1875 | 0.5643 ± 0.1101 | 0.5312 ± 0.0668 | 0.5312 ± 0.0668 | 0.4819 ± 0.1312 |
| 池化全部试次 | 0.4772 | 0.4833 | 0.4875 | 0.4867 | 0.4867 | 0.4347 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6322 → 0.0181**，验证 Loss 为 **1.1367 → 9.4749**。训练 Accuracy 为 0.6444 → 0.9956，验证 Accuracy 为 0.3774 → 0.3804。

验证集选中第 15 个 epoch。该轮的验证试次 Macro-F1 为 0.4195。用所选 checkpoint 测得的窗口 Loss 为 6.6774，窗口 Accuracy 为 0.4800。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/confusion_normalized.png) |

真实 Low 中有 45/90 个试次判对（50.0%），真实 High 中有 71/150 个试次判对（47.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:00:25,380 至 2026-11-28 19:03:59,448（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 204.93 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `72a03ee4349c6f5594f5aaf33de336346b44ff1be1606c35fe0c8e071559a597`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `0145bc6f399689fd2ad58a3c00c697996e30c93ae10d9e4e95bfd9c50e9e1a63`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task arousal --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s03, s04, s05, s09, s10, s12, s14, s15, s16, s17, s18, s20, s22, s23, s25, s26, s27, s30, s31 | 20 | 800 |
| 验证集 | s02, s07, s11, s19, s21, s32 | 6 | 240 |
| 测试集 | s06, s08, s13, s24, s28, s29 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-190025_cdcn_subject-independent_arousal_s43_baseline_formal_c96d7dd3)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4339 ± 0.1300 | 0.4917 ± 0.1375 | 0.4554 ± 0.1590 | 0.4930 ± 0.1094 | 0.4930 ± 0.1094 | 0.4620 ± 0.1144 |
| 池化全部试次 | 0.4624 | 0.4917 | 0.4634 | 0.4657 | 0.4657 | 0.4309 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6143 → 0.0187**，验证 Loss 为 **1.2244 → 6.1762**。训练 Accuracy 为 0.6594 → 0.9961，验证 Accuracy 为 0.4713 → 0.5156。

验证集选中第 15 个 epoch。该轮的验证试次 Macro-F1 为 0.5068。用所选 checkpoint 测得的窗口 Loss 为 5.9307，窗口 Accuracy 为 0.4927。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/confusion_normalized.png) |

真实 Low 中有 31/100 个试次判对（31.0%），真实 High 中有 87/140 个试次判对（62.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:09:27,958 至 2026-11-28 19:13:08,262（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 218.32 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f783a321ba4b90f4da9f51bec784dee0544d87e0f98fdc29ef34b2c0db685742`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `7abb27ef2fcb36ccb3b03e91313814aaa7ef785af6c1b93b2987dbf47d4ba9f2`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task arousal --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s04, s06, s08, s09, s10, s12, s13, s17, s18, s19, s20, s22, s23, s24, s25, s26, s27, s28, s32 | 20 | 800 |
| 验证集 | s03, s05, s07, s11, s16, s29 | 6 | 240 |
| 测试集 | s02, s14, s15, s21, s30, s31 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-190927_cdcn_subject-independent_arousal_s44_baseline_formal_40f56df7)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3883 ± 0.0516 | 0.4167 ± 0.0376 | 0.4768 ± 0.1210 | 0.4557 ± 0.0451 | 0.4557 ± 0.0451 | 0.4421 ± 0.0737 |
| 池化全部试次 | 0.4165 | 0.4167 | 0.4203 | 0.4198 | 0.4198 | 0.4201 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6139 → 0.0157**，验证 Loss 为 **1.2014 → 8.2979**。训练 Accuracy 为 0.6569 → 0.9955，验证 Accuracy 为 0.4869 → 0.4547。

验证集选中第 25 个 epoch。该轮的验证试次 Macro-F1 为 0.4904。用所选 checkpoint 测得的窗口 Loss 为 12.2963，窗口 Accuracy 为 0.4151。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/confusion_normalized.png) |

真实 Low 中有 48/107 个试次判对（44.9%），真实 High 中有 52/133 个试次判对（39.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:18:35,225 至 2026-11-28 19:22:28,111（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 232.33 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c890e7bcca40b0a9ca76abefd53184ef193c29b8176a715b1118d998f9e62c2b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `08eaa2cc75cee65c1197a17685bd27f2cc143c295cd0758e24e7eca0cf51e9d0`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task arousal --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s04, s05, s09, s10, s11, s13, s14, s16, s18, s20, s21, s23, s24, s25, s27, s28, s30 | 20 | 800 |
| 验证集 | s07, s12, s15, s17, s19, s31 | 6 | 240 |
| 测试集 | s06, s08, s22, s26, s29, s32 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-191835_cdcn_subject-independent_arousal_s45_baseline_formal_4e1b4650)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4837 ± 0.1031 | 0.5417 ± 0.0876 | 0.4875 ± 0.1453 | 0.5315 ± 0.0341 | 0.5315 ± 0.0341 | 0.5237 ± 0.0771 |
| 池化全部试次 | 0.5391 | 0.5417 | 0.5398 | 0.5403 | 0.5403 | 0.5473 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6056 → 0.0117**，验证 Loss 为 **1.0500 → 9.9062**。训练 Accuracy 为 0.6642 → 0.9972，验证 Accuracy 为 0.4399 → 0.4906。

验证集选中第 13 个 epoch。该轮的验证试次 Macro-F1 为 0.5119。用所选 checkpoint 测得的窗口 Loss 为 5.7958，窗口 Accuracy 为 0.5405。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/confusion_normalized.png) |

真实 Low 中有 56/106 个试次判对（52.8%），真实 High 中有 74/134 个试次判对（55.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:27:56,023 至 2026-11-28 19:31:53,052（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 236.58 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f2deb753fd714c1970ac66ecf633883fd4194edf5734a27ce78e20d5b3d39fdf`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `d3b8eb12bb3d77bbbc8b4011f75cb3daabdccec1e1f0822066d62c91d065dd2b`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task arousal --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s05, s08, s09, s11, s13, s17, s18, s19, s20, s21, s23, s24, s26, s28, s29, s30, s32 | 20 | 800 |
| 验证集 | s06, s07, s14, s15, s25, s27 | 6 | 240 |
| 测试集 | s04, s10, s12, s16, s22, s31 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-192756_cdcn_subject-independent_arousal_s46_baseline_formal_30a863ca)

</details>
