# DGCNN + PSD 被试内 Arousal

EXP-001 · DEAP 基准协议 v2.0（BP-001） · PSD · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

## 有效训练配置

| 设置 | 实际取值 |
| --- | --- |
| 输入 | `(B, 32, 5) float32` |
| 参数量 | 1,051,779 |
| 模型参数 | `{"dropout": 0.5, "order": 2, "widths": [128]}` |
| 设备与 CPU 线程 | `cuda`，4 线程 |
| 优化器与训练预算 | AdamW，30 epoch，batch 64 |
| 学习率与 weight decay | 0.001 / 0.0001 |
| 梯度裁剪与显式参数范数惩罚 | 1 / 0.01 |
| 早停耐心、调度耐心、训练噪声 | 0 / 0 / 0 |

划分先于窗口生成。训练集拟合标准化参数，验证和测试复用该参数。测试每个试次的 60 个窗口由所选 checkpoint 推理，随后聚合为一个试次预测。 [DEAP 基准协议 v2.0](../../../../01_benchmark/03_1_emotion.md)

## 五个种子的测试结果

五种子的试次级 Macro-F1 为 **0.4972 ± 0.0345**，Accuracy 为 **0.6305 ± 0.0296**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.5137 | 0.6602 | 0.5497 | 0.5732 | 83.51 |
| [43](#seed-43) | 32 | 0.5322 | 0.6484 | 0.5599 | 0.5144 | 78.15 |
| [44](#seed-44) | 32 | 0.5196 | 0.6445 | 0.5624 | 0.6237 | 77.88 |
| [45](#seed-45) | 32 | 0.4650 | 0.6094 | 0.5164 | 0.5203 | 76.23 |
| [46](#seed-46) | 32 | 0.4555 | 0.5898 | 0.4896 | 0.4955 | 81.20 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5137 ± 0.1389 | 0.6602 ± 0.1463 | 0.5411 ± 0.2234 | 0.5497 ± 0.1046 | 0.5497 ± 0.1046 | 0.5732 ± 0.2919 |
| 池化全部试次 | 0.6424 | 0.6602 | 0.6545 | 0.6419 | 0.6419 | 0.6800 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.9422 → 0.3208**，验证 Loss 为 **1.0375 → 1.0260**。训练 Accuracy 为 0.6611 → 0.8603，验证 Accuracy 为 0.6007 → 0.5874。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 7.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5859。用所选 checkpoint 测得的窗口 Loss 为 0.8854，窗口 Accuracy 为 0.6122。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/confusion_normalized.png) |

真实 Low 中有 56/111 个试次判对（50.5%），真实 High 中有 113/145 个试次判对（77.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:18:46,643 至 2026-11-28 17:20:10,804（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 83.51 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `c9d00b08c2b9d151dfe01b97632c566eeeb3abd457823a14714cb5edc26328c0`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `e74c3d6238405f389e9a8f96a54d7111cb86f206922d92c738447e8a6c866ea6`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-171846_dgcnn_psd_subject-dependent_arousal_s42_baseline_formal_a75c6c52)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5322 ± 0.2037 | 0.6484 ± 0.2068 | 0.5597 ± 0.2407 | 0.5599 ± 0.1880 | 0.5599 ± 0.1880 | 0.5144 ± 0.2370 |
| 池化全部试次 | 0.6377 | 0.6484 | 0.6407 | 0.6368 | 0.6368 | 0.6353 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **1.0059 → 0.3107**，验证 Loss 为 **1.2841 → 1.0819**。训练 Accuracy 为 0.6645 → 0.8644，验证 Accuracy 为 0.5854 → 0.5910。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–28，中位数为 10.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5487。用所选 checkpoint 测得的窗口 Loss 为 0.9909，窗口 Accuracy 为 0.5842。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/confusion_normalized.png) |

真实 Low 中有 61/111 个试次判对（55.0%），真实 High 中有 105/145 个试次判对（72.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:28:01,484 至 2026-11-28 17:29:21,676（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 78.15 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `6c14ac2ae90ac7a37632ac347dac8f61013dd54890e05de16f7187b341e9d53a`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `381176c3a8f1a26e58f920b77bfceb88356c905b6fa806c30100760b44ea3a5d`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-172801_dgcnn_psd_subject-dependent_arousal_s43_baseline_formal_009a7ba3)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5196 ± 0.1654 | 0.6445 ± 0.1683 | 0.5429 ± 0.2080 | 0.5624 ± 0.1583 | 0.5624 ± 0.1583 | 0.6237 ± 0.2353 |
| 池化全部试次 | 0.6361 | 0.6445 | 0.6372 | 0.6355 | 0.6355 | 0.6778 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.9355 → 0.3120**，验证 Loss 为 **1.1597 → 1.1309**。训练 Accuracy 为 0.6672 → 0.8628，验证 Accuracy 为 0.5815 → 0.5734。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 11。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5805。用所选 checkpoint 测得的窗口 Loss 为 0.9010，窗口 Accuracy 为 0.6056。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/confusion_normalized.png) |

真实 Low 中有 63/111 个试次判对（56.8%），真实 High 中有 102/145 个试次判对（70.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:37:04,777 至 2026-11-28 17:38:26,595（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 77.88 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `715300d7b874d39392d0dcc038f2676ab801a404ae4d0202d8202d6eb47c39f9`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `3f0d9f8ab5888c603cb2ce531d7bf84d3efb9f48f7f5d47673c1a94c74c210ef`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-173704_dgcnn_psd_subject-dependent_arousal_s44_baseline_formal_f554ed06)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4650 ± 0.1196 | 0.6094 ± 0.1299 | 0.4634 ± 0.1770 | 0.5164 ± 0.1006 | 0.5164 ± 0.1006 | 0.5203 ± 0.2559 |
| 池化全部试次 | 0.5951 | 0.6094 | 0.5983 | 0.5948 | 0.5948 | 0.6177 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.9171 → 0.3041**，验证 Loss 为 **1.1219 → 1.0100**。训练 Accuracy 为 0.6704 → 0.8687，验证 Accuracy 为 0.5965 → 0.5889。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–27，中位数为 10。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5915。用所选 checkpoint 测得的窗口 Loss 为 1.0526，窗口 Accuracy 为 0.5777。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/confusion_normalized.png) |

真实 Low 中有 54/110 个试次判对（49.1%），真实 High 中有 102/146 个试次判对（69.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:46:14,855 至 2026-11-28 17:47:35,430（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 76.23 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `027685a98dcd2ad2e35826ba4520cc08c12a25cffa30037c6b05644fc3dd9ee7`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c2ffa33a940f0321015f5ae197d7bb20ed476c95b22329ef6576c5b2e934a985`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-174614_dgcnn_psd_subject-dependent_arousal_s45_baseline_formal_1fb29854)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4555 ± 0.1555 | 0.5898 ± 0.1937 | 0.4475 ± 0.1802 | 0.4896 ± 0.1440 | 0.4896 ± 0.1440 | 0.4955 ± 0.2426 |
| 池化全部试次 | 0.5779 | 0.5898 | 0.5796 | 0.5777 | 0.5777 | 0.6267 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **1.0318 → 0.3071**，验证 Loss 为 **1.1899 → 1.0406**。训练 Accuracy 为 0.6627 → 0.8651，验证 Accuracy 为 0.6079 → 0.5964。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 8.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6127。用所选 checkpoint 测得的窗口 Loss 为 1.0359，窗口 Accuracy 为 0.5792。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/confusion_normalized.png) |

真实 Low 中有 54/111 个试次判对（48.6%），真实 High 中有 97/145 个试次判对（66.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:55:31,710 至 2026-11-28 17:56:57,206（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 81.20 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `dd986c74ba66e5f709bedffb15c1c291abe7cb6ec389081fce9fd285132e2f02`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `16c07dad529b27be740e91998cc4b896210ea8be1dd390be1e82b25408468fc3`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-175531_dgcnn_psd_subject-dependent_arousal_s46_baseline_formal_c7993f82)

</details>
