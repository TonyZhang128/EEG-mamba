# EEGNet 被试内 Arousal

EXP-001 · DEAP 基准协议 v2.0（BP-001） · Raw EEG · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

## 有效训练配置

| 设置 | 实际取值 |
| --- | --- |
| 输入 | `(B, 32, 128) float32` |
| 参数量 | 1,746 |
| 模型参数 | `{"D": 2, "F1": 8, "drop_prob": 0.25, "kernel_length": 64}` |
| 设备与 CPU 线程 | `cuda`，4 线程 |
| 优化器与训练预算 | AdamW，30 epoch，batch 64 |
| 学习率与 weight decay | 0.001 / 0.0001 |
| 梯度裁剪与显式参数范数惩罚 | 1 / 0 |
| 早停耐心、调度耐心、训练噪声 | 0 / 0 / 0 |

划分先于窗口生成。训练集拟合标准化参数，验证和测试复用该参数。测试每个试次的 60 个窗口由所选 checkpoint 推理，随后聚合为一个试次预测。 [DEAP 基准协议 v2.0](../../../../01_benchmark/03_1_emotion.md)

## 五个种子的测试结果

五种子的试次级 Macro-F1 为 **0.4599 ± 0.0172**，Accuracy 为 **0.6297 ± 0.0075**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.4297 | 0.6211 | 0.4984 | 0.5366 | 127.57 |
| [43](#seed-43) | 32 | 0.4684 | 0.6406 | 0.5157 | 0.5398 | 127.59 |
| [44](#seed-44) | 32 | 0.4659 | 0.6250 | 0.5068 | 0.5589 | 121.39 |
| [45](#seed-45) | 32 | 0.4719 | 0.6328 | 0.5292 | 0.5632 | 123.65 |
| [46](#seed-46) | 32 | 0.4635 | 0.6289 | 0.5252 | 0.5538 | 125.52 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4297 ± 0.1197 | 0.6211 ± 0.1539 | 0.3925 ± 0.1466 | 0.4984 ± 0.1004 | 0.4984 ± 0.1004 | 0.5366 ± 0.2410 |
| 池化全部试次 | 0.6067 | 0.6211 | 0.6115 | 0.6064 | 0.6064 | 0.6370 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6583 → 0.1170**，验证 Loss 为 **0.6802 → 1.0942**。训练 Accuracy 为 0.6158 → 0.9617，验证 Accuracy 为 0.6349 → 0.5971。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–28，中位数为 8。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5428。用所选 checkpoint 测得的窗口 Loss 为 0.7451，窗口 Accuracy 为 0.6145。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/confusion_normalized.png) |

真实 Low 中有 55/111 个试次判对（49.5%），真实 High 中有 104/145 个试次判对（71.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:13:35,412 至 2026-11-28 17:15:49,435（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 127.57 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `c9d00b08c2b9d151dfe01b97632c566eeeb3abd457823a14714cb5edc26328c0`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6f7eeea2a45670c3706ce05bcfaf0603bfb066cc45304d834b0e9ded214335fe`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-171335_eegnet_subject-dependent_arousal_s42_baseline_formal_2598804a)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4684 ± 0.1560 | 0.6406 ± 0.1789 | 0.4559 ± 0.2025 | 0.5157 ± 0.1360 | 0.5157 ± 0.1360 | 0.5398 ± 0.2729 |
| 池化全部试次 | 0.6275 | 0.6406 | 0.6323 | 0.6268 | 0.6268 | 0.6641 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6438 → 0.1097**，验证 Loss 为 **0.6811 → 1.1393**。训练 Accuracy 为 0.6548 → 0.9644，验证 Accuracy 为 0.6340 → 0.5904。

32 名被试分别选取 checkpoint，所选 epoch 范围为 3–29，中位数为 10.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6082。用所选 checkpoint 测得的窗口 Loss 为 0.7352，窗口 Accuracy 为 0.6256。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/confusion_normalized.png) |

真实 Low 中有 58/111 个试次判对（52.3%），真实 High 中有 106/145 个试次判对（73.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:23:00,602 至 2026-11-28 17:25:08,811（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 127.59 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `6c14ac2ae90ac7a37632ac347dac8f61013dd54890e05de16f7187b341e9d53a`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `78e61ebf062647a97c4881755ca8f58911fa43fd0178aefab375b879903f4169`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-172300_eegnet_subject-dependent_arousal_s43_baseline_formal_a8091ab5)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4659 ± 0.1433 | 0.6250 ± 0.1710 | 0.4676 ± 0.1976 | 0.5068 ± 0.1330 | 0.5068 ± 0.1330 | 0.5589 ± 0.2291 |
| 池化全部试次 | 0.6062 | 0.6250 | 0.6155 | 0.6066 | 0.6066 | 0.6496 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6520 → 0.1154**，验证 Loss 为 **0.6814 → 1.2099**。训练 Accuracy 为 0.6324 → 0.9607，验证 Accuracy 为 0.6359 → 0.5923。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 14。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5732。用所选 checkpoint 测得的窗口 Loss 为 0.7993，窗口 Accuracy 为 0.6120。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/confusion_normalized.png) |

真实 Low 中有 52/111 个试次判对（46.8%），真实 High 中有 108/145 个试次判对（74.5%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:31:51,220 至 2026-11-28 17:34:00,668（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 121.39 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `715300d7b874d39392d0dcc038f2676ab801a404ae4d0202d8202d6eb47c39f9`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `aab3681b5b31c71a5bb9cb22c445f83807c456c442e2cb83b3e27416049e4d60`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-173151_eegnet_subject-dependent_arousal_s44_baseline_formal_d310c05a)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4719 ± 0.1517 | 0.6328 ± 0.1521 | 0.4675 ± 0.2166 | 0.5292 ± 0.1169 | 0.5292 ± 0.1169 | 0.5632 ± 0.2145 |
| 池化全部试次 | 0.6157 | 0.6328 | 0.6227 | 0.6153 | 0.6153 | 0.6628 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6407 → 0.1036**，验证 Loss 为 **0.6787 → 1.1862**。训练 Accuracy 为 0.6482 → 0.9653，验证 Accuracy 为 0.6418 → 0.5979。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 8.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5818。用所选 checkpoint 测得的窗口 Loss 为 0.7703，窗口 Accuracy 为 0.6140。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/confusion_normalized.png) |

真实 Low 中有 54/110 个试次判对（49.1%），真实 High 中有 108/146 个试次判对（74.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:40:57,537 至 2026-11-28 17:43:09,546（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 123.65 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `027685a98dcd2ad2e35826ba4520cc08c12a25cffa30037c6b05644fc3dd9ee7`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6413480d656d204033ccc7405e39bf0fe473c4b9a6198923b23a8dfe78146af5`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-174057_eegnet_subject-dependent_arousal_s45_baseline_formal_14dbb883)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4635 ± 0.1547 | 0.6289 ± 0.1539 | 0.4421 ± 0.1899 | 0.5252 ± 0.1296 | 0.5252 ± 0.1296 | 0.5538 ± 0.2351 |
| 池化全部试次 | 0.6066 | 0.6289 | 0.6203 | 0.6080 | 0.6080 | 0.6409 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6529 → 0.1028**，验证 Loss 为 **0.6806 → 1.1784**。训练 Accuracy 为 0.6370 → 0.9663，验证 Accuracy 为 0.6385 → 0.5939。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 15。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5522。用所选 checkpoint 测得的窗口 Loss 为 0.8487，窗口 Accuracy 为 0.6180。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/confusion_normalized.png) |

真实 Low 中有 50/111 个试次判对（45.0%），真实 High 中有 111/145 个试次判对（76.6%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:50:12,558 至 2026-11-28 17:52:26,415（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 125.52 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `dd986c74ba66e5f709bedffb15c1c291abe7cb6ec389081fce9fd285132e2f02`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `ff3b3c904ee29f8c897084879a3899e3a72424c99c42cdac134a3029935b0d73`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-175012_eegnet_subject-dependent_arousal_s46_baseline_formal_ed13e337)

</details>
