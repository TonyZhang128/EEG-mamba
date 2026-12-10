# EEGNet 被试内 Valence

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

五种子的试次级 Macro-F1 为 **0.4704 ± 0.0266**，Accuracy 为 **0.5633 ± 0.0350**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.4723 | 0.5469 | 0.5148 | 0.5366 | 118.76 |
| [43](#seed-43) | 32 | 0.4419 | 0.5391 | 0.4885 | 0.4935 | 125.33 |
| [44](#seed-44) | 32 | 0.5129 | 0.6250 | 0.5612 | 0.5840 | 122.72 |
| [45](#seed-45) | 32 | 0.4681 | 0.5547 | 0.5211 | 0.6042 | 125.81 |
| [46](#seed-46) | 32 | 0.4566 | 0.5508 | 0.5214 | 0.5470 | 127.34 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4723 ± 0.1841 | 0.5469 ± 0.1789 | 0.4946 ± 0.2347 | 0.5148 ± 0.1765 | 0.5148 ± 0.1765 | 0.5366 ± 0.2243 |
| 池化全部试次 | 0.5331 | 0.5469 | 0.5375 | 0.5355 | 0.5355 | 0.5631 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6693 → 0.1258**，验证 Loss 为 **0.6875 → 1.1142**。训练 Accuracy 为 0.5974 → 0.9576，验证 Accuracy 为 0.5610 → 0.5666。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 12。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6666。用所选 checkpoint 测得的窗口 Loss 为 0.9316，窗口 Accuracy 为 0.5428。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/confusion_normalized.png) |

真实 Low 中有 48/116 个试次判对（41.4%），真实 High 中有 92/140 个试次判对（65.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 15:50:30,020 至 2026-11-28 15:52:37,293（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 118.76 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `5de505f35474384010a37739ea79ea2adc6a4f26dfa1f0f2c98a4a3c847838fc`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `3fdbb034f53ad44697fcec677b488ccf49ed19115c6f9d7924d02e099681aafb`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --experiment eegnet lstm --protocol subject-dependent subject-independent --task valence --seed 42 --variant baseline --output-root /home/yanghao/EEG-Mamba/runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-155030_eegnet_subject-dependent_valence_s42_baseline_formal_36d5995a)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4419 ± 0.1892 | 0.5391 ± 0.1863 | 0.4375 ± 0.2275 | 0.4885 ± 0.1815 | 0.4885 ± 0.1815 | 0.4935 ± 0.2467 |
| 池化全部试次 | 0.5343 | 0.5391 | 0.5343 | 0.5345 | 0.5345 | 0.5450 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6593 → 0.1269**，验证 Loss 为 **0.6872 → 1.0872**。训练 Accuracy 为 0.6215 → 0.9570，验证 Accuracy 为 0.5775 → 0.5837。

32 名被试分别选取 checkpoint，所选 epoch 范围为 2–29，中位数为 11。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6727。用所选 checkpoint 测得的窗口 Loss 为 0.9237，窗口 Accuracy 为 0.5333。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/confusion_normalized.png) |

真实 Low 中有 56/113 个试次判对（49.6%），真实 High 中有 82/143 个试次判对（57.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:37:33,419 至 2026-11-28 16:39:49,689（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 125.33 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2b2589f5a44e51476d2fd39dbb6109538daadf10005130786c5b34d4ba2cf503`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `eca207aa9e2d7dfb95eb49aff60c4900f4dfbeed8c666d4398d539050c1b9caf`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-163733_eegnet_subject-dependent_valence_s43_baseline_formal_a2ff0a32)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5129 ± 0.1636 | 0.6250 ± 0.1309 | 0.5197 ± 0.2142 | 0.5612 ± 0.1383 | 0.5612 ± 0.1383 | 0.5840 ± 0.2436 |
| 池化全部试次 | 0.6062 | 0.6250 | 0.6155 | 0.6066 | 0.6066 | 0.6066 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6653 → 0.1311**，验证 Loss 为 **0.6875 → 1.1936**。训练 Accuracy 为 0.6007 → 0.9554，验证 Accuracy 为 0.5661 → 0.5743。

32 名被试分别选取 checkpoint，所选 epoch 范围为 3–30，中位数为 15.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6657。用所选 checkpoint 测得的窗口 Loss 为 0.8818，窗口 Accuracy 为 0.5837。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/confusion_normalized.png) |

真实 Low 中有 52/111 个试次判对（46.8%），真实 High 中有 108/145 个试次判对（74.5%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:46:34,868 至 2026-11-28 16:48:47,313（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 122.72 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2e0add71aa764ebfca56b5bd8c14c4eef1518d9c7d84dc69d241af051412d9ec`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6574b627824dfd64c687f11dd78a75fccb675c58e6a0f85110931eba8f4351e4`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-164634_eegnet_subject-dependent_valence_s44_baseline_formal_49660e91)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4681 ± 0.1394 | 0.5547 ± 0.1307 | 0.4850 ± 0.2021 | 0.5211 ± 0.1178 | 0.5211 ± 0.1178 | 0.6042 ± 0.1702 |
| 池化全部试次 | 0.5485 | 0.5547 | 0.5484 | 0.5486 | 0.5486 | 0.5921 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6575 → 0.1185**，验证 Loss 为 **0.6876 → 1.2067**。训练 Accuracy 为 0.6150 → 0.9610，验证 Accuracy 为 0.5617 → 0.5711。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 18.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6504。用所选 checkpoint 测得的窗口 Loss 为 0.9293，窗口 Accuracy 为 0.5618。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/confusion_normalized.png) |

真实 Low 中有 56/112 个试次判对（50.0%），真实 High 中有 86/144 个试次判对（59.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:55:33,478 至 2026-11-28 16:57:46,134（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 125.81 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `7bab2b28992a7a8f14e62e8c70c2012f3d882ac8ef5df8b78ecb08ae4d3ca1a4`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `2c5bec0ddd1c706f22a85296ddbecf7d2dfd44c2f48c57af1b6c4b133460089b`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-165533_eegnet_subject-dependent_valence_s45_baseline_formal_e4f11f9b)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4566 ± 0.2086 | 0.5508 ± 0.1979 | 0.4523 ± 0.2595 | 0.5214 ± 0.1782 | 0.5214 ± 0.1782 | 0.5470 ± 0.2328 |
| 池化全部试次 | 0.5377 | 0.5508 | 0.5446 | 0.5416 | 0.5416 | 0.6131 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6650 → 0.1178**，验证 Loss 为 **0.6870 → 1.3379**。训练 Accuracy 为 0.6070 → 0.9613，验证 Accuracy 为 0.5834 → 0.5430。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 12。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6057。用所选 checkpoint 测得的窗口 Loss 为 0.7770，窗口 Accuracy 为 0.5443。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/confusion_normalized.png) |

真实 Low 中有 49/119 个试次判对（41.2%），真实 High 中有 92/137 个试次判对（67.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:04:29,795 至 2026-11-28 17:06:45,635（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 127.34 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `ae3e1c26877c8bbd95b626941fd365da6c7e15c4532cc225ee43736d11798591`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c04280c2471b271818b91e2665d435d42c9f931faad7e396d94b7e3bc0d732e9`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-170429_eegnet_subject-dependent_valence_s46_baseline_formal_27ba8808)

</details>
