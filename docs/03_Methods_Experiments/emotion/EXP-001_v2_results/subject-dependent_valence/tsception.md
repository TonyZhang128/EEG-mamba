# TSception 被试内 Valence

EXP-001 · DEAP 基准协议 v2.0（BP-001） · Raw EEG · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

## 有效训练配置

| 设置 | 实际取值 |
| --- | --- |
| 输入 | `(B, 32, 128) float32` |
| 参数量 | 12,563 |
| 模型参数 | `{"dropout": 0.5, "hidden_size": 32, "spatial_filters": 15, "temporal_filters": 15}` |
| 设备与 CPU 线程 | `cuda`，4 线程 |
| 优化器与训练预算 | AdamW，30 epoch，batch 64 |
| 学习率与 weight decay | 0.001 / 0.0001 |
| 梯度裁剪与显式参数范数惩罚 | 1 / 0 |
| 早停耐心、调度耐心、训练噪声 | 0 / 0 / 0 |

划分先于窗口生成。训练集拟合标准化参数，验证和测试复用该参数。测试每个试次的 60 个窗口由所选 checkpoint 推理，随后聚合为一个试次预测。 [DEAP 基准协议 v2.0](../../../../01_benchmark/03_1_emotion.md)

## 五个种子的测试结果

五种子的试次级 Macro-F1 为 **0.5010 ± 0.0207**，Accuracy 为 **0.5805 ± 0.0208**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.5228 | 0.5898 | 0.5594 | 0.6081 | 91.01 |
| [43](#seed-43) | 32 | 0.4811 | 0.5508 | 0.5151 | 0.4845 | 93.94 |
| [44](#seed-44) | 32 | 0.5219 | 0.6055 | 0.5500 | 0.5514 | 96.86 |
| [45](#seed-45) | 32 | 0.4811 | 0.5703 | 0.5349 | 0.5967 | 98.60 |
| [46](#seed-46) | 32 | 0.4983 | 0.5859 | 0.5508 | 0.5452 | 90.73 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5228 ± 0.1387 | 0.5898 ± 0.1239 | 0.5515 ± 0.1844 | 0.5594 ± 0.1299 | 0.5594 ± 0.1299 | 0.6081 ± 0.2009 |
| 池化全部试次 | 0.5779 | 0.5898 | 0.5834 | 0.5792 | 0.5792 | 0.6211 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6414 → 0.0114**，验证 Loss 为 **0.6830 → 2.4736**。训练 Accuracy 为 0.6380 → 0.9967，验证 Accuracy 为 0.5607 → 0.5692。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–25，中位数为 7。所选 checkpoint 的验证试次 Macro-F1 平均为 0.7146。用所选 checkpoint 测得的窗口 Loss 为 1.1029，窗口 Accuracy 为 0.5581。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/confusion_normalized.png) |

真实 Low 中有 54/116 个试次判对（46.6%），真实 High 中有 97/140 个试次判对（69.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 15:57:09,112 至 2026-11-28 15:58:41,838（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 91.01 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `5de505f35474384010a37739ea79ea2adc6a4f26dfa1f0f2c98a4a3c847838fc`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `33385b30807888ac84b82aab2bb323397fa0cd2c2bb67549114405b4599b732b`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --experiment tsception --protocol subject-dependent --task valence --variant baseline --seed 42 --output-root /home/yanghao/EEG-Mamba/runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-155709_tsception_subject-dependent_valence_s42_baseline_formal_279b6b76)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4811 ± 0.1696 | 0.5508 ± 0.1764 | 0.5025 ± 0.2140 | 0.5151 ± 0.1667 | 0.5151 ± 0.1667 | 0.4845 ± 0.2495 |
| 池化全部试次 | 0.5449 | 0.5508 | 0.5449 | 0.5450 | 0.5450 | 0.5459 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6668 → 0.0101**，验证 Loss 为 **0.6920 → 2.6031**。训练 Accuracy 为 0.5750 → 0.9976，验证 Accuracy 为 0.5258 → 0.5677。

32 名被试分别选取 checkpoint，所选 epoch 范围为 2–30，中位数为 4.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.7136。用所选 checkpoint 测得的窗口 Loss 为 1.1792，窗口 Accuracy 为 0.5465。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/confusion_normalized.png) |

真实 Low 中有 56/113 个试次判对（49.6%），真实 High 中有 85/143 个试次判对（59.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:41:11,114 至 2026-11-28 16:42:51,473（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 93.94 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2b2589f5a44e51476d2fd39dbb6109538daadf10005130786c5b34d4ba2cf503`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `bc3b7d74a083085959ea6b0e9c199408464df8426de84e10fa1f40a2cbb1801a`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-164111_tsception_subject-dependent_valence_s43_baseline_formal_a8d4eda7)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5219 ± 0.1610 | 0.6055 ± 0.1459 | 0.5560 ± 0.2202 | 0.5500 ± 0.1402 | 0.5500 ± 0.1402 | 0.5514 ± 0.2618 |
| 池化全部试次 | 0.5892 | 0.6055 | 0.5945 | 0.5894 | 0.5894 | 0.6038 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6399 → 0.0107**，验证 Loss 为 **0.6846 → 2.6468**。训练 Accuracy 为 0.6361 → 0.9971，验证 Accuracy 为 0.5527 → 0.5548。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–28，中位数为 8。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6983。用所选 checkpoint 测得的窗口 Loss 为 1.2548，窗口 Accuracy 为 0.5697。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/confusion_normalized.png) |

真实 Low 中有 52/111 个试次判对（46.8%），真实 High 中有 103/145 个试次判对（71.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:50:10,731 至 2026-11-28 16:51:51,392（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 96.86 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2e0add71aa764ebfca56b5bd8c14c4eef1518d9c7d84dc69d241af051412d9ec`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c070fbc790b2feb2f00eac76569acf6c9a98ef132738f817f33da820577c58f2`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-165010_tsception_subject-dependent_valence_s44_baseline_formal_1b31f628)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4811 ± 0.1297 | 0.5703 ± 0.1097 | 0.4940 ± 0.1782 | 0.5349 ± 0.1092 | 0.5349 ± 0.1092 | 0.5967 ± 0.1776 |
| 池化全部试次 | 0.5518 | 0.5703 | 0.5573 | 0.5536 | 0.5536 | 0.6104 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6388 → 0.0136**，验证 Loss 为 **0.6830 → 2.7014**。训练 Accuracy 为 0.6424 → 0.9963，验证 Accuracy 为 0.5601 → 0.5538。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–27，中位数为 4。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6617。用所选 checkpoint 测得的窗口 Loss 为 0.9713，窗口 Accuracy 为 0.5730。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/confusion_normalized.png) |

真实 Low 中有 47/112 个试次判对（42.0%），真实 High 中有 99/144 个试次判对（68.8%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:59:08,874 至 2026-11-28 17:00:52,896（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 98.60 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `7bab2b28992a7a8f14e62e8c70c2012f3d882ac8ef5df8b78ecb08ae4d3ca1a4`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `e1ad849a574119fe2ff95ab8986ae87824a3e6d1d7ae1904fe06b34073a75508`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-165908_tsception_subject-dependent_valence_s45_baseline_formal_b5b2b8d2)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4983 ± 0.1644 | 0.5859 ± 0.1470 | 0.5046 ± 0.2137 | 0.5508 ± 0.1291 | 0.5508 ± 0.1291 | 0.5452 ± 0.2144 |
| 池化全部试次 | 0.5834 | 0.5859 | 0.5835 | 0.5833 | 0.5833 | 0.5780 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6920 → 0.0100**，验证 Loss 为 **0.7041 → 2.7582**。训练 Accuracy 为 0.5223 → 0.9977，验证 Accuracy 为 0.4538 → 0.5469。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–28，中位数为 5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6564。用所选 checkpoint 测得的窗口 Loss 为 1.0772，窗口 Accuracy 为 0.5469。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/confusion_normalized.png) |

真实 Low 中有 65/119 个试次判对（54.6%），真实 High 中有 85/137 个试次判对（62.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:08:04,435 至 2026-11-28 17:09:41,567（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 90.73 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `ae3e1c26877c8bbd95b626941fd365da6c7e15c4532cc225ee43736d11798591`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `3c940384f9895b2ebd370c96e9b1de7fe375d139d00875786b4be40e212b5c36`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-170804_tsception_subject-dependent_valence_s46_baseline_formal_931f6d09)

</details>
