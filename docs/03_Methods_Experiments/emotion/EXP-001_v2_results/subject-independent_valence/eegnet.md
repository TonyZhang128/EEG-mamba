# EEGNet 跨被试 Valence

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

五种子的试次级 Macro-F1 为 **0.4112 ± 0.0423**，Accuracy 为 **0.4917 ± 0.0520**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.3921 | 0.4167 | 0.4730 | 0.4581 | 118.81 |
| [43](#seed-43) | 6 | 0.4357 | 0.5333 | 0.4938 | 0.5598 | 118.45 |
| [44](#seed-44) | 6 | 0.4373 | 0.5167 | 0.4852 | 0.5059 | 119.44 |
| [45](#seed-45) | 6 | 0.4455 | 0.5333 | 0.5181 | 0.4602 | 120.26 |
| [46](#seed-46) | 6 | 0.3453 | 0.4583 | 0.4901 | 0.4773 | 125.38 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3921 ± 0.1049 | 0.4167 ± 0.1281 | 0.4742 ± 0.1145 | 0.4730 ± 0.1024 | 0.4730 ± 0.1024 | 0.4581 ± 0.1243 |
| 池化全部试次 | 0.4126 | 0.4167 | 0.4219 | 0.4182 | 0.4182 | 0.4071 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6709 → 0.5349**，验证 Loss 为 **0.6953 → 0.9501**。训练 Accuracy 为 0.5834 → 0.7306，验证 Accuracy 为 0.5493 → 0.4974。

验证集选中第 12 个 epoch。该轮的验证试次 Macro-F1 为 0.5099。用所选 checkpoint 测得的窗口 Loss 为 0.9499，窗口 Accuracy 为 0.4560。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/confusion_normalized.png) |

真实 Low 中有 40/94 个试次判对（42.6%），真实 High 中有 60/146 个试次判对（41.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 15:52:37,294 至 2026-11-28 15:54:42,004（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 118.81 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `2c81782b66b4cb024d9ad1441119c15491b6a13cc74994142b38fbb984c5d5d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `0208ba1e584e6372a4ef4b59009588f7097c2f7262241c86350c7fb5db574700`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --experiment eegnet lstm --protocol subject-dependent subject-independent --task valence --seed 42 --variant baseline --output-root /home/yanghao/EEG-Mamba/runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s04, s05, s08, s09, s14, s15, s18, s19, s21, s22, s24, s25, s28, s29, s30, s31, s32 | 20 | 800 |
| 验证集 | s07, s10, s13, s17, s20, s23 | 6 | 240 |
| 测试集 | s06, s11, s12, s16, s26, s27 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-155237_eegnet_subject-independent_valence_s42_baseline_formal_80235ce2)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4357 ± 0.0959 | 0.5333 ± 0.1411 | 0.4280 ± 0.1360 | 0.4938 ± 0.0636 | 0.4938 ± 0.0636 | 0.5598 ± 0.1114 |
| 池化全部试次 | 0.5139 | 0.5333 | 0.5175 | 0.5164 | 0.5164 | 0.5316 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6678 → 0.5232**，验证 Loss 为 **0.7136 → 1.3956**。训练 Accuracy 为 0.5875 → 0.7396，验证 Accuracy 为 0.5222 → 0.4838。

验证集选中第 3 个 epoch。该轮的验证试次 Macro-F1 为 0.4894。用所选 checkpoint 测得的窗口 Loss 为 0.7568，窗口 Accuracy 为 0.5379。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/confusion_normalized.png) |

真实 Low 中有 40/105 个试次判对（38.1%），真实 High 中有 88/135 个试次判对（65.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:59:26,480 至 2026-11-28 18:01:34,489（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 118.45 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `b17d0dbca2a683b6462145731f030348472edbbcdff882281c18675a69e95f0b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6afb7bee07c62efdabc8830ccd6cdbe4428196ddd256e1e471bc93e9e4ae0088`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task valence --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s03, s04, s05, s09, s10, s12, s14, s15, s16, s17, s18, s20, s22, s23, s25, s26, s27, s30, s31 | 20 | 800 |
| 验证集 | s02, s07, s11, s19, s21, s32 | 6 | 240 |
| 测试集 | s06, s08, s13, s24, s28, s29 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-175926_eegnet_subject-independent_valence_s43_baseline_formal_30cd00af)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4373 ± 0.0720 | 0.5167 ± 0.0492 | 0.4658 ± 0.0909 | 0.4852 ± 0.0600 | 0.4852 ± 0.0600 | 0.5059 ± 0.0813 |
| 池化全部试次 | 0.4455 | 0.5167 | 0.4741 | 0.4835 | 0.4835 | 0.5128 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6642 → 0.5279**，验证 Loss 为 **0.7394 → 1.2198**。训练 Accuracy 为 0.5980 → 0.7361，验证 Accuracy 为 0.5251 → 0.4858。

验证集选中第 6 个 epoch。该轮的验证试次 Macro-F1 为 0.5288。用所选 checkpoint 测得的窗口 Loss 为 0.8393，窗口 Accuracy 为 0.5225。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/confusion_normalized.png) |

真实 Low 中有 19/107 个试次判对（17.8%），真实 High 中有 105/133 个试次判对（78.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:08:13,031 至 2026-11-28 18:10:21,834（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 119.44 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `573a291b8c48f4e69adcaae2b6638da2099133b196a6bbafeb519269a002a7d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `3767779f0ed2de9e00a3c94ce7c0f4ae114530d328b4bdbe95178da415d8e7d8`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task valence --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s04, s06, s08, s09, s10, s12, s13, s17, s18, s19, s20, s22, s23, s24, s25, s26, s27, s28, s32 | 20 | 800 |
| 验证集 | s03, s05, s07, s11, s16, s29 | 6 | 240 |
| 测试集 | s02, s14, s15, s21, s30, s31 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-180813_eegnet_subject-independent_valence_s44_baseline_formal_11471eb2)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4455 ± 0.0716 | 0.5333 ± 0.1262 | 0.5160 ± 0.0819 | 0.5181 ± 0.0353 | 0.5181 ± 0.0353 | 0.4602 ± 0.0510 |
| 池化全部试次 | 0.5065 | 0.5333 | 0.5099 | 0.5092 | 0.5092 | 0.4539 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6667 → 0.5262**，验证 Loss 为 **0.7156 → 1.2815**。训练 Accuracy 为 0.5889 → 0.7390，验证 Accuracy 为 0.5483 → 0.4762。

验证集选中第 11 个 epoch。该轮的验证试次 Macro-F1 为 0.5250。用所选 checkpoint 测得的窗口 Loss 为 1.9232，窗口 Accuracy 为 0.5253。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/confusion_normalized.png) |

真实 Low 中有 36/101 个试次判对（35.6%），真实 High 中有 92/139 个试次判对（66.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:31:14,062 至 2026-11-28 18:33:21,411（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 120.26 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `8d8cb826f17bdb4992bd5e545ec9a3546b7f25c6f3114acccb591406e1c9429c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `a028ae6fc1dc070bc1bb71c1699e03cdb6fdafea65c67739993898c3d8d22e91`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task valence --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s04, s05, s09, s10, s11, s13, s14, s16, s18, s20, s21, s23, s24, s25, s27, s28, s30 | 20 | 800 |
| 验证集 | s07, s12, s15, s17, s19, s31 | 6 | 240 |
| 测试集 | s06, s08, s22, s26, s29, s32 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-183114_eegnet_subject-independent_valence_s45_baseline_formal_007b87b4)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3453 ± 0.0483 | 0.4583 ± 0.0516 | 0.3547 ± 0.1633 | 0.4901 ± 0.0427 | 0.4901 ± 0.0427 | 0.4773 ± 0.1443 |
| 池化全部试次 | 0.3499 | 0.4583 | 0.4311 | 0.4838 | 0.4838 | 0.4829 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6697 → 0.5383**，验证 Loss 为 **0.7542 → 1.1825**。训练 Accuracy 为 0.5837 → 0.7325，验证 Accuracy 为 0.6034 → 0.4584。

验证集选中第 3 个 epoch。该轮的验证试次 Macro-F1 为 0.5414。用所选 checkpoint 测得的窗口 Loss 为 1.5054，窗口 Accuracy 为 0.4650。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/confusion_normalized.png) |

真实 Low 中有 6/127 个试次判对（4.7%），真实 High 中有 104/113 个试次判对（92.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:40:19,386 至 2026-11-28 18:42:33,841（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 125.38 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c8d669ad9a66409aabc148fdb96b52f0e9ae8d52a1bb06c1a8c9ce62a9d7c1d5`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `1b4d3d29f049ec65bfd9135b166a197d41f5ebcaefcd9aa91ce3861b4c0bad26`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task valence --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s05, s08, s09, s11, s13, s17, s18, s19, s20, s21, s23, s24, s26, s28, s29, s30, s32 | 20 | 800 |
| 验证集 | s06, s07, s14, s15, s25, s27 | 6 | 240 |
| 测试集 | s04, s10, s12, s16, s22, s31 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-184019_eegnet_subject-independent_valence_s46_baseline_formal_45a5a133)

</details>
