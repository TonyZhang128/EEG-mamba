# LSTM 被试内 Valence

EXP-001 · DEAP 基准协议 v2.0（BP-001） · Raw EEG · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

## 有效训练配置

| 设置 | 实际取值 |
| --- | --- |
| 输入 | `(B, 32, 128) float32` |
| 参数量 | 198,818 |
| 模型参数 | `{"conv_kernel": 16, "conv_stride": 8, "d_model": 96, "dropout": 0.3, "hidden_size": 96, "num_layers": 2}` |
| 设备与 CPU 线程 | `cuda`，4 线程 |
| 优化器与训练预算 | AdamW，30 epoch，batch 64 |
| 学习率与 weight decay | 0.001 / 0.0001 |
| 梯度裁剪与显式参数范数惩罚 | 1 / 0 |
| 早停耐心、调度耐心、训练噪声 | 0 / 0 / 0 |

划分先于窗口生成。训练集拟合标准化参数，验证和测试复用该参数。测试每个试次的 60 个窗口由所选 checkpoint 推理，随后聚合为一个试次预测。 [DEAP 基准协议 v2.0](../../../../01_benchmark/03_1_emotion.md)

## 五个种子的测试结果

五种子的试次级 Macro-F1 为 **0.4868 ± 0.0220**，Accuracy 为 **0.5727 ± 0.0240**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.4838 | 0.5938 | 0.5326 | 0.5768 | 69.28 |
| [43](#seed-43) | 32 | 0.4596 | 0.5469 | 0.5143 | 0.5121 | 76.65 |
| [44](#seed-44) | 32 | 0.4748 | 0.5469 | 0.5185 | 0.5301 | 78.37 |
| [45](#seed-45) | 32 | 0.4990 | 0.5820 | 0.5318 | 0.5585 | 77.19 |
| [46](#seed-46) | 32 | 0.5168 | 0.5938 | 0.5531 | 0.5297 | 74.60 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4838 ± 0.1743 | 0.5938 ± 0.1420 | 0.4731 ± 0.2148 | 0.5326 ± 0.1470 | 0.5326 ± 0.1470 | 0.5768 ± 0.2209 |
| 池化全部试次 | 0.5802 | 0.5938 | 0.5875 | 0.5820 | 0.5820 | 0.6006 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6212 → 0.0102**，验证 Loss 为 **0.8195 → 3.1979**。训练 Accuracy 为 0.6471 → 0.9969，验证 Accuracy 为 0.5480 → 0.5489。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–28，中位数为 7。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6425。用所选 checkpoint 测得的窗口 Loss 为 1.8679，窗口 Accuracy 为 0.5598。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/confusion_normalized.png) |

真实 Low 中有 53/116 个试次判对（45.7%），真实 High 中有 99/140 个试次判对（70.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 15:54:42,005 至 2026-11-28 15:55:55,182（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 69.28 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `5de505f35474384010a37739ea79ea2adc6a4f26dfa1f0f2c98a4a3c847838fc`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `f873e65f8988c336bb8937544b55115f0921d753bf780adec4add248ffa907f6`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --experiment eegnet lstm --protocol subject-dependent subject-independent --task valence --seed 42 --variant baseline --output-root /home/yanghao/EEG-Mamba/runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-155442_lstm_subject-dependent_valence_s42_baseline_formal_4052da38)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4596 ± 0.1673 | 0.5469 ± 0.1642 | 0.4707 ± 0.2128 | 0.5143 ± 0.1514 | 0.5143 ± 0.1514 | 0.5121 ± 0.2173 |
| 池化全部试次 | 0.5377 | 0.5469 | 0.5383 | 0.5378 | 0.5378 | 0.5326 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6402 → 0.0107**，验证 Loss 为 **0.7270 → 3.0993**。训练 Accuracy 为 0.6215 → 0.9967，验证 Accuracy 为 0.5665 → 0.5554。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 6。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6911。用所选 checkpoint 测得的窗口 Loss 为 1.9538，窗口 Accuracy 为 0.5337。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/confusion_normalized.png) |

真实 Low 中有 52/113 个试次判对（46.0%），真实 High 中有 88/143 个试次判对（61.5%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:39:49,691 至 2026-11-28 16:41:11,112（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 76.65 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2b2589f5a44e51476d2fd39dbb6109538daadf10005130786c5b34d4ba2cf503`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `d278c30c93e559ad57b850b37f5fb2b3ee13183fd1f3c6c42b9f4aee5193b073`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-163949_lstm_subject-dependent_valence_s43_baseline_formal_fba9e12f)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4748 ± 0.1588 | 0.5469 ± 0.1411 | 0.4986 ± 0.2101 | 0.5185 ± 0.1549 | 0.5185 ± 0.1549 | 0.5301 ± 0.2094 |
| 池化全部试次 | 0.5387 | 0.5469 | 0.5387 | 0.5387 | 0.5387 | 0.5573 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6287 → 0.0116**，验证 Loss 为 **0.7769 → 3.0684**。训练 Accuracy 为 0.6438 → 0.9964，验证 Accuracy 为 0.5376 → 0.5460。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 8.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.7158。用所选 checkpoint 测得的窗口 Loss 为 2.1447，窗口 Accuracy 为 0.5368。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/confusion_normalized.png) |

真实 Low 中有 53/111 个试次判对（47.7%），真实 High 中有 87/145 个试次判对（60.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:48:47,315 至 2026-11-28 16:50:10,729（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 78.37 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2e0add71aa764ebfca56b5bd8c14c4eef1518d9c7d84dc69d241af051412d9ec`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `718c1493a571fdd248c51969704b29d46ece6073b399eacf42d0b51b9417368a`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-164847_lstm_subject-dependent_valence_s44_baseline_formal_69de2be0)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4990 ± 0.1482 | 0.5820 ± 0.1370 | 0.5208 ± 0.2007 | 0.5318 ± 0.1327 | 0.5318 ± 0.1327 | 0.5585 ± 0.2202 |
| 池化全部试次 | 0.5602 | 0.5820 | 0.5691 | 0.5630 | 0.5630 | 0.5853 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6215 → 0.0108**，验证 Loss 为 **0.8148 → 3.1837**。训练 Accuracy 为 0.6536 → 0.9967，验证 Accuracy 为 0.5556 → 0.5512。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–27，中位数为 9.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6811。用所选 checkpoint 测得的窗口 Loss 为 2.0504，窗口 Accuracy 为 0.5566。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/confusion_normalized.png) |

真实 Low 中有 46/112 个试次判对（41.1%），真实 High 中有 103/144 个试次判对（71.5%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:57:46,136 至 2026-11-28 16:59:08,872（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 77.19 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `7bab2b28992a7a8f14e62e8c70c2012f3d882ac8ef5df8b78ecb08ae4d3ca1a4`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `def7d4659e41ddca5b8d33786c0780670cfac3c7b3e6dedae0911e72be823d62`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-165746_lstm_subject-dependent_valence_s45_baseline_formal_3a160987)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5168 ± 0.1792 | 0.5938 ± 0.1588 | 0.5164 ± 0.2186 | 0.5531 ± 0.1579 | 0.5531 ± 0.1579 | 0.5297 ± 0.2379 |
| 池化全部试次 | 0.5865 | 0.5938 | 0.5903 | 0.5873 | 0.5873 | 0.5874 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6228 → 0.0103**，验证 Loss 为 **0.7937 → 3.0790**。训练 Accuracy 为 0.6462 → 0.9964，验证 Accuracy 为 0.5447 → 0.5558。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–26，中位数为 4.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6618。用所选 checkpoint 测得的窗口 Loss 为 1.7059，窗口 Accuracy 为 0.5414。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/confusion_normalized.png) |

真实 Low 中有 59/119 个试次判对（49.6%），真实 High 中有 93/137 个试次判对（67.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:06:45,638 至 2026-11-28 17:08:04,434（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 74.60 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `ae3e1c26877c8bbd95b626941fd365da6c7e15c4532cc225ee43736d11798591`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c2aec16eb72a5a1b7be591350f9a579ff91cd69dc3b1c23e18e2af2f8f56eb13`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-170645_lstm_subject-dependent_valence_s46_baseline_formal_62590786)

</details>
