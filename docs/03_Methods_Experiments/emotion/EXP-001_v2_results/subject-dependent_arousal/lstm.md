# LSTM 被试内 Arousal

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

五种子的试次级 Macro-F1 为 **0.4506 ± 0.0233**，Accuracy 为 **0.6062 ± 0.0160**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.4578 | 0.6250 | 0.5138 | 0.4999 | 76.77 |
| [43](#seed-43) | 32 | 0.4707 | 0.6133 | 0.5120 | 0.4578 | 75.61 |
| [44](#seed-44) | 32 | 0.4376 | 0.6016 | 0.4867 | 0.4899 | 77.66 |
| [45](#seed-45) | 32 | 0.4704 | 0.6094 | 0.5245 | 0.5319 | 77.53 |
| [46](#seed-46) | 32 | 0.4166 | 0.5820 | 0.4689 | 0.4572 | 76.95 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4578 ± 0.1130 | 0.6250 ± 0.1455 | 0.4565 ± 0.1766 | 0.5138 ± 0.1021 | 0.5138 ± 0.1021 | 0.4999 ± 0.2495 |
| 池化全部试次 | 0.6000 | 0.6250 | 0.6163 | 0.6024 | 0.6024 | 0.6427 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.5953 → 0.0102**，验证 Loss 为 **0.7590 → 3.0223**。训练 Accuracy 为 0.6849 → 0.9968，验证 Accuracy 为 0.6137 → 0.5784。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–21，中位数为 4.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6096。用所选 checkpoint 测得的窗口 Loss 为 1.5385，窗口 Accuracy 为 0.6105。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/confusion_normalized.png) |

真实 Low 中有 48/111 个试次判对（43.2%），真实 High 中有 112/145 个试次判对（77.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:15:49,437 至 2026-11-28 17:17:07,577（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 76.77 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `c9d00b08c2b9d151dfe01b97632c566eeeb3abd457823a14714cb5edc26328c0`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c61463a6e31d20edcdc397077abb8c6d05a128652dbdd0af27472da4b6d60e92`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-171549_lstm_subject-dependent_arousal_s42_baseline_formal_9c7f6d70)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4707 ± 0.1487 | 0.6133 ± 0.1861 | 0.4701 ± 0.1911 | 0.5120 ± 0.1330 | 0.5120 ± 0.1330 | 0.4578 ± 0.2497 |
| 池化全部试次 | 0.6010 | 0.6133 | 0.6037 | 0.6005 | 0.6005 | 0.6211 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6145 → 0.0089**，验证 Loss 为 **0.7265 → 3.1740**。训练 Accuracy 为 0.6483 → 0.9970，验证 Accuracy 为 0.6066 → 0.5783。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–28，中位数为 3。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5975。用所选 checkpoint 测得的窗口 Loss 为 1.5983，窗口 Accuracy 为 0.6005。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/confusion_normalized.png) |

真实 Low 中有 56/111 个试次判对（50.5%），真实 High 中有 101/145 个试次判对（69.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:25:08,813 至 2026-11-28 17:26:25,042（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 75.61 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `6c14ac2ae90ac7a37632ac347dac8f61013dd54890e05de16f7187b341e9d53a`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `4db20459097f8a5426df27546e922b1a73d8a16f46cc582019c851901e6628a1`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-172508_lstm_subject-dependent_arousal_s43_baseline_formal_99560a86)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4376 ± 0.1164 | 0.6016 ± 0.1693 | 0.4254 ± 0.1631 | 0.4867 ± 0.1065 | 0.4867 ± 0.1065 | 0.4899 ± 0.2534 |
| 池化全部试次 | 0.5800 | 0.6016 | 0.5895 | 0.5817 | 0.5817 | 0.6248 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.5989 → 0.0080**，验证 Loss 为 **0.7599 → 3.0950**。训练 Accuracy 为 0.6860 → 0.9975，验证 Accuracy 为 0.6094 → 0.5736。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 2。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5839。用所选 checkpoint 测得的窗口 Loss 为 1.4467，窗口 Accuracy 为 0.6014。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/confusion_normalized.png) |

真实 Low 中有 48/111 个试次判对（43.2%），真实 High 中有 106/145 个试次判对（73.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:34:00,670 至 2026-11-28 17:35:22,604（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 77.66 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `715300d7b874d39392d0dcc038f2676ab801a404ae4d0202d8202d6eb47c39f9`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `a5a114c2b3bdb1e34f65ceb561c5f4e723430c2dfa2d80f1741fd794b726089a`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-173400_lstm_subject-dependent_arousal_s44_baseline_formal_8010802a)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4704 ± 0.1532 | 0.6094 ± 0.1547 | 0.4627 ± 0.1954 | 0.5245 ± 0.1288 | 0.5245 ± 0.1288 | 0.5319 ± 0.2107 |
| 池化全部试次 | 0.5986 | 0.6094 | 0.5997 | 0.5981 | 0.5981 | 0.6408 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.5874 → 0.0084**，验证 Loss 为 **0.7900 → 2.8660**。训练 Accuracy 为 0.6984 → 0.9975，验证 Accuracy 为 0.6168 → 0.5898。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 4。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6156。用所选 checkpoint 测得的窗口 Loss 为 1.5501，窗口 Accuracy 为 0.5974。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/confusion_normalized.png) |

真实 Low 中有 57/110 个试次判对（51.8%），真实 High 中有 99/146 个试次判对（67.8%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:43:09,548 至 2026-11-28 17:44:32,729（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 77.53 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `027685a98dcd2ad2e35826ba4520cc08c12a25cffa30037c6b05644fc3dd9ee7`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `812bd32700df422fd49177cdbb194519aabf679a25baa3dd60bc3b1d6cf89b6e`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-174309_lstm_subject-dependent_arousal_s45_baseline_formal_1e10e959)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4166 ± 0.1273 | 0.5820 ± 0.1813 | 0.4026 ± 0.1755 | 0.4689 ± 0.1214 | 0.4689 ± 0.1214 | 0.4572 ± 0.2395 |
| 池化全部试次 | 0.5648 | 0.5820 | 0.5693 | 0.5655 | 0.5655 | 0.6145 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6000 → 0.0103**，验证 Loss 为 **0.7095 → 2.9108**。训练 Accuracy 为 0.6755 → 0.9965，验证 Accuracy 为 0.6339 → 0.5857。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–24，中位数为 3。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6549。用所选 checkpoint 测得的窗口 Loss 为 1.4319，窗口 Accuracy 为 0.5815。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/confusion_normalized.png) |

真实 Low 中有 49/111 个试次判对（44.1%），真实 High 中有 100/145 个试次判对（69.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:52:26,416 至 2026-11-28 17:53:48,021（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 76.95 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `dd986c74ba66e5f709bedffb15c1c291abe7cb6ec389081fce9fd285132e2f02`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6fb1fd4062128017675deb5ef8d34213924b393f430ca94d13e3212879681e02`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-175226_lstm_subject-dependent_arousal_s46_baseline_formal_3cdea70c)

</details>
