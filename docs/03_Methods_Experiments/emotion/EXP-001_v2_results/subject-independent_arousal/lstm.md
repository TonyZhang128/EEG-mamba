# LSTM 跨被试 Arousal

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

五种子的试次级 Macro-F1 为 **0.4294 ± 0.0235**，Accuracy 为 **0.5417 ± 0.0503**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.4072 | 0.4917 | 0.5029 | 0.4893 | 70.25 |
| [43](#seed-43) | 6 | 0.4377 | 0.6083 | 0.5066 | 0.5282 | 67.38 |
| [44](#seed-44) | 6 | 0.4544 | 0.5500 | 0.5328 | 0.5211 | 73.08 |
| [45](#seed-45) | 6 | 0.4457 | 0.5667 | 0.5011 | 0.5423 | 72.85 |
| [46](#seed-46) | 6 | 0.4019 | 0.4917 | 0.4834 | 0.4912 | 79.15 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4072 ± 0.0882 | 0.4917 ± 0.1103 | 0.4614 ± 0.1324 | 0.5029 ± 0.1220 | 0.5029 ± 0.1220 | 0.4893 ± 0.0964 |
| 池化全部试次 | 0.4913 | 0.4917 | 0.4963 | 0.4963 | 0.4963 | 0.5081 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.5615 → 0.0539**，验证 Loss 为 **0.8989 → 2.1873**。训练 Accuracy 为 0.7065 → 0.9809，验证 Accuracy 为 0.4831 → 0.5518。

验证集选中第 7 个 epoch。该轮的验证试次 Macro-F1 为 0.5344。用所选 checkpoint 测得的窗口 Loss 为 1.6704，窗口 Accuracy 为 0.4988。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/confusion_normalized.png) |

真实 Low 中有 62/111 个试次判对（55.9%），真实 High 中有 56/129 个试次判对（43.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:51:29,539 至 2026-11-28 18:52:43,768（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 70.25 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `fdf67196d2b90bf313a52ac314dc0d2fcfa724c754f61a83221291ca7355149c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `b9d34f4154eb9892f978e867cee8d29ede1f39f6e14592c8bcde0f670676513f`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-185129_lstm_subject-independent_arousal_s42_baseline_formal_c251854e)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4377 ± 0.0409 | 0.6083 ± 0.1169 | 0.5175 ± 0.1854 | 0.5066 ± 0.0299 | 0.5066 ± 0.0299 | 0.5282 ± 0.1138 |
| 池化全部试次 | 0.5947 | 0.6083 | 0.5950 | 0.6000 | 0.6000 | 0.6476 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.5633 → 0.0556**，验证 Loss 为 **0.9444 → 2.7612**。训练 Accuracy 为 0.7039 → 0.9803，验证 Accuracy 为 0.4941 → 0.5190。

验证集选中第 15 个 epoch。该轮的验证试次 Macro-F1 为 0.5222。用所选 checkpoint 测得的窗口 Loss 为 2.1152，窗口 Accuracy 为 0.5826。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/confusion_normalized.png) |

真实 Low 中有 51/90 个试次判对（56.7%），真实 High 中有 95/150 个试次判对（63.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:00:02,883 至 2026-11-28 19:01:14,392（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 67.38 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `72a03ee4349c6f5594f5aaf33de336346b44ff1be1606c35fe0c8e071559a597`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `4d92ca88b3ede3a5694d221bc2bdced7709db827800034b0e477aecfb350971a`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-190002_lstm_subject-independent_arousal_s43_baseline_formal_dd1a4d86)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4544 ± 0.0926 | 0.5500 ± 0.0949 | 0.5300 ± 0.1869 | 0.5328 ± 0.0306 | 0.5328 ± 0.0306 | 0.5211 ± 0.0545 |
| 池化全部试次 | 0.5312 | 0.5500 | 0.5323 | 0.5314 | 0.5314 | 0.5024 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.5521 → 0.0577**，验证 Loss 为 **1.0672 → 3.4063**。训练 Accuracy 为 0.7162 → 0.9784，验证 Accuracy 为 0.4706 → 0.4644。

验证集选中第 5 个 epoch。该轮的验证试次 Macro-F1 为 0.5352。用所选 checkpoint 测得的窗口 Loss 为 1.4701，窗口 Accuracy 为 0.5171。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/confusion_normalized.png) |

真实 Low 中有 42/100 个试次判对（42.0%），真实 High 中有 90/140 个试次判对（64.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:09:07,172 至 2026-11-28 19:10:23,790（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 73.08 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f783a321ba4b90f4da9f51bec784dee0544d87e0f98fdc29ef34b2c0db685742`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `356957e5c11dbf59234bf7bf12eba3edd68ac5c243e9e95275dd9a4326728c3d`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-190907_lstm_subject-independent_arousal_s44_baseline_formal_c8e82dc9)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4457 ± 0.1035 | 0.5667 ± 0.0876 | 0.4452 ± 0.1487 | 0.5011 ± 0.0641 | 0.5011 ± 0.0641 | 0.5423 ± 0.1330 |
| 池化全部试次 | 0.5357 | 0.5667 | 0.5535 | 0.5451 | 0.5451 | 0.5938 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.5477 → 0.0591**，验证 Loss 为 **1.0111 → 2.8367**。训练 Accuracy 为 0.7185 → 0.9789，验证 Accuracy 为 0.4764 → 0.4501。

验证集选中第 1 个 epoch。该轮的验证试次 Macro-F1 为 0.4666。用所选 checkpoint 测得的窗口 Loss 为 0.8853，窗口 Accuracy 为 0.5535。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/confusion_normalized.png) |

真实 Low 中有 37/107 个试次判对（34.6%），真实 High 中有 99/133 个试次判对（74.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:18:14,673 至 2026-11-28 19:19:28,080（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 72.85 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c890e7bcca40b0a9ca76abefd53184ef193c29b8176a715b1118d998f9e62c2b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `4ddaffdc2bbbe746242c58f876528f505dd542672682f31eb6ae35eb8195ad01`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-191814_lstm_subject-independent_arousal_s45_baseline_formal_d55d7226)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4019 ± 0.1235 | 0.4917 ± 0.0996 | 0.3745 ± 0.1650 | 0.4834 ± 0.0714 | 0.4834 ± 0.0714 | 0.4912 ± 0.0948 |
| 池化全部试次 | 0.4444 | 0.4917 | 0.4545 | 0.4640 | 0.4640 | 0.4438 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.5540 → 0.0556**，验证 Loss 为 **0.8839 → 2.9008**。训练 Accuracy 为 0.7155 → 0.9802，验证 Accuracy 为 0.5453 → 0.5270。

验证集选中第 1 个 epoch。该轮的验证试次 Macro-F1 为 0.5734。用所选 checkpoint 测得的窗口 Loss 为 0.9872，窗口 Accuracy 为 0.4913。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/confusion_normalized.png) |

真实 Low 中有 24/106 个试次判对（22.6%），真实 High 中有 94/134 个试次判对（70.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:27:37,212 至 2026-11-28 19:28:56,965（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 79.15 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f2deb753fd714c1970ac66ecf633883fd4194edf5734a27ce78e20d5b3d39fdf`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `5f182ca1edf8d4c4dc0efff6d1e6a4e8519e220a705e1cb21b6ac39f730f97ef`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-192737_lstm_subject-independent_arousal_s46_baseline_formal_21c6cd06)

</details>
