# DGCNN + PSD 跨被试 Arousal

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

五种子的试次级 Macro-F1 为 **0.3724 ± 0.0087**，Accuracy 为 **0.5375 ± 0.0248**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.3699 | 0.5375 | 0.5000 | 0.5021 | 74.79 |
| [43](#seed-43) | 6 | 0.3620 | 0.5208 | 0.5100 | 0.5942 | 73.35 |
| [44](#seed-44) | 6 | 0.3834 | 0.5792 | 0.5005 | 0.5202 | 80.45 |
| [45](#seed-45) | 6 | 0.3675 | 0.5333 | 0.4999 | 0.5104 | 83.78 |
| [46](#seed-46) | 6 | 0.3791 | 0.5167 | 0.5095 | 0.5383 | 85.32 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3699 ± 0.0929 | 0.5375 ± 0.1759 | 0.3104 ± 0.1276 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.5021 ± 0.1028 |
| 池化全部试次 | 0.4280 | 0.5375 | 0.5208 | 0.5075 | 0.5075 | 0.4730 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6939 → 0.6365**，验证 Loss 为 **0.7063 → 0.7070**。训练 Accuracy 为 0.6129 → 0.6396，验证 Accuracy 为 0.5288 → 0.5953。

验证集选中第 13 个 epoch。该轮的验证试次 Macro-F1 为 0.4945。用所选 checkpoint 测得的窗口 Loss 为 0.7667，窗口 Accuracy 为 0.5305。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/confusion_normalized.png) |

真实 Low 中有 12/111 个试次判对（10.8%），真实 High 中有 117/129 个试次判对（90.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:54:18,501 至 2026-11-28 18:55:37,229（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 74.79 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `fdf67196d2b90bf313a52ac314dc0d2fcfa724c754f61a83221291ca7355149c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `0d3a796ce0fa0056c33133550614c0a6017a64f48feb819a420929b9eb35ee50`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-185418_dgcnn_psd_subject-independent_arousal_s42_baseline_formal_1e8b8c01)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3620 ± 0.1361 | 0.5208 ± 0.2199 | 0.3073 ± 0.1641 | 0.5100 ± 0.0245 | 0.5100 ± 0.0245 | 0.5942 ± 0.0515 |
| 池化全部试次 | 0.5000 | 0.5208 | 0.5011 | 0.5011 | 0.5011 | 0.5901 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7031 → 0.6303**，验证 Loss 为 **0.7325 → 0.7736**。训练 Accuracy 为 0.6094 → 0.6479，验证 Accuracy 为 0.5500 → 0.5599。

验证集选中第 23 个 epoch。该轮的验证试次 Macro-F1 为 0.5462。用所选 checkpoint 测得的窗口 Loss 为 0.6731，窗口 Accuracy 为 0.5272。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/confusion_normalized.png) |

真实 Low 中有 38/90 个试次判对（42.2%），真实 High 中有 87/150 个试次判对（58.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:02:50,163 至 2026-11-28 19:04:07,214（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 73.35 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `72a03ee4349c6f5594f5aaf33de336346b44ff1be1606c35fe0c8e071559a597`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `3f29c0f3f3b00b769611bc705e7a6a21921f25d3d028520ffc42bdffe099e514`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-190250_dgcnn_psd_subject-independent_arousal_s43_baseline_formal_cbdef1a9)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3834 ± 0.0538 | 0.5792 ± 0.1317 | 0.4028 ± 0.1889 | 0.5005 ± 0.0141 | 0.5005 ± 0.0141 | 0.5202 ± 0.1887 |
| 池化全部试次 | 0.3926 | 0.5792 | 0.5061 | 0.5007 | 0.5007 | 0.5091 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6777 → 0.6125**，验证 Loss 为 **0.8206 → 0.9155**。训练 Accuracy 为 0.6362 → 0.6686，验证 Accuracy 为 0.4649 → 0.4615。

验证集选中第 14 个 epoch。该轮的验证试次 Macro-F1 为 0.3690。用所选 checkpoint 测得的窗口 Loss 为 0.7287，窗口 Accuracy 为 0.5717。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/confusion_normalized.png) |

真实 Low 中有 3/100 个试次判对（3.0%），真实 High 中有 136/140 个试次判对（97.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:12:04,614 至 2026-11-28 19:13:25,482（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 80.45 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f783a321ba4b90f4da9f51bec784dee0544d87e0f98fdc29ef34b2c0db685742`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c0a8b517a5250bd3c5bfefb4410539cbb78176d35e40ff4129afa48490c85cd9`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-191204_dgcnn_psd_subject-independent_arousal_s44_baseline_formal_614daeca)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3675 ± 0.0550 | 0.5333 ± 0.1057 | 0.3831 ± 0.1733 | 0.4999 ± 0.0128 | 0.4999 ± 0.0128 | 0.5104 ± 0.1111 |
| 池化全部试次 | 0.5155 | 0.5333 | 0.5199 | 0.5187 | 0.5187 | 0.5513 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6753 → 0.6141**，验证 Loss 为 **0.7022 → 0.6965**。训练 Accuracy 为 0.6376 → 0.6711，验证 Accuracy 为 0.5774 → 0.5703。

验证集选中第 27 个 epoch。该轮的验证试次 Macro-F1 为 0.4771。用所选 checkpoint 测得的窗口 Loss 为 0.7213，窗口 Accuracy 为 0.5351。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/confusion_normalized.png) |

真实 Low 中有 41/107 个试次判对（38.3%），真实 High 中有 87/133 个试次判对（65.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:21:15,111 至 2026-11-28 19:22:39,421（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 83.78 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c890e7bcca40b0a9ca76abefd53184ef193c29b8176a715b1118d998f9e62c2b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `a7b4c35d7ed707321f6c44c6da78fd94f477cf846a33271c087059968fbfeb5d`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-192115_dgcnn_psd_subject-independent_arousal_s45_baseline_formal_51b7f79c)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3791 ± 0.0833 | 0.5167 ± 0.0801 | 0.3775 ± 0.2179 | 0.5095 ± 0.0476 | 0.5095 ± 0.0476 | 0.5383 ± 0.1150 |
| 池化全部试次 | 0.3881 | 0.5167 | 0.4167 | 0.4696 | 0.4696 | 0.4321 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6879 → 0.6145**，验证 Loss 为 **0.7047 → 0.6977**。训练 Accuracy 为 0.6340 → 0.6639，验证 Accuracy 为 0.5173 → 0.5975。

验证集选中第 21 个 epoch。该轮的验证试次 Macro-F1 为 0.5220。用所选 checkpoint 测得的窗口 Loss 为 0.7933，窗口 Accuracy 为 0.5085。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/confusion_normalized.png) |

真实 Low 中有 7/106 个试次判对（6.6%），真实 High 中有 117/134 个试次判对（87.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:30:40,688 至 2026-11-28 19:32:06,446（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 85.32 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f2deb753fd714c1970ac66ecf633883fd4194edf5734a27ce78e20d5b3d39fdf`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `45e536bb5bbde515d38a5a44b8f0941edc905aede9e9ba6119a4b90edb44244e`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-193040_dgcnn_psd_subject-independent_arousal_s46_baseline_formal_6613a734)

</details>
