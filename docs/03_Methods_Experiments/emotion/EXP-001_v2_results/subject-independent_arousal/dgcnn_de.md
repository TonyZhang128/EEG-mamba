# DGCNN + DE 跨被试 Arousal

EXP-001 · DEAP 基准协议 v2.0（BP-001） · DE · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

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

五种子的试次级 Macro-F1 为 **0.3645 ± 0.0383**，Accuracy 为 **0.5333 ± 0.0637**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.4023 | 0.5458 | 0.5148 | 0.4988 | 89.96 |
| [43](#seed-43) | 6 | 0.4014 | 0.6208 | 0.4953 | 0.5815 | 92.26 |
| [44](#seed-44) | 6 | 0.3392 | 0.4917 | 0.4823 | 0.5582 | 101.23 |
| [45](#seed-45) | 6 | 0.3649 | 0.5542 | 0.4811 | 0.5175 | 98.34 |
| [46](#seed-46) | 6 | 0.3150 | 0.4542 | 0.5021 | 0.5551 | 99.14 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4023 ± 0.1181 | 0.5458 ± 0.1721 | 0.4002 ± 0.1667 | 0.5148 ± 0.0311 | 0.5148 ± 0.0311 | 0.4988 ± 0.0924 |
| 池化全部试次 | 0.4278 | 0.5458 | 0.5477 | 0.5147 | 0.5147 | 0.5105 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6861 → 0.6270**，验证 Loss 为 **0.6885 → 0.7103**。训练 Accuracy 为 0.6209 → 0.6505，验证 Accuracy 为 0.5397 → 0.6061。

验证集选中第 11 个 epoch。该轮的验证试次 Macro-F1 为 0.4667。用所选 checkpoint 测得的窗口 Loss 为 0.7967，窗口 Accuracy 为 0.5276。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/confusion_normalized.png) |

真实 Low 中有 11/111 个试次判对（9.9%），真实 High 中有 120/129 个试次判对（93.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:55:37,230 至 2026-11-28 18:57:12,085（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 89.96 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `fdf67196d2b90bf313a52ac314dc0d2fcfa724c754f61a83221291ca7355149c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `1eb61b773e5acfb3455ddaa1c1cbd5800c88ff32b7f771d9b92281e57ce3bff2`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-185537_dgcnn_de_subject-independent_arousal_s42_baseline_formal_082247d9)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4014 ± 0.0728 | 0.6208 ± 0.1669 | 0.3494 ± 0.1061 | 0.4953 ± 0.0074 | 0.4953 ± 0.0074 | 0.5815 ± 0.1010 |
| 池化全部试次 | 0.5504 | 0.6208 | 0.5752 | 0.5567 | 0.5567 | 0.5723 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6932 → 0.6154**，验证 Loss 为 **0.7432 → 0.8824**。训练 Accuracy 为 0.6197 → 0.6664，验证 Accuracy 为 0.5365 → 0.5453。

验证集选中第 4 个 epoch。该轮的验证试次 Macro-F1 为 0.5139。用所选 checkpoint 测得的窗口 Loss 为 0.6597，窗口 Accuracy 为 0.6150。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/confusion_normalized.png) |

真实 Low 中有 27/90 个试次判对（30.0%），真实 High 中有 122/150 个试次判对（81.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:04:07,215 至 2026-11-28 19:05:44,748（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 92.26 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `72a03ee4349c6f5594f5aaf33de336346b44ff1be1606c35fe0c8e071559a597`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `705b5ca16ad98d266dd6c1b45c55cfc3022e4ab093c5d758bf99ef641e28bc99`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-190407_dgcnn_de_subject-independent_arousal_s43_baseline_formal_989bfd0c)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3392 ± 0.0537 | 0.4917 ± 0.1411 | 0.3736 ± 0.1906 | 0.4823 ± 0.0471 | 0.4823 ± 0.0471 | 0.5582 ± 0.1538 |
| 池化全部试次 | 0.3685 | 0.4917 | 0.3601 | 0.4300 | 0.4300 | 0.4824 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6695 → 0.6018**，验证 Loss 为 **0.8321 → 0.9168**。训练 Accuracy 为 0.6447 → 0.6789，验证 Accuracy 为 0.4535 → 0.4380。

验证集选中第 29 个 epoch。该轮的验证试次 Macro-F1 为 0.3611。用所选 checkpoint 测得的窗口 Loss 为 0.7714，窗口 Accuracy 为 0.5138。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/confusion_normalized.png) |

真实 Low 中有 6/100 个试次判对（6.0%），真实 High 中有 112/140 个试次判对（80.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:13:25,484 至 2026-11-28 19:15:07,404（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 101.23 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f783a321ba4b90f4da9f51bec784dee0544d87e0f98fdc29ef34b2c0db685742`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `842fb65d763f0a6b595e8dcdd473a751d2e4259ff6ce282d50242411259d7f95`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-191325_dgcnn_de_subject-independent_arousal_s44_baseline_formal_f0e98567)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3649 ± 0.0351 | 0.5542 ± 0.0967 | 0.3024 ± 0.0530 | 0.4811 ± 0.0373 | 0.4811 ± 0.0373 | 0.5175 ± 0.1278 |
| 池化全部试次 | 0.4936 | 0.5542 | 0.5342 | 0.5228 | 0.5228 | 0.5755 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6664 → 0.6009**，验证 Loss 为 **0.6898 → 0.6783**。训练 Accuracy 为 0.6441 → 0.6822，验证 Accuracy 为 0.5906 → 0.5706。

验证集选中第 28 个 epoch。该轮的验证试次 Macro-F1 为 0.5392。用所选 checkpoint 测得的窗口 Loss 为 0.7192，窗口 Accuracy 为 0.5611。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/confusion_normalized.png) |

真实 Low 中有 25/107 个试次判对（23.4%），真实 High 中有 108/133 个试次判对（81.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:22:39,423 至 2026-11-28 19:24:18,344（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 98.34 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c890e7bcca40b0a9ca76abefd53184ef193c29b8176a715b1118d998f9e62c2b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `848b002651644867251921aea199f5c2d3bd0443febd5ea400e036e75f102a48`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-192239_dgcnn_de_subject-independent_arousal_s45_baseline_formal_d66d08e1)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3150 ± 0.0723 | 0.4542 ± 0.1418 | 0.3503 ± 0.1529 | 0.5021 ± 0.0065 | 0.5021 ± 0.0065 | 0.5551 ± 0.0577 |
| 池化全部试次 | 0.3577 | 0.4542 | 0.3513 | 0.4146 | 0.4146 | 0.4133 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6810 → 0.6040**，验证 Loss 为 **0.6997 → 0.7016**。训练 Accuracy 为 0.6395 → 0.6729，验证 Accuracy 为 0.5070 → 0.5866。

验证集选中第 8 个 epoch。该轮的验证试次 Macro-F1 为 0.5471。用所选 checkpoint 测得的窗口 Loss 为 0.8100，窗口 Accuracy 为 0.4698。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/confusion_normalized.png) |

真实 Low 中有 8/106 个试次判对（7.5%），真实 High 中有 101/134 个试次判对（75.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:32:06,448 至 2026-11-28 19:33:46,074（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 99.14 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f2deb753fd714c1970ac66ecf633883fd4194edf5734a27ce78e20d5b3d39fdf`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `362a75e88eaf87942eb2ef6bc61aadf16e287dd846f0c4ad6fefed3d21d71060`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-193206_dgcnn_de_subject-independent_arousal_s46_baseline_formal_7f9f2683)

</details>
