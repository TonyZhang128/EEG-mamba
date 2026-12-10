# TSception 跨被试 Arousal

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

五种子的试次级 Macro-F1 为 **0.4255 ± 0.0189**，Accuracy 为 **0.5383 ± 0.0399**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.4255 | 0.4875 | 0.4889 | 0.5210 | 90.01 |
| [43](#seed-43) | 6 | 0.4268 | 0.5458 | 0.5515 | 0.6156 | 90.94 |
| [44](#seed-44) | 6 | 0.4540 | 0.5833 | 0.5123 | 0.5025 | 100.39 |
| [45](#seed-45) | 6 | 0.4195 | 0.5083 | 0.4945 | 0.4644 | 106.58 |
| [46](#seed-46) | 6 | 0.4014 | 0.5667 | 0.5074 | 0.5299 | 103.26 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4255 ± 0.1078 | 0.4875 ± 0.1022 | 0.4533 ± 0.1667 | 0.4889 ± 0.0970 | 0.4889 ± 0.0970 | 0.5210 ± 0.1284 |
| 池化全部试次 | 0.4835 | 0.4875 | 0.4836 | 0.4837 | 0.4837 | 0.4755 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6402 → 0.2304**，验证 Loss 为 **0.7015 → 1.7216**。训练 Accuracy 为 0.6289 → 0.9052，验证 Accuracy 为 0.5194 → 0.5650。

验证集选中第 26 个 epoch。该轮的验证试次 Macro-F1 为 0.6114。用所选 checkpoint 测得的窗口 Loss 为 1.5834，窗口 Accuracy 为 0.4910。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/confusion_normalized.png) |

真实 Low 中有 48/111 个试次判对（43.2%），真实 High 中有 69/129 个试次判对（53.5%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:52:43,770 至 2026-11-28 18:54:18,497（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 90.01 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `fdf67196d2b90bf313a52ac314dc0d2fcfa724c754f61a83221291ca7355149c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c705d2072eea2eeb9171b263684e033dcd9862e425fe2307e39f61ea95e580a7`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-185243_tsception_subject-independent_arousal_s42_baseline_formal_79f0dd54)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4268 ± 0.1304 | 0.5458 ± 0.1623 | 0.5192 ± 0.2329 | 0.5515 ± 0.0566 | 0.5515 ± 0.0566 | 0.6156 ± 0.0948 |
| 池化全部试次 | 0.5441 | 0.5458 | 0.6079 | 0.5989 | 0.5989 | 0.5843 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6404 → 0.2157**，验证 Loss 为 **0.9694 → 2.4278**。训练 Accuracy 为 0.6298 → 0.9115，验证 Accuracy 为 0.5749 → 0.5575。

验证集选中第 30 个 epoch。该轮的验证试次 Macro-F1 为 0.5610。用所选 checkpoint 测得的窗口 Loss 为 2.3270，窗口 Accuracy 为 0.5049。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/confusion_normalized.png) |

真实 Low 中有 73/90 个试次判对（81.1%），真实 High 中有 58/150 个试次判对（38.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:01:14,394 至 2026-11-28 19:02:50,162（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 90.94 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `72a03ee4349c6f5594f5aaf33de336346b44ff1be1606c35fe0c8e071559a597`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `0aeea322f0d373145b6e8ee426b25410752c3d6dc8cd2023646587e6253a2784`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-190114_tsception_subject-independent_arousal_s43_baseline_formal_a0835e61)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4540 ± 0.0942 | 0.5833 ± 0.1232 | 0.4473 ± 0.1388 | 0.5123 ± 0.0464 | 0.5123 ± 0.0464 | 0.5025 ± 0.0691 |
| 池化全部试次 | 0.5116 | 0.5833 | 0.5521 | 0.5343 | 0.5343 | 0.5454 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6217 → 0.2291**，验证 Loss 为 **0.9707 → 1.8225**。训练 Accuracy 为 0.6555 → 0.9060，验证 Accuracy 为 0.4510 → 0.4966。

验证集选中第 20 个 epoch。该轮的验证试次 Macro-F1 为 0.5116。用所选 checkpoint 测得的窗口 Loss 为 1.8082，窗口 Accuracy 为 0.5679。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/confusion_normalized.png) |

真实 Low 中有 24/100 个试次判对（24.0%），真实 High 中有 116/140 个试次判对（82.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:10:23,794 至 2026-11-28 19:12:04,612（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 100.39 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f783a321ba4b90f4da9f51bec784dee0544d87e0f98fdc29ef34b2c0db685742`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `408cf22dd2b6b91778666ca887eea676cc834710ba6619341aaf77050ec3aca1`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-191023_tsception_subject-independent_arousal_s44_baseline_formal_dafc279a)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4195 ± 0.1064 | 0.5083 ± 0.1033 | 0.4034 ± 0.1304 | 0.4945 ± 0.0605 | 0.4945 ± 0.0605 | 0.4644 ± 0.0862 |
| 池化全部试次 | 0.5078 | 0.5083 | 0.5106 | 0.5107 | 0.5107 | 0.5089 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6169 → 0.2241**，验证 Loss 为 **0.7230 → 1.6912**。训练 Accuracy 为 0.6603 → 0.9074，验证 Accuracy 为 0.5357 → 0.5410。

验证集选中第 15 个 epoch。该轮的验证试次 Macro-F1 为 0.5609。用所选 checkpoint 测得的窗口 Loss 为 1.2788，窗口 Accuracy 为 0.5118。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/confusion_normalized.png) |

真实 Low 中有 57/107 个试次判对（53.3%），真实 High 中有 65/133 个试次判对（48.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:19:28,083 至 2026-11-28 19:21:15,109（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 106.58 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c890e7bcca40b0a9ca76abefd53184ef193c29b8176a715b1118d998f9e62c2b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `1c1014e7e5c2f8fc2d0430ba158bcd7d7180a987e35f2046448a89a90445c45f`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-191928_tsception_subject-independent_arousal_s45_baseline_formal_494899f6)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4014 ± 0.1103 | 0.5667 ± 0.1429 | 0.3536 ± 0.1449 | 0.5074 ± 0.0484 | 0.5074 ± 0.0484 | 0.5299 ± 0.1357 |
| 池化全部试次 | 0.4617 | 0.5667 | 0.5532 | 0.5222 | 0.5222 | 0.4896 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6253 → 0.2277**，验证 Loss 为 **0.7000 → 2.4109**。训练 Accuracy 为 0.6520 → 0.9056，验证 Accuracy 为 0.6040 → 0.5573。

验证集选中第 2 个 epoch。该轮的验证试次 Macro-F1 为 0.5726。用所选 checkpoint 测得的窗口 Loss 为 0.8925，窗口 Accuracy 为 0.5435。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/confusion_normalized.png) |

真实 Low 中有 15/106 个试次判对（14.2%），真实 High 中有 121/134 个试次判对（90.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:28:56,967 至 2026-11-28 19:30:40,686（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 103.26 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f2deb753fd714c1970ac66ecf633883fd4194edf5734a27ce78e20d5b3d39fdf`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `ad849f80a4cd4d851983d67cbb266cc18175321ea46221a3b8e48692e06e1c1f`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-192856_tsception_subject-independent_arousal_s46_baseline_formal_dad535b5)

</details>
