# ACRNN 跨被试 Arousal

EXP-001 · DEAP 基准协议 v2.0（BP-001） · Raw EEG · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

## 有效训练配置

| 设置 | 实际取值 |
| --- | --- |
| 输入 | `(B, 32, 128) float32` |
| 参数量 | 135,705 |
| 模型参数 | `{"attention_size": 15, "dropout": 0.5, "filters": 40, "hidden_size": 64, "num_layers": 2}` |
| 设备与 CPU 线程 | `cuda`，4 线程 |
| 优化器与训练预算 | AdamW，30 epoch，batch 64 |
| 学习率与 weight decay | 0.001 / 0.0001 |
| 梯度裁剪与显式参数范数惩罚 | 1 / 0 |
| 早停耐心、调度耐心、训练噪声 | 0 / 0 / 0 |

划分先于窗口生成。训练集拟合标准化参数，验证和测试复用该参数。测试每个试次的 60 个窗口由所选 checkpoint 推理，随后聚合为一个试次预测。 [DEAP 基准协议 v2.0](../../../../01_benchmark/03_1_emotion.md)

## 五个种子的测试结果

五种子的试次级 Macro-F1 为 **0.3772 ± 0.0225**，Accuracy 为 **0.5517 ± 0.0271**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.3875 | 0.5292 | 0.4938 | 0.4647 | 89.34 |
| [43](#seed-43) | 6 | 0.4097 | 0.5792 | 0.4932 | 0.5037 | 98.92 |
| [44](#seed-44) | 6 | 0.3648 | 0.5833 | 0.5000 | 0.4245 | 104.42 |
| [45](#seed-45) | 6 | 0.3507 | 0.5333 | 0.5036 | 0.5870 | 101.64 |
| [46](#seed-46) | 6 | 0.3732 | 0.5333 | 0.4811 | 0.4744 | 108.59 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3875 ± 0.0849 | 0.5292 ± 0.1577 | 0.4420 ± 0.1850 | 0.4938 ± 0.0492 | 0.4938 ± 0.0492 | 0.4647 ± 0.1132 |
| 池化全部试次 | 0.4124 | 0.5292 | 0.4956 | 0.4985 | 0.4985 | 0.4812 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6768 → 0.4582**，验证 Loss 为 **0.6804 → 0.7609**。训练 Accuracy 为 0.5714 → 0.7834，验证 Accuracy 为 0.6083 → 0.5744。

验证集选中第 27 个 epoch。该轮的验证试次 Macro-F1 为 0.4248。用所选 checkpoint 测得的窗口 Loss 为 0.8331，窗口 Accuracy 为 0.5315。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/confusion_normalized.png) |

真实 Low 中有 10/111 个试次判对（9.0%），真实 High 中有 117/129 个试次判对（90.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:55:14,634 至 2026-11-28 18:56:48,738（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 89.34 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `fdf67196d2b90bf313a52ac314dc0d2fcfa724c754f61a83221291ca7355149c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6162357c0d5c2af8656850d644468d6c0580269f3a8db251c6bdad7067d5b064`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-185514_acrnn_subject-independent_arousal_s42_baseline_formal_24bf74f0)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4097 ± 0.0698 | 0.5792 ± 0.1528 | 0.4866 ± 0.1955 | 0.4932 ± 0.0578 | 0.4932 ± 0.0578 | 0.5037 ± 0.1199 |
| 池化全部试次 | 0.4593 | 0.5792 | 0.4860 | 0.4922 | 0.4922 | 0.4781 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6850 → 0.4571**，验证 Loss 为 **0.6888 → 0.8190**。训练 Accuracy 为 0.5429 → 0.7791，验证 Accuracy 为 0.5973 → 0.5565。

验证集选中第 24 个 epoch。该轮的验证试次 Macro-F1 为 0.4963。用所选 checkpoint 测得的窗口 Loss 为 0.7949，窗口 Accuracy 为 0.5365。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/confusion_normalized.png) |

真实 Low 中有 13/90 个试次判对（14.4%），真实 High 中有 126/150 个试次判对（84.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:03:59,449 至 2026-11-28 19:05:43,576（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 98.92 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `72a03ee4349c6f5594f5aaf33de336346b44ff1be1606c35fe0c8e071559a597`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6d937bd36610cac02a17ed8e4d27f48ed26a9454e04ac1efaa7f9a9b4651e0bb`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-190359_acrnn_subject-independent_arousal_s43_baseline_formal_b87b6671)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3648 ± 0.0518 | 0.5833 ± 0.1348 | 0.2917 ± 0.0674 | 0.5000 ± 0.0000 | 0.5000 ± 0.0000 | 0.4245 ± 0.1326 |
| 池化全部试次 | 0.3684 | 0.5833 | 0.2917 | 0.5000 | 0.5000 | 0.4928 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6684 → 0.4787**，验证 Loss 为 **0.7473 → 1.0064**。训练 Accuracy 为 0.6065 → 0.7761，验证 Accuracy 为 0.4667 → 0.4433。

验证集选中第 11 个 epoch。该轮的验证试次 Macro-F1 为 0.4489。用所选 checkpoint 测得的窗口 Loss 为 0.7752，窗口 Accuracy 为 0.5797。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/confusion_normalized.png) |

真实 Low 中有 0/100 个试次判对（0.0%），真实 High 中有 140/140 个试次判对（100.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:13:08,264 至 2026-11-28 19:14:53,103（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 104.42 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f783a321ba4b90f4da9f51bec784dee0544d87e0f98fdc29ef34b2c0db685742`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `df1e7ae7c64e9e302d7c6f18a52cb590d2cc7fa1afa3be3d91c449fddb99f3d3`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-191308_acrnn_subject-independent_arousal_s44_baseline_formal_1420e302)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3507 ± 0.0447 | 0.5333 ± 0.1125 | 0.3488 ± 0.1883 | 0.5036 ± 0.0089 | 0.5036 ± 0.0089 | 0.5870 ± 0.0900 |
| 池化全部试次 | 0.4529 | 0.5333 | 0.4959 | 0.4976 | 0.4976 | 0.5526 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6730 → 0.4591**，验证 Loss 为 **0.6697 → 0.8302**。训练 Accuracy 为 0.5709 → 0.7798，验证 Accuracy 为 0.6125 → 0.5508。

验证集选中第 9 个 epoch。该轮的验证试次 Macro-F1 为 0.5345。用所选 checkpoint 测得的窗口 Loss 为 0.7386，窗口 Accuracy 为 0.5451。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/confusion_normalized.png) |

真实 Low 中有 18/107 个试次判对（16.8%），真实 High 中有 110/133 个试次判对（82.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:22:28,113 至 2026-11-28 19:24:10,785（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 101.64 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c890e7bcca40b0a9ca76abefd53184ef193c29b8176a715b1118d998f9e62c2b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `574cc4d32dfa434c5ed38357e9f2a0d9dcc78b924104359b28d5cf350e1eee49`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-192228_acrnn_subject-independent_arousal_s45_baseline_formal_3b0021f2)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3732 ± 0.0554 | 0.5333 ± 0.1357 | 0.3405 ± 0.1083 | 0.4811 ± 0.0302 | 0.4811 ± 0.0302 | 0.4744 ± 0.1062 |
| 池化全部试次 | 0.3911 | 0.5333 | 0.4414 | 0.4835 | 0.4835 | 0.4884 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6752 → 0.4579**，验证 Loss 为 **0.6752 → 0.7851**。训练 Accuracy 为 0.5705 → 0.7853，验证 Accuracy 为 0.5999 → 0.5481。

验证集选中第 27 个 epoch。该轮的验证试次 Macro-F1 为 0.5391。用所选 checkpoint 测得的窗口 Loss 为 0.8432，窗口 Accuracy 为 0.5381。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/confusion_normalized.png) |

真实 Low 中有 6/106 个试次判对（5.7%），真实 High 中有 122/134 个试次判对（91.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:31:53,054 至 2026-11-28 19:33:42,086（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 108.59 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f2deb753fd714c1970ac66ecf633883fd4194edf5734a27ce78e20d5b3d39fdf`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `06c036655c474356d3e8ce9a5ae7bdacec4771d0774492f7cc55f0ab4cef1039`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-193153_acrnn_subject-independent_arousal_s46_baseline_formal_95f9fc2a)

</details>
