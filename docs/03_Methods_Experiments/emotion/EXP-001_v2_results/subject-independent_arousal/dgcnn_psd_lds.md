# DGCNN + PSD-LDS 跨被试 Arousal

EXP-001 · DEAP 基准协议 v2.0（BP-001） · PSD-LDS · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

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

五种子的试次级 Macro-F1 为 **0.4589 ± 0.0506**，Accuracy 为 **0.5617 ± 0.0580**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.4735 | 0.5667 | 0.5275 | 0.5104 | 55.84 |
| [43](#seed-43) | 6 | 0.4666 | 0.6375 | 0.4978 | 0.5552 | 62.29 |
| [44](#seed-44) | 6 | 0.3743 | 0.4792 | 0.4916 | 0.5274 | 63.25 |
| [45](#seed-45) | 6 | 0.5107 | 0.5417 | 0.5309 | 0.5147 | 63.98 |
| [46](#seed-46) | 6 | 0.4695 | 0.5833 | 0.5334 | 0.5641 | 69.83 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4735 ± 0.1057 | 0.5667 ± 0.1008 | 0.4939 ± 0.1642 | 0.5275 ± 0.0510 | 0.5275 ± 0.0510 | 0.5104 ± 0.0977 |
| 池化全部试次 | 0.5436 | 0.5667 | 0.5612 | 0.5529 | 0.5529 | 0.5130 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6665 → 0.2987**，验证 Loss 为 **0.6840 → 0.9520**。训练 Accuracy 为 0.6434 → 0.8739，验证 Accuracy 为 0.5884 → 0.5306。

验证集选中第 25 个 epoch。该轮的验证试次 Macro-F1 为 0.4627。用所选 checkpoint 测得的窗口 Loss 为 1.1174，窗口 Accuracy 为 0.5581。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/confusion_normalized.png) |

真实 Low 中有 41/111 个试次判对（36.9%），真实 High 中有 95/129 个试次判对（73.6%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:56:48,740 至 2026-11-28 18:57:46,390（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 55.84 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `fdf67196d2b90bf313a52ac314dc0d2fcfa724c754f61a83221291ca7355149c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `482336e49a42b69fa555100b47bfc60c83df544e3cb255bee398992f08e5d3e0`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-185648_dgcnn_psd_lds_subject-independent_arousal_s42_baseline_formal_1f01636e)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4666 ± 0.0466 | 0.6375 ± 0.1563 | 0.5046 ± 0.1513 | 0.4978 ± 0.0556 | 0.4978 ± 0.0556 | 0.5552 ± 0.0924 |
| 池化全部试次 | 0.6088 | 0.6375 | 0.6104 | 0.6078 | 0.6078 | 0.6682 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6688 → 0.3022**，验证 Loss 为 **0.7220 → 0.7660**。训练 Accuracy 为 0.6479 → 0.8750，验证 Accuracy 为 0.5498 → 0.5470。

验证集选中第 3 个 epoch。该轮的验证试次 Macro-F1 为 0.5396。用所选 checkpoint 测得的窗口 Loss 为 0.6307，窗口 Accuracy 为 0.6456。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/confusion_normalized.png) |

真实 Low 中有 44/90 个试次判对（48.9%），真实 High 中有 109/150 个试次判对（72.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:05:43,577 至 2026-11-28 19:06:49,741（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 62.29 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `72a03ee4349c6f5594f5aaf33de336346b44ff1be1606c35fe0c8e071559a597`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `5d8dffcc90bcb4ed025b399bc2996fff95b5e5ca4344862e9d8d33fbf90d14d6`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-190543_dgcnn_psd_lds_subject-independent_arousal_s43_baseline_formal_cb9cc797)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3743 ± 0.0769 | 0.4792 ± 0.1373 | 0.4645 ± 0.0870 | 0.4916 ± 0.0236 | 0.4916 ± 0.0236 | 0.5274 ± 0.0986 |
| 池化全部试次 | 0.4525 | 0.4792 | 0.4527 | 0.4550 | 0.4550 | 0.4730 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6453 → 0.2761**，验证 Loss 为 **0.8053 → 0.8549**。训练 Accuracy 为 0.6690 → 0.8857，验证 Accuracy 为 0.5013 → 0.5077。

验证集选中第 3 个 epoch。该轮的验证试次 Macro-F1 为 0.4991。用所选 checkpoint 测得的窗口 Loss 为 0.8041，窗口 Accuracy 为 0.4781。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/confusion_normalized.png) |

真实 Low 中有 31/100 个试次判对（31.0%），真实 High 中有 84/140 个试次判对（60.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:14:53,104 至 2026-11-28 19:15:56,756（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 63.25 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f783a321ba4b90f4da9f51bec784dee0544d87e0f98fdc29ef34b2c0db685742`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `4397d6afc09b02489e2adf5dcc296d6fcc398594e72f8a30e2be687f8a23b58e`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-191453_dgcnn_psd_lds_subject-independent_arousal_s44_baseline_formal_675153c1)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5107 ± 0.0649 | 0.5417 ± 0.0753 | 0.5496 ± 0.0876 | 0.5309 ± 0.0619 | 0.5309 ± 0.0619 | 0.5147 ± 0.0720 |
| 池化全部试次 | 0.5417 | 0.5417 | 0.5481 | 0.5481 | 0.5481 | 0.5420 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6359 → 0.2643**，验证 Loss 为 **0.7045 → 0.7753**。训练 Accuracy 为 0.6714 → 0.8919，验证 Accuracy 为 0.5816 → 0.5603。

验证集选中第 21 个 epoch。该轮的验证试次 Macro-F1 为 0.5971。用所选 checkpoint 测得的窗口 Loss 为 0.7928，窗口 Accuracy 为 0.5485。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/confusion_normalized.png) |

真实 Low 中有 65/107 个试次判对（60.7%），真实 High 中有 65/133 个试次判对（48.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:24:10,787 至 2026-11-28 19:25:15,207（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 63.98 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c890e7bcca40b0a9ca76abefd53184ef193c29b8176a715b1118d998f9e62c2b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `85a9bab43ea517da7b349c5d02a893919739e61d58125c122c6799b08f9811b5`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-192410_dgcnn_psd_lds_subject-independent_arousal_s45_baseline_formal_03b7f96e)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4695 ± 0.0850 | 0.5833 ± 0.1180 | 0.5189 ± 0.1387 | 0.5334 ± 0.0348 | 0.5334 ± 0.0348 | 0.5641 ± 0.0900 |
| 池化全部试次 | 0.5252 | 0.5833 | 0.5747 | 0.5500 | 0.5500 | 0.5437 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6493 → 0.2498**，验证 Loss 为 **0.6880 → 0.8514**。训练 Accuracy 为 0.6665 → 0.9001，验证 Accuracy 为 0.5607 → 0.5191。

验证集选中第 4 个 epoch。该轮的验证试次 Macro-F1 为 0.5876。用所选 checkpoint 测得的窗口 Loss 为 0.7383，窗口 Accuracy 为 0.5806。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/confusion_normalized.png) |

真实 Low 中有 28/106 个试次判对（26.4%），真实 High 中有 112/134 个试次判对（83.6%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:33:42,088 至 2026-11-28 19:34:52,339（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 69.83 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f2deb753fd714c1970ac66ecf633883fd4194edf5734a27ce78e20d5b3d39fdf`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `1ad80f5e4be00b82eca77f519adb764ffdad28cf4a5b7b12baf120ecc3677241`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-193342_dgcnn_psd_lds_subject-independent_arousal_s46_baseline_formal_aabece45)

</details>
