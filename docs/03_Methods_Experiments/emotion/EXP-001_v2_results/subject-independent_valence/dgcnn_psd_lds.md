# DGCNN + PSD-LDS 跨被试 Valence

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

五种子的试次级 Macro-F1 为 **0.4364 ± 0.0428**，Accuracy 为 **0.4992 ± 0.0517**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.3790 | 0.4208 | 0.4596 | 0.4396 | 50.12 |
| [43](#seed-43) | 6 | 0.4026 | 0.5000 | 0.5132 | 0.5150 | 58.81 |
| [44](#seed-44) | 6 | 0.4663 | 0.5625 | 0.5392 | 0.5350 | 57.09 |
| [45](#seed-45) | 6 | 0.4747 | 0.4917 | 0.5239 | 0.5404 | 61.51 |
| [46](#seed-46) | 6 | 0.4593 | 0.5208 | 0.5571 | 0.5294 | 56.41 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3790 ± 0.0947 | 0.4208 ± 0.0954 | 0.4511 ± 0.1213 | 0.4596 ± 0.0759 | 0.4596 ± 0.0759 | 0.4396 ± 0.0964 |
| 池化全部试次 | 0.4155 | 0.4208 | 0.4581 | 0.4633 | 0.4633 | 0.4525 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6880 → 0.3071**，验证 Loss 为 **0.7512 → 0.7833**。训练 Accuracy 为 0.6112 → 0.8732，验证 Accuracy 为 0.4890 → 0.5094。

验证集选中第 10 个 epoch。该轮的验证试次 Macro-F1 为 0.5381。用所选 checkpoint 测得的窗口 Loss 为 0.9417，窗口 Accuracy 为 0.4268。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/confusion_normalized.png) |

真实 Low 中有 62/94 个试次判对（66.0%），真实 High 中有 39/146 个试次判对（26.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:36:35,119 至 2026-11-28 16:37:27,608（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 50.12 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `2c81782b66b4cb024d9ad1441119c15491b6a13cc74994142b38fbb984c5d5d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `5b8d409b4a2efe7c4f7aa9bddf82cde116f03cbc498c0d713146200d294e7491`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment dgcnn_de_lds cdcn dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task valence --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s04, s05, s08, s09, s14, s15, s18, s19, s21, s22, s24, s25, s28, s29, s30, s31, s32 | 20 | 800 |
| 验证集 | s07, s10, s13, s17, s20, s23 | 6 | 240 |
| 测试集 | s06, s11, s12, s16, s26, s27 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-163635_dgcnn_psd_lds_subject-independent_valence_s42_baseline_formal_e9f30015)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4026 ± 0.0922 | 0.5000 ± 0.0851 | 0.4169 ± 0.1581 | 0.5132 ± 0.0250 | 0.5132 ± 0.0250 | 0.5150 ± 0.0917 |
| 池化全部试次 | 0.4263 | 0.5000 | 0.4431 | 0.4624 | 0.4624 | 0.4292 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6796 → 0.2992**，验证 Loss 为 **0.7307 → 1.0019**。训练 Accuracy 为 0.6363 → 0.8748，验证 Accuracy 为 0.4905 → 0.5483。

验证集选中第 24 个 epoch。该轮的验证试次 Macro-F1 为 0.5059。用所选 checkpoint 测得的窗口 Loss 为 0.7973，窗口 Accuracy 为 0.4974。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/confusion_normalized.png) |

真实 Low 中有 17/105 个试次判对（16.2%），真实 High 中有 103/135 个试次判对（76.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:07:03,736 至 2026-11-28 18:08:06,931（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 58.81 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `b17d0dbca2a683b6462145731f030348472edbbcdff882281c18675a69e95f0b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `81f79317ce31fe921fe95418dfd83d96469ebb6be86d01b9e83200b8038b07b1`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-180703_dgcnn_psd_lds_subject-independent_valence_s43_baseline_formal_21f37415)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4663 ± 0.0946 | 0.5625 ± 0.0607 | 0.5171 ± 0.1402 | 0.5392 ± 0.0451 | 0.5392 ± 0.0451 | 0.5350 ± 0.0801 |
| 池化全部试次 | 0.5093 | 0.5625 | 0.5469 | 0.5331 | 0.5331 | 0.5176 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6770 → 0.3078**，验证 Loss 为 **0.7271 → 0.8234**。训练 Accuracy 为 0.6314 → 0.8695，验证 Accuracy 为 0.4985 → 0.4476。

验证集选中第 13 个 epoch。该轮的验证试次 Macro-F1 为 0.5164。用所选 checkpoint 测得的窗口 Loss 为 0.8357，窗口 Accuracy 为 0.5653。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/confusion_normalized.png) |

真实 Low 中有 28/107 个试次判对（26.2%），真实 High 中有 107/133 个试次判对（80.5%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:30:07,310 至 2026-11-28 18:31:07,925（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 57.09 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `573a291b8c48f4e69adcaae2b6638da2099133b196a6bbafeb519269a002a7d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `66c7e05e8f15fb332e7ef2ce40eb2db5ba7a9f5038a546df0f639a2d35c0abe6`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-183007_dgcnn_psd_lds_subject-independent_valence_s44_baseline_formal_962e3feb)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4747 ± 0.1215 | 0.4917 ± 0.1008 | 0.5144 ± 0.0768 | 0.5239 ± 0.0646 | 0.5239 ± 0.0646 | 0.5404 ± 0.0613 |
| 池化全部试次 | 0.4916 | 0.4917 | 0.5029 | 0.5030 | 0.5030 | 0.5129 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6667 → 0.2856**，验证 Loss 为 **0.7438 → 0.8671**。训练 Accuracy 为 0.6380 → 0.8826，验证 Accuracy 为 0.5214 → 0.5190。

验证集选中第 27 个 epoch。该轮的验证试次 Macro-F1 为 0.5405。用所选 checkpoint 测得的窗口 Loss 为 0.8901，窗口 Accuracy 为 0.4876。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/confusion_normalized.png) |

真实 Low 中有 58/101 个试次判对（57.4%），真实 High 中有 60/139 个试次判对（43.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:39:07,907 至 2026-11-28 18:40:13,136（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 61.51 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `8d8cb826f17bdb4992bd5e545ec9a3546b7f25c6f3114acccb591406e1c9429c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `11ce2e99150b8ec923f764df7c8bedcb2077d1799f8c57b2303855298182428a`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-183907_dgcnn_psd_lds_subject-independent_valence_s45_baseline_formal_8224cd83)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4593 ± 0.1149 | 0.5208 ± 0.0813 | 0.5872 ± 0.1975 | 0.5571 ± 0.0468 | 0.5571 ± 0.0468 | 0.5294 ± 0.1068 |
| 池化全部试次 | 0.5049 | 0.5208 | 0.5399 | 0.5331 | 0.5331 | 0.5055 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7003 → 0.3092**，验证 Loss 为 **0.8815 → 0.8718**。训练 Accuracy 为 0.6181 → 0.8716，验证 Accuracy 为 0.4746 → 0.5770。

验证集选中第 30 个 epoch。该轮的验证试次 Macro-F1 为 0.5330。用所选 checkpoint 测得的窗口 Loss 为 1.8661，窗口 Accuracy 为 0.5197。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/confusion_normalized.png) |

真实 Low 中有 41/127 个试次判对（32.3%），真实 High 中有 84/113 个试次判对（74.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:48:14,140 至 2026-11-28 18:49:14,729（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 56.41 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c8d669ad9a66409aabc148fdb96b52f0e9ae8d52a1bb06c1a8c9ce62a9d7c1d5`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `0e7209d9d70041d1ba79f8302f569c05a22c43f6bcfaf824949bd2e9a21c5347`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-184814_dgcnn_psd_lds_subject-independent_valence_s46_baseline_formal_31df947a)

</details>
