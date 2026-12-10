# DGCNN + DE 跨被试 Valence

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

五种子的试次级 Macro-F1 为 **0.3881 ± 0.0315**，Accuracy 为 **0.5125 ± 0.0252**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.3728 | 0.5250 | 0.5122 | 0.5667 | 86.60 |
| [43](#seed-43) | 6 | 0.3981 | 0.4958 | 0.5294 | 0.5899 | 95.43 |
| [44](#seed-44) | 6 | 0.4375 | 0.5042 | 0.4918 | 0.5156 | 93.25 |
| [45](#seed-45) | 6 | 0.3765 | 0.5500 | 0.5105 | 0.4980 | 97.92 |
| [46](#seed-46) | 6 | 0.3557 | 0.4875 | 0.5142 | 0.4621 | 91.16 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3728 ± 0.1043 | 0.5250 ± 0.1810 | 0.4560 ± 0.2541 | 0.5122 ± 0.0352 | 0.5122 ± 0.0352 | 0.5667 ± 0.0915 |
| 池化全部试次 | 0.5184 | 0.5250 | 0.5232 | 0.5243 | 0.5243 | 0.5114 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7205 → 0.6418**，验证 Loss 为 **0.7219 → 0.7555**。训练 Accuracy 为 0.5701 → 0.6268，验证 Accuracy 为 0.5293 → 0.5322。

验证集选中第 14 个 epoch。该轮的验证试次 Macro-F1 为 0.5255。用所选 checkpoint 测得的窗口 Loss 为 0.7187，窗口 Accuracy 为 0.5183。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/confusion_normalized.png) |

真实 Low 中有 49/94 个试次判对（52.1%），真实 High 中有 77/146 个试次判对（52.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:35:12,338 至 2026-11-28 16:36:43,468（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 86.60 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `2c81782b66b4cb024d9ad1441119c15491b6a13cc74994142b38fbb984c5d5d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `9e9b8b6277f60baaa00510d22b3ad8f0f1a994f49e3a6803004fba8e49c4d87b`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-163512_dgcnn_de_subject-independent_valence_s42_baseline_formal_9cdc24e3)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3981 ± 0.1199 | 0.4958 ± 0.1156 | 0.5311 ± 0.2322 | 0.5294 ± 0.0617 | 0.5294 ± 0.0617 | 0.5899 ± 0.0999 |
| 池化全部试次 | 0.4903 | 0.4958 | 0.4906 | 0.4905 | 0.4905 | 0.4965 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7173 → 0.6275**，验证 Loss 为 **0.7255 → 0.7832**。训练 Accuracy 为 0.5934 → 0.6460，验证 Accuracy 为 0.5234 → 0.4549。

验证集选中第 25 个 epoch。该轮的验证试次 Macro-F1 为 0.4941。用所选 checkpoint 测得的窗口 Loss 为 0.8151，窗口 Accuracy 为 0.4976。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/confusion_normalized.png) |

真实 Low 中有 47/105 个试次判对（44.8%），真实 High 中有 72/135 个试次判对（53.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:05:31,642 至 2026-11-28 18:07:13,484（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 95.43 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `b17d0dbca2a683b6462145731f030348472edbbcdff882281c18675a69e95f0b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `136ef6c999472c3ba618801ded8398708a5a44ff1a01bac4bfd8d9b7efdda709`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-180531_dgcnn_de_subject-independent_valence_s43_baseline_formal_709bb7ab)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4375 ± 0.0785 | 0.5042 ± 0.0886 | 0.4789 ± 0.1725 | 0.4918 ± 0.0802 | 0.4918 ± 0.0802 | 0.5156 ± 0.1393 |
| 池化全部试次 | 0.4649 | 0.5042 | 0.4762 | 0.4805 | 0.4805 | 0.5028 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7149 → 0.6319**，验证 Loss 为 **0.6886 → 0.7252**。训练 Accuracy 为 0.5836 → 0.6388，验证 Accuracy 为 0.5565 → 0.5451。

验证集选中第 6 个 epoch。该轮的验证试次 Macro-F1 为 0.5833。用所选 checkpoint 测得的窗口 Loss 为 0.7094，窗口 Accuracy 为 0.5200。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/confusion_normalized.png) |

真实 Low 中有 28/107 个试次判对（26.2%），真实 High 中有 93/133 个试次判对（69.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:28:55,782 至 2026-11-28 18:30:32,155（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 93.25 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `573a291b8c48f4e69adcaae2b6638da2099133b196a6bbafeb519269a002a7d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `4ac3200850397982d2b2fba3da118ee7a439124819c75f023ca981941664d7c0`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-182855_dgcnn_de_subject-independent_valence_s44_baseline_formal_525fc72d)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3765 ± 0.0595 | 0.5500 ± 0.1084 | 0.3325 ± 0.1326 | 0.5105 ± 0.0258 | 0.5105 ± 0.0258 | 0.4980 ± 0.0490 |
| 池化全部试次 | 0.4357 | 0.5500 | 0.4806 | 0.4911 | 0.4911 | 0.4619 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7106 → 0.6261**，验证 Loss 为 **0.7089 → 0.7367**。训练 Accuracy 为 0.5889 → 0.6479，验证 Accuracy 为 0.4908 → 0.5340。

验证集选中第 29 个 epoch。该轮的验证试次 Macro-F1 为 0.5452。用所选 checkpoint 测得的窗口 Loss 为 0.7571，窗口 Accuracy 为 0.5458。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/confusion_normalized.png) |

真实 Low 中有 12/101 个试次判对（11.9%），真实 High 中有 120/139 个试次判对（86.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:37:46,860 至 2026-11-28 18:39:30,687（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 97.92 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `8d8cb826f17bdb4992bd5e545ec9a3546b7f25c6f3114acccb591406e1c9429c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `750fe1ddfd99508c0d2134dbc9f704b6b334bc8bbc29652a5bed4ad8a7a1c9e8`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-183746_dgcnn_de_subject-independent_valence_s45_baseline_formal_4a2b4de7)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3557 ± 0.0694 | 0.4875 ± 0.0818 | 0.3849 ± 0.2456 | 0.5142 ± 0.0243 | 0.5142 ± 0.0243 | 0.4621 ± 0.2354 |
| 池化全部试次 | 0.3604 | 0.4875 | 0.6560 | 0.5153 | 0.5153 | 0.4606 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7347 → 0.6451**，验证 Loss 为 **0.7411 → 0.8513**。训练 Accuracy 为 0.5723 → 0.6257，验证 Accuracy 为 0.5220 → 0.4994。

验证集选中第 24 个 epoch。该轮的验证试次 Macro-F1 为 0.4389。用所选 checkpoint 测得的窗口 Loss 为 0.9359，窗口 Accuracy 为 0.4756。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/confusion_normalized.png) |

真实 Low 中有 5/127 个试次判对（3.9%），真实 High 中有 112/113 个试次判对（99.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:46:43,622 至 2026-11-28 18:48:20,659（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 91.16 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c8d669ad9a66409aabc148fdb96b52f0e9ae8d52a1bb06c1a8c9ce62a9d7c1d5`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `9b531eb430acd00058b4afd0a1218bc36dba7615e5f56279924a516f17a12d8a`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-184643_dgcnn_de_subject-independent_valence_s46_baseline_formal_e2d405f5)

</details>
