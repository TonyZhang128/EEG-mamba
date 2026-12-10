# DGCNN + DE-LDS 跨被试 Valence

EXP-001 · DEAP 基准协议 v2.0（BP-001） · DE-LDS · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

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

五种子的试次级 Macro-F1 为 **0.4311 ± 0.0206**，Accuracy 为 **0.4833 ± 0.0296**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.4174 | 0.4417 | 0.4687 | 0.4525 | 94.55 |
| [43](#seed-43) | 6 | 0.4084 | 0.4667 | 0.5375 | 0.5332 | 137.75 |
| [44](#seed-44) | 6 | 0.4362 | 0.5083 | 0.4947 | 0.5372 | 136.82 |
| [45](#seed-45) | 6 | 0.4311 | 0.4875 | 0.5165 | 0.5095 | 140.80 |
| [46](#seed-46) | 6 | 0.4623 | 0.5125 | 0.5312 | 0.5387 | 137.42 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4174 ± 0.0680 | 0.4417 ± 0.0785 | 0.4765 ± 0.0808 | 0.4687 ± 0.0591 | 0.4687 ± 0.0591 | 0.4525 ± 0.0278 |
| 池化全部试次 | 0.4273 | 0.4417 | 0.4301 | 0.4274 | 0.4274 | 0.4061 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6956 → 0.3079**，验证 Loss 为 **0.7581 → 0.9620**。训练 Accuracy 为 0.6055 → 0.8713，验证 Accuracy 为 0.5033 → 0.5185。

验证集选中第 29 个 epoch。该轮的验证试次 Macro-F1 为 0.5348。用所选 checkpoint 测得的窗口 Loss 为 0.9621，窗口 Accuracy 为 0.4444。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/confusion_normalized.png) |

真实 Low 中有 34/94 个试次判对（36.2%），真实 High 中有 72/146 个试次判对（49.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:32:00,307 至 2026-11-28 16:33:42,218（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 94.55 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `2c81782b66b4cb024d9ad1441119c15491b6a13cc74994142b38fbb984c5d5d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `b2e1576b6f73d26be580a8e68ad0ff54bfc2914ac5f60eb018fe97c8867f7b70`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-163200_dgcnn_de_lds_subject-independent_valence_s42_baseline_formal_f48266cf)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4084 ± 0.1803 | 0.4667 ± 0.1602 | 0.5053 ± 0.1906 | 0.5375 ± 0.1032 | 0.5375 ± 0.1032 | 0.5332 ± 0.1744 |
| 池化全部试次 | 0.4653 | 0.4667 | 0.4797 | 0.4804 | 0.4804 | 0.4360 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6865 → 0.3258**，验证 Loss 为 **0.7484 → 0.7917**。训练 Accuracy 为 0.6298 → 0.8610，验证 Accuracy 为 0.4484 → 0.5401。

验证集选中第 14 个 epoch。该轮的验证试次 Macro-F1 为 0.5696。用所选 checkpoint 测得的窗口 Loss 为 0.9368，窗口 Accuracy 为 0.4655。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/confusion_normalized.png) |

真实 Low 中有 62/105 个试次判对（59.0%），真实 High 中有 50/135 个试次判对（37.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:59:26,481 至 2026-11-28 18:01:56,040（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 137.75 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `b17d0dbca2a683b6462145731f030348472edbbcdff882281c18675a69e95f0b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6afb7bee07c62efdabc8830ccd6cdbe4428196ddd256e1e471bc93e9e4ae0088`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-175926_dgcnn_de_lds_subject-independent_valence_s43_baseline_formal_53091e20)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4362 ± 0.0916 | 0.5083 ± 0.0931 | 0.4648 ± 0.1446 | 0.4947 ± 0.0764 | 0.4947 ± 0.0764 | 0.5372 ± 0.1484 |
| 池化全部试次 | 0.4970 | 0.5083 | 0.4979 | 0.4979 | 0.4979 | 0.5284 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6847 → 0.3119**，验证 Loss 为 **0.7116 → 0.7752**。训练 Accuracy 为 0.6216 → 0.8659，验证 Accuracy 为 0.5576 → 0.4963。

验证集选中第 26 个 epoch。该轮的验证试次 Macro-F1 为 0.5178。用所选 checkpoint 测得的窗口 Loss 为 0.8052，窗口 Accuracy 为 0.5137。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/confusion_normalized.png) |

真实 Low 中有 43/107 个试次判对（40.2%），真实 High 中有 79/133 个试次判对（59.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:08:13,031 至 2026-11-28 18:10:41,155（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 136.82 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `573a291b8c48f4e69adcaae2b6638da2099133b196a6bbafeb519269a002a7d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `3767779f0ed2de9e00a3c94ce7c0f4ae114530d328b4bdbe95178da415d8e7d8`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-180813_dgcnn_de_lds_subject-independent_valence_s44_baseline_formal_cc853e1a)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4311 ± 0.1042 | 0.4875 ± 0.0833 | 0.4624 ± 0.1385 | 0.5165 ± 0.0486 | 0.5165 ± 0.0486 | 0.5095 ± 0.0710 |
| 池化全部试次 | 0.4819 | 0.4875 | 0.4835 | 0.4831 | 0.4831 | 0.4637 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6728 → 0.2862**，验证 Loss 为 **0.7327 → 0.8534**。训练 Accuracy 为 0.6314 → 0.8816，验证 Accuracy 为 0.5140 → 0.5097。

验证集选中第 8 个 epoch。该轮的验证试次 Macro-F1 为 0.5530。用所选 checkpoint 测得的窗口 Loss 为 1.0460，窗口 Accuracy 为 0.4864。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/confusion_normalized.png) |

真实 Low 中有 46/101 个试次判对（45.5%），真实 High 中有 71/139 个试次判对（51.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:31:14,062 至 2026-11-28 18:33:43,282（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 140.80 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `8d8cb826f17bdb4992bd5e545ec9a3546b7f25c6f3114acccb591406e1c9429c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `a028ae6fc1dc070bc1bb71c1699e03cdb6fdafea65c67739993898c3d8d22e91`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-183114_dgcnn_de_lds_subject-independent_valence_s45_baseline_formal_a95c795e)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4623 ± 0.1048 | 0.5125 ± 0.0754 | 0.5239 ± 0.1524 | 0.5312 ± 0.0624 | 0.5312 ± 0.0624 | 0.5387 ± 0.0973 |
| 池化全部试次 | 0.5094 | 0.5125 | 0.5097 | 0.5096 | 0.5096 | 0.4890 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7075 → 0.2937**，验证 Loss 为 **0.8509 → 0.8776**。训练 Accuracy 为 0.6096 → 0.8777，验证 Accuracy 为 0.4612 → 0.5825。

验证集选中第 29 个 epoch。该轮的验证试次 Macro-F1 为 0.5673。用所选 checkpoint 测得的窗口 Loss 为 1.0224，窗口 Accuracy 为 0.5095。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/confusion_normalized.png) |

真实 Low 中有 71/127 个试次判对（55.9%），真实 High 中有 52/113 个试次判对（46.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:40:19,402 至 2026-11-28 18:42:45,941（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 137.42 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c8d669ad9a66409aabc148fdb96b52f0e9ae8d52a1bb06c1a8c9ce62a9d7c1d5`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `1b4d3d29f049ec65bfd9135b166a197d41f5ebcaefcd9aa91ce3861b4c0bad26`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-184019_dgcnn_de_lds_subject-independent_valence_s46_baseline_formal_d286cbd9)

</details>
