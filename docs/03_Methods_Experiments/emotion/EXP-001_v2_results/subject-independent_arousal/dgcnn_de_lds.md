# DGCNN + DE-LDS 跨被试 Arousal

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

五种子的试次级 Macro-F1 为 **0.4127 ± 0.0478**，Accuracy 为 **0.5250 ± 0.0430**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.3976 | 0.5042 | 0.4455 | 0.4511 | 139.71 |
| [43](#seed-43) | 6 | 0.3914 | 0.5250 | 0.4986 | 0.4830 | 143.72 |
| [44](#seed-44) | 6 | 0.4730 | 0.5792 | 0.5080 | 0.5118 | 141.89 |
| [45](#seed-45) | 6 | 0.4485 | 0.5500 | 0.5293 | 0.5214 | 150.47 |
| [46](#seed-46) | 6 | 0.3531 | 0.4667 | 0.5122 | 0.4864 | 152.46 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3976 ± 0.1241 | 0.5042 ± 0.1946 | 0.3819 ± 0.1398 | 0.4455 ± 0.0890 | 0.4455 ± 0.0890 | 0.4511 ± 0.1197 |
| 池化全部试次 | 0.4623 | 0.5042 | 0.4818 | 0.4860 | 0.4860 | 0.5564 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6654 → 0.2981**，验证 Loss 为 **0.6797 → 0.8550**。训练 Accuracy 为 0.6435 → 0.8780，验证 Accuracy 为 0.5973 → 0.5760。

验证集选中第 29 个 epoch。该轮的验证试次 Macro-F1 为 0.4813。用所选 checkpoint 测得的窗口 Loss 为 0.7844，窗口 Accuracy 为 0.5092。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/confusion_normalized.png) |

真实 Low 中有 27/111 个试次判对（24.3%），真实 High 中有 94/129 个试次判对（72.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:49:20,986 至 2026-11-28 18:51:49,609（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 139.71 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `fdf67196d2b90bf313a52ac314dc0d2fcfa724c754f61a83221291ca7355149c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `d1ee70a78e7fb7c2dfb1aa782b9081edf2c1688b0272a2043b490f7c754baa7f`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-184920_dgcnn_de_lds_subject-independent_arousal_s42_baseline_formal_a6b48687)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3914 ± 0.1355 | 0.5250 ± 0.2191 | 0.3897 ± 0.1758 | 0.4986 ± 0.0145 | 0.4986 ± 0.0145 | 0.4830 ± 0.0301 |
| 池化全部试次 | 0.5217 | 0.5250 | 0.5357 | 0.5378 | 0.5378 | 0.5298 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6677 → 0.3251**，验证 Loss 为 **0.7509 → 0.6847**。训练 Accuracy 为 0.6484 → 0.8610，验证 Accuracy 为 0.5431 → 0.6240。

验证集选中第 14 个 epoch。该轮的验证试次 Macro-F1 为 0.5638。用所选 checkpoint 测得的窗口 Loss 为 0.7857，窗口 Accuracy 为 0.5239。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/confusion_normalized.png) |

真实 Low 中有 53/90 个试次判对（58.9%），真实 High 中有 73/150 个试次判对（48.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:57:51,599 至 2026-11-28 19:00:25,378（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 143.72 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `72a03ee4349c6f5594f5aaf33de336346b44ff1be1606c35fe0c8e071559a597`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `570958303e840f4bce14e507e7ce63729db8f2a1a85b2815f291073e0380be71`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-185751_dgcnn_de_lds_subject-independent_arousal_s43_baseline_formal_9adbe1c5)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4730 ± 0.0874 | 0.5792 ± 0.1336 | 0.5235 ± 0.1162 | 0.5080 ± 0.0679 | 0.5080 ± 0.0679 | 0.5118 ± 0.1272 |
| 池化全部试次 | 0.5309 | 0.5792 | 0.5511 | 0.5407 | 0.5407 | 0.5118 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6403 → 0.2716**，验证 Loss 为 **0.8551 → 0.9779**。训练 Accuracy 为 0.6713 → 0.8869，验证 Accuracy 为 0.4469 → 0.4512。

验证集选中第 19 个 epoch。该轮的验证试次 Macro-F1 为 0.4821。用所选 checkpoint 测得的窗口 Loss 为 0.7731，窗口 Accuracy 为 0.5758。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/confusion_normalized.png) |

真实 Low 中有 31/100 个试次判对（31.0%），真实 High 中有 108/140 个试次判对（77.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:06:56,091 至 2026-11-28 19:09:27,956（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 141.89 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f783a321ba4b90f4da9f51bec784dee0544d87e0f98fdc29ef34b2c0db685742`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `9eaf945fbeeb96f5840bafded5c657478faa12d11ee670b9c42f31ee3fa16319`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-190656_dgcnn_de_lds_subject-independent_arousal_s44_baseline_formal_de9b311a)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4485 ± 0.0454 | 0.5500 ± 0.0806 | 0.4959 ± 0.1438 | 0.5293 ± 0.0352 | 0.5293 ± 0.0352 | 0.5214 ± 0.0956 |
| 池化全部试次 | 0.5107 | 0.5500 | 0.5319 | 0.5255 | 0.5255 | 0.5395 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6396 → 0.2568**，验证 Loss 为 **0.6987 → 0.7875**。训练 Accuracy 为 0.6673 → 0.8960，验证 Accuracy 为 0.5802 → 0.5537。

验证集选中第 18 个 epoch。该轮的验证试次 Macro-F1 为 0.6415。用所选 checkpoint 测得的窗口 Loss 为 1.0499，窗口 Accuracy 为 0.5497。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/confusion_normalized.png) |

真实 Low 中有 32/107 个试次判对（29.9%），真实 High 中有 100/133 个试次判对（75.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:16:03,402 至 2026-11-28 19:18:35,224（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 150.47 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c890e7bcca40b0a9ca76abefd53184ef193c29b8176a715b1118d998f9e62c2b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `7d8e1280db2c8c6fc62b192ab8887a28183e15650396b7e28dce9b90915a8a97`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-191603_dgcnn_de_lds_subject-independent_arousal_s45_baseline_formal_b9145312)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3531 ± 0.0469 | 0.4667 ± 0.0970 | 0.3891 ± 0.1616 | 0.5122 ± 0.0395 | 0.5122 ± 0.0395 | 0.4864 ± 0.0807 |
| 池化全部试次 | 0.4582 | 0.4667 | 0.4581 | 0.4583 | 0.4583 | 0.4389 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6501 → 0.2533**，验证 Loss 为 **0.6908 → 0.9027**。训练 Accuracy 为 0.6685 → 0.8984，验证 Accuracy 为 0.5831 → 0.5586。

验证集选中第 4 个 epoch。该轮的验证试次 Macro-F1 为 0.5730。用所选 checkpoint 测得的窗口 Loss 为 0.9400，窗口 Accuracy 为 0.4676。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/confusion_normalized.png) |

真实 Low 中有 41/106 个试次判对（38.7%），真实 High 中有 71/134 个试次判对（53.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:25:22,119 至 2026-11-28 19:27:56,022（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 152.46 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `f2deb753fd714c1970ac66ecf633883fd4194edf5734a27ce78e20d5b3d39fdf`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `55391998c53f8ff2c40fd90a631b76836bdaa99e5ac8c2b52e90c856276b8872`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-192522_dgcnn_de_lds_subject-independent_arousal_s46_baseline_formal_88d5b59e)

</details>
