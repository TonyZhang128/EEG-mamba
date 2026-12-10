# EEGNet 跨被试 Arousal

EXP-001 · DEAP 基准协议 v2.0（BP-001） · Raw EEG · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

## 有效训练配置

| 设置 | 实际取值 |
| --- | --- |
| 输入 | `(B, 32, 128) float32` |
| 参数量 | 1,746 |
| 模型参数 | `{"D": 2, "F1": 8, "drop_prob": 0.25, "kernel_length": 64}` |
| 设备与 CPU 线程 | `cuda`，4 线程 |
| 优化器与训练预算 | AdamW，30 epoch，batch 64 |
| 学习率与 weight decay | 0.001 / 0.0001 |
| 梯度裁剪与显式参数范数惩罚 | 1 / 0 |
| 早停耐心、调度耐心、训练噪声 | 0 / 0 / 0 |

划分先于窗口生成。训练集拟合标准化参数，验证和测试复用该参数。测试每个试次的 60 个窗口由所选 checkpoint 推理，随后聚合为一个试次预测。 [DEAP 基准协议 v2.0](../../../../01_benchmark/03_1_emotion.md)

## 五个种子的测试结果

五种子的试次级 Macro-F1 为 **0.4109 ± 0.0305**，Accuracy 为 **0.5383 ± 0.0687**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.4095 | 0.5167 | 0.4992 | 0.5325 | 121.46 |
| [43](#seed-43) | 6 | 0.3811 | 0.6292 | 0.4696 | 0.5645 | 123.52 |
| [44](#seed-44) | 6 | 0.4051 | 0.4417 | 0.4658 | 0.5330 | 122.90 |
| [45](#seed-45) | 6 | 0.4618 | 0.5667 | 0.5128 | 0.5220 | 129.86 |
| [46](#seed-46) | 6 | 0.3970 | 0.5375 | 0.4879 | 0.5047 | 133.65 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4095 ± 0.1042 | 0.5167 ± 0.1678 | 0.4439 ± 0.1769 | 0.4992 ± 0.0864 | 0.4992 ± 0.0864 | 0.5325 ± 0.1205 |
| 池化全部试次 | 0.4455 | 0.5167 | 0.4874 | 0.4926 | 0.4926 | 0.5701 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6363 → 0.4867**，验证 Loss 为 **0.6898 → 0.9261**。训练 Accuracy 为 0.6314 → 0.7692，验证 Accuracy 为 0.5922 → 0.5492。

验证集选中第 25 个 epoch。该轮的验证试次 Macro-F1 为 0.5369。用所选 checkpoint 测得的窗口 Loss 为 1.1779，窗口 Accuracy 为 0.5339。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/confusion_normalized.png) |

真实 Low 中有 19/111 个试次判对（17.1%），真实 High 中有 105/129 个试次判对（81.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:49:20,985 至 2026-11-28 18:51:29,538（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 121.46 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/run.log)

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-184920_eegnet_subject-independent_arousal_s42_baseline_formal_cb76f326)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3811 ± 0.0621 | 0.6292 ± 0.1623 | 0.3251 ± 0.0745 | 0.4696 ± 0.0609 | 0.4696 ± 0.0609 | 0.5645 ± 0.1631 |
| 池化全部试次 | 0.6036 | 0.6292 | 0.6038 | 0.6033 | 0.6033 | 0.6896 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6378 → 0.4860**，验证 Loss 为 **1.0626 → 1.2546**。训练 Accuracy 为 0.6321 → 0.7737，验证 Accuracy 为 0.5335 → 0.5342。

验证集选中第 2 个 epoch。该轮的验证试次 Macro-F1 为 0.4911。用所选 checkpoint 测得的窗口 Loss 为 0.6534，窗口 Accuracy 为 0.6358。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/confusion_normalized.png) |

真实 Low 中有 45/90 个试次判对（50.0%），真实 High 中有 106/150 个试次判对（70.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:57:51,599 至 2026-11-28 19:00:02,882（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 123.52 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/run.log)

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-185751_eegnet_subject-independent_arousal_s43_baseline_formal_79688094)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4051 ± 0.1330 | 0.4417 ± 0.1522 | 0.4483 ± 0.1088 | 0.4658 ± 0.0800 | 0.4658 ± 0.0800 | 0.5330 ± 0.1261 |
| 池化全部试次 | 0.4416 | 0.4417 | 0.4531 | 0.4529 | 0.4529 | 0.4781 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6316 → 0.4901**，验证 Loss 为 **1.0184 → 1.2412**。训练 Accuracy 为 0.6385 → 0.7655，验证 Accuracy 为 0.4566 → 0.4903。

验证集选中第 9 个 epoch。该轮的验证试次 Macro-F1 为 0.5373。用所选 checkpoint 测得的窗口 Loss 为 0.8735，窗口 Accuracy 为 0.4776。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/confusion_normalized.png) |

真实 Low 中有 52/100 个试次判对（52.0%），真实 High 中有 54/140 个试次判对（38.6%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:06:56,081 至 2026-11-28 19:09:07,170（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 122.90 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/run.log)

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-190656_eegnet_subject-independent_arousal_s44_baseline_formal_95a01086)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4618 ± 0.1115 | 0.5667 ± 0.0626 | 0.4698 ± 0.1591 | 0.5128 ± 0.0863 | 0.5128 ± 0.0863 | 0.5220 ± 0.0949 |
| 池化全部试次 | 0.5662 | 0.5667 | 0.5690 | 0.5697 | 0.5697 | 0.5733 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6174 → 0.4751**，验证 Loss 为 **0.7060 → 0.9291**。训练 Accuracy 为 0.6607 → 0.7772，验证 Accuracy 为 0.5522 → 0.5859。

验证集选中第 20 个 epoch。该轮的验证试次 Macro-F1 为 0.5665。用所选 checkpoint 测得的窗口 Loss 为 1.4357，窗口 Accuracy 为 0.5490。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/confusion_normalized.png) |

真实 Low 中有 64/107 个试次判对（59.8%），真实 High 中有 72/133 个试次判对（54.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:16:03,401 至 2026-11-28 19:18:14,671（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 129.86 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/run.log)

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-191603_eegnet_subject-independent_arousal_s45_baseline_formal_10f8d9c4)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3970 ± 0.0830 | 0.5375 ± 0.1412 | 0.3942 ± 0.1214 | 0.4879 ± 0.0465 | 0.4879 ± 0.0465 | 0.5047 ± 0.0806 |
| 池化全部试次 | 0.4280 | 0.5375 | 0.4841 | 0.4932 | 0.4932 | 0.4882 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6327 → 0.4905**，验证 Loss 为 **0.7149 → 1.1960**。训练 Accuracy 为 0.6378 → 0.7684，验证 Accuracy 为 0.5752 → 0.6109。

验证集选中第 3 个 epoch。该轮的验证试次 Macro-F1 为 0.5810。用所选 checkpoint 测得的窗口 Loss 为 1.2627，窗口 Accuracy 为 0.5402。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/confusion_normalized.png) |

真实 Low 中有 12/106 个试次判对（11.3%），真实 High 中有 117/134 个试次判对（87.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 19:25:22,119 至 2026-11-28 19:27:37,209（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 133.65 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/run.log)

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-192522_eegnet_subject-independent_arousal_s46_baseline_formal_651be65a)

</details>
