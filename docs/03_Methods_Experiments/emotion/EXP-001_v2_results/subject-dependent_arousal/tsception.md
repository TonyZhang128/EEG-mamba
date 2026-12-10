# TSception 被试内 Arousal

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

五种子的试次级 Macro-F1 为 **0.4817 ± 0.0179**，Accuracy 为 **0.6195 ± 0.0338**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.5018 | 0.6719 | 0.5529 | 0.5695 | 97.08 |
| [43](#seed-43) | 32 | 0.4826 | 0.6211 | 0.5206 | 0.5121 | 94.66 |
| [44](#seed-44) | 32 | 0.4938 | 0.6250 | 0.5312 | 0.5595 | 96.51 |
| [45](#seed-45) | 32 | 0.4746 | 0.5938 | 0.5057 | 0.5456 | 96.21 |
| [46](#seed-46) | 32 | 0.4557 | 0.5859 | 0.5028 | 0.4933 | 97.42 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5018 ± 0.1695 | 0.6719 ± 0.1446 | 0.4969 ± 0.2217 | 0.5529 ± 0.1478 | 0.5529 ± 0.1478 | 0.5695 ± 0.2657 |
| 池化全部试次 | 0.6541 | 0.6719 | 0.6678 | 0.6533 | 0.6533 | 0.6822 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6341 → 0.0119**，验证 Loss 为 **0.6591 → 2.3775**。训练 Accuracy 为 0.6523 → 0.9966，验证 Accuracy 为 0.6270 → 0.5932。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 4。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6558。用所选 checkpoint 测得的窗口 Loss 为 1.1167，窗口 Accuracy 为 0.6336。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/confusion_normalized.png) |

真实 Low 中有 57/111 个试次判对（51.4%），真实 High 中有 115/145 个试次判对（79.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:17:07,579 至 2026-11-28 17:18:46,641（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 97.08 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `c9d00b08c2b9d151dfe01b97632c566eeeb3abd457823a14714cb5edc26328c0`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `9dc264d3e1cc1cce33c55edc2b150eea6ea978cddcd0f889e541dc4c4ebeb1d6`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-171707_tsception_subject-dependent_arousal_s42_baseline_formal_13e0de21)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4826 ± 0.1495 | 0.6211 ± 0.1837 | 0.4892 ± 0.1882 | 0.5206 ± 0.1406 | 0.5206 ± 0.1406 | 0.5121 ± 0.2307 |
| 池化全部试次 | 0.6190 | 0.6211 | 0.6201 | 0.6222 | 0.6222 | 0.6442 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6649 → 0.0118**，验证 Loss 为 **0.6735 → 2.5551**。训练 Accuracy 为 0.5765 → 0.9967，验证 Accuracy 为 0.6079 → 0.5861。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–21，中位数为 4.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5970。用所选 checkpoint 测得的窗口 Loss 为 0.9680，窗口 Accuracy 为 0.5958。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/confusion_normalized.png) |

真实 Low 中有 70/111 个试次判对（63.1%），真实 High 中有 89/145 个试次判对（61.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:26:25,044 至 2026-11-28 17:28:01,483（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 94.66 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `6c14ac2ae90ac7a37632ac347dac8f61013dd54890e05de16f7187b341e9d53a`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `2ddd7be9e2639e5e0bd895ec760557e301b4ceabf9971505eaac6a67ac13b1b0`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-172625_tsception_subject-dependent_arousal_s43_baseline_formal_45d4a77b)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4938 ± 0.1490 | 0.6250 ± 0.1710 | 0.4951 ± 0.1842 | 0.5312 ± 0.1396 | 0.5312 ± 0.1396 | 0.5595 ± 0.2138 |
| 池化全部试次 | 0.6089 | 0.6250 | 0.6155 | 0.6088 | 0.6088 | 0.6478 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6206 → 0.0116**，验证 Loss 为 **0.6661 → 2.6587**。训练 Accuracy 为 0.6653 → 0.9965，验证 Accuracy 为 0.5930 → 0.5658。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 6.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6295。用所选 checkpoint 测得的窗口 Loss 为 1.2878，窗口 Accuracy 为 0.6122。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/confusion_normalized.png) |

真实 Low 中有 54/111 个试次判对（48.6%），真实 High 中有 106/145 个试次判对（73.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:35:22,607 至 2026-11-28 17:37:04,775（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 96.51 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `715300d7b874d39392d0dcc038f2676ab801a404ae4d0202d8202d6eb47c39f9`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `5346808861b900cc6523962eb94e4a22a34b5811e0545304d66fcff8cc00457c`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-173522_tsception_subject-dependent_arousal_s44_baseline_formal_7257a48f)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4746 ± 0.1677 | 0.5938 ± 0.1796 | 0.4825 ± 0.2131 | 0.5057 ± 0.1556 | 0.5057 ± 0.1556 | 0.5456 ± 0.2366 |
| 池化全部试次 | 0.5763 | 0.5938 | 0.5808 | 0.5766 | 0.5766 | 0.6106 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6254 → 0.0116**，验证 Loss 为 **0.6609 → 2.3580**。训练 Accuracy 为 0.6688 → 0.9963，验证 Accuracy 为 0.6156 → 0.5900。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–28，中位数为 6。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6382。用所选 checkpoint 测得的窗口 Loss 为 1.2384，窗口 Accuracy 为 0.5968。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/confusion_normalized.png) |

真实 Low 中有 50/110 个试次判对（45.5%），真实 High 中有 102/146 个试次判对（69.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:44:32,731 至 2026-11-28 17:46:14,853（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 96.21 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `027685a98dcd2ad2e35826ba4520cc08c12a25cffa30037c6b05644fc3dd9ee7`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `e187c2d4726ce2b194c368b9e8da069cd470bf9e8715df1892acbd2cfc67af20`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-174432_tsception_subject-dependent_arousal_s45_baseline_formal_c6f2cec8)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4557 ± 0.1496 | 0.5859 ± 0.1836 | 0.4464 ± 0.1820 | 0.5028 ± 0.1477 | 0.5028 ± 0.1477 | 0.4933 ± 0.2155 |
| 池化全部试次 | 0.5785 | 0.5859 | 0.5785 | 0.5785 | 0.5785 | 0.5710 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6851 → 0.0108**，验证 Loss 为 **0.6934 → 2.4373**。训练 Accuracy 为 0.5334 → 0.9975，验证 Accuracy 为 0.4699 → 0.5921。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–24，中位数为 6.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6457。用所选 checkpoint 测得的窗口 Loss 为 1.2964，窗口 Accuracy 为 0.5699。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/confusion_normalized.png) |

真实 Low 中有 58/111 个试次判对（52.3%），真实 High 中有 92/145 个试次判对（63.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:53:48,023 至 2026-11-28 17:55:31,709（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 97.42 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `dd986c74ba66e5f709bedffb15c1c291abe7cb6ec389081fce9fd285132e2f02`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `d1f6c20b4a43bf603e02db30e897e5879c3d3b1a54490a7892d6a4a4db8dd60c`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-175348_tsception_subject-dependent_arousal_s46_baseline_formal_12a9a4ac)

</details>
