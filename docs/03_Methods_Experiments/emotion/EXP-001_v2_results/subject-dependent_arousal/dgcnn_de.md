# DGCNN + DE 被试内 Arousal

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

五种子的试次级 Macro-F1 为 **0.5023 ± 0.0373**，Accuracy 为 **0.6273 ± 0.0347**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.5286 | 0.6562 | 0.5630 | 0.5816 | 101.86 |
| [43](#seed-43) | 32 | 0.5238 | 0.6445 | 0.5479 | 0.5717 | 94.55 |
| [44](#seed-44) | 32 | 0.5332 | 0.6562 | 0.5647 | 0.6352 | 93.27 |
| [45](#seed-45) | 32 | 0.4769 | 0.5938 | 0.5115 | 0.5423 | 97.93 |
| [46](#seed-46) | 32 | 0.4492 | 0.5859 | 0.4878 | 0.5025 | 95.62 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5286 ± 0.1684 | 0.6562 ± 0.1739 | 0.5323 ± 0.2130 | 0.5630 ± 0.1501 | 0.5630 ± 0.1501 | 0.5816 ± 0.2377 |
| 池化全部试次 | 0.6476 | 0.6562 | 0.6491 | 0.6469 | 0.6469 | 0.6717 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.8503 → 0.2313**，验证 Loss 为 **1.1106 → 1.2744**。训练 Accuracy 为 0.6908 → 0.9029，验证 Accuracy 为 0.6003 → 0.5818。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–28，中位数为 7。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6014。用所选 checkpoint 测得的窗口 Loss 为 1.0211，窗口 Accuracy 为 0.6058。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/confusion_normalized.png) |

真实 Low 中有 64/111 个试次判对（57.7%），真实 High 中有 104/145 个试次判对（71.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:20:10,806 至 2026-11-28 17:21:53,681（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 101.86 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `c9d00b08c2b9d151dfe01b97632c566eeeb3abd457823a14714cb5edc26328c0`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `28629e69c7cc1c85d117859741794eed91da9d54de72ff15dab8581aa96f82fd`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-172010_dgcnn_de_subject-dependent_arousal_s42_baseline_formal_4a0ef380)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5238 ± 0.1754 | 0.6445 ± 0.1934 | 0.5511 ± 0.2205 | 0.5479 ± 0.1617 | 0.5479 ± 0.1617 | 0.5717 ± 0.2252 |
| 池化全部试次 | 0.6332 | 0.6445 | 0.6365 | 0.6323 | 0.6323 | 0.6690 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.9000 → 0.2201**，验证 Loss 为 **1.3085 → 1.2910**。训练 Accuracy 为 0.6970 → 0.9098，验证 Accuracy 为 0.6045 → 0.5995。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–27，中位数为 8.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6094。用所选 checkpoint 测得的窗口 Loss 为 1.1275，窗口 Accuracy 为 0.6031。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/confusion_normalized.png) |

真实 Low 中有 60/111 个试次判对（54.1%），真实 High 中有 105/145 个试次判对（72.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:29:21,678 至 2026-11-28 17:31:01,127（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 94.55 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `6c14ac2ae90ac7a37632ac347dac8f61013dd54890e05de16f7187b341e9d53a`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `5efe6b3a331f6827649231ceb9aa822cbd8b011cf8344df1ff5212fb116648b8`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-172921_dgcnn_de_subject-dependent_arousal_s43_baseline_formal_0ec18fe3)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5332 ± 0.1425 | 0.6562 ± 0.1420 | 0.5656 ± 0.1932 | 0.5647 ± 0.1293 | 0.5647 ± 0.1293 | 0.6352 ± 0.1988 |
| 池化全部试次 | 0.6476 | 0.6562 | 0.6491 | 0.6469 | 0.6469 | 0.6810 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.8469 → 0.2261**，验证 Loss 为 **1.2592 → 1.3667**。训练 Accuracy 为 0.6981 → 0.9076，验证 Accuracy 为 0.5775 → 0.5813。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–26，中位数为 5.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5930。用所选 checkpoint 测得的窗口 Loss 为 1.0228，窗口 Accuracy 为 0.6118。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/confusion_normalized.png) |

真实 Low 中有 64/111 个试次判对（57.7%），真实 High 中有 104/145 个试次判对（71.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:38:26,597 至 2026-11-28 17:40:06,287（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 93.27 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `715300d7b874d39392d0dcc038f2676ab801a404ae4d0202d8202d6eb47c39f9`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `f74f9437c2fd90c77e2349bc192d1bb6844aaba7d669699c88cac4c8cbf50a2a`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-173826_dgcnn_de_subject-dependent_arousal_s44_baseline_formal_08d68baa)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4769 ± 0.1671 | 0.5938 ± 0.1739 | 0.4842 ± 0.2169 | 0.5115 ± 0.1465 | 0.5115 ± 0.1465 | 0.5423 ± 0.2930 |
| 池化全部试次 | 0.5846 | 0.5938 | 0.5848 | 0.5844 | 0.5844 | 0.6318 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.8078 → 0.2187**，验证 Loss 为 **1.2066 → 1.3032**。训练 Accuracy 为 0.7043 → 0.9102，验证 Accuracy 为 0.5888 → 0.5899。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–26，中位数为 9。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6232。用所选 checkpoint 测得的窗口 Loss 为 1.2224，窗口 Accuracy 为 0.5878。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/confusion_normalized.png) |

真实 Low 中有 57/110 个试次判对（51.8%），真实 High 中有 95/146 个试次判对（65.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:47:35,431 至 2026-11-28 17:49:19,501（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 97.93 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `027685a98dcd2ad2e35826ba4520cc08c12a25cffa30037c6b05644fc3dd9ee7`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `e024207c0cad858914c87c27412d08bef5394a608470fee44b2aa1d81ec3b4ef`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-174735_dgcnn_de_subject-dependent_arousal_s45_baseline_formal_ca516b8a)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4492 ± 0.1509 | 0.5859 ± 0.1836 | 0.4556 ± 0.2064 | 0.4878 ± 0.1326 | 0.4878 ± 0.1326 | 0.5025 ± 0.2534 |
| 池化全部试次 | 0.5776 | 0.5859 | 0.5778 | 0.5774 | 0.5774 | 0.6228 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.9594 → 0.2277**，验证 Loss 为 **1.1430 → 1.1870**。训练 Accuracy 为 0.6874 → 0.9056，验证 Accuracy 为 0.6167 → 0.6154。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–22，中位数为 9.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6635。用所选 checkpoint 测得的窗口 Loss 为 1.2032，窗口 Accuracy 为 0.5741。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/confusion_normalized.png) |

真实 Low 中有 57/111 个试次判对（51.4%），真实 High 中有 93/145 个试次判对（64.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:56:57,208 至 2026-11-28 17:58:38,937（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 95.62 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `dd986c74ba66e5f709bedffb15c1c291abe7cb6ec389081fce9fd285132e2f02`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `e16b3442f9ffeb9c1e626f34b9358e7750970a0cd422217b005ff9beb3b02ba3`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-175657_dgcnn_de_subject-dependent_arousal_s46_baseline_formal_3b1c4fa3)

</details>
