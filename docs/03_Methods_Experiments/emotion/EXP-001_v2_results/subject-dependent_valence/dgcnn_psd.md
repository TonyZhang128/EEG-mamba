# DGCNN + PSD 被试内 Valence

EXP-001 · DEAP 基准协议 v2.0（BP-001） · PSD · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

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

五种子的试次级 Macro-F1 为 **0.5225 ± 0.0225**，Accuracy 为 **0.5969 ± 0.0152**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.5457 | 0.6172 | 0.5745 | 0.5835 | 72.66 |
| [43](#seed-43) | 32 | 0.5000 | 0.5859 | 0.5365 | 0.5684 | 77.74 |
| [44](#seed-44) | 32 | 0.5095 | 0.5859 | 0.5393 | 0.5526 | 75.10 |
| [45](#seed-45) | 32 | 0.5093 | 0.5859 | 0.5464 | 0.5712 | 77.65 |
| [46](#seed-46) | 32 | 0.5479 | 0.6094 | 0.5734 | 0.6023 | 77.24 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5457 ± 0.1953 | 0.6172 ± 0.1737 | 0.5598 ± 0.2268 | 0.5745 ± 0.1788 | 0.5745 ± 0.1788 | 0.5835 ± 0.2230 |
| 池化全部试次 | 0.6111 | 0.6172 | 0.6126 | 0.6108 | 0.6108 | 0.6354 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.9477 → 0.3392**，验证 Loss 为 **1.0865 → 0.9958**。训练 Accuracy 为 0.6461 → 0.8484，验证 Accuracy 为 0.5508 → 0.5637。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–22，中位数为 9。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6595。用所选 checkpoint 测得的窗口 Loss 为 0.9359，窗口 Accuracy 为 0.5734。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/confusion_normalized.png) |

真实 Low 中有 63/116 个试次判对（54.3%），真实 High 中有 95/140 个试次判对（67.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:29:04,645 至 2026-11-28 16:30:22,438（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 72.66 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `5de505f35474384010a37739ea79ea2adc6a4f26dfa1f0f2c98a4a3c847838fc`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `7fb53d873eaeb023bfbab24559cee7b2c1d24d7416c16c74f1d6098bdbb72150`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment dgcnn_de_lds cdcn dgcnn_psd dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-162904_dgcnn_psd_subject-dependent_valence_s42_baseline_formal_39269bfe)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5000 ± 0.1981 | 0.5859 ± 0.1917 | 0.5033 ± 0.2333 | 0.5365 ± 0.1870 | 0.5365 ± 0.1870 | 0.5684 ± 0.2405 |
| 池化全部试次 | 0.5766 | 0.5859 | 0.5779 | 0.5765 | 0.5765 | 0.6105 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **1.0163 → 0.3357**，验证 Loss 为 **1.2565 → 1.0618**。训练 Accuracy 为 0.6469 → 0.8511，验证 Accuracy 为 0.5705 → 0.5549。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–27，中位数为 10.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6447。用所选 checkpoint 测得的窗口 Loss 为 0.9899，窗口 Accuracy 为 0.5638。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/confusion_normalized.png) |

真实 Low 中有 56/113 个试次判对（49.6%），真实 High 中有 94/143 个试次判对（65.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:42:51,475 至 2026-11-28 16:44:15,729（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 77.74 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2b2589f5a44e51476d2fd39dbb6109538daadf10005130786c5b34d4ba2cf503`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c4d5cf3764868a10c0e58bfaa0a2f33653385ca967f5e63057c4ee254f46e66a`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-164251_dgcnn_psd_subject-dependent_valence_s43_baseline_formal_41a11678)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5095 ± 0.1746 | 0.5859 ± 0.1633 | 0.5258 ± 0.2163 | 0.5393 ± 0.1623 | 0.5393 ± 0.1623 | 0.5526 ± 0.2440 |
| 池化全部试次 | 0.5695 | 0.5859 | 0.5737 | 0.5701 | 0.5701 | 0.6080 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.9525 → 0.3340**，验证 Loss 为 **1.0886 → 1.0391**。训练 Accuracy 为 0.6439 → 0.8540，验证 Accuracy 为 0.5714 → 0.5560。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–28，中位数为 9。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6543。用所选 checkpoint 测得的窗口 Loss 为 1.0051，窗口 Accuracy 为 0.5645。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/confusion_normalized.png) |

真实 Low 中有 50/111 个试次判对（45.0%），真实 High 中有 100/145 个试次判对（69.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:51:51,394 至 2026-11-28 16:53:10,185（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 75.10 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2e0add71aa764ebfca56b5bd8c14c4eef1518d9c7d84dc69d241af051412d9ec`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `5a813235061607739f9bee70b0493c000badb5e3971193fa43161757518573b7`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-165151_dgcnn_psd_subject-dependent_valence_s44_baseline_formal_4d91a6bc)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5093 ± 0.1842 | 0.5859 ± 0.1663 | 0.5228 ± 0.2300 | 0.5464 ± 0.1696 | 0.5464 ± 0.1696 | 0.5712 ± 0.2434 |
| 池化全部试次 | 0.5681 | 0.5859 | 0.5742 | 0.5694 | 0.5694 | 0.6197 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.9134 → 0.3359**，验证 Loss 为 **1.0926 → 1.0744**。训练 Accuracy 为 0.6538 → 0.8504，验证 Accuracy 为 0.5733 → 0.5625。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–26，中位数为 11。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6521。用所选 checkpoint 测得的窗口 Loss 为 0.9738，窗口 Accuracy 为 0.5734。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/confusion_normalized.png) |

真实 Low 中有 49/112 个试次判对（43.8%），真实 High 中有 101/144 个试次判对（70.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:00:52,898 至 2026-11-28 17:02:14,444（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 77.65 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `7bab2b28992a7a8f14e62e8c70c2012f3d882ac8ef5df8b78ecb08ae4d3ca1a4`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c661a452adf4eb645ea7d1a89e917aaf1eea1226f34e8b217634864598ff6358`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-170052_dgcnn_psd_subject-dependent_valence_s45_baseline_formal_487c2bcd)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5479 ± 0.1716 | 0.6094 ± 0.1547 | 0.5627 ± 0.2090 | 0.5734 ± 0.1529 | 0.5734 ± 0.1529 | 0.6023 ± 0.1981 |
| 池化全部试次 | 0.5939 | 0.6094 | 0.6093 | 0.5986 | 0.5986 | 0.6352 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **1.0019 → 0.3289**，验证 Loss 为 **1.2300 → 1.1217**。训练 Accuracy 为 0.6433 → 0.8557，验证 Accuracy 为 0.5522 → 0.5559。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–25，中位数为 8。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6455。用所选 checkpoint 测得的窗口 Loss 为 0.9664，窗口 Accuracy 为 0.5686。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/confusion_normalized.png) |

真实 Low 中有 53/119 个试次判对（44.5%），真实 High 中有 103/137 个试次判对（75.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:09:41,569 至 2026-11-28 17:11:02,732（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 77.24 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `ae3e1c26877c8bbd95b626941fd365da6c7e15c4532cc225ee43736d11798591`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `3e1dd582cc0aeeaa8d97a568c2c0dea0300b1833b349b39faffc2063a7f57a2f`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-170941_dgcnn_psd_subject-dependent_valence_s46_baseline_formal_8ea3e42e)

</details>
