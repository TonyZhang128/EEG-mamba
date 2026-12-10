# DGCNN + PSD-LDS 被试内 Valence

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

五种子的试次级 Macro-F1 为 **0.5225 ± 0.0250**，Accuracy 为 **0.5750 ± 0.0160**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.5087 | 0.5586 | 0.5375 | 0.5884 | 69.29 |
| [43](#seed-43) | 32 | 0.5078 | 0.5703 | 0.5268 | 0.5707 | 64.50 |
| [44](#seed-44) | 32 | 0.5289 | 0.5703 | 0.5414 | 0.5536 | 59.98 |
| [45](#seed-45) | 32 | 0.5035 | 0.5742 | 0.5391 | 0.5161 | 67.55 |
| [46](#seed-46) | 32 | 0.5636 | 0.6016 | 0.5776 | 0.5818 | 66.04 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5087 ± 0.2245 | 0.5586 ± 0.2129 | 0.5026 ± 0.2353 | 0.5375 ± 0.2137 | 0.5375 ± 0.2137 | 0.5884 ± 0.2324 |
| 池化全部试次 | 0.5550 | 0.5586 | 0.5550 | 0.5550 | 0.5550 | 0.5937 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2458 → 0.0898**，验证 Loss 为 **2.4049 → 4.4842**。训练 Accuracy 为 0.8977 → 0.9936，验证 Accuracy 为 0.6186 → 0.6035。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 20。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6772。用所选 checkpoint 测得的窗口 Loss 为 2.7779，窗口 Accuracy 为 0.5588。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/confusion_normalized.png) |

真实 Low 中有 60/116 个试次判对（51.7%），真实 High 中有 83/140 个试次判对（59.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:30:33,455 至 2026-11-28 16:31:47,572（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 69.29 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `5de505f35474384010a37739ea79ea2adc6a4f26dfa1f0f2c98a4a3c847838fc`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6421c31d631c4b102cd092f06b212c34e0b27a054241079232be9f5d389bc9a2`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment dgcnn_de_lds cdcn dgcnn_psd dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-163033_dgcnn_psd_lds_subject-dependent_valence_s42_baseline_formal_9b7651bc)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5078 ± 0.1622 | 0.5703 ± 0.1553 | 0.5433 ± 0.2097 | 0.5268 ± 0.1565 | 0.5268 ± 0.1565 | 0.5707 ± 0.2041 |
| 池化全部试次 | 0.5616 | 0.5703 | 0.5624 | 0.5615 | 0.5615 | 0.5932 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2892 → 0.1382**，验证 Loss 为 **2.9819 → 13.5824**。训练 Accuracy 为 0.8951 → 0.9943，验证 Accuracy 为 0.6070 → 0.6054。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 20.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6788。用所选 checkpoint 测得的窗口 Loss 为 5.1283，窗口 Accuracy 为 0.5697。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/confusion_normalized.png) |

真实 Low 中有 55/113 个试次判对（48.7%），真实 High 中有 91/143 个试次判对（63.6%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:45:19,979 至 2026-11-28 16:46:28,935（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 64.50 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2b2589f5a44e51476d2fd39dbb6109538daadf10005130786c5b34d4ba2cf503`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `5c0620031940f0f61c90fe30562e173d755aa584d3b0ef810a0415116c092752`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-164519_dgcnn_psd_lds_subject-dependent_valence_s43_baseline_formal_006df7c7)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5289 ± 0.2297 | 0.5703 ± 0.2266 | 0.5642 ± 0.2557 | 0.5414 ± 0.2270 | 0.5414 ± 0.2270 | 0.5536 ± 0.2718 |
| 池化全部试次 | 0.5635 | 0.5703 | 0.5634 | 0.5637 | 0.5637 | 0.5917 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2342 → 0.2166**，验证 Loss 为 **2.9306 → 12.5324**。训练 Accuracy 为 0.9066 → 0.9875，验证 Accuracy 为 0.5982 → 0.5908。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 21。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6853。用所选 checkpoint 测得的窗口 Loss 为 3.8307，窗口 Accuracy 为 0.5697。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/confusion_normalized.png) |

真实 Low 中有 57/111 个试次判对（51.4%），真实 High 中有 89/145 个试次判对（61.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:54:25,031 至 2026-11-28 16:55:27,116（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 59.98 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2e0add71aa764ebfca56b5bd8c14c4eef1518d9c7d84dc69d241af051412d9ec`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `d4f9c963c0a35212f3625911bb3e0ff1bb3279933cf9b3d3c54d2680e892dd6e`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-165425_dgcnn_psd_lds_subject-dependent_valence_s44_baseline_formal_d549eeb3)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5035 ± 0.1844 | 0.5742 ± 0.1676 | 0.5232 ± 0.2201 | 0.5391 ± 0.1708 | 0.5391 ± 0.1708 | 0.5161 ± 0.2108 |
| 池化全部试次 | 0.5606 | 0.5742 | 0.5633 | 0.5610 | 0.5610 | 0.5635 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2062 → 0.0909**，验证 Loss 为 **3.1766 → 7.2329**。训练 Accuracy 为 0.9170 → 0.9947，验证 Accuracy 为 0.6085 → 0.5908。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 18.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6665。用所选 checkpoint 测得的窗口 Loss 为 8.0762，窗口 Accuracy 为 0.5745。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/confusion_normalized.png) |

真实 Low 中有 51/112 个试次判对（45.5%），真实 High 中有 96/144 个试次判对（66.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:03:12,383 至 2026-11-28 17:04:23,971（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 67.55 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `7bab2b28992a7a8f14e62e8c70c2012f3d882ac8ef5df8b78ecb08ae4d3ca1a4`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `a764c2b5ee4e799ebd3d0c22f06821cf8409f58a147c2a9c6769dc8a57ed0c40`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-170312_dgcnn_psd_lds_subject-dependent_valence_s45_baseline_formal_82411a15)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5636 ± 0.1957 | 0.6016 ± 0.1836 | 0.5995 ± 0.2214 | 0.5776 ± 0.1929 | 0.5776 ± 0.1929 | 0.5818 ± 0.2131 |
| 池化全部试次 | 0.5986 | 0.6016 | 0.5990 | 0.5985 | 0.5985 | 0.5818 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2628 → 0.0448**，验证 Loss 为 **3.1789 → 6.7649**。训练 Accuracy 为 0.9020 → 0.9940，验证 Accuracy 为 0.5356 → 0.5339。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 18。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6351。用所选 checkpoint 测得的窗口 Loss 为 6.1157，窗口 Accuracy 为 0.5959。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/confusion_normalized.png) |

真实 Low 中有 66/119 个试次判对（55.5%），真实 High 中有 88/137 个试次判对（64.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:12:18,810 至 2026-11-28 17:13:29,446（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 66.04 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `ae3e1c26877c8bbd95b626941fd365da6c7e15c4532cc225ee43736d11798591`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `4bb980c0ee007c6e9d889897e5bfcb781db5663f3459e65cbddfb543d20023c7`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-171218_dgcnn_psd_lds_subject-dependent_valence_s46_baseline_formal_6c031a54)

</details>
