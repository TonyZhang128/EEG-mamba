# CDCN + DE-LDS 被试内 Valence

EXP-001 · DEAP 基准协议 v2.0（BP-001） · DE-LDS · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

## 有效训练配置

| 设置 | 实际取值 |
| --- | --- |
| 输入 | `(B, 32, 5) float32` |
| 参数量 | 125,546 |
| 模型参数 | `{"block_layers": [6, 6, 6], "dropout": 0.5, "growth_rate": 12}` |
| 设备与 CPU 线程 | `cuda`，4 线程 |
| 优化器与训练预算 | AdamW，30 epoch，batch 64 |
| 学习率与 weight decay | 0.001 / 0.0001 |
| 梯度裁剪与显式参数范数惩罚 | 1 / 0 |
| 早停耐心、调度耐心、训练噪声 | 0 / 0 / 0 |

划分先于窗口生成。训练集拟合标准化参数，验证和测试复用该参数。测试每个试次的 60 个窗口由所选 checkpoint 推理，随后聚合为一个试次预测。 [DEAP 基准协议 v2.0](../../../../01_benchmark/03_1_emotion.md)

## 五个种子的测试结果

五种子的试次级 Macro-F1 为 **0.4999 ± 0.0131**，Accuracy 为 **0.5539 ± 0.0180**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.4829 | 0.5352 | 0.5195 | 0.5035 | 177.66 |
| [43](#seed-43) | 32 | 0.5147 | 0.5586 | 0.5388 | 0.5542 | 203.90 |
| [44](#seed-44) | 32 | 0.5069 | 0.5664 | 0.5440 | 0.5660 | 211.35 |
| [45](#seed-45) | 32 | 0.5053 | 0.5742 | 0.5417 | 0.6062 | 201.10 |
| [46](#seed-46) | 32 | 0.4896 | 0.5352 | 0.5227 | 0.5281 | 210.05 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4829 ± 0.1718 | 0.5352 ± 0.1687 | 0.4948 ± 0.2054 | 0.5195 ± 0.1636 | 0.5195 ± 0.1636 | 0.5035 ± 0.2265 |
| 池化全部试次 | 0.5263 | 0.5352 | 0.5276 | 0.5270 | 0.5270 | 0.5039 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.3985 → 0.0006**，验证 Loss 为 **1.0115 → 4.7819**。训练 Accuracy 为 0.8099 → 0.9999，验证 Accuracy 为 0.5748 → 0.5092。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–28，中位数为 2。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5912。用所选 checkpoint 测得的窗口 Loss 为 2.1997，窗口 Accuracy 为 0.5314。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/confusion_normalized.png) |

真实 Low 中有 51/116 个试次判对（44.0%），真实 High 中有 86/140 个试次判对（61.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:27:21,207 至 2026-11-28 16:30:33,453（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 177.66 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `5de505f35474384010a37739ea79ea2adc6a4f26dfa1f0f2c98a4a3c847838fc`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `ec00823b6a4c9aebfcbc807a2b76585ded2e4d38df0611b9b63514f123ce3e7b`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment dgcnn_de_lds cdcn dgcnn_psd dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-162721_cdcn_subject-dependent_valence_s42_baseline_formal_cb6b66f4)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5147 ± 0.1958 | 0.5586 ± 0.1931 | 0.5287 ± 0.2208 | 0.5388 ± 0.1845 | 0.5388 ± 0.1845 | 0.5542 ± 0.2384 |
| 池化全部试次 | 0.5536 | 0.5586 | 0.5536 | 0.5538 | 0.5538 | 0.5973 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.3779 → 0.0017**，验证 Loss 为 **0.8788 → 4.2168**。训练 Accuracy 为 0.8227 → 0.9996，验证 Accuracy 为 0.5704 → 0.5742。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–28，中位数为 3.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6569。用所选 checkpoint 测得的窗口 Loss 为 2.1324，窗口 Accuracy 为 0.5626。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/confusion_normalized.png) |

真实 Low 中有 58/113 个试次判对（51.3%），真实 High 中有 85/143 个试次判对（59.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:40:03,093 至 2026-11-28 16:43:41,432（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 203.90 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2b2589f5a44e51476d2fd39dbb6109538daadf10005130786c5b34d4ba2cf503`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `1fbc618f9f4464cc5b12b5d661c8dc0b2b5e4be0278cbc6c65ae3907b3efc129`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-164003_cdcn_subject-dependent_valence_s43_baseline_formal_e6ac3d9c)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5069 ± 0.1650 | 0.5664 ± 0.1454 | 0.5484 ± 0.2022 | 0.5440 ± 0.1656 | 0.5440 ± 0.1656 | 0.5660 ± 0.1889 |
| 池化全部试次 | 0.5581 | 0.5664 | 0.5582 | 0.5581 | 0.5581 | 0.5630 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.4242 → 0.0014**，验证 Loss 为 **0.8994 → 4.3059**。训练 Accuracy 为 0.7922 → 0.9996，验证 Accuracy 为 0.5118 → 0.5160。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 9.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6571。用所选 checkpoint 测得的窗口 Loss 为 2.5900，窗口 Accuracy 为 0.5651。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/confusion_normalized.png) |

真实 Low 中有 55/111 个试次判对（49.5%），真实 High 中有 90/145 个试次判对（62.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:49:02,050 至 2026-11-28 16:52:44,926（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 211.35 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2e0add71aa764ebfca56b5bd8c14c4eef1518d9c7d84dc69d241af051412d9ec`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `76368a4e5c7e9427a5d8c4ba2c68aa2b01a3bbe1c81d10908b0c111b487d9e78`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-164902_cdcn_subject-dependent_valence_s44_baseline_formal_280f4449)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5053 ± 0.1632 | 0.5742 ± 0.1415 | 0.5146 ± 0.2052 | 0.5417 ± 0.1455 | 0.5417 ± 0.1455 | 0.6062 ± 0.2324 |
| 池化全部试次 | 0.5468 | 0.5742 | 0.5593 | 0.5521 | 0.5521 | 0.5812 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.3839 → 0.0008**，验证 Loss 为 **0.8500 → 3.8196**。训练 Accuracy 为 0.8206 → 0.9998，验证 Accuracy 为 0.5713 → 0.5726。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 3.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6351。用所选 checkpoint 测得的窗口 Loss 为 1.9158，窗口 Accuracy 为 0.5787。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/confusion_normalized.png) |

真实 Low 中有 42/112 个试次判对（37.5%），真实 High 中有 105/144 个试次判对（72.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:58:02,262 至 2026-11-28 17:01:33,993（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 201.10 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `7bab2b28992a7a8f14e62e8c70c2012f3d882ac8ef5df8b78ecb08ae4d3ca1a4`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `b524e59f93af1bb04b3dcea771e4109b4904c14c784491d87218c7ffd7db6024`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-165802_cdcn_subject-dependent_valence_s45_baseline_formal_31b7d28d)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4896 ± 0.1765 | 0.5352 ± 0.1717 | 0.4987 ± 0.2019 | 0.5227 ± 0.1616 | 0.5227 ± 0.1616 | 0.5281 ± 0.2424 |
| 池化全部试次 | 0.5343 | 0.5352 | 0.5346 | 0.5348 | 0.5348 | 0.5461 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.4046 → 0.0014**，验证 Loss 为 **0.8572 → 3.6318**。训练 Accuracy 为 0.8050 → 0.9996，验证 Accuracy 为 0.6012 → 0.5536。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 7。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6757。用所选 checkpoint 测得的窗口 Loss 为 2.2813，窗口 Accuracy 为 0.5401。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/confusion_normalized.png) |

真实 Low 中有 63/119 个试次判对（52.9%），真实 High 中有 74/137 个试次判对（54.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:06:52,312 至 2026-11-28 17:10:34,769（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 210.05 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `ae3e1c26877c8bbd95b626941fd365da6c7e15c4532cc225ee43736d11798591`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `e3e97cc13862d5d65d6d4befa6c0ce8ede2c70ea20bd526af802453242420b06`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-170652_cdcn_subject-dependent_valence_s46_baseline_formal_e02d0b51)

</details>
