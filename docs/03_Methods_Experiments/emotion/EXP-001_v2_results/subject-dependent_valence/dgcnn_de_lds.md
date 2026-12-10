# DGCNN + DE-LDS 被试内 Valence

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

五种子的试次级 Macro-F1 为 **0.5438 ± 0.0279**，Accuracy 为 **0.5906 ± 0.0211**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.5624 | 0.5820 | 0.5813 | 0.6395 | 95.70 |
| [43](#seed-43) | 32 | 0.5302 | 0.6016 | 0.5630 | 0.5880 | 138.77 |
| [44](#seed-44) | 32 | 0.5020 | 0.5586 | 0.5268 | 0.5333 | 137.49 |
| [45](#seed-45) | 32 | 0.5709 | 0.6133 | 0.5880 | 0.6271 | 140.14 |
| [46](#seed-46) | 32 | 0.5535 | 0.5977 | 0.5724 | 0.5542 | 134.05 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5624 ± 0.2062 | 0.5820 ± 0.2073 | 0.5908 ± 0.2364 | 0.5813 ± 0.1944 | 0.5813 ± 0.1944 | 0.6395 ± 0.2235 |
| 池化全部试次 | 0.5786 | 0.5820 | 0.5786 | 0.5787 | 0.5787 | 0.6004 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2650 → 0.0173**，验证 Loss 为 **2.1557 → 4.1656**。训练 Accuracy 为 0.8896 → 0.9982，验证 Accuracy 为 0.5967 → 0.6037。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 20.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6759。用所选 checkpoint 测得的窗口 Loss 为 4.2089，窗口 Accuracy 为 0.5805。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/confusion_normalized.png) |

真实 Low 中有 63/116 个试次判对（54.3%），真实 High 中有 86/140 个试次判对（61.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:27:21,207 至 2026-11-28 16:29:04,644（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 95.70 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `5de505f35474384010a37739ea79ea2adc6a4f26dfa1f0f2c98a4a3c847838fc`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `ec00823b6a4c9aebfcbc807a2b76585ded2e4d38df0611b9b63514f123ce3e7b`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment dgcnn_de_lds cdcn dgcnn_psd dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-162721_dgcnn_de_lds_subject-dependent_valence_s42_baseline_formal_cd193217)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5302 ± 0.1899 | 0.6016 ± 0.1693 | 0.5507 ± 0.2346 | 0.5630 ± 0.1701 | 0.5630 ± 0.1701 | 0.5880 ± 0.2249 |
| 池化全部试次 | 0.5935 | 0.6016 | 0.5945 | 0.5932 | 0.5932 | 0.6238 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.3063 → 0.0394**，验证 Loss 为 **3.0735 → 10.5128**。训练 Accuracy 为 0.8895 → 0.9954，验证 Accuracy 为 0.6152 → 0.6276。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 24。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6868。用所选 checkpoint 测得的窗口 Loss 为 3.2187，窗口 Accuracy 为 0.5999。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/confusion_normalized.png) |

真实 Low 中有 59/113 个试次判对（52.2%），真实 High 中有 95/143 个试次判对（66.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:37:33,420 至 2026-11-28 16:40:03,091（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 138.77 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2b2589f5a44e51476d2fd39dbb6109538daadf10005130786c5b34d4ba2cf503`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `eca207aa9e2d7dfb95eb49aff60c4900f4dfbeed8c666d4398d539050c1b9caf`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-163733_dgcnn_de_lds_subject-dependent_valence_s43_baseline_formal_b7a1d229)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5020 ± 0.1800 | 0.5586 ± 0.1649 | 0.5254 ± 0.2133 | 0.5268 ± 0.1711 | 0.5268 ± 0.1711 | 0.5333 ± 0.2575 |
| 池化全部试次 | 0.5511 | 0.5586 | 0.5511 | 0.5512 | 0.5512 | 0.5785 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2580 → 0.0331**，验证 Loss 为 **2.8907 → 6.8939**。训练 Accuracy 为 0.8997 → 0.9950，验证 Accuracy 为 0.5760 → 0.5540。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 23。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6793。用所选 checkpoint 测得的窗口 Loss 为 5.3114，窗口 Accuracy 为 0.5656。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/confusion_normalized.png) |

真实 Low 中有 55/111 个试次判对（49.5%），真实 High 中有 88/145 个试次判对（60.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:46:34,869 至 2026-11-28 16:49:02,048（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 137.49 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2e0add71aa764ebfca56b5bd8c14c4eef1518d9c7d84dc69d241af051412d9ec`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6574b627824dfd64c687f11dd78a75fccb675c58e6a0f85110931eba8f4351e4`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-164634_dgcnn_de_lds_subject-dependent_valence_s44_baseline_formal_14ae0c0b)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5709 ± 0.1877 | 0.6133 ± 0.1630 | 0.5858 ± 0.2181 | 0.5880 ± 0.1712 | 0.5880 ± 0.1712 | 0.6271 ± 0.2182 |
| 池化全部试次 | 0.6041 | 0.6133 | 0.6055 | 0.6037 | 0.6037 | 0.6141 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2177 → 0.0939**，验证 Loss 为 **2.9515 → 8.5704**。训练 Accuracy 为 0.9132 → 0.9870，验证 Accuracy 为 0.5980 → 0.6160。

32 名被试分别选取 checkpoint，所选 epoch 范围为 3–30，中位数为 22.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6985。用所选 checkpoint 测得的窗口 Loss 为 4.7124，窗口 Accuracy 为 0.6126。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/confusion_normalized.png) |

真实 Low 中有 59/112 个试次判对（52.7%），真实 High 中有 98/144 个试次判对（68.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:55:33,479 至 2026-11-28 16:58:02,260（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 140.14 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `7bab2b28992a7a8f14e62e8c70c2012f3d882ac8ef5df8b78ecb08ae4d3ca1a4`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `2c5bec0ddd1c706f22a85296ddbecf7d2dfd44c2f48c57af1b6c4b133460089b`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-165533_dgcnn_de_lds_subject-dependent_valence_s45_baseline_formal_bbbdf669)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5535 ± 0.1938 | 0.5977 ± 0.1702 | 0.5745 ± 0.2248 | 0.5724 ± 0.1819 | 0.5724 ± 0.1819 | 0.5542 ± 0.2565 |
| 池化全部试次 | 0.5938 | 0.5977 | 0.5947 | 0.5937 | 0.5937 | 0.6214 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2847 → 0.0759**，验证 Loss 为 **3.1806 → 5.3324**。训练 Accuracy 为 0.8949 → 0.9933，验证 Accuracy 为 0.5926 → 0.5673。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 21.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6609。用所选 checkpoint 测得的窗口 Loss 为 4.2947，窗口 Accuracy 为 0.5999。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/confusion_normalized.png) |

真实 Low 中有 64/119 个试次判对（53.8%），真实 High 中有 89/137 个试次判对（65.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:04:29,805 至 2026-11-28 17:06:52,310（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 134.05 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `ae3e1c26877c8bbd95b626941fd365da6c7e15c4532cc225ee43736d11798591`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c04280c2471b271818b91e2665d435d42c9f931faad7e396d94b7e3bc0d732e9`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-170429_dgcnn_de_lds_subject-dependent_valence_s46_baseline_formal_c935d67f)

</details>
