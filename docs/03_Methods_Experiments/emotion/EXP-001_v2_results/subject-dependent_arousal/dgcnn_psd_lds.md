# DGCNN + PSD-LDS 被试内 Arousal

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

五种子的试次级 Macro-F1 为 **0.4947 ± 0.0273**，Accuracy 为 **0.5930 ± 0.0198**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.4959 | 0.6055 | 0.5181 | 0.5292 | 70.02 |
| [43](#seed-43) | 32 | 0.4870 | 0.5781 | 0.4985 | 0.5017 | 58.19 |
| [44](#seed-44) | 32 | 0.5367 | 0.6211 | 0.5715 | 0.6168 | 64.66 |
| [45](#seed-45) | 32 | 0.4607 | 0.5742 | 0.4982 | 0.5440 | 63.12 |
| [46](#seed-46) | 32 | 0.4934 | 0.5859 | 0.5096 | 0.5100 | 67.23 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4959 ± 0.1926 | 0.6055 ± 0.1960 | 0.5029 ± 0.2212 | 0.5181 ± 0.1808 | 0.5181 ± 0.1808 | 0.5292 ± 0.2641 |
| 池化全部试次 | 0.6003 | 0.6055 | 0.6001 | 0.6010 | 0.6010 | 0.6623 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2808 → 0.0427**，验证 Loss 为 **2.4535 → 9.2632**。训练 Accuracy 为 0.8932 → 0.9944，验证 Accuracy 为 0.5810 → 0.5919。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 23.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5845。用所选 checkpoint 测得的窗口 Loss 为 2.9707，窗口 Accuracy 为 0.6042。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/confusion_normalized.png) |

真实 Low 中有 63/111 个试次判对（56.8%），真实 High 中有 92/145 个试次判对（63.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:21:41,311 至 2026-11-28 17:22:51,884（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 70.02 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `c9d00b08c2b9d151dfe01b97632c566eeeb3abd457823a14714cb5edc26328c0`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `5c19dae6824da05b129e3486e5379048220b4f142a985943f342494382cb88ad`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-172141_dgcnn_psd_lds_subject-dependent_arousal_s42_baseline_formal_f0bd4875)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4870 ± 0.1587 | 0.5781 ± 0.1642 | 0.5038 ± 0.1795 | 0.4985 ± 0.1615 | 0.4985 ± 0.1615 | 0.5017 ± 0.2411 |
| 池化全部试次 | 0.5723 | 0.5781 | 0.5721 | 0.5727 | 0.5727 | 0.5766 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2991 → 0.1946**，验证 Loss 为 **3.2599 → 18.5658**。训练 Accuracy 为 0.8995 → 0.9914，验证 Accuracy 为 0.6224 → 0.6164。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 23。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6039。用所选 checkpoint 测得的窗口 Loss 为 9.9625，窗口 Accuracy 为 0.5796。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/confusion_normalized.png) |

真实 Low 中有 59/111 个试次判对（53.2%），真实 High 中有 89/145 个试次判对（61.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:30:43,489 至 2026-11-28 17:31:45,417（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 58.19 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `6c14ac2ae90ac7a37632ac347dac8f61013dd54890e05de16f7187b341e9d53a`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `1baa937aacaf09033e77bbd7ca6c1abe15fa4cb8cad25fdc6bbc651db29d5254`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-173043_dgcnn_psd_lds_subject-dependent_arousal_s43_baseline_formal_e3248fd2)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5367 ± 0.1570 | 0.6211 ± 0.1634 | 0.5454 ± 0.1698 | 0.5715 ± 0.1641 | 0.5715 ± 0.1641 | 0.6168 ± 0.2333 |
| 池化全部试次 | 0.6139 | 0.6211 | 0.6140 | 0.6138 | 0.6138 | 0.6678 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2544 → 0.0116**，验证 Loss 为 **2.9249 → 6.4888**。训练 Accuracy 为 0.9066 → 0.9986，验证 Accuracy 为 0.6087 → 0.5503。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 22。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6123。用所选 checkpoint 测得的窗口 Loss 为 4.2060，窗口 Accuracy 为 0.6232。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/confusion_normalized.png) |

真实 Low 中有 62/111 个试次判对（55.9%），真实 High 中有 97/145 个试次判对（66.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:39:42,649 至 2026-11-28 17:40:51,632（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 64.66 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `715300d7b874d39392d0dcc038f2676ab801a404ae4d0202d8202d6eb47c39f9`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `5a039d1998c53ed0a9e4e8ae5fd47717ea7bdabdb5f82e8bb05f914244fa4059`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-173942_dgcnn_psd_lds_subject-dependent_arousal_s44_baseline_formal_e133eaa3)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4607 ± 0.1626 | 0.5742 ± 0.1615 | 0.4591 ± 0.2090 | 0.4982 ± 0.1419 | 0.4982 ± 0.1419 | 0.5440 ± 0.2271 |
| 池化全部试次 | 0.5594 | 0.5742 | 0.5614 | 0.5595 | 0.5595 | 0.5989 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2210 → 0.0502**，验证 Loss 为 **2.8473 → 8.4697**。训练 Accuracy 为 0.9175 → 0.9938，验证 Accuracy 为 0.5813 → 0.5926。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 22.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6560。用所选 checkpoint 测得的窗口 Loss 为 6.1285，窗口 Accuracy 为 0.5761。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/confusion_normalized.png) |

真实 Low 中有 50/110 个试次判对（45.5%），真实 High 中有 97/146 个试次判对（66.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:48:59,452 至 2026-11-28 17:50:04,827（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 63.12 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `027685a98dcd2ad2e35826ba4520cc08c12a25cffa30037c6b05644fc3dd9ee7`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `0a49ef7005840cb3e97b138cb957d9252e46bbdfcdfa4073a024a69abc495ea4`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-174859_dgcnn_psd_lds_subject-dependent_arousal_s45_baseline_formal_e63f6bf8)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4934 ± 0.1980 | 0.5859 ± 0.2068 | 0.5011 ± 0.2252 | 0.5096 ± 0.1884 | 0.5096 ± 0.1884 | 0.5100 ± 0.2663 |
| 池化全部试次 | 0.5802 | 0.5859 | 0.5800 | 0.5806 | 0.5806 | 0.5960 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.3446 → 0.0310**，验证 Loss 为 **2.6993 → 9.3645**。训练 Accuracy 为 0.8890 → 0.9964，验证 Accuracy 为 0.6267 → 0.6120。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 15。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6542。用所选 checkpoint 测得的窗口 Loss 为 4.2872，窗口 Accuracy 为 0.5902。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/confusion_normalized.png) |

真实 Low 中有 60/111 个试次判对（54.1%），真实 High 中有 90/145 个试次判对（62.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:58:09,213 至 2026-11-28 17:59:20,487（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 67.23 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `dd986c74ba66e5f709bedffb15c1c291abe7cb6ec389081fce9fd285132e2f02`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `78afb88fd7babb721121ea0931feddafd99a657aaba9adfcc2abce746798e7aa`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-175809_dgcnn_psd_lds_subject-dependent_arousal_s46_baseline_formal_5072f77a)

</details>
