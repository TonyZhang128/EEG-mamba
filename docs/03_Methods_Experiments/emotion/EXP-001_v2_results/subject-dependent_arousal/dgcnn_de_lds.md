# DGCNN + DE-LDS 被试内 Arousal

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

五种子的试次级 Macro-F1 为 **0.5179 ± 0.0425**，Accuracy 为 **0.6062 ± 0.0340**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.5630 | 0.6523 | 0.5781 | 0.5415 | 140.60 |
| [43](#seed-43) | 32 | 0.5263 | 0.6133 | 0.5477 | 0.5652 | 144.85 |
| [44](#seed-44) | 32 | 0.5405 | 0.6172 | 0.5716 | 0.5532 | 137.41 |
| [45](#seed-45) | 32 | 0.5093 | 0.5859 | 0.5310 | 0.5354 | 138.05 |
| [46](#seed-46) | 32 | 0.4505 | 0.5625 | 0.4775 | 0.5497 | 136.75 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5630 ± 0.1990 | 0.6523 ± 0.1871 | 0.5826 ± 0.2275 | 0.5781 ± 0.1971 | 0.5781 ± 0.1971 | 0.5415 ± 0.2579 |
| 池化全部试次 | 0.6449 | 0.6523 | 0.6455 | 0.6445 | 0.6445 | 0.6547 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2834 → 0.0518**，验证 Loss 为 **2.6951 → 6.2734**。训练 Accuracy 为 0.8942 → 0.9951，验证 Accuracy 为 0.5963 → 0.5654。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 18。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6040。用所选 checkpoint 测得的窗口 Loss 为 3.3367，窗口 Accuracy 为 0.6480。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/confusion_normalized.png) |

真实 Low 中有 65/111 个试次判对（58.6%），真实 High 中有 102/145 个试次判对（70.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:13:35,419 至 2026-11-28 17:16:02,453（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 140.60 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `c9d00b08c2b9d151dfe01b97632c566eeeb3abd457823a14714cb5edc26328c0`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6f7eeea2a45670c3706ce05bcfaf0603bfb066cc45304d834b0e9ded214335fe`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-171335_dgcnn_de_lds_subject-dependent_arousal_s42_baseline_formal_7bf5f739)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5263 ± 0.1629 | 0.6133 ± 0.1834 | 0.5552 ± 0.1943 | 0.5477 ± 0.1658 | 0.5477 ± 0.1658 | 0.5652 ± 0.2717 |
| 池化全部试次 | 0.6083 | 0.6133 | 0.6080 | 0.6090 | 0.6090 | 0.6269 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.3032 → 0.0779**，验证 Loss 为 **3.4667 → 11.2957**。训练 Accuracy 为 0.8966 → 0.9959，验证 Accuracy 为 0.6206 → 0.6215。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 20.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6132。用所选 checkpoint 测得的窗口 Loss 为 5.3418，窗口 Accuracy 为 0.6071。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/confusion_normalized.png) |

真实 Low 中有 64/111 个试次判对（57.7%），真实 High 中有 93/145 个试次判对（64.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:23:00,603 至 2026-11-28 17:25:26,076（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 144.85 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `6c14ac2ae90ac7a37632ac347dac8f61013dd54890e05de16f7187b341e9d53a`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `78e61ebf062647a97c4881755ca8f58911fa43fd0178aefab375b879903f4169`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-172300_dgcnn_de_lds_subject-dependent_arousal_s43_baseline_formal_34edc8ec)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5405 ± 0.1988 | 0.6172 ± 0.1956 | 0.5695 ± 0.2197 | 0.5716 ± 0.1979 | 0.5716 ± 0.1979 | 0.5532 ± 0.2147 |
| 池化全部试次 | 0.6086 | 0.6172 | 0.6092 | 0.6082 | 0.6082 | 0.6356 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2595 → 0.0405**，验证 Loss 为 **3.0186 → 8.3067**。训练 Accuracy 为 0.9038 → 0.9965，验证 Accuracy 为 0.6203 → 0.5930。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 19.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6419。用所选 checkpoint 测得的窗口 Loss 为 2.5526，窗口 Accuracy 为 0.6159。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/confusion_normalized.png) |

真实 Low 中有 60/111 个试次判对（54.1%），真实 High 中有 98/145 个试次判对（67.6%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:31:51,221 至 2026-11-28 17:34:16,682（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 137.41 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `715300d7b874d39392d0dcc038f2676ab801a404ae4d0202d8202d6eb47c39f9`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `aab3681b5b31c71a5bb9cb22c445f83807c456c442e2cb83b3e27416049e4d60`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-173151_dgcnn_de_lds_subject-dependent_arousal_s44_baseline_formal_cd866718)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5093 ± 0.1728 | 0.5859 ± 0.1601 | 0.5389 ± 0.2071 | 0.5310 ± 0.1690 | 0.5310 ± 0.1690 | 0.5354 ± 0.2367 |
| 池化全部试次 | 0.5776 | 0.5859 | 0.5776 | 0.5776 | 0.5776 | 0.6052 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.2307 → 0.0922**，验证 Loss 为 **2.9302 → 5.5885**。训练 Accuracy 为 0.9125 → 0.9920，验证 Accuracy 为 0.6072 → 0.5781。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 20。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6422。用所选 checkpoint 测得的窗口 Loss 为 3.9554，窗口 Accuracy 为 0.5856。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/confusion_normalized.png) |

真实 Low 中有 57/110 个试次判对（51.8%），真实 High 中有 93/146 个试次判对（63.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:40:57,540 至 2026-11-28 17:43:25,923（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 138.05 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `027685a98dcd2ad2e35826ba4520cc08c12a25cffa30037c6b05644fc3dd9ee7`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `6413480d656d204033ccc7405e39bf0fe473c4b9a6198923b23a8dfe78146af5`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-174057_dgcnn_de_lds_subject-dependent_arousal_s45_baseline_formal_0e6766cc)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4505 ± 0.1522 | 0.5625 ± 0.1878 | 0.4572 ± 0.1743 | 0.4775 ± 0.1457 | 0.4775 ± 0.1457 | 0.5497 ± 0.2595 |
| 池化全部试次 | 0.5572 | 0.5625 | 0.5572 | 0.5578 | 0.5578 | 0.6025 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.3731 → 0.0132**，验证 Loss 为 **2.3650 → 7.2417**。训练 Accuracy 为 0.8823 → 0.9986，验证 Accuracy 为 0.6562 → 0.6262。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 19。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6784。用所选 checkpoint 测得的窗口 Loss 为 3.4188，窗口 Accuracy 为 0.5621。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/confusion_normalized.png) |

真实 Low 中有 58/111 个试次判对（52.3%），真实 High 中有 86/145 个试次判对（59.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:50:12,558 至 2026-11-28 17:52:37,757（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 136.75 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `dd986c74ba66e5f709bedffb15c1c291abe7cb6ec389081fce9fd285132e2f02`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `ff3b3c904ee29f8c897084879a3899e3a72424c99c42cdac134a3029935b0d73`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-175012_dgcnn_de_lds_subject-dependent_arousal_s46_baseline_formal_629b3aad)

</details>
