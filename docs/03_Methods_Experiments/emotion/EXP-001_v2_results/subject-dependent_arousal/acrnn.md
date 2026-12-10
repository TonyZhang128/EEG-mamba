# ACRNN 被试内 Arousal

EXP-001 · DEAP 基准协议 v2.0（BP-001） · Raw EEG · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

## 有效训练配置

| 设置 | 实际取值 |
| --- | --- |
| 输入 | `(B, 32, 128) float32` |
| 参数量 | 135,705 |
| 模型参数 | `{"attention_size": 15, "dropout": 0.5, "filters": 40, "hidden_size": 64, "num_layers": 2}` |
| 设备与 CPU 线程 | `cuda`，4 线程 |
| 优化器与训练预算 | AdamW，30 epoch，batch 64 |
| 学习率与 weight decay | 0.001 / 0.0001 |
| 梯度裁剪与显式参数范数惩罚 | 1 / 0 |
| 早停耐心、调度耐心、训练噪声 | 0 / 0 / 0 |

划分先于窗口生成。训练集拟合标准化参数，验证和测试复用该参数。测试每个试次的 60 个窗口由所选 checkpoint 推理，随后聚合为一个试次预测。 [DEAP 基准协议 v2.0](../../../../01_benchmark/03_1_emotion.md)

## 五个种子的测试结果

五种子的试次级 Macro-F1 为 **0.3990 ± 0.0173**，Accuracy 为 **0.6039 ± 0.0200**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.3853 | 0.5938 | 0.4750 | 0.5295 | 109.62 |
| [43](#seed-43) | 32 | 0.4145 | 0.6289 | 0.4982 | 0.4236 | 98.63 |
| [44](#seed-44) | 32 | 0.4209 | 0.6211 | 0.4935 | 0.5092 | 100.73 |
| [45](#seed-45) | 32 | 0.3888 | 0.5820 | 0.4786 | 0.4898 | 98.88 |
| [46](#seed-46) | 32 | 0.3856 | 0.5938 | 0.4789 | 0.4904 | 104.19 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3853 ± 0.1002 | 0.5938 ± 0.1824 | 0.3365 ± 0.1124 | 0.4750 ± 0.0973 | 0.4750 ± 0.0973 | 0.5295 ± 0.2776 |
| 池化全部试次 | 0.5789 | 0.5938 | 0.5825 | 0.5791 | 0.5791 | 0.6479 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6967 → 0.5287**，验证 Loss 为 **0.6933 → 0.6512**。训练 Accuracy 为 0.4219 → 0.7525，验证 Accuracy 为 0.4219 → 0.6244。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 20。所选 checkpoint 的验证试次 Macro-F1 平均为 0.4670。用所选 checkpoint 测得的窗口 Loss 为 0.6557，窗口 Accuracy 为 0.5902。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/confusion_normalized.png) |

真实 Low 中有 52/111 个试次判对（46.8%），真实 High 中有 100/145 个试次判对（69.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:19:50,993 至 2026-11-28 17:21:41,309（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 109.62 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `c9d00b08c2b9d151dfe01b97632c566eeeb3abd457823a14714cb5edc26328c0`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `23c82fa7021cf7fd9ce0c2b25175934bd7f970d559fd296c57cb08ede7e3b0ad`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-171950_acrnn_subject-dependent_arousal_s42_baseline_formal_8548a840)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4145 ± 0.1335 | 0.6289 ± 0.1753 | 0.3649 ± 0.1539 | 0.4982 ± 0.1091 | 0.4982 ± 0.1091 | 0.4236 ± 0.2844 |
| 池化全部试次 | 0.6081 | 0.6289 | 0.6200 | 0.6090 | 0.6090 | 0.6600 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6957 → 0.5402**，验证 Loss 为 **0.6927 → 0.6486**。训练 Accuracy 为 0.4219 → 0.7379，验证 Accuracy 为 0.4219 → 0.6313。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 21。所选 checkpoint 的验证试次 Macro-F1 平均为 0.4768。用所选 checkpoint 测得的窗口 Loss 为 0.6437，窗口 Accuracy 为 0.6113。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/confusion_normalized.png) |

真实 Low 中有 51/111 个试次判对（45.9%），真实 High 中有 110/145 个试次判对（75.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:29:00,045 至 2026-11-28 17:30:43,487（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 98.63 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `6c14ac2ae90ac7a37632ac347dac8f61013dd54890e05de16f7187b341e9d53a`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `4c927f2b8c6326d2f548abcd7b57b9b2ce36f5ad817f91d0375617429f55904c`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-172900_acrnn_subject-dependent_arousal_s43_baseline_formal_703b8c7f)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4209 ± 0.1103 | 0.6211 ± 0.1695 | 0.3933 ± 0.1634 | 0.4935 ± 0.0952 | 0.4935 ± 0.0952 | 0.5092 ± 0.2465 |
| 池化全部试次 | 0.5950 | 0.6211 | 0.6119 | 0.5979 | 0.5979 | 0.6830 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6869 → 0.5354**，验证 Loss 为 **0.6842 → 0.6623**。训练 Accuracy 为 0.5819 → 0.7375，验证 Accuracy 为 0.6133 → 0.6061。

32 名被试分别选取 checkpoint，所选 epoch 范围为 3–30，中位数为 22。所选 checkpoint 的验证试次 Macro-F1 平均为 0.4829。用所选 checkpoint 测得的窗口 Loss 为 0.6351，窗口 Accuracy 为 0.6221。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/confusion_normalized.png) |

真实 Low 中有 47/111 个试次判对（42.3%），真实 High 中有 112/145 个试次判对（77.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:37:57,895 至 2026-11-28 17:39:42,646（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 100.73 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `715300d7b874d39392d0dcc038f2676ab801a404ae4d0202d8202d6eb47c39f9`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `935a20685ae28b915c99208c0f16187c99f1d23426283b521d9fb0f164e40081`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-173757_acrnn_subject-dependent_arousal_s44_baseline_formal_ef047614)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3888 ± 0.0887 | 0.5820 ± 0.1575 | 0.3550 ± 0.1440 | 0.4786 ± 0.0885 | 0.4786 ± 0.0885 | 0.4898 ± 0.2769 |
| 池化全部试次 | 0.5687 | 0.5820 | 0.5703 | 0.5686 | 0.5686 | 0.6400 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6979 → 0.5358**，验证 Loss 为 **0.6922 → 0.6498**。训练 Accuracy 为 0.4167 → 0.7484，验证 Accuracy 为 0.4414 → 0.6202。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 21。所选 checkpoint 的验证试次 Macro-F1 平均为 0.4855。用所选 checkpoint 测得的窗口 Loss 为 0.6596，窗口 Accuracy 为 0.5868。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/confusion_normalized.png) |

真实 Low 中有 52/110 个试次判对（47.3%），真实 High 中有 97/146 个试次判对（66.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:47:12,851 至 2026-11-28 17:48:59,451（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 98.88 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `027685a98dcd2ad2e35826ba4520cc08c12a25cffa30037c6b05644fc3dd9ee7`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `0862c6cf62dfdd61f46722f531016c2e88c0f2f8acf3d525847402af33981373`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-174712_acrnn_subject-dependent_arousal_s45_baseline_formal_67cf55fb)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3856 ± 0.1229 | 0.5938 ± 0.1905 | 0.3346 ± 0.1417 | 0.4789 ± 0.1198 | 0.4789 ± 0.1198 | 0.4904 ± 0.2782 |
| 池化全部试次 | 0.5776 | 0.5938 | 0.5821 | 0.5780 | 0.5780 | 0.6677 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6985 → 0.5378**，验证 Loss 为 **0.6947 → 0.6451**。训练 Accuracy 为 0.4219 → 0.7475，验证 Accuracy 为 0.4219 → 0.6247。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 24。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5162。用所选 checkpoint 测得的窗口 Loss 为 0.6474，窗口 Accuracy 为 0.5970。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/confusion_normalized.png) |

真实 Low 中有 51/111 个试次判对（45.9%），真实 High 中有 101/145 个试次判对（69.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:56:18,808 至 2026-11-28 17:58:09,211（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 104.19 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `dd986c74ba66e5f709bedffb15c1c291abe7cb6ec389081fce9fd285132e2f02`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `f72406f49728dd3f32027b0d2509c88bbb6d82944267c92e354ecaf565f34cc3`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-175618_acrnn_subject-dependent_arousal_s46_baseline_formal_578d9ed3)

</details>
