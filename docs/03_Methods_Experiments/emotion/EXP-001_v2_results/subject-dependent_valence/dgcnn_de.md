# DGCNN + DE 被试内 Valence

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

五种子的试次级 Macro-F1 为 **0.5436 ± 0.0274**，Accuracy 为 **0.6156 ± 0.0202**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.5354 | 0.6016 | 0.5687 | 0.6042 | 84.50 |
| [43](#seed-43) | 32 | 0.5056 | 0.5938 | 0.5417 | 0.5499 | 92.76 |
| [44](#seed-44) | 32 | 0.5514 | 0.6328 | 0.5945 | 0.6185 | 91.70 |
| [45](#seed-45) | 32 | 0.5443 | 0.6094 | 0.5831 | 0.6380 | 94.16 |
| [46](#seed-46) | 32 | 0.5813 | 0.6406 | 0.6086 | 0.5831 | 97.46 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5354 ± 0.1857 | 0.6016 ± 0.1693 | 0.5503 ± 0.2158 | 0.5687 ± 0.1704 | 0.5687 ± 0.1704 | 0.6042 ± 0.1974 |
| 池化全部试次 | 0.5960 | 0.6016 | 0.5969 | 0.5958 | 0.5958 | 0.6455 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.8701 → 0.2488**，验证 Loss 为 **1.0990 → 1.1501**。训练 Accuracy 为 0.6727 → 0.8962，验证 Accuracy 为 0.5745 → 0.5799。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–25，中位数为 9.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6821。用所选 checkpoint 测得的窗口 Loss 为 1.0631，窗口 Accuracy 为 0.5792。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/confusion_normalized.png) |

真实 Low 中有 62/116 个试次判对（53.4%），真实 High 中有 92/140 个试次判对（65.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:30:22,440 至 2026-11-28 16:31:54,045（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 84.50 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `5de505f35474384010a37739ea79ea2adc6a4f26dfa1f0f2c98a4a3c847838fc`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `2d0c51508c0ed8cc099ae2d27a638250e1936c4470367bd5f5aa34ee60f2f63e`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment dgcnn_de_lds cdcn dgcnn_psd dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-163022_dgcnn_de_subject-dependent_valence_s42_baseline_formal_b03b9960)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5056 ± 0.1995 | 0.5938 ± 0.1824 | 0.5053 ± 0.2361 | 0.5417 ± 0.1808 | 0.5417 ± 0.1808 | 0.5499 ± 0.2123 |
| 池化全部试次 | 0.5836 | 0.5938 | 0.5856 | 0.5835 | 0.5835 | 0.5985 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.9145 → 0.2384**，验证 Loss 为 **1.3655 → 1.3299**。训练 Accuracy 为 0.6805 → 0.9007，验证 Accuracy 为 0.5725 → 0.5569。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–20，中位数为 7。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6865。用所选 checkpoint 测得的窗口 Loss 为 1.2003，窗口 Accuracy 为 0.5637。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/confusion_normalized.png) |

真实 Low 中有 56/113 个试次判对（49.6%），真实 High 中有 96/143 个试次判对（67.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:44:15,730 至 2026-11-28 16:45:55,300（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 92.76 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2b2589f5a44e51476d2fd39dbb6109538daadf10005130786c5b34d4ba2cf503`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `8871ed22bcd5ccab5cf41864f9b2808e68411f775872a7db4d3ad88512c06efb`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-164415_dgcnn_de_subject-dependent_valence_s43_baseline_formal_e6c13dca)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5514 ± 0.1899 | 0.6328 ± 0.1553 | 0.5672 ± 0.2359 | 0.5945 ± 0.1592 | 0.5945 ± 0.1592 | 0.6185 ± 0.2376 |
| 池化全部试次 | 0.6245 | 0.6328 | 0.6253 | 0.6241 | 0.6241 | 0.6378 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.8501 → 0.2484**，验证 Loss 为 **1.2302 → 1.3415**。训练 Accuracy 为 0.6786 → 0.8969，验证 Accuracy 为 0.5566 → 0.5546。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–24，中位数为 8。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6737。用所选 checkpoint 测得的窗口 Loss 为 1.1372，窗口 Accuracy 为 0.5881。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/confusion_normalized.png) |

真实 Low 中有 62/111 个试次判对（55.9%），真实 High 中有 100/145 个试次判对（69.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:53:10,186 至 2026-11-28 16:54:47,554（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 91.70 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2e0add71aa764ebfca56b5bd8c14c4eef1518d9c7d84dc69d241af051412d9ec`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `d30d53655d913901a3d7c8f169d397e9e783d41dd4377c524fb831f799f6b9ba`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-165310_dgcnn_de_subject-dependent_valence_s44_baseline_formal_74a94ec2)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5443 ± 0.1714 | 0.6094 ± 0.1446 | 0.5848 ± 0.2269 | 0.5831 ± 0.1514 | 0.5831 ± 0.1514 | 0.6380 ± 0.2200 |
| 池化全部试次 | 0.5986 | 0.6094 | 0.6008 | 0.5982 | 0.5982 | 0.6447 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.8178 → 0.2408**，验证 Loss 为 **1.2382 → 1.3485**。训练 Accuracy 为 0.6867 → 0.9011，验证 Accuracy 为 0.5803 → 0.5771。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–24，中位数为 11。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6914。用所选 checkpoint 测得的窗口 Loss 为 1.1085，窗口 Accuracy 为 0.5817。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/confusion_normalized.png) |

真实 Low 中有 57/112 个试次判对（50.9%），真实 High 中有 99/144 个试次判对（68.8%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:02:14,446 至 2026-11-28 17:03:54,710（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 94.16 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `7bab2b28992a7a8f14e62e8c70c2012f3d882ac8ef5df8b78ecb08ae4d3ca1a4`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `1b5b8fa5a32e9f0c45dc5dceb4aacc9028a93a929e4099b75e803d318af79842`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-170214_dgcnn_de_subject-dependent_valence_s45_baseline_formal_aa8cb154)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5813 ± 0.1644 | 0.6406 ± 0.1411 | 0.6086 ± 0.1984 | 0.6086 ± 0.1475 | 0.6086 ± 0.1475 | 0.5831 ± 0.2477 |
| 池化全部试次 | 0.6369 | 0.6406 | 0.6384 | 0.6366 | 0.6366 | 0.6439 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.9075 → 0.2360**，验证 Loss 为 **1.3003 → 1.3998**。训练 Accuracy 为 0.6779 → 0.9037，验证 Accuracy 为 0.5561 → 0.5578。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 8.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6408。用所选 checkpoint 测得的窗口 Loss 为 1.0786，窗口 Accuracy 为 0.5834。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/confusion_normalized.png) |

真实 Low 中有 69/119 个试次判对（58.0%），真实 High 中有 95/137 个试次判对（69.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:11:02,736 至 2026-11-28 17:12:46,953（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 97.46 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `ae3e1c26877c8bbd95b626941fd365da6c7e15c4532cc225ee43736d11798591`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `a019efbb79e404addd8eaff28756d4c248ece673becfd04f5d239d545ffe3552`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-171102_dgcnn_de_subject-dependent_valence_s46_baseline_formal_615eff0e)

</details>
