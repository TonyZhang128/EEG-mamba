# ACRNN 被试内 Valence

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

五种子的试次级 Macro-F1 为 **0.4451 ± 0.0206**，Accuracy 为 **0.5844 ± 0.0204**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.4586 | 0.6133 | 0.5391 | 0.5625 | 90.51 |
| [43](#seed-43) | 32 | 0.4352 | 0.5781 | 0.5130 | 0.5221 | 92.04 |
| [44](#seed-44) | 32 | 0.4651 | 0.5938 | 0.5260 | 0.5522 | 94.56 |
| [45](#seed-45) | 32 | 0.4140 | 0.5586 | 0.5089 | 0.5320 | 92.54 |
| [46](#seed-46) | 32 | 0.4525 | 0.5781 | 0.5333 | 0.5533 | 98.02 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4586 ± 0.1625 | 0.6133 ± 0.1323 | 0.4302 ± 0.2196 | 0.5391 ± 0.1234 | 0.5391 ± 0.1234 | 0.5625 ± 0.2526 |
| 池化全部试次 | 0.5884 | 0.6133 | 0.6125 | 0.5954 | 0.5954 | 0.6306 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6965 → 0.5468**，验证 Loss 为 **0.6942 → 0.6864**。训练 Accuracy 为 0.4427 → 0.7287，验证 Accuracy 为 0.4531 → 0.5709。

32 名被试分别选取 checkpoint，所选 epoch 范围为 2–30，中位数为 21.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5381。用所选 checkpoint 测得的窗口 Loss 为 0.6763，窗口 Accuracy 为 0.5848。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/confusion_normalized.png) |

真实 Low 中有 47/116 个试次判对（40.5%），真实 High 中有 110/140 个试次判对（78.6%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:00:19,822 至 2026-11-28 16:01:55,604（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 90.51 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `5de505f35474384010a37739ea79ea2adc6a4f26dfa1f0f2c98a4a3c847838fc`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `af7d3a32d1752670a623dba3dd2cf6673e6aaa3d30e94fb8ce9e153be7b7defe`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --experiment acrnn --protocol subject-dependent --task valence --variant baseline --seed 42 --output-root /home/yanghao/EEG-Mamba/runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-160019_acrnn_subject-dependent_valence_s42_baseline_formal_1b6f7b18)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4352 ± 0.1357 | 0.5781 ± 0.1411 | 0.4244 ± 0.2020 | 0.5130 ± 0.1175 | 0.5130 ± 0.1175 | 0.5221 ± 0.2167 |
| 池化全部试次 | 0.5553 | 0.5781 | 0.5659 | 0.5593 | 0.5593 | 0.5796 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6953 → 0.5609**，验证 Loss 为 **0.6941 → 0.6842**。训练 Accuracy 为 0.4505 → 0.7305，验证 Accuracy 为 0.4414 → 0.5656。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 16。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5395。用所选 checkpoint 测得的窗口 Loss 为 0.6842，窗口 Accuracy 为 0.5658。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/confusion_normalized.png) |

真实 Low 中有 45/113 个试次判对（39.8%），真实 High 中有 103/143 个试次判对（72.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:43:41,434 至 2026-11-28 16:45:19,977（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 92.04 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2b2589f5a44e51476d2fd39dbb6109538daadf10005130786c5b34d4ba2cf503`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `e9c579a6811c62037bdd8ec5db5db72f302df9cc57051da444a1da436a6bd21a`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-164341_acrnn_subject-dependent_valence_s43_baseline_formal_dd66ccb6)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4651 ± 0.1766 | 0.5938 ± 0.1680 | 0.4554 ± 0.2255 | 0.5260 ± 0.1619 | 0.5260 ± 0.1619 | 0.5522 ± 0.2596 |
| 池化全部试次 | 0.5684 | 0.5938 | 0.5803 | 0.5717 | 0.5717 | 0.5963 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6899 → 0.5524**，验证 Loss 为 **0.6884 → 0.7025**。训练 Accuracy 为 0.5498 → 0.7282，验证 Accuracy 为 0.5618 → 0.5518。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 16。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5801。用所选 checkpoint 测得的窗口 Loss 为 0.6822，窗口 Accuracy 为 0.5729。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/confusion_normalized.png) |

真实 Low 中有 45/111 个试次判对（40.5%），真实 High 中有 107/145 个试次判对（73.8%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:52:44,927 至 2026-11-28 16:54:25,030（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 94.56 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `2e0add71aa764ebfca56b5bd8c14c4eef1518d9c7d84dc69d241af051412d9ec`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `a1aa85cf7b8e4227196ac6798cdcd486eef5be1740744c688817644bba4f36b9`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-165244_acrnn_subject-dependent_valence_s44_baseline_formal_30c105f5)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4140 ± 0.1274 | 0.5586 ± 0.1346 | 0.3977 ± 0.1990 | 0.5089 ± 0.1015 | 0.5089 ± 0.1015 | 0.5320 ± 0.1935 |
| 池化全部试次 | 0.5432 | 0.5586 | 0.5462 | 0.5441 | 0.5441 | 0.5959 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6967 → 0.5480**，验证 Loss 为 **0.6943 → 0.6968**。训练 Accuracy 为 0.4466 → 0.7324，验证 Accuracy 为 0.4570 → 0.5727。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 22。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5327。用所选 checkpoint 测得的窗口 Loss 为 0.6793，窗口 Accuracy 为 0.5627。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/confusion_normalized.png) |

真实 Low 中有 48/112 个试次判对（42.9%），真实 High 中有 95/144 个试次判对（66.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:01:33,994 至 2026-11-28 17:03:12,381（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 92.54 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `7bab2b28992a7a8f14e62e8c70c2012f3d882ac8ef5df8b78ecb08ae4d3ca1a4`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `13c22bff5b3e43beaca665f2ffd033de73792151388e16b9a9eb45a9b6cf3291`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-170133_acrnn_subject-dependent_valence_s45_baseline_formal_575859c8)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4525 ± 0.1685 | 0.5781 ± 0.1446 | 0.4189 ± 0.2107 | 0.5333 ± 0.1349 | 0.5333 ± 0.1349 | 0.5533 ± 0.2538 |
| 池化全部试次 | 0.5585 | 0.5781 | 0.5750 | 0.5661 | 0.5661 | 0.6098 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6977 → 0.5476**，验证 Loss 为 **0.6964 → 0.7039**。训练 Accuracy 为 0.4440 → 0.7299，验证 Accuracy 为 0.4375 → 0.5434。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 19。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5253。用所选 checkpoint 测得的窗口 Loss 为 0.6776，窗口 Accuracy 为 0.5617。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/confusion_normalized.png) |

真实 Low 中有 47/119 个试次判对（39.5%），真实 High 中有 101/137 个试次判对（73.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:10:34,775 至 2026-11-28 17:12:18,809（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 98.02 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `ae3e1c26877c8bbd95b626941fd365da6c7e15c4532cc225ee43736d11798591`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `73277e0111093dba8217e5042827f81265eb8ead7f466b790ea23a0b164105ae`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task valence --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-171034_acrnn_subject-dependent_valence_s46_baseline_formal_d95ec359)

</details>
