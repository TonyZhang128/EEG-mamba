# CDCN + DE-LDS 跨被试 Valence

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

五种子的试次级 Macro-F1 为 **0.4693 ± 0.0347**，Accuracy 为 **0.5167 ± 0.0345**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.4491 | 0.4917 | 0.4755 | 0.4909 | 178.69 |
| [43](#seed-43) | 6 | 0.5267 | 0.5750 | 0.5565 | 0.6022 | 195.78 |
| [44](#seed-44) | 6 | 0.4374 | 0.5000 | 0.4921 | 0.4688 | 195.47 |
| [45](#seed-45) | 6 | 0.4604 | 0.5208 | 0.5127 | 0.4688 | 211.38 |
| [46](#seed-46) | 6 | 0.4728 | 0.4958 | 0.5183 | 0.4993 | 211.20 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4491 ± 0.0520 | 0.4917 ± 0.1021 | 0.4775 ± 0.0509 | 0.4755 ± 0.0514 | 0.4755 ± 0.0514 | 0.4909 ± 0.0703 |
| 池化全部试次 | 0.4825 | 0.4917 | 0.4862 | 0.4856 | 0.4856 | 0.5025 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6637 → 0.0204**，验证 Loss 为 **0.9873 → 4.2670**。训练 Accuracy 为 0.5975 → 0.9950，验证 Accuracy 为 0.5638 → 0.5361。

验证集选中第 23 个 epoch。该轮的验证试次 Macro-F1 为 0.6012。用所选 checkpoint 测得的窗口 Loss 为 4.0031，窗口 Accuracy 为 0.4931。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/confusion_normalized.png) |

真实 Low 中有 43/94 个试次判对（45.7%），真实 High 中有 75/146 个试次判对（51.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:32:00,318 至 2026-11-28 16:35:12,336（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 178.69 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `2c81782b66b4cb024d9ad1441119c15491b6a13cc74994142b38fbb984c5d5d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `b2e1576b6f73d26be580a8e68ad0ff54bfc2914ac5f60eb018fe97c8867f7b70`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment dgcnn_de_lds cdcn dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task valence --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s04, s05, s08, s09, s14, s15, s18, s19, s21, s22, s24, s25, s28, s29, s30, s31, s32 | 20 | 800 |
| 验证集 | s07, s10, s13, s17, s20, s23 | 6 | 240 |
| 测试集 | s06, s11, s12, s16, s26, s27 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-163200_cdcn_subject-independent_valence_s42_baseline_formal_90d98227)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.5267 ± 0.1193 | 0.5750 ± 0.1025 | 0.5658 ± 0.1087 | 0.5565 ± 0.0971 | 0.5565 ± 0.0971 | 0.6022 ± 0.1313 |
| 池化全部试次 | 0.5652 | 0.5750 | 0.5661 | 0.5651 | 0.5651 | 0.6014 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6445 → 0.0179**，验证 Loss 为 **0.9826 → 7.5524**。训练 Accuracy 为 0.6219 → 0.9956，验证 Accuracy 为 0.5419 → 0.5355。

验证集选中第 17 个 epoch。该轮的验证试次 Macro-F1 为 0.5731。用所选 checkpoint 测得的窗口 Loss 为 4.3272，窗口 Accuracy 为 0.5724。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/confusion_normalized.png) |

真实 Low 中有 51/105 个试次判对（48.6%），真实 High 中有 87/135 个试次判对（64.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:01:56,042 至 2026-11-28 18:05:24,971（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 195.78 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `b17d0dbca2a683b6462145731f030348472edbbcdff882281c18675a69e95f0b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `3b1abac82e0098b18fbe7c07a7814a83c9587b66c6bade6e266cdc113ad788b5`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task valence --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s03, s04, s05, s09, s10, s12, s14, s15, s16, s17, s18, s20, s22, s23, s25, s26, s27, s30, s31 | 20 | 800 |
| 验证集 | s02, s07, s11, s19, s21, s32 | 6 | 240 |
| 测试集 | s06, s08, s13, s24, s28, s29 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-180156_cdcn_subject-independent_valence_s43_baseline_formal_45e14aba)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4374 ± 0.0811 | 0.5000 ± 0.0935 | 0.5069 ± 0.1587 | 0.4921 ± 0.0922 | 0.4921 ± 0.0922 | 0.4688 ± 0.0779 |
| 池化全部试次 | 0.4983 | 0.5000 | 0.5128 | 0.5123 | 0.5123 | 0.5059 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6336 → 0.0262**，验证 Loss 为 **0.8927 → 5.1599**。训练 Accuracy 为 0.6302 → 0.9936，验证 Accuracy 为 0.5910 → 0.5510。

验证集选中第 7 个 epoch。该轮的验证试次 Macro-F1 为 0.5956。用所选 checkpoint 测得的窗口 Loss 为 4.1013，窗口 Accuracy 为 0.4978。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/confusion_normalized.png) |

真实 Low 中有 67/107 个试次判对（62.6%），真实 High 中有 53/133 个试次判对（39.8%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:10:41,157 至 2026-11-28 18:14:09,572（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 195.47 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `573a291b8c48f4e69adcaae2b6638da2099133b196a6bbafeb519269a002a7d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `b2a952cc2dd85a802b14a6cde15868b088dfa3762fb0018548506d25dde30474`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task valence --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s04, s06, s08, s09, s10, s12, s13, s17, s18, s19, s20, s22, s23, s24, s25, s26, s27, s28, s32 | 20 | 800 |
| 验证集 | s03, s05, s07, s11, s16, s29 | 6 | 240 |
| 测试集 | s02, s14, s15, s21, s30, s31 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-181041_cdcn_subject-independent_valence_s44_baseline_formal_0ced7875)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4604 ± 0.0533 | 0.5208 ± 0.1177 | 0.5510 ± 0.0943 | 0.5127 ± 0.0433 | 0.5127 ± 0.0433 | 0.4688 ± 0.0523 |
| 池化全部试次 | 0.5198 | 0.5208 | 0.5433 | 0.5417 | 0.5417 | 0.5429 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6213 → 0.0158**，验证 Loss 为 **1.1985 → 7.7176**。训练 Accuracy 为 0.6463 → 0.9959，验证 Accuracy 为 0.5302 → 0.5242。

验证集选中第 26 个 epoch。该轮的验证试次 Macro-F1 为 0.4841。用所选 checkpoint 测得的窗口 Loss 为 6.8151，窗口 Accuracy 为 0.5226。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/confusion_normalized.png) |

真实 Low 中有 68/101 个试次判对（67.3%），真实 High 中有 57/139 个试次判对（41.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:33:43,285 至 2026-11-28 18:37:24,708（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 211.38 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `8d8cb826f17bdb4992bd5e545ec9a3546b7f25c6f3114acccb591406e1c9429c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `7705ba662bdce291b33c3d5348b52e1821dac94ac15731787218ca5ae1455800`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task valence --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s04, s05, s09, s10, s11, s13, s14, s16, s18, s20, s21, s23, s24, s25, s27, s28, s30 | 20 | 800 |
| 验证集 | s07, s12, s15, s17, s19, s31 | 6 | 240 |
| 测试集 | s06, s08, s22, s26, s29, s32 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-183343_cdcn_subject-independent_valence_s45_baseline_formal_87a63d80)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4728 ± 0.0785 | 0.4958 ± 0.0660 | 0.5215 ± 0.1021 | 0.5183 ± 0.0723 | 0.5183 ± 0.0723 | 0.4993 ± 0.0918 |
| 池化全部试次 | 0.4791 | 0.4958 | 0.5097 | 0.5080 | 0.5080 | 0.4941 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6442 → 0.0159**，验证 Loss 为 **0.9733 → 5.7723**。训练 Accuracy 为 0.6186 → 0.9960，验证 Accuracy 为 0.5428 → 0.5283。

验证集选中第 16 个 epoch。该轮的验证试次 Macro-F1 为 0.5593。用所选 checkpoint 测得的窗口 Loss 为 4.8122，窗口 Accuracy 为 0.5062。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/confusion_normalized.png) |

真实 Low 中有 38/127 个试次判对（29.9%），真实 High 中有 81/113 个试次判对（71.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:42:45,943 至 2026-11-28 18:46:29,719（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 211.20 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c8d669ad9a66409aabc148fdb96b52f0e9ae8d52a1bb06c1a8c9ce62a9d7c1d5`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `b54537d19be1a284aa9dbbbcabf9ea55fc609a8d1c5caeb21c8df205a36886ff`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-independent --task valence --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s05, s08, s09, s11, s13, s17, s18, s19, s20, s21, s23, s24, s26, s28, s29, s30, s32 | 20 | 800 |
| 验证集 | s06, s07, s14, s15, s25, s27 | 6 | 240 |
| 测试集 | s04, s10, s12, s16, s22, s31 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-184245_cdcn_subject-independent_valence_s46_baseline_formal_9802f1ef)

</details>
