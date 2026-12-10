# DGCNN + PSD 跨被试 Valence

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

五种子的试次级 Macro-F1 为 **0.3673 ± 0.0332**，Accuracy 为 **0.5067 ± 0.0525**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.4058 | 0.5583 | 0.5027 | 0.5118 | 74.43 |
| [43](#seed-43) | 6 | 0.3213 | 0.4458 | 0.4951 | 0.5399 | 70.17 |
| [44](#seed-44) | 6 | 0.3759 | 0.5375 | 0.5027 | 0.5124 | 80.29 |
| [45](#seed-45) | 6 | 0.3857 | 0.5375 | 0.5017 | 0.4794 | 75.09 |
| [46](#seed-46) | 6 | 0.3476 | 0.4542 | 0.4771 | 0.4522 | 74.93 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4058 ± 0.1115 | 0.5583 ± 0.1722 | 0.3939 ± 0.1817 | 0.5027 ± 0.0383 | 0.5027 ± 0.0383 | 0.5118 ± 0.0689 |
| 池化全部试次 | 0.4933 | 0.5583 | 0.5056 | 0.5044 | 0.5044 | 0.4834 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7249 → 0.6593**，验证 Loss 为 **0.6993 → 0.7263**。训练 Accuracy 为 0.5593 → 0.6038，验证 Accuracy 为 0.5360 → 0.5569。

验证集选中第 16 个 epoch。该轮的验证试次 Macro-F1 为 0.5647。用所选 checkpoint 测得的窗口 Loss 为 0.7113，窗口 Accuracy 为 0.5240。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/confusion_normalized.png) |

真实 Low 中有 24/94 个试次判对（25.5%），真实 High 中有 110/146 个试次判对（75.3%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:33:42,220 至 2026-11-28 16:35:00,985（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 74.43 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `2c81782b66b4cb024d9ad1441119c15491b6a13cc74994142b38fbb984c5d5d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `252dff8b44e2af127f11bdc6fbfbf7542ce319e655f9be37ae810acebd9046b0`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-163342_dgcnn_psd_subject-independent_valence_s42_baseline_formal_ef87ed6d)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3213 ± 0.0845 | 0.4458 ± 0.1198 | 0.2615 ± 0.1249 | 0.4951 ± 0.0088 | 0.4951 ± 0.0088 | 0.5399 ± 0.1287 |
| 池化全部试次 | 0.4416 | 0.4458 | 0.4426 | 0.4418 | 0.4418 | 0.4131 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7228 → 0.6415**，验证 Loss 为 **0.7212 → 0.7600**。训练 Accuracy 为 0.5861 → 0.6328，验证 Accuracy 为 0.5378 → 0.5044。

验证集选中第 9 个 epoch。该轮的验证试次 Macro-F1 为 0.5022。用所选 checkpoint 测得的窗口 Loss 为 0.8189，窗口 Accuracy 为 0.4410。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/confusion_normalized.png) |

真实 Low 中有 43/105 个试次判对（41.0%），真实 High 中有 64/135 个试次判对（47.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:04:14,984 至 2026-11-28 18:05:31,641（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 70.17 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `b17d0dbca2a683b6462145731f030348472edbbcdff882281c18675a69e95f0b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `8412156795e938ae1a3c3424ff0b053cf538676c7f63976f79b7f452baeb01b6`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-180414_dgcnn_psd_subject-independent_valence_s43_baseline_formal_959e4dc9)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3759 ± 0.0425 | 0.5375 ± 0.0685 | 0.4222 ± 0.1971 | 0.5027 ± 0.0117 | 0.5027 ± 0.0117 | 0.5124 ± 0.1074 |
| 池化全部试次 | 0.4558 | 0.5375 | 0.5025 | 0.5014 | 0.5014 | 0.5071 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7212 → 0.6456**，验证 Loss 为 **0.6851 → 0.7265**。训练 Accuracy 为 0.5759 → 0.6248，验证 Accuracy 为 0.5627 → 0.5254。

验证集选中第 1 个 epoch。该轮的验证试次 Macro-F1 为 0.5417。用所选 checkpoint 测得的窗口 Loss 为 0.6958，窗口 Accuracy 为 0.5215。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/confusion_normalized.png) |

真实 Low 中有 18/107 个试次判对（16.8%），真实 High 中有 111/133 个试次判对（83.5%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:13:10,018 至 2026-11-28 18:28:55,781（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 80.29 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `573a291b8c48f4e69adcaae2b6638da2099133b196a6bbafeb519269a002a7d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `75c5a2214ef6fde6cc20f149441450ddf361e55dc87ba13de5bd802f695027dc`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-181310_dgcnn_psd_subject-independent_valence_s44_baseline_formal_311c001c)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3857 ± 0.0664 | 0.5375 ± 0.0666 | 0.3455 ± 0.1238 | 0.5017 ± 0.0078 | 0.5017 ± 0.0078 | 0.4794 ± 0.0777 |
| 池化全部试次 | 0.3997 | 0.5375 | 0.4282 | 0.4735 | 0.4735 | 0.4198 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7202 → 0.6417**，验证 Loss 为 **0.7000 → 0.7214**。训练 Accuracy 为 0.5781 → 0.6292，验证 Accuracy 为 0.4992 → 0.5141。

验证集选中第 28 个 epoch。该轮的验证试次 Macro-F1 为 0.5429。用所选 checkpoint 测得的窗口 Loss 为 0.7517，窗口 Accuracy 为 0.5375。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/confusion_normalized.png) |

真实 Low 中有 7/101 个试次判对（6.9%），真实 High 中有 122/139 个试次判对（87.8%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:36:27,869 至 2026-11-28 18:37:46,857（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 75.09 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `8d8cb826f17bdb4992bd5e545ec9a3546b7f25c6f3114acccb591406e1c9429c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `3c40d9ef01f032e00e7c0236a3008890c35028c5ded88d840c52456f776d39a5`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-183627_dgcnn_psd_subject-independent_valence_s45_baseline_formal_2c9a4cc5)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3476 ± 0.0723 | 0.4542 ± 0.0510 | 0.3026 ± 0.1169 | 0.4771 ± 0.0313 | 0.4771 ± 0.0313 | 0.4522 ± 0.1694 |
| 池化全部试次 | 0.4284 | 0.4542 | 0.4586 | 0.4682 | 0.4682 | 0.4640 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.7401 → 0.6583**，验证 Loss 为 **0.7225 → 0.7596**。训练 Accuracy 为 0.5643 → 0.6072，验证 Accuracy 为 0.5356 → 0.5376。

验证集选中第 28 个 epoch。该轮的验证试次 Macro-F1 为 0.4376。用所选 checkpoint 测得的窗口 Loss 为 0.8272，窗口 Accuracy 为 0.4606。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/confusion_normalized.png) |

真实 Low 中有 29/127 个试次判对（22.8%），真实 High 中有 80/113 个试次判对（70.8%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:45:24,956 至 2026-11-28 18:46:43,619（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 74.93 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c8d669ad9a66409aabc148fdb96b52f0e9ae8d52a1bb06c1a8c9ce62a9d7c1d5`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `ff708419c8fdac03c5fc41277e945f2ab16a3f75a0c51eb31cd971b249b0500e`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-184524_dgcnn_psd_subject-independent_valence_s46_baseline_formal_e0bc6d86)

</details>
