# TSception 跨被试 Valence

EXP-001 · DEAP 基准协议 v2.0（BP-001） · Raw EEG · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

## 有效训练配置

| 设置 | 实际取值 |
| --- | --- |
| 输入 | `(B, 32, 128) float32` |
| 参数量 | 12,563 |
| 模型参数 | `{"dropout": 0.5, "hidden_size": 32, "spatial_filters": 15, "temporal_filters": 15}` |
| 设备与 CPU 线程 | `cuda`，4 线程 |
| 优化器与训练预算 | AdamW，30 epoch，batch 64 |
| 学习率与 weight decay | 0.001 / 0.0001 |
| 梯度裁剪与显式参数范数惩罚 | 1 / 0 |
| 早停耐心、调度耐心、训练噪声 | 0 / 0 / 0 |

划分先于窗口生成。训练集拟合标准化参数，验证和测试复用该参数。测试每个试次的 60 个窗口由所选 checkpoint 推理，随后聚合为一个试次预测。 [DEAP 基准协议 v2.0](../../../../01_benchmark/03_1_emotion.md)

## 五个种子的测试结果

五种子的试次级 Macro-F1 为 **0.4285 ± 0.0278**，Accuracy 为 **0.5275 ± 0.0246**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.4543 | 0.5292 | 0.5359 | 0.5831 | 87.87 |
| [43](#seed-43) | 6 | 0.4219 | 0.4917 | 0.5065 | 0.5637 | 85.05 |
| [44](#seed-44) | 6 | 0.4258 | 0.5500 | 0.5187 | 0.5398 | 90.54 |
| [45](#seed-45) | 6 | 0.3868 | 0.5167 | 0.4995 | 0.5481 | 98.41 |
| [46](#seed-46) | 6 | 0.4538 | 0.5500 | 0.5385 | 0.4917 | 92.91 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4543 ± 0.1273 | 0.5292 ± 0.1308 | 0.5153 ± 0.1748 | 0.5359 ± 0.0504 | 0.5359 ± 0.0504 | 0.5831 ± 0.0893 |
| 池化全部试次 | 0.5255 | 0.5292 | 0.5337 | 0.5353 | 0.5353 | 0.5497 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6766 → 0.2504**，验证 Loss 为 **0.7179 → 1.9892**。训练 Accuracy 为 0.5703 → 0.8954，验证 Accuracy 为 0.5523 → 0.4877。

验证集选中第 11 个 epoch。该轮的验证试次 Macro-F1 为 0.5624。用所选 checkpoint 测得的窗口 Loss 为 1.2407，窗口 Accuracy 为 0.5130。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/confusion_normalized.png) |

真实 Low 中有 53/94 个试次判对（56.4%），真实 High 中有 74/146 个试次判对（50.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 15:58:45,109 至 2026-11-28 16:00:16,711（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 87.87 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `2c81782b66b4cb024d9ad1441119c15491b6a13cc74994142b38fbb984c5d5d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c15c7395d16b87760f0c07359d79d7f54ddb7946cd52a2d58c1056a49cc88759`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --experiment tsception --protocol subject-independent --task valence --variant baseline --seed 42 --output-root /home/yanghao/EEG-Mamba/runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s04, s05, s08, s09, s14, s15, s18, s19, s21, s22, s24, s25, s28, s29, s30, s31, s32 | 20 | 800 |
| 验证集 | s07, s10, s13, s17, s20, s23 | 6 | 240 |
| 测试集 | s06, s11, s12, s16, s26, s27 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-155845_tsception_subject-independent_valence_s42_baseline_formal_9f72b067)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4219 ± 0.1025 | 0.4917 ± 0.0683 | 0.4135 ± 0.1580 | 0.5065 ± 0.0846 | 0.5065 ± 0.0846 | 0.5637 ± 0.0877 |
| 池化全部试次 | 0.4740 | 0.4917 | 0.4751 | 0.4762 | 0.4762 | 0.4677 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6649 → 0.2250**，验证 Loss 为 **0.9183 → 2.6868**。训练 Accuracy 为 0.5962 → 0.9060，验证 Accuracy 为 0.5333 → 0.5010。

验证集选中第 4 个 epoch。该轮的验证试次 Macro-F1 为 0.5089。用所选 checkpoint 测得的窗口 Loss 为 1.1646，窗口 Accuracy 为 0.4923。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/confusion_normalized.png) |

真实 Low 中有 37/105 个试次判对（35.2%），真实 High 中有 81/135 个试次判对（60.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:02:44,896 至 2026-11-28 18:04:14,982（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 85.05 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `b17d0dbca2a683b6462145731f030348472edbbcdff882281c18675a69e95f0b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `4c32ca424a67b1850fc6e6d3f339950fa870add71aed9c3f727f7dc0b52108f8`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-180244_tsception_subject-independent_valence_s43_baseline_formal_68c4ee93)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4258 ± 0.0996 | 0.5500 ± 0.0652 | 0.4166 ± 0.1791 | 0.5187 ± 0.0360 | 0.5187 ± 0.0360 | 0.5398 ± 0.0844 |
| 池化全部试次 | 0.4872 | 0.5500 | 0.5276 | 0.5182 | 0.5182 | 0.4901 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6715 → 0.2586**，验证 Loss 为 **0.7808 → 2.2077**。训练 Accuracy 为 0.5849 → 0.8904，验证 Accuracy 为 0.5408 → 0.5024。

验证集选中第 22 个 epoch。该轮的验证试次 Macro-F1 为 0.5189。用所选 checkpoint 测得的窗口 Loss 为 2.3687，窗口 Accuracy 为 0.5274。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/confusion_normalized.png) |

真实 Low 中有 24/107 个试次判对（22.4%），真实 High 中有 108/133 个试次判对（81.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:11:33,057 至 2026-11-28 18:13:10,016（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 90.54 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `573a291b8c48f4e69adcaae2b6638da2099133b196a6bbafeb519269a002a7d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c7659049e915e38ce2d6753b97acd4eeefb2cfa92792ea13fd264559da9fd030`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-181133_tsception_subject-independent_valence_s44_baseline_formal_985ae8e3)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3868 ± 0.0749 | 0.5167 ± 0.1329 | 0.3955 ± 0.1688 | 0.4995 ± 0.0410 | 0.4995 ± 0.0410 | 0.5481 ± 0.1352 |
| 池化全部试次 | 0.5079 | 0.5167 | 0.5082 | 0.5083 | 0.5083 | 0.4949 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6636 → 0.2557**，验证 Loss 为 **0.7895 → 1.7924**。训练 Accuracy 为 0.5983 → 0.8917，验证 Accuracy 为 0.4969 → 0.4916。

验证集选中第 13 个 epoch。该轮的验证试次 Macro-F1 为 0.5240。用所选 checkpoint 测得的窗口 Loss 为 2.4102，窗口 Accuracy 为 0.5074。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/confusion_normalized.png) |

真实 Low 中有 46/101 个试次判对（45.5%），真实 High 中有 78/139 个试次判对（56.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:34:41,811 至 2026-11-28 18:36:27,866（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 98.41 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `8d8cb826f17bdb4992bd5e545ec9a3546b7f25c6f3114acccb591406e1c9429c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `43d1a6569cb4b0996c939ba18f60e398f58c66685a6a82c13bd598fed3ebdc04`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-183441_tsception_subject-independent_valence_s45_baseline_formal_9eee1b45)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4538 ± 0.0812 | 0.5500 ± 0.0612 | 0.5987 ± 0.1974 | 0.5385 ± 0.0317 | 0.5385 ± 0.0317 | 0.4917 ± 0.0728 |
| 池化全部试次 | 0.5485 | 0.5500 | 0.5568 | 0.5553 | 0.5553 | 0.5334 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6741 → 0.2523**，验证 Loss 为 **0.7800 → 2.2881**。训练 Accuracy 为 0.5733 → 0.8931，验证 Accuracy 为 0.5897 → 0.5306。

验证集选中第 19 个 epoch。该轮的验证试次 Macro-F1 为 0.5613。用所选 checkpoint 测得的窗口 Loss 为 1.8938，窗口 Accuracy 为 0.5285。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/confusion_normalized.png) |

真实 Low 中有 59/127 个试次判对（46.5%），真实 High 中有 73/113 个试次判对（64.6%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:43:46,414 至 2026-11-28 18:45:24,954（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 92.91 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c8d669ad9a66409aabc148fdb96b52f0e9ae8d52a1bb06c1a8c9ce62a9d7c1d5`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `41268bb68c44a71477d36d283a9642fe4007fe1d36ed9afbe2f1bad4099555d4`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-184346_tsception_subject-independent_valence_s46_baseline_formal_3d663dc7)

</details>
