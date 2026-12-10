# LSTM 跨被试 Valence

EXP-001 · DEAP 基准协议 v2.0（BP-001） · Raw EEG · 固定配置 Baseline · Seed 42–46。每个 seed 可直接查看训练曲线、混淆矩阵、逐被试柱状图和测试指标。 [本组九个配置的对照与图表](README.md) · [实验总览](../README.md)

## 有效训练配置

| 设置 | 实际取值 |
| --- | --- |
| 输入 | `(B, 32, 128) float32` |
| 参数量 | 198,818 |
| 模型参数 | `{"conv_kernel": 16, "conv_stride": 8, "d_model": 96, "dropout": 0.3, "hidden_size": 96, "num_layers": 2}` |
| 设备与 CPU 线程 | `cuda`，4 线程 |
| 优化器与训练预算 | AdamW，30 epoch，batch 64 |
| 学习率与 weight decay | 0.001 / 0.0001 |
| 梯度裁剪与显式参数范数惩罚 | 1 / 0 |
| 早停耐心、调度耐心、训练噪声 | 0 / 0 / 0 |

划分先于窗口生成。训练集拟合标准化参数，验证和测试复用该参数。测试每个试次的 60 个窗口由所选 checkpoint 推理，随后聚合为一个试次预测。 [DEAP 基准协议 v2.0](../../../../01_benchmark/03_1_emotion.md)

## 五个种子的测试结果

五种子的试次级 Macro-F1 为 **0.4002 ± 0.0469**，Accuracy 为 **0.4725 ± 0.0686**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.3186 | 0.3583 | 0.4273 | 0.4114 | 69.68 |
| [43](#seed-43) | 6 | 0.4105 | 0.4958 | 0.4980 | 0.4825 | 65.31 |
| [44](#seed-44) | 6 | 0.4214 | 0.5292 | 0.5023 | 0.5027 | 66.60 |
| [45](#seed-45) | 6 | 0.4128 | 0.4625 | 0.4825 | 0.4894 | 75.85 |
| [46](#seed-46) | 6 | 0.4379 | 0.5167 | 0.5137 | 0.4558 | 67.81 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3186 ± 0.1123 | 0.3583 ± 0.1384 | 0.3674 ± 0.1377 | 0.4273 ± 0.1189 | 0.4273 ± 0.1189 | 0.4114 ± 0.1600 |
| 池化全部试次 | 0.3582 | 0.3583 | 0.3740 | 0.3722 | 0.3722 | 0.3724 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6115 → 0.0585**，验证 Loss 为 **0.8310 → 2.5411**。训练 Accuracy 为 0.6543 → 0.9786，验证 Accuracy 为 0.5170 → 0.5279。

验证集选中第 22 个 epoch。该轮的验证试次 Macro-F1 为 0.5598。用所选 checkpoint 测得的窗口 Loss 为 3.3175，窗口 Accuracy 为 0.4482。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/confusion_normalized.png) |

真实 Low 中有 41/94 个试次判对（43.6%），真实 High 中有 45/146 个试次判对（30.8%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 15:55:55,183 至 2026-11-28 15:57:06,479（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 69.68 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `2c81782b66b4cb024d9ad1441119c15491b6a13cc74994142b38fbb984c5d5d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `70e43307a3ffa2325ff6bde630d020d0971764e936aafa53d79f5719db04dd63`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --experiment eegnet lstm --protocol subject-dependent subject-independent --task valence --seed 42 --variant baseline --output-root /home/yanghao/EEG-Mamba/runs/exp-001-v2-cuda
```

| 集合 | 被试 ID | 人数 | 试次数 |
| --- | --- | --- | --- |
| 训练集 | s01, s02, s03, s04, s05, s08, s09, s14, s15, s18, s19, s21, s22, s24, s25, s28, s29, s30, s31, s32 | 20 | 800 |
| 验证集 | s07, s10, s13, s17, s20, s23 | 6 | 240 |
| 测试集 | s06, s11, s12, s16, s26, s27 | 6 | 240 |

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-155555_lstm_subject-independent_valence_s42_baseline_formal_44bf8446)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4105 ± 0.0911 | 0.4958 ± 0.0828 | 0.4244 ± 0.1535 | 0.4980 ± 0.0632 | 0.4980 ± 0.0632 | 0.4825 ± 0.1084 |
| 池化全部试次 | 0.4273 | 0.4958 | 0.4417 | 0.4598 | 0.4598 | 0.4421 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.5831 → 0.0563**，验证 Loss 为 **0.9484 → 2.6656**。训练 Accuracy 为 0.6818 → 0.9794，验证 Accuracy 为 0.4815 → 0.5208。

验证集选中第 9 个 epoch。该轮的验证试次 Macro-F1 为 0.5055。用所选 checkpoint 测得的窗口 Loss 为 2.4181，窗口 Accuracy 为 0.5030。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/confusion_normalized.png) |

真实 Low 中有 18/105 个试次判对（17.1%），真实 High 中有 101/135 个试次判对（74.8%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:01:34,492 至 2026-11-28 18:02:44,895（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 65.31 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `b17d0dbca2a683b6462145731f030348472edbbcdff882281c18675a69e95f0b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `66e616f0d62cfe83330fda7703ee79b2ee7afa42bd998d3caa1c4b1794f68f34`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-180134_lstm_subject-independent_valence_s43_baseline_formal_7b9ec425)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4214 ± 0.0789 | 0.5292 ± 0.0828 | 0.4432 ± 0.1335 | 0.5023 ± 0.0444 | 0.5023 ± 0.0444 | 0.5027 ± 0.1064 |
| 池化全部试次 | 0.5087 | 0.5292 | 0.5142 | 0.5131 | 0.5131 | 0.5169 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.5980 → 0.0597**，验证 Loss 为 **0.8829 → 2.8345**。训练 Accuracy 为 0.6688 → 0.9783，验证 Accuracy 为 0.4968 → 0.5339。

验证集选中第 23 个 epoch。该轮的验证试次 Macro-F1 为 0.5279。用所选 checkpoint 测得的窗口 Loss 为 2.5008，窗口 Accuracy 为 0.5162。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/confusion_normalized.png) |

真实 Low 中有 39/107 个试次判对（36.4%），真实 High 中有 88/133 个试次判对（66.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:10:21,835 至 2026-11-28 18:11:33,055（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 66.60 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `573a291b8c48f4e69adcaae2b6638da2099133b196a6bbafeb519269a002a7d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `ee3f4ccd1b17779c27f5e6334563d35adb1c666d3aa1598be42c9da25fb4663c`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-181021_lstm_subject-independent_valence_s44_baseline_formal_666eb391)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4128 ± 0.0615 | 0.4625 ± 0.0306 | 0.4406 ± 0.1216 | 0.4825 ± 0.0544 | 0.4825 ± 0.0544 | 0.4894 ± 0.0744 |
| 池化全部试次 | 0.4479 | 0.4625 | 0.4479 | 0.4480 | 0.4480 | 0.4443 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.5939 → 0.0670**，验证 Loss 为 **0.8700 → 2.9136**。训练 Accuracy 为 0.6702 → 0.9752，验证 Accuracy 为 0.4813 → 0.4755。

验证集选中第 3 个 epoch。该轮的验证试次 Macro-F1 为 0.5003。用所选 checkpoint 测得的窗口 Loss 为 1.2670，窗口 Accuracy 为 0.4867。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/confusion_normalized.png) |

真实 Low 中有 36/101 个试次判对（35.6%），真实 High 中有 75/139 个试次判对（54.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:33:21,414 至 2026-11-28 18:34:41,809（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 75.85 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `8d8cb826f17bdb4992bd5e545ec9a3546b7f25c6f3114acccb591406e1c9429c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `d5b3579ac86504b0320c0821f503d3ce62cf4006945ea81acb018f9a0f5e87c2`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-183321_lstm_subject-independent_valence_s45_baseline_formal_41c59561)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4379 ± 0.1254 | 0.5167 ± 0.0996 | 0.5043 ± 0.1832 | 0.5137 ± 0.1085 | 0.5137 ± 0.1085 | 0.4558 ± 0.1438 |
| 池化全部试次 | 0.4844 | 0.5167 | 0.5479 | 0.5331 | 0.5331 | 0.5150 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6014 → 0.0652**，验证 Loss 为 **1.0367 → 2.9792**。训练 Accuracy 为 0.6689 → 0.9762，验证 Accuracy 为 0.4699 → 0.4901。

验证集选中第 17 个 epoch。该轮的验证试次 Macro-F1 为 0.4922。用所选 checkpoint 测得的窗口 Loss 为 2.8518，窗口 Accuracy 为 0.4948。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/confusion_normalized.png) |

真实 Low 中有 32/127 个试次判对（25.2%），真实 High 中有 92/113 个试次判对（81.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:42:33,843 至 2026-11-28 18:43:46,410（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 67.81 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c8d669ad9a66409aabc148fdb96b52f0e9ae8d52a1bb06c1a8c9ce62a9d7c1d5`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `d9993f98f02674c35c91d3b61732e6e951abe075526dd589bfd7b0bd1c21523d`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-184233_lstm_subject-independent_valence_s46_baseline_formal_d255544c)

</details>
