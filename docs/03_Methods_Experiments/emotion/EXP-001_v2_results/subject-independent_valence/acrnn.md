# ACRNN 跨被试 Valence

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

五种子的试次级 Macro-F1 为 **0.3767 ± 0.0531**，Accuracy 为 **0.4875 ± 0.0312**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 6 | 0.3542 | 0.4542 | 0.4910 | 0.4757 | 87.66 |
| [43](#seed-43) | 6 | 0.3391 | 0.4708 | 0.5029 | 0.5558 | 91.44 |
| [44](#seed-44) | 6 | 0.4382 | 0.5208 | 0.4996 | 0.5606 | 95.43 |
| [45](#seed-45) | 6 | 0.4289 | 0.5208 | 0.5054 | 0.4885 | 96.43 |
| [46](#seed-46) | 6 | 0.3233 | 0.4708 | 0.4978 | 0.4727 | 98.69 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3542 ± 0.0856 | 0.4542 ± 0.1355 | 0.4086 ± 0.1348 | 0.4910 ± 0.0502 | 0.4910 ± 0.0502 | 0.4757 ± 0.1408 |
| 池化全部试次 | 0.4165 | 0.4542 | 0.4154 | 0.4188 | 0.4188 | 0.3978 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6891 → 0.4697**，验证 Loss 为 **0.6861 → 0.8039**。训练 Accuracy 为 0.5310 → 0.7643，验证 Accuracy 为 0.5667 → 0.5153。

验证集选中第 26 个 epoch。该轮的验证试次 Macro-F1 为 0.5759。用所选 checkpoint 测得的窗口 Loss 为 0.8810，窗口 Accuracy 为 0.4699。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/confusion_normalized.png) |

真实 Low 中有 24/94 个试次判对（25.5%），真实 High 中有 85/146 个试次判对（58.2%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 16:35:00,987 至 2026-11-28 16:36:35,118（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 87.66 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `2c81782b66b4cb024d9ad1441119c15491b6a13cc74994142b38fbb984c5d5d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `8b76f2d735f307ea91a2f866fbcabfbf7d1ffe65c510d75ad5a134e027abeaab`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f)

</details>

### Seed 43

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3391 ± 0.0814 | 0.4708 ± 0.1373 | 0.4128 ± 0.2374 | 0.5029 ± 0.0223 | 0.5029 ± 0.0223 | 0.5558 ± 0.0957 |
| 池化全部试次 | 0.4368 | 0.4708 | 0.4398 | 0.4471 | 0.4471 | 0.4291 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6872 → 0.4390**，验证 Loss 为 **0.6875 → 0.8347**。训练 Accuracy 为 0.5411 → 0.7895，验证 Accuracy 为 0.5539 → 0.5387。

验证集选中第 26 个 epoch。该轮的验证试次 Macro-F1 为 0.5436。用所选 checkpoint 测得的窗口 Loss 为 1.1054，窗口 Accuracy 为 0.4794。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/confusion_normalized.png) |

真实 Low 中有 27/105 个试次判对（25.7%），真实 High 中有 86/135 个试次判对（63.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:05:24,974 至 2026-11-28 18:07:03,735（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 91.44 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `b17d0dbca2a683b6462145731f030348472edbbcdff882281c18675a69e95f0b`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `ca58544045eba50538686ddcebef1e66eaf5e8b1e2943d2adb6540940a419c56`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-180524_acrnn_subject-independent_valence_s43_baseline_formal_3ee50a80)

</details>

### Seed 44

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4382 ± 0.1095 | 0.5208 ± 0.0641 | 0.4190 ± 0.1500 | 0.4996 ± 0.0651 | 0.4996 ± 0.0651 | 0.5606 ± 0.0628 |
| 池化全部试次 | 0.5171 | 0.5208 | 0.5173 | 0.5174 | 0.5174 | 0.5419 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6853 → 0.4758**，验证 Loss 为 **0.6907 → 0.9159**。训练 Accuracy 为 0.5542 → 0.7648，验证 Accuracy 为 0.5624 → 0.4965。

验证集选中第 26 个 epoch。该轮的验证试次 Macro-F1 为 0.5378。用所选 checkpoint 测得的窗口 Loss 为 0.8289，窗口 Accuracy 为 0.5290。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/confusion_normalized.png) |

真实 Low 中有 52/107 个试次判对（48.6%），真实 High 中有 73/133 个试次判对（54.9%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:14:09,574 至 2026-11-28 18:30:07,309（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 95.43 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `573a291b8c48f4e69adcaae2b6638da2099133b196a6bbafeb519269a002a7d2`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `8b1786e8e2ccf77430e02d4e44825a1b00b3fbba778034a74dff822a519bf21b`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-181409_acrnn_subject-independent_valence_s44_baseline_formal_cb731993)

</details>

### Seed 45

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4289 ± 0.1016 | 0.5208 ± 0.0928 | 0.4167 ± 0.1510 | 0.5054 ± 0.0484 | 0.5054 ± 0.0484 | 0.4885 ± 0.0434 |
| 池化全部试次 | 0.4659 | 0.5208 | 0.4773 | 0.4821 | 0.4821 | 0.4300 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6887 → 0.4563**，验证 Loss 为 **0.6866 → 1.0469**。训练 Accuracy 为 0.5342 → 0.7807，验证 Accuracy 为 0.5697 → 0.4985。

验证集选中第 14 个 epoch。该轮的验证试次 Macro-F1 为 0.5153。用所选 checkpoint 测得的窗口 Loss 为 0.8146，窗口 Accuracy 为 0.4997。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/confusion_normalized.png) |

真实 Low 中有 24/101 个试次判对（23.8%），真实 High 中有 101/139 个试次判对（72.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:37:24,710 至 2026-11-28 18:39:07,906（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 96.43 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `8d8cb826f17bdb4992bd5e545ec9a3546b7f25c6f3114acccb591406e1c9429c`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `74404b28793932c7c024c0d99c2af3f2be5b036a4125516931769455187b951c`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-183724_acrnn_subject-independent_valence_s45_baseline_formal_b8dce04b)

</details>

### Seed 46

本次测试覆盖 **6 名被试、240 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.3233 ± 0.0295 | 0.4708 ± 0.0765 | 0.2765 ± 0.0829 | 0.4978 ± 0.0054 | 0.4978 ± 0.0054 | 0.4727 ± 0.0836 |
| 池化全部试次 | 0.3268 | 0.4708 | 0.4853 | 0.4995 | 0.4995 | 0.4706 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.6860 → 0.4709**，验证 Loss 为 **0.6774 → 0.8276**。训练 Accuracy 为 0.5503 → 0.7683，验证 Accuracy 为 0.6125 → 0.5820。

验证集选中第 4 个 epoch。该轮的验证试次 Macro-F1 为 0.4570。用所选 checkpoint 测得的窗口 Loss 为 0.7580，窗口 Accuracy 为 0.4668。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/confusion_normalized.png) |

真实 Low 中有 1/127 个试次判对（0.8%），真实 High 中有 112/113 个试次判对（99.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63`。完整执行了 1 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 18:46:29,721 至 2026-11-28 18:48:14,139（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 98.69 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/run.log)

训练、验证和测试共 800/240/240 个试次，各试次取 60 个窗口。测试共 14,400 个窗口。划分 SHA-256 为 `c8d669ad9a66409aabc148fdb96b52f0e9ae8d52a1bb06c1a8c9ce62a9d7c1d5`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `360ca20dc00d338fa384524aec841fc1195257203e81c1ac3faf04e9819ac307`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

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

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-184629_acrnn_subject-independent_valence_s46_baseline_formal_ba485e63)

</details>
