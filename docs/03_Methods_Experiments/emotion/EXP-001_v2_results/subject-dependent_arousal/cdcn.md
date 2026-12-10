# CDCN + DE-LDS 被试内 Arousal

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

五种子的试次级 Macro-F1 为 **0.4778 ± 0.0162**，Accuracy 为 **0.5695 ± 0.0220**。均值和样本标准差基于每个 seed 的测试被试无权均值。

| Seed | 被试数 | Macro-F1 | Accuracy | Balanced Accuracy | ROC-AUC | Run 耗时（s） |
| --- | --- | --- | --- | --- | --- | --- |
| [42](#seed-42) | 32 | 0.4674 | 0.5742 | 0.4947 | 0.4990 | 225.61 |
| [43](#seed-43) | 32 | 0.4556 | 0.5352 | 0.4736 | 0.5166 | 210.61 |
| [44](#seed-44) | 32 | 0.4816 | 0.5859 | 0.5102 | 0.5220 | 208.16 |
| [45](#seed-45) | 32 | 0.4953 | 0.5625 | 0.5243 | 0.5224 | 215.67 |
| [46](#seed-46) | 32 | 0.4890 | 0.5898 | 0.5110 | 0.5308 | 209.33 |

## 各 Run 的过程与结果

折线图显示 30 个 epoch 的窗口 Loss 与 Accuracy，蓝线为训练，橙线为验证。被试内曲线按训练单元取算术平均，跨被试曲线来自当次 cohort。柱状图按测试被试显示试次级 Accuracy 和 Macro-F1。Low 表示评分 ≤5，High 表示评分 >5。

### Seed 42

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4674 ± 0.1822 | 0.5742 ± 0.1875 | 0.4731 ± 0.2132 | 0.4947 ± 0.1700 | 0.4947 ± 0.1700 | 0.4990 ± 0.2394 |
| 池化全部试次 | 0.5580 | 0.5742 | 0.5615 | 0.5587 | 0.5587 | 0.5619 |

#### 训练与验证曲线

![Seed 42 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.4055 → 0.0027**，验证 Loss 为 **0.8256 → 3.7520**。训练 Accuracy 为 0.8003 → 0.9993，验证 Accuracy 为 0.6145 → 0.5947。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 4。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6215。用所选 checkpoint 测得的窗口 Loss 为 2.5335，窗口 Accuracy 为 0.5716。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 42 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/confusion_counts.png) | ![Seed 42 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/confusion_normalized.png) |

真实 Low 中有 49/111 个试次判对（44.1%），真实 High 中有 98/145 个试次判对（67.6%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 42 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/subjects_accuracy.png)

![Seed 42 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:16:02,455 至 2026-11-28 17:19:50,990（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 225.61 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `c9d00b08c2b9d151dfe01b97632c566eeeb3abd457823a14714cb5edc26328c0`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `cbb4ab2e196b02332060049f80e55954655b78185d5213fe83f08474f3056c3f`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 42 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-171602_cdcn_subject-dependent_arousal_s42_baseline_formal_c24048b6)

</details>

### Seed 43

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4556 ± 0.1574 | 0.5352 ± 0.1803 | 0.4719 ± 0.1691 | 0.4736 ± 0.1657 | 0.4736 ± 0.1657 | 0.5166 ± 0.2421 |
| 池化全部试次 | 0.5229 | 0.5352 | 0.5235 | 0.5231 | 0.5231 | 0.5406 |

#### 训练与验证曲线

![Seed 43 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.3684 → 0.0008**，验证 Loss 为 **0.8635 → 4.2421**。训练 Accuracy 为 0.8301 → 0.9998，验证 Accuracy 为 0.5637 → 0.5834。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 3。所选 checkpoint 的验证试次 Macro-F1 平均为 0.5984。用所选 checkpoint 测得的窗口 Loss 为 2.0728，窗口 Accuracy 为 0.5315。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 43 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/confusion_counts.png) | ![Seed 43 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/confusion_normalized.png) |

真实 Low 中有 48/111 个试次判对（43.2%），真实 High 中有 89/145 个试次判对（61.4%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 43 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/subjects_accuracy.png)

![Seed 43 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:25:26,077 至 2026-11-28 17:29:00,043（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 210.61 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `6c14ac2ae90ac7a37632ac347dac8f61013dd54890e05de16f7187b341e9d53a`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `c64a479ff692b00a6d0ea9872cc93b413eae4697497458137d3ef9f86adb9aac`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 43 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-172526_cdcn_subject-dependent_arousal_s43_baseline_formal_83fcf3d6)

</details>

### Seed 44

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4816 ± 0.1466 | 0.5859 ± 0.1504 | 0.4943 ± 0.1748 | 0.5102 ± 0.1430 | 0.5102 ± 0.1430 | 0.5220 ± 0.2303 |
| 池化全部试次 | 0.5681 | 0.5859 | 0.5733 | 0.5690 | 0.5690 | 0.6137 |

#### 训练与验证曲线

![Seed 44 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.3875 → 0.0009**，验证 Loss 为 **0.8687 → 3.5599**。训练 Accuracy 为 0.8219 → 0.9997，验证 Accuracy 为 0.5697 → 0.5825。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–29，中位数为 5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6129。用所选 checkpoint 测得的窗口 Loss 为 1.9220，窗口 Accuracy 为 0.5930。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 44 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/confusion_counts.png) | ![Seed 44 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/confusion_normalized.png) |

真实 Low 中有 49/111 个试次判对（44.1%），真实 High 中有 101/145 个试次判对（69.7%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 44 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/subjects_accuracy.png)

![Seed 44 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:34:16,684 至 2026-11-28 17:37:57,891（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 208.16 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `715300d7b874d39392d0dcc038f2676ab801a404ae4d0202d8202d6eb47c39f9`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `4019367fa454b52172e342f4351f690ad9c3830adfd4aab98e00ed6e37fec0e0`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 44 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-173416_cdcn_subject-dependent_arousal_s44_baseline_formal_8c72b90b)

</details>

### Seed 45

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4953 ± 0.1426 | 0.5625 ± 0.1384 | 0.5106 ± 0.1710 | 0.5243 ± 0.1394 | 0.5243 ± 0.1394 | 0.5224 ± 0.2008 |
| 池化全部试次 | 0.5516 | 0.5625 | 0.5519 | 0.5514 | 0.5514 | 0.5574 |

#### 训练与验证曲线

![Seed 45 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.3780 → 0.0011**，验证 Loss 为 **0.7987 → 3.6298**。训练 Accuracy 为 0.8200 → 0.9997，验证 Accuracy 为 0.5904 → 0.5756。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–27，中位数为 4.5。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6315。用所选 checkpoint 测得的窗口 Loss 为 2.1681，窗口 Accuracy 为 0.5551。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 45 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/confusion_counts.png) | ![Seed 45 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/confusion_normalized.png) |

真实 Low 中有 52/110 个试次判对（47.3%），真实 High 中有 92/146 个试次判对（63.0%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 45 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/subjects_accuracy.png)

![Seed 45 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:43:25,925 至 2026-11-28 17:47:12,850（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 215.67 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `027685a98dcd2ad2e35826ba4520cc08c12a25cffa30037c6b05644fc3dd9ee7`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `73ca95931e0d007518b5fcbcdbf5345989de2797730a78b9fb652852eca03042`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 45 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-174325_cdcn_subject-dependent_arousal_s45_baseline_formal_0353db5f)

</details>

### Seed 46

本次测试覆盖 **32 名被试、256 个试次**。被试均值先对每个人计算指标再取无权平均。池化试次把本次 Run 的全部测试预测放在一起计算。

| 汇总口径 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 被试均值 ± SD | 0.4890 ± 0.2100 | 0.5898 ± 0.2112 | 0.4870 ± 0.2263 | 0.5110 ± 0.2019 | 0.5110 ± 0.2019 | 0.5308 ± 0.2540 |
| 池化全部试次 | 0.5820 | 0.5898 | 0.5821 | 0.5820 | 0.5820 | 0.6168 |

#### 训练与验证曲线

![Seed 46 训练与验证 Loss、Accuracy 折线图](../../../../figs/EXP-001/formal/runs/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/learning_curves.png)

第 1 至第 30 个 epoch，训练 Loss 为 **0.4075 → 0.0015**，验证 Loss 为 **0.7919 → 3.7899**。训练 Accuracy 为 0.7987 → 0.9996，验证 Accuracy 为 0.6090 → 0.6104。

32 名被试分别选取 checkpoint，所选 epoch 范围为 1–30，中位数为 3。所选 checkpoint 的验证试次 Macro-F1 平均为 0.6455。用所选 checkpoint 测得的窗口 Loss 为 2.1869，窗口 Accuracy 为 0.5910。

#### 试次级混淆矩阵

| 原始试次计数 | 按真实类别归一化 |
| --- | --- |
| ![Seed 46 混淆矩阵计数](../../../../figs/EXP-001/formal/runs/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/confusion_counts.png) | ![Seed 46 混淆矩阵行归一化](../../../../figs/EXP-001/formal/runs/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/confusion_normalized.png) |

真实 Low 中有 58/111 个试次判对（52.3%），真实 High 中有 93/145 个试次判对（64.1%）。矩阵行是真实类别，列是预测类别。右图每行按真实类别的试次数归一化。

#### 逐被试测试柱状图

![Seed 46 各被试试次级 Accuracy 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/subjects_accuracy.png)

![Seed 46 各被试试次级 Macro-F1 柱状图](../../../../figs/EXP-001/formal/runs/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/subjects_macro_f1.png)

<details>
<summary>运行信息、划分与原始数据</summary>

Run ID 为 `20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6`。完整执行了 32 个训练单元，每个单元 30 个 epoch。服务器日志记载的起止时间为 2026-11-28 17:52:37,759 至 2026-11-28 17:56:18,807（UTC+08:00）。从训练单元准备到写完预测与指标的记录耗时为 209.33 s。 [配置 YAML](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/config.yaml) · [有效配置](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/config.json) · [环境](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/env.json) · [数据指纹](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/data.json) · [划分](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/splits.json) · [源码快照](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/source.tar.gz) · [运行日志](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/run.log)

训练、验证和测试共 768/256/256 个试次，各试次取 60 个窗口。测试共 15,360 个窗口。划分 SHA-256 为 `dd986c74ba66e5f709bedffb15c1c291abe7cb6ec389081fce9fd285132e2f02`。

配置 YAML 的 SHA-256 为 `5f8908a65d15f776e72310f2629df61bb620a483db05f6b61a9f506539f2333c`，源码快照的 SHA-256 为 `069d37c40f88f964e2f8f5da7e17b720c54ae2410235c82565a39b65614b4849`。Run 记录的 Git HEAD 为 `875c6d4db9547feb032cb70cb4e6b68bb1c869cd`，dirty 为 `true`。

环境为 Python 3.10.22、PyTorch 2.13.0+cu130、CUDA 13.0、NumPy 2.2.5 和 Braindecode 1.2.0。

启动批次的原始命令如下。单个 Run 对应本节的模型、划分、标签和 seed。

```bash
python -m src.tasks.emotion.training.deap_run --device cuda --jobs 2 --experiment eegnet dgcnn_de_lds lstm cdcn tsception dgcnn_psd acrnn dgcnn_de dgcnn_psd_lds --protocol subject-dependent --task arousal --variant baseline --seed 46 --output-root runs/exp-001-v2-cuda
```

[完整逐 epoch 原值](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/history.csv) · [逐被试指标 JSON](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/summary.json) · [试次预测](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/trial_predictions.csv) · [窗口预测](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6/window_predictions.csv) · [各单元 checkpoint 与测试产物](../../../../../runs/exp-001-v2-cuda/20261128-175237_cdcn_subject-dependent_arousal_s46_baseline_formal_24d953a6)

</details>
