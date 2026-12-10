# 被试内 Arousal 正式 Baseline

每个配置在 seed 42–46 各运行一次，共 45 个 Run。32 个被试分别训练，每人 24/8/8 个训练、验证和测试试次。平均试次级 Macro-F1 最高的配置是 DGCNN + DE-LDS。 [实验总览](../README.md)

## 五种子的模型比较

每个 seed 先对测试被试取无权均值，再计算五个 seed 的均值和样本标准差。有效 seed 数为 5。各模型页提供逐 seed 结果和逐被试指标。

| 配置 | 输入 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [DGCNN + DE-LDS](dgcnn_de_lds.md) | DE-LDS | 0.5179 ± 0.0425 | 0.6062 ± 0.0340 | 0.5407 ± 0.0494 | 0.5412 ± 0.0403 | 0.5412 ± 0.0403 | 0.5490 ± 0.0114 |
| [DGCNN + DE](dgcnn_de.md) | DE | 0.5023 ± 0.0373 | 0.6273 ± 0.0347 | 0.5178 ± 0.0464 | 0.5350 ± 0.0340 | 0.5350 ± 0.0340 | 0.5667 ± 0.0491 |
| [DGCNN + PSD](dgcnn_psd.md) | PSD | 0.4972 ± 0.0345 | 0.6305 ± 0.0296 | 0.5109 ± 0.0515 | 0.5356 ± 0.0316 | 0.5356 ± 0.0316 | 0.5454 ± 0.0524 |
| [DGCNN + PSD-LDS](dgcnn_psd_lds.md) | PSD-LDS | 0.4947 ± 0.0273 | 0.5930 ± 0.0198 | 0.5024 ± 0.0305 | 0.5192 ± 0.0304 | 0.5192 ± 0.0304 | 0.5404 ± 0.0458 |
| [TSception](tsception.md) | Raw EEG | 0.4817 ± 0.0179 | 0.6195 ± 0.0338 | 0.4820 ± 0.0207 | 0.5226 ± 0.0204 | 0.5226 ± 0.0204 | 0.5360 ± 0.0323 |
| [CDCN + DE-LDS](cdcn.md) | DE-LDS | 0.4778 ± 0.0162 | 0.5695 ± 0.0220 | 0.4874 ± 0.0161 | 0.5028 ± 0.0194 | 0.5028 ± 0.0194 | 0.5182 ± 0.0118 |
| [EEGNet](eegnet.md) | Raw EEG | 0.4599 ± 0.0172 | 0.6297 ± 0.0075 | 0.4451 ± 0.0312 | 0.5151 ± 0.0127 | 0.5151 ± 0.0127 | 0.5505 ± 0.0117 |
| [LSTM](lstm.md) | Raw EEG | 0.4506 ± 0.0233 | 0.6062 ± 0.0160 | 0.4435 ± 0.0285 | 0.5012 ± 0.0228 | 0.5012 ± 0.0228 | 0.4874 ± 0.0314 |
| [ACRNN](acrnn.md) | Raw EEG | 0.3990 ± 0.0173 | 0.6039 ± 0.0200 | 0.3569 ± 0.0240 | 0.4848 ± 0.0103 | 0.4848 ± 0.0103 | 0.4885 ± 0.0398 |

## DGCNN 特征配对

表中差值按同一 seed 做左侧减右侧，再汇总五个差值。每组比较使用相同架构、划分、训练预算和指标。

| 配置差值 | 共同 Seed | Δ Macro-F1 | Δ Accuracy | Δ Macro Precision | Δ Macro Recall | Δ Balanced Accuracy | Δ ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DGCNN + PSD − DGCNN + DE | 42, 43, 44, 45, 46 | -0.0051 ± 0.0115 | +0.0031 ± 0.0097 | -0.0068 ± 0.0153 | +0.0006 ± 0.0094 | +0.0006 ± 0.0094 | -0.0213 ± 0.0210 |
| DGCNN + PSD-LDS − DGCNN + DE-LDS | 42, 43, 44, 45, 46 | -0.0232 ± 0.0435 | -0.0133 ± 0.0285 | -0.0382 ± 0.0514 | -0.0220 ± 0.0378 | -0.0220 ± 0.0378 | -0.0086 ± 0.0488 |
| DGCNN + DE-LDS − DGCNN + DE | 42, 43, 44, 45, 46 | +0.0156 ± 0.0164 | -0.0211 ± 0.0150 | +0.0229 ± 0.0270 | +0.0062 ± 0.0119 | +0.0062 ± 0.0119 | -0.0177 ± 0.0477 |

## 训练与验证 Loss

每个 epoch 先在同一 Run 内对训练单元取平均，再计算五种子的均值和样本标准差。实线表示均值，阴影表示 ±1 样本标准差。各面板的纵轴按本模型的数值范围缩放。

![被试内 Arousal 九个配置的训练与验证 Loss](../../../../figs/EXP-001/formal/subject-dependent_arousal_loss.png)

## 试次级混淆矩阵

每个面板对五个 seed 的试次级混淆计数求和，再按真实类别归一化。同一试次可能在多个 seed 中进入测试集。图中计数对应预测记录数，用于描述错误方向。

![被试内 Arousal 九个配置的试次级混淆矩阵](../../../../figs/EXP-001/formal/subject-dependent_arousal_confusion.png)

## 原汇总报告图表

点为各 seed 的被试均值，误差线为 seed 间样本标准差。

![被试内 Arousal Raw EEG 模型对比](../../../../figs/EXP-001/formal/subject-dependent_arousal_raw_models.png)

![被试内 Arousal 频带特征模型对比](../../../../figs/EXP-001/formal/subject-dependent_arousal_feature_models.png)

[Raw EEG 与 DGCNN 特征配置](../../../../figs/EXP-001/formal/subject-dependent_arousal_input_types.png) · [LSTM 固定配置种子分布](../../../../figs/EXP-001/formal/subject-dependent_arousal_lstm_ablation.png)

## Run 索引

| 配置 | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
| --- | --- | --- | --- | --- | --- |
| [EEGNet](eegnet.md) | [0.4297](eegnet.md#seed-42) | [0.4684](eegnet.md#seed-43) | [0.4659](eegnet.md#seed-44) | [0.4719](eegnet.md#seed-45) | [0.4635](eegnet.md#seed-46) |
| [TSception](tsception.md) | [0.5018](tsception.md#seed-42) | [0.4826](tsception.md#seed-43) | [0.4938](tsception.md#seed-44) | [0.4746](tsception.md#seed-45) | [0.4557](tsception.md#seed-46) |
| [ACRNN](acrnn.md) | [0.3853](acrnn.md#seed-42) | [0.4145](acrnn.md#seed-43) | [0.4209](acrnn.md#seed-44) | [0.3888](acrnn.md#seed-45) | [0.3856](acrnn.md#seed-46) |
| [LSTM](lstm.md) | [0.4578](lstm.md#seed-42) | [0.4707](lstm.md#seed-43) | [0.4376](lstm.md#seed-44) | [0.4704](lstm.md#seed-45) | [0.4166](lstm.md#seed-46) |
| [DGCNN + DE](dgcnn_de.md) | [0.5286](dgcnn_de.md#seed-42) | [0.5238](dgcnn_de.md#seed-43) | [0.5332](dgcnn_de.md#seed-44) | [0.4769](dgcnn_de.md#seed-45) | [0.4492](dgcnn_de.md#seed-46) |
| [DGCNN + DE-LDS](dgcnn_de_lds.md) | [0.5630](dgcnn_de_lds.md#seed-42) | [0.5263](dgcnn_de_lds.md#seed-43) | [0.5405](dgcnn_de_lds.md#seed-44) | [0.5093](dgcnn_de_lds.md#seed-45) | [0.4505](dgcnn_de_lds.md#seed-46) |
| [DGCNN + PSD](dgcnn_psd.md) | [0.5137](dgcnn_psd.md#seed-42) | [0.5322](dgcnn_psd.md#seed-43) | [0.5196](dgcnn_psd.md#seed-44) | [0.4650](dgcnn_psd.md#seed-45) | [0.4555](dgcnn_psd.md#seed-46) |
| [DGCNN + PSD-LDS](dgcnn_psd_lds.md) | [0.4959](dgcnn_psd_lds.md#seed-42) | [0.4870](dgcnn_psd_lds.md#seed-43) | [0.5367](dgcnn_psd_lds.md#seed-44) | [0.4607](dgcnn_psd_lds.md#seed-45) | [0.4934](dgcnn_psd_lds.md#seed-46) |
| [CDCN + DE-LDS](cdcn.md) | [0.4674](cdcn.md#seed-42) | [0.4556](cdcn.md#seed-43) | [0.4816](cdcn.md#seed-44) | [0.4953](cdcn.md#seed-45) | [0.4890](cdcn.md#seed-46) |

索引中的数值为该 seed 的试次级被试平均 Macro-F1。点击数值可直接跳到该 Run 的曲线、混淆矩阵和柱状图。 [原始汇总报告](../../../../../runs/exp-001-cuda-control/v2-only.j3OnZdnc/v2-baseline-report/report.md)
