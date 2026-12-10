# 跨被试 Valence 正式 Baseline

每个配置在 seed 42–46 各运行一次，共 45 个 Run。每个 seed 独立训练一个 cohort 模型，训练、验证和测试分别为 20/6/6 人。平均试次级 Macro-F1 最高的配置是 CDCN + DE-LDS。 [实验总览](../README.md)

## 五种子的模型比较

每个 seed 先对测试被试取无权均值，再计算五个 seed 的均值和样本标准差。有效 seed 数为 5。各模型页提供逐 seed 结果和逐被试指标。

| 配置 | 输入 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [CDCN + DE-LDS](cdcn.md) | DE-LDS | 0.4693 ± 0.0347 | 0.5167 ± 0.0345 | 0.5245 ± 0.0351 | 0.5110 ± 0.0306 | 0.5110 ± 0.0306 | 0.5060 ± 0.0554 |
| [DGCNN + PSD-LDS](dgcnn_psd_lds.md) | PSD-LDS | 0.4364 ± 0.0428 | 0.4992 ± 0.0517 | 0.4974 ± 0.0659 | 0.5186 ± 0.0369 | 0.5186 ± 0.0369 | 0.5119 ± 0.0415 |
| [DGCNN + DE-LDS](dgcnn_de_lds.md) | DE-LDS | 0.4311 ± 0.0206 | 0.4833 ± 0.0296 | 0.4866 ± 0.0269 | 0.5097 ± 0.0282 | 0.5097 ± 0.0282 | 0.5142 ± 0.0365 |
| [TSception](tsception.md) | Raw EEG | 0.4285 ± 0.0278 | 0.5275 ± 0.0246 | 0.4679 ± 0.0869 | 0.5198 ± 0.0173 | 0.5198 ± 0.0173 | 0.5453 ± 0.0342 |
| [EEGNet](eegnet.md) | Raw EEG | 0.4112 ± 0.0423 | 0.4917 ± 0.0520 | 0.4477 ± 0.0607 | 0.4920 ± 0.0165 | 0.4920 ± 0.0165 | 0.4923 ± 0.0423 |
| [LSTM](lstm.md) | Raw EEG | 0.4002 ± 0.0469 | 0.4725 ± 0.0686 | 0.4360 ± 0.0489 | 0.4848 ± 0.0340 | 0.4848 ± 0.0340 | 0.4683 ± 0.0362 |
| [DGCNN + DE](dgcnn_de.md) | DE | 0.3881 ± 0.0315 | 0.5125 ± 0.0252 | 0.4367 ± 0.0784 | 0.5116 ± 0.0134 | 0.5116 ± 0.0134 | 0.5265 ± 0.0517 |
| [ACRNN](acrnn.md) | Raw EEG | 0.3767 ± 0.0531 | 0.4875 ± 0.0312 | 0.3867 ± 0.0617 | 0.4994 ± 0.0055 | 0.4994 ± 0.0055 | 0.5107 ± 0.0438 |
| [DGCNN + PSD](dgcnn_psd.md) | PSD | 0.3673 ± 0.0332 | 0.5067 ± 0.0525 | 0.3452 ± 0.0654 | 0.4959 ± 0.0109 | 0.4959 ± 0.0109 | 0.4991 ± 0.0339 |

## DGCNN 特征配对

表中差值按同一 seed 做左侧减右侧，再汇总五个差值。每组比较使用相同架构、划分、训练预算和指标。

| 配置差值 | 共同 Seed | Δ Macro-F1 | Δ Accuracy | Δ Macro Precision | Δ Macro Recall | Δ Balanced Accuracy | Δ ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DGCNN + PSD − DGCNN + DE | 42, 43, 44, 45, 46 | -0.0208 ± 0.0468 | -0.0058 ± 0.0381 | -0.0915 ± 0.1058 | -0.0158 ± 0.0200 | -0.0158 ± 0.0200 | -0.0273 ± 0.0236 |
| DGCNN + PSD-LDS − DGCNN + DE-LDS | 42, 43, 44, 45, 46 | +0.0053 ± 0.0323 | +0.0158 ± 0.0288 | +0.0108 ± 0.0658 | +0.0089 ± 0.0273 | +0.0089 ± 0.0273 | -0.0023 ± 0.0195 |
| DGCNN + DE-LDS − DGCNN + DE | 42, 43, 44, 45, 46 | +0.0430 ± 0.0425 | -0.0292 ± 0.0450 | +0.0499 ± 0.0791 | -0.0019 ± 0.0238 | -0.0019 ± 0.0238 | -0.0122 ± 0.0741 |

## 训练与验证 Loss

每个 epoch 先在同一 Run 内对训练单元取平均，再计算五种子的均值和样本标准差。实线表示均值，阴影表示 ±1 样本标准差。各面板的纵轴按本模型的数值范围缩放。

![跨被试 Valence 九个配置的训练与验证 Loss](../../../../figs/EXP-001/formal/subject-independent_valence_loss.png)

## 试次级混淆矩阵

每个面板对五个 seed 的试次级混淆计数求和，再按真实类别归一化。同一试次可能在多个 seed 中进入测试集。图中计数对应预测记录数，用于描述错误方向。

![跨被试 Valence 九个配置的试次级混淆矩阵](../../../../figs/EXP-001/formal/subject-independent_valence_confusion.png)

## 原汇总报告图表

点为各 seed 的被试均值，误差线为 seed 间样本标准差。

![跨被试 Valence Raw EEG 模型对比](../../../../figs/EXP-001/formal/subject-independent_valence_raw_models.png)

![跨被试 Valence 频带特征模型对比](../../../../figs/EXP-001/formal/subject-independent_valence_feature_models.png)

[Raw EEG 与 DGCNN 特征配置](../../../../figs/EXP-001/formal/subject-independent_valence_input_types.png) · [LSTM 固定配置种子分布](../../../../figs/EXP-001/formal/subject-independent_valence_lstm_ablation.png)

## Run 索引

| 配置 | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
| --- | --- | --- | --- | --- | --- |
| [EEGNet](eegnet.md) | [0.3921](eegnet.md#seed-42) | [0.4357](eegnet.md#seed-43) | [0.4373](eegnet.md#seed-44) | [0.4455](eegnet.md#seed-45) | [0.3453](eegnet.md#seed-46) |
| [TSception](tsception.md) | [0.4543](tsception.md#seed-42) | [0.4219](tsception.md#seed-43) | [0.4258](tsception.md#seed-44) | [0.3868](tsception.md#seed-45) | [0.4538](tsception.md#seed-46) |
| [ACRNN](acrnn.md) | [0.3542](acrnn.md#seed-42) | [0.3391](acrnn.md#seed-43) | [0.4382](acrnn.md#seed-44) | [0.4289](acrnn.md#seed-45) | [0.3233](acrnn.md#seed-46) |
| [LSTM](lstm.md) | [0.3186](lstm.md#seed-42) | [0.4105](lstm.md#seed-43) | [0.4214](lstm.md#seed-44) | [0.4128](lstm.md#seed-45) | [0.4379](lstm.md#seed-46) |
| [DGCNN + DE](dgcnn_de.md) | [0.3728](dgcnn_de.md#seed-42) | [0.3981](dgcnn_de.md#seed-43) | [0.4375](dgcnn_de.md#seed-44) | [0.3765](dgcnn_de.md#seed-45) | [0.3557](dgcnn_de.md#seed-46) |
| [DGCNN + DE-LDS](dgcnn_de_lds.md) | [0.4174](dgcnn_de_lds.md#seed-42) | [0.4084](dgcnn_de_lds.md#seed-43) | [0.4362](dgcnn_de_lds.md#seed-44) | [0.4311](dgcnn_de_lds.md#seed-45) | [0.4623](dgcnn_de_lds.md#seed-46) |
| [DGCNN + PSD](dgcnn_psd.md) | [0.4058](dgcnn_psd.md#seed-42) | [0.3213](dgcnn_psd.md#seed-43) | [0.3759](dgcnn_psd.md#seed-44) | [0.3857](dgcnn_psd.md#seed-45) | [0.3476](dgcnn_psd.md#seed-46) |
| [DGCNN + PSD-LDS](dgcnn_psd_lds.md) | [0.3790](dgcnn_psd_lds.md#seed-42) | [0.4026](dgcnn_psd_lds.md#seed-43) | [0.4663](dgcnn_psd_lds.md#seed-44) | [0.4747](dgcnn_psd_lds.md#seed-45) | [0.4593](dgcnn_psd_lds.md#seed-46) |
| [CDCN + DE-LDS](cdcn.md) | [0.4491](cdcn.md#seed-42) | [0.5267](cdcn.md#seed-43) | [0.4374](cdcn.md#seed-44) | [0.4604](cdcn.md#seed-45) | [0.4728](cdcn.md#seed-46) |

索引中的数值为该 seed 的试次级被试平均 Macro-F1。点击数值可直接跳到该 Run 的曲线、混淆矩阵和柱状图。 [原始汇总报告](../../../../../runs/exp-001-cuda-control/v2-only.j3OnZdnc/v2-baseline-report/report.md)
