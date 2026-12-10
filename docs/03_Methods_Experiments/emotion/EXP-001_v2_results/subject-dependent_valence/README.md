# 被试内 Valence 正式 Baseline

每个配置在 seed 42–46 各运行一次，共 45 个 Run。32 个被试分别训练，每人 24/8/8 个训练、验证和测试试次。平均试次级 Macro-F1 最高的配置是 DGCNN + DE-LDS。 [实验总览](../README.md)

## 五种子的模型比较

每个 seed 先对测试被试取无权均值，再计算五个 seed 的均值和样本标准差。有效 seed 数为 5。各模型页提供逐 seed 结果和逐被试指标。

| 配置 | 输入 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [DGCNN + DE-LDS](dgcnn_de_lds.md) | DE-LDS | 0.5438 ± 0.0279 | 0.5906 ± 0.0211 | 0.5654 ± 0.0272 | 0.5663 ± 0.0240 | 0.5663 ± 0.0240 | 0.5884 ± 0.0456 |
| [DGCNN + DE](dgcnn_de.md) | DE | 0.5436 ± 0.0274 | 0.6156 ± 0.0202 | 0.5633 ± 0.0390 | 0.5793 ± 0.0257 | 0.5793 ± 0.0257 | 0.5987 ± 0.0339 |
| [DGCNN + PSD-LDS](dgcnn_psd_lds.md) | PSD-LDS | 0.5225 ± 0.0250 | 0.5750 ± 0.0160 | 0.5466 ± 0.0374 | 0.5445 ± 0.0193 | 0.5445 ± 0.0193 | 0.5621 ± 0.0289 |
| [DGCNN + PSD](dgcnn_psd.md) | PSD | 0.5225 ± 0.0225 | 0.5969 ± 0.0152 | 0.5349 ± 0.0256 | 0.5540 ± 0.0186 | 0.5540 ± 0.0186 | 0.5756 ± 0.0186 |
| [TSception](tsception.md) | Raw EEG | 0.5010 ± 0.0207 | 0.5805 ± 0.0208 | 0.5217 ± 0.0296 | 0.5420 ± 0.0174 | 0.5420 ± 0.0174 | 0.5572 ± 0.0490 |
| [CDCN + DE-LDS](cdcn.md) | DE-LDS | 0.4999 ± 0.0131 | 0.5539 ± 0.0180 | 0.5170 ± 0.0221 | 0.5333 ± 0.0114 | 0.5333 ± 0.0114 | 0.5516 ± 0.0389 |
| [LSTM](lstm.md) | Raw EEG | 0.4868 ± 0.0220 | 0.5727 ± 0.0240 | 0.4959 ± 0.0235 | 0.5301 ± 0.0152 | 0.5301 ± 0.0152 | 0.5414 ± 0.0258 |
| [EEGNet](eegnet.md) | Raw EEG | 0.4704 ± 0.0266 | 0.5633 ± 0.0350 | 0.4778 ± 0.0330 | 0.5214 ± 0.0260 | 0.5214 ± 0.0260 | 0.5530 ± 0.0431 |
| [ACRNN](acrnn.md) | Raw EEG | 0.4451 ± 0.0206 | 0.5844 ± 0.0204 | 0.4253 ± 0.0208 | 0.5241 ± 0.0129 | 0.5241 ± 0.0129 | 0.5444 ± 0.0167 |

## DGCNN 特征配对

表中差值按同一 seed 做左侧减右侧，再汇总五个差值。每组比较使用相同架构、划分、训练预算和指标。

| 配置差值 | 共同 Seed | Δ Macro-F1 | Δ Accuracy | Δ Macro Precision | Δ Macro Recall | Δ Balanced Accuracy | Δ ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DGCNN + PSD − DGCNN + DE | 42, 43, 44, 45, 46 | -0.0211 ± 0.0224 | -0.0187 ± 0.0238 | -0.0284 ± 0.0306 | -0.0253 ± 0.0249 | -0.0253 ± 0.0249 | -0.0231 ± 0.0426 |
| DGCNN + PSD-LDS − DGCNN + DE-LDS | 42, 43, 44, 45, 46 | -0.0213 ± 0.0403 | -0.0156 ± 0.0223 | -0.0189 ± 0.0550 | -0.0218 ± 0.0295 | -0.0218 ± 0.0295 | -0.0263 ± 0.0569 |
| DGCNN + DE-LDS − DGCNN + DE | 42, 43, 44, 45, 46 | +0.0002 ± 0.0362 | -0.0250 ± 0.0342 | +0.0022 ± 0.0406 | -0.0130 ± 0.0377 | -0.0130 ± 0.0377 | -0.0103 ± 0.0509 |

## 训练与验证 Loss

每个 epoch 先在同一 Run 内对训练单元取平均，再计算五种子的均值和样本标准差。实线表示均值，阴影表示 ±1 样本标准差。各面板的纵轴按本模型的数值范围缩放。

![被试内 Valence 九个配置的训练与验证 Loss](../../../../figs/EXP-001/formal/subject-dependent_valence_loss.png)

## 试次级混淆矩阵

每个面板对五个 seed 的试次级混淆计数求和，再按真实类别归一化。同一试次可能在多个 seed 中进入测试集。图中计数对应预测记录数，用于描述错误方向。

![被试内 Valence 九个配置的试次级混淆矩阵](../../../../figs/EXP-001/formal/subject-dependent_valence_confusion.png)

## 原汇总报告图表

点为各 seed 的被试均值，误差线为 seed 间样本标准差。

![被试内 Valence Raw EEG 模型对比](../../../../figs/EXP-001/formal/subject-dependent_valence_raw_models.png)

![被试内 Valence 频带特征模型对比](../../../../figs/EXP-001/formal/subject-dependent_valence_feature_models.png)

[Raw EEG 与 DGCNN 特征配置](../../../../figs/EXP-001/formal/subject-dependent_valence_input_types.png) · [LSTM 固定配置种子分布](../../../../figs/EXP-001/formal/subject-dependent_valence_lstm_ablation.png)

## Run 索引

| 配置 | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
| --- | --- | --- | --- | --- | --- |
| [EEGNet](eegnet.md) | [0.4723](eegnet.md#seed-42) | [0.4419](eegnet.md#seed-43) | [0.5129](eegnet.md#seed-44) | [0.4681](eegnet.md#seed-45) | [0.4566](eegnet.md#seed-46) |
| [TSception](tsception.md) | [0.5228](tsception.md#seed-42) | [0.4811](tsception.md#seed-43) | [0.5219](tsception.md#seed-44) | [0.4811](tsception.md#seed-45) | [0.4983](tsception.md#seed-46) |
| [ACRNN](acrnn.md) | [0.4586](acrnn.md#seed-42) | [0.4352](acrnn.md#seed-43) | [0.4651](acrnn.md#seed-44) | [0.4140](acrnn.md#seed-45) | [0.4525](acrnn.md#seed-46) |
| [LSTM](lstm.md) | [0.4838](lstm.md#seed-42) | [0.4596](lstm.md#seed-43) | [0.4748](lstm.md#seed-44) | [0.4990](lstm.md#seed-45) | [0.5168](lstm.md#seed-46) |
| [DGCNN + DE](dgcnn_de.md) | [0.5354](dgcnn_de.md#seed-42) | [0.5056](dgcnn_de.md#seed-43) | [0.5514](dgcnn_de.md#seed-44) | [0.5443](dgcnn_de.md#seed-45) | [0.5813](dgcnn_de.md#seed-46) |
| [DGCNN + DE-LDS](dgcnn_de_lds.md) | [0.5624](dgcnn_de_lds.md#seed-42) | [0.5302](dgcnn_de_lds.md#seed-43) | [0.5020](dgcnn_de_lds.md#seed-44) | [0.5709](dgcnn_de_lds.md#seed-45) | [0.5535](dgcnn_de_lds.md#seed-46) |
| [DGCNN + PSD](dgcnn_psd.md) | [0.5457](dgcnn_psd.md#seed-42) | [0.5000](dgcnn_psd.md#seed-43) | [0.5095](dgcnn_psd.md#seed-44) | [0.5093](dgcnn_psd.md#seed-45) | [0.5479](dgcnn_psd.md#seed-46) |
| [DGCNN + PSD-LDS](dgcnn_psd_lds.md) | [0.5087](dgcnn_psd_lds.md#seed-42) | [0.5078](dgcnn_psd_lds.md#seed-43) | [0.5289](dgcnn_psd_lds.md#seed-44) | [0.5035](dgcnn_psd_lds.md#seed-45) | [0.5636](dgcnn_psd_lds.md#seed-46) |
| [CDCN + DE-LDS](cdcn.md) | [0.4829](cdcn.md#seed-42) | [0.5147](cdcn.md#seed-43) | [0.5069](cdcn.md#seed-44) | [0.5053](cdcn.md#seed-45) | [0.4896](cdcn.md#seed-46) |

索引中的数值为该 seed 的试次级被试平均 Macro-F1。点击数值可直接跳到该 Run 的曲线、混淆矩阵和柱状图。 [原始汇总报告](../../../../../runs/exp-001-cuda-control/v2-only.j3OnZdnc/v2-baseline-report/report.md)
