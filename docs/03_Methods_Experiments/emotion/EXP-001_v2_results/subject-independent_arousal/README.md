# 跨被试 Arousal 正式 Baseline

每个配置在 seed 42–46 各运行一次，共 45 个 Run。每个 seed 独立训练一个 cohort 模型，训练、验证和测试分别为 20/6/6 人。平均试次级 Macro-F1 最高的配置是 DGCNN + PSD-LDS。 [实验总览](../README.md)

## 五种子的模型比较

每个 seed 先对测试被试取无权均值，再计算五个 seed 的均值和样本标准差。有效 seed 数为 5。各模型页提供逐 seed 结果和逐被试指标。

| 配置 | 输入 | Macro-F1 | Accuracy | Macro Precision | Macro Recall | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [DGCNN + PSD-LDS](dgcnn_psd_lds.md) | PSD-LDS | 0.4589 ± 0.0506 | 0.5617 ± 0.0580 | 0.5063 ± 0.0314 | 0.5162 ± 0.0199 | 0.5162 ± 0.0199 | 0.5344 ± 0.0241 |
| [CDCN + DE-LDS](cdcn.md) | DE-LDS | 0.4469 ± 0.0412 | 0.4908 ± 0.0475 | 0.4991 ± 0.0417 | 0.5047 ± 0.0317 | 0.5047 ± 0.0317 | 0.4921 ± 0.0446 |
| [LSTM](lstm.md) | Raw EEG | 0.4294 ± 0.0235 | 0.5417 ± 0.0503 | 0.4657 ± 0.0624 | 0.5054 ± 0.0178 | 0.5054 ± 0.0178 | 0.5144 ± 0.0233 |
| [TSception](tsception.md) | Raw EEG | 0.4255 ± 0.0189 | 0.5383 ± 0.0399 | 0.4354 ± 0.0616 | 0.5109 ± 0.0246 | 0.5109 ± 0.0246 | 0.5267 ± 0.0557 |
| [DGCNN + DE-LDS](dgcnn_de_lds.md) | DE-LDS | 0.4127 ± 0.0478 | 0.5250 ± 0.0430 | 0.4360 ± 0.0680 | 0.4987 ± 0.0318 | 0.4987 ± 0.0318 | 0.4907 ± 0.0275 |
| [EEGNet](eegnet.md) | Raw EEG | 0.4109 ± 0.0305 | 0.5383 ± 0.0687 | 0.4163 ± 0.0580 | 0.4871 ± 0.0198 | 0.4871 ± 0.0198 | 0.5313 ± 0.0218 |
| [ACRNN](acrnn.md) | Raw EEG | 0.3772 ± 0.0225 | 0.5517 ± 0.0271 | 0.3819 ± 0.0799 | 0.4943 ± 0.0086 | 0.4943 ± 0.0086 | 0.4909 ± 0.0608 |
| [DGCNN + PSD](dgcnn_psd.md) | PSD | 0.3724 ± 0.0087 | 0.5375 ± 0.0248 | 0.3562 ± 0.0443 | 0.5040 ± 0.0053 | 0.5040 ± 0.0053 | 0.5330 ± 0.0367 |
| [DGCNN + DE](dgcnn_de.md) | DE | 0.3645 ± 0.0383 | 0.5333 ± 0.0637 | 0.3552 ± 0.0361 | 0.4951 ± 0.0141 | 0.4951 ± 0.0141 | 0.5422 ± 0.0334 |

## DGCNN 特征配对

表中差值按同一 seed 做左侧减右侧，再汇总五个差值。每组比较使用相同架构、划分、训练预算和指标。

| 配置差值 | 共同 Seed | Δ Macro-F1 | Δ Accuracy | Δ Macro Precision | Δ Macro Recall | Δ Balanced Accuracy | Δ ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| DGCNN + PSD − DGCNN + DE | 42, 43, 44, 45, 46 | +0.0078 ± 0.0457 | +0.0042 ± 0.0741 | +0.0011 ± 0.0670 | +0.0089 ± 0.0140 | +0.0089 ± 0.0140 | -0.0092 ± 0.0195 |
| DGCNN + PSD-LDS − DGCNN + DE-LDS | 42, 43, 44, 45, 46 | +0.0462 ± 0.0835 | +0.0367 ± 0.0915 | +0.0703 ± 0.0779 | +0.0175 ± 0.0385 | +0.0175 ± 0.0385 | +0.0436 ± 0.0372 |
| DGCNN + DE-LDS − DGCNN + DE | 42, 43, 44, 45, 46 | +0.0482 ± 0.0609 | -0.0083 ± 0.0678 | +0.0808 ± 0.0876 | +0.0036 ± 0.0443 | +0.0036 ± 0.0443 | -0.0515 ± 0.0375 |

## 训练与验证 Loss

每个 epoch 先在同一 Run 内对训练单元取平均，再计算五种子的均值和样本标准差。实线表示均值，阴影表示 ±1 样本标准差。各面板的纵轴按本模型的数值范围缩放。

![跨被试 Arousal 九个配置的训练与验证 Loss](../../../../figs/EXP-001/formal/subject-independent_arousal_loss.png)

## 试次级混淆矩阵

每个面板对五个 seed 的试次级混淆计数求和，再按真实类别归一化。同一试次可能在多个 seed 中进入测试集。图中计数对应预测记录数，用于描述错误方向。

![跨被试 Arousal 九个配置的试次级混淆矩阵](../../../../figs/EXP-001/formal/subject-independent_arousal_confusion.png)

## 原汇总报告图表

点为各 seed 的被试均值，误差线为 seed 间样本标准差。

![跨被试 Arousal Raw EEG 模型对比](../../../../figs/EXP-001/formal/subject-independent_arousal_raw_models.png)

![跨被试 Arousal 频带特征模型对比](../../../../figs/EXP-001/formal/subject-independent_arousal_feature_models.png)

[Raw EEG 与 DGCNN 特征配置](../../../../figs/EXP-001/formal/subject-independent_arousal_input_types.png) · [LSTM 固定配置种子分布](../../../../figs/EXP-001/formal/subject-independent_arousal_lstm_ablation.png)

## Run 索引

| 配置 | Seed 42 | Seed 43 | Seed 44 | Seed 45 | Seed 46 |
| --- | --- | --- | --- | --- | --- |
| [EEGNet](eegnet.md) | [0.4095](eegnet.md#seed-42) | [0.3811](eegnet.md#seed-43) | [0.4051](eegnet.md#seed-44) | [0.4618](eegnet.md#seed-45) | [0.3970](eegnet.md#seed-46) |
| [TSception](tsception.md) | [0.4255](tsception.md#seed-42) | [0.4268](tsception.md#seed-43) | [0.4540](tsception.md#seed-44) | [0.4195](tsception.md#seed-45) | [0.4014](tsception.md#seed-46) |
| [ACRNN](acrnn.md) | [0.3875](acrnn.md#seed-42) | [0.4097](acrnn.md#seed-43) | [0.3648](acrnn.md#seed-44) | [0.3507](acrnn.md#seed-45) | [0.3732](acrnn.md#seed-46) |
| [LSTM](lstm.md) | [0.4072](lstm.md#seed-42) | [0.4377](lstm.md#seed-43) | [0.4544](lstm.md#seed-44) | [0.4457](lstm.md#seed-45) | [0.4019](lstm.md#seed-46) |
| [DGCNN + DE](dgcnn_de.md) | [0.4023](dgcnn_de.md#seed-42) | [0.4014](dgcnn_de.md#seed-43) | [0.3392](dgcnn_de.md#seed-44) | [0.3649](dgcnn_de.md#seed-45) | [0.3150](dgcnn_de.md#seed-46) |
| [DGCNN + DE-LDS](dgcnn_de_lds.md) | [0.3976](dgcnn_de_lds.md#seed-42) | [0.3914](dgcnn_de_lds.md#seed-43) | [0.4730](dgcnn_de_lds.md#seed-44) | [0.4485](dgcnn_de_lds.md#seed-45) | [0.3531](dgcnn_de_lds.md#seed-46) |
| [DGCNN + PSD](dgcnn_psd.md) | [0.3699](dgcnn_psd.md#seed-42) | [0.3620](dgcnn_psd.md#seed-43) | [0.3834](dgcnn_psd.md#seed-44) | [0.3675](dgcnn_psd.md#seed-45) | [0.3791](dgcnn_psd.md#seed-46) |
| [DGCNN + PSD-LDS](dgcnn_psd_lds.md) | [0.4735](dgcnn_psd_lds.md#seed-42) | [0.4666](dgcnn_psd_lds.md#seed-43) | [0.3743](dgcnn_psd_lds.md#seed-44) | [0.5107](dgcnn_psd_lds.md#seed-45) | [0.4695](dgcnn_psd_lds.md#seed-46) |
| [CDCN + DE-LDS](cdcn.md) | [0.4890](cdcn.md#seed-42) | [0.4395](cdcn.md#seed-43) | [0.4339](cdcn.md#seed-44) | [0.3883](cdcn.md#seed-45) | [0.4837](cdcn.md#seed-46) |

索引中的数值为该 seed 的试次级被试平均 Macro-F1。点击数值可直接跳到该 Run 的曲线、混淆矩阵和柱状图。 [原始汇总报告](../../../../../runs/exp-001-cuda-control/v2-only.j3OnZdnc/v2-baseline-report/report.md)
