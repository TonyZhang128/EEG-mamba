# 情绪分类协议

## 1. DEAP 输入与标签

使用官方 128 Hz MATLAB 预处理版。32 名被试各 40 个 trial，每个 trial 取 32 导 EEG，含 3 s 刺激前基线和 60 s 刺激期。分别执行 valence、arousal 二分类。采用 `bounds=[5,5]`，先判低类，即 ≤5 为低类（0），>5 为高类（1）。上下界不同时，下界归低类，上界归高类，中间评分的 trial 剔除。当前 valence 为 572／708，arousal 为 543／737。 [数据来源与质量](01_datasets.md#2-队列与数据质量) · [有效配置](../../configs/emotion/deap.yaml)

## 2. 划分与波形处理

| 协议 | train／val／test | 隔离与模型 |
| --- | --- | --- |
| Subject-dependent | 每人 24／8／8 个 trial | 按任务标签分层、组内打乱，余下 trial 补齐；每人一个模型，同 trial 的窗只属于一个集合 |
| Subject-independent | 20／6／6 人 | 按 seed 打乱被试，每人全部 trial 随组；每组训练一个模型，同 seed 的两个任务使用相同被试划分 |

两套协议均为每任务 seed 42–46。不同表示共用试次划分，按 `splits.json` 及其哈希复核。跨 seed 的测试被试可能重复；LOSO 可作补充。

先确定分组，再从刺激期扣除同一 trial 刺激前 3 s 的逐通道、逐相位均值。默认 1 s 窗、1 s 步长，共 60 窗；Raw、DE、PSD、DE-LDS、PSD-LDS 共用格点。Raw 按通道用训练窗所有时间点拟合 z-score；频带特征按通道×频带用训练窗拟合，验证和测试复用训练统计。LDS 逐 trial 平滑，适用完整 trial 离线评价。模型用官版 128 Hz 波形，整试次 EEGMamba 是例外，取一个 60 s 窗并在模型内部插值到 200 Hz。基线校正 `dc_mean` 和 `none` 作为单独登记的对照。 [公式、拟合维和缓存](02_splits_preprocessing.md#1-deap)

## 3. 基线训练与选模

- Raw EEG 1 s 使用 EEGNet、EEG Conformer、TSception、ACRNN、Conv-LSTM；Raw 整试次使用预训练 EEGMamba。频带模型用 DGCNN（DE、DE-LDS、PSD、PSD-LDS）、CDCN（DE-LDS）和 FAT（DE-LDS）。Raw 与频带特征分组报告，DE 与 PSD 用同一 DGCNN 受控比较。 [基线规格](04_baselines.md#1-deap-情绪分类)
- 主入口默认 AdamW、30 epoch、batch 64、学习率 0.001、weight decay 0.0001、梯度裁剪 1.0。EEGMamba 使用 batch 8、学习率 $10^{-4}$、weight decay $5\times10^{-2}$。具体训练参数和设备以该 Run 的有效配置为准。v2.0 初始默认 CPU；当前可配置设备。 [训练设备](../../README.md#13-训练设备) · [评估入口](../../scripts/emotion/evaluate_deap_baselines.py)
- Baseline 固定训练上限。Tuned 比较 baseline 和 regularized，两者上限同为 30 epoch；后者可调整容量、Dropout、学习率或 batch，启用 validation plateau、耐心 6 epoch 的 Early Stopping、weight decay 0.001，Raw 训练可加标准差 0.02 的标准化单位 Gaussian 噪声。LSTM 消融预先登记 baseline、compact、stable、regularized。
- 以验证 trial Macro-F1 最大选 checkpoint；并列取验证窗口交叉熵最小，其次取最早 epoch。候选验证分数仍并列时取先列出的候选。Tuned 只对选中的模型评估测试。训练与验证曲线用窗口级交叉熵、Accuracy；训练曲线基于本轮 minibatch。跨被试曲线在每个 epoch 只平均当轮仍运行的模型。
- Run 记录 YAML 和有效配置、数据和源码指纹、依赖和 Git 状态、划分、训练日志、候选验证分、所选 checkpoint、标准化器、窗口／试次预测、指标和图像。Smoke Test 使用 1 人或跨被试 2／1／1 人、每 trial 前 2 窗、2 epoch，核验流程。

## 4. 测试与报告

同一 trial 的测试窗口先平均正类概率，$\bar p_{\text{high}}\ge0.5$ 判高类。EEGMamba 每 trial 只有一个窗，直接使用该窗概率。主指标为 trial 级 Macro-F1。输出 Accuracy、Macro Precision、Macro Recall、Balanced Accuracy、ROC-AUC；固定标签 `[0,1]`、零除贡献为 0，测试单元仅有一类真实标签时 Balanced Accuracy 与 ROC-AUC 写 `null`。

每个 seed、任务、协议按测试被试输出完整 trial 指标，再对被试无权平均，报告样本标准差和池化 trial 指标。跨 seed 汇总逐次被试均值、样本标准差、分布与有效组数。配对对照使用相同 seed 与划分哈希。混淆矩阵按所有测试 trial 池化，给计数和按真实类别行归一化两版。另报各被试 Accuracy、Macro-F1、训练／验证曲线，以及按协议×任务分组的模型与表示对照图。跨 seed 的分布用于描述重复运行波动。

## 5. 来源与版本

采用 LibEER 的预设比例、标签边界、试次分组、基线校正与频带特征。参考实现固定在 `dddff9776dbdae21195fe320dff0a5ba61628a18`。LibEER 各入口的验证和 checkpoint 处理存在差异；本协议的正式配置均有独立验证集。 [论文](https://arxiv.org/html/2410.09767v3) · [预设](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/docs/PresetSetting.md) · [参数](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/docs/SettingParameters.md) · [划分实现](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/data_utils/split.py) · [预处理实现](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/data_utils/preprocess.py)

| 版本 | 日期 | 变更与影响 |
| --- | --- | --- |
| v2.0 | 2026-11-27 | 对齐 LibEER 三路划分和标签边界，统一试次评价、Braindecode Raw 模型、频带特征、训练与记录。见 [EXP-001 DEAP 基线](../03_Methods_Experiments/emotion/EXP-001_deap_baselines.md) |
| v2.1 | 2026-12-01 | 增加 EEG Conformer 与 FAT。见 [EXP-003 DEAP 差距分析](../03_Methods_Experiments/emotion/EXP-003_deap_gap_analysis.md) |
| v2.2 | 2026-12-02 | 增加预训练 EEGMamba，使用 60 s 窗及模型内 128→200 Hz 插值。见 [EXP-004 EEGMamba 基线](../03_Methods_Experiments/emotion/EXP-004_eegmamba_baseline.md) |

当前沿用 v2.2。 [历史编号映射](README.md#4-版本变更与历史映射) · [180 个正式 Run 结果索引](../03_Methods_Experiments/emotion/EXP-001_v2_results/README.md)
