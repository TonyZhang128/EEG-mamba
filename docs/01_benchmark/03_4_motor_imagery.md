# 运动想象协议

## 1. BCI Competition IV 2a

**输入与标签。** 使用 9 人的 `T` 会话，22 导 EEG，250 → 128 Hz。四类标签为左手（1）、右手（2）、双脚（3）、舌头（4）。以 `.mat` 的 `trial` 为 cue 样本，取 cue+[2,6) s，4 s 窗、4 s 步长，每 trial 一个窗。事件在试点用 MOABB 1.4.3 的 BNCI2014_001 核验。 [配置](../../configs/motor_imagery/bci2a.yaml)

**划分与预处理。** 按 subject 做 9 折 LOSO，每折 8 人训练、1 人测试。固定基线无独立验证折，使用全量合格窗。A0 选导解码、重采样、按 cue 切窗；A1 加 0.5–45 Hz 零相位带通和 50 Hz 陷波；A2 对 NaN/Inf、平直（std <1 µV）及可核验削顶应用硬剔除，高幅值和 MAD 记质量；A3 逐窗逐通道做 z-score。所有档共用候选窗口，2,592 个试次窗均通过硬剔除检查。 [划分、公式和产物](02_splits_preprocessing.md#5-bci-2a)

**基线与评价。** 比较 B1（Welch log band power + Hjorth）、B1a（Welch log band power）与 B3（Riemannian 切线空间）；均用固定 `LinearSVC(C=1.0)`。每折只用 8 名训练被试拟合中位数、scaler、分类器及 B3 参考。B2 仅通过 ICA 门槛后启用。逐测试 trial 分类，在被试内按四类计算 Macro-F1，零除贡献为 0；报 Balanced Accuracy、每类 F1，跨被试报告无权均值和样本标准差。B1 A3−A0 在同一有效窗上比较，按被试配对 bootstrap 10,000 次报 95% CI，其余差值按探索性分析。 [基线规格](04_baselines.md#2-多数据集经典基线)

**覆盖与实现。** 每折测试被试的每类至少 10 个有效 trial；2a 实测每人每类 72 个，9／9 通过。正式 `20261208-bci2a-formal-loso` 入口产出 B1、B3 的 Macro-F1 和 Balanced Accuracy，汇总用总体标准差（`ddof=0`）；B1a 的特征已落盘，配对区间见实验汇总。 [正式入口](../../scripts/cross_task/multidataset_formal_train.py) · [EXP-039 BCI 2a 预处理基线](../03_Methods_Experiments/motor_imagery/EXP-039_bci2a_preprocessing_baseline.md)

## 2. BCI Competition IV 2b

**输入与标签。** 使用 9 人的 `T` 会话，C3、Cz、C4 三导 EEG，250 → 128 Hz。两类为左手（1）、右手（2）。以 `.mat` 的 `trial` 为 cue 样本，取 cue+[3,7.5) s，4.5 s 窗、4.5 s 步长，每 trial 一个窗。事件在试点用 MOABB 1.4.3 的 BNCI2014_004 核验。 [配置](../../configs/motor_imagery/bci2b.yaml)

**划分与预处理。** 按 subject 做 9 折 LOSO，每折 8 人训练、1 人测试。固定基线无独立验证折，使用全量合格窗。A0 选导解码、重采样、按 cue 切窗；A1 加 0.5–45 Hz 零相位带通和 50 Hz 陷波；A2 对 NaN/Inf、平直（std <1 µV）及可核验削顶应用硬剔除，高幅值和 MAD 记质量；A3 逐窗逐通道做 z-score。所有档共用候选窗口，3,680 个试次窗均通过硬剔除检查。 [划分、公式和产物](02_splits_preprocessing.md#6-bci-2b)

**基线与评价。** 比较 B1（Welch log band power + Hjorth）、B1a（Welch log band power）与 B3（Riemannian 切线空间）；均用固定 `LinearSVC(C=1.0)`。每折只用 8 名训练被试拟合中位数、scaler、分类器及 B3 参考。B2 仅通过 ICA 门槛后启用。逐测试 trial 分类，在被试内按两类计算 Macro-F1，零除贡献为 0；报 Balanced Accuracy、每类 F1，跨被试报告无权均值和样本标准差。B1 A3−A0 在同一有效窗上比较，按被试配对 bootstrap 10,000 次报 95% CI，其余差值按探索性分析。 [基线规格](04_baselines.md#2-多数据集经典基线)

**覆盖与实现。** 每折测试被试的每类至少 10 个有效 trial；2b 实测每人每类 200–220 个，9／9 通过。正式 `20261208-bci2b-formal-loso` 入口产出 B1、B3 的 Macro-F1 和 Balanced Accuracy，汇总用总体标准差（`ddof=0`）；B1a 的特征已落盘，配对区间见实验汇总。 [正式入口](../../scripts/cross_task/multidataset_formal_train.py) · [EXP-040 BCI 2b 预处理基线](../03_Methods_Experiments/motor_imagery/EXP-040_bci2b_preprocessing_baseline.md)

## 3. 版本

两套任务流程均沿用 BP-002 v1.1 的 BCI 规则与 v1.3 统计口径。对照结果分别纳入六项多数据集主检验。 [历史协议](../archive/Protocol_History.md#bp-002-版本历史) · [跨任务统计规则](README.md#2-跨任务统计)
