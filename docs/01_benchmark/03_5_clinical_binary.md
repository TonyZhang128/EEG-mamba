# 临床 EEG 二分类协议

## 1. CUCOVID

**输入与标签。** 21 导 EEG，200 → 128 Hz，COVID（1）与 control（0）。172 人中 170 人有可评价记录（87／83）。片段仅取可核验的无光刺激闭眼静息。按 `events.tsv` 用睁／闭眼事件和记录间隙分段，扣除 photic/recovery，不可核验的受影响闭眼段整段排除；孤立且无佐证的闪光和 `LLAMANDO` 在主分析只作质量标记。33 位带 `recuperacion` 标记的被试中，29 位其后无新睁眼标记而记录仍继续 32.6–118.6 s（中位 75.0 s），协议按恢复期起点解释该事件。 [事件边界算法、配置和产物](02_splits_preprocessing.md#7-cucovid)

**划分与预处理。** seed 42，按 COVID/control 分层，train／val／test 为 118／26／26 人（61:57／13:13／13:13），被试各集合互斥。A0 选导、解码、重采样，在合格闭眼片段内切 4 s 窗、2 s 步长；A1 加 0.5–45 Hz 零相位带通和 60 Hz 陷波；A2 硬剔除含 NaN/Inf、平直（std <1 µV）或可核验 ADC 削顶的窗，幅度和 MAD 仅记质量；A3 逐窗逐通道 z-score。主分析训练与测试用全量合格窗，各臂复用候选索引并在 A3 有效窗上做主比较。

**基线与选模。** B1 用 Welch log band power + Hjorth，B1a 用 Welch log band power；训练集拟合中位数、`StandardScaler` 和固定 `LinearSVC(C=1.0)`。正式入口直接用固定配置，验证集用于预设复核或敏感性分析；需要选模时只用验证数据。B2 通过 ICA 门槛后启用。 [基线规格](04_baselines.md#2-多数据集经典基线)

**测试与覆盖。** 对每人平均窗口 `decision_function`，均值 ≥0 判为 COVID。在测试被试之间计算 Macro-F1、Balanced Accuracy、AUC，若仅剩一个真实类别，该档不可评价且后两项记缺失。单个被试无有效窗时剔除并报告。主比较为 B1 A3−A0，按 subject 配对 bootstrap 10,000 次报 95% CI；其余比较属探索性。排除后每组至少 50 人、5,000 窗，并保留至少 80% 的可评价被试。全量索引与 A3 掩码均含 COVID 87 人／17,162 窗、control 83 人／19,108 窗，通过门槛。

**敏感性与解释。** `LLAMANDO` 敏感性复用主方案 split 和模型，排除与标记重叠的窗；零时长标记按前后各 2 s 处理，分组报告损失窗、损失被试与 subject-level 指标。26 名测试被试在冻结前已用于此分析（13／13），该敏感性不参与主判定；正式 CUCOVID 的确认性结论按 exploratory 处理，独立重复可另作证据。见 `20261208-cucovid-llamando-sensitivity` 与正式 `20261208-cucovid-formal-b1`。 [EXP-041 CUCOVID 预处理基线](../03_Methods_Experiments/clinical_binary/EXP-041_cucovid_preprocessing_baseline.md)

## 2. NMT

**输入与标签。** 19 导 EEG，200 → 128 Hz，normal（0）与 abnormal（1）。2,417 人各一条 recording，2002 normal／415 abnormal。Zenodo `Labels.csv` 的 `recordname` 与 BIDS sidecar 的 `OriginalFilename` 一对一匹配 2417／2417，无重复或未匹配；源 `loc` 仅记录来源。 [标签审计](../03_Methods_Experiments/clinical_binary/EXP-042_evidence/nmt_g1_audit.json)

**划分与预处理。** seed 42，按标签分层，1692／363／362 人，normal:abnormal 为 1401:291／301:62／300:62；同一被试的 recording 与所有窗随组。A0 选导、解码并按 `unit_scale: 1000` 纠正不一致的 EDF 单位，再重采样并切 4 s／2 s 窗；A1 加 0.5–45 Hz 零相位带通和 50 Hz 陷波；A2 关闭 EDF rail 检测，仅对 NaN/Inf 或平直（std <1 µV）硬剔除，幅度和 MAD 作为质量标记；A3 逐窗逐通道 z-score。正式报告披露单位校正并在敏感性分析复核。各臂共享候选索引和同一组训练抽样窗，训练窗按 recording 分层、上限 100,000；验证和测试使用全量合格窗。 [划分、标度公式和产物](02_splits_preprocessing.md#8-nmt)

**基线与选模。** B1 用 Welch log band power + Hjorth，B1a 用 Welch log band power；训练集拟合中位数、`StandardScaler` 和固定 `LinearSVC(C=1.0)`。正式入口直接用固定配置；任何选模或调参均限验证数据。B2 通过 ICA 门槛后启用。 [基线规格](04_baselines.md#2-多数据集经典基线)

**测试与覆盖。** 在每条 recording 内平均窗口 `decision_function`，均值 ≥0 判 abnormal。按测试 recording 计算 Macro-F1、Balanced Accuracy、AUC；单真实类别的 Balanced Accuracy、AUC 记缺失。主比较 B1 A3−A0 在同一 A3 有效窗上进行，以 subject 为单位配对 bootstrap 10,000 次报 95% CI；每人一条 recording，二者一一对应。其余比较属探索性。每类需 ≥100 个训练 subject、≥50 个验证 subject、≥50 个测试 subject；各 split 均需两类。正式 A3 索引覆盖全部 2,417 人及 877,202 窗，达到门槛。

**进度与重复。** G1 于 2026-12-08 通过，冻结正式 Run `20261208-nmt-formal-b1` 完成采样 seed 42，43／44 待补。共用冻结划分，比较时先算各采样 seed 差值再做同步被试重采样。NMT 覆盖若复核失败，跨任务主判定按五项中的至少四项处理。 [EXP-042 NMT 预处理基线](../03_Methods_Experiments/clinical_binary/EXP-042_nmt_preprocessing_baseline.md) · [跨任务统计](README.md#2-跨任务统计)

## 3. 版本

两项任务均沿用 BP-002 v1.3，正式固定留出入口的输出为每独立单元分数、各档 Macro-F1、Balanced Accuracy，以及两类都存在时的 AUC 与主对照区间。 [正式入口](../../scripts/cross_task/multidataset_formal_train.py) · [历史协议](../archive/Protocol_History.md#bp-002-版本历史)
