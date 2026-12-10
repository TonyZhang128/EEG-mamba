# 睡眠分期协议

## 1. HMC 输入与标签

HMC 151 名被试，使用 F4-M1、C4-M1、O2-M1、C3-M2 四导 EEG；256 → 128 Hz。按 `_sleepscoring.edf` 的注释切 30 s 无重叠 epoch，标签 W、N1、N2、N3、R。跳过 Lights off/on、Annotation 等非分期事件，`_sleepscoring.txt` 用于核对并记录偏差。 [数据与质量](01_datasets.md#2-队列与数据质量) · [配置](../../configs/sleep/hmc.yaml)

## 2. 划分与预处理

先核验纳入清单并冻结划分。按主导睡眠分期近似分层，seed 42，106／22／23 人分别进入 train／val／test。同一被试的所有 epoch 随组。候选 137,243 epoch，全量纳入相应集合并在各档共用索引。

A0 选导联、解码、重采样、按标注切 epoch；A1 加 0.5–45 Hz 零相位带通和 50 Hz 陷波；A2 硬剔除含 NaN/Inf、任一通道平直（std <1 µV）或可核验 EDF ADC 削顶的 epoch。高幅值与 MAD 只记质量；A3 对 A2 有效 epoch 逐窗逐通道 z-score。SN032 依统一规则保留 97／1,188 epoch，主方案保留该被试。 [划分、公式和产物](02_splits_preprocessing.md#4-hmc)

## 3. 基线、测试和报告

- B1 为 Welch log band power + Hjorth，B1a 为 Welch log band power，均用固定 `LinearSVC(C=1.0)`。仅在训练折拟合中位数填补、`StandardScaler` 和分类器。正式固定基线直接执行登记配置，敏感性使用验证集；B2 通过 ICA 门槛后启用。 [基线定义](04_baselines.md#2-多数据集经典基线)
- 逐测试 epoch 预测，在每名被试的 epoch 上算五类 Macro-F1，再报告被试无权均值、样本标准差和全集池化指标；另报 Balanced Accuracy、每类 F1。Macro-F1 按五个固定标签计，零除贡献为 0。
- 主比较为 B1 A3−A0，在同一 A3 有效 epoch 上评估，按 subject 配对 bootstrap 10,000 次并报 95% CI。另报各档、各分期保留率与质量标记率，其他臂差值按探索性报告。
- 正式 `20261208-hmc-formal-b1` 的被试汇总用总体标准差（`ddof=0`），入口输出 Macro-F1、Balanced Accuracy、逐被试与池化结果；配对区间见实验汇总。 [正式入口](../../scripts/cross_task/multidataset_formal_train.py) · [EXP-038 HMC 预处理基线](../03_Methods_Experiments/sleep/EXP-038_hmc_preprocessing_baseline.md)

## 4. 覆盖门槛、敏感性与版本

每个 split 的 W／N1／N2／N3／R 各需至少 100 个 A3 有效 epoch。正式前按实际 epoch 报告，主导分期人数单独用于描述划分。由 A3 mask 按 subject 划分核验：

| 集合 | W | N1 | N2 | N3 | R |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 13,891 | 9,375 | 34,220 | 18,811 | 15,182 |
| Validation | 2,880 | 2,056 | 6,663 | 3,909 | 2,607 |
| Test | 3,403 | 2,088 | 7,619 | 3,748 | 2,835 |

SN032 敏感性用相同 train/val 划分，在训练中比较纳入、排除 SN032，评价用同一验证集；报告 val Macro-F1、Balanced Accuracy、每类 F1，主判定使用主方案。证据为 Run `20261208-hmc-sn032-sensitivity`。执行 BP-002 v1.1 的 HMC 规则与 v1.3 统计口径。 [历史协议](../archive/Protocol_History.md#bp-002-版本历史)
