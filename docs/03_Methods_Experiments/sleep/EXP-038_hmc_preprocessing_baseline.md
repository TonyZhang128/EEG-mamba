# EXP-038：HMC 预处理有效性基线

状态：完成（2026-12-08）。关联 RQ-005 / H-005；协议见 [睡眠分期协议](../../01_benchmark/03_3_sleep.md)、[划分与预处理](../../01_benchmark/02_splits_preprocessing.md#4-hmc) 与 [Benchmark 基线](../../01_benchmark/04_baselines.md#2-多数据集经典基线)。跨任务判定汇总在 [多数据集统计口径](../../01_benchmark/README.md#2-跨任务统计) 与 [研究结果](../../04_Research_Findings.md)；本记录只保留 HMC。

## 目的与判定标准

H-005 在 HMC 上的子检验：完整预处理（A3）相对格式基线（A0）的 subject macro-F1 提升，按 subject 配对 bootstrap 的 95% CI 下界 > 0。主指标为五类 macro-F1，另报 balanced accuracy、每类 F1、被试无权均值与全集池化指标。CI 跨零或为负时，该任务记为无正向证据。

## 协议与配置

- 数据、标签、划分、预处理、基线与指标按 [睡眠分期协议](../../01_benchmark/03_3_sleep.md) 执行。
- 本实验使用 B1 与 B1a 的 A0–A3 四档；B2 因 ICA 纳入门槛（G3）未核验而未执行，B3 不适用。
- 151 人，106/22/23 holdout（seed 42）；所有 epoch 随被试归组；四档复用同一候选窗与掩码。
- 主矩阵固定 `LinearSVC(C=1.0)`；正式入口使用登记配置，验证集只用于预注册的 SN032 敏感性。
- 配置 [hmc.yaml](../../../configs/sleep/hmc.yaml)；入口 [multidataset_formal_train.py](../../../scripts/cross_task/multidataset_formal_train.py)；正式 Run `20261208-hmc-formal-b1`，store `hmc-full-v1`。

## 可追溯信息

| 项目 | 值 |
| --- | --- |
| store SHA-256 | `f6caaab68e43affb0a61b52c5b47618be5123631987dc6c9f7342a6be7f7efe1` |
| split SHA-256 | `186600228517ec69724fcf45819807e7c25af0ad5a46056eba6b55e9b755c4fd` |
| 正式 Run | `20261208-hmc-formal-b1`（`metrics.json`、`metadata/leakage_audit.json`、源码快照） |
| 试点与敏感性证据 | [EXP-038 试点报告](EXP-038_evidence/pilot_report.md) |
| 覆盖表 | `runs/20261208-hmc-sn032-sensitivity/metadata/hmc_coverage_by_subject_stage.csv` |
| 代码 provenance | `run.json:provenance`；试点时为 commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`、dirty |

## 结果

- 试点（3 条 train recording）：3,058 epoch，伪迹剔除保留 62.4%；主要损失来自 SN032 与可核验 EDF 削顶。train+val 全量伪迹剔除后有效 109,594/116,334（94.2%）。
- 覆盖核验（`20261208-hmc-test-coverage`）：test 的 W/N1/N2/N3/R 有效 epoch 为 3,403/2,088/7,619/3,748/2,835，均 ≥100。
- 全量预处理 `20261208-hmc-full-preprocess`：151 条记录、137,243 候选 epoch、129,287 个 A3 有效 epoch，8 张特征表。
- SN032 敏感性（相同 22 人验证集）：训练时纳入 91,479 窗 vs 排除 91,382 窗，pooled macro-F1 0.6216 vs 0.6220，被试 macro-F1 0.5809 ± 0.1350 vs 0.5816 ± 0.1353；主方案保留 SN032。
- 正式 holdout（`20261208-hmc-formal-b1`）：完整预处理 subject macro-F1 **0.5428 ± 0.0991** vs 格式基线 **0.5173 ± 0.1101**；pooled 0.5759 vs 0.5518；Δ = **+0.0255**，95% CI **[−0.0009, 0.0539]**。

## 分析

- 点估计为正但 CI 跨零，不能判为正向证据。HMC 只有 4 导 EEG，睡眠分期本身的基线偏弱，预处理效应容易被被试间差异掩盖。
- A3 的逐窗 z-score 会削弱慢波幅度信息，可能压低 N3 的判别力；这是可解释结果，不是实现错误。
- SN032 等记录存在 EDF 削顶，硬剔除后只剩 8.2% epoch；保留该记录可能引入记录级选择偏差，敏感性分析未显示实质差异，但样本量有限。

## 结论与后续行动

HMC 不提供 H-005 的正向证据，按“任务依赖/方向性正向但不确定”报告。后续若要检验慢波信息损失，应把 A3 与保留绝对幅度的变体作为单独实验登记；不得根据测试集调整 z-score 口径。B2 需先通过 ICA 纳入门槛。
