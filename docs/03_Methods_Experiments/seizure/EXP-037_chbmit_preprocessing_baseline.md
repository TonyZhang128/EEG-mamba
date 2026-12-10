# EXP-037：CHB-MIT 预处理有效性基线

状态：完成（2026-12-08）。关联 RQ-005 / H-005；协议见 [癫痫检测协议](../../01_benchmark/03_2_seizure.md)、[划分与预处理](../../01_benchmark/02_splits_preprocessing.md#3-chb-mit) 与 [Benchmark 基线](../../01_benchmark/04_baselines.md#2-多数据集经典基线)。跨任务判定汇总在 [多数据集统计口径](../../01_benchmark/README.md#2-跨任务统计) 与 [研究结果](../../04_Research_Findings.md)；本记录只保留 CHB-MIT。

## 目的与判定标准

H-005 在 CHB-MIT 上的子检验：完整预处理（A3）相对格式基线（A0）的 patient macro-F1 提升，按 patient 配对 bootstrap 的 95% CI 下界 > 0。主指标为 macro-F1，另报 balanced accuracy、AUC、每类 F1 与事件级次要指标（每次发作是否至少命中一个阳性窗、每小时误报数）。CI 跨零或为负时，该任务记为无正向证据，不做事后改判。

## 协议与配置

- 数据、标签、划分、预处理、基线与指标全部按 [癫痫检测协议](../../01_benchmark/03_2_seizure.md) 执行，本记录不重复规则。
- 本实验使用 B1（log band power + Hjorth）与 B1a（仅 log band power）的 A0–A3 四档；B2 因 ICA 纳入门槛（G3）未核验而未执行，B3 不适用。
- Primary Cohort 22 人（chb09 归档 Exploratory）；5 折 × 5 次 grouped CV，seed 42–46。每折训练保留全部发作窗并抽非发作窗补至 100,000，测试使用全量合格窗；四档复用同一候选窗与掩码。
- 主矩阵固定 `LinearSVC(C=1.0)`；`C ∈ {0.1, 1, 10}` 敏感性只用训练/验证数据单独报告，测试集只评价一次。
- 配置 [chbmit.yaml](../../../configs/seizure/chbmit.yaml)；入口 [chbmit_cv_train.py](../../../scripts/seizure/chbmit_cv_train.py)；正式 Run `20261208-chbmit-primary-cv`，store `chbmit-primary-v1`。

## 可追溯信息

| 项目 | 值 |
| --- | --- |
| store SHA-256 | `ca5b4c98887e647e50fb8c695927c584d04eb8a8a23bb44499f9f7cc2ef8c248` |
| split SHA-256 | `b5267636a1b49f70a3d137e65d110ca31346c40b814ffda10f2485a233cf30e4` |
| 正式 Run | `20261208-chbmit-primary-cv`（`metrics.json`、`metadata/leakage_audit.json`、源码快照） |
| 试点与门槛证据 | [EXP-037 试点报告](EXP-037_evidence/pilot_report.md) |
| 队列清单 | `data/chbmit/preprocessed/20261208-chbmit-cohort-v12/metadata/chbmit_cohort.json` |
| 代码 provenance | `run.json:provenance`；试点时为 commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`、dirty |

## 结果

- 试点（3 条 train recording）：10,617 窗；伪迹剔除保留 92.3%，发作窗 73.9%。`chb01_03` 发作窗由旧规则的 3/21 变为 21/21；剩余 24 个被拒发作窗全部是可核验 EDF 削顶。`chb12_27/28/29` 因 CS2 参考/单极导联排除，涉及 13 次发作。
- 覆盖核验：22/23 patient 通过“≥5 个有效发作窗且保留率 ≥50%”；仅 chb09 为 62/139（44.6%），归档 Exploratory。全量 A3 发作窗保留 5,296/5,515（96.0%），非发作窗 99.72%。
- 全量预处理 `20261208-chbmit-primary-full-preprocess`：654 recording、1,613,363 窗口，8 张特征表。
- 正式 CV（`20261208-chbmit-primary-cv`）：完整预处理 patient macro-F1 **0.4222 ± 0.0427** vs 格式基线 **0.4654 ± 0.0763**；Δ = **−0.0432**，95% CI **[−0.0643, −0.0203]**。完整预处理显著低于格式基线。

## 分析

- 在固定 B1 特征族与 `C=1.0` 下，逐窗逐通道 z-score 让 Hjorth `activity` 退化并从特征中移除，可能丢失发作段的绝对幅度信息；这与负向点估计一致，但不是因果证明。
- CHB 的发作窗稀少，且真实 EDF 削顶会移除部分发作窗；22 人 CV 的 patient 级 CI 仍可能偏窄，事件级指标应作为补充。
- 结论绑定于频域 + Hjorth + 线性 SVM，不外推到深度模型。

## 结论与后续行动

CHB-MIT 不提供 H-005 的正向证据，按“方向性负向”报告，不进入跨任务正向计数。后续若要区分“z-score 损失幅度信息”与“特征族限制”，需单独登记实验（例如保留 activity 的 A3 变体或 A2 vs A3 配对比较），不得在测试集上调参。B2 需先通过 ICA 纳入门槛，并检查 ICA 对发作窗的影响。
