# EXP-039：BCI 2a 预处理有效性基线

状态：完成（2026-12-08）。关联 RQ-005 / H-005；协议见 [运动想象协议](../../01_benchmark/03_4_motor_imagery.md#1-bci-competition-iv-2a)、[划分与预处理](../../01_benchmark/02_splits_preprocessing.md#5-bci-2a) 与 [Benchmark 基线](../../01_benchmark/04_baselines.md#2-多数据集经典基线)。跨任务判定汇总在 [多数据集统计口径](../../01_benchmark/README.md#2-跨任务统计) 与 [研究结果](../../04_Research_Findings.md)；本记录只保留 BCI 2a。

## 目的与判定标准

H-005 在 BCI 2a 上的子检验：完整预处理（A3）相对格式基线（A0）的四类 macro-F1 提升，按 subject 配对 bootstrap 的 95% CI 下界 > 0。测试以 LOSO 的每折测试被试为单位，报告被试无权均值、样本标准差与 balanced accuracy、每类 F1。CI 跨零或为负时，该任务记为无正向证据。

## 协议与配置

- 数据、标签、划分、预处理、基线与指标按 [运动想象协议](../../01_benchmark/03_4_motor_imagery.md#1-bci-competition-iv-2a) 执行。
- 本实验使用 B1 与 B1a 的 A0–A3 四档，另在同一信号上评价 B3（Riemannian 切线空间 + LinearSVC）；B2 因 ICA 纳入门槛（G3）未核验而未执行。
- 9 人按 subject 做 9 折 LOSO，每折 8 人训练、1 人测试；固定基线无独立验证折，训练窗全量，各折只用训练被试拟合中位数、`StandardScaler`、分类器与 B3 参考。
- 主矩阵固定 `LinearSVC(C=1.0)`；测试集只评价一次。
- 配置 [bci2a.yaml](../../../configs/motor_imagery/bci2a.yaml)；入口 [multidataset_formal_train.py](../../../scripts/cross_task/multidataset_formal_train.py)；正式 Run `20261208-bci2a-formal-loso`，store `bci2a-full-v1`。

## 可追溯信息

| 项目 | 值 |
| --- | --- |
| store SHA-256 | `4f528523184c6db8c41284b0b2ebc069f6cc8334d8b3ade491b2654dae1ca18d` |
| split SHA-256 | `be6928ca7a2e2b4488d2a0dcd0de63c8101c391d8acf0d33d1458c61668dec28` |
| 正式 Run | `20261208-bci2a-formal-loso`（`metrics.json`、`metadata/leakage_audit.json`、源码快照） |
| 试点与门槛证据 | [EXP-039 试点报告](EXP-039_evidence/pilot_report.md) |
| 事件对齐记录 | 试点 Run 的 `metadata/moabb_check.json`（MOABB 1.4.3 最大差 0） |
| 代码 provenance | `run.json:provenance`；试点时为 commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`、dirty |

## 结果

- 试点（3 人 × 6 run）：864 窗（四类各 216）；硬剔除 0，38 窗带 `amp_mad` 质量标记；MOABB 1.4.3 事件对齐最大差 0。
- 全量预处理 `20261208-bci2a-full-preprocess`：9 条记录、2,592 窗、12 张特征表。覆盖核验 9 人 × 4 类，每人每类 72 试次，9/9 通过。
- 正式 LOSO（`20261208-bci2a-formal-loso`）：完整预处理 macro-F1 **0.3034 ± 0.0651** vs 格式基线 **0.2725 ± 0.1105**；Δ = **+0.0309**，95% CI **[−0.0086, 0.0725]**。B3 完整预处理 0.2372 ± 0.0807。

## 分析

- 点估计为正但 CI 跨零；9 名被试使 CI 较宽，只能作方向性参考。
- B3 低于 B1，说明在当前 4 s 窗与收缩协方差设置下，Riemannian 特征没有优势；该结果属于特征族检查，不改变主判定。
- 结论绑定于固定 `C=1.0` 与单一 4 s 窗，不外推到其他窗长或深度模型。

## 结论与后续行动

BCI 2a 不提供 H-005 的正向证据，按“方向性正向、不确定”报告。后续若增加被试或重复会话，应作为新协议版本登记；不得用测试被试调参。B3 与 B1 的差距可作为特征族消融写入后续分析，但需保持同一划分。
