# EXP-040：BCI 2b 预处理有效性基线

状态：完成（2026-12-08）。关联 RQ-005 / H-005；协议见 [运动想象协议](../../01_benchmark/03_4_motor_imagery.md#2-bci-competition-iv-2b)、[划分与预处理](../../01_benchmark/02_splits_preprocessing.md#6-bci-2b) 与 [Benchmark 基线](../../01_benchmark/04_baselines.md#2-多数据集经典基线)。跨任务判定汇总在 [多数据集统计口径](../../01_benchmark/README.md#2-跨任务统计) 与 [研究结果](../../04_Research_Findings.md)；本记录只保留 BCI 2b。

## 目的与判定标准

H-005 在 BCI 2b 上的子检验：完整预处理（A3）相对格式基线（A0）的两类 macro-F1 提升，按 subject 配对 bootstrap 的 95% CI 下界 > 0。测试以 LOSO 的每折测试被试为单位，报告被试无权均值、样本标准差、balanced accuracy 与每类 F1。CI 跨零或为负时，该任务记为无正向证据。

## 协议与配置

- 数据、标签、划分、预处理、基线与指标按 [运动想象协议](../../01_benchmark/03_4_motor_imagery.md#2-bci-competition-iv-2b) 执行。
- 本实验使用 B1 与 B1a 的 A0–A3 四档，另在同一信号上评价 B3；B2 因 ICA 纳入门槛（G3）未核验而未执行。
- 9 人按 subject 做 9 折 LOSO，每折 8 人训练、1 人测试；固定基线无独立验证折，训练窗全量，各折只用训练被试拟合中位数、`StandardScaler`、分类器与 B3 参考。
- 主矩阵固定 `LinearSVC(C=1.0)`；测试集只评价一次。
- 配置 [bci2b.yaml](../../../configs/motor_imagery/bci2b.yaml)；入口 [multidataset_formal_train.py](../../../scripts/cross_task/multidataset_formal_train.py)；正式 Run `20261208-bci2b-formal-loso`，store `bci2b-full-v1`。

## 可追溯信息

| 项目 | 值 |
| --- | --- |
| store SHA-256 | `de59564b7bcf1561b6503cbf389021c4323143ce185199b7cad71eaf6f7986f1` |
| split SHA-256 | `de2b7bdec5e285f9407b1bf7bf5ea8a7f216d06e0a520a19e7d8e0473507b071` |
| 正式 Run | `20261208-bci2b-formal-loso`（`metrics.json`、`metadata/leakage_audit.json`、源码快照） |
| 试点与门槛证据 | [EXP-040 试点报告](EXP-040_evidence/pilot_report.md) |
| 事件对齐记录 | 试点 Run 的 `metadata/moabb_check.json`（MOABB 1.4.3 最大差 0） |
| 代码 provenance | `run.json:provenance`；试点时为 commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`、dirty |

## 结果

- 试点（3 人 × 3 run）：1,220 窗（left 610、right 610）；硬剔除 0，58 窗带 `amp_mad` 质量标记；MOABB 1.4.3 事件对齐最大差 0。
- 全量预处理 `20261208-bci2b-full-preprocess`：9 条记录、3,680 窗、12 张特征表。覆盖核验 9 人 × 2 类，每人每类 200–220 试次，9/9 通过。
- 正式 LOSO（`20261208-bci2b-formal-loso`）：完整预处理 macro-F1 **0.6842 ± 0.0691** vs 格式基线 **0.6686 ± 0.0668**；Δ = **+0.0156**，95% CI **[−0.0017, 0.0328]**。B3 完整预处理 0.5340 ± 0.0738。

## 分析

- 点估计为正但 CI 跨零；只有 3 导与 9 名被试，效应量与不确定性都受限制。
- B3 明显低于 B1，说明 3 导小样本下 Riemannian 特征没有优势。
- 2b 的两类任务比 2a 的四类任务更容易，绝对分数更高，但不影响“预处理差值”的比较口径。

## 结论与后续行动

BCI 2b 不提供 H-005 的正向证据，按“方向性正向、不确定”报告。后续增加被试或会话需登记为新协议版本；不得用测试被试调参。B3 结果作为特征族检查保留，不进入主判定。
