# EXP-041：CUCOVID 预处理有效性基线

状态：完成（2026-12-08），确认性结论按 exploratory 处理。关联 RQ-005 / H-005；协议见 [临床 EEG 二分类协议](../../01_benchmark/03_5_clinical_binary.md#1-cucovid)、[划分与预处理](../../01_benchmark/02_splits_preprocessing.md#7-cucovid) 与 [Benchmark 基线](../../01_benchmark/04_baselines.md#2-多数据集经典基线)。跨任务判定汇总在 [多数据集统计口径](../../01_benchmark/README.md#2-跨任务统计) 与 [研究结果](../../04_Research_Findings.md)；本记录只保留 CUCOVID。

## 目的与判定标准

H-005 在 CUCOVID 上的子检验：完整预处理（A3）相对格式基线（A0）的 subject macro-F1 提升，按 subject 配对 bootstrap 的 95% CI 下界 > 0。每个被试先对窗口 `decision_function` 取均值，再在测试被试之间计算 macro-F1、balanced accuracy 与 AUC。CI 跨零或为负时，该任务记为无正向证据。

## 协议与配置

- 数据、标签、事件区间、划分、预处理、基线与指标按 [临床 EEG 二分类协议](../../01_benchmark/03_5_clinical_binary.md#1-cucovid) 执行。
- 主分析只使用可核验的无光刺激闭眼静息段；`LLAMANDO` 只作质量标记，排除敏感性单独登记。
- 本实验使用 B1 与 B1a 的 A0–A3 四档；B2 因 ICA 纳入门槛（G3）未核验而未执行，B3 不适用。
- 170 名可评价被试，118/26/26 holdout（seed 42，按 COVID/control 分层）；四档复用同一候选窗与 A3 有效窗分母。
- 主矩阵固定 `LinearSVC(C=1.0)`；测试集只评价一次。
- 配置 [cucovid.yaml](../../../configs/clinical_binary/cucovid.yaml)；入口 [multidataset_formal_train.py](../../../scripts/cross_task/multidataset_formal_train.py)；正式 Run `20261208-cucovid-formal-b1`，store `cucovid-full-v1`。

## 可追溯信息

| 项目 | 值 |
| --- | --- |
| store SHA-256 | `ff054b473714e3e1e368617cd83e3b8736292b0f4bc6b8fc1a149be28b858c78` |
| split SHA-256 | `ba31914e683ae6c0446df107f089be70c01605d78699f62d9975d8706f6f6c2b` |
| 正式 Run | `20261208-cucovid-formal-b1`（`metrics.json`、`metadata/leakage_audit.json`、源码快照） |
| 试点、事件规则与敏感性 | [EXP-041 试点报告](EXP-041_evidence/pilot_report.md) |
| 敏感性 Run | `20261208-cucovid-llamando-sensitivity` |
| 代码 provenance | `run.json:provenance`；试点时为 commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`、dirty |

## 结果

- 事件重建后全量覆盖：COVID 87 人/17,161 窗、control 83 人/19,109 窗；41 名 COVID 与 2 名 control 有光刺激段，13 名 COVID 存在不可核验边界；排除后两组覆盖仍满足门槛。
- 全量预处理 `20261208-cucovid-full-preprocess`：170 条记录、36,270 窗、8 张特征表。
- `LLAMANDO` 敏感性：过滤 test 或过滤 train 后重拟合，26 人测试集的指标与主模型完全一致；逐被试 decision score 变化 ≤0.038，无被试跨过 0 阈值。
- 正式 holdout（`20261208-cucovid-formal-b1`）：完整预处理 macro-F1 **0.4933** vs 格式基线 **0.3452**；Δ = **+0.148**，95% CI **[−0.112, 0.395]**。balanced accuracy 0.5000，AUC 0.6509。

## 分析

- 点估计大但 CI 很宽且跨零：26 名测试被试、13/13 分组、单次 holdout，统计功效有限。
- 测试集标签在协议冻结前已用于 `LLAMANDO` 敏感性分析，因此本实验的确认性结论按 exploratory 解读，除非有独立重复。
- 光刺激段在两组分布极不均衡（41/87 COVID vs 2/83 control），主分析排除该段是必要的；若不排除，组间差异可能部分来自刺激状态而非疾病。
- 对照少 1 人，sidecar 时长与 EDF 不完全一致，本实验以 EDF 实际时长为准。

## 结论与后续行动

CUCOVID 不提供 H-005 的确认性正向证据，按 exploratory 报告。后续若需确认，应固定一次未使用的测试集或在新数据上独立重复；不得在现有测试集上追加模型选择。`LLAMANDO` 口径保持只作质量标记。
