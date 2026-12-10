# EXP-042：NMT 预处理有效性基线

状态：进行中（采样种子 42 完成，43/44 待补）。关联 RQ-005 / H-005；协议见 [临床 EEG 二分类协议](../../01_benchmark/03_5_clinical_binary.md#2-nmt)、[划分与预处理](../../01_benchmark/02_splits_preprocessing.md#8-nmt) 与 [Benchmark 基线](../../01_benchmark/04_baselines.md#2-多数据集经典基线)。跨任务判定汇总在 [多数据集统计口径](../../01_benchmark/README.md#2-跨任务统计) 与 [研究结果](../../04_Research_Findings.md)；本记录只保留 NMT。

## 目的与判定标准

H-005 在 NMT 上的子检验：完整预处理（A3）相对格式基线（A0）的 recording macro-F1 提升，按 subject 配对 bootstrap 的 95% CI 下界 > 0。每条 recording 先对窗口 `decision_function` 取均值，再在测试 recording 之间计算 macro-F1、balanced accuracy 与 AUC；被试与 recording 一一对应，二者都作为重采样单元。协议要求 3 个采样种子（42/43/44），先算各种子差值，再在同一 bootstrap 重采样下对差值取均值；单种子结果不得作为最终多任务判定。

## 协议与配置

- 数据、标签、幅度标度、划分、预处理、基线与指标按 [临床 EEG 二分类协议](../../01_benchmark/03_5_clinical_binary.md#2-nmt) 执行。
- 本实验使用 B1 与 B1a 的 A0–A3 四档；B2 因 ICA 纳入门槛（G3）未核验而未执行，B3 不适用。
- 2417 人（1 被试 = 1 recording），1692/363/362 holdout（seed 42，按 normal/abnormal 分层）；训练窗按 recording 分层抽样至上限 100,000，验证/测试使用全量合格窗；各臂复用同一组训练抽样窗。
- 主矩阵固定 `LinearSVC(C=1.0)`；测试集只评价一次。
- 配置 [nmt.yaml](../../../configs/clinical_binary/nmt.yaml)；入口 [multidataset_formal_train.py](../../../scripts/cross_task/multidataset_formal_train.py)；正式 Run `20261208-nmt-formal-b1`，store `nmt-full-v1`。

## 可追溯信息

| 项目 | 值 |
| --- | --- |
| store SHA-256 | `235d7f4a3cde1b870927c3ce271ffa1e381d5e7af27aafe985ca4b36a09cfd21` |
| split SHA-256 | `5e3d0ee7b0ce6665e227d6038f7a87cda40c349a7201e274dbf0708d0cde85d8` |
| 正式 Run（seed 42） | `20261208-nmt-formal-b1`（`metrics.json`、`metadata/leakage_audit.json`、源码快照） |
| 门槛与试点证据 | [EXP-042 试点报告](EXP-042_evidence/pilot_report.md) |
| G1 审计 | [nmt_g1_audit.json](EXP-042_evidence/nmt_g1_audit.json)、[nmt_g1_summary.md](EXP-042_evidence/nmt_g1_summary.md) |
| 覆盖与全量预处理 | [nmt_coverage.json](EXP-042_evidence/nmt_coverage.json)、[nmt_full_preprocess.json](EXP-042_evidence/nmt_full_preprocess.json) |
| 正式指标 | [nmt_formal_metrics.json](EXP-042_evidence/nmt_formal_metrics.json) |
| 标签文件 | Zenodo 10909103 `Labels.csv` SHA-256 `41e1364f443dc332977c98f68dac4d21fe5de1e8d45b95058c7f584b77a4f036` |
| 代码 provenance | `run.json:provenance`；试点时为 commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`、dirty |

## 结果

- G1（2026-12-08）：`recordname` 与 BIDS sidecar `OriginalFilename` 唯一匹配 2417/2417（重复 0、未匹配 0）；2002 normal / 415 abnormal；每个 subject 恰有一条 recording。
- 覆盖核验（`20261208-nmt-coverage`）：train/val/test 窗口 614,779/128,268/134,155，normal:abnormal 为 1401:291 / 301:62 / 300:62，均满足每类门槛。
- 全量预处理（`20261208-nmt-full-preprocess`）：877,202 窗，伪迹剔除/完整预处理保留 100%；`amp_mad` 386,331、高幅值 62,162 为质量标记；store 8.7 GB、特征 3.3 GB。
- 正式训练（`20261208-nmt-formal-b1`，seed 42）：test 362 人（62 abnormal / 300 normal）。B1 完整预处理 macro-F1 **0.6245** vs 格式基线 **0.6453**；Δ = **−0.0208**，95% CI **[−0.0507, 0.0091]**。balanced accuracy 0.7254 vs 0.7452；AUC 0.8214 vs 0.8191。B1a 完整预处理 0.6178 vs 格式基线 0.6502。

## 分析

- 单种子下 NMT 不提供完整预处理的呈正证据，按“无证据/方向性负向”报告；滤波与伪迹剔除几乎不改变窗口（NMT 无硬剔除），差值主要来自 A3 的逐窗 z-score。
- 类别不平衡（normal:abnormal ≈ 4.8:1）与异常记录异质性会放大 macro-F1 的方差；AUC 接近不变说明排序信息没有明显改善或恶化。
- 幅度标度按 mV 处理并乘 1000，是数据级推断；正式报告已披露，仍需在敏感性分析中复核。EDF rail 削顶检测关闭，可能漏掉真实饱和样本。

## 结论与后续行动

种子 42 不构成 H-005 的正向证据，且当前结果不得作为最终多任务判定。下一步补采样种子 43/44，按“各种子先算差值、再在同一被试重采样下对差值取均值”汇总；随后再判断 NMT 是否计入跨任务正向任务数。补种子前不改测试集、不调参。
