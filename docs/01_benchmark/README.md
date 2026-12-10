# Benchmark Protocol

本目录定义当前 Benchmark。每份任务协议从样本纳入写到最终测试。[数据集](01_datasets.md)提供来源与数据清单，[划分与预处理](02_splits_preprocessing.md)提供算法、公式和产物路径，[基线](04_baselines.md)提供模型、输入规格及训练条件。执行与同步操作见[工程手册](../05_Engineering_Runbook.md)。

## 1. 任务协议

| 任务 | 数据集 |
| --- | --- |
| [情绪分类](03_1_emotion.md) | DEAP |
| [癫痫检测](03_2_seizure.md) | CHB-MIT |
| [睡眠分期](03_3_sleep.md) | HMC |
| [运动想象](03_4_motor_imagery.md) | BCI Competition IV 2a、2b |
| [临床 EEG 二分类](03_5_clinical_binary.md) | CUCOVID、NMT |

## 2. 跨任务统计

- 主指标 Macro-F1。按任务另报 Accuracy、Macro Precision、Macro Recall、Balanced Accuracy、AUC 或每类 F1。Macro 指标按任务标签表无权平均，零除贡献记 0。二分类固定标签 `[0,1]`，两类真实标签均出现时 Balanced Accuracy 等于 Macro Recall。单真实类别时 Balanced Accuracy 和 ROC-AUC 写为 `null`，汇总排除缺失值并报告有效数。DEAP 的 AUC 用正类概率，经典二分类用 `decision_function`。实际 Run 的输出范围与实现差异见各任务页。
- 对有多条测试样本的独立单元，报告逐单元指标、单元无权平均和样本标准差，并提供测试全集池化指标。跨 seed 汇报每次单元均值、均值、样本标准差和逐 seed 分布，注明有效组数。临床二分类每个单元的窗口先聚合成一个分数，再在测试单元集合上计算指标。
- 多数据集主检验每项执行一次 B1 完整预处理（A3）对比格式基线（A0）。在同一测试单元与 A3 有效窗口分母上比较；同步重采样两臂的独立单元 10,000 次，重算配对差值并报告均值和 95% CI。共享划分的采样种子先各自计算差值，再在同一次重采样下对差值取均值。另报各臂全集指标、按类别保留率及质量标记率；覆盖不足时报告该任务或该臂的可用子集，并在 `metadata/inventory.json` 记录剔除原因。
- A1−A0、A2−A1、A3−A2、B1−B1a、B3−B1 属于探索性分析，不做跨数据集多重校正。HMC SN032 与 CUCOVID `LLAMANDO` 的敏感性方案见各任务页。
- BP-002 v1.3 的六项主检验为 CHB-MIT、HMC、CUCOVID、BCI 2a、BCI 2b、NMT，口径在查看正式测试结果前锁定。至少四项 CI 下界大于 0 才主张跨任务收益。若 NMT 覆盖复核未通过，按五项中至少四项报告。其余情况报告任务依赖或证据不足。CUCOVID 测试集曾在冻结前用于敏感性分析，其确认性结论按探索性解读，除非另有独立重复。DEAP 有独立的情绪分类协议。

## 3. 正式评价激活条件

1. 登记研究问题和多数据集 Benchmark 版本并冻结。
2. 核验并记录 G0–G5 证据，包括环境与依赖、NMT 纳入、CHB 导联映射、ICA 纳入、特征抽取时限和泄漏审计。各门槛的应用范围见各任务预处理实验：[EXP-037 CHB-MIT](../03_Methods_Experiments/seizure/EXP-037_chbmit_preprocessing_baseline.md)、[EXP-038 HMC](../03_Methods_Experiments/sleep/EXP-038_hmc_preprocessing_baseline.md)、[EXP-039 BCI 2a](../03_Methods_Experiments/motor_imagery/EXP-039_bci2a_preprocessing_baseline.md)、[EXP-040 BCI 2b](../03_Methods_Experiments/motor_imagery/EXP-040_bci2b_preprocessing_baseline.md)、[EXP-041 CUCOVID](../03_Methods_Experiments/clinical_binary/EXP-041_cucovid_preprocessing_baseline.md)、[EXP-042 NMT](../03_Methods_Experiments/clinical_binary/EXP-042_nmt_preprocessing_baseline.md)。
3. CUCOVID 排除前后分别统计两组人数、时长和窗口数，确认满足预设覆盖门槛。
4. 确定 HMC SN032 等削顶记录的通道或记录处理。
5. 报告 CHB 削顶造成的发作窗口损失并获准。
6. 在 Run 中记录数据版本、配置、划分哈希、Run ID 和统计口径。
7. 记录 NMT 全量覆盖核验，每类至少 100 个训练被试、50 个验证被试和 50 个测试被试。

## 4. 版本变更与历史映射

| 当前任务 | 冻结协议 | 说明 |
| --- | --- | --- |
| [情绪分类](03_1_emotion.md) | DEAP 基准协议（BP-001）v2.2 | v2.0–v2.2 的模型与实验见任务页 |
| [癫痫检测](03_2_seizure.md) | 多数据集基准协议（BP-002）v1.1–v1.3 | v1.2 的 CHB Primary 22 人队列规则 |
| [睡眠分期](03_3_sleep.md) | 多数据集基准协议（BP-002）v1.1–v1.3 | HMC |
| [运动想象](03_4_motor_imagery.md) | 多数据集基准协议（BP-002）v1.1–v1.3 | BCI 2a、2b 各为一项主检验 |
| [临床 EEG 二分类](03_5_clinical_binary.md) | 多数据集基准协议（BP-002）v1.1–v1.3 | CUCOVID、NMT 各为一项主检验 |

历史 Run 保留自己的 `protocol` 值。冻结全文与版本继承关系见[协议历史](../archive/Protocol_History.md)。多数据集协议冻结于 2026-12-08。

- **2026-12-10 实验记录按任务拆分。** `docs/03_Methods_Experiments/` 取消 `cross_task/`，改为五个任务目录（`emotion/`、`seizure/`、`sleep/`、`motor_imagery/`、`clinical_binary/`）。原多数据集预处理实验按数据集拆为 CHB-MIT [EXP-037](../03_Methods_Experiments/seizure/EXP-037_chbmit_preprocessing_baseline.md)、HMC [EXP-038](../03_Methods_Experiments/sleep/EXP-038_hmc_preprocessing_baseline.md)、BCI 2a [EXP-039](../03_Methods_Experiments/motor_imagery/EXP-039_bci2a_preprocessing_baseline.md)、BCI 2b [EXP-040](../03_Methods_Experiments/motor_imagery/EXP-040_bci2b_preprocessing_baseline.md)、CUCOVID [EXP-041](../03_Methods_Experiments/clinical_binary/EXP-041_cucovid_preprocessing_baseline.md)、NMT [EXP-042](../03_Methods_Experiments/clinical_binary/EXP-042_nmt_preprocessing_baseline.md)；原外部 SOTA 基线实验拆为各任务的外部基线实验（见各任务目录）。共享的预处理与基线规格归并到本目录，未改动划分、指标、Run 产物或结果。
- **2026-12-10 评价协议对账。** 在[划分与预处理](02_splits_preprocessing.md)补充 within-session/cross-session/cross-subject 命名、折内拟合范围、每数据集协议与外部出处；不改变任何划分成员、种子或已有 Run。DEAP 维持 seed 42–46 的重复划分，固定测试 + 变动训练/验证记为下一版协议选项。影响：无 Run 重跑；各任务预处理实验与 DEAP 180 个归档 Run 的划分保持不变。
- **2026-12-10 文档拆分与对账。** 用本机数据和已归档 Run 补充实际路径、覆盖与执行口径。DEAP 记录真实源和缓存路径，NMT 保留旧短记录描述与正式索引之间的证据差异，各任务页标出正式实现的指标与汇总限制。涉及 [EXP-001 DEAP 基线](../03_Methods_Experiments/emotion/EXP-001_deap_baselines.md)、[EXP-004 EEGMamba 基线](../03_Methods_Experiments/emotion/EXP-004_eegmamba_baseline.md)和 [各任务预处理实验](../03_Methods_Experiments/) 的文档引用。
- **2026-12-09 按任务重构。** 按配置与正式 Run 修订 NMT 训练上限和独立单元、陷波频率、HMC holdout 和 137,243 窗、CUCOVID 的 17,162／19,108 窗。影响 CHB-MIT、HMC、BCI 2a/2b、CUCOVID 和 NMT 的预处理实验正式 Run 说明。

[研究问题与进度](../00_Research_Overview.md) · [方法与实验](../03_Methods_Experiments/) · [结果矩阵](../06_Results_Matrix.md)
