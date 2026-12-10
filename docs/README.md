# Docs 索引

## 1. 编号与类型

- 文档索引编号 00–06；章节使用 decimal numbering（ISO 2145）：`1.` / `1.1` / `1.1.1`。
- 文件编号保持稳定；重命名映射见 §4。
- 协议正文只保留当前版本；冻结历史放在 `archive/`，不参与日常维护。
- 文档类型按 Diátaxis 区分：tutorial / how-to / reference / explanation。
- `AGENTS.md` 是常驻行为契约（normative），不参与 00–06 编号；评审标准见 `.agents/AGENTS-EVAL.md`。

## 2. 当前文档

| 编号 | 文件 | 类型 | 内容 |
| --- | --- | --- | --- |
| 00 | [00_Research_Overview.md](00_Research_Overview.md) | explanation | RQ、假设、进度、里程碑 |
| 01 | [01_benchmark/](01_benchmark/README.md) | reference + normative | 数据集、划分与预处理、五份任务协议、基线及跨任务统计规则 |
| 02 | [02_Related_Work.md](02_Related_Work.md) | reference | 文献与代码仓库 |
| 03 | [03_Methods_Experiments/](03_Methods_Experiments) | reference + evidence | Method、EXP、Run 记录与证据；按 `emotion/`、`seizure/`、`sleep/`、`motor_imagery/`、`clinical_binary/` 五个任务分组 |
| 04 | [04_Research_Findings.md](04_Research_Findings.md) | explanation | 发现、负结果与适用边界 |
| 05 | [05_Engineering_Runbook.md](05_Engineering_Runbook.md) | how-to + reference | 服务器、同步、调度、排障 |
| 06 | [06_Results_Matrix.md](06_Results_Matrix.md) | reference | 跨数据集结果矩阵 |

### 2.1 术语

- **任务协议**：`docs/01_benchmark/` 下的五份任务协议覆盖情绪分类（DEAP）、癫痫检测（CHB-MIT）、睡眠分期（HMC）、运动想象（BCI 2a/2b）、临床 EEG 二分类（CUCOVID/NMT）。
- **跨任务规则**：[Benchmark 入口](01_benchmark/README.md)集中统计口径、激活条件与版本映射；波形、公式与基线各有专页。
- **历史编号**：`BP-001`（DEAP 基准协议）与 `BP-002`（多数据集基准协议）只保留在历史 EXP/Run 的 `protocol` 字段与 `archive/`；当前正文使用任务名，映射见[协议历史映射](01_benchmark/README.md#4-版本变更与历史映射)。
- **预处理四档（A0–A3）**：格式基线（A0，只解码、重采样、切窗）、滤波（A1，加 0.5–45 Hz 带通与工频陷波）、伪迹剔除（A2，加坏窗/坏通道剔除）、完整预处理（A3，加逐窗口、逐通道 z-score）。
- **门槛 G0–G6**：环境与依赖、NMT 纳入、CHB 导联映射、ICA 纳入、特征抽取时限、泄漏审计、激活条件。
- **经典基线 B1/B1a/B2/B3**：log band power + Hjorth、仅 log band power、ICA 消融、Riemannian + SVM。

## 3. 归档

`archive/` 只保存被历史 EXP/Run 引用、但在当前正文中已合并或取代的内容：

- [archive/Protocol_History.md](archive/Protocol_History.md)：DEAP 基准协议 v1.1 与多数据集基准协议 v1.1–v1.3 的冻结全文。
- [archive/scheduler_validation.md](archive/scheduler_validation.md)：RTX 4090 上的调度器验证记录。

归档文件不更新；需要引用历史规则时链接到具体文件，不把旧规则复制回 01。

## 4. 重命名映射

| 旧路径 | 新路径 |
| --- | --- |
| `docs/07_Datasets.md` | `docs/01_benchmark/01_datasets.md` |
| `docs/01_Benchmark_Protocol.md` | `docs/01_benchmark/README.md` |
| `docs/08_Results_Matrix.md` | `docs/06_Results_Matrix.md` |
| `docs/08_Results_Matrix.csv` | `docs/06_Results_Matrix.csv` |
| `docs/05_Local_Server_Sync.md` | `docs/05_Engineering_Runbook.md` |
| `docs/06_Scheduler.md` | `docs/05_Engineering_Runbook.md` §9；验证记录在 `docs/archive/scheduler_validation.md` |

## 5. 维护触发条件

| 变更 | 更新位置 |
| --- | --- |
| 新增或更新数据集 | `01_benchmark/01_datasets.md`、对应任务页与划分/预处理；跑 `tools/build_dataset_records.py` 与 `tools/check_benchmark_doc.py` |
| 新增正式 Run 或跨数据集结果 | `06`；跑 `tools/build_results_matrix.py` |
| 新增服务器配置、脚本或调度器能力 | `05` |
| 修改 benchmark 规则 | `01_benchmark/` 对应任务页与入口历史映射；必要时在 `archive/` 留冻结快照 |
| 新增研究问题、假设或发现 | `00`、`04` 与对应 EXP |
| 修改 `AGENTS.md` 规则 | 同步 `.claude/settings.json`；按 `.agents/AGENTS-EVAL.md` 跑场景；`bash scripts/check.sh` 通过 |
