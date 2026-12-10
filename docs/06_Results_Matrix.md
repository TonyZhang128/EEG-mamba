# 结果矩阵（Results Matrix）

状态：2026-12-08 执行；2026-12-09 从 `08_Results_Matrix.md` 重命名为 `06_Results_Matrix.md`，内容未变。本文件记录跨数据集的可比较结果；当前只录入**经典基线（classical baseline）**：`LinearSVC` / SVM。EEGMamba、外部 SOTA 与 foundation probe 在各自 EXP 中，待统一录入同一张矩阵。

机器可读版本：[`06_Results_Matrix.csv`](06_Results_Matrix.csv)。数据集现状见 [01_Benchmark_Protocol.md](01_Benchmark_Protocol.md) §1；协议规则见 [01_Benchmark_Protocol.md](01_Benchmark_Protocol.md) §2–§3。

## 1. 阅读规则

- 一行 = `dataset × task × protocol × arm × method`；`arm` 为跨任务四档预处理，DEAP 行为 `LibEER`。`protocol` 列保留历史 Run 的 `BP-001`/`BP-002` 值，映射见 [01 §7.8](01_Benchmark_Protocol.md#78-版本变更与历史映射)。
- `method_family` 固定为 `classical` / `deep` / `foundation`。`LinearSVC` 是 `classical`，不等于 SOTA。
- `metric` 为 `macro_f1` 或 `macro_f1_delta`（完整预处理 − 格式基线）；`n_units` 是独立单元数（subject/patient/recording）。
- `confirmatory=true` 才进入主判定；`false` 表示 exploratory 或单种子，不能当作确认性证据。
- **不要把 arm 和 method 混为一列**：四档预处理是预处理臂，`LinearSVC` / `EEGMamba` 是方法。

### SVM / LinearSVC 作为经典基线

- **六任务 B1**：每窗每通道 5 个 log band power + 3 个 Hjorth（完整预处理下 activity 恒为 1，去掉 activity），`StandardScaler` 只在训练折拟合，`LinearSVC(C=1.0, class_weight='balanced', max_iter=10000)`。
- **DEAP 的 `DE + LinearSVC` / `PSD + LinearSVC`**：对每个 trial 的 160 维 DE/PSD 特征均值做线性 SVM；外层标准化复用训练统计，C 由训练内 3 折选择。
- **DEAP 的 `DE-LDS + LibEER RBF-SVM`**：沿用 LibEER 官方入口的 RBF-SVM（C=1，gamma=scale），在逐窗 DE-LDS 上训练；按官方窗口硬判决聚合。
- 这些行都标 `method_family=classical`；它们代表传统机器学习基线，不是 SOTA 声明。

## 2. DEAP 经典基线

DEAP 使用 LibEER 风格的 1 s 窗口、DE/PSD 特征；与六任务的四档预处理不是同一协议，跨表比较只看方向，不看绝对差。

| 协议 | 任务 | DE + LinearSVC | PSD + LinearSVC | DE-LDS + LibEER RBF-SVM | n_units |
| --- | --- | --- | --- | --- | --- |
| subject-dependent | Valence | 0.4790 ± 0.0292 [0.4448, 0.5153] | 0.4694 ± 0.0342 [0.4373, 0.5035] | **0.5516 ± 0.0336 [0.5140, 0.5906]** | 32 |
| subject-dependent | Arousal | 0.4346 ± 0.0244 [0.4097, 0.4618] | 0.4484 ± 0.0115 [0.4231, 0.4770] | **0.5126 ± 0.0244 [0.4800, 0.5438]** | 32 |
| subject-independent | Valence | 0.3704 ± 0.0581 [0.3471, 0.3911] | 0.3464 ± 0.0258 [0.3236, 0.3691] | **0.3890 ± 0.0507 [0.3526, 0.4252]** | 6 / seed |
| subject-independent | Arousal | 0.3823 ± 0.0449 [0.3522, 0.4104] | 0.3672 ± 0.0145 [0.3360, 0.3973] | **0.4015 ± 0.0344 [0.3670, 0.4360]** | 6 / seed |

来源：`docs/03_Methods_Experiments/emotion/EXP-002_evidence/baselines.md`（原 Run 已随 RQ-001～004 停止清理）；5 seeds（42–46）；被试加权 trial Macro-F1；95% percentile bootstrap 按被试重采样。完整数值和 pooled 列见 [EXP-002 证据](03_Methods_Experiments/emotion/EXP-002_evidence/baselines.md)。

## 3. 六任务 B1 LinearSVC

`B1` = 5 个 log band power + 3 个 Hjorth 特征，`StandardScaler`（仅训练折）+ `LinearSVC(C=1.0, class_weight='balanced')`。

| dataset | 任务 | 单元 / n | 格式基线 | 完整预处理 | Δ 完整预处理−格式基线 [95% CI] | confirmatory |
| --- | --- | --- | --- | --- | --- | --- |
| CHB-MIT | seizure vs non-seizure | patient / 22 | 0.4654 ± 0.0763 | 0.4222 ± 0.0427 | **−0.0432 [−0.0643, −0.0203]** | true |
| HMC | 5 类睡眠分期 | subject / 23 | 0.5173 ± 0.1101 | 0.5428 ± 0.0991 | +0.0255 [−0.0009, 0.0539] | true |
| CUCOVID | COVID vs control | subject / 26 | 0.3452 | 0.4933 | +0.1481 [−0.1115, 0.3951] | false |
| BCI 2a | 4 类运动想象 | subject / 9 | 0.2725 ± 0.1105 | 0.3034 ± 0.0651 | +0.0309 [−0.0086, 0.0725] | true |
| BCI 2b | 2 类运动想象 | subject / 9 | 0.6686 ± 0.0668 | 0.6842 ± 0.0691 | +0.0156 [−0.0017, 0.0328] | true |
| NMT | normal vs abnormal | recording / 362 | 0.6453 | 0.6245 | −0.0208 [−0.0507, 0.0091] | false |

口径：CHB 为 Primary 22 人 5 折 × 5 次 grouped CV；HMC/CUCOVID/NMT 为单次 holdout；BCI 为 LOSO 9 折。CUCOVID 的 test 26 人在多数据集基准协议冻结前用于敏感性分析，标 `confirmatory=false`；NMT 只有 seed 42，43/44 待补，同样标 `false`。

## 4. 当前读法

- **经典基线的跨数据集证据**：六任务完整预处理−格式基线的 95% CI 均未显示正向收益；CHB 的 CI 完全为负，其余跨零。H-005 目前没有正向证据。
- **DEAP 内部**：LibEER RBF-SVM 在两个被试内任务上高于 DE/PSD + LinearSVC；跨被试四组都接近 0.4，不能外推到六任务。
- **不要混用**：DEAP 的 DE/PSD 1 s 特征与六任务的四档预处理波形臂不是同一输入；把两表放在一起时只比较“经典方法在同一数据集内的相对位置”。
- B1a（仅 band power）是 B1 的特征消融，数值见 [EXP-035](03_Methods_Experiments/cross_task/EXP-035_multidataset_preprocessing_baselines.md) 与各 Run 的 `metrics.json`；本表主矩阵只列 B1。

## 5. 来源与更新

| 数据集 | 源文件 |
| --- | --- |
| DEAP | `docs/03_Methods_Experiments/emotion/EXP-002_evidence/baselines.md`（原 Run 已清理） |
| CHB-MIT | `runs/20261208-chbmit-primary-cv/metrics.json` |
| HMC | `runs/20261208-hmc-formal-b1/metrics.json` |
| CUCOVID | `runs/20261208-cucovid-formal-b1/metrics.json` |
| BCI 2a | `runs/20261208-bci2a-formal-loso/metrics.json` |
| BCI 2b | `runs/20261208-bci2b-formal-loso/metrics.json` |
| NMT | `runs/20261208-nmt-formal-b1/metrics.json` |

重新生成：

```bash
cd /Users/zinnia/research/EEG-mamba
uv run --locked python tools/build_results_matrix.py
```

新增方法时，在 `tools/build_results_matrix.py` 中增加一个 `method_family` 和对应的指标提取；不要手工改 CSV。
