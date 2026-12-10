# EXP-001 · DEAP Baseline

后续的独立数据审计、LibEER 官方数字复核和同划分浅层模型对照见 [EXP-002](EXP-002_deap_diagnosis.md)。

## DEAP 基准协议 v2.0（BP-001） · LibEER DEAP Benchmark

### 目的与判定标准

用相同的分组、时间窗和试次级指标复现 EEGNet、TSception、ACRNN、DGCNN、CDCN 与 LSTM。分别评估 Valence/Arousal 和 Subject-dependent/Subject-independent。主指标为测试 trial Macro-F1。LSTM 比较基础容量、精简容量、稳定训练和组合策略。DGCNN 通过同架构的 DE / PSD / LDS 配置检验特征和试次内平滑的影响。正式对照使用 5 个共同种子及各 seed 的配对差值。

### 协议与配置

- 采用 [DEAP 基准协议 v2.0](../../01_benchmark/03_1_emotion.md) 和 [统一 YAML](../../../configs/emotion/deap.yaml)，固定种子 42–46。原始波形读取已核验的官版 MATLAB 缓存。单试次扣除相位基线后，Raw、DE、PSD 默认共用 60 个 1 s 窗口。通道、滤波、标签边界和标准化规则见协议。
- Raw 为 EEGNet、TSception、ACRNN、LSTM。频带特征为 DGCNN 的 DE、DE-LDS、PSD、PSD-LDS 及 CDCN 的 DE-LDS。各配置的分组完全一致。测试集只用于最终选定 checkpoint 的评价，Tuned 的选择依据验证集。
- 每个 Run 保存 `config.yaml`、`config.json` 和 SHA-256、`env.json`、`data.json`、`source.tar.gz`、`splits.json`、候选学习曲线、选择依据、参数文件和逐 trial 预测。结果由 `python -m tools.emotion.report_deap` 汇总。同 seed 的不同配置必须具有相同划分哈希。
- 估时在 Apple M5 CPU、4 线程上用 s01、Valence、seed 42、60 窗口、3 epoch 测量。九配置单被试训练合计约 18.1 s。线性外推全部基线两任务 × 两协议 × 五 seed、每组 30 epoch 约 33 小时，LSTM 基线约 2–3 小时。跨被试吞吐、验证、特征预处理和写盘会影响实际耗时。 [估时 Run](../../../runs/deap-profile)

### 当前结果与图表

2026-11-28，v2.0 的 180 个固定配置 Baseline Run 已在 CUDA 服务器完成，覆盖 9 个配置、两种划分、两个任务和种子 42–46。全部 Run 与汇总报告已同步到本地并通过 SHA-256 校验。20 组 `protocol × task × seed` 的划分哈希均在模型间一致。正式结果按四组划分与任务归档，含五种子对照、训练与验证 Loss 图、混淆矩阵，以及每个 Run 的有效配置、划分、逐 epoch 记录、checkpoint 选择与测试指标。 [正式结果与逐 Run 记录](EXP-001_v2_results/README.md) · [原始汇总报告](../../../runs/exp-001-cuda-control/v2-only.j3OnZdnc/v2-baseline-report/report.md) · [正式 Run](../../../runs/exp-001-v2-cuda)

#### Smoke Test 与消融试跑

- Smoke Test 完成 9 个输入与模型配置 × 2 种划分 × 2 个任务的 36 个基线 Runs 和 36 个 Tuned Runs，另有 12 个 LSTM 变体 Runs。核对了逐试次/窗口预测、模型、曲线、混淆矩阵、源码快照与同 seed 划分哈希。重建缓存后 `X_eeg.npy`、`y.npy` 与原缓存字节一致，32 个源文件 SHA-256 全部匹配。5 个种子两种划分的索引与 LibEER 一致；真实试次的 DE、DE-LDS、PSD、PSD-LDS 在默认时窗下通过与上游的数值核对。 [Smoke 汇总与独立图表](../../../runs/deap-smoke-report/report.md) · [缓存重建日志](../../../runs/deap-profile/cache_prepare.log)
- 以下图表来自 Valence 被试内和跨被试 Smoke Run。完整成绩按 protocol × task 在汇总中展开，包含两类输入模型及受控的 DGCNN 特征比较。Smoke 数据规模用于验证输出链路。

#### 被试内 Smoke 示例

![被试内计数混淆矩阵](../../figs/EXP-001/smoke-and-pilot/deap-verified/20261127-232257_eegnet_subject-dependent_valence_s42_baseline_smoke_da3054d2/figures/confusion_counts.png)

![被试内 Accuracy](../../figs/EXP-001/smoke-and-pilot/deap-verified/20261127-232257_eegnet_subject-dependent_valence_s42_baseline_smoke_da3054d2/figures/subjects_accuracy.png)

![被试内 Raw 模型对比](../../figs/EXP-001/smoke-and-pilot/deap-smoke-report/subject-dependent_valence_raw_models.png)

#### 跨被试 Smoke 示例

![跨被试归一化混淆矩阵](../../figs/EXP-001/smoke-and-pilot/deap-verified/20261127-232258_eegnet_subject-independent_valence_s42_baseline_smoke_d367c12c/figures/confusion_normalized.png)

![跨被试 Macro-F1](../../figs/EXP-001/smoke-and-pilot/deap-verified/20261127-232258_eegnet_subject-independent_valence_s42_baseline_smoke_d367c12c/figures/subjects_macro_f1.png)

![跨被试 Raw 与频带特征比较](../../figs/EXP-001/smoke-and-pilot/deap-smoke-report/subject-independent_valence_input_types.png)

#### LSTM 五种子消融试跑

s01、Valence、Subject-dependent、每个 trial 的全部 60 个窗口，种子 42–46，每组最多 8 epoch。每次测试含 8 个 trial，且不同种子的 trial 可重复。结果以五个种子的均值和样本标准差表示。末轮验证 Loss 是最后实际训练轮的平均窗口交叉熵，测试指标来自按验证集选出的 checkpoint。

| 配置 | 参数量 | 末轮验证 Loss 均值 | 测试 Accuracy | 测试 Macro-F1 | 配对 Δ Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 198,818 | 3.096 | 0.500 ± 0.198 | 0.449 ± 0.196 | — |
| compact | 25,058 | 2.358 | 0.500 ± 0.125 | 0.464 ± 0.143 | +0.015 ± 0.140 |
| stable | 198,818 | 2.981 | 0.475 ± 0.185 | 0.423 ± 0.163 | −0.026 ± 0.124 |
| regularized | 25,058 | 2.245 | 0.450 ± 0.143 | 0.447 ± 0.142 | −0.002 ± 0.272 |

精简版减少约 87% 参数，两种精简配置的末轮验证 Loss 均较低。测试 Macro-F1 的变化在种子间波动较大，s01 试跑不足以判断泛化收益。5 个 stable Run 中 3 个在第 7 轮触发早停，regularized 中 1 个触发，均观察到学习率下调。 [试跑配置](../../../runs/deap-lstm-pilot/20261127-232454_lstm_subject-dependent_valence_s42_baseline_smoke_2c122869/config.yaml) · [五种子报告](../../../runs/deap-lstm-pilot-report/report.md) · [配对结果 JSON](../../../runs/deap-lstm-pilot-report/paired_differences.json)

![LSTM 五种子消融分布](../../figs/EXP-001/smoke-and-pilot/deap-lstm-pilot-report/subject-dependent_valence_lstm_ablation.png)

![LSTM 基线训练验证曲线](../../figs/EXP-001/smoke-and-pilot/deap-lstm-pilot/20261127-232454_lstm_subject-dependent_valence_s42_baseline_smoke_2c122869/figures/learning_curves.png)

![LSTM 精简并正则化训练验证曲线](../../figs/EXP-001/smoke-and-pilot/deap-lstm-pilot/20261127-232551_lstm_subject-dependent_valence_s42_regularized_smoke_68d6bd35/figures/learning_curves.png)

### LSTM 优化及 Raw EEG 与人工特征对照

历史 v1.1 的 LSTM 为 198,818 参数，单折仅 32 个训练 trial，每折固定训练 100 epoch，且无独立验证集。两个任务的历史训练损失约 0.04、测试损失约 2.5，表明明显过拟合。在 v2.0 中，同一 trial 生成的窗口共享标签并保持同组，因此 24 个训练 trial 仍约束有效样本量。标签分布也受边界更改影响，过拟合改善应在 v2.0 内配对验证。

`compact` 将 LSTM 的卷积宽度和隐藏维 96 减至 32、层数 2 减至 1。 `stable` 保持容量，组合 weight decay、学习率调度、Early Stopping 与训练噪声。 `regularized` 组合两种调整。当前配置预先定义了四组对照。 `tuned` 在 baseline 与 regularized 间按验证指标选型。稳定性组内各训练策略的独立贡献需要进一步消融。

Raw 模型可学习窗口内相位、波形与空间关系，其容量、噪声敏感性和训练量需从验证曲线检查。DE/PSD 降为每通道 5 个频带值，便于描述频带活动，窗口内相位与快速时序被压缩。LDS 进一步平滑试次内变化，适用于离线任务。Raw 与频带结果的架构和表示同时变化，因此只能比较所评估的整套方案。DGCNN 的 DE/PSD 和 LDS 对照可用于隔离频带估计方式及平滑因素。

## 历史实验 DEAP 基准协议 v1.1 · LSTM/Mamba
状态：LSTM seed 42 已完成（valence + arousal）。公司服务器批次按用户要求停止，已回传 LSTM seed 43/44 的部分结果与 Mamba 运行日志，见 [恢复记录](#2026-12-05-公司服务器恢复记录)。关联 RQ：RQ-001；关联方法：[M-001](M-001_lstm/Method.md)、[M-002](M-002_mamba/Method.md)。

### 目的与判定标准

- 目的：在 DEAP 32 导 EEG 上，按 DEAP 基准协议 v1.1 比较 LSTM 与 Mamba 对 valence、arousal 两个二分类任务的性能。
- 假设：H-001（Mamba 的 macro-F1 不低于 LSTM）。
- 成功/失败判定：完成全部被试 × 折 × 种子运行并产出汇总指标；假设检验按 DEAP 基准协议的配对 Wilcoxon 与 bootstrap CI 执行。运行失败或结果不显著均如实记录，不修改协议以追求显著性。

### 协议与配置

- 协议：[DEAP 基准协议 v1.1](../../archive/Protocol_History.md#bp-001-v11)。
- 与协议的偏离及原因：暂无。
- 实验配置：`configs/emotion/lstm.yaml`、`configs/emotion/mamba.yaml`；实际有效配置以 Run 目录中的 `config.json` 为准。
- 模型种子：先运行 42；43、44 待 LSTM 初步结果后再补。数据折划分固定为 `random_state=42`。
- 2026-11-27 首轮先运行 LSTM。batch_size=8，8 个 CPU worker；每折 32 个训练试次，100 epoch 共 400 次更新。

### 可追溯信息

- Git commit：`60c8e4e161e0bd6035d54453f4cc0159d98c13cb`，运行时 dirty=true。
- 数据版本与校验值：见 [DEAP 数据清单](../../deap_dataset.json)；聚合 SHA-256 `1ee9a1d3...d6df`。
- Python/依赖：Python 3.10.20、torch 2.13.0、numpy 2.2.5；`uv.lock` 已锁定。
- 硬件：Apple M5 / 24 GB；正式运行使用 8 个 CPU worker（未使用 MPS）。
- 日志、模型与结果路径：`runs/<run-id>/`；TensorBoard：`runs/<run-id>/tensorboards/`；跨运行汇总：`results/`。

### 结果

##### LSTM / valence / seed 42（已完成，初步）

- Run ID：`20261127-162736_lstm_valence_s42_formal`
- 32 被试 × 5 折 = 160 个独立 fold 模型；100 epochs；8 workers；总耗时 1693.3 s。
- 跨被试汇总（先对被试的 5 折取均值，再跨 32 名被试计算 mean ± std）：

| 指标 | LSTM mean ± std | 95% bootstrap CI | 逐折多数类基线 mean ± std |
| --- | --- | --- | --- |
| Accuracy | 0.5828 ± 0.0936 | [0.5508, 0.6156] | 0.5797 ± 0.0799 |
| Macro-F1 | 0.5370 ± 0.0983 | [0.5038, 0.5710] | 0.3649 ± 0.0316 |
| ROC-AUC | 0.5621 ± 0.1084 | [0.5255, 0.5970] | —（常数预测，AUC=0.5） |

- 配对比较（LSTM − 逐折多数类基线，32 名被试）：
  - Macro-F1：+0.1721 ± 0.1064，Wilcoxon p = 4.66e-9。
  - Accuracy：+0.0031 ± 0.1107，Wilcoxon p = 0.810。
- 对 0.5 的单样本 Wilcoxon：Macro-F1 p = 0.060（边界），ROC-AUC p = 0.0045。
- 被试分布：Macro-F1 min / median / max = 0.356 / 0.536 / 0.743；20/32 名被试 Macro-F1 > 0.5，22/32 名被试 AUC > 0.5。
- 训练动态：160 个 fold 的最终 train loss 均值 0.0408，test loss 均值 2.5188；第 1/25/50/75/100 epoch 的平均 train loss 为 0.6936 / 0.1293 / 0.0871 / 0.1050 / 0.0408。
- 证据文件：`runs/20261127-162736_lstm_valence_s42_formal/summary.json`、`metrics.jsonl`、`history.jsonl`、`tensorboards/`。

> 单 seed、单任务，尚未与 Mamba 比较，不能据此支持或反驳 H-001。

##### LSTM / arousal / seed 42（已完成，初步）

- Run ID：`20261127-165549_lstm_arousal_s42_formal`
- 32 被试 × 5 折 = 160 个独立 fold 模型；100 epochs；8 workers；总耗时 1688.9 s。
- 跨被试汇总：

| 指标 | LSTM mean ± std | 95% bootstrap CI | 逐折多数类基线 mean ± std |
| --- | --- | --- | --- |
| Accuracy | 0.5734 ± 0.1062 | [0.5367, 0.6086] | **0.6422 ± 0.1058** |
| Macro-F1 | 0.4786 ± 0.0808 | [0.4513, 0.5063] | 0.3882 ± 0.0387 |
| ROC-AUC | 0.5176 ± 0.1162 | [0.4768, 0.5576] | —（常数预测，AUC=0.5） |

- 配对比较（LSTM − 逐折多数类基线，32 名被试）：
  - Accuracy：**−0.0687 ± 0.0971，Wilcoxon p = 0.00092**（低于多数类基线）。
  - Macro-F1：+0.0904 ± 0.0979，Wilcoxon p = 3.59e-5（高于多数类基线）。
- 对 0.5 的单样本 Wilcoxon：Macro-F1 p = 0.139（不显著），ROC-AUC p = 0.399（不显著）。
- 被试分布：Macro-F1 min / median / max = 0.342 / 0.479 / 0.671；14/32 名被试 Macro-F1 > 0.5，18/32 名被试 AUC > 0.5。
- 训练动态：最终 train loss 0.0465，test loss 2.5702；第 1/25/50/75/100 epoch 的平均 train loss 为 0.6832 / 0.1328 / 0.1150 / 0.0684 / 0.0465。
- 证据文件：`runs/20261127-165549_lstm_arousal_s42_formal/summary.json`、`metrics.jsonl`、`history.jsonl`、`tensorboards/`。

##### valence vs arousal（LSTM，seed 42，配对 32 名被试）

| 指标 | valence | arousal | arousal − valence | Wilcoxon p |
| --- | --- | --- | --- | --- |
| Macro-F1 | 0.5370 ± 0.0983 | 0.4786 ± 0.0808 | −0.0584 ± 0.1117 | 0.0083 |
| Accuracy | 0.5828 ± 0.0936 | 0.5734 ± 0.1062 | −0.0094 ± 0.1562 | 0.5812 |
| ROC-AUC | 0.5621 ± 0.1084 | 0.5176 ± 0.1162 | −0.0445 ± 0.1505 | 0.1240 |

### 分析

- **valence**：模型学到了可检测的弱信号。Macro-F1 显著高于多数类基线，ROC-AUC 显著高于 0.5；但 Accuracy 与多数类基线无差异，说明模型主要通过更多预测少数类来提高平衡指标。
- **arousal**：没有可靠证据表明模型学到了 arousal 信息。Macro-F1 与 AUC 相对 0.5 均不显著（p=0.139 / 0.399），Accuracy 显著低于多数类基线（−0.069，p=0.0009）。Macro-F1 虽高于多数类基线（+0.090），但不足以支持“有效解码”的结论。
- 两个任务都严重过拟合：valence final train/test loss = 0.041 / 2.519；arousal = 0.047 / 2.570。每折仅 32 个训练试次，模型约 20 万参数，固定训练 100 epochs。
- 被试间方差较大（Macro-F1 std：valence 0.098，arousal 0.081）；每折测试仅 8 个试次，单折指标噪声大。
- 当前结果只适用于被试内协议、seed 42 与 LSTM；不能外推到跨被试或 Mamba。arousal 与 valence 的差异按被试配对。两任务各自按标签分层，固定同一 seed 仍可能产生不同 trial 划分；结果属单 seed 初步观察。

### 结论与后续行动

- H-001 尚未检验；需要 Mamba 在完全相同的折划分、预处理与训练预算下运行。
- 下一步按公司服务器恢复清单补齐 LSTM seed 43/44 与 Mamba seed 42–44。每个配置覆盖 32 被试 × 5 折后，再用 `scripts/evaluate.sh --min-subjects 32` 生成配对统计。
- 过拟合是当前最明显的问题。若要引入早停，规范做法是在每个 outer fold 内再划分 validation 集，用 validation 指标选 epoch；不能用 outer test 选 epoch。该改动需要新的协议版本（v1.2）并重跑。
- 当前 DEAP 基准协议 v1.1 的结果保留，不做选择性覆盖。

### 2026-12-05 公司服务器恢复记录

批次 `20261205-9f5b720.46c7p2r9` 使用源码 `9f5b720ab610263c3ec84e1d50ab820bd03a9463`。LSTM 补跑的 640 折对应 2 个任务 × 2 个模型种子（43/44）× 32 名被试 × 5 折。每个任务按被试的试次标签独立分层，划分种子固定为 42。同一任务与被试的试次索引在模型和模型种子之间共享。

22:32:54 已到达下一个可复用边界，较 22:27 清单新增 10 折。按用户要求停止全部 12 个运行中的训练进程，3 个排队作业继续列为待补，批次退出码为 143。22:33:17 回传了停止后的快照，173 个文件已逐文件核对 SHA-256。 [停止记录](../../../runs/company-exp-001/20261205-9f5b720.46c7p2r9/post-stop-oOnAEWTH/control/user-stop.json) · [快照校验清单](../../../runs/company-exp-001/20261205-9f5b720.46c7p2r9/post-stop-oOnAEWTH/manifest.sha256) · [恢复清单](../../../runs/company-exp-001/20261205-9f5b720.46c7p2r9/resume.json)

| LSTM 任务 | 模型种子 | 已校验的完整被试 | 待补被试 | 待补折数 |
| --- | ---: | --- | --- | ---: |
| Valence | 43 | s01–s09 | s10–s32 | 115 |
| Valence | 44 | s01–s09 | s10–s32 | 115 |
| Arousal | 43 | s01–s07 | s08–s32 | 125 |
| Arousal | 44 | s01–s09 | s10–s32 | 115 |

快照中 LSTM 的 170 个已完成折同时具备 `metrics.jsonl` 和 `history.jsonl`，试次索引、折种子和 100 轮训练记录均已核对。LSTM 待补 470 折，Mamba 待补 960 折。Mamba 的 `20261205-213633_mamba_arousal_s42_1f515235_company_formal_s01-s16` 在停止指令前因反向传播期间的 `CUDA illegal memory access` 退出。 [失败日志](../../../runs/company-exp-001/20261205-9f5b720.46c7p2r9/post-stop-oOnAEWTH/control/mamba-arousal-s42-s01-s16.attempt-1.log)

恢复前核对更新的 Run 记录。使用清单中的源码版本、DEAP 校验值、原模型种子和试次划分，并为缺失的被试与折创建新 Run。每折独立从头训练。汇总时以模型、任务、模型种子、被试和折编号合并旧、新结果，每个完整配置应包含 160 个唯一折。
