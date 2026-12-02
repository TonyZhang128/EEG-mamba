# EEG-mamba：Research Overview

## Research Goals

在 DEAP 预处理数据（32 被试、32 导 EEG、128 Hz）上建立可复现的情绪二分类基线，并在相同数据划分与训练预算下比较 LSTM 与 Mamba 的性能差异。当前阶段仅使用 EEG 通道；外周生理信号的多模态融合留待后续协议版本。

**成功标准**：完成 32 被试 × 5 折 × valence/arousal 两个任务 × LSTM/Mamba 两个模型的完整运行，产出每折、每被试与跨被试汇总指标，并保留可追溯的 Run 记录。本阶段不以“优于文献数值”作为成功标准。

## Research Questions

| ID | 问题 | 优先级 | 状态 |
| --- | --- | --- | --- |
| RQ-001 | 在 DEAP 的被试内 5 折交叉验证下，Mamba 与 LSTM 在 valence/arousal 二分类上的性能差异如何？ | 高 | 进行中 |
| RQ-002 | 文献报告的 DEAP 被试内 90% 与本地约 55% Macro-F1 的差距由哪些协议因素解释？公开的 FAT 代码能否复现其 90.10%？EEG Conformer 在相同公平协议下能否缩小差距？ | 高 | 进行中 |
| RQ-003 | 预训练 EEG 基础模型 EEGMamba 在相同 DEAP 划分与训练预算下，是否优于从头训练的基线？ | 中 | 进行中（实现完成，正式运行未开始） |

## Hypotheses

| ID | 关联 RQ | 可证伪假设 | 验证/反驳标准 | 关联 M/EXP |
| --- | --- | --- | --- | --- |
| H-001 | RQ-001 | 在相同前端、分类头、优化器与训练轮数下，Mamba 的 macro-F1 不低于 LSTM | 32 个被试配对差值（Mamba − LSTM）的均值 > 0 且 95% bootstrap CI 不跨 0；若均值 < 0 且 CI 不跨 0 则反驳 | M-001、M-002、EXP-001 |
| H-002 | RQ-002 | 文献高分的相当一部分来自评估口径而非模型能力：窗口级准确率、测试集选模、训练+测试合并标准化、小测试集或全被试合并训练会抬高指标；在相同 trial 隔离与试次级指标下，FAT/EEG Conformer 与现有基线处于同一量级 | 逐项开关协议的配对阶梯中，保留原口径的分数显著高于移除泄漏/改用试次级指标的分数；公平协议下新模型的 5 种子 Macro-F1 与 EXP-001 最好模型差值的 95% CI 不显示数量级提升 | M-004、M-005、EXP-003 |
| H-003 | RQ-003 | 在 BP-001 v2.2 的共同划分、任务与种子上，预训练 EEGMamba 的试次级 Macro-F1 高于对应任务的最强已有基线 | 共同种子的配对差值 95% bootstrap CI 不跨 0 且均值 > 0；CI 跨 0 或均值 ≤ 0 则不构成预训练收益证据 | M-006、EXP-004 |

## Current Progress

- 2026-12-02：BP-001 v2.2 接入预训练 EEGMamba。发布 Mamba2 backbone 的纯 PyTorch 移植（不依赖 mamba_ssm），117 个 checkpoint 张量严格载入，chunked SSD 与逐时刻递推最大误差 ≤ 6e-8；参数量 3,277,645。s01、Valence、被试内、seed 42 的 2 epoch 链路 Smoke 已通过（测试 trial 8 个，数值不作结论）。正式网格未运行。[M-006](03_Methods_Experiments/M-006_eegmamba/Method.md) · [EXP-004](03_Methods_Experiments/EXP-004_eegmamba_baseline.md)
- 2026-12-01：EXP-003 启动。FAT 已移植并核对：参数量 114,812 与发布模型一致，state dict 逐键载入后 logits 差 0.0，Kalman RTS 平滑与 `pykalman` 数值一致。发布代码的逐被试 6/4 口径在 8 名被试、Valence 上取得窗口准确率 0.7383 ± 0.1420；每人 10 折的 s01 在 60 epoch 下为 0.6932，十折范围 0.500–0.877，最佳 epoch 为 3–31；全被试合并 8 被试 2 折 40 epoch 为 0.6367 ± 0.0517。三组均未接近 90.10%。BP-001 v2.1 下 EEG Conformer（seed 42、Valence）的 32 人被试 Macro-F1 为 0.5069 ± 0.1650，FAT + DE-LDS 为 0.4774 ± 0.1910，均与现有基线同量级或更低。把 8 被试的 6/4 口径从“合并标准化 + 测试集选模”改为“仅训练集标准化 + 末轮”后，窗口准确率由 0.7383 降至 0.4936、试次 F1 由 0.7417 降至 0.3667；改为“验证集选模”后为窗口 0.5000、试次 F1 0.4542（验证集仅 2 trial）。全量 pooled/32 被试 6/4 仍未完成。[EXP-003](03_Methods_Experiments/EXP-003_deap_gap_analysis.md)
- 2026-12-01：EXP-002 从 MATLAB 源数据复核 180 个正式 Run，复现 LibEER 官方 SVM 的四组论文均值。被试内浅层基线与 LSTM、DGCNN 的配对结论不同；跨被试已量化汇总口径和预测偏置的影响。[根因诊断与实验记录](03_Methods_Experiments/EXP-002_deap_diagnosis.md)

- 2026-11-28：BP-001 v2.0 的 180 个 CUDA 正式 Baseline Run 已完成，全部结果和日志已同步并校验。归档包含五种子指标、逐 epoch Loss、checkpoint 和混淆矩阵。 [正式结果与逐 Run 记录](03_Methods_Experiments/EXP-001_v2_results/README.md)
- 2026-11-27：BP-001 v2.0 接入 LibEER 风格 DEAP 被试内与跨被试划分、Raw EEG 与 DE/PSD Baseline。详见 [EXP-001](03_Methods_Experiments/EXP-001_deap_baselines.md)。
- 2026-11-27：Python 3.10 + torch 2.13.0 环境就绪；DEAP 32 被试数据核验完成，并缓存为 float32（`data/processed/deap/`）。
- 协议 BP-001 v1.1 已确定；LSTM/Mamba 已实现并通过 smoke；TensorBoard 日志已启用。
- 2026-11-27：LSTM seed 42 的 **valence 与 arousal 均已完成**（各 32 被试 × 5 折）。valence：Macro-F1 0.537 ± 0.098、AUC 0.562 ± 0.108，Macro-F1 显著高于多数类基线但 Accuracy 与基线无差异；arousal：Macro-F1 0.479 ± 0.081、AUC 0.518 ± 0.116，未显著高于随机，Accuracy 低于多数类基线。两者均严重过拟合。seed 43/44 与 Mamba 未运行。

## TODO

- 完成 arousal、seed 43/44，并运行 Mamba，形成完整的配对统计。
- 评估过拟合的缓解方案（验证集早停/正则），以新协议版本记录，不用测试集调参。
- 补充 Related Work（Mamba、EEG 情绪识别），核实后录入真实文献。
- 明确外周生理信号的多模态扩展协议，并决定是否需要经典特征基线。
- 完成 EXP-003 的全被试合并划分、去泄漏协议阶梯和 BP-001 v2.1 下 EEG Conformer/FAT 的 5 种子运行；当前只有部分试点与 60 epoch 结果。
- 运行 EXP-004 的 EEGMamba 正式网格（两任务 × 两协议 × 5 种子），并与 EXP-001 在共同种子上做配对比较。
- 核实 FAT 论文的 DEAP 10 折与“全被试数据”表述，必要时联系作者或寻找未发布的预处理脚本；在此之前不把 90.10% 当作可复现基准。

## Milestones

| 里程碑 | 验收产物 | 计划日期 | 状态 |
| --- | --- | --- | --- |
| 协议确定 | BP-001 v1.1，数据划分与指标可复现 | 2026-11-27 | 完成 |
| 环境与数据 | 依赖锁定、数据缓存、校验值 | 2026-11-27 | 完成 |
| BP-001 v2.0 基线复现 | EXP-001 的 180 个正式 Run 记录与汇总指标 | 2026-11-28 | 完成 |
| 方法验证 | 多种子统计与外周模态扩展 | 待定 | 待开始 |

## 文档索引

[Benchmark](01_Benchmark_Protocol.md) · [Related Work](02_Related_Work.md) · [Methods & Experiments](03_Methods_Experiments/) · [Findings](04_Research_Findings.md)
