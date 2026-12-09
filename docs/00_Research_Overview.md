# EEG-mamba：Research Overview

> 数据集现状、目录布局、每数据集记录与 benchmark 规则见 [Benchmark Protocol](01_Benchmark_Protocol.md)；跨数据集结果见 [结果矩阵](06_Results_Matrix.md)。协议正文只保留当前版本，冻结历史见 [archive](archive/)。

## 1. Research Goals

本项目的路线是 **benchmark → challenge → method innovation**：先在 7 个数据集、8 个分类任务上建立可复现、防泄漏、口径明确的 EEG benchmark，识别现有评价与模型在真实数据上的失效模式；再针对 benchmark 暴露的 challenge 设计和检验 Mamba 类方法。重点不是“把 Mamba 套到 EEG 上”，而是先回答“EEG 任务到底难在哪、现有分数是否可信”。

**阶段 1（进行中）· Benchmark 与评价审计**：覆盖 DEAP 情绪二分类（valence/arousal）、CHB-MIT 癫痫、HMC 睡眠分期、CUCOVID、BCI 2a/2b 运动想象、NMT 正常/异常。统一 grouped split、泄漏审计、decision unit 与 averaging rule；不以“优于文献数值”作为成功标准。

**阶段 2（进行中）· 受控模型比较**：在统一协议与训练预算下比较 Mamba 类方法与 LSTM/CNN/Transformer/经典基线，报告收益、边界条件与负结果；DEAP 的 180 个正式 Run 与 BP-002 六任务 A0–A3 是当前固定对照。

**阶段 3（待开始）· 方法创新**：以 benchmark 暴露的 challenge（长程依赖、跨通道拓扑、非平稳、低信噪比、小样本）为输入，设计 EEG-specific Mamba 模块；每个新模块须对应可证伪假设，并与参数/FLOP/训练预算匹配的对照比较。当前尚未登记新模块。

**成功标准**：完成约定 Run、通过泄漏审计、产出可复核指标与不确定性；负面结果和边界条件同样计入产出。多数据集 Mamba 基线的成功标准是完成约定 Run、通过泄漏审计并产出可复核指标；后续对 Mamba 的改动以该基线为固定对照。

## 2. Research Questions

研究主线按 **benchmark → challenge → method innovation** 组织：RQ-002/RQ-005/RQ-006 负责 benchmark 与评价审计；RQ-001/RQ-003 负责 Mamba 与预训练基线的受控比较；RQ-004 负责条件信号；RQ-007 负责在 benchmark 暴露的 challenge 上做方法创新。

| ID | 问题 | 优先级 | 状态 |
| --- | --- | --- | --- |
| RQ-001 | 在 DEAP 的被试内 5 折交叉验证下，Mamba 与 LSTM 在 valence/arousal 二分类上的性能差异如何？ | 高 | 进行中 |
| RQ-002 | 文献报告的 DEAP 被试内 90% 与本地约 55% Macro-F1 的差距由哪些协议因素解释？公开的 FAT 代码能否复现其 90.10%？EEG Conformer 在相同公平协议下能否缩小差距？ | 高 | 进行中 |
| RQ-003 | 预训练 EEG 基础模型 EEGMamba 在相同 DEAP 划分与训练预算下，是否优于从头训练的基线？ | 中 | 正式基线及配对复算完成，未建立正向优势 |
| RQ-004 | 双重留出被试和刺激后，EEG 能否预测去掉加性参与者和视频效应的试次自评差异？ | 高 | [EXP-005](03_Methods_Experiments/M-007_conditional_eeg/EXP-005.md) |
| RQ-005 | 在 CHB-MIT、HMC、CUCOVID、BCI 2a/2b、NMT 六个任务上，A3 相对 A0 的 macro-F1 是否跨任务一致提升？ | 高 | BP-002 v1.3 已冻结；CHB chb09 归档 Exploratory、22 人 Primary Cohort 通过；NMT G1、覆盖与种子 42 训练完成（A3−A0 −0.0208，CI 跨零），43/44 待补 |
| RQ-006 | 在 BP-002 的多数据集划分上，外部已发表 EEG+Mamba 方法（EEG-ConvMamba、EvoBrain、FEMBA、LuMamba、SAMBA）相对 A3 + LinearSVC、EEGMamba 表现如何？ | 高 | EXP-036 目标已修订为外部 SOTA 基线；权重已下载并校验；尚未运行 |
| RQ-007 | 在 benchmark 暴露的 challenge（长程依赖、跨通道拓扑、非平稳、低信噪比、小样本）上，哪种 EEG-specific Mamba 模块能在参数/FLOP/训练预算匹配下带来可复现的跨任务增益？ | 高 | 待登记；假设与 EXP 尚未建立 |

## 3. Hypotheses

| ID | 关联 RQ | 可证伪假设 | 验证/反驳标准 | 关联 M/EXP |
| --- | --- | --- | --- | --- |
| H-001 | RQ-001 | 在相同前端、分类头、优化器与训练轮数下，Mamba 的 macro-F1 不低于 LSTM | 32 个被试配对差值（Mamba − LSTM）的均值 > 0 且 95% bootstrap CI 不跨 0；若均值 < 0 且 CI 不跨 0 则反驳 | M-001、M-002、EXP-001 |
| H-002 | RQ-002 | 文献高分的相当一部分来自评估口径而非模型能力：窗口级准确率、测试集选模、训练+测试合并标准化、小测试集或全被试合并训练会抬高指标；在相同 trial 隔离与试次级指标下，FAT/EEG Conformer 与现有基线处于同一量级 | 逐项开关协议的配对阶梯中，保留原口径的分数显著高于移除泄漏/改用试次级指标的分数；公平协议下新模型的 5 种子 Macro-F1 与 EXP-001 最好模型差值的 95% CI 不显示数量级提升 | M-004、M-005、EXP-003 |
| H-003 | RQ-003 | 在 BP-001 v2.2 的共同划分、任务与种子上，预训练 EEGMamba 的试次级 Macro-F1 高于对应任务的最强已有基线 | 共同种子的配对差值 95% bootstrap CI 不跨 0 且均值 > 0；CI 跨 0 或均值 ≤ 0 则不构成预训练收益证据 | M-006、EXP-004 |
| H-004 | RQ-004 | 共享同一视频的群体评分倾向之外，DEAP 的 EEG 表示可预测个体—刺激交互 | 两项任务分别比较条件 log loss 与 0.5，对预定主配置报告 97.5% 被试×视频簇区间。区间下界大于零构成支持 | M-007、EXP-005 |
| H-005 | RQ-005 | 在每个合格任务上，完整预处理臂 A3 的 macro-F1 相对格式基线 A0 有正提升，且按独立单元 bootstrap 的 95% CI 下界 > 0 | 合格任务数由 G1 决定：NMT G1 与覆盖核验已于 2026-12-08 通过，BP-002 v1.3 按 6 个任务 ≥4 的预注册规则执行；若后续复核发现 NMT 覆盖不足则降为 5 个任务 ≥4；否则按任务依赖或无证据报告，不做事后改判 | M-010、EXP-035、BP-002 |
| H-006 | RQ-006 | 在任务匹配的数据集上（BCI：EEG-ConvMamba；CHB：EvoBrain；HMC：FEMBA-TUSL；CUCOVID/NMT：FEMBA-TUAB），外部 SOTA 方法的 macro-F1 高于 A3 + LinearSVC | 按独立单元配对 bootstrap 的 95% CI 下界 > 0 计为支持；至少 3/5 个任务成立才主张“外部 SOTA 优于经典基线”；需在同一 7/1/1（BCI）或同一 holdout split 上重跑 A3 LinearSVC 作为配对控制 | EXP-036 |
| H-007 | RQ-006 | frozen foundation probe（FEMBA/LuMamba/SAMBA/EEGMamba）在 ≥3/6 个任务上高于 A3 + LinearSVC | 同一 BP-002 split 上，linear probe 的 macro-F1 配对差值 95% CI 下界 > 0；至少 3 个任务成立才主张“预训练表示优于经典特征” | EXP-036 |

## 4. Current Progress

- 2026-12-09：研究定位重构。主线明确为 benchmark → challenge → method innovation；README 改为以 benchmark 与评价审计为先；新增 RQ-007（待登记）。
- 2026-12-09：文档重构。01 合并数据集目录并只保留当前协议，历史版本归档到 `docs/archive/`；05 合并调度器；08 重命名为 06；新增 [Docs 索引](README.md) 与旧路径映射。
- 2026-12-08：数据集文档重构。01 §1 成为数据集目录，06 成为结果矩阵；DEAP 与六个多数据集任务同级。
- 2026-12-08：EXP-036 转向外部 SOTA 基线（EEG-ConvMamba、EvoBrain、FEMBA/LuMamba/SAMBA；EEGMamba 作本地参照）。权重已下载并校验；EvoBrain 缺 CHB dataloader，需自写适配器；尚未运行。
- 2026-12-08：NMT G1 与覆盖核验通过，BP-002 v1.3 纳入 NMT（六任务）。seed 42 的 A3−A0 = −0.0208，95% CI [−0.0507, 0.0091] 跨零；43/44 待补。
- 2026-12-08：RQ-005/EXP-035 完成六任务 A0–A3+B1。A3−A0：CHB −0.0432、HMC +0.0255、CUCOVID +0.1481、BCI 2a +0.0309、BCI 2b +0.0156、NMT −0.0208；均无正向证据。 [EXP-035](03_Methods_Experiments/EXP-035_multidataset_preprocessing_baselines.md)
- 2026-12-05：RQ-001 公司服务器批次停止并回传；LSTM 170/640 折可复用，Mamba 0/960 折。 [恢复记录](03_Methods_Experiments/EXP-001_deap_baselines.md#2026-12-05-公司服务器恢复记录)
- 2026-12-04：EXP-033/034 完成。EEGMamba 90→270 步的平均验证 Macro-F1 +0.0031，验证 log loss 上升；未达扩大验证门槛。
- 2026-12-04：ClaudeEEG 首轮审计完成。200 个正式 Run 的划分可重建，EXP-005 的 20 个矩形覆盖 1,280 个测试格各一次。 [审计 Run](../runs/claude-eeg-audit/20261204-150013_claude-eeg-first-audit_5ec80e22/metrics.json)
- 2026-12-03：RQ-004 推进缺失、评分链接、条件置信集合与功效分析；DREAMER 本地入口验证，FACED/DENS 仅结构预检。
- 2026-12-03：RQ-003 正式配对包完成。跨被试 Valence +0.0230 的 95% CI 跨零，被试内两项为负；Brier 优势经双轴校准后收窄。 [配对复算](03_Methods_Experiments/EXP-014_eegmamba_paired.md) · [校准](03_Methods_Experiments/EXP-015_eegmamba_probability.md)
- 2026-12-02：RQ-004 推进固定边际、压力测试、精确对照与全局重拟合；DREAMER 未获授权。
- 2026-12-02：转入实证研究，暂停稿件更新；新增被试×视频双重留出，DE 配置未建立相对 0.5 的增益。 [EXP-005](03_Methods_Experiments/M-007_conditional_eeg/EXP-005.md)
- 2026-12-02：RQ-002 固定预测复算与 FAT 选模对照完成，形成 ICML 2027 匿名稿。
- 2026-12-02：EXP-003 补齐 5 seeds 与 Arousal；FAT/Conformer 仍与文献 90% 有差距；pooled 仅 2/10 折。 [EXP-003](03_Methods_Experiments/EXP-003_deap_gap_analysis.md)
- 2026-12-02：BP-001 v2.2 接入 EEGMamba；20/20 Run 完成。被试内低于最强基线，跨被试 Valence 略高、Arousal 略低。 [EXP-004](03_Methods_Experiments/EXP-004_eegmamba_baseline.md)
- 2026-12-01：EXP-003 启动；FAT 移植与数值核对完成；发布口径 8 被试 Valence 窗口 0.7383，仍未达 90.10%。
- 2026-12-01：EXP-002 复核 180 个 Run 与 LibEER SVM 四组均值；量化汇总口径和预测偏置的影响。
- 2026-11-28：BP-001 v2.0 的 180 个 CUDA 正式 Run 完成并回传校验。
- 2026-11-27：BP-001 v2.0 接入 LibEER 划分与 Raw/DE/PSD 基线；环境与 DEAP 缓存就绪。
- 2026-11-27：BP-001 v1.1 确定；LSTM seed 42 的 valence/arousal 完成，均严重过拟合；seed 43/44 与 Mamba 未运行。

## 5. TODO

- 按 EXP-001 恢复清单补齐 LSTM seed 43/44 与 Mamba seed 42–44，形成完整的配对统计。
- 评估过拟合的缓解方案（验证集早停/正则），以新协议版本记录，不用测试集调参。
- Mamba 部分已录入 [Related Work](02_Related_Work.md)（RW-008–RW-038，2026-12-08 核验）；EEG 情绪识别的旧条目仍待补。
- 明确外周生理信号的多模态扩展协议，并决定是否需要经典特征基线。
- EXP-003 的全被试合并运行仅完成 2/10 折，去泄漏协议阶梯仍待扩展到完整样本。
- EXP-004 的共同种子配对复算见 [EXP-014](03_Methods_Experiments/EXP-014_eegmamba_paired.md)。更充分的微调配方仍待独立实验检验。
- 核实 FAT 论文的 DEAP 10 折与“全被试数据”表述，必要时联系作者或寻找未发布的预处理脚本；在此之前不把 90.10% 当作可复现基准。

## 6. Milestones

| 里程碑 | 验收产物 | 计划日期 | 状态 |
| --- | --- | --- | --- |
| 协议确定 | BP-001 v1.1，数据划分与指标可复现 | 2026-11-27 | 完成 |
| 环境与数据 | 依赖锁定、数据缓存、校验值 | 2026-11-27 | 完成 |
| BP-001 v2.0 基线复现 | EXP-001 的 180 个正式 Run 记录与汇总指标 | 2026-11-28 | 完成 |
| 方法验证 | 多种子统计与外周模态扩展 | 待定 | 待开始 |

## 7. 文档索引

[Benchmark & Datasets](01_Benchmark_Protocol.md) · [Results Matrix](06_Results_Matrix.md) · [Engineering](05_Engineering_Runbook.md) · [Related Work](02_Related_Work.md) · [Methods & Experiments](03_Methods_Experiments/) · [Findings](04_Research_Findings.md) · [Docs index](README.md)
