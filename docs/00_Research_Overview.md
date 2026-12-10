# EEG-mamba：Research Overview

> 数据集现状、目录布局、每数据集记录与 benchmark 规则见 [Benchmark Protocol](01_benchmark/README.md)；跨数据集结果见 [结果矩阵](06_Results_Matrix.md)。协议正文只保留当前版本，冻结历史见 [archive](archive)。

## 1. Research Goals

本项目的路线是 **benchmark → challenge → method innovation**：先在 7 个数据集、8 个分类任务上建立可复现、防泄漏、口径明确的 EEG benchmark，识别现有评价与模型在真实数据上的失效模式；再针对 benchmark 暴露的难点设计并检验 Mamba 类方法。重点不是“把 Mamba 套到 EEG 上”，而是先回答“EEG 任务到底难在哪、现有分数是否可信”。

**阶段 1（进行中）· Benchmark 与评价审计**：覆盖 DEAP 情绪二分类（valence/arousal）、CHB-MIT 癫痫、HMC 睡眠分期、CUCOVID、BCI 2a/2b 运动想象、NMT 正常/异常。DEAP 相关的 RQ-001～RQ-004 已停止，只保留已完成实验与结论（§2.1）；当前推进六个多数据集任务。统一分组划分、泄漏审计、决策单元与汇总规则；不以“优于文献数值”作为成功标准。

**阶段 2（进行中）· 受控模型比较**：在统一协议与训练预算下比较 Mamba 类方法与 LSTM/CNN/Transformer/经典基线，报告收益、边界条件与负结果；当前固定对照是多数据集基准协议六个任务在四档预处理（格式基线、滤波、伪迹剔除、完整预处理）下的结果。

**阶段 3（待开始）· 方法创新**：以 benchmark 暴露的难点（长程依赖、跨通道拓扑、非平稳、低信噪比、小样本）为输入，设计 EEG-specific Mamba 模块；每个新模块须对应可证伪假设，并与参数/FLOP/训练预算匹配的对照比较。当前尚未登记新模块。

**成功标准**：完成约定 Run、通过泄漏审计、产出可复核指标与不确定性；负面结果和边界条件同样计入产出。多数据集 Mamba 基线的成功标准是完成约定 Run、通过泄漏审计并产出可复核指标；后续对 Mamba 的改动以该基线为固定对照。

## 2. Research Questions

当前只保留三个活跃研究问题。为避免符号代指，先约定术语：

- **多数据集基准协议（其他文档与 Run 元数据中的 BP-002）**：在 CHB-MIT 癫痫、HMC 睡眠分期、CUCOVID、BCI 2a/2b 运动想象、NMT 正常/异常六个任务上使用统一划分、预处理、指标和统计口径的评价协议，当前版本 v1.3。
- **预处理四档（其他文档与 Run 元数据中的 A0–A3）**：
  - **A0 格式基线**：只统一解码、重采样和切窗，不做滤波与伪迹处理；
  - **A1 滤波**：在格式基线基础上加 0.5–45 Hz 带通与工频陷波；
  - **A2 伪迹剔除**：在滤波基础上加坏窗/坏通道剔除；
  - **A3 完整预处理**：在伪迹剔除基础上做逐窗口、逐通道 z-score。

| ID | 问题 | 优先级 | 状态 |
| --- | --- | --- | --- |
| RQ-005 | 在 CHB-MIT、HMC、CUCOVID、BCI 2a/2b、NMT 六个任务上，完整预处理（A3）相对格式基线（A0）的 macro-F1 是否跨任务一致提升？ | 高 | 多数据集基准协议 v1.3 已冻结；CHB chb09 归档 Exploratory、22 人 Primary Cohort 通过；NMT 纳入门槛、覆盖与种子 42 训练完成（完整预处理−格式基线 −0.0208，CI 跨零），种子 43/44 待补 |
| RQ-006 | 在多数据集基准协议的划分上，外部已发表 EEG+Mamba 方法（EEG-ConvMamba、EvoBrain、FEMBA、LuMamba、SAMBA）相对“完整预处理 + LinearSVC”、EEGMamba 表现如何？ | 高 | 外部基线已按任务拆分为独立实验记录；权重已下载并校验；尚未运行 |
| RQ-007 | 在 benchmark 暴露的难点（长程依赖、跨通道拓扑、非平稳、低信噪比、小样本）上，哪种 EEG-specific Mamba 模块能在参数/FLOP/训练预算匹配下带来可复现的跨任务增益？ | 高 | 待登记；假设与实验尚未建立 |

### 2.1 已停止的研究问题

RQ-001～RQ-004 经确认研究价值不足，于 2026-12-09 停止，不再补实验、不更新判定标准；已完成实验与结论保留如下，作为负结果存档。相关假设 H-001～H-004 一并停止。

| ID | 原问题 | 已做实验 | 结论（已停止，不再推进） |
| --- | --- | --- | --- |
| RQ-001 | DEAP 被试内 5 折下，Mamba 与 LSTM 在 valence/arousal 二分类上的性能差异 | EXP-001（LSTM 种子 42 两任务、种子 43/44 部分回传；Mamba 未完成）、EXP-002 固定预测复核 | LSTM valence Macro-F1 0.537 ± 0.098、arousal 0.479 ± 0.081，训练/测试 loss 差距大，严重过拟合；被试内 DE + LR 显著优于 LSTM（F-005）。Mamba 正式配对未完成，停止后不再补齐，因此不报告 Mamba 与 LSTM 的对比结论。 |
| RQ-002 | 文献报告 DEAP 被试内约 90% 与本地约 55% Macro-F1 的差距由哪些协议因素解释；FAT 的 90.10% 能否复现；EEG Conformer 能否在公平协议下缩小差距 | EXP-003（FAT 发布口径、10 折、全被试合并、Mixup/增强、去泄漏阶梯、固定轨迹选模）、EXP-002 固定预测复算 | FAT 发布口径 8 被试窗口准确率 0.7383、试次 Macro-F1 0.7417；全量 32 被试 200 epoch 为窗口 0.7716、试次 F1 0.7573；均未达 90.10%。公平试次级指标下，FAT/EEG Conformer 与本地 LSTM（0.537）、DGCNN + DE-LDS（0.5438）、DE + LR（0.5546）同量级。高分主要来自评估口径（窗口级准确率、测试集选模、训练+测试合并标准化、小测试集），而非模型能力；90.10% 不再当作可复现基准。全被试合并仅完成 2/10 折。 |
| RQ-003 | 预训练 EEG 基础模型 EEGMamba 在相同 DEAP 划分与训练预算下，是否优于从头训练的基线 | EXP-004（20 个正式 Run）、EXP-014 配对复算、EXP-015 概率校准、EXP-033/034 探索 | 被试内 valence/arousal Macro-F1 0.4186/0.3955，低于最强基线 0.5438/0.5179；跨被试 valence 0.4923 略高于 0.4693、arousal 0.4052 低于 0.4589；跨被试 valence 配对差 +0.0230，95% CI 跨零。原 Brier 概率优势经双轴校准后大幅收窄；训练从 90 步延长到 270 步，验证 Macro-F1 仅 +0.0031 而验证 log loss 上升。未建立预训练正向优势。 |
| RQ-004 | 双重留出被试和刺激后，EEG 能否预测去掉加性参与者和视频效应的试次自评差异 | EXP-005 双重留出（6 个正式 Run）、EXP-006～011 固定边际、EXP-012/016～029 缺失与掩码边际、EXP-033 基线消融 | 行为对照检出两项任务的信号；指定 DE、冻结 EEGMamba 和外围传感器探针均未建立相对常数分布的条件 log loss 优势；实际 DE 方向区间未排除 0.25 的效应，缺少独立队列确认。不能据此外推为“EEG 无信息”。 |

## 3. Hypotheses

只保留与活跃研究问题对应的可证伪假设；H-001～H-004 随 RQ-001～RQ-004 停止，判定标准不再维护，原始记录见对应实验文档。

| ID | 关联 RQ | 可证伪假设 | 验证/反驳标准 | 关联方法与实验 |
| --- | --- | --- | --- | --- |
| H-005 | RQ-005 | 在每个合格任务上，完整预处理（A3）的 macro-F1 相对格式基线（A0）有正提升，且按独立单元 bootstrap 的 95% CI 下界 > 0 | 合格任务数由 NMT 纳入门槛决定：NMT 门槛与覆盖核验已于 2026-12-08 通过，按六任务中至少 4 个任务成立的预注册规则执行；若后续复核发现 NMT 覆盖不足则降为五任务中至少 4 个；否则按任务依赖或无证据报告，不做事后改判 | 各任务预处理实验、多数据集基准协议 |
| H-006 | RQ-006 | 在任务匹配的数据集上（BCI：EEG-ConvMamba；CHB：EvoBrain；HMC：FEMBA-TUSL；CUCOVID/NMT：FEMBA-TUAB），外部 SOTA 方法的 macro-F1 高于“完整预处理 + LinearSVC” | 按独立单元配对 bootstrap 的 95% CI 下界 > 0 计为支持；至少 3/5 个任务成立才主张“外部 SOTA 优于经典基线”；需在同一 7/1/1（BCI）或同一 holdout 划分上重跑完整预处理 + LinearSVC 作为配对控制 | 各任务外部基线实验 |
| H-007 | RQ-006 | frozen foundation probe（FEMBA/LuMamba/SAMBA/EEGMamba）在至少 3/6 个任务上高于“完整预处理 + LinearSVC” | 多数据集基准协议的同一划分上，linear probe 的 macro-F1 配对差值 95% CI 下界 > 0；至少 3 个任务成立才主张“预训练表示优于经典特征” | 各任务外部基线实验 |

## 4. Current Progress

- 2026-12-09：停止 RQ-001～RQ-004，保留已完成实验与结论（§2.1）；同步停止 H-001～H-004，不再补实验。
- 2026-12-09：研究定位重构。主线明确为 benchmark → challenge → method innovation；README 改为以 benchmark 与评价审计为先；新增 RQ-007（待登记）。
- 2026-12-09：文档重构。01 合并数据集目录并只保留当前协议，历史版本归档到 `docs/archive/`；05 合并调度器；08 重命名为 06；新增 [Docs 索引](README.md) 与旧路径映射。
- 2026-12-08：数据集文档重构。01 §1 成为数据集目录，06 成为结果矩阵；DEAP 与六个多数据集任务同级。
- 2026-12-10：实验记录按任务重构。`docs/03_Methods_Experiments/` 取消 `cross_task/`，改为五个任务目录；原多数据集预处理实验按数据集拆分，外部 SOTA 基线按任务拆分。共享预处理与基线规格归并到 [Benchmark 协议](01_benchmark/README.md)，未改动划分、指标或已有 Run。
- 2026-12-08：外部 SOTA 基线转向（EEG-ConvMamba、EvoBrain、FEMBA/LuMamba/SAMBA；EEGMamba 作本地参照）。权重已下载并校验；EvoBrain 缺 CHB dataloader，需自写适配器；尚未运行。
- 2026-12-08：NMT 纳入门槛与覆盖核验通过，多数据集基准协议 v1.3 纳入 NMT（六任务）。种子 42 的完整预处理−格式基线 = −0.0208，95% CI [−0.0507, 0.0091] 跨零；种子 43/44 待补。
- 2026-12-08：RQ-005 完成六任务四档预处理与经典基线。完整预处理−格式基线：CHB −0.0432、HMC +0.0255、CUCOVID +0.1481、BCI 2a +0.0309、BCI 2b +0.0156、NMT −0.0208；均无正向证据。 [各任务预处理实验](03_Methods_Experiments/)
- 2026-12-05：RQ-001 公司服务器批次停止并回传；LSTM 170/640 折可复用，Mamba 0/960 折。 [恢复记录](03_Methods_Experiments/emotion/EXP-001_deap_baselines.md#2026-12-05-公司服务器恢复记录)
- 2026-12-04：EXP-033/034 完成。EEGMamba 90→270 步的平均验证 Macro-F1 +0.0031，验证 log loss 上升；未达扩大验证门槛。
- 2026-12-04：ClaudeEEG 首轮审计完成。200 个正式 Run 的划分可重建，EXP-005 的 20 个矩形覆盖 1,280 个测试格各一次。 [审计 Run](../runs/claude-eeg-audit/20261204-150013_claude-eeg-first-audit_5ec80e22/metrics.json)
- 2026-12-03：RQ-004 推进缺失、评分链接、条件置信集合与功效分析；DREAMER 本地入口验证，FACED/DENS 仅结构预检。
- 2026-12-03：RQ-003 正式配对包完成。跨被试 valence +0.0230 的 95% CI 跨零，被试内两项为负；Brier 优势经双轴校准后收窄。 [配对复算](03_Methods_Experiments/emotion/EXP-014_eegmamba_paired.md) · [校准](03_Methods_Experiments/emotion/EXP-015_eegmamba_probability.md)
- 2026-12-02：RQ-004 推进固定边际、压力测试、精确对照与全局重拟合；DREAMER 未获授权。
- 2026-12-02：转入实证研究，暂停稿件更新；新增被试×视频双重留出，DE 配置未建立相对 0.5 的增益。 [EXP-005](03_Methods_Experiments/emotion/M-007_conditional_eeg/EXP-005_individual_response_discrimination.md)
- 2026-12-02：RQ-002 固定预测复算与 FAT 选模对照完成，形成 ICML 2027 匿名稿。
- 2026-12-02：EXP-003 补齐 5 seeds 与 arousal；FAT/Conformer 仍与文献 90% 有差距；全被试合并仅 2/10 折。 [EXP-003](03_Methods_Experiments/emotion/EXP-003_deap_gap_analysis.md)
- 2026-12-02：DEAP 基准协议 v2.2 接入 EEGMamba；20/20 Run 完成。被试内低于最强基线，跨被试 valence 略高、arousal 略低。 [EXP-004](03_Methods_Experiments/emotion/EXP-004_eegmamba_baseline.md)
- 2026-12-01：EXP-003 启动；FAT 移植与数值核对完成；发布口径 8 被试 valence 窗口 0.7383，仍未达 90.10%。
- 2026-12-01：EXP-002 复核 180 个 Run 与 LibEER SVM 四组均值；量化汇总口径和预测偏置的影响。
- 2026-11-28：DEAP 基准协议 v2.0 的 180 个 CUDA 正式 Run 完成并回传校验。
- 2026-11-27：DEAP 基准协议 v2.0 接入 LibEER 划分与 Raw/DE/PSD 基线；环境与 DEAP 缓存就绪。
- 2026-11-27：DEAP 基准协议 v1.1 确定；LSTM 种子 42 的 valence/arousal 完成，均严重过拟合；种子 43/44 与 Mamba 未运行。

## 5. TODO

- 补齐 NMT 种子 43/44，完成六任务完整统计（RQ-005）。
- 预处理遗留核查：45 Hz 低通后 50/60 Hz 陷波的额外作用、CUCOVID 短闭眼段滤波边缘、量化误差与削顶拒绝率、逐窗 z-score 对 Hjorth `activity` 的影响；在下一版协议或方法论文中处理。
- 运行外部 SOTA 基线（RQ-006）；EvoBrain 需先补 CHB dataloader。
- 登记 RQ-007 的可证伪假设与实验（阶段 3）。
- Mamba 部分已录入 [Related Work](02_Related_Work.md)（RW-008–RW-038，2026-12-08 核验）；EEG 情绪识别的旧条目仍待补。
- 明确外周生理信号的多模态扩展协议，并决定是否需要经典特征基线。

## 6. Milestones

| 里程碑 | 验收产物 | 计划日期 | 状态 |
| --- | --- | --- | --- |
| 协议确定 | DEAP 基准协议 v1.1，数据划分与指标可复现 | 2026-11-27 | 完成 |
| 环境与数据 | 依赖锁定、数据缓存、校验值 | 2026-11-27 | 完成 |
| DEAP 基准协议 v2.0 基线复现 | EXP-001 的 180 个正式 Run 记录与汇总指标 | 2026-11-28 | 完成 |
| 方法验证 | 多种子统计与外周模态扩展 | 待定 | 待开始 |

## 7. 文档索引

[Benchmark & Datasets](01_benchmark/README.md) · [Results Matrix](06_Results_Matrix.md) · [Engineering](05_Engineering_Runbook.md) · [Related Work](02_Related_Work.md) · [Methods & Experiments](03_Methods_Experiments) · [Findings](04_Research_Findings.md) · [Docs index](README.md)
