# EEG-mamba：Research Overview

> 数据集现状、目录布局与每数据集记录见 [数据集目录](07_Datasets.md)；跨数据集结果见 [结果矩阵](08_Results_Matrix.md)。协议文档只保留规则，不复制数据集状态。

## Research Goals

在 DEAP 预处理数据（32 被试、32 导 EEG、128 Hz）上建立可复现的情绪二分类基线，并在相同数据划分与训练预算下比较 LSTM 与 Mamba 的性能差异。当前阶段仅使用 EEG 通道；外周生理信号的多模态融合留待后续协议版本。

**成功标准**：完成 32 被试 × 5 折 × valence/arousal 两个任务 × LSTM/Mamba 两个模型的完整运行，产出每折、每被试与跨被试汇总指标，并保留可追溯的 Run 记录。本阶段不以“优于文献数值”作为成功标准。

多数据集方向：在 BP-002 的六任务（CHB-MIT、HMC、CUCOVID、BCI 2a、BCI 2b、NMT）上建立可复现的预处理与 raw EEG Mamba 基线。Mamba 基线的成功标准是完成约定 Run、通过泄漏审计并产出可复核指标；后续对 Mamba 的改动以该基线为固定对照。

## Research Questions

| ID | 问题 | 优先级 | 状态 |
| --- | --- | --- | --- |
| RQ-001 | 在 DEAP 的被试内 5 折交叉验证下，Mamba 与 LSTM 在 valence/arousal 二分类上的性能差异如何？ | 高 | 进行中 |
| RQ-002 | 文献报告的 DEAP 被试内 90% 与本地约 55% Macro-F1 的差距由哪些协议因素解释？公开的 FAT 代码能否复现其 90.10%？EEG Conformer 在相同公平协议下能否缩小差距？ | 高 | 进行中 |
| RQ-003 | 预训练 EEG 基础模型 EEGMamba 在相同 DEAP 划分与训练预算下，是否优于从头训练的基线？ | 中 | 正式基线及配对复算完成，未建立正向优势 |
| RQ-004 | 双重留出被试和刺激后，EEG 能否预测去掉加性参与者和视频效应的试次自评差异？ | 高 | [EXP-005](03_Methods_Experiments/M-007_conditional_eeg/EXP-005.md) |
| RQ-005 | 在 CHB-MIT、HMC、CUCOVID、BCI 2a/2b 五个任务上，A3 相对 A0 的 macro-F1 是否跨任务一致提升？ | 高 | BP-002 v1.3 已冻结；CHB chb09 归档 Exploratory、22 人 Primary Cohort 通过；NMT G1、覆盖与种子 42 训练完成（A3−A0 −0.0208，CI 跨零），43/44 待补 |
| RQ-006 | 在 BP-002 的多数据集划分上，外部已发表 EEG+Mamba 方法（EEG-ConvMamba、EvoBrain、FEMBA、LuMamba、SAMBA）相对 A3 + LinearSVC、EEGMamba 表现如何？ | 高 | EXP-036 目标已修订为外部 SOTA 基线；权重已下载并校验；尚未运行 |

## Hypotheses

| ID | 关联 RQ | 可证伪假设 | 验证/反驳标准 | 关联 M/EXP |
| --- | --- | --- | --- | --- |
| H-001 | RQ-001 | 在相同前端、分类头、优化器与训练轮数下，Mamba 的 macro-F1 不低于 LSTM | 32 个被试配对差值（Mamba − LSTM）的均值 > 0 且 95% bootstrap CI 不跨 0；若均值 < 0 且 CI 不跨 0 则反驳 | M-001、M-002、EXP-001 |
| H-002 | RQ-002 | 文献高分的相当一部分来自评估口径而非模型能力：窗口级准确率、测试集选模、训练+测试合并标准化、小测试集或全被试合并训练会抬高指标；在相同 trial 隔离与试次级指标下，FAT/EEG Conformer 与现有基线处于同一量级 | 逐项开关协议的配对阶梯中，保留原口径的分数显著高于移除泄漏/改用试次级指标的分数；公平协议下新模型的 5 种子 Macro-F1 与 EXP-001 最好模型差值的 95% CI 不显示数量级提升 | M-004、M-005、EXP-003 |
| H-003 | RQ-003 | 在 BP-001 v2.2 的共同划分、任务与种子上，预训练 EEGMamba 的试次级 Macro-F1 高于对应任务的最强已有基线 | 共同种子的配对差值 95% bootstrap CI 不跨 0 且均值 > 0；CI 跨 0 或均值 ≤ 0 则不构成预训练收益证据 | M-006、EXP-004 |
| H-004 | RQ-004 | 共享同一视频的群体评分倾向之外，DEAP 的 EEG 表示可预测个体—刺激交互 | 两项任务分别比较条件 log loss 与 0.5，对预定主配置报告 97.5% 被试×视频簇区间。区间下界大于零构成支持 | M-007、EXP-005 |
| H-005 | RQ-005 | 在每个合格任务上，完整预处理臂 A3 的 macro-F1 相对格式基线 A0 有正提升，且按独立单元 bootstrap 的 95% CI 下界 > 0 | 合格任务数由 G1 决定：NMT G1 与覆盖核验已于 2026-12-08 通过，BP-002 v1.3 按 6 个任务 ≥4 的预注册规则执行；若后续复核发现 NMT 覆盖不足则降为 5 个任务 ≥4；否则按任务依赖或无证据报告，不做事后改判 | M-010、EXP-035、BP-002 |
| H-006 | RQ-006 | 在任务匹配的数据集上（BCI：EEG-ConvMamba；CHB：EvoBrain；HMC：FEMBA-TUSL；CUCOVID/NMT：FEMBA-TUAB），外部 SOTA 方法的 macro-F1 高于 A3 + LinearSVC | 按独立单元配对 bootstrap 的 95% CI 下界 > 0 计为支持；至少 3/5 个任务成立才主张“外部 SOTA 优于经典基线”；需在同一 7/1/1（BCI）或同一 holdout split 上重跑 A3 LinearSVC 作为配对控制 | EXP-036 |
| H-007 | RQ-006 | frozen foundation probe（FEMBA/LuMamba/SAMBA/EEGMamba）在 ≥3/6 个任务上高于 A3 + LinearSVC | 同一 BP-002 split 上，linear probe 的 macro-F1 配对差值 95% CI 下界 > 0；至少 3 个任务成立才主张“预训练表示优于经典特征” | EXP-036 |

## Current Progress

- 2026-12-08：数据集文档重构。新增 [数据集目录](07_Datasets.md) 与 [结果矩阵](08_Results_Matrix.md)，DEAP 与六个多数据集任务同级；SVM/LinearSVC 作为 classical baseline 统一记录。每个数据集目录新增 `dataset_description.json`、`manifest.csv`、`README.md`；项目 `data/` 改为纯符号链接。
- 2026-12-08：EXP-036 目标修订。主基线从本地简化 M-002/M-011 改为外部已发表 SOTA 实现：EEG-ConvMamba（BCI）、EvoBrain（CHB）、FEMBA/LuMamba/SAMBA（foundation frozen probe），EEGMamba 作本地参照。M-011 标记为已放弃，仅保留历史记录。已下载并校验 EEGMamba、FEMBA TUAB/TUSL base、LuMamba、SAMBA-2s/100s、EEG-Mamba-S 权重（[清单](03_Methods_Experiments/EXP-036_evidence/weights_manifest.md)）。发现 EvoBrain 公共仓库缺 `dataloader_chb.py`，CHB-MIT 需自写适配器；五个候选均依赖 `mamba_ssm`/CUDA，正式 Run 需 AutoDL。未启动训练。
- 2026-12-08：NMT G1 通过。从 Zenodo 10909103 仅取 `Labels.csv`（SHA-256 `41e1364f…4f036`），与本地 2417 个 BIDS sidecar 的 `OriginalFilename` 一一匹配 2417/2417（重复 0、未匹配 0）；2002 normal / 415 abnormal，每个 subject 一条 recording。最小预处理试点 Run `20261208-nmt-g1-pilot-rev1-fold0`（store `pilot-v3`）：3 条 train recording、1,030 窗口，A2 保留 100%，标签/被试隔离/窗口产物校验全部通过。BP-002 v1.3 已将其纳入六任务；覆盖核验、全量预处理（877,202 窗口，A2 100%）完成，正式训练完成采样种子 42（`20261208-nmt-formal-b1`），43/44 待补。种子 42 的 A3 0.6245 vs A0 0.6453，Δ −0.0208，95% CI [−0.0507, 0.0091]（跨零），不构成正向证据。 [G1 证据](03_Methods_Experiments/EXP-035_evidence/nmt_g1_summary.md) · [试点校验](03_Methods_Experiments/EXP-035_evidence/nmt_pilot_verify.json)
- 2026-12-08：完成 RQ-005/EXP-035 五个数据集的 A0–A3+B1 试点与 A2 修订。CHB 取消 p99.99 硬剔除、排除 `chb12_27/28/29`（13 次发作）；HMC 的 `median ± 8×MAD` 改为质量标记；CUCOVID 主分析改为无光刺激闭眼静息段，并按“recuperacion 为恢复期起点”重算覆盖。补充 HMC train/val 的被试×分期覆盖与 SN032 纳入/排除敏感性（val macro-F1 0.6216 vs 0.6220），以及 CUCOVID `LLAMANDO` 排除敏感性（test 主模型与过滤模型 subject-level 指标一致）。试点报告见 [EXP-035 试点报告](03_Methods_Experiments/EXP-035_pilot_report.md)。BP-002 v1.1 已冻结。全量覆盖核验 HMC/CUCOVID/BCI 通过；CHB v1.1 通道级规则下仅 chb09（62/139，44.6%）未达 50%。BP-002 v1.2 将 CHB Primary Cohort 定为 22 人、chb09 归档 Exploratory；CUCOVID/BCI 2a/2b/HMC 已完成正式训练，A3−A0 差值分别为 +0.148、+0.031、+0.016、+0.025，配对 bootstrap 95% CI 均跨零；CHB Primary 22 人 5×5 CV 的 A3−A0 为 −0.0432（95% CI [−0.0643, −0.0203]），A3 显著更低。六任务当前均无 A3 正向证据。
- 2026-12-05：RQ-001 的公司服务器批次于 22:32 按用户要求停止。停止后的快照已回传并核验，LSTM 170/640 折可复用，Mamba 0/960 折。源码、数据校验值、固定划分与补跑范围已登记。 [EXP-001 恢复记录](03_Methods_Experiments/EXP-001_deap_baselines.md#2026-12-05-公司服务器恢复记录)

- 2026-12-04 完成本机 [EXP-033](03_Methods_Experiments/M-007_conditional_eeg/EXP-033.md) 和 [EXP-034](03_Methods_Experiments/M-006_eegmamba/EXP-034.md)。基线校正的两个配对区间均跨零。EEGMamba 从 90 步延长到 270 步，四人验证 Macro-F1 平均仅增加 0.0031，四人的验证 log loss 均上升。
- 2026-12-04 完成 ClaudeEEG 首轮审计。200 个正式 Run 的划分可重建，EXP-005 的 20 个双重留出矩形恰好覆盖全部 1,280 个测试格各一次。DEAP 波形的 1 秒周期分量占比在 `libeer` 相位校正下高于 `dc_mean`，候选改动进入配对验证设计。 [研究发现](04_Research_Findings.md#key-findings) · [审计 Run](../runs/claude-eeg-audit/20261204-150013_claude-eeg-first-audit_5ec80e22/metrics.json)
- 2026-12-03：继续 RQ-004 的缺失、评分链接、条件置信集合和独立研究功效分析。五小时批次校准及独立验收已完成。DREAMER 的本地评估入口已用人工 MATLAB 数据验证；FACED 和 DENS 只有公开结构预检。详见 [本轮研究循环](03_Methods_Experiments/M-009_masked_margin/Research_Loop_2026-12-03.md)。
- 2026-12-03：RQ-003 正式配对包完成。跨被试 Valence +0.0230 的 95% 区间跨零，被试内两个任务差值为负。跨被试 Valence 原始 Brier 差值经额外双轴校准后明显收窄。 [配对复算](03_Methods_Experiments/EXP-014_eegmamba_paired.md) · [概率校准](03_Methods_Experiments/EXP-015_eegmamba_probability.md)

- 2026-12-02：推进 RQ-004 的整表固定边际概率、已知站点压力测试、精确训练对照、条件功效和全局重拟合。冻结了 DREAMER 验证用的 DEAP 14 导 probe。计划、仿真边界与结果见 [研究循环](03_Methods_Experiments/M-008_fixed_margin/Research_Loop.md)。DREAMER 未取得授权文件。

- 2026-12-02：转入实证研究，暂停稿件更新。新增被试×视频双重留出的条件交互解码。预定 DE 配置在两项任务上未建立相对 0.5 的增益；加入站点留出、等训练量视频重合和行为阳性对照。详见 [EXP-005](03_Methods_Experiments/M-007_conditional_eeg/EXP-005.md)。

- 2026-12-02：完成 RQ-002 的固定预测评分复算与 FAT 固定训练轨迹选模对照，并将证据整合为 ICML 2027 评估方向匿名稿。论文结论限于 DEAP 与现有 Run。详见 [匿名稿与复现材料](../paper/README.md)。

- 2026-12-02：EXP-003 的 BP-001 v2.1 新模型补齐 5 种子与 Arousal（18 个新增 Run，已回传校验）：EEG Conformer Valence 0.4963 ± 0.0109、Arousal 0.4677 ± 0.0236；FAT + DE-LDS Valence 0.5390 ± 0.0355、Arousal 0.5165 ± 0.0236。FAT 接近 DGCNN + DE-LDS 的 0.5438 / 0.5179，Conformer 两项更低；仍未接近文献 90%。FAT 全量复现：repo6_4 32 被试 200 epoch 窗口 0.7716 ± 0.1716、试次 F1 0.7573 ± 0.2385；Mixup/增强 0.7697 / 0.7469（无提升）；paper10fold s01 200 epoch 0.6970 / 0.6562；pooled 32 被试 × 10 折 × 200 epoch 在 2/10 折后停止（fold 0: 0.6958 / 0.7157，fold 1: 0.6192 / 0.6275）。仍与 90.10% 有明显差距，pooled 为部分结果。[EXP-003](03_Methods_Experiments/EXP-003_deap_gap_analysis.md)
- 2026-12-02：BP-001 v2.2 接入预训练 EEGMamba。发布 Mamba2 backbone 的纯 PyTorch 移植（不依赖 mamba_ssm），117 个 checkpoint 张量严格载入，chunked SSD 与逐时刻递推最大误差 ≤ 6e-8；参数量 3,277,645。正式基线 20/20 Run 已完成并回传校验（RTX 4090、FP32、2 并行）：被试内 Valence 0.4186 ± 0.0345、Arousal 0.3955 ± 0.0157；跨被试 Valence 0.4923 ± 0.0166、Arousal 0.4052 ± 0.0303（被试平均试次 Macro-F1）。被试内明显欠拟合（每被试约 90 step），低于已有最强 0.5438/0.5179；跨被试 Valence 高于已有 0.4693、Arousal 低于 0.4589，配对 CI 待做。TF32 pilot 仅快约 5.8%，正式 Run 保持 FP32。[M-006](03_Methods_Experiments/M-006_eegmamba/Method.md) · [EXP-004](03_Methods_Experiments/EXP-004_eegmamba_baseline.md)
- 2026-12-01：EXP-003 启动。FAT 已移植并核对：参数量 114,812 与发布模型一致，state dict 逐键载入后 logits 差 0.0，Kalman RTS 平滑与 `pykalman` 数值一致。发布代码的逐被试 6/4 口径在 8 名被试、Valence 上取得窗口准确率 0.7383 ± 0.1420；每人 10 折的 s01 在 60 epoch 下为 0.6932，十折范围 0.500–0.877，最佳 epoch 为 3–31；全被试合并 8 被试 2 折 40 epoch 为 0.6367 ± 0.0517。三组均未接近 90.10%。BP-001 v2.1 下 EEG Conformer（seed 42、Valence）的 32 人被试 Macro-F1 为 0.5069 ± 0.1650，FAT + DE-LDS 为 0.4774 ± 0.1910，均与现有基线同量级或更低。把 8 被试的 6/4 口径从“合并标准化 + 测试集选模”改为“仅训练集标准化 + 末轮”后，窗口准确率由 0.7383 降至 0.4936、试次 F1 由 0.7417 降至 0.3667；改为“验证集选模”后为窗口 0.5000、试次 F1 0.4542（验证集仅 2 trial）。全量 pooled/32 被试 6/4 仍未完成。[EXP-003](03_Methods_Experiments/EXP-003_deap_gap_analysis.md)
- 2026-12-01：EXP-002 从 MATLAB 源数据复核 180 个正式 Run，复现 LibEER 官方 SVM 的四组论文均值。被试内浅层基线与 LSTM、DGCNN 的配对结论不同；跨被试已量化汇总口径和预测偏置的影响。[根因诊断与实验记录](03_Methods_Experiments/EXP-002_deap_diagnosis.md)

- 2026-11-28：BP-001 v2.0 的 180 个 CUDA 正式 Baseline Run 已完成，全部结果和日志已同步并校验。归档包含五种子指标、逐 epoch Loss、checkpoint 和混淆矩阵。 [正式结果与逐 Run 记录](03_Methods_Experiments/EXP-001_v2_results/README.md)
- 2026-11-27：BP-001 v2.0 接入 LibEER 风格 DEAP 被试内与跨被试划分、Raw EEG 与 DE/PSD Baseline。详见 [EXP-001](03_Methods_Experiments/EXP-001_deap_baselines.md)。
- 2026-11-27：Python 3.10 + torch 2.13.0 环境就绪；DEAP 32 被试数据核验完成，并缓存为 float32（`data/processed/deap/`）。
- 协议 BP-001 v1.1 已确定；LSTM/Mamba 已实现并通过 smoke；TensorBoard 日志已启用。
- 2026-11-27：LSTM seed 42 的 **valence 与 arousal 均已完成**（各 32 被试 × 5 折）。valence：Macro-F1 0.537 ± 0.098、AUC 0.562 ± 0.108，Macro-F1 显著高于多数类基线但 Accuracy 与基线无差异；arousal：Macro-F1 0.479 ± 0.081、AUC 0.518 ± 0.116，未显著高于随机，Accuracy 低于多数类基线。两者均严重过拟合。seed 43/44 与 Mamba 未运行。

## TODO

- 按 EXP-001 恢复清单补齐 LSTM seed 43/44 与 Mamba seed 42–44，形成完整的配对统计。
- 评估过拟合的缓解方案（验证集早停/正则），以新协议版本记录，不用测试集调参。
- Mamba 部分已录入 [Related Work](02_Related_Work.md)（RW-008–RW-038，2026-12-08 核验）；EEG 情绪识别的旧条目仍待补。
- 明确外周生理信号的多模态扩展协议，并决定是否需要经典特征基线。
- EXP-003 的全被试合并运行仅完成 2/10 折，去泄漏协议阶梯仍待扩展到完整样本。
- EXP-004 的共同种子配对复算见 [EXP-014](03_Methods_Experiments/EXP-014_eegmamba_paired.md)。更充分的微调配方仍待独立实验检验。
- 核实 FAT 论文的 DEAP 10 折与“全被试数据”表述，必要时联系作者或寻找未发布的预处理脚本；在此之前不把 90.10% 当作可复现基准。

## Milestones

| 里程碑 | 验收产物 | 计划日期 | 状态 |
| --- | --- | --- | --- |
| 协议确定 | BP-001 v1.1，数据划分与指标可复现 | 2026-11-27 | 完成 |
| 环境与数据 | 依赖锁定、数据缓存、校验值 | 2026-11-27 | 完成 |
| BP-001 v2.0 基线复现 | EXP-001 的 180 个正式 Run 记录与汇总指标 | 2026-11-28 | 完成 |
| 方法验证 | 多种子统计与外周模态扩展 | 待定 | 待开始 |

## 文档索引

[Datasets](07_Datasets.md) · [Results Matrix](08_Results_Matrix.md) · [Benchmark](01_Benchmark_Protocol.md) · [Related Work](02_Related_Work.md) · [Methods & Experiments](03_Methods_Experiments/) · [Findings](04_Research_Findings.md)
