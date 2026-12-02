# EXP-004：EEGMamba 预训练基线在 DEAP 上的评估

状态：计划（实现与 Smoke 已完成，正式运行未开始）。关联 RQ：RQ-003；关联方法：[M-006](M-006_eegmamba/Method.md)。

## 目的与判定标准

- 目的：在 BP-001 v2.2 的固定划分、任务与种子上评估预训练 EEGMamba，并与 BP-001 v2.0/v2.1 的从零训练基线比较。
- 假设：H-003。若 EEGMamba 的 5 种子试次级 Macro-F1 相对已有最强基线（按任务与协议分别确定）的配对差值 95% bootstrap CI 不跨 0 且均值 > 0，则支持 H-003；若 CI 跨 0 或均值 ≤ 0，则不构成预训练收益的证据。
- 对照：同划分、同任务、同种子的 EEG Conformer（Raw，1 s 窗口）、LSTM（Raw）与 DGCNN + DE-LDS。输入粒度不同（EEGMamba 为整试次），比较只能解释为“整套方案”的差异。

## 协议与配置

- 协议：[BP-001 v2.2](../../01_Benchmark_Protocol.md)。
- 与协议的偏离及原因：
  1. EEGMamba 输入为整试次 60 s `(B,32,7680)`，而非其他 Raw 基线的 1 s 窗口。发布前端固定接收 200 点（200 Hz）patch，单个 1 s/128 点窗口无法构成有意义的 patch 序列。
  2. 模型内部线性插值 128→200 Hz，以匹配发布权重；这是模型内适配，不改变其他基线的预处理。
  3. 训练配方取发布微调脚本的 lr 1e-4、weight decay 5e-2、batch 8（发布为 32，受本机显存约束）；未启用发布脚本的 1:5 分模块学习率、CosineAnnealingLR、label smoothing 0.1 与 50 epoch，30 epoch 上限来自 BP。
- 实验配置：`configs/deap.yaml` 的 `experiments.eegmamba`，SHA-256 `b5a9671a…cf055783`（Smoke Run 记录值；正式运行以 Run 内实际配置为准）。
- 种子：正式运行使用 42–46；Smoke 使用 42。

## 可追溯信息

- Smoke Run：`runs/eegmamba-smoke/20261202-124635_eegmamba_subject-dependent_valence_s42_baseline_smoke_12031823`。Git commit `3cb7cd2`，dirty=true；源码快照在 Run 的 `source.tar.gz`。
- 审计记录：`runs/eegmamba-smoke/20261202-124411_..._39030a29/` 是修正前 Smoke。该 Run 的 RMSNorm gate 顺序与 mamba_ssm 不一致（在 RMSNorm 之后乘 `silu(z)`，正确顺序是在之前），已保留但不作为当前实现记录；修正后重跑生成上述 Run。
- 数据：DEAP 预处理缓存，Run 的 `data.json` 记录四个缓存文件的 SHA-256；划分哈希 `b7348d75…e36d57`。
- 环境：Python 3.10.20、torch 2.13.0、macOS 26.7.1 arm64、MPS。
- 权重：Hugging Face `weighting666/EEGMamba`，SHA-256 `b452bb29…916f4fe`。

## 结果

正式结果尚未产生。Smoke 只用于验证数据、权重、训练与指标链路，不构成研究结论：

| 项目 | 数值 |
| --- | --- |
| 配置 | s01、Valence、Subject-dependent、seed 42、2 epoch |
| 参数量 | 3,277,645 |
| 选中 epoch | 2（验证 trial Macro-F1 0.3333） |
| 测试 trial | 8 |
| 测试 trial Macro-F1 | 0.2727 |
| 总耗时 | 11.7 s |

原始产物见上述 Smoke Run 的 `config.json`、`selection.json`、`test_metrics.json`、`trial_predictions.csv` 与 `figures/`。8 个测试 trial、2 个 epoch 的数值没有统计意义。跨被试路径另以 2/1/1 名被试、Arousal、2 epoch 的 `20261202-124748_eegmamba_subject-independent_arousal_s42_baseline_smoke_1d36aeff` 验证，同样只用于链路核验。

## 分析

待正式运行后填写。需注意：
- 整试次输入与 1 s 窗口输入的差异同时包含时间尺度、序列长度和预训练权重三类因素。
- 微调在每名被试仅约 24 个训练 trial 上进行，预训练收益可能被小样本微调淹没；`frozen` 候选（仅训练分类头）可作为对照，但不是当前主比较。
- 计算成本：MPS 上 batch 8 约 1.5 s/step。按被试内 32 人 × 2 任务 × 5 种子、每人约 90 个训练 step（3 step/epoch × 30 epoch）粗估约 16 h；跨被试 10 个模型各约 2400 step，另需约 10 h。该估算未计入验证、推理与写盘，正式运行前需实测。

## 结论与后续行动

- 待运行。
- 正式运行前先做一次完整 1 被试 × 1 任务 × 1 种子的非 Smoke 试跑，核对训练曲线、checkpoint 与测试指标。
- 正式运行后按 protocol × task 汇总，并与 EXP-001 的对应 Run 做共同种子配对比较。
