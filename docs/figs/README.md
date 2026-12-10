# 实验结果图表

从实验正文查看图表、指标口径和 Run 来源。展示用 PNG 按实验编号放在本目录，Markdown 使用相对路径嵌图，协作者可在 GitHub 上直接查看。`runs/` 中的原始日志、预测、配置和指标链接供持有对应 Run 归档的协作者核查。

| 实验 | 展示图表 |
| --- | --- |
| [EXP-001 · DEAP 基线](../03_Methods_Experiments/emotion/EXP-001_v2_results/README.md) | 四组正式结果，逐 Run 的 Loss、试次混淆矩阵和被试指标。另有 [Smoke 与 LSTM 试跑](../03_Methods_Experiments/emotion/EXP-001_deap_baselines.md)。 |
| [EXP-002 · DEAP 评分口径审计](../03_Methods_Experiments/emotion/EXP-002_deap_diagnosis.md#固定预测的评分口径复算) | 固定预测后的模型排序反转数。 |
| [EXP-003 · EEG Conformer 与 FAT](../03_Methods_Experiments/emotion/EXP-003_deap_gap_analysis.md#训练与验证-loss) | 两种模型、两项被试内任务的五种子 Loss 和试次混淆矩阵。 |
| [EXP-004 · EEGMamba 正式基线](../03_Methods_Experiments/emotion/EXP-004_eegmamba_baseline.md#训练与验证-loss) | 四组协议与任务的五种子 Loss 和试次混淆矩阵。 |
| [EXP-014 · EEGMamba 配对复算](../03_Methods_Experiments/emotion/EXP-014_eegmamba_paired.md#结果) | Macro-F1 配对差值与区间。 |
| [EXP-015 · 双轴留出校准](../03_Methods_Experiments/emotion/EXP-015_eegmamba_probability.md#结果) | 校准前后的 Brier 分数配对差值与区间。 |
| [EXP-032 · 位置漂移仿真](../03_Methods_Experiments/emotion/M-009_masked_margin/EXP-032_playback_position_drift_audit.md#结果) | 零效应的仿真拒绝率。 |
