# 情绪分类（DEAP）

任务协议：[情绪分类协议](../../01_benchmark/03_1_emotion.md)。数据集与质量见[数据集目录](../../01_benchmark/01_datasets.md)。

## 方法

| 方法 | 记录 |
| --- | --- |
| M-001 LSTM | [M-001_lstm](M-001_lstm/Method.md) |
| M-002 Mamba | [M-002_mamba](M-002_mamba/Method.md) |
| M-003 试次级监督线性 | [M-003_trial_supervised_linear](M-003_trial_supervised_linear/Method.md) |
| M-004 EEG Conformer | [M-004_eeg_conformer](M-004_eeg_conformer/Method.md) |
| M-005 FAT | [M-005_fat](M-005_fat/Method.md) |
| M-006 EEGMamba | [M-006_eegmamba](M-006_eegmamba/Method.md) |
| M-007 Conditional EEG | [M-007_conditional_eeg](M-007_conditional_eeg/Method.md) |
| M-008 Fixed Margin | [M-008_fixed_margin](M-008_fixed_margin/Method.md) |
| M-009 Masked Margin | [M-009_masked_margin](M-009_masked_margin/Method.md) |

## 顶层实验

| EXP | 目的 | 记录 |
| --- | --- | --- |
| EXP-001 | DEAP 基线 | [EXP-001](EXP-001_deap_baselines.md) |
| EXP-002 | DEAP 诊断 | [EXP-002](EXP-002_deap_diagnosis.md) |
| EXP-003 | DEAP 差距分析 | [EXP-003](EXP-003_deap_gap_analysis.md) |
| EXP-004 | EEGMamba 基线 | [EXP-004](EXP-004_eegmamba_baseline.md) |
| EXP-014 | EEGMamba 配对 | [EXP-014](EXP-014_eegmamba_paired.md) |
| EXP-015 | EEGMamba 概率输出 | [EXP-015](EXP-015_eegmamba_probability.md) |

方法目录内的实验见各 `Method.md` 的“实验索引”。
