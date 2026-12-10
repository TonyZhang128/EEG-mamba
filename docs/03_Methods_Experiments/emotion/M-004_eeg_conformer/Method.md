# M-004：EEG Conformer（Braindecode 实现）

状态：已停止（RQ-002 于 2026-12-09 停止）；实现保留。关联问题：RQ-002。协议：[DEAP 基准协议 v2.1（BP-001）](../../../01_benchmark/03_1_emotion.md)。

## 算法动机

EEG Conformer 用卷积前端保留局部时域与空间滤波的归纳偏置，再用轻量 Transformer 编码器建模跨 token 的长程依赖。本项目把它作为 Raw EEG 的 Transformer 代表，检验“更换更强的序列架构”能否缩小本地 DEAP 结果与文献高分之间的差距。该模型是已有方法，不是本项目提出的创新。

## 数学原理

1. 时域卷积：对单通道序列做 `Conv2d(1, F1, (1, K))`，学习多个时域滤波器。
2. 空间卷积：`Conv2d(F1, D*F1, (C, 1))` 在电极维融合，得到深度可分离的时空特征。
3. 批归一化、ELU、平均池化把时间维压缩为 token 序列。
4. Transformer 编码器由多头自注意力、前馈网络、残差和 LayerNorm 组成；注意力为
   `softmax(QKᵀ/√d)V`。
5. 分类头沿 token 与特征维展平后线性映射到两类 logits。

## 模型架构

- 输入：`(B, 32, 128)`，即 DEAP 32 导、1 s、128 Hz。
- 时域卷积 `n_filters_time=40`，kernel 25；空间卷积深度 2；`pool_time_length=25`、`pool_time_stride=5`，得到约 16 个 token。
- Transformer：`att_depth=6`、`att_heads=10`、`att_drop_prob=0.5`；dropout 0.5。
- 输出：`(B, 2)` logits。参数量约 344,706。
- 采用 Braindecode 1.2.0 的 `EEGConformer`，通过 `EEGModuleMixin` 接收 `n_chans`、`n_outputs`、`n_times`、`sfreq`。

## 实现细节

- 代码入口：`src/tasks/emotion/models/deap_baselines.py` 的 `RAW_MODELS["eegconformer"]`。
- 配置：`configs/emotion/deap.yaml` 的 `experiments.eegconformer`；`regularized` 候选降低通道数、深度与学习率。
- 依赖：Braindecode 1.2.0（已锁定），无新增依赖。
- 设备：训练与评估沿用 DEAP 基准协议的 `training.device`，本机为 MPS。
- 1 s 窗口与原始论文的 2–4 s 窗口不同，池化参数按 128 点重新设定；因此这里评估的是适配后的架构，不是原作者报告的窗口设置。

## 创新点与局限

- 工程适配：把标准 EEG Conformer 接入 DEAP 1 s 窗口、分组划分、验证集选模和试次级指标。
- 局限：Transformer 在少样本被试内设置中容易过拟合；1 s token 数较少；该模型不解决窗口级/试次级口径差异。
- 不能把本模型在 DEAP 基准协议下的结果与该论文在其他窗口长度、划分或指标下的数值直接比较。

## 实验索引

| EXP | 目的 | 记录 |
| --- | --- | --- |
| EXP-003 | 在 DEAP 基准协议 v2.1 被试内协议下评估，并与已有 Raw 模型及 FAT 对照 | [EXP-003](../EXP-003_deap_gap_analysis.md) |
