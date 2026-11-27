# EEG-mamba：Research Overview

## Research Goals

在 DEAP 预处理数据（32 被试、32 导 EEG、128 Hz）上建立可复现的情绪二分类基线，并在相同数据划分与训练预算下比较 LSTM 与 Mamba 的性能差异。当前阶段仅使用 EEG 通道；外周生理信号的多模态融合留待后续协议版本。

**成功标准**：完成 32 被试 × 5 折 × valence/arousal 两个任务 × LSTM/Mamba 两个模型的完整运行，产出每折、每被试与跨被试汇总指标，并保留可追溯的 Run 记录。本阶段不以“优于文献数值”作为成功标准。

## Research Questions

| ID | 问题 | 优先级 | 状态 |
| --- | --- | --- | --- |
| RQ-001 | 在 DEAP 的被试内 5 折交叉验证下，Mamba 与 LSTM 在 valence/arousal 二分类上的性能差异如何？ | 高 | 进行中 |

## Hypotheses

| ID | 关联 RQ | 可证伪假设 | 验证/反驳标准 | 关联 M/EXP |
| --- | --- | --- | --- | --- |
| H-001 | RQ-001 | 在相同前端、分类头、优化器与训练轮数下，Mamba 的 macro-F1 不低于 LSTM | 32 个被试配对差值（Mamba − LSTM）的均值 > 0 且 95% bootstrap CI 不跨 0；若均值 < 0 且 CI 不跨 0 则反驳 | M-001、M-002、EXP-001 |

## Current Progress

- 2026-11-27：Python 3.10 + torch 2.13.0 环境就绪；DEAP 32 被试数据核验完成，并缓存为 float32（`data/processed/deap/`）。
- 协议 BP-001 v1.1 已确定；LSTM/Mamba 已实现并通过 smoke；TensorBoard 日志已启用。
- 2026-11-27：LSTM 正式实验 seed 42 的 **valence 已完成**（32 被试 × 5 折；Macro-F1 0.537 ± 0.098，AUC 0.562 ± 0.108；显著高于多数类基线 Macro-F1，但 Accuracy 与基线无差异，且严重过拟合）。arousal 运行中；seed 43/44 与 Mamba 未运行。

## TODO

- 完成 arousal、seed 43/44，并运行 Mamba，形成完整的配对统计。
- 评估过拟合的缓解方案（验证集早停/正则），以新协议版本记录，不用测试集调参。
- 补充 Related Work（Mamba、EEG 情绪识别），核实后录入真实文献。
- 明确外周生理信号的多模态扩展协议，并决定是否需要经典特征基线。

## Milestones

| 里程碑 | 验收产物 | 计划日期 | 状态 |
| --- | --- | --- | --- |
| 协议确定 | BP-001 v1.1，数据划分与指标可复现 | 2026-11-27 | 完成 |
| 环境与数据 | 依赖锁定、数据缓存、校验值 | 2026-11-27 | 完成 |
| 基线复现 | EXP-001 完整 Run 记录与汇总指标 | 待定 | 进行中 |
| 方法验证 | 多种子统计与外周模态扩展 | 待定 | 待开始 |

## 文档索引

[Benchmark](01_Benchmark_Protocol.md) · [Related Work](02_Related_Work.md) · [Methods & Experiments](03_Methods_Experiments/) · [Findings](04_Research_Findings.md)
