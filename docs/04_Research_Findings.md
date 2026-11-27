# Research Findings

当前没有已验证的科学发现。每条发现应注明证据性质：理论推导、实验观察、假设或推测。

## Key Findings

| 发现 ID | 关联 RQ | 结论与证据性质 | 支持 EXP/结果链接 | 适用边界与不确定性 |
| --- | --- | --- | --- | --- |
| F-001 | RQ-001 | LSTM 在 DEAP valence 的被试内 5 折（seed 42）取得 Macro-F1 0.537 ± 0.098、ROC-AUC 0.562 ± 0.108；Macro-F1 显著高于逐折多数类基线（+0.172，p=4.7e-9），但 Accuracy 0.583 与基线 0.580 无差异（p=0.81）。证据性质：单 seed 实验观察，初步。 | EXP-001；run `20261127-162736_lstm_valence_s42_formal` | 仅 LSTM、valence、seed 42、被试内协议；train/test loss 0.041/2.519 显示严重过拟合；不能外推到跨被试或 Mamba |

## Negative Results

| 关联 EXP | 负结果 | 可能原因 | 后续验证 |
| --- | --- | --- | --- |

## Research Decisions

| 日期 | 决策 | 证据 | 权衡 | 后续行动 |
| --- | --- | --- | --- | --- |
| 2026-11-27 | 任务为 valence 与 arousal 两个独立二分类，阈值 ≥5 | 用户确认；DEAP 常用协议 | 运行量为单任务的 2 倍 | EXP-001 分别报告 |
| 2026-11-27 | 仅使用 32 导 EEG，不使用 8 导外周生理 | 用户确认；先建立 EEG 基线 | 暂不回答多模态融合问题 | 后续协议版本扩展 |
| 2026-11-27 | 被试内分层 5 折交叉验证 | 用户确认；DEAP 常见基线协议 | 泛化结论弱于 LOSO | 后续补 LOSO |
| 2026-11-27 | Mamba 使用纯 PyTorch log-space 分块扫描，不依赖 mamba-ssm | 本机无 CUDA/triton；实现与逐时刻递推误差 ~2.4e-7，实测较 tree scan 快约 3.2× | 比官方 CUDA kernel 慢，不能评价 Mamba 最优效率 | 保持单元测试，监控训练中的数值健康 |
| 2026-11-27 | 前端 stride 8 / kernel 16，训练 100 epochs | 实测单 worker 成本；协议 BP-001 v1.1 | 等效 16 Hz，损失部分高频信息 | 若性能异常再评估 stride/epochs |
| 2026-11-27 | LSTM batch_size=8 | 实测 MPS epoch 时间 bs8/16/32 = 164/92/60 ms，CPU 单线程 = 503/368/273 ms；每折仅 32 个训练试次，bs8 保留 4 次更新/epoch | 更大 batch 更快，但更新次数降为 2 次或 1 次 | 正式 LSTM 使用 8 个 CPU worker 并行 |
| 2026-11-27 | 每个 fold 写 TensorBoard：train_loss 逐 epoch，test 指标在最终 epoch | 用户要求；smoke 已验证事件文件可读 | 额外磁盘 I/O 很小 | 用 `scripts/tensorboard.sh` 查看 |

## Potential Contributions

待提出并验证；不要把代码结构或合成数据上的成功运行当作科研创新。

## Supporting Evidence

只维护指向实验记录与结果的索引，不重复维护指标数值。

- EXP-001：`runs/20261127-162736_lstm_valence_s42_formal/{summary.json,metrics.jsonl,history.jsonl,tensorboards/}`（LSTM，valence，seed 42）。
- 实验设计与偏差记录见 [EXP-001](03_Methods_Experiments/EXP-001_deap_baselines.md)。

## Paper Outline

待形成真实证据后整理问题、相关工作、方法、实验与局限。
