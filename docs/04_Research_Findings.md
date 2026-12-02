# Research Findings

每条记录注明证据性质，并关联实验协议与原始 Run。

## Key Findings

| 发现 ID | 关联 RQ | 结论与证据性质 | 支持 EXP/结果链接 | 适用边界与不确定性 |
| --- | --- | --- | --- | --- |
| F-001 | RQ-001 | LSTM 在 DEAP valence 的被试内 5 折（seed 42）取得 Macro-F1 0.537 ± 0.098、ROC-AUC 0.562 ± 0.108；Macro-F1 显著高于逐折多数类基线（+0.172，p=4.7e-9），但 Accuracy 0.583 与基线 0.580 无差异（p=0.81）。证据性质：单 seed 实验观察，初步。 | EXP-001；run `20261127-162736_lstm_valence_s42_formal` | 仅 LSTM、valence、seed 42、被试内协议；train/test loss 0.041/2.519 显示严重过拟合；不能外推到跨被试或 Mamba |
| F-002 | RQ-001 | LSTM 在 DEAP arousal 的被试内 5 折（seed 42）取得 Macro-F1 0.479 ± 0.081、ROC-AUC 0.518 ± 0.116；Macro-F1 相对 0.5 不显著（p=0.139），AUC 不显著（p=0.399）；Accuracy 0.573 显著低于逐折多数类基线 0.642（p=0.0009）。Macro-F1 比 valence 低 0.058（配对 p=0.008）。证据性质：单 seed 实验观察，初步。 | EXP-001；run `20261127-165549_lstm_arousal_s42_formal` | 仅 LSTM、arousal、seed 42、被试内协议；train/test loss 0.047/2.570 严重过拟合；不能外推到 Mamba |
| F-003 | EXP-001 基线 | BP-001 v2.0 中，DGCNN + DE-LDS 在两个被试内任务的平均试次级 Macro-F1 最高。跨被试 Valence 与 Arousal 的最高均值分别来自 CDCN + DE-LDS 与 DGCNN + PSD-LDS。证据为五种子正式实验的描述性观察。 | [四组正式结果与对应 Run](03_Methods_Experiments/EXP-001_v2_results/README.md#四组结果与-run-索引) | DEAP、固定配置 Baseline、seed 42–46。跨架构与输入的比较同时改变模型和表示。 |
| F-004 | RQ-001 / EXP-002 | MATLAB 源波形和评分通过逐点核对，180 个 Run 的历史预测可重算；固定 LibEER 的 SVM 在两种划分、两项任务的论文均值均通过容差。 | [数据审计与 parity](03_Methods_Experiments/EXP-002_deap_diagnosis.md) | 独立评分表及原生 .dat 缺失。跨被试括号内的离散度未复现。 |
| F-005 | RQ-001 / EXP-002 | 被试内 DE + LR 在 Valence 和 Arousal 显著超过 LSTM。与各组历史最优的比较未建立新的优势。跨被试同一官方 SVM 预测，按被试先算分与窗口池化得分明显不同。 | [配对统计、CI 与零分布](03_Methods_Experiments/EXP-002_evidence/baselines.md) | 五个固定 split、已见视频集合；测试被试跨种子重复。 |
| F-006 | EXP-002 | 打乱 trial 标签后，同一 trial 的窗口跨折时仍能被 DE-LDS + 1-NN 完全识别；隔离整 trial 后，试次 F1 接近 .5。 | [泄漏阳性对照](../runs/exp-002/20261201-161549_external-controls_53249d73/leakage.csv) | 4 名被试、该特征与分类器。仅将原文明确混窗的论文归为该评估设置。 |
| F-007 | RQ-002 / EXP-003 | FAT 发布代码口径（每类 3/2 trial、训练+测试合并标准化、测试集选最佳 epoch、200 epoch）在 8 名被试的 Valence 上取得窗口准确率 0.7383 ± 0.1420、试次 Macro-F1 0.7417 ± 0.1892，未达到论文报告的 90.10%。 | [Run](../../../runs/exp-003/20261201-174631_fat-repro_repo6_4_valence_norm-combined_sel-test_s42_pilot_bf009f8c/) | 8/32 被试、Valence、单 seed；未启用 Mixup/频带增强（发布代码 `train_dependent` 也不使用 Mixup）。不能据此否定全部 32 被试或 10 折口径。 |
| F-008 | RQ-002 / EXP-003 | 每人 10 折、60 epoch、合并标准化、测试集选模的 s01 Valence 窗口准确率为 0.6932；10 折范围 0.500–0.877，最佳 epoch 为 3–31；每折 4 个测试 trial。测试集选模在少样本上极不稳定。 | [Run](../../../runs/exp-003/20261201-175332_fat-repro_paper10fold_valence_norm-combined_sel-test_s42_pilot10_1c739a5f/) | 仅 s01、60 epoch、单 seed；不能外推到 32 人。200 epoch 的测试集最大值另见 EXP-003。 |
| F-009 | RQ-002 / EXP-003 | 全被试合并的 8 被试、2 折、40 epoch Valence 试点：窗口准确率 0.6367 ± 0.0517，试次 Macro-F1 按折等权 0.6667、按被试等权 0.6259；训练量约为逐被试 6/4 口径的 48 倍，仍未接近 90.10%。 | [Run](../../../runs/exp-003/20261201-181305_fat-repro_pooled10fold_valence_norm-subject_combined_sel-test_s42_pooled8_b584aaae/) | 8/32 被试、2/10 折、40/200 epoch、单 seed；只能作为下界，不能否定 32 被试/200 epoch 的全量 pooled 结果。 |
| F-010 | RQ-002 / EXP-003 | EEG Conformer 在 BP-001 v2.1 被试内 Valence、seed 42 上取得 32 人试次级 Macro-F1 0.5069 ± 0.1650、Accuracy 0.5859、ROC-AUC 0.5665；池化 F1 0.5695。与 LSTM 0.537、DGCNN + DE-LDS 0.5438、DE + LR 0.5546 同量级，没有缩小到文献 90% 的差距。 | [Run](../../../runs/exp-003-bp/20261201-183205_eegconformer_subject-dependent_valence_s42_baseline_formal_c17922fc/) | 单 seed、Valence、被试内；5 种子与 Arousal 未运行。不能据此判断 EEG Conformer 在所有任务上的表现。 |
| F-011 | RQ-002 / EXP-003 | FAT 在 BP-001 v2.1 被试内 Valence、seed 42 的 1 s LibEER DE-LDS 特征上取得 32 人试次级 Macro-F1 0.4774 ± 0.1910、Accuracy 0.5156、ROC-AUC 0.5355；池化 F1 0.5069。低于 EEG Conformer 0.5069 与已有 DE + LR 0.5546，没有架构层面的提升。 | [Run](../../../runs/exp-003-bp/20261201-184609_fat_de_lds_subject-dependent_valence_s42_baseline_formal_84829be5/) | 单 seed、Valence、被试内；FAT 使用 BP 的 1 s LibEER DE-LDS，不是其原生 2 s 特征。不能外推到 Arousal 或 5 种子。 |
| F-012 | RQ-002 / EXP-003 | 同一 8 被试 6/4 划分，从“合并标准化 + 测试集选模”改为“仅训练集标准化 + 末轮”后，窗口准确率由 0.7383 降至 0.4936，试次 Macro-F1 由 0.7417 降至 0.3667；“仅训练集 + 验证集选模”为窗口 0.5000、试次 F1 0.4542。 | [末轮 Run](../../../runs/exp-003/20261201-185653_fat-repro_repo6_4_valence_norm-train_sel-last_s42_fair-last8_6bca3103/) · [验证集 Run](../../../runs/exp-003/20261201-190204_fat-repro_repo6_4_valence_norm-train_sel-val_s42_fair-val8_c74a38fb/) | 8/32 被试、单 seed、Valence；验证集只有 2 个 trial，选模方差大。BP-001 的 8 个验证 trial 更可靠。 |

## Negative Results

| 关联 EXP | 负结果 | 可能原因 | 后续验证 |
| --- | --- | --- | --- |
| EXP-002 | 跨被试 DE + LR 未胜过历史参照，严格 CPU/CUDA 概率容差在部分 checkpoint 上失败。 | 同样本的类别、逐窗口概率差与 calibration 已留档。 | 未见被试与推理后端仍需分别验证。 [重放证据](03_Methods_Experiments/EXP-002_deap_diagnosis.md#过拟合塌缩与校准) |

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
| 2026-12-02 | EEGMamba 使用整试次 60 s 输入，并在模型内 128→200 Hz 线性重采样 | 发布前端固定接收 200 点（200 Hz）patch；单个 1 s/128 点窗口无法构成有意义的 patch 序列 | 输入粒度和时间尺度与其他 Raw 基线不同，不能把指标差异单独归因于预训练权重 | 正式结果按 EXP-004 单独报告，并与同任务基线配对比较 |
| 2026-12-02 | EEGMamba 的 Mamba2 使用纯 PyTorch chunked SSD，不依赖 mamba_ssm | 本机无 CUDA/triton；SSD 与逐时刻递推最大误差 ≤ 6e-8，且 chunk 长度不改变输出 | 比官方 CUDA kernel 慢，不能评价最优训练效率 | 保留单元测试，正式运行记录设备与耗时 |

## Potential Contributions

待提出并验证；不要把代码结构或合成数据上的成功运行当作科研创新。

## Supporting Evidence

只维护指向实验记录与结果的索引，不重复维护指标数值。

- EXP-001 v2.0。180 个正式 Run 的划分、逐 epoch Loss、checkpoint、混淆矩阵、逐被试指标和原始产物见 [正式结果归档](03_Methods_Experiments/EXP-001_v2_results/README.md)。
- EXP-001：`runs/20261127-162736_lstm_valence_s42_formal/{summary.json,metrics.jsonl,history.jsonl,tensorboards/}`（LSTM，valence，seed 42）。
- EXP-001：`runs/20261127-165549_lstm_arousal_s42_formal/{summary.json,metrics.jsonl,history.jsonl,tensorboards/}`（LSTM，arousal，seed 42）。
- 实验设计与偏差记录见 [EXP-001](03_Methods_Experiments/EXP-001_deap_baselines.md)。

## Paper Outline

待形成真实证据后整理问题、相关工作、方法、实验与局限。
