# Research Findings

每条记录注明证据性质，并关联实验协议与原始 Run。

## 1. Key Findings

> RQ-001～RQ-004 已于 2026-12-09 停止，对应 H-001～H-004 不再维护。下表 F-001～F-024 作为已完成实验与结论保留，不再更新；当前活跃问题只有 RQ-005～RQ-007。

| 发现 ID | 关联 RQ | 结论与证据性质 | 支持 EXP/结果链接 | 适用边界与不确定性 |
| --- | --- | --- | --- | --- |
| F-001 | RQ-001 | LSTM 在 DEAP valence 的被试内 5 折（seed 42）取得 Macro-F1 0.537 ± 0.098、ROC-AUC 0.562 ± 0.108；Macro-F1 显著高于逐折多数类基线（+0.172，p=4.7e-9），但 Accuracy 0.583 与基线 0.580 无差异（p=0.81）。证据性质：单 seed 实验观察，初步。 | EXP-001；run `20261127-162736_lstm_valence_s42_formal` | 仅 LSTM、valence、seed 42、被试内协议；train/test loss 0.041/2.519 显示严重过拟合；不能外推到跨被试或 Mamba |
| F-002 | RQ-001 | LSTM 在 DEAP arousal 的被试内 5 折（seed 42）取得 Macro-F1 0.479 ± 0.081、ROC-AUC 0.518 ± 0.116；Macro-F1 相对 0.5 不显著（p=0.139），AUC 不显著（p=0.399）；Accuracy 0.573 显著低于逐折多数类基线 0.642（p=0.0009）。Macro-F1 比 valence 低 0.058（配对 p=0.008）。证据性质：单 seed 实验观察，初步。 | EXP-001；run `20261127-165549_lstm_arousal_s42_formal` | 仅 LSTM、arousal、seed 42、被试内协议；train/test loss 0.047/2.570 严重过拟合；不能外推到 Mamba |
| F-003 | EXP-001 基线 | 情绪分类协议 v2.0（历史编号 BP-001）中，DGCNN + DE-LDS 在两个被试内任务的平均试次级 Macro-F1 最高。跨被试 Valence 与 Arousal 的最高均值分别来自 CDCN + DE-LDS 与 DGCNN + PSD-LDS。证据为五种子正式实验的描述性观察。 | [四组正式结果与对应 Run](03_Methods_Experiments/emotion/EXP-001_v2_results/README.md#四组结果与-run-索引) | DEAP、固定配置 Baseline、seed 42–46。跨架构与输入的比较同时改变模型和表示。 |
| F-004 | RQ-001 / EXP-002 | MATLAB 源波形和评分通过逐点核对，180 个 Run 的历史预测可重算；固定 LibEER 的 SVM 在两种划分、两项任务的论文均值均通过容差。 | [数据审计与 parity](03_Methods_Experiments/emotion/EXP-002_deap_diagnosis.md) | 独立评分表及原生 .dat 缺失。跨被试括号内的离散度未复现。 |
| F-005 | RQ-001 / EXP-002 | 被试内 DE + LR 在 Valence 和 Arousal 显著超过 LSTM。与各组历史最优的比较未建立新的优势。跨被试同一官方 SVM 预测，按被试先算分与窗口池化得分明显不同。 | [配对统计、CI 与零分布](03_Methods_Experiments/emotion/EXP-002_evidence/baselines.md) | 五个固定 split、已见视频集合；测试被试跨种子重复。 |
| F-006 | EXP-002 | 打乱 trial 标签后，同一 trial 的窗口跨折时仍能被 DE-LDS + 1-NN 完全识别；隔离整 trial 后，试次 F1 接近 .5。 | [泄漏阳性对照](../runs/exp-002/20261201-161549_external-controls_53249d73/leakage.csv) | 4 名被试、该特征与分类器。仅将原文明确混窗的论文归为该评估设置。 |
| F-007 | RQ-002 / EXP-003 | FAT 发布代码口径（每类 3/2 trial、训练+测试合并标准化、测试集选最佳 epoch、200 epoch）在 8 名被试的 Valence 上取得窗口准确率 0.7383 ± 0.1420、试次 Macro-F1 0.7417 ± 0.1892，未达到论文报告的 90.10%。 | [Run](../runs/exp-003/20261201-174631_fat-repro_repo6_4_valence_norm-combined_sel-test_s42_pilot_bf009f8c) | 8/32 被试、Valence、单 seed；未启用 Mixup/频带增强（发布代码 `train_dependent` 也不使用 Mixup）。不能据此否定全部 32 被试或 10 折口径。 |
| F-008 | RQ-002 / EXP-003 | 每人 10 折、60 epoch、合并标准化、测试集选模的 s01 Valence 窗口准确率为 0.6932；10 折范围 0.500–0.877，最佳 epoch 为 3–31；每折 4 个测试 trial。测试集选模在少样本上极不稳定。 | [Run](../runs/exp-003/20261201-175332_fat-repro_paper10fold_valence_norm-combined_sel-test_s42_pilot10_1c739a5f) | 仅 s01、60 epoch、单 seed；不能外推到 32 人。200 epoch 的测试集最大值另见 EXP-003。 |
| F-009 | RQ-002 / EXP-003 | 全被试合并的 8 被试、2 折、40 epoch Valence 试点：窗口准确率 0.6367 ± 0.0517，试次 Macro-F1 按折等权 0.6667、按被试等权 0.6259；训练量约为逐被试 6/4 口径的 48 倍，仍未接近 90.10%。 | [Run](../runs/exp-003/20261201-181305_fat-repro_pooled10fold_valence_norm-subject_combined_sel-test_s42_pooled8_b584aaae) | 8/32 被试、2/10 折、40/200 epoch、单 seed；这项子集试点无法推断 32 被试/200 epoch 的全量 pooled 结果。 |
| F-010 | RQ-002 / EXP-003 | EEG Conformer 在 DEAP 基准协议 v2.1 被试内 Valence、seed 42 上取得 32 人试次级 Macro-F1 0.5069 ± 0.1650、Accuracy 0.5859、ROC-AUC 0.5665；池化 F1 0.5695。与 LSTM 0.537、DGCNN + DE-LDS 0.5438、DE + LR 0.5546 同量级，没有缩小到文献 90% 的差距。 | [Run](../runs/exp-003-bp/20261201-183205_eegconformer_subject-dependent_valence_s42_baseline_formal_c17922fc) | 单 seed、Valence、被试内；五种子与 Arousal 汇总见 F-020。 |
| F-011 | RQ-002 / EXP-003 | FAT 在 DEAP 基准协议 v2.1 被试内 Valence、seed 42 的 1 s LibEER DE-LDS 特征上取得 32 人试次级 Macro-F1 0.4774 ± 0.1910、Accuracy 0.5156、ROC-AUC 0.5355；池化 F1 0.5069。低于 EEG Conformer 0.5069 与已有 DE + LR 0.5546，没有架构层面的提升。 | [Run](../runs/exp-003-bp/20261201-184609_fat_de_lds_subject-dependent_valence_s42_baseline_formal_84829be5) | 单 seed、Valence、被试内；FAT 使用 DEAP 基准协议的 1 s LibEER DE-LDS，不是其原生 2 s 特征。不能外推到 Arousal 或 5 种子。 |
| F-012 | RQ-002 / EXP-003 | 同一 8 被试 6/4 划分，从“合并标准化 + 测试集选模”改为“仅训练集标准化 + 末轮”后，窗口准确率由 0.7383 降至 0.4936，试次 Macro-F1 由 0.7417 降至 0.3667；“仅训练集 + 验证集选模”为窗口 0.5000、试次 F1 0.4542。 | [末轮 Run](../runs/exp-003/20261201-185653_fat-repro_repo6_4_valence_norm-train_sel-last_s42_fair-last8_6bca3103) · [验证集 Run](../runs/exp-003/20261201-190204_fat-repro_repo6_4_valence_norm-train_sel-val_s42_fair-val8_c74a38fb) | 8/32 被试、单 seed、Valence；验证集只有 2 个 trial，选模方差大。DEAP 基准协议的 8 个验证 trial 更可靠。 |
| F-013 | RQ-002 / EXP-002 | 固定 180 个 Run 的预测时，决策单位和混淆计数的汇总顺序可以改变 Macro-F1 和配置排序。 | [固定预测复算](03_Methods_Experiments/emotion/EXP-002_deap_diagnosis.md#固定预测的评分口径复算) | 单数据集，原模型、阈值与划分固定。排名按点估计汇报。 |
| F-019 | RQ-003 / EXP-004 | EEGMamba 5 种子中被试内 Valence Macro-F1 0.4186 ± 0.0345、Arousal 0.3955 ± 0.0157；跨被试 Valence 0.4923 ± 0.0166、Arousal 0.4052 ± 0.0303。被试内低于已有最强 DGCNN + DE-LDS（0.5438 / 0.5179）；跨被试 Valence 高于 0.4693，Arousal 低于 0.4589。证据性质：20 个正式 Run 的描述性比较。 | [EXP-004](03_Methods_Experiments/emotion/EXP-004_eegmamba_baseline.md)；`runs/exp-004/` | 被试内每名被试仅约 90 个优化 step，训练 Loss 降幅有限。输入为整试次，差值反映整套方案。配对区间见 F-017。 |
| F-020 | RQ-002 / EXP-003 | DEAP 基准协议 v2.1 被试内 5 种子：EEG Conformer Valence 0.4963 ± 0.0109、Arousal 0.4677 ± 0.0236；FAT + DE-LDS Valence 0.5390 ± 0.0355、Arousal 0.5165 ± 0.0236。FAT 接近 DGCNN + DE-LDS 的 0.5438 / 0.5179，Conformer 两项更低。 | [EXP-003](03_Methods_Experiments/emotion/EXP-003_deap_gap_analysis.md) | 单数据集、被试内；FAT 使用 DEAP 基准协议的 1 s DE-LDS 特征，不是原生 2 s 特征。 |
| F-021 | RQ-002 / EXP-003 | FAT 全量 32 被试 200 epoch：窗口 0.7716 ± 0.1716、试次 F1 0.7573 ± 0.2385；Mixup/增强 0.7697 / 0.7469（无提升）；paper10fold s01 200 epoch 0.6970 / 0.6562。pooled 32 被试 × 10 折 × 200 epoch 仅完成 2/10 折（fold 0: 0.6958 / 0.7157，fold 1: 0.6192 / 0.6275）。仍未接近 90.10%。 | [EXP-003](03_Methods_Experiments/emotion/EXP-003_deap_gap_analysis.md) | pooled 为部分结果，不能外推为完整 10 折；仅 DEAP、Valence。 |
| F-014 | RQ-002 / EXP-003 | 在 FAT 试点的固定训练轨迹中，按测试集选择 epoch 明显高于固定末轮的同一测试集分数。 | [固定轨迹复算](03_Methods_Experiments/emotion/EXP-003_deap_gap_analysis.md#固定轨迹的-checkpoint-复算2026-12-02) | 8 人、单 seed、Valence。该差值以合并标准化及已有轨迹为条件。 |
| F-015 | RQ-004 / EXP-005 | 双重留出的 DE 主模型、冻结 EEGMamba 和外围传感器未建立相对常数分布的条件 log loss 优势；同次行为对照检出了两项任务的信号。 | [实验记录与 Run](03_Methods_Experiments/emotion/M-007_conditional_eeg/EXP-005_individual_response_discrimination.md) | 同一 DEAP 队列，不能把未检出外推为无 EEG 信息。 |
| F-016 | RQ-004 / EXP-006–010 | 精确整表与全局交叉重拟合均检出行为对照，指定 EEG 探针未建立正向证据。模拟显示重叠似然乘积和跨块共享方向会损害检验。 | [理论、结果与独立实验计划](03_Methods_Experiments/emotion/M-008_fixed_margin/Research_Loop.md) | 条件独立与已知站点是适用前提，功效取决于实际边际与分数方向。 |
| F-017 | RQ-003 / EXP-014–015 | 正式 EEGMamba 的被试内 Macro-F1 低于固定参照；跨被试 Valence 的配对区间跨零。原概率 Brier 优势在额外双轴校准下大幅缩小。 | [配对复算](03_Methods_Experiments/emotion/EXP-014_eegmamba_paired.md) · [校准](03_Methods_Experiments/emotion/EXP-015_eegmamba_probability.md) | 同 DEAP 划分与多个配置，不能归因于单一架构组件。 |
| F-018 | RQ-004 / EXP-012、016–029 | 缺失可大幅降低可识别维度；依赖标签的缺失与非 logistic 链接可制造观测交互。实际 DE 方向区间未排除 .25 的效应。 | [方法与全部 Run 索引](03_Methods_Experiments/emotion/M-009_masked_margin/Research_Loop_2026-12-03.md) | 压力测试与真实同域结果不同，缺少独立队列确认。 |
| F-022 | RQ-002、RQ-004 | 在官方预处理 DEAP 缓存的 40,960 个试次 × 通道单元中，刺激段 1 秒周期分量的方差占比中位数在 `libeer` 校正下为 31.61%，在 `dc_mean` 校正下为 1.61%。描述性波形审计，两个校正方式的配对差中位数为 29.93 个百分点。 | [审计原始指标](../runs/claude-eeg-audit/20261204-150013_claude-eeg-first-audit_5ec80e22/metrics.json) · [基线校正实现](../src/tasks/emotion/dataset/deap_benchmark.py#L81) | 该指标描述波形。对试次 Macro-F1 和条件 log loss 的影响待受控配对试验核验。 |
| F-023 | RQ-004 / EXP-033 | 仅将 `libeer` 换成 `dc_mean`，Valence 条件 log loss 配对增益为 +0.0850 [−0.0464, +0.2242]，Arousal 为 +0.0179 [−0.1129, +0.1406] nats/quartet，均未达到扩大验证门槛。 | [EXP-033](03_Methods_Experiments/emotion/M-007_conditional_eeg/EXP-033_deap_baseline_correction_ablation.md) · [主结果 CSV](../runs/exp-033/20261204-150956_deap-baseline-ablation_d6e28f2d/primary.csv) | DEAP 探索性敏感性分析，区间为条件于已拟合预测的 97.5% 双向簇区间。 |
| F-024 | RQ-003 / EXP-034 | EEGMamba 同一轨迹从 90 步延长到 270 步，平均验证 Macro-F1 变化 +0.0031，平均验证 log loss 增加 0.4791。四人的训练 loss 均下降且验证 log loss 均上升。试点未达到扩大验证门槛。 | [EXP-034](03_Methods_Experiments/emotion/M-006_eegmamba/EXP-034_eegmamba_step_pilot.md) · [逐人指标](../runs/exp-034/20261204-151826_eegmamba-step-pilot_21827c8f/paired.csv) | 两个站点各两人，Valence、单 seed、固定步数，观察范围为验证集。 |
| F-025 | RQ-005 | 经典基线 B1（log band power + Hjorth + LinearSVC） 在六个跨任务 benchmark 任务（历史编号 BP-002）上的完整预处理−格式基线均未显示正向收益：CHB −0.0432 [−0.0643, −0.0203]，HMC +0.0255 [−0.0009, 0.0539]，CUCOVID +0.1481 [−0.1115, 0.3951]，BCI 2a +0.0309 [−0.0086, 0.0725]，BCI 2b +0.0156 [−0.0017, 0.0328]，NMT −0.0208 [−0.0507, 0.0091]。DEAP 的 LibEER RBF-SVM 在被试内 Valence/Arousal 为 0.5516/0.5126。 | [Results Matrix](06_Results_Matrix.md) · [EXP-035](03_Methods_Experiments/cross_task/EXP-035_multidataset_preprocessing_baselines.md) | 任务单元与协议不同，不能直接比较绝对分数；CUCOVID exploratory、NMT 单 seed，故 `confirmatory=false`。 |

## 2. Negative Results

| 关联 EXP | 负结果 | 可能原因 | 后续验证 |
| --- | --- | --- | --- |
| EXP-002 | 跨被试 DE + LR 未胜过历史参照，严格 CPU/CUDA 概率容差在部分 checkpoint 上失败。 | 同样本的类别、逐窗口概率差与 calibration 已留档。 | 未见被试与推理后端仍需分别验证。 [重放证据](03_Methods_Experiments/emotion/EXP-002_deap_diagnosis.md#过拟合塌缩与校准) |

## 3. Research Decisions

| 日期 | 决策 | 证据 | 权衡 | 后续行动 |
| --- | --- | --- | --- | --- |
| 2026-11-27 | 任务为 valence 与 arousal 两个独立二分类，阈值 ≥5 | 用户确认；DEAP 常用协议 | 运行量为单任务的 2 倍 | EXP-001 分别报告 |
| 2026-11-27 | 仅使用 32 导 EEG，不使用 8 导外周生理 | 用户确认；先建立 EEG 基线 | 暂不回答多模态融合问题 | 后续协议版本扩展 |
| 2026-11-27 | 被试内分层 5 折交叉验证 | 用户确认；DEAP 常见基线协议 | 泛化结论弱于 LOSO | 后续补 LOSO |
| 2026-11-27 | Mamba 使用纯 PyTorch log-space 分块扫描，不依赖 mamba-ssm | 本机无 CUDA/triton；实现与逐时刻递推误差 ~2.4e-7，实测较 tree scan 快约 3.2× | 比官方 CUDA kernel 慢，不能评价 Mamba 最优效率 | 保持单元测试，监控训练中的数值健康 |
| 2026-11-27 | 前端 stride 8 / kernel 16，训练 100 epochs | 实测单 worker 成本；DEAP 基准协议 v1.1 | 等效 16 Hz，损失部分高频信息 | 若性能异常再评估 stride/epochs |
| 2026-11-27 | LSTM batch_size=8 | 实测 MPS epoch 时间 bs8/16/32 = 164/92/60 ms，CPU 单线程 = 503/368/273 ms；每折仅 32 个训练试次，bs8 保留 4 次更新/epoch | 更大 batch 更快，但更新次数降为 2 次或 1 次 | 正式 LSTM 使用 8 个 CPU worker 并行 |
| 2026-11-27 | 每个 fold 写 TensorBoard：train_loss 逐 epoch，test 指标在最终 epoch | 用户要求；smoke 已验证事件文件可读 | 额外磁盘 I/O 很小 | 用 `scripts/tensorboard.sh` 查看 |
| 2026-12-02 | EEGMamba 使用整试次 60 s 输入，并在模型内 128→200 Hz 线性重采样 | 发布前端固定接收 200 点（200 Hz）patch；单个 1 s/128 点窗口无法构成有意义的 patch 序列 | 输入粒度和时间尺度与其他 Raw 基线不同，不能把指标差异单独归因于预训练权重 | 正式结果按 EXP-004 单独报告，并与同任务基线配对比较 |
| 2026-12-02 | EEGMamba 的 Mamba2 使用纯 PyTorch chunked SSD，不依赖 mamba_ssm | 本机无 CUDA/triton；SSD 与逐时刻递推最大误差 ≤ 6e-8，且 chunk 长度不改变输出 | 比官方 CUDA kernel 慢，不能评价最优训练效率 | 保留单元测试，正式运行记录设备与耗时 |
| 2026-12-02 | 正式对比保持 FP32，不启用 TF32 | TF32 pilot（s01/Valence/30 epoch）训练 12.78 s → 12.03 s，仅快 5.8%，F1 与 loss 基本一致 | 混用精度会破坏同表 Run 的可比性，收益不足以抵消 | P2/P3 继续 FP32；`EEG_MATMUL_PRECISION` 保留为可选开关 |
| 2026-12-10 | 评估协议按泛化目标而非数据量选择；所有折内拟合统一走 `FoldTransform`（训练折 `fit`，验证/测试只 `transform`） | 本轮方法讨论；[fold.py](../src/common/preprocess/fold.py)；[chbmit_cv_train.py](../scripts/seizure/chbmit_cv_train.py)、[multidataset_formal_train.py](../scripts/cross_task/multidataset_formal_train.py) | 未改冻结划分与既有 Run；DEAP 不同 seed 的测试集仍会变化，尚未改为固定测试 | TODO：为每个数据集补接受度高的 split 出处（MOABB、原论文或官方仓库）；下一版协议再评估 external validation |

## 4. Potential Contributions

待提出并验证；不要把代码结构或合成数据上的成功运行当作科研创新。

## 5. Supporting Evidence

只维护指向实验记录与结果的索引，不重复维护指标数值。

- EXP-001 v2.0。180 个正式 Run 的划分、逐 epoch Loss、checkpoint、混淆矩阵、逐被试指标和原始产物见 [正式结果归档](03_Methods_Experiments/emotion/EXP-001_v2_results/README.md)。
- EXP-001：`runs/20261127-162736_lstm_valence_s42_formal/{summary.json,metrics.jsonl,history.jsonl,tensorboards/}`（LSTM，valence，seed 42）。
- EXP-001：`runs/20261127-165549_lstm_arousal_s42_formal/{summary.json,metrics.jsonl,history.jsonl,tensorboards/}`（LSTM，arousal，seed 42）。
- 实验设计与偏差记录见 [EXP-001](03_Methods_Experiments/emotion/EXP-001_deap_baselines.md)。

## 6. Paper Outline

[ICML 2027 匿名稿](../paper/manuscript/main.tex)以 RQ-002 的评分口径审计为主线，包含固定预测复算、LibEER SVM 复现、trial 标签打乱对照与 FAT 固定轨迹选模复算。RQ-002 已于 2026-12-09 停止，不再新增实验；稿件保留现有结果。
