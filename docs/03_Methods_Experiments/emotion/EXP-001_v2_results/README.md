# EXP-001 DEAP 正式 Baseline 结果

2026-11-28 在 CUDA 服务器完成 DEAP 基准协议 v2.0（BP-001）的 **180 个正式固定配置 Run**。9 个配置覆盖被试内与跨被试、Valence 与 Arousal，以及 seed 42–46。主指标为试次级被试平均 Macro-F1。打开下方任一组合，点击模型或 Seed 即可直接查看该 Run 的 Loss、Accuracy 折线图、计数及归一化混淆矩阵、逐被试柱状图和测试指标。 [实验设计与历史记录](../EXP-001_deap_baselines.md) · [Benchmark Protocol](../../../01_benchmark/03_1_emotion.md)

## 四组结果与 Run 索引

| 划分与任务 | Run 数 | 最高均值配置 | Macro-F1 | Raw EEG 最高均值配置 | Raw EEG Macro-F1 |
| --- | --- | --- | --- | --- | --- |
| [被试内 Valence](subject-dependent_valence/README.md) | 45 | DGCNN + DE-LDS | 0.5438 ± 0.0279 | TSception | 0.5010 ± 0.0207 |
| [被试内 Arousal](subject-dependent_arousal/README.md) | 45 | DGCNN + DE-LDS | 0.5179 ± 0.0425 | TSception | 0.4817 ± 0.0179 |
| [跨被试 Valence](subject-independent_valence/README.md) | 45 | CDCN + DE-LDS | 0.4693 ± 0.0347 | TSception | 0.4285 ± 0.0278 |
| [跨被试 Arousal](subject-independent_arousal/README.md) | 45 | DGCNN + PSD-LDS | 0.4589 ± 0.0506 | LSTM | 0.4294 ± 0.0235 |

DGCNN + DE-LDS 在两项被试内任务的平均 Macro-F1 最高。被试内 Valence 中，DGCNN + DE 与它的均值相差约 0.0002。跨被试 Valence 的最高均值来自 CDCN + DE-LDS，跨被试 Arousal 来自 DGCNN + PSD-LDS。表中排序是五种子的描述性比较。不同输入的最优配置同时改变了模型架构和表示。

## Loss 与分类错误

- 被试内 Valence 的 LSTM 从第 1 到第 30 个 epoch，五种子平均训练 Loss 从 0.6269 降至 0.0107，验证 Loss 则从 0.7864 升至 3.1257，显示后期训练与验证表现分化。各被试的测试指标取其验证集选中的 checkpoint。 [LSTM 逐 Run 记录](subject-dependent_valence/lstm.md) · [同组 Loss 图](subject-dependent_valence/README.md#训练与验证-loss)
- 跨被试 Arousal 的 ACRNN 在五种子池化预测中，将 514 条真实 Low 记录中的 467 条判为 High。Low 与 High 的行归一化召回率分别为 9.1% 和 89.7%。 [ACRNN 逐 Run 记录](subject-independent_arousal/acrnn.md) · [同组混淆矩阵](subject-independent_arousal/README.md#试次级混淆矩阵)
- 在相同 DGCNN 架构内，DE-LDS 相对 DE 的平均 Macro-F1 差值在两个被试内任务分别为 +0.0002 和 +0.0156，在两个跨被试任务分别为 +0.0430 和 +0.0482，任务顺序均为 Valence、Arousal。 [配对差值与样本标准差](../../../../runs/exp-001-cuda-control/v2-only.j3OnZdnc/v2-baseline-report/paired_differences.json)

## 实验执行过程

1. 使用 DEAP 官方预处理版的 32 名被试、32 导 EEG 和 128 Hz 采样率。取刺激前 3 s 做相位基线校正，对 60 s 刺激段切分为 60 个不重叠的 1 s 窗口。分别对 Valence 和 Arousal 做二分类，评分 ≤5 为 Low，>5 为 High。 [数据清单](../../../deap_dataset.json)
2. 先划分试次或被试，再生成窗口。被试内每名被试各有 24/8/8 个训练、验证和测试试次，跨被试每次用 20/6/6 人。标准化只在训练集拟合，验证和测试复用训练统计。
3. 对 Raw EEG 或 DE/PSD（可加 LDS）训练模型，使用 AdamW、30 epoch、batch 64、学习率 0.001、weight decay 0.0001 和梯度裁剪 1.0。DGCNN 配置使用额外的参数范数惩罚 0.01。每组的模型参数、有效训练配置和实际环境见模型页。
4. 每轮记录训练与验证窗口 Loss、Accuracy 和验证试次 Macro-F1。取验证试次 Macro-F1 最高的 checkpoint，并列时取验证窗口 Loss 最低者，仍并列时取更早 epoch。在测试阶段先计算各窗口的正类概率，再用 60 个窗口的均值做试次预测。
5. 每个 Run 保存配置和源码快照、数据指纹、划分、逐 epoch 历史、标准化参数、checkpoint、窗口和试次预测、逐被试指标与图表。汇总时先按被试取无权均值，再对五个种子计算均值和样本标准差。

20 个相同划分、任务和 seed 的对照组中，各模型的划分 SHA-256 都一致。180 个完整 Run 共用同一份数据指纹。源码工作树含未提交内容，各 Run 页记录它自身的源码快照 SHA-256。

## 指标与图表口径

- 训练、验证和测试窗口 Loss 指交叉熵。被试内曲线和精简表按训练单元无权平均，跨被试使用当次 cohort 的曲线。
- 逐 Run 页给出被试均值和全部测试试次池化两种口径。单类被试的 Balanced Accuracy 或 ROC-AUC 以破折号表示，均值的有效被试数单独列出。
- 混淆矩阵的行是真实 Low/High，列是预测 Low/High。五种子矩阵相加后按行归一化，同一被试或试次可能多次进入跨种子汇总。

## 数据指纹与原始产物

| 缓存文件 | SHA-256 |
| --- | --- |
| `X_eeg.npy` | `a5f44ea7100198bb06d511514cfae005e53281f193181e89b6c4b5d6c12ab590` |
| `y.npy` | `e9dca79a1ce89923f38548f172adffc0dcbdc1e64834ac038cb46fb5ec00051c` |
| `meta.json` | `65c14da70acdb5f44047528f4d284c77c8a58da6466297009b3e6f16d735da10` |
| `source_sha256.json` | `8ba7c74cf5cfefcc2484a203820d12fd1818832ded4edb658dd9d240a7d6c0cc` |

CPU、MPS 和 CUDA 的 Smoke Test、LSTM 消融试跑及 v1.1 历史实验保存在各自的实验记录里。本组正式报告使用 CUDA 的固定配置 Baseline Run。

跨被试 Valence 的 ACRNN seed 42 有一次中断记录 `20261128-160158_acrnn_subject-independent_valence_s42_baseline_formal_d74d3432`，同一组合随后以新 Run ID 完成。 [中断日志](../../../../runs/exp-001-v2-cuda/20261128-160158_acrnn_subject-independent_valence_s42_baseline_formal_d74d3432/run.log) · [完成 Run](../../../../runs/exp-001-v2-cuda/20261128-163500_acrnn_subject-independent_valence_s42_baseline_formal_dfe1893f/summary.json)

[原始 report.md](../../../../runs/exp-001-cuda-control/v2-only.j3OnZdnc/v2-baseline-report/report.md) · [汇总 JSON](../../../../runs/exp-001-cuda-control/v2-only.j3OnZdnc/v2-baseline-report/summary.json) · [配对差值 JSON](../../../../runs/exp-001-cuda-control/v2-only.j3OnZdnc/v2-baseline-report/paired_differences.json) · [服务器队列日志](../../../../runs/exp-001-cuda-control/v2-only.j3OnZdnc/queue.log) · [完整 Run 产物](../../../../runs/exp-001-v2-cuda)
