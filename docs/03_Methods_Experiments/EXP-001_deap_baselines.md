# EXP-001：DEAP LSTM/Mamba 二分类基线

状态：运行中（LSTM valence seed 42 已完成；arousal 运行中；Mamba 暂缓）。关联 RQ：RQ-001；关联方法：[M-001](M-001_lstm/Method.md)、[M-002](M-002_mamba/Method.md)。

## 目的与判定标准

- 目的：在 DEAP 32 导 EEG 上，按 BP-001 v1.1 比较 LSTM 与 Mamba 对 valence、arousal 两个二分类任务的性能。
- 假设：H-001（Mamba 的 macro-F1 不低于 LSTM）。
- 成功/失败判定：完成全部被试 × 折 × 种子运行并产出汇总指标；假设检验按 BP-001 的配对 Wilcoxon 与 bootstrap CI 执行。运行失败或结果不显著均如实记录，不修改协议以追求显著性。

## 协议与配置

- 协议：[Benchmark](../01_Benchmark_Protocol.md)，版本 BP-001 v1.1。
- 与协议的偏离及原因：暂无。
- 实验配置：`configs/lstm.yaml`、`configs/mamba.yaml`；实际有效配置以 Run 目录中的 `config.json` 为准。
- 模型种子：先运行 42；43、44 待 LSTM 初步结果后再补。数据折划分固定为 `random_state=42`。
- 运行顺序：按用户指示先完成 LSTM，Mamba 暂缓。batch_size=8，8 个 CPU worker；每折 32 个训练试次 → 4 次更新/epoch，100 epoch = 400 次更新/fold 模型。

## 可追溯信息

- Git commit：`60c8e4e161e0bd6035d54453f4cc0159d98c13cb`，运行时 dirty=true。
- 数据版本与校验值：见 [data/dataset.json](../../data/dataset.json)；聚合 SHA-256 `1ee9a1d3...d6df`。
- Python/依赖：Python 3.10.20、torch 2.13.0、numpy 2.2.5；`uv.lock` 已锁定。
- 硬件：Apple M5 / 24 GB；正式运行使用 8 个 CPU worker（未使用 MPS）。
- 日志、模型与结果路径：`runs/<run-id>/`；TensorBoard：`runs/<run-id>/tensorboards/`；跨运行汇总：`results/`。

## 结果

### LSTM / valence / seed 42（已完成，初步）

- Run ID：`20261127-162736_lstm_valence_s42_formal`
- 32 被试 × 5 折 = 160 个独立 fold 模型；100 epochs；8 workers；总耗时 1693.3 s。
- 跨被试汇总（先对被试的 5 折取均值，再跨 32 名被试计算 mean ± std）：

| 指标 | LSTM mean ± std | 95% bootstrap CI | 逐折多数类基线 mean ± std |
| --- | --- | --- | --- |
| Accuracy | 0.5828 ± 0.0936 | [0.5508, 0.6156] | 0.5797 ± 0.0799 |
| Macro-F1 | 0.5370 ± 0.0983 | [0.5038, 0.5710] | 0.3649 ± 0.0316 |
| ROC-AUC | 0.5621 ± 0.1084 | [0.5255, 0.5970] | —（常数预测，AUC=0.5） |

- 配对比较（LSTM − 逐折多数类基线，32 名被试）：
  - Macro-F1：+0.1721 ± 0.1064，Wilcoxon p = 4.66e-9。
  - Accuracy：+0.0031 ± 0.1107，Wilcoxon p = 0.810。
- 对 0.5 的单样本 Wilcoxon：Macro-F1 p = 0.060（边界），ROC-AUC p = 0.0045。
- 被试分布：Macro-F1 min / median / max = 0.356 / 0.536 / 0.743；20/32 名被试 Macro-F1 > 0.5，22/32 名被试 AUC > 0.5。
- 训练动态：160 个 fold 的最终 train loss 均值 0.0408，test loss 均值 2.5188；第 1/25/50/75/100 epoch 的平均 train loss 为 0.6936 / 0.1293 / 0.0871 / 0.1050 / 0.0408。
- 证据文件：`runs/20261127-162736_lstm_valence_s42_formal/summary.json`、`metrics.jsonl`、`history.jsonl`、`tensorboards/`。

> 单 seed、单任务，尚未与 Mamba 比较，不能据此支持或反驳 H-001。

## 分析

- 模型学到了可检测的 valence 信息：Macro-F1 显著高于多数类基线，ROC-AUC 显著高于 0.5。
- 但 Accuracy 与多数类基线无差异：模型通过更多预测少数类来提高平衡指标，而不是提高整体正确率。这也是将 Macro-F1 设为主指标的原因。
- 严重过拟合：最终 train loss 0.041，test loss 2.519。每折仅 32 个训练试次，模型约 20 万参数，固定训练 100 epochs。
- 被试间方差较大（Macro-F1 std 0.098）；每折测试仅 8 个试次，单折指标噪声大，被试内 5 折均值只能部分缓解。
- 当前结果只适用于被试内协议、seed 42 与 LSTM；不能外推到跨被试、arousal 或 Mamba。

## 结论与后续行动

- H-001 尚未检验；需要 Mamba 在完全相同的折划分、预处理与训练预算下运行。
- 下一步：完成 arousal（运行中）；补 seed 43、44；再运行 Mamba；用 `scripts/evaluate.sh --min-subjects 32` 生成配对统计。
- 过拟合若成为主要问题，新协议版本可考虑验证集早停或更强正则，但不得使用测试集调参；当前 BP-001 v1.1 的结果保留，不做选择性覆盖。
