# EXP-033 · DEAP 基线校正配对消融

状态：本地 CPU 运行完成。关联 RQ-004、[M-007](Method.md) 与 [EXP-005](EXP-005_individual_response_discrimination.md)。

## 目的与判定标准

检验将 3 秒逐相位基线 `libeer` 换为逐导直流基线 `dc_mean`，是否改善双重留出下的条件对数损失。两项任务分别以候选相对基线的配对增益为主，单位 nats/quartet。扩大验证的门槛是点估计 ≥ 0.02 且 97.5% 双向簇区间下界 > 0。

## 协议与配置

- 复用 [EXP-005](EXP-005_individual_response_discrimination.md) 的 20 个被试 × 视频留出矩形、训练矩形内标准化、整段刺激 DE、固定条件模型与正则、以及 4,999 次双向簇重采样。两臂共用相同 quartet 和重采样权重。仅替换基线校正方式。
- 本次是 DEAP 探索性敏感性分析。原数据已经用于模型开发和历史评价。
- 从项目根目录执行 `python -m tools.emotion.deap_baseline_ablation --reference-run runs/exp-005/20261202-183849_conditional-eeg_2933e89e`。有效参数、源配置指纹、种子、设备以 [Run 配置](../../../../runs/exp-033/20261204-150956_deap-baseline-ablation_d6e28f2d/config.json) 为准。

## 可追溯信息

Run ID 为 `20261204-150956_deap-baseline-ablation_d6e28f2d`。目录包含 Git 与环境信息、源码快照、数据 SHA-256、划分、两臂系数、quartet 预测、日志和逐文件校验。原 EXP-005 对照的 1,840 个 quartet 全部匹配，`libeer` logits 与归档最大绝对差为 `2.22e-16`。 [Run 目录](../../../../runs/exp-033/20261204-150956_deap-baseline-ablation_d6e28f2d)

## 结果

| 任务 | quartet | `libeer` 相对 0.5 增益 | `dc_mean` 相对 0.5 增益 | `dc_mean − libeer` 配对增益与 97.5% 区间 |
| --- | ---: | ---: | ---: | --- |
| Valence | 704 | −0.0680 | +0.0170 | +0.0850 [−0.0464, +0.2242] |
| Arousal | 1,136 | −0.0368 | −0.0189 | +0.0179 [−0.1129, +0.1406] |

[主结果 CSV](../../../../runs/exp-033/20261204-150956_deap-baseline-ablation_d6e28f2d/primary.csv) · [完整摘要](../../../../runs/exp-033/20261204-150956_deap-baseline-ablation_d6e28f2d/summary.csv)

## 分析与结论

两项任务的配对区间均跨零，均未达到扩大验证门槛。Valence 点估计改善较大，区间仍包含负值。两臂相对 0.5 的区间也都跨零。区间对共享被试和视频进行重采样，条件于这批已拟合预测。训练日志保留了线性代数运行时告警，两臂归档预测与系数均为有限值。
