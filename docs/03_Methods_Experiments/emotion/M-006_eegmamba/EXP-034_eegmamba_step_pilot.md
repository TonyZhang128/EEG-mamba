# EXP-034 · EEGMamba 优化步数本机试点

状态：本机 MPS 四人试点完成，达到扩大验证门槛的条件未满足。关联 RQ-003 和 [M-006](Method.md)。

## 目的与判定标准

检验同一 EEGMamba 优化轨迹在第 270 步的验证性能是否好于第 90 步。扩大验证的试点门槛是被试等权试次 Macro-F1 平均差 ≥ 0.03，且配对验证 log loss 平均下降。

## 协议与配置

- 沿用 [DEAP 基准协议 v2.2（BP-001）](../../../01_benchmark/03_1_emotion.md) 的 Valence、seed 42 被试内训练和验证划分、预训练权重、整试次 60 秒输入、训练折内标准化与 batch size 8。取 `s01`、`s02`、`s23`、`s24`，即两个采集站点各按索引取前两人。每人 24 个训练试次，每轮 3 步。
- 第 30、90 轮在同一条训练轨迹上取固定步数 checkpoint，每个 checkpoint 只评分预定的 8 个验证试次。试点以本机 MPS 在固定步数上诊断，区别于正式 DEAP 基准协议的验证集选模及测试。完整 DEAP 基准协议配置由已有 Run 载入。
- 从项目根目录执行 `python -m tools.emotion.eegmamba_step_pilot --device mps --reference-run runs/exp-004/20261202-152507_eegmamba_subject-dependent_valence_s42_baseline_formal_01c04fb8`。计时时追加 `--timing-only`。

## 可追溯信息

本地计时 Run `20261204-151131_eegmamba-step-pilot_c07af027` 保存了有效配置、预训练权重和数据 SHA-256、划分、源码快照、两轮训练曲线和验证预测。 [计时 Run](../../../../runs/exp-034/20261204-151131_eegmamba-step-pilot_c07af027) · [训练曲线](../../../../runs/exp-034/20261204-151131_eegmamba-step-pilot_c07af027/s01/history.csv)

试点 Run `20261204-151826_eegmamba-step-pilot_21827c8f` 在本机 MPS 完成。退出码为 0，35 个产物的 SHA-256 已核对。四人的训练轨迹累计用时 31.69 分钟。以原始划分和逐试次验证概率独立复算了两个步数的指标。 [试点 Run](../../../../runs/exp-034/20261204-151826_eegmamba-step-pilot_21827c8f) · [逐人结果](../../../../runs/exp-034/20261204-151826_eegmamba-step-pilot_21827c8f/paired.csv)

## 结果与限制

| 验证指标（四人等权） | 90 步 | 270 步 | 配对差（270 − 90） |
| --- | ---: | ---: | ---: |
| 试次 Macro-F1 | 0.4006 | 0.4037 | +0.0031 |
| 试次 log loss | 0.6925 | 1.1715 | +0.4791 |

四人的训练 loss 均下降，验证 log loss 均上升。验证 Macro-F1 两人上升、一人持平、一人下降。延长到 270 步未达到平均 Macro-F1 增益门槛，且验证 log loss 变差，因此结束本轮扩步试验。证据限于两站点四人、Valence、单 seed 与既定设置，测试集未用于评分。 [配对汇总](../../../../runs/exp-034/20261204-151826_eegmamba-step-pilot_21827c8f/summary.json)
