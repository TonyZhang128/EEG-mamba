# EXP-004：EEGMamba 预训练基线在 DEAP 上的评估

状态：正式基线已完成（2026-12-02，20/20 Run）。关联 RQ：RQ-003；关联方法：[M-006](M-006_eegmamba/Method.md)。

## 目的与判定标准

- 目的：在 BP-001 v2.2 的固定划分、任务与种子上评估预训练 EEGMamba，并与 BP-001 v2.0/v2.1 的从零训练基线比较。
- 假设：H-003。若 EEGMamba 的 5 种子试次级 Macro-F1 相对已有最强基线（按任务与协议分别确定）的配对差值 95% bootstrap CI 不跨 0 且均值 > 0，则支持 H-003；若 CI 跨 0 或均值 ≤ 0，则不构成预训练收益的证据。
- 对照：同划分、同任务、同种子的 EEG Conformer（Raw，1 s 窗口）、LSTM（Raw）与 DGCNN + DE-LDS。输入粒度不同（EEGMamba 为整试次），比较只能解释为“整套方案”的差异。

## 协议与配置

- 协议：[BP-001 v2.2](../../01_Benchmark_Protocol.md)。
- 与协议的偏离及原因：
  1. EEGMamba 输入为整试次 60 s `(B,32,7680)`，而非其他 Raw 基线的 1 s 窗口。发布前端固定接收 200 点（200 Hz）patch，单个 1 s/128 点窗口无法构成有意义的 patch 序列。
  2. 模型内部线性插值 128→200 Hz，以匹配发布权重；这是模型内适配，不改变其他基线的预处理。
  3. 训练配方取发布微调脚本的 lr 1e-4、weight decay 5e-2、batch 8（发布为 32，受本机显存约束）；未启用发布脚本的 1:5 分模块学习率、CosineAnnealingLR、label smoothing 0.1 与 50 epoch，30 epoch 上限来自 BP。
- 实验配置：`configs/deap.yaml` 的 `experiments.eegmamba`，SHA-256 `b5a9671a…cf055783`（Smoke Run 记录值；正式运行以 Run 内实际配置为准）。
- 种子：正式运行使用 42–46；Smoke 使用 42。

## 可追溯信息

- Smoke Run：`runs/eegmamba-smoke/20261202-124635_eegmamba_subject-dependent_valence_s42_baseline_smoke_12031823`。Git commit `3cb7cd2`，dirty=true；源码快照在 Run 的 `source.tar.gz`。
- 审计记录：`runs/eegmamba-smoke/20261202-124411_..._39030a29/` 是修正前 Smoke。该 Run 的 RMSNorm gate 顺序与 mamba_ssm 不一致（在 RMSNorm 之后乘 `silu(z)`，正确顺序是在之前），已保留但不作为当前实现记录；修正后重跑生成上述 Run。
- 数据：DEAP 预处理缓存，Run 的 `data.json` 记录四个缓存文件的 SHA-256；划分哈希 `b7348d75…e36d57`。
- 环境：Python 3.10.20、torch 2.13.0、macOS 26.7.1 arm64、MPS（Smoke）；正式 Run 为 Linux、Python 3.10.22、torch 2.13.0+cu130、RTX 4090 24 GB。
- 权重：Hugging Face `weighting666/EEGMamba`，SHA-256 `b452bb29…916f4fe`。
- 正式 Run：`runs/exp-004/<run-id>/` 共 20 个有效 Run + 4 个 OOM 失败 Run；源码 commit `3cb7cd2`、dirty=true；全部有效 Run 已回传，逐文件 SHA-256 校验通过（每 Run 144 个文件）。`weights.json` 记录服务器远端权重路径与 SHA-256，权重本身未回传。
- TF32 pilot：`runs/tf32-pilot/fp32/…` 与 `runs/tf32-pilot/tf32/…`；配置为 `/tmp/deap_pilot30.yaml`（1 被试、30 epoch），只用于精度对比，不作为正式结果。

## 结果

### 正式基线（2 协议 × 2 任务 × 5 种子 = 20 Run）

2026-12-02 在单张 RTX 4090、`--jobs 2`、FP32 下完成 20/20 个 Run；2 个 Run 并行时 GPU 利用率约 98–100%，显存约 17 GB。总耗时约 1 h 51 min（15:25:07–17:16:30）。全部 20 个 Run 已回传并通过逐文件 SHA-256 校验。

| 协议 | 任务 | 种子数 | 被试 Macro-F1（均值 ± 样本 SD） | 池化 Macro-F1 均值 |
| --- | --- | ---: | ---: | ---: |
| 被试内 | Valence | 5 | **0.4186 ± 0.0345** | 0.5421 |
| 被试内 | Arousal | 5 | **0.3955 ± 0.0157** | 0.5792 |
| 跨被试 | Valence | 5 | **0.4923 ± 0.0166** | 0.5151 |
| 跨被试 | Arousal | 5 | **0.4052 ± 0.0303** | 0.4864 |

逐种子被试 Macro-F1：

| 协议 / 任务 | s42 | s43 | s44 | s45 | s46 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 被试内 Valence | 0.4186 | 0.3813 | 0.4554 | 0.4507 | 0.3870 |
| 被试内 Arousal | 0.4106 | 0.4134 | 0.3904 | 0.3839 | 0.3790 |
| 跨被试 Valence | 0.4908 | 0.5134 | 0.4989 | 0.4676 | 0.4908 |
| 跨被试 Arousal | 0.3763 | 0.3937 | 0.4081 | 0.3924 | 0.4554 |

对照 EXP-001 已有正式基线（被试平均 Macro-F1）：被试内 Valence 最高 DGCNN + DE-LDS 0.5438，Arousal 0.5179；跨被试 Valence 最高 CDCN + DE-LDS 0.4693，Arousal DGCNN + PSD-LDS 0.4589。

### 失败记录

首轮用 `--jobs 4` 启动时，4 个 EEGMamba 进程各约 8 GB 显存，24 GB 卡发生 OOM；4 个失败 Run 保留在 `runs/exp-004/`，不计入上表。改为 `--jobs 2` 后全部完成。

### TF32 pilot

为评估精度开关，在 s01、Valence、1 被试、30 epoch 下对比 FP32 与 TF32：

| 精度 | `fit_elapsed_sec` | 验证/测试 trial F1 | 选中 epoch | 窗口 loss |
| --- | ---: | ---: | ---: | ---: |
| FP32（`highest`） | 12.78 s | 0.6190 | 12 | 0.6927595 |
| TF32（`high`） | 12.03 s | 0.6190 | 12 | 0.6927552 |

TF32 仅快约 **5.8%**，指标一致。该负载受 kernel 调度/显存带宽限制，不是 FP32 算力受限，因此正式 Run 与后续 P2/P3 继续使用 FP32，避免混用精度。`EEG_MATMUL_PRECISION` 开关保留，默认 `highest`。

## 分析

- **被试内明显欠拟合**。s01 Valence 的 30 epoch 训练 loss 仅从 0.694 降至 0.654，val accuracy 0.5；30 epoch × 3 step/epoch 只有 90 个优化 step。被试内结果低于已有基线，主要受微调配方与样本量限制，不能解释为预训练模型本身无效。
- **跨被试有足够数据**（640 训练 trial、约 2400 step）。Valence 5 种子均值 0.4923，高于已有跨被试最高 0.4693；Arousal 0.4052，低于 0.4589。两项均未做配对 bootstrap，当前只是描述性比较。
- 输入整试次与 1 s 窗口的差异同时包含时间尺度、序列长度和预训练权重三类因素。
- 与发布微调脚本的差异（无 1:5 分模块学习率、无 CosineAnnealingLR、无 label smoothing、30 epoch 上限）仍然存在，见配置节。

## 结论与后续行动

- H-003 在被试内两项任务上**未得到支持**：EEGMamba 明显低于已有最强基线。
- 跨被试 Valence 描述性高于已有基线，Arousal 低于；需要共同种子的配对 bootstrap CI 才能判断 H-003。当前不宣称预训练收益成立。
- 建议另立实验（不修改本 EXP）测试更充分的微调配方：分模块学习率、CosineAnnealingLR、label smoothing、50 epoch，以及 `frozen` / `regularized` 候选；这些属于新的方法/实验，需在协议中单独登记。
- 正式 Run 的 `config.json`、`summary.json`、`splits.json`、逐被试 `history_baseline.csv`、`selection.json`、`test_metrics.json` 与预测 CSV 已回传；权重留在服务器，`weights.json` 记录 SHA-256 与远程路径。

2026-12-03 已完成同划分配对复算。跨被试 Valence 差值为 +0.0230，95% 区间跨零。见 [EXP-014](EXP-014_eegmamba_paired.md) 与额外 [双轴概率校准](EXP-015_eegmamba_probability.md)。
