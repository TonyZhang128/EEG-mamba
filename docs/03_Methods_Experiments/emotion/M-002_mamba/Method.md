# M-002：Mamba 基线

状态：已停止（RQ-001 于 2026-12-09 停止）；实现保留。关联问题：RQ-001。

## 算法动机

Mamba 的选择性状态空间模型（selective SSM）以输入相关的离散化步长 `Δ` 实现内容感知的序列建模，同时保持线性时间复杂度。本方法作为 RQ-001 的实验组，检验其在 60 s EEG 序列上相对 LSTM 的性能表现。

## 数学原理

连续时间 SSM：

```text
h'(t) = A h(t) + B x(t)
y(t)  = C h(t)
```

使用零阶保持离散化，步长 `Δ_t` 由输入决定：

```text
Ā_t = exp(Δ_t A)
B̄_t = Δ_t B_t
h_t  = Ā_t ⊙ h_{t-1} + B̄_t ⊙ x_t
y_t  = C_t · h_t
```

其中 `A` 为对角负实矩阵（`A = -exp(A_log)`），`B_t`、`C_t`、`Δ_t` 由当前输入线性投影得到，`Δ_t = softplus(Linear(x_t) + dt_bias)`。该递推是线性的，可沿时间维做并行/分块扫描。

## 模型架构

输入 `(B, 32, 7680)`：

1. 前端：`Conv1d(32 → 64, kernel_size=16, stride=8, padding=7)` → `GELU` → `Dropout(0.1)`，输出 `(B, 64, 960)`。
2. 转置为 `(B, 960, 64)`，接 `LayerNorm(64)`。
3. 4 个 Mamba block，每个 block 为 pre-norm 残差结构：
   - `in_proj: Linear(64 → 128)`，分为 `z` 与 `x` 两路；
   - 因果 depthwise `Conv1d(128, kernel_size=4, groups=128)` + `SiLU`；
   - `x_proj: Linear(128 → dt_rank + 2·d_state)`，`dt_rank=4`、`d_state=16`；
   - `dt_proj: Linear(4 → 128)` + softplus；
   - chunked selective scan，得到 `(B, 960, 128)`；
   - `y = y ⊙ SiLU(z)`，`out_proj: Linear(128 → 64)`。
4. 末层 `LayerNorm(64)` → 时间维 mean/max pooling → 拼接 `(B, 128)` → `Dropout(0.3)` → `Linear(128, 2)`。

可训练参数量约 15 万（实现后以代码统计为准）。

## 实现细节

- 代码入口：`src/common/models/mamba.py`；selective scan：`src/common/modules/selective_scan.py`。
- 配置：`configs/emotion/mamba.yaml`。
- 实现方式：纯 PyTorch **chunked selective scan**。官方 `mamba-ssm` 依赖 CUDA/triton，在 macOS 上不可用，因此不使用官方 kernel。
- 扫描策略：将时间维切成 chunk（默认上限 32），chunk 内用 log 空间累积和并行计算，chunk 间传递隐状态；测试中与逐时刻朴素递推对比数值一致性。
- 数值稳定性：chunk 长度根据当前 batch 的 `max(|dt|·|A|)` 自适应缩小，使单 chunk 内 `|Σ log a| ≤ 60`，避免 float32 下 `exp(-cum)` 溢出；`A` 保持负值；softplus 后限制 `Δ` 下界。
- 资源需求：序列长度 960、`d_inner=128`、`d_state=16`，单被试训练规模很小。

## 创新点与局限

- 本方法为**参考实现基线**，不包含新的算法创新。
- 纯 PyTorch 扫描比官方 CUDA kernel 慢，不能据此评价 Mamba 的最佳效率。
- chunk 并行扫描的数值误差需通过单元测试监控；若误差过大，退化为逐时刻扫描。
- 模型输出仅为分类预测，不应解释为生理因果机制。
- 未进行超参数搜索；固定配置见 DEAP 基准协议 v1.1（BP-001）。

## 实验索引

| EXP | 目的 | 记录 |
| --- | --- | --- |
| EXP-001 | 在 DEAP 上比较 LSTM 与 Mamba 的二分类性能 | [EXP-001](../EXP-001_deap_baselines.md) |
| EXP-036 | 目标已修订为外部 SOTA 基线；M-011 已放弃，仅保留历史记录 | [EXP-036](../../cross_task/EXP-036_multidataset_mamba_baseline.md) |
