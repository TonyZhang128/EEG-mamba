# M-011：多数据集 Mamba 基线

状态：已放弃（2026-12-08）。原因：目标修订为复现外部已发表 SOTA EEG+Mamba 实现作为本地基线；本方法不再作为主基线，仅保留为历史记录，不进入 EXP-036。关联问题：RQ-006。

## 算法动机

本方法不是新的 Mamba 变体，而是把 [M-002](../../emotion/M-002_mamba/Method.md) 的纯 PyTorch 选择性 SSM 骨架固定为多数据集共享的 raw EEG 基线。目的有三点：

- 在同一多数据集基准协议 v1.3（BP-002）划分与评价入口下，给后续 Mamba 改动提供一个不随数据集改结构的控制组；
- 把“架构效应”与 EXP-035 的“特征 + LinearSVC”测量分开，避免用不同预处理/分类器解释差异；
- 保持实现不依赖 `mamba-ssm`/CUDA kernel，使本机与 AutoDL 都能运行，便于先做冒烟再上 GPU。

可证伪假设与判定见 [EXP-036](../EXP-036_multidataset_mamba_baseline.md) 的 H-006。

## 数学原理

与 M-002 相同。连续时间 SSM：

```text
h'(t) = A h(t) + B x(t)
y(t)  = C h(t)
```

零阶保持离散化，步长由当前输入决定：

```text
Ā_t = exp(Δ_t A)
B̄_t = Δ_t B_t
h_t  = Ā_t ⊙ h_{t-1} + B̄_t ⊙ x_t
y_t  = C_t · h_t
```

`A = -exp(A_log)` 为对角负实矩阵；`B_t`、`C_t`、`Δ_t` 由输入线性投影得到，`Δ_t = softplus(Linear(x_t) + dt_bias)`。递推沿时间维线性，可由 `src/common/modules/selective_scan.py` 的分块扫描并行计算。

本方法不引入新的数学假设；任务差异只通过输入通道数、序列长度和类别数进入模型。

## 模型架构

输入 `(B, C, T)`、float32、CPU/CUDA；输出 `(B, n_classes)` logits。`C`、`T`、`n_classes` 按数据集配置：

| 数据集 | C | T（128 Hz） | 类别 |
| --- | --- | --- | --- |
| BCI 2a | 22 | 512（4.0 s） | 4 |
| BCI 2b | 3 | 576（4.5 s） | 2 |
| HMC | 4 | 3,840（30 s） | 5 |
| CUCOVID | 21 | 512（4.0 s） | 2 |
| NMT | 19 | 512（4.0 s） | 2 |
| CHB-MIT（暂停） | 18 | 512（4.0 s） | 2 |

数据流：

1. 前端 `Conv1d(C → 64, kernel_size=16, stride=8)` → GELU → Dropout 0.1，输出 `(B, 64, T')`，其中 `T' = floor((T + 2p - 16)/8) + 1`。
2. 转置为 `(B, T', 64)`，接 LayerNorm(64)。
3. 4 个 pre-norm 残差 Mamba block，每块含 `in_proj`、因果 depthwise Conv1d、`x_proj`、`dt_proj`、分块 selective scan、门控与 `out_proj`；`d_model=64`、`d_state=16`、`expand=2`、`dt_rank=4`。
4. 末层 LayerNorm → 时间维 mean/max pooling 拼接为 `(B, 128)` → Dropout 0.3 → `Linear(128, n_classes)`。

可训练参数量约 0.1–0.2M，随 `C` 与 `n_classes` 略变；以代码统计为准。复杂度对 `T` 线性，显存主要由 batch × T × d_model 决定。

## 实现细节

- 代码入口（复用）：`src/common/models/mamba.py` 的 `MambaClassifier`；扫描：`src/common/modules/selective_scan.py`。
- 训练入口（待新增）：`scripts/cross_task/multidataset_mamba_train.py`。
- 配置（待新增）：`configs/cross_task/mamba.yaml`；数据集路径、通道、窗长与标签仍来自 `configs/<task>/<dataset>.yaml`。
- 数据读取：`src/common/preprocess/store.py` 读取格式基线波形；按窗口键切窗后，在训练/评价时按完整预处理定义逐窗口、逐通道 z-score（分母 `max(std, 1e-6)`，不落盘），并用 `masks/A3.parquet` 过滤有效窗口。
- 训练：按训练集类别频率加权的交叉熵；AdamW，lr `1e-3`，weight decay `1e-4`，梯度裁剪 1.0；最多 50 epoch，验证 macro-F1 连续 10 epoch 不提升则早停。权重只由训练单元计算。
- 验证：HMC/CUCOVID/NMT 用多数据集基准协议的 val split；BCI 2a/2b 的 LOSO 每折留 1 名验证被试、7 名训练被试、1 名测试被试，并在同一 7/1/1 划分上重跑完整预处理 LinearSVC 作配对控制。test 只在最终评价使用。
- 依赖：只依赖 PyTorch/NumPy/pandas/pyarrow/zarr；不引入 `mamba-ssm`。数值稳定性由分块长度自适应与 `A` 负值约束保证，复用 M-002 的单元测试。
- 资源：单 Run 的 batch、序列长度与显存关系见 EXP-036；HMC 的 30 s 序列使用 batch 32，其余用 64。

与 M-002 的差异：

| 项目 | M-002 | M-011 |
| --- | --- | --- |
| 数据集 | DEAP 单数据集 | 多数据集基准协议六任务，按任务实例化 |
| 输入 | `(B, 32, 7680)`、2 类 | `(B, C, T)`、二/四/五类 |
| 输入标准化 | 数据管线内 z-score | 固定完整预处理逐窗 z-score，模型内不再标准化 |
| 损失 | 普通交叉熵 | 类别频率加权交叉熵 |
| 验证 | DEAP 折内验证 | holdout val 或 LOSO 7/1/1 |
| 目的 | Mamba vs LSTM | 多数据集固定对照，供后续 Mamba 改动比较 |

## 创新点与局限

- 无算法创新；本方法是**参考实现基线**与测量工具。
- 纯 PyTorch 分块扫描比官方 CUDA kernel 慢；只报告本实现的吞吐，不评价 Mamba 的最优效率。
- 超参数为固定先验，不做测试集搜索；不同任务的最优容量可能不同，后续改动须在同一预算下比较。
- BCI 只有 9 名被试，跨被试 CI 会很宽；结论只作方向性参考。
- CHB-MIT 尚未进入正式矩阵；chb09 已归档 Exploratory，是否纳入由多数据集基准协议的新决定控制。
- 预训练基础模型（EEGMamba/FEMBA/LuMamba/SAMBA）有各自的输入契约，不能直接与本方法的输入形状互换；比较时按 frozen 与 fine-tune 分列。

## 实验索引

| EXP | 目的 | 记录 |
| --- | --- | --- |
| EXP-036 | 在多数据集基准协议六任务上建立从零训练的 Mamba 基线，并与完整预处理 + LinearSVC 及预训练 frozen backbone 对照 | [EXP-036](../EXP-036_multidataset_mamba_baseline.md) |
