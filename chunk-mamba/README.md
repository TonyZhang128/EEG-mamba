# Chunk-Mamba

Chunk-Mamba 是一个面向原始多通道 EEG 的层次化分类模型。它先对每个窗口、每个通道做
z-score 归一化，再逐通道执行 CNN Patch Embedding，在 Chunk 内运行 Local Mamba；Local
Mamba 之后不再使用时间 CNN，而是对 Chunk 内的 patch token 做时间注意力池化。动态通道邻接
通过 Query/Key 投影计算，时间因子与空间因子分别经过 `Softplus` 后逐元素相乘得到 Global
Mamba 的分组 `Delta`。Global Mamba 之后再对 Chunk 摘要做逐通道时间注意力池化，并通过
可学习通道注意力加权所有通道。

状态空间递推使用可微并行扫描 `PScan`，不依赖 `mamba_ssm`、Triton 或自定义 CUDA 扩展。

## 数据流

```text
Raw EEG:                        [B, C, T]
Per-window/channel z-score:      [B, C, T]
CNN PatchEmbedding:              [B, C, N, d]
Chunk Partition:                 [B, K, C, L, d]
Independent Local Mamba:         [B, K, C, L, d]
Local Patch Attention Pool:      U = [B, K, C, F], F = d
Query/Key Adjacency:             A = softmax(QK^T / sqrt(d_a))
Grouped Multiplicative Delta:    T,S [B,K,C,G], Delta=repeat(T*S) [B,K,C,expand*F]
Channel-wise Global Mamba:       V = [B, K, C, F]
Chunk Attention Pool:            H = [B, C, F]
Channel Attention Pool:          v = [B, F]
Classifier:                      logits = [B, num_classes]
```

`PatchEmbedding` 对每个 EEG 通道独立执行：

```text
Conv1d(in_channels=1, out_channels=d, kernel_size=patch_length, stride=patch_stride)
```

因此不会在这一步混合不同通道。短于所需长度的最后一个 Patch 使用右端复制填充。

输入归一化在 CNN 之前逐窗口、逐通道执行：

$$
\tilde x=\operatorname{clip}\left(
\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}, -8, 8
\right).
$$

它不依赖训练集统计，并用于消除患者和 recording 之间的幅值、DC 偏移差异。

## 时间注意力池化

Local Mamba 输出 `[B, K, C, L, d]` 后，对每个 `(batch, chunk, channel)` 独立地在 `L`
个 patch 上做 softmax 注意力池化：

$$
\alpha_{b,k,c,l}
=\frac{\exp(w_{\text{patch}}^\top h_{b,k,c,l})}
{\sum_{l'\in\mathcal{V}_k}
\exp(w_{\text{patch}}^\top h_{b,k,c,l'})},
\qquad
u_{b,k,c}=\sum_{l\in\mathcal{V}_k}\alpha_{b,k,c,l}h_{b,k,c,l}.
$$

其中 `w_patch ∈ R^d` 是共享的可学习向量，`V_k` 是第 `k` 个 Chunk 的有效 patch 集合。
输出 `U: [B, K, C, d]` 作为 Global Mamba 的输入。最后一个 Chunk 可能不是完整长度，池化时
用 mask 屏蔽右侧补齐的 patch，避免无效 token 分到注意力权重。

Global Mamba 输出 `[B, K, C, d]` 后，按通道独立地对 `K` 个 Chunk 摘要做注意力池化：

$$
\beta_{b,c,k}
=\frac{\exp(w_{\text{chunk}}^\top V_{b,k,c})}
{\sum_{k'}\exp(w_{\text{chunk}}^\top V_{b,k,c})},
\qquad
h_{b,c}=\sum_{k=1}^{K}\beta_{b,c,k}V_{b,k,c}.
$$

输出 `H: [B, C, d]`。这里的“单通道”表示每个 `(batch, channel)` 独立沿 Chunk 维做
softmax，不跨通道归一化；`w_chunk ∈ R^d` 也是共享的可学习向量。

得到 `H: [B, C, F]` 后，仍用共享可学习向量 `w in R^F` 为每个样本动态生成通道权重：

```text
scores = H @ w           # [B, C]
weights = softmax(scores, dim=-1)
pooled = sum(weights * H, dim=1)
```

`weights` 随样本变化，并可通过辅助输出检查。

动态邻接保留低维 Query/Key 投影：

```text
Q = U @ W_Q                      # [B, K, C, d_a]
K = U @ W_K                      # [B, K, C, d_a]
A = softmax(Q @ K^T / sqrt(d_a)) # [B, K, C, C]
```

默认 `d_a=32`，`W_Q/W_K` 合计 2,048 个参数。

两个 `Delta` 因子使用 `delta_groups=8` 个分组：

```text
T = softplus(Linear(F, G)(U))        # [B, K, C, 8]
S = softplus(Linear(C, G)(A))        # [B, K, C, 8]
Delta = repeat_interleave(T * S, d_inner / G)  # [B, K, C, d_inner]
```

当前默认 `F=32, d_inner=64, G=8` 时，每个 Delta 值由 8 个内层通道共享。
Delta 参数为 416，Global 参数为 9,632。

## 安装

要求 Python 3.10+ 和 PyTorch 2.1+。

```bash
cd D:/PythonProject/EEG-mamba-wy/chunk-mamba
pip install -e .
```

运行测试和静态检查时：

```bash
pip install -e ".[dev]"
pytest -q
ruff check .
```

## CHB-MIT 输入示例

CHB-MIT 协议使用 4 s、128 Hz 窗口，即每个导联 512 个采样点。下面的配置直接处理原始窗口，
不进行额外的 LLM 式 Patch 特征投影：

```python
import torch

from chunk_mamba import ChunkMamba, ChunkMambaConfig

config = ChunkMambaConfig(
    num_channels=18,       # 18 个双极导联
    d_model=32,
    patch_length=32,       # 每个 Patch 32 个采样点
    patch_stride=32,
    chunk_size=4,          # 16 个 Patch 分成 4 个 Chunk
    num_classes=2,
    dropout=0.1,
)
model = ChunkMamba(config)

x = torch.randn(4, 18, 512)  # [B, C, T]
logits, aux = model(x, return_aux=True)

assert logits.shape == (4, 2)
assert aux.chunk_representation.shape == (4, 4, 18, 32)
assert aux.temporal_delta_factor.shape == (4, 4, 18, 8)
assert aux.spatial_delta_factor.shape == (4, 4, 18, 8)
assert aux.delta.shape == (4, 4, 18, 64)
assert aux.local_patch_attention_weights.shape == (4, 4, 18, 4)
assert aux.global_chunk_attention_weights.shape == (4, 18, 4)
assert aux.channel_attention_weights.shape == (4, 18)
```

如果复用了现有 CMamba/EvoBrain 的 19 节点图投影数据，则设置 `num_channels=19`。若严格遵循
CHB-MIT 原始协议，应直接使用 18 个双极导联。

### 16 s 窗口（256 Hz，4096 个采样点）

16 s、256 Hz 的原生窗口每个导联包含 4096 个采样点。取 `patch_length=32, patch_stride=32`
时得到 `N=ceil(4096/32)=128` 个 Patch。取 `chunk_size=8` 时得到 `K=ceil(128/8)=16` 个
Chunk，每个 Chunk 有 8 个 Patch：

```python
config = ChunkMambaConfig(
    num_channels=18,
    d_model=32,
    patch_length=32,
    patch_stride=32,
    chunk_size=8,
    num_classes=2,
    dropout=0.1,
)
model = ChunkMamba(config)

x = torch.randn(4, 18, 4096)  # [B, C, T]
logits, aux = model(x, return_aux=True)

assert logits.shape == (4, 2)
assert aux.chunk_representation.shape == (4, 16, 18, 32)
assert aux.channel_representation.shape == (4, 18, 32)
assert aux.local_patch_attention_weights.shape == (4, 16, 18, 8)
assert aux.global_chunk_attention_weights.shape == (4, 18, 16)
assert aux.channel_attention_weights.shape == (4, 18)
```

常用配比（`T=4096, patch_length=32`）：

| `patch_stride` | Patch 数 `N` | `chunk_size` | Chunk 数 `K` | 说明 |
|---:|---:|---:|---:|---|
| 32 | 128 | 8 | 16 | K=2L，1 秒/patch |
| 17 | 241 | 16 | 16 | K=L，重叠 15/32≈47% |
| 97 | 43 | 7 | 7 | K=L，无 patch 重叠 |

## 无 Chunk 基线

`architecture="flat_channel_mamba"` 保留同一套输入归一化、CNN PatchEmbedding、时间池化、
通道注意力和分类头，但去掉 Chunk 划分、动态邻接与 Global Mamba。这是普通单通道 Mamba
对比模型，不受主 Chunk-Mamba 的 Local/Global 注意力池化改动影响：

```text
CNN PatchEmbedding:     [B, C, N, d]
Per-channel Mamba:      [B, C, N, d]
Time Pooling:           [B, C, d]
Channel Attention:      [B, C]
Channel Pooling:        [B, d]
```

`temporal_pooling="mean"`（默认）时，对每个通道的全部 `N` 个 patch 做均值池化；
`temporal_pooling="attention"` 时改用独立的可学习向量做 softmax 注意力池化。在
`T=4096, patch_length=32, patch_stride=32` 时
`N=128`，通过
`scripts/seizure/train_cross_subject_cv.py --model chunk_mamba --architecture flat_channel_mamba`
运行。

## Chunk 数量、池化长度与 Global Mamba 参数

Local Mamba 输出 `L` 个时间 token，Local Patch Attention Pool 将它们压缩成 1 个 Chunk
表示 `U: [B, K, C, d]`。因此 Global Mamba 的序列长度是 `K`，特征宽度是 `F=d`：

```text
K = ceil(N / chunk_size)
F = d_model
d_inner = expand * F
```

`GlobalMambaBlock` 的输入序列长度是 `K`，不随每个 Chunk 内的 patch 数 `L` 增长；
`chunk_size` 只改变 `K` 和每个 Chunk 参与局部时间注意力池化的 patch 数量。以
`T=4096, patch_length=32, patch_stride=32, d_model=32, expand=2` 为例，`N=128`：

| `chunk_size` | Chunk 数 `K` | 每个 Chunk 的 `L` | Global Mamba 序列长度 |
|---:|---:|---:|---:|
| 2 | 64 | 2 | 64 |
| **4** | **32** | **4** | **32** |
| 8 | 16 | 8 | 16 |

## 配置说明

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `num_channels` | 必填 | EEG 通道数 `C` |
| `d_model` | 32 | CNN/Local Mamba 隐藏维 `d` |
| `patch_length` | 32 | CNN Patch 长度 |
| `patch_stride` | 32 | CNN Patch 步长 |
| `chunk_size` | 4 | 每个 Chunk 的 Patch 数 `L` |
| `num_classes` | 2 | 分类类别数 |
| `d_state` | 16 | SSM 状态维 |
| `d_conv` | 4 | Mamba 因果 depthwise 卷积核大小 |
| `expand` | 2 | Mamba 内层倍率 |
| `dt_rank` | `None` | 低秩 timestep 宽度，`None` 时使用 `ceil(d_model/16)` |
| `adjacency_dim` | 32 | 动态邻接的 Query/Key 维度 `d_a` |
| `delta_groups` | 8 | 时间/空间 Delta 分支的共享分组数 |
| `normalize_input` | `True` | CNN 前执行逐窗逐通道 z-score |
| `input_clip` | 8.0 | 归一化后的对称裁剪阈值 |
| `dropout` | 0.1 | Dropout |
| `classifier_hidden_dim` | 64 | 分类 MLP 隐藏维 |
| `use_parallel_scan` | `True` | 使用并行扫描 |
| `architecture` | `"chunked"` | `"chunked"` 或 `"flat_channel_mamba"` |
| `temporal_pooling` | `"mean"` | `flat_channel_mamba` 的时间池化方式：`"mean"` 或 `"attention"`；`chunked` 不使用 |

## 辅助输出

`model(x, return_aux=True)` 返回：

| 字段 | 形状 |
|---|---|
| `adjacency` | `[B, K, C, C]` |
| `temporal_delta_factor` | `[B, K, C, delta_groups]` |
| `spatial_delta_factor` | `[B, K, C, delta_groups]` |
| `delta` | `[B, K, C, expand * F]` |
| `chunk_representation` | `[B, K, C, F]` |
| `channel_representation` | `[B, C, F]` |
| `channel_attention_weights` | `[B, C]` |
| `local_patch_attention_weights` | `[B, K, C, L]` |
| `global_chunk_attention_weights` | `[B, C, K]` |
| `classifier_embedding` | `[B, F]` |

其中 `delta` 是 `temporal_delta_factor * spatial_delta_factor` 按
`d_inner / delta_groups` 复制后的结果。

`architecture="flat_channel_mamba"` 时返回 `ChannelMambaAux`，字段为：

| 字段 | 形状 |
|---|---|
| `channel_representation` | `[B, C, F]` |
| `channel_attention_weights` | `[B, C]` |
| `temporal_attention_weights` | `[B, C, N]`；`temporal_pooling="mean"` 时为 `None` |
| `classifier_embedding` | `[B, F]` |

## 历史结果

旧版 Chunk-Mamba 曾在 Local Mamba 后使用时间 CNN，当前主模型已移除该路径，以下 Chunk
结果文件保留用于历史对照，不能直接由当前实现复现。无 Chunk 单通道 Mamba 基线保留
mean 与可选 attention 行为，其基线结果仍是独立的对比记录：

- [4 s 被试内 Chunk 32/4](results/chbmit_a0_within_subject_5fold_chunk_32_4_e30_s123.json)
- [4 s 被试内 Chunk 25/5](results/chbmit_a0_within_subject_5fold_chunk_25_5_e30_s123.json)
- [4 s 被试内无 Chunk 基线](results/chbmit_a0_within_subject_5fold_flat_channel_mamba_e30_s123.json)
