# Chunk-Mamba

Chunk-Mamba 是一个面向原始多通道 EEG 的层次化分类模型。它先对每个通道独立执行 CNN
Patch Embedding，再在 Chunk 内运行 Local Mamba、用因果 CNN 压缩时间 token，并直接拼接剩余
token 作为 Global Mamba 输入。动态通道邻接由拼接特征直接计算，时间因子与空间因子分别经过
`Softplus` 后逐元素相乘，得到 Global Mamba 的 `Delta`。

状态空间递推使用可微并行扫描 `PScan`，不依赖 `mamba_ssm`、Triton 或自定义 CUDA 扩展。

## 数据流

```text
Raw EEG:                     [B, C, T]
CNN PatchEmbedding:           [B, C, N, d]
Chunk Partition:              [B, K, C, L, d]
Independent Local Mamba:      [B, K, C, L, d]
Causal Temporal CNN:          [B, K, C, L', d]
Concat Remaining Tokens:      U = [B, K, C, F], F = L' * d
Dynamic Adjacency:            A = [B, K, C, C]
Multiplicative Delta:         Delta = T * S, [B, K, C, expand * F]
Channel-wise Global Mamba:    V = [B, K, C, F]
Chunk + Channel Pooling:      v = [B, F]
Classifier:                   logits = [B, num_classes]
```

`PatchEmbedding` 对每个 EEG 通道独立执行：

```text
Conv1d(in_channels=1, out_channels=d, kernel_size=patch_length, stride=patch_stride)
```

因此不会在这一步混合不同通道。短于所需长度的最后一个 Patch 使用右端复制填充。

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
    temporal_kernel=4,
    temporal_stride=2,
    dropout=0.1,
)
model = ChunkMamba(config)

x = torch.randn(4, 18, 512)  # [B, C, T]
logits, aux = model(x, return_aux=True)

assert logits.shape == (4, 2)
assert aux.chunk_representation.shape == (4, 4, 18, 64)
assert aux.delta.shape == (4, 4, 18, 128)
```

如果复用了现有 CMamba/EvoBrain 的 19 节点图投影数据，则设置 `num_channels=19`。若严格遵循
CHB-MIT 原始协议，应直接使用 18 个双极导联。

## Chunk 大小与 Global Mamba 参数

CNN 下采样后的 token 直接拼接，因此 Global Mamba 的宽度为：

```text
L' = ceil(chunk_size / temporal_stride)
F  = L' * d_model
d_inner = expand * F
```

以 `T=512, patch_length=32, patch_stride=32, d_model=32, temporal_stride=2, expand=2` 为例：

| `chunk_size` | Chunk 数 `K` | `L'` | Global 宽度 `F` | `d_inner` | Global Mamba 参数 | 全模型参数 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 1 | 32 | 64 | 9,632 | 26,434 |
| **4** | **4** | **2** | **64** | **128** | **31,552** | **57,890** |
| 8 | 2 | 4 | 128 | 256 | 112,256 | 169,954 |

减小 `chunk_size` 会增加 Chunk 序列长度 `K`，但会按平方级降低 Global Mamba 的参数和宽度。
`chunk_size=4` 在 `K=4` 与 Global 宽度 `64` 之间较均衡，也是默认值。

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
| `temporal_kernel` | 4 | 时间下采样 CNN 核大小 |
| `temporal_stride` | 2 | 时间下采样步长 |
| `dropout` | 0.1 | Dropout |
| `classifier_hidden_dim` | 64 | 分类 MLP 隐藏维 |
| `use_parallel_scan` | `True` | 使用并行扫描 |

## 辅助输出

`model(x, return_aux=True)` 返回：

| 字段 | 形状 |
|---|---|
| `adjacency` | `[B, K, C, C]` |
| `temporal_delta_factor` | `[B, K, C, expand * F]` |
| `spatial_delta_factor` | `[B, K, C, expand * F]` |
| `delta` | `[B, K, C, expand * F]` |
| `chunk_representation` | `[B, K, C, F]` |
| `channel_representation` | `[B, C, F]` |

其中 `delta == temporal_delta_factor * spatial_delta_factor`。
