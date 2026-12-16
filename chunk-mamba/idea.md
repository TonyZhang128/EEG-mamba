# Chunk-Mamba：CNN Patch Embedding 与层次化双阶段 Mamba

## 1. 输入与总体流程

模型直接接收多通道原始 EEG 窗口：

$$
X\in\mathbb{R}^{B\times C\times T}.
$$

处理流程为：

```text
Raw EEG [B, C, T]
  -> CNN PatchEmbedding
  -> Tokens [B, C, N, d]
  -> Chunk Partition [B, K, C, L, d]
  -> Independent Local Mamba
  -> Causal Temporal CNN [B, K, C, L', d]
  -> Direct Token Concatenation [B, K, C, F]
  -> Dynamic Adjacency [B, K, C, C]
  -> Multiplicative Delta [B, K, C, D_i]
  -> Channel-wise Global Mamba [B, K, C, F]
  -> Chunk + Channel Pooling [B, F]
  -> Classifier
```

其中：

$$
F=L'd,\qquad D_i=expand\cdot F.
$$

## 2. CNN PatchEmbedding

每个 EEG 导联独立经过一个卷积式 PatchEmbedding：

$$
Z_{b,c}
=
\operatorname{Conv1d}_{kernel=k,stride=s}
\bigl(X_{b,c}\bigr)
\in\mathbb{R}^{N\times d}.
$$

实现上先将 `[B, C, T]` 合并为 `[B*C, 1, T]`，使用单输入通道卷积，再恢复为
`[B, C, N, d]`。因此：

- 每个导联使用相同 CNN 参数，但各导联之间不混合；
- CNN 卷积核直接学习长度为 `patch_length` 的局部时域滤波器；
- 第 `j` 个 token 对应的时间范围为
  `[j * patch_stride, j * patch_stride + patch_length)`；
- 默认 token 数为 `N = ceil(T / patch_stride)`；
- 若最后一个 Patch 超出输入末端，则在右侧复制末端采样点，避免丢弃尾部数据。

CHB-MIT 的 4 秒、128 Hz 窗口有 `T=512`。默认配置为：

```text
patch_length = 32
patch_stride = 32
N = 16
```

即每个 32 点 Patch 约对应 `32 / 128 = 0.25 s`。

## 3. Chunk 划分

将 `N` 个 Patch 划分为 `K` 个 Chunk：

$$
K=\left\lceil\frac{N}{L}\right\rceil,
$$

每个 Chunk 最多包含 `L=chunk_size` 个 token。最后一个 Chunk 可以不足 `L` 个，其真实长度记为

$$
r=N-(K-1)L.
$$

## 4. Local Mamba

每个 `(b, k, c)` 序列在 Chunk 内独立执行 Pre-Norm Mamba：

$$
\tilde X=\operatorname{RMSNorm}(X'_{b,k,c}),
\qquad [x,z]=W_{in}\tilde X,
$$

$$
x_c=\operatorname{SiLU}\bigl(\operatorname{DWConv}_{causal}(x)\bigr),
$$

$$
\Delta_t=\operatorname{Softplus}\bigl(W_{dt}(W_\Delta x_{c,t})+b_{dt}\bigr),
\quad
B_t=W_Bx_{c,t},
\quad
C_t=W_Cx_{c,t}.
$$

状态空间递推为

$$
A=-\exp(A_{\log}),\qquad
\bar A_t=\exp(\Delta_tA),\qquad
\bar B_t=\Delta_tB_t,
$$

$$
h_t=\bar A_t\odot h_{t-1}+\bar B_t\odot x_{c,t},
\qquad h_{-1}=0,
$$

$$
y_t=C_t^\top h_t+D\odot x_{c,t},
$$

$$
H_{b,k,c}
=
X'_{b,k,c}
+W_{out}\bigl(y_t\odot\operatorname{SiLU}(z_t)\bigr).
$$

## 5. 因果时间 CNN 与直接拼接

Local Mamba 输出经过单个因果 depthwise 卷积下采样：

$$
Z_{b,k,c}
=
\operatorname{GELU}\left(
\operatorname{DWConv}_{causal,stride=s_t}
\bigl(H_{b,k,c}\bigr)
\right).
$$

输出长度为

$$
L'=\left\lceil\frac{L}{s_t}\right\rceil.
$$

下采样后的 `L'` 个 token 不做池化，也不加线性投影，直接压平拼接：

$$
U_{b,k,c}
=
\operatorname{Concat}\left(
Z_{b,k,c,0},\ldots,Z_{b,k,c,L'-1}
\right)
\in\mathbb{R}^{F},
\qquad F=L'd.
$$

最后一个不完整 Chunk 先按有效下采样位置置零，再执行相同形状的拼接。

## 6. 动态邻接与乘法 Delta

每个 Chunk 的通道表示为 `U_{b,k} in R^{C x F}`。直接计算：

$$
A_{b,k}
=
\operatorname{Softmax}\left(
\frac{U_{b,k}U_{b,k}^{T}}{\sqrt{F}}
\right)
\in\mathbb{R}^{C\times C}.
$$

不设置 Query/Key、引导 MLP 或融合门控。时间因子和空间因子各用一次线性映射：

$$
T_{b,k,c}
=
\operatorname{Softplus}
\left(W_tU_{b,k,c}+b_t\right)
\in\mathbb{R}^{D_i},
$$

$$
S_{b,k,c}
=
\operatorname{Softplus}
\left(W_sA_{b,k,c,:}+b_s\right)
\in\mathbb{R}^{D_i}.
$$

两个正向量直接逐元素相乘得到全局 Mamba 的 `Delta`：

$$
\boxed{
\Delta'_{b,k,c}=T_{b,k,c}\odot S_{b,k,c}
}.
$$

## 7. Global Mamba

对每个通道，沿着 `K` 个 Chunk 扫描长度为 `F` 的特征：

$$
\tilde u_k=\operatorname{RMSNorm}(U_{b,k,c}),
\qquad [x_g,z_g]=W^{global}_{in}\tilde u_k,
$$

$$
x_c=\operatorname{SiLU}\bigl(\operatorname{DWConv}_{causal}(x_g)\bigr),
\qquad [B_k,C_k]=W_{BC}x_c,
$$

$$
\bar A_k=\exp(\Delta'_kA),\qquad
\bar B_k=\Delta'_kB_k,
$$

$$
h_k=\bar A_k\odot h_{k-1}+\bar B_k\odot x_{c,k},
\qquad h_{-1}=0,
$$

$$
V_{b,k,c}
=
U_{b,k,c}
+W_{out}\left[
\left(C_k^\top h_k+D\odot x_{c,k}\right)
\odot\operatorname{SiLU}(z_{g,k})
\right].
$$

## 8. 池化与分类

先沿 Chunk 维平均：

$$
V_c=\frac{1}{K}\sum_{k=1}^{K}V_{b,k,c}
\in\mathbb{R}^{B\times C\times F}.
$$

再沿通道维平均：

$$
v=\frac{1}{C}\sum_{c=1}^{C}V_c
\in\mathbb{R}^{B\times F}.
$$

最后通过 LayerNorm 和两层 MLP：

$$
\hat y
=
W_2\operatorname{GELU}
\left(W_1\operatorname{LayerNorm}(v)+b_1\right)+b_2.
$$

## 9. 通过 Chunk 划分控制 Global Mamba

Global Mamba 的直接输入宽度是：

$$
F=\left\lceil\frac{L}{s_t}\right\rceil d.
$$

由于 Global Mamba 的输入和输出投影规模都与 `F^2` 成正比，增大 `chunk_size` 会快速增加参数。
减小 `chunk_size` 会增大扫描长度 `K`，但可以显著降低宽度和参数量。

CHB-MIT 默认配置：

```text
T=512, patch_length=32, patch_stride=32, d_model=32,
temporal_stride=2, expand=2
```

| `chunk_size` | `K` | `L'` | `F` | `d_inner` | Global 参数 | 全模型参数 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 8 | 1 | 32 | 64 | 9,632 | 26,434 |
| **4** | **4** | **2** | **64** | **128** | **31,552** | **57,890** |
| 8 | 2 | 4 | 128 | 256 | 112,256 | 169,954 |

默认 `chunk_size=4`：每个 Chunk 约 1 秒，`K=4`，Global 宽度为 64，内层宽度为 128，兼顾时间分辨率
和参数规模。

## 10. 并行扫描与代码映射

`PScan` 适配自 `D:/PythonProject/clone/mamba/mamba_scan.py`，实现递推：

$$
h_t=a_t h_{t-1}+x_t
$$

的前向与反向并行扫描。

| 模块 | 文件 | 说明 |
|---|---|---|
| `PScan` | `chunk_mamba/pscan.py` | 可微并行前缀扫描 |
| `selective_scan` | `chunk_mamba/mamba.py` | 选择性状态空间扫描 |
| `LocalMambaBlock` | `chunk_mamba/mamba.py` | Chunk 内局部 Mamba |
| `GlobalMambaBlock` | `chunk_mamba/mamba.py` | 接收乘法 Delta 的全局 Mamba |
| `PatchEmbedding` | `chunk_mamba/model.py` | 每通道独立 CNN Patch 分词 |
| `CausalTemporalCNN` | `chunk_mamba/model.py` | 因果时间下采样 |
| `MultiplicativeDeltaModulator` | `chunk_mamba/model.py` | 动态邻接与乘法 Delta |
| `ChunkMamba` | `chunk_mamba/model.py` | 完整分类模型 |
