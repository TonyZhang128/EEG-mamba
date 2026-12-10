# M-006：EEGMamba 预训练基础模型基线

状态：实现中（移植、权重载入与 Smoke 已验证；正式实验未运行）。关联问题：RQ-003。外部来源：[wjq-learning/EEGMamba](https://github.com/wjq-learning/EEGMamba)（MIT），论文 [EEGMamba: An EEG foundation model with Mamba](https://doi.org/10.1016/j.neunet.2025.107816)，Neural Networks 2025；权重 [weighting666/EEGMamba](https://huggingface.co/weighting666/EEGMamba)。

## 算法动机

EEGMamba 是在大规模多数据集 EEG 上预训练的 Mamba2 基础模型。与从零训练的小型基线相比，它可以检验“预训练表示能否缩小 DEAP 上的泛化差距”。本仓库把它作为 DEAP 基准协议 v2.2（BP-001）的 Raw EEG 基线，而不是把论文的下游数值当作 DEAP 结果：论文未报告 DEAP，且预训练语料与 DEAP 的采集、通道和采样率均不同。

## 数学原理

1. Patch embedding。每个 200 点（200 Hz 下 1 s）patch 同时送入两条支路：
   - 时域：`Conv2d(1→25, kernel=(1,49), stride=(1,25), padding=(0,24))`、GroupNorm、GELU，把 200 点映射为 25×8 后展平成 200 维；
   - 频域：`|rfft(x)|`（101 个频点）经 `Linear(101→200)`；
   - 两者相加后叠加分组 `Conv2d(200→200, kernel=7×7, padding=3)` 的位置编码。
2. 编码器。`(通道数 × patch 数)` 个 token 进入 12 层 Mamba2 block。每层为 pre-norm RMSNorm + Mamba2 mixer + 残差；层与层之间对完整 token 序列做一次 flip（CBraMod 的 criss-cross 结构），最后接 RMSNorm。
3. Mamba2 mixer。输入 `u` 经 `in_proj` 得到 `(z, x, B, C, dt)`，`xBC` 经 causal depthwise `Conv1d(kernel=4)`、SiLU 和 SSM：
   `h_t = exp(Δ_t A) h_{t-1} + Δ_t B_t x_t`，`y_t = C_t h_t + D ⊙ x_t`，
   随后 `y = RMSNorm(y) ⊙ SiLU(z)`，再经 `out_proj`。`Δ_t = softplus(dt_t + dt_bias)`，`A = -exp(A_log)`，每个 head 独立标量 `A`。
4. Chunked SSD。把序列切成固定长度块，块内用 `L[s,t] = exp(Σ_{j=t+1..s} a_j)` 的下三角矩阵做一次 batched matmul，块间只递推状态，避免逐时刻循环。块长不改变数学结果，只影响内存和速度。

## 模型架构

- 输入：DEAP 基准协议的整试次 Raw EEG `(B, 32, 7680)`（60 s @128 Hz），模型内部线性插值到 200 Hz（12000 点），切成 60 个 200 点 patch。
- token 序列：`B × (32 × 60) = 1920` 个 200 维 token；12 层、8 个 head、head dim 50、d_state 64、d_conv 4。
- 输出：对通道与 patch 维度取平均，`Linear(200→2)` 得到 logits。该头对应发布代码的 `avgpooling_patch_reps`。
- 参数量：3,277,645（backbone 3,277,243 + 分类头 402）。

## 实现细节

- 模型：`src/common/models/eegmamba.py`，在 `src/tasks/emotion/models/deap_baselines.py` 注册为 `RAW_MODELS["eegmamba"]`。Mamba2、RMSNorm、SSD 均为纯 PyTorch 实现，不依赖 `mamba_ssm` 的 CUDA/Triton kernel，因此可在 CUDA、MPS 和 CPU 上运行。上游许可见 `src/third_party/EEGMamba.LICENSE`。
- 权重：`tools/cross_task/fetch_eegmamba_weights.py` 从 Hugging Face 下载并校验 SHA-256 `b452bb29…916f4fe`，默认保存到 `data/pretrained/eegmamba/pretrained_EEGMamba.pth`（Git 忽略）。`EEGModuleMixin` 包装后以 `strict=True` 载入 117 个张量；发布 `proj_out` 在微调时按上游做法替换为 `Identity`。
- 训练：复用 DEAP 基准协议的 `fit_candidate`。实验级配置为 AdamW、统一 lr 1e-4、weight decay 5e-2、batch 8、梯度裁剪 1.0、30 epoch 上限。与发布微调脚本的差异：发布脚本对 backbone 与分类头使用 1:5 的学习率、CosineAnnealingLR、label smoothing 0.1 和 50 epoch；本实现使用统一学习率、无调度、无 label smoothing，epoch 上限受 DEAP 基准协议约束。这些差异需在解释结果时保留。
- 数值核对：`tests/tasks/emotion/test_eegmamba.py` 将 chunked SSD 与逐时刻递推比较（最大绝对误差 ≤ 6e-8），并验证不同 chunk 长度输出一致；发布 checkpoint 可严格载入并前向；冻结 backbone 时只有分类头获得梯度。开发中发现最初的 gated RMSNorm 顺序与 `mamba_ssm` 相反（应为先乘 `silu(z)` 再做 RMSNorm），已修正并由单元测试覆盖；修正前的 Smoke Run 保留在 EXP-004 审计记录中。
- 资源：在 Apple M5 MPS 上 batch 8 的前向+反向约 1.5 s/step；CPU 约 3 s/step。Smoke（s01、2 epoch）约 10 s。

## 创新点与局限

- 本文件只做发布模型的移植与协议适配，不声称任何性能改进。
- 128→200 Hz 的内部重采样是为复用发布前端（固定 200 点 patch）而做的工程适配，与 EEGMamba 原生预处理不同；所有下游比较都必须标注这一输入口径。
- 跨被试与整试次输入使模型看到 60 个 patch 的序列，其他 Raw 基线仍为 1 s 窗口。两者输入粒度不同，不能把差异单独归因于预训练。
- 纯 PyTorch SSD 比官方 CUDA kernel 慢；当前配置的参数预算与官方一致，未做效率优化。

## 实验索引

| EXP | 目的 | 记录 |
| --- | --- | --- |
| EXP-004 | 在 DEAP 基准协议 v2.2 的固定划分与种子上评估 EEGMamba，并与 v2.1 基线对照 | [EXP-004](../EXP-004_eegmamba_baseline.md) |
