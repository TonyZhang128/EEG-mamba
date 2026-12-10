# Benchmark 基线

## 1. DEAP 情绪分类

| 输入 | 形状 | Baseline |
| --- | --- | --- |
| Raw EEG | `(B,32,128)`、float32 | Braindecode EEGNet、EEG Conformer；TSception 期刊版、ACRNN、Conv-LSTM |
| Raw EEG（整试次） | `(B,32,7680)`、float32 | 预训练 EEGMamba（200 Hz 内部重采样、60 个 200 点 patch） |
| Handcrafted Features | `(B,32,5)`、float32 | DGCNN 配 DE、DE-LDS、PSD、PSD-LDS；CDCN 配 DE-LDS；FAT 配 DE-LDS |

Braindecode 1.2.0 与当前 Python 3.10 锁定环境兼容。Raw EEG 模型使用 `EEGModuleMixin` 及 `n_chans`、`n_outputs`、`n_times`、`sfreq` 元数据。TSception 模型内部保留 14 对左右半球通道，其余 Raw EEG 模型使用全部 32 导。特征模型使用 `n_chans` 和 `n_features`，所有分类器返回 `(B,2)` logits。传入交叉熵前保留 logits。DGCNN 保留可学习邻接、2 阶 Chebyshev 项和 LibEER 的参数范数正则。CDCN 在 eval 模式禁用 dropout。Raw EEG 与频带特征的结果分组报告，DE 和 PSD 使用同一架构的 DGCNN 做受控比较。Fusion 为可选研究方向。 [Braindecode 1.2.0](https://github.com/braindecode/braindecode/tree/v1.2.0) · [模型引用](../02_Related_Work.md)

v2.1 新增两个已有模型的适配，不改变任务、数据、划分、预处理或指标。EEG Conformer 使用 Braindecode 1.2.0 实现，输入 1 s、128 点，时域卷积 25 点，池化 25 点/步长 5，得到约 16 个 token，编码器 6 层、10 头。FAT 使用发布架构（40 维嵌入、6 层、8 头、动态图），接入本任务 1 s LibEER DE-LDS 特征，参数量 114,812。FAT 原生的 2 s 窗、非标准五频带与 LDS 预处理另见 [M-005 FAT](../03_Methods_Experiments/emotion/M-005_fat/Method.md)，两种输入不合并报告。

v2.2 新增预训练 EEGMamba 基线，不改变任务、标签、划分、指标与其他模型的预处理。EEGMamba 是整试次级模型：数据配置为该实验单独设置窗口 60 s、步长 60 s，每个 trial 一个样本 `(B,32,7680)`；模型内部线性插值到 200 Hz（12000 点），切成 60 个 200 点 patch，即 1920 个 token，经 12 层含 criss-cross flip 的 Mamba2 编码器，对通道与 patch 平均后线性分类。checkpoint 来自 `weighting666/EEGMamba`，逐键严格载入。其他 Raw 基线仍使用 1 s 窗口。该配置的选模、训练上限与其他配置一致，训练超参取发布微调脚本的 lr 1e-4、weight decay 5e-2，batch 8；发布脚本的 1:5 分模块学习率、CosineAnnealingLR 与 label smoothing 0.1 未启用。详见 [M-006 EEGMamba](../03_Methods_Experiments/emotion/M-006_eegmamba/Method.md) 与 [EXP-004 EEGMamba 基线](../03_Methods_Experiments/emotion/EXP-004_eegmamba_baseline.md)。

[有效配置](../../configs/emotion/deap.yaml) · [模型实现](../../src/tasks/emotion/models/deap_baselines.py) · [评估入口](../../scripts/emotion/evaluate_deap_baselines.py) · [训练与选模](03_1_emotion.md#3-基线训练与选模) · [划分与预处理](02_splits_preprocessing.md#1-deap)

## 2. 多数据集经典基线

| 基线 | 特征、输入与分类器 | 适用范围 |
| --- | --- | --- |
| B1 | 每窗 $C\times T$，Welch log band power + Hjorth，A0–A2 为 $8C$、A3 为 $7C$，接 LinearSVC | CHB-MIT、HMC、BCI 2a、BCI 2b、CUCOVID、NMT |
| B1a | 仅 5 个 Welch log band power，展平为 $5C$，接同一 LinearSVC | 同 B1；BCI 正式 LOSO 入口只产出 B1、B3 结果，但全量特征含 B1a |
| B2 | 逐记录 ICA 消融，在 A2 与 ICA 的有效窗交集上重算；可复用 B1 的 A2 模型 | 通过 G3 的数据集；见下文 |
| B3 | 每窗 Ledoit–Wolf 协方差，训练折拟合 Riemannian 切线空间，用 $C(C+1)/2$ 个坐标接 LinearSVC | BCI 2a、2b |

### 2.1 特征公式与拟合范围

B1/B1a 使用 SciPy Welch 默认窗，`nperseg=min(256,T)`、重叠点数 `nperseg//2`。五频带边界为 0.5、4、8、14、30、45 Hz。每带取频率 $f\in[l_b,h_b)$ 的 bin，令 $\overline P_b$ 为这些 bin 的 PSD 均值。该频带特征为 $\log_{10}\max(\overline P_b,10^{-30})$。DEAP 单独使用其任务的频带及 PSD 定义。

设 $v_0=\operatorname{Var}(x)$、$v_1=\operatorname{Var}(\Delta x)$、$v_2=\operatorname{Var}(\Delta^2x)$，其中方差在窗内取总体方差，$\epsilon=10^{-12}$。Hjorth activity、mobility、complexity 分别为

$$
 A=v_0,\qquad M=\sqrt{\frac{v_1}{\max(v_0,\epsilon)}},\qquad
 C_H=\frac{\sqrt{v_2/\max(v_1,\epsilon)}}{\max(M,\epsilon)}.
$$

A0–A2 使用三个 Hjorth 参数。A3 逐窗 z-score 后，非平直通道的 activity 约为 1，因此 B1 的 A3 特征排除 activity，只保留 mobility 和 complexity。

B3 的协方差采用 Ledoit–Wolf 收缩，形如 $\Sigma_{\lambda}=(1-\lambda)\Sigma+\lambda\,\operatorname{tr}(\Sigma)I/C$。PyRiemann 使用训练折的 Riemannian 参考矩阵 $G$，在 $\log(G^{-1/2}\Sigma_{\lambda}G^{-1/2})$ 的对称矩阵上向量化（非对角项乘 $\sqrt2$）。

统一流水线将窗特征以 float32 输入，先对各列用训练折中位数填补，再用训练折 `StandardScaler`，最后拟合 `LinearSVC(C=1.0, class_weight='balanced', max_iter=10000)`。CHB 通道级掩码把失效通道特征设为缺失。主矩阵各臂固定同一 $C$，CHB 的 $C\in\{0.1,1,10\}$ 敏感性只用训练和验证，单独报告。测试读取同一折训练好的变换及分类器；临床二分类使用 `decision_function`，CHB、HMC、BCI 按窗预测评价。B1/B1a 及各臂共享候选窗。主结果在 A3 有效窗口交集比较，另按协议报告每臂全集。

[Welch 与 Hjorth](../../src/common/features/bandpower.py) · [协方差和切线空间](../../src/common/features/riemannian.py) · [LinearSVC 流水线](../../src/common/baselines/linear_svc.py) · [正式 holdout／LOSO](../../scripts/cross_task/multidataset_formal_train.py) · [CHB 正式 CV](../../scripts/seizure/chbmit_cv_train.py)

### 2.2 ICA 纳入门槛

B2 按记录拟合 ICA，记录不跨 split。G3 要求 ICA 单数据集总耗时 ≤ 2 h、ICLabel 剔除率合理，且 CHB 必须检查发作窗在处理前后的变化可接受。通过后才用 A2 与 ICA 有效窗口交集评价并记录剔除率。当前正式 A0–A3 矩阵与该条件性消融分列。

[ICA 算法与掩码规则](02_splits_preprocessing.md#2-多数据集波形与产物) · [逐任务实验记录](../03_Methods_Experiments/)

## 3. 外部 EEG+Mamba 基线

RQ-006 使用已发表、有可核验官方仓库的外部 EEG+Mamba 方法作为基线；本地简化实现不再作为主基线。外部方法只允许在**输入适配层**改动：重采样、通道选择/映射、补零/裁剪、方法自身规定的归一化、分类头维度。不得改动 split、窗口定义、测试集使用规则，也不得在测试集上调参。

| 方法 | 发表 | 任务 | 本地数据集 | 代码 / 权重 | 输入契约 | 适配工作 |
| --- | --- | --- | --- | --- | --- | --- |
| EEG-ConvMamba（RW-011） | BSPC 2026 | 运动想象 | BCI 2a、2b | [代码](https://github.com/Jianxi-Huang/EEG-ConvMamba)，无权重 | 22 导 × 1000 点 @250 Hz，4 类，subject-dependent | 128 Hz 重采样到 250 Hz；2b 改 3 导/2 类头；LOSO 外层包装；依赖 `mamba_ssm` |
| EvoBrain（RW-012） | NeurIPS 2025 Spotlight | 癫痫检测/预测 | CHB-MIT | [代码](https://github.com/Kotoge/EvoBrain)，无权重 | 19 节点、200 Hz、FFT 特征 `input_dim=100` | 公共仓库缺 `data/dataloader_chb.py`，需补 CHB loader；18 双极导联映射/补齐到 19 节点；重采样到 200 Hz；依赖 `mamba_ssm` |
| FEMBA（RW-008） | EMBC 2025 | EEG 基础模型 | HMC、CUCOVID、NMT、BCI | [代码](https://github.com/pulp-bio/BioFoundation) + [权重](https://huggingface.co/PulpBio/FEMBA) | 默认 22 导 × 1280 点 @256 Hz、5 s；支持替代蒙太奇/窗长 | 重采样到 256 Hz，补/裁到 5 s；写 HDF5 适配器；先 frozen probe，再 fine-tune；依赖 `mamba_ssm` |
| LuMamba（RW-009） | EUSIPCO 2026 | EEG 基础模型 | 六任务 | [代码](https://github.com/pulp-bio/BioFoundation) + [权重](https://huggingface.co/PulpBio/LuMamba) | 128 slices、拓扑不变编码 | 与 FEMBA 共用 BioFoundation 适配器；先 frozen probe；依赖 `mamba_ssm` |
| SAMBA（RW-010） | NeurReps 2026 | 长上下文 EEG 基础模型 | 六任务，尤其 HMC 30 s | [代码](https://github.com/Jiazhen-Hong/SAMBA) + [权重](https://huggingface.co/Dcode-AI/SAMBA-2s) | `signals [B,C,T]` + `positions [C,3]`，可变 C/T | 为每个数据集提供 10–20 电极 3D 坐标；frozen probe；released checkpoint 走 Mamba-2 fused path，需 `mamba_ssm` |
| EEGMamba（本地参照，RW-006） | Neural Networks 2025 | EEG 基础模型 | 六任务 | [代码](https://github.com/wjq-learning/EEGMamba) + [权重](https://huggingface.co/weighting666/EEGMamba) | 200 Hz、200 点 patch | 已有 DEAP 集成（[M-006](../03_Methods_Experiments/emotion/M-006_eegmamba/Method.md)）；多数据集需重采样到 200 Hz 并切 patch；作参照，不重复计入“外部新基线” |

不进入本矩阵：MSGM（无训练循环）、EEG-ChiMamba/SWIM/SUMamba（任务不匹配）、Mamba Meets Sleep（非 SOTA、单通道）、SlimSeiz/CFSPMNet/PA-TCNet/NeuroNet（部分实现）、miMamba/BiT-MamSleep/BioMamba 等（无代码）。

**两种口径。** 每个方法分别记录：

1. **原生协议**：尽量按作者 README/论文设置跑，用于检查“我们是否把方法跑对”；
2. **本地协议**：同一多数据集划分、窗口与指标，用于与完整预处理 LinearSVC、EEGMamba 比较。

两者分开报告，不混用数字。外部方法的原生结果只主张“本地实测”，不主张复现论文分数。

**选择与停止规则。** 仓库在固定 commit 上无法复现其 README 的最小命令时，记录错误并换下一个候选，不把“跑不通”写成“方法无效”。输入契约无法在不改变划分/窗口的前提下对齐时，该方法标为“不可比”，只报原生协议结果，不进入 H-006/H-007。连续 3 个种子低于多数类基线，按负结果报告，不在 test 上调参。

**阶段门槛。** P0 五个仓库各完成 1 个 batch 的前向/反向冒烟，记录依赖、CUDA/triton 状态、输入形状和峰值显存，至少 3/5 通过；P1 任务匹配方法至少各完成一个被试/病人的端到端 Run；P2 至少两个 foundation 模型在 ≥4 个任务上产出 frozen probe 指标；P3 扩到全折正式 Run。每阶段都要求划分快照、有效配置、泄漏审计、逐被试/逐折指标与预测，test 只评价一次。

**权重与许可证。** 本地文件、SHA-256、上游版本与许可证见[工程手册第 11 节](../05_Engineering_Runbook.md#11-外部基线权重与许可证)。权重不提交仓库，不随仓库分发。

逐任务计划与状态见各任务目录：CHB-MIT [EXP-043](../03_Methods_Experiments/seizure/EXP-043_chbmit_external_baselines.md)，HMC [EXP-044](../03_Methods_Experiments/sleep/EXP-044_hmc_external_baselines.md)，BCI 2a [EXP-045](../03_Methods_Experiments/motor_imagery/EXP-045_bci2a_external_baselines.md)，BCI 2b [EXP-046](../03_Methods_Experiments/motor_imagery/EXP-046_bci2b_external_baselines.md)，CUCOVID [EXP-047](../03_Methods_Experiments/clinical_binary/EXP-047_cucovid_external_baselines.md)，NMT [EXP-048](../03_Methods_Experiments/clinical_binary/EXP-048_nmt_external_baselines.md)。
