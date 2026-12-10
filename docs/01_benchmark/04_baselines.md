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

[ICA 方法](../03_Methods_Experiments/cross_task/M-010_multidataset_preprocessing/Method.md) · [纳入门槛与比较方案](../03_Methods_Experiments/cross_task/EXP-035_multidataset_preprocessing_baselines.md)
