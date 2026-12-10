# Related Work

按研究方向分类。只录入可核实文献；未核实条目在 TODO 中标记，不虚构引用或数值。每条先列题名、来源与链接，再用中文概述方法与核心贡献；数据、结果出处、许可、局限与关联 RQ 附在其后。

## 1. 数据集论文

本节记录当前 benchmark 七个数据集的数据论文；模型文献见后续方向。

### RW-001 · DEAP

**DEAP: A Database for Emotion Analysis using Physiological Signals** · IEEE Transactions on Affective Computing 3(1):18–31, 2012 · [DOI](https://doi.org/10.1109/T-AFFC.2011.15)

32 名被试观看 40 段音乐视频，记录 32 导 EEG 与 8 导外周生理信号，采集 valence/arousal/dominance/liking 自评。核心贡献：
1. 同时提供 EEG、外周生理与面部视频的多模态情绪数据。

- **数据**：32 名被试 × 40 个 trial；本项目只使用 32 导 EEG，128 Hz、1 s 窗。数据集描述与统计见原文，本项目未复制其数值。
- **许可**：仅学术研究 EULA，限制再分发。
- **局限**：样本量小、单会话、实验室诱发情绪；跨被试泛化困难。
- **关联**：RQ-001。

---

### RW-039 · CHB-MIT

**CHB-MIT Scalp EEG Database** · PhysioNet, 2010 · [数据集 DOI](https://doi.org/10.13026/C2K01R) · [PhysioNet](https://physionet.org/content/chbmit/1.0.0/) · [原始文献](http://hdl.handle.net/1721.1/54669)

儿童医院 Boston 采集的难治性癫痫患者长程头皮 EEG，含专家标注的发作起止；原始文献为 Shoeb 的 MIT 博士论文。核心贡献：
1. 提供带发作标注的连续长程 EEG，成为癫痫检测的常用公开基准。

- **数据**：本项目使用 22 人 Primary 队列、18 导共同双极，256→128 Hz 重采样；chb09 因通道级规则归档 Exploratory。
- **许可**：ODC-By 1.0。
- **关联**：`chbmit`（癫痫检测，§3）。

---

### RW-040 · HMC

**Haaglanden Medisch Centrum sleep staging database** · PhysioNet, 2022 · PLoS ONE 16(8):e0256111, 2021 · [数据集 DOI](https://doi.org/10.13026/t79q-fr32) · [PhysioNet](https://physionet.org/content/hmc-sleep-staging/1.1/) · [论文](https://doi.org/10.1371/journal.pone.0256111)

151 人整夜多导睡眠记录，含 4 导 EEG，按 30 s epoch 标注 W/N1/N2/N3/R；配套论文用跨数据库验证评估深度学习自动睡眠分期。核心贡献：
1. 提供完整整夜 PSG 与专家分期标注，支持睡眠分期模型训练与跨库验证。

- **数据**：本项目使用 151 人，按 106/22/23 划分；SN032 因 EDF 削顶只保留 97/1188 个 epoch，做纳入/排除敏感性分析。
- **许可**：CC BY 4.0。
- **关联**：`hmc`（睡眠分期，§4）。

---

### RW-041 · BCI Competition IV 2a/2b

**Review of the BCI Competition IV** · Frontiers in Neuroscience 6:55, 2012 · [DOI](https://doi.org/10.3389/fnins.2012.00055) · [BCI Competition IV](http://www.bbci.de/competition/iv/)

BCI Competition IV 的官方综述，描述 2a（9 名被试四类运动想象，22 导 EEG，250 Hz）与 2b（9 名被试二类运动想象，3 导双极 EEG，250 Hz）的采集、范式与评估协议。核心贡献：
1. 统一发布 2a/2b 数据集与官方评估规则，使其成为运动想象解码的常用基准。

- **数据**：本项目分别使用 `bci2a`（22 导）与 `bci2b`（3 导），均按 LOSO 9 折划分并重采样到 128 Hz。
- **许可**：CC BY-ND 4.0；衍生数据再分发需单独核对。
- **关联**：`bci2a`、`bci2b`（运动想象，§5）。

---

### RW-042 · CUCOVID

**A COVID-19 survivors and close contacts EEG dataset** · Research Square 预印本, 2026 · [预印本 DOI](https://doi.org/10.21203/rs.3.rs-10286038/v1) · [OpenNeuro](https://openneuro.org/datasets/ds008082/versions/1.0.0) · [数据集 DOI](https://doi.org/10.18112/openneuro.ds008082.v1.0.0)

古巴神经科学中心采集的 COVID-19 康复者与密切接触者静息态 EEG，10-20 蒙太奇，BIDS 格式。核心贡献：
1. 提供同一采集流程下的 COVID-19 康复者与健康对照静息态 EEG，用于二分类评估。

- **数据**：本项目只取无光刺激闭眼静息段，可评价 170 人（87 COVID / 83 control），21 导、200→128 Hz、4 s/2 s 窗；正式结论按 exploratory 报告。
- **许可**：CC0 1.0。
- **关联**：`cucovid`（临床 EEG 二分类，§6）。

---

### RW-043 · NMT

**The NMT Scalp EEG Dataset: An Open-Source Annotated Dataset of Healthy and Pathological EEG Recordings for Predictive Modeling** · Frontiers in Neuroscience 15:755817, 2022 · [DOI](https://doi.org/10.3389/fnins.2021.755817) · [Zenodo 数据](https://zenodo.org/records/10909103)

NUST-MH-TUKL 采集的 2,417 条头皮 EEG（约 625 小时），19 个头皮电极（另加 A1/A2 参考），200 Hz；专家标注为 normal/abnormal（2002/415）。核心贡献：
1. 提供南亚人群的公开正常/异常 EEG 标注语料，用于预测建模与跨库泛化。

- **数据**：本项目 2,417 人（subject 与 recording 1:1），按 1692/363/362 划分；训练集按 recording 分层抽样，窗口上限 100k，200→128 Hz、4 s/2 s 窗。
- **许可**：CC BY 4.0。
- **关联**：`nmt`（临床 EEG 二分类，§6）。

---

## 2. 方向：序列模型

### RW-002 · LSTM

**Long Short-Term Memory** · Neural Computation 9(8):1735–1780, 1997 · [DOI](https://doi.org/10.1162/neco.1997.9.8.1735)

提出门控循环单元，缓解梯度消失。核心创新点：
1. 长程依赖建模的经典循环结构。

- **结果**：方法论文；结果见原文。
- **局限**：逐时刻递推，长序列训练并行度低。
- **关联**：RQ-001。

---

### RW-003 · Mamba

**Mamba: Linear-Time Sequence Modeling with Selective State Spaces** · arXiv:2312.00752（COLM 2024） · [arXiv](https://arxiv.org/abs/2312.00752)

提出输入相关的 selective SSM，配合硬件感知并行扫描。核心创新点：
1. 线性时间、内容感知的序列建模。

- **结果**：语言/音频/DNA 等任务结果见原文；本项目未复现其数值。
- **局限**：官方高效实现依赖 CUDA/triton；纯 PyTorch 实现速度受限。
- **关联**：RQ-001。

---

## 3. 方向：Mamba 与 EEG 基础模型

### RW-006 · EEGMamba

**EEGMamba: An EEG foundation model with Mamba** · Neural Networks, 2025 · [DOI](https://doi.org/10.1016/j.neunet.2025.107816) · [Github](https://github.com/wjq-learning/EEGMamba) · [权重](https://huggingface.co/weighting666/EEGMamba)

200 点 patch 的时域卷积 + FFT 幅值嵌入；12 层 Mamba2 编码器，层间 flip token 序列（criss-cross）；大规模多数据集自监督预训练。核心创新点：
1. 把 Mamba2 与 criss-cross 结构用于 EEG 基础模型，并发布预训练权重。

- **结果**：论文报告 6 个下游数据集的结果；本仓库未核实其中是否包含 DEAP，未复制任何论文数值。
- **局限**：预训练语料与 DEAP 的采集、通道、采样率不同；下游适配依赖 200 Hz/200 点 patch；不同论文的下游划分与指标不可直接比较。
- **关联**：RQ-003；本仓库 M-006。

---

### RW-007 · CBraMod

**CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding** · ICLR 2025 · [OpenReview](https://openreview.net/forum?id=NPNUHgHF2w)

把 EEG 切成通道 × patch token，用双向 criss-cross Transformer 编码并自监督预训练。核心创新点：
1. EEG 基础模型的 criss-cross 表示学习。

- **结果**：结果见原文；本仓库未复现。
- **局限**：EEGMamba 的仓库结构与 criss-cross 序列翻转来自该工作；两者不是同一模型。
- **关联**：RQ-003。

---

## 4. 方向：Mamba 用于 EEG 分类与基础模型（2024–2026）

2026-12-08 核验。本节只记录实际打开过论文页或仓库页的条目；仓库对应关系、许可证与可用性按当日 GitHub API、文件树、README 与 LICENSE 记录。未运行外部仓库，未复现论文数值；RW-006 已记录 EEGMamba，本节不重复。

### 已核验代码仓库、可作为候选 baseline

#### RW-008 · FEMBA

**FEMBA: Efficient and Scalable EEG Analysis with a Bidirectional Mamba Foundation Model** · EMBC 2025 · [DOI](https://doi.org/10.1109/embc58623.2025.11252697) · [arXiv](https://arxiv.org/abs/2502.06438) · [Github](https://github.com/pulp-bio/BioFoundation) · [权重](https://huggingface.co/PulpBio/FEMBA)

双向 Mamba + patch embedding 的自监督 EEG 基础模型，支持 frozen 与 fine-tune。核心创新点：
1. 把双向 SSM 用于跨数据集 EEG 基础模型，并发布多任务权重。

- **结果**：下游 TUAB/TUAR/TUSL 结果见原文；本仓库未复现。
- **局限**：代码 Apache-2.0，权重 CC-BY-ND-4.0（禁止衍生）；依赖固定 patch 与采样率；论文数据集与本地六任务不同。
- **关联**：RQ-006。

---

#### RW-009 · LuMamba

**LuMamba: Latent Unified Mamba for Electrode Topology-Invariant and Efficient EEG Modeling** · arXiv:2603.19100，EUSIPCO 2026 · [arXiv](https://arxiv.org/abs/2603.19100) · [Github](https://github.com/pulp-bio/BioFoundation) · [权重](https://huggingface.co/PulpBio/LuMamba)

电极拓扑不变的隐空间编码 + 双向 Mamba；约 4.6M 参数。核心创新点：
1. 让同一模型适配不同导联布局，降低跨数据集迁移成本。

- **结果**：结果见原文；本仓库未复现。
- **局限**：与 FEMBA 同仓库；权重 CC-BY-ND-4.0；需按其数据契约切 patch。
- **关联**：RQ-006。

---

#### RW-010 · SAMBA

**SAMBA: Toward an EEG Foundation Model via Differential Mamba and Coordinate-Driven Spatial Embedding** · arXiv:2511.18571，NeurReps 2026 · [arXiv](https://arxiv.org/abs/2511.18571) · [Github](https://github.com/Jiazhen-Hong/SAMBA) · [权重](https://huggingface.co/Dcode-AI/SAMBA-2s)

U 形编码器-解码器 + 多头部差分 Mamba + 3D 坐标空间嵌入；长序列自监督。核心创新点：
1. 面向长时 EEG 的线性复杂度基础模型，支持异构导联。

- **结果**：13 个数据集结果见原文；本仓库未复现。
- **局限**：仓库无 LICENSE；权重无明确许可证；长上下文预训练，短窗任务需适配。
- **关联**：RQ-006。

---

#### RW-011 · EEG-ConvMamba

**EEG-ConvMamba: Motor imagery EEG decoding and visualization via convolutional neural networks and Mamba** · Biomedical Signal Processing and Control, 2026 · [DOI](https://doi.org/10.1016/j.bspc.2026.110357) · [Github](https://github.com/Jianxi-Huang/EEG-ConvMamba)

多分支 CNN 前端 + Mamba 长程建模 + Smooth Grad-CAM，面向运动想象解码与可视化。核心创新点：
1. 卷积局部特征与 Mamba 全局扫描结合，面向运动想象。

- **结果**：作者报告 BCI-IV-2a 80.06%、High-Gamma 97.09%、OpenBMI 72.26%（subject-dependent）；本仓库未复现。
- **局限**：无 LICENSE、无权重；依赖 mamba-ssm/causal-conv1d；2a 原生 250 Hz/22 导，与本地 128 Hz 契约不同。
- **关联**：RQ-006。

---

#### RW-012 · EvoBrain

**EvoBrain: Dynamic Multi-Channel EEG Graph Modeling for Time-Evolving Brain Networks** · NeurIPS 2025 Spotlight · [arXiv](https://arxiv.org/abs/2509.15857) · [Github](https://github.com/Kotoge/EvoBrain)

动态图 + 双流 Mamba，用于癫痫检测/预测。核心创新点：
1. 把通道图演化与 SSM 结合，面向长时临床 EEG。

- **结果**：TUSZ 检测/预测结果见原文；本仓库未复现。
- **局限**：MIT；数据用 TUSZ v1.5.2（已停发）；图构建依赖 19 导与固定预处理；无权重。
- **关联**：RQ-006。

---

#### RW-013 · EEG-Mamba-S

**EEG-Mamba-S: A Lightweight State-Space Model for Few-Channel Wearable Seizure Prediction**（仓库自述，未找到论文/DOI） · 2026 · [Github](https://github.com/majoanne/EEG-Mamba-S)

4 层 Mamba（d_model 200）+ Focal Loss + 随机欠采样；2 通道 30 s。核心创新点：
1. 面向可穿戴少通道癫痫预测的轻量 SSM。

- **结果**：作者报告 SeizeIT2 ROC-AUC 0.9020 ± 0.0067；CHB-MIT 结果见仓库表；本仓库未复现。
- **局限**：无同行评议、无 LICENSE；2 通道双极输入，与本地 CHB 18 导不同；仓库 0★，未独立验证。
- **关联**：RQ-006。

---

#### RW-014 · MSGM

**MSGM: a multi-scale spatiotemporal graph Mamba for EEG emotion recognition** · Frontiers in Neuroscience, 2026 · [DOI](https://doi.org/10.3389/fnins.2026.1665145) · [Github](https://github.com/hanwenliu6825/MSGM)

多窗 rPSD + PCC/曼哈顿/高斯空间先验 + ChebyNet + MSST-Mamba。核心创新点：
1. 多尺度时空图与 Mamba 融合，面向情绪识别。

- **结果**：结果见原文；本仓库未复现。
- **局限**：MIT；仓库只有模型、预处理与 smoke forward，无训练循环；SEED/FACED 62/32 导蒙太奇。
- **关联**：RQ-006。

---

#### RW-015 · EEG-ChiMamba

**EEG-ChiMamba: Towards a Robust Mamba-Based Architecture for Dementia Detection from Resting State Electroencephalography** · bioRxiv 2026 · [DOI](https://doi.org/10.64898/2026.03.23.713697) · [Github](https://github.com/HealthX-Lab/EEG-ChiMamba)

通道解耦 Mamba + 静息态 EEG 分类。核心创新点：
1. 面向痴呆检测的通道解耦 SSM。

- **结果**：结果见预印本；本仓库未复现。
- **局限**：Apache-2.0；需外部 CAUEEG 数据；任务与本地六任务不同。
- **关联**：RQ-006。

---

#### RW-016 · SWIM

**SWIM: Short-Window CNN Integrated with Mamba for EEG-Based Auditory Spatial Attention Decoding** · SLT 2024 · [arXiv](https://arxiv.org/abs/2409.19884) · [Github](https://github.com/windowso/SWIM-ASAD)

短窗 CNN + Mamba 序列建模。核心创新点：
1. 把长程依赖引入听觉空间注意解码。

- **结果**：作者报告 KUL LOSO 86.2%；本仓库未复现。
- **局限**：MIT；KUL 64 导数据；任务与本地六任务不同；无权重。
- **关联**：RQ-006。

---

#### RW-017 · Mamba Meets Sleep

**Mamba Meets Sleep: Do State Space Models Outperform CNNs for EEG Classification?** · IICAI 2026 · [DOI](https://doi.org/10.1109/iicai70155.2026.11620774) · [Github](https://github.com/mostafamehrabii/sleep-stage-classification)

15 个模型系统对比；Mamba small/base 用于单通道睡眠分期。核心创新点：
1. 在同一 LOSO 协议下比较 SSM 与 CNN。

- **结果**：作者报告 Sleep-EDF LOSO：Mamba Base 93.32%±3.01%，ResNet8 93.20%±2.47%；本仓库未复现。
- **局限**：MIT；单通道 Sleep-EDF；仓库仅 5 个 py、0★；任务与 HMC 4 导 30 s 不同。
- **关联**：RQ-006。

---

#### RW-018 · SUMamba

**SUMamba: A Mamba-based deep learning model with multi-scale feature fusion for SSVEP classification** · Biomedical Signal Processing and Control, 2026 · [DOI](https://doi.org/10.1016/j.bspc.2025.108376) · [Github](https://github.com/dlyres/SUMamba)

多尺度特征融合 + Mamba，用于 SSVEP。核心创新点：
1. 把 SSM 用于 SSVEP 分类。

- **结果**：结果见原文；本仓库未复现。
- **局限**：无 LICENSE；README 为空，仓库与论文的对应关系待核实；SSVEP 任务与本地六任务不同。
- **关联**：RQ-006。

---

#### RW-019 · SMEEG

**SMEEG: Spectral Mamba-Driven EEG Temporal and Frequency Representation Learning** · IJCNN 2026 · [DOI](https://doi.org/10.1109/ijcnn69854.2026.11729686) · [Github](https://github.com/huaidan666/SMEEG)

频谱 Mamba + 时频联合表示的自监督学习。核心创新点：
1. 在频域引入 SSM 的 EEG 表示学习。

- **结果**：结果见原文；本仓库未复现。
- **局限**：无 LICENSE；README 仅两行，对应关系待核实；无权重。
- **关联**：RQ-006。

---

### 部分实现：代码存在，但不能直接作为端到端 baseline

#### RW-020 · SlimSeiz

**SlimSeiz: Efficient Channel-Adaptive Seizure Prediction Using a Mamba-Enhanced Network** · arXiv:2410.09998 · [arXiv](https://arxiv.org/abs/2410.09998) · [Github](https://github.com/guoruilu/SlimSeiz)

方法：自适应通道选择 + Mamba 增强网络，任务为癫痫预测。

- **可用性问题**：仅 4 个 notebook，无训练脚本；数据在个人 OneDrive 链接；无 LICENSE。
- **关联**：RQ-006。

---

#### RW-021 · CFSPMNet

**CFSPMNet: Cross-subject Fourier-guided Spatial-Patch Mamba Network for EEG Motor Imagery Decoding in Stroke Patients** · arXiv:2605.10111 · [arXiv](https://arxiv.org/abs/2605.10111) · [Github](https://github.com/wxk1224/CFSPMNet)

方法：Fourier 引导空间 patch + Mamba，任务为卒中患者跨被试运动想象。

- **可用性问题**：仓库仅模型两个文件，无训练/数据管线；无 LICENSE。
- **关联**：RQ-006。

---

#### RW-022 · PA-TCNet

**PA-TCNet: Pathology-Aware Temporal Calibration with Physiology-Guided Target Refinement for Cross-Subject Motor Imagery EEG Decoding in Stroke Patients** · arXiv:2604.16554 · [arXiv](https://arxiv.org/abs/2604.16554) · [Github](https://github.com/wxk1224/PA-TCNet)

方法：病理感知时间校准 + 生理引导目标细化；含 Mamba/SSM 组件。任务为卒中患者跨被试运动想象。

- **可用性问题**：有 `Model/train.py`，但缺完整数据准备与评估；无 LICENSE。
- **关联**：RQ-006。

---

#### RW-023 · NeuroNet

**NeuroNet: A Novel Hybrid Self-Supervised Learning Framework for Sleep Stage Classification Using Single-Channel EEG** · IEEE TNNLS · [Github](https://github.com/dlcjfgmlnasa/NeuroNet)

方法：对比学习 + 掩码预测 + Mamba 时间上下文模块，任务为单通道睡眠分期。

- **可用性问题**：README 标 “Full code coming soon”，当前不完整；Apache-2.0。
- **关联**：RQ-006。

---

#### RW-024 · BiSTS-Mamba

**BiSTS-Mamba: Bidirectional Spatial-Temporal-Spectral Mamba for Multimodal Brain Decoding**（仓库自述） · [Github](https://github.com/zhongruizhe123/BiSTS-Mamba)

方法：双向时空谱 Mamba，融合 EEG 与 fMRI。

- **可用性问题**：EEG+fMRI，与本地任务不符；无 LICENSE、无权重。
- **关联**：RQ-006。

---

### 未找到可核验仓库：保留为候选，不作为 baseline

“未找到”指本轮未找到可核验仓库，不等于作者没有公开代码。

#### RW-025 · EEGMamba（双向 SSM + MoE）

**EEGMamba: Bidirectional State Space Model with Mixture of Experts for EEG Multi-task Classification** · arXiv:2407.20254 · [arXiv](https://arxiv.org/abs/2407.20254)

双向 SSM + 任务感知 MoE，用于多任务 EEG 分类。**代码状态**：官方代码标注 “coming soon”；只有第三方 CHB-MIT 重实现（[askmy-stack/eeg-seizure-detection](https://github.com/askmy-stack/eeg-seizure-detection)），未独立验证。**关联**：RQ-006。

---

#### RW-026 · Mentality

**Mentality: A Mamba-based Approach towards Foundation Models for EEG** · arXiv:2509.02746 · [arXiv](https://arxiv.org/abs/2509.02746)

Mamba 编码器-解码器，在 TUSZ 上做自监督重建。**代码状态**：未找到。**关联**：RQ-006。

---

#### RW-027 · CaMBRAIN

**CaMBRAIN: Real-time, Continuous EEG Inference with Causal State Space Models** · arXiv:2605.28792 · [arXiv](https://arxiv.org/abs/2605.28792)

因果 SSM，面向连续 EEG 推理。**代码状态**：未找到。**关联**：RQ-006。

---

#### RW-028 · FA-STTM

**FA-STTM: A Hybrid Transformer-Mamba Network for Motor Imagery EEG Classification** · Neurocomputing, 2026

Transformer + Mamba 混合，运动想象分类。**代码状态**：未找到。**关联**：RQ-006。

---

#### RW-029 · miMamba

**miMamba: EEG-Based Emotion Recognition With Multi-Scale Inverted Mamba Models** · IEEE TAFFC, 2025

多尺度倒置 Mamba，在 DEAP/DREAMER/SEED 上做情绪识别。**代码状态**：未找到官方仓库。**关联**：RQ-006。

---

#### RW-030 · BiT-MamSleep

**BiT-MamSleep: Bidirectional Temporal Mamba for EEG Sleep Staging** · arXiv:2411.01589 · [arXiv](https://arxiv.org/abs/2411.01589)

TRCNN + 双向 Mamba，睡眠分期。**代码状态**：未找到。**关联**：RQ-006。

---

#### RW-031 · Spatial-Temporal Mamba

**Spatial-Temporal Mamba Network for EEG-based Motor Imagery Classification** · arXiv:2409.09627 · [arXiv](https://arxiv.org/abs/2409.09627)

空间-时间 Mamba，运动想象。**代码状态**：未找到。**关联**：RQ-006。

---

#### RW-032 · BioMamba

**BioMamba: Leveraging Spectro-Temporal Embedding in Bidirectional Mamba for Enhanced Biosignal Classification** · arXiv:2503.11741 · [arXiv](https://arxiv.org/abs/2503.11741)

频谱-时间嵌入 + 双向 Mamba，生理信号分类。**代码状态**：未找到官方仓库。**关联**：RQ-006。

---

#### RW-033 · Cortical-SSM

**Cortical-SSM: A Deep State Space Model for Motor Imagery Decoding from EEG Signals** · arXiv:2510.15371 · [arXiv](https://arxiv.org/abs/2510.15371)

深度 SSM，运动想象。**代码状态**：未找到。**关联**：RQ-006。

---

#### RW-034 · ConvMambaNet

**ConvMambaNet: A Hybrid CNN-Mamba State Space Architecture for Accurate and Real-Time EEG Seizure Detection** · arXiv:2601.13234 · [arXiv](https://arxiv.org/abs/2601.13234)

CNN + Mamba，癫痫检测。**代码状态**：未找到。**关联**：RQ-006。

---

#### RW-035 · GamSleepNet

**GamSleepNet: A Lightweight Automatic Sleep Staging Framework Based on Gabor Feature Extraction and Mamba Sequence Modeling** · Sensors, 2026

Gabor 特征 + Mamba，睡眠分期。**代码状态**：未找到。**关联**：RQ-006。

---

#### RW-036 · MI-Mamba

**MI-Mamba: A hybrid motor imagery electroencephalograph classification model with Mamba's global scanning** · Annals of the New York Academy of Sciences, 2025

单层卷积 + Mamba 全局扫描，运动想象。**代码状态**：未找到。**关联**：RQ-006。

---

#### RW-037 · STHMA

**STHMA: Decoupling Spatio-Temporal Dynamics in EEG via Hybrid State Space Modeling** · Brain Sciences, 2026

Mamba2 解耦时空扫描，情绪识别。**代码状态**：未找到。**关联**：RQ-006。

---

### 相邻路线：不是 Mamba，但常被混入同一列表

#### RW-038 · mdJPT

**mdJPT: Multi-dataset Joint Pre-training of Emotional EEG Enables Generalizable Affective Computing** · NeurIPS 2025

代码模型为 MLLA（Mamba-like Linear Attention），属于线性注意力 Transformer，不是选择性 SSM。**处理**：可作情绪识别的相邻基线；不计入 Mamba baseline。

---

### 代码与权重核验记录

| 仓库 | 对应文献 | 固定 commit（2026-12-08） | 许可证 | 可用性（实际读取范围） | 权重 |
| --- | --- | --- | --- | --- | --- |
| [wjq-learning/EEGMamba](https://github.com/wjq-learning/EEGMamba) | RW-006 | `dbc83fa` | MIT | 预训练、微调、下游评估代码齐全 | HF `weighting666/EEGMamba`，13.3 MB |
| [pulp-bio/BioFoundation](https://github.com/pulp-bio/BioFoundation) | RW-008、RW-009 | `d4484fe` | Apache-2.0 | Lightning + Hydra，数据转换、预训练、微调 | HF FEMBA/LuMamba；权重 CC-BY-ND-4.0 |
| [Jiazhen-Hong/SAMBA](https://github.com/Jiazhen-Hong/SAMBA) | RW-010 | `096c92f` | 未明确 | 19 个 py，训练/评估/测试与脚本 | HF SAMBA-2s/100s；许可未明确 |
| [Jianxi-Huang/EEG-ConvMamba](https://github.com/Jianxi-Huang/EEG-ConvMamba) | RW-011 | `a4448ed` | 未明确 | 28 个 py，数据处理与各数据集训练脚本 | 无 |
| [Kotoge/EvoBrain](https://github.com/Kotoge/EvoBrain) | RW-012 | `f48dbbd` | MIT | 预处理、训练、评估完整 | 无 |
| [majoanne/EEG-Mamba-S](https://github.com/majoanne/EEG-Mamba-S) | RW-013 | `352f5da` | 未明确 | 11 个 py、消融脚本与 `chbmitmodel.pth` | 仓库内 checkpoint，4.3 MB |
| [hanwenliu6825/MSGM](https://github.com/hanwenliu6825/MSGM) | RW-014 | `b0c6472` | MIT | 模型、预处理、configs、smoke forward；无训练循环 | 无 |
| [HealthX-Lab/EEG-ChiMamba](https://github.com/HealthX-Lab/EEG-ChiMamba) | RW-015 | `c65bdbe` | Apache-2.0 | 15 个 py，完整 train/test 脚本 | 无 |
| [windowso/SWIM-ASAD](https://github.com/windowso/SWIM-ASAD) | RW-016 | `7ee39c2` | MIT | 数据准备与三套评估脚本 | 无 |
| [mostafamehrabii/sleep-stage-classification](https://github.com/mostafamehrabii/sleep-stage-classification) | RW-017 | `78a6022` | MIT | 5 个 py，15 模型对比 | 无 |
| [dlyres/SUMamba](https://github.com/dlyres/SUMamba) | RW-018 | `99eeaed` | 未明确 | 33 个 py，交叉验证入口；README 为空 | 无 |
| [huaidan666/SMEEG](https://github.com/huaidan666/SMEEG) | RW-019 | `8172b73` | 未明确 | 13 个 py，训练/评估 | 无 |
| [guoruilu/SlimSeiz](https://github.com/guoruilu/SlimSeiz) | RW-020 | `84b1682` | 未明确 | 仅 4 个 notebook | 无 |
| [wxk1224/CFSPMNet](https://github.com/wxk1224/CFSPMNet) | RW-021 | `92159be` | 未明确 | 仅模型文件 | 无 |
| [wxk1224/PA-TCNet](https://github.com/wxk1224/PA-TCNet) | RW-022 | `a305c4d` | 未明确 | 模型 + `Model/train.py`，缺数据管线 | 无 |
| [dlcjfgmlnasa/NeuroNet](https://github.com/dlcjfgmlnasa/NeuroNet) | RW-023 | `0113750` | Apache-2.0 | 占位，README 标 “Full code coming soon” | 无 |

### 检索记录（2026-12-08）

| 来源 | 查询 | 检查范围 | 主要新线索 |
| --- | --- | --- | --- |
| arXiv API | `all:"EEG" AND all:"Mamba"`，按提交日期降序 | 120 条，逐条看标题/摘要/comment | FEMBA、LuMamba、SAMBA、EvoBrain、MSGM、miMamba、BiT-MamSleep 等 |
| arXiv API | `all:"EEG" AND all:"state space"` | 80 条 | Cortical-SSM、CaMBRAIN、MambaPD、SL-S4Wave |
| Europe PMC | `(mamba) AND (EEG OR electroencephalogram OR electroencephalography)` | 147 条，前 60 条 | MI-Mamba、STHMA、GamSleepNet、EEG-ChiMamba、BiSTS-Mamba |
| GitHub API | 仓库搜索、文件树、README、LICENSE | 约 40 个候选仓库 | 代码可用性、commit、许可证与权重文件 |
| Crossref | 标题/DOI 查询 | 7 篇期刊论文 | 卷期、作者与 DOI 消歧 |
| 网页检索 | 论文标题 + 代码/权重 | 用于发现论文页未列的仓库 | SUMamba、SMEEG、EEG-Mamba-S 等 |

检索边界：未做 IEEE Xplore/CNKI/Google Scholar 全文系统检索；GitHub 只做仓库级搜索，未做代码级搜索；“未找到可核验仓库”不等于作者没有公开代码。所有外部论文数值均为作者报告，未在本仓库复现。

### 与本项目 baseline 选择的关系

- **主基线**：外部已发表 SOTA 实现——EEG-ConvMamba（RW-011，BCI 2a/2b）、EvoBrain（RW-012，CHB-MIT）、FEMBA/LuMamba/SAMBA（RW-008/009/010，foundation frozen probe）。本地 M-011 已放弃，仅保留历史记录。
- **本地参照**：EEGMamba（RW-006）已有 M-006 集成；用于和外部基础模型对照，不重复计入“外部新基线”。
- **任务参照**：EEG-Mamba-S（RW-013，CHB-MIT，无论文）、Mamba Meets Sleep（RW-017，睡眠）、MSGM（RW-014，情绪）；它们的数据契约与本地跨任务 benchmark（历史编号 BP-002）不同，只能作为结构参照，不能直接引用指标。
- **不进入 baseline**：RW-020–RW-024 为部分实现；RW-025–RW-037 未找到可核验仓库；RW-038 不是 Mamba。

## 5. 方向：Transformer 与图注意力用于 EEG 情绪识别

### RW-004 · FAT

**A Novel Fourier Adjacency Transformer for Advanced EEG Emotion Recognition** · MICCAI 2025, LNCS 15971:13–23 · [DOI](https://doi.org/10.1007/978-3-032-05162-2_2) · [arXiv](https://arxiv.org/abs/2503.13465) · [Github](https://github.com/YanhaoHuang23/FAT)

FAL 把 cos/sin 周期分量与线性非周期分量拼接为 Q/K/V；FAA 按头分组并融合可学习通道图。核心创新点：
1. Fourier 周期建模与图注意力的结合。

- **结果**：Table 1：DEAP-Valence 90.10 ± 2.71%、Arousal 89.18 ± 3.50%，标注 10-fold。
- **局限**：论文未给出 DEAP 的窗长、标签边界、标准化与选模细节；发布代码是逐被试 6/4 划分、测试集选模、训练+测试合并标准化、窗口级准确率。90.10% 的完整口径无法仅由论文与代码唯一确定。
- **关联**：RQ-002。

---

### RW-005 · EEG Conformer

**EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization** · IEEE TNSRE 31:710–719, 2023 · [DOI](https://doi.org/10.1109/TNSRE.2022.3230250)

时域-空间卷积 stem + 轻量 Transformer 编码器。核心创新点：
1. 卷积归纳偏置与自注意力的组合。

- **结果**：原论文报告运动想象/BCI 解码结果，不提供 DEAP 情绪分类数值。
- **局限**：不是情绪识别专用模型；窗口长度、通道与任务不同，不能把原论文数值当作 DEAP 参照。
- **关联**：RQ-002。

---

FAT Table 1 的 DEAP-Valence 一列为 KNN 67.40、SVM 65.80、LSTM 74.76、DGCNN 84.69、Conformer 80.71、FAT 90.10，整列都远高于本仓库公平协议下同模型约 0.47–0.55 的 Macro-F1。差距是整列性的；这支持“共同评估协议差异”而非单个模型结构优势的解释。[Table 1](https://arxiv.org/html/2503.13465v1#S3.T1)

## 6. Research Gaps

| 缺口 | 文献证据 | 可验证的问题 | 与本项目关联 | 证据状态 |
| --- | --- | --- | --- | --- |
| 在完全相同的数据划分、预处理与训练预算下，Mamba 与 LSTM 在 DEAP EEG 上的差异缺少本地可复现证据 | RW-002、RW-003；DEAP 相关工作待核实 | Mamba − LSTM 的 macro-F1 配对差值是否显著 | EXP-001 | 待验证 |
| EEG 与外周生理信号的多模态融合在 DEAP 上是否优于 EEG-only | RW-001 提供多模态数据 | 融合后的指标是否稳定优于单模态 | 后续协议版本 | 未开始 |
| 被试内 5 折结果能否推广到跨被试 | RW-001 的单会话结构 | LOSO 下模型性能与方差 | 后续协议版本 | 未开始 |
| 文献报告的 DEAP 90% 与本地约 55% Macro-F1 的差距由哪些协议因素解释 | RW-004 的 90.10%；RW-005 的架构；EXP-002 的 LibEER 复核 | 在同一批被试与 trial 上逐项切换窗口级/试次级、测试集选模、合并标准化、划分规模后，指标差是否可复现 | EXP-003 | 运行中 |

比较实验数值前核对数据版本、划分、预处理与指标。不能将不同基准下的数字直接排名。

## 7. DEAP Benchmark 与 Baseline 复现

LibEER 论文的 Benchmarks 章节给出标准划分、预处理和评价，Library 章节描述读取、特征提取、数据划分与训练模块。仓库采用 Commit `dddff9776dbdae21195fe320dff0a5ba61628a18`。其 README 的方法复现表汇总了不同原始设定，DEAP baseline 以各脚本的数据形状与显式参数为证据。 [Liu H., Yang S., Zhang Y. 等，2025，IEEE Transactions on Affective Computing](https://doi.org/10.1109/TAFFC.2025.3605833) · [论文 III–IV 节](https://arxiv.org/html/2410.09767v3) · [固定代码](https://github.com/XJTU-EEG/LibEER/tree/dddff9776dbdae21195fe320dff0a5ba61628a18)

| 文献及发表信息 | LibEER 的 DEAP 输入和核心方法 | 本仓库实现、差异和来源 |
| --- | --- | --- |
| Lawhern, Solon, Waytowich, Gordon, Hung & Lance，*EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces*，Journal of Neural Engineering，2018 | Raw。DEAP 脚本显式启用 `only_seg`，常用 128 点，也有 512 点示例；时域卷积、深度空间卷积、可分离卷积 | Braindecode 1.2.0 的 EEGNet，统一用 128 点。原论文研究多类 BCI 范式，本文结果不作为 DEAP 数值。 [DOI](https://doi.org/10.1088/1741-2552/aace8c) · [原始代码](https://github.com/vlawhern/arl-eegmodels) · [Braindecode](https://github.com/braindecode/braindecode/blob/v1.2.0/braindecode/models/eegnet.py) · [LibEER 脚本](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/EEGNet_train.py) |
| Ding, Robinson, Zhang, Zeng & Guan，*TSception: Capturing Temporal Dynamics and Spatial Asymmetry From EEG for Emotion Recognition*，IEEE TAFFC，2023 | Raw。128 点；时域多尺度卷积、左右半球空间不对称、三分支融合与全局平均池化 | 适配 LibEER 期刊版，按 14 对电极重排。Braindecode 1.2.0 的内置版本基于 2020 IJCNN 模型，使用展平分类头。 [DOI](https://doi.org/10.1109/TAFFC.2022.3169001) · [作者代码](https://github.com/yi-ding-cs/TSception) · [LibEER 模型](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/TSception.py) · [Braindecode 会议版](https://github.com/braindecode/braindecode/blob/v1.2.0/braindecode/models/tsinception.py) |
| Tao W. 等，*EEG-Based Emotion Recognition via Channel-Wise Attention and Self Attention*，IEEE TAFFC，2023 | Raw。LibEER 脚本从 `(B,C,T)` 转为 `(B,1,T,C)`，通道注意力、CNN、LSTM 和自注意力 | 用公共 Raw 接口接收 `(B,C,T)`。保留 LibEER 窗口内 CNN 输出展平成 LSTM 单步输入的结构，分类末端改为 logits。 [DOI](https://doi.org/10.1109/TAFFC.2020.3025777) · [作者代码](https://github.com/AstoncPou/ACRNN) · [LibEER 模型](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/ACRNN.py) |
| Song T., Zheng W., Song P. & Cui Z.，*EEG Emotion Recognition Using Dynamical Graph Convolutional Neural Networks*，IEEE TAFFC，2020 | 特征。DEAP 示例用 DE-LDS。每电极五频带，训练可学习邻接，经由归一化 Laplacian 和 Chebyshev 图卷积分类 | 复用 LibEER 默认 DEAP 的 order=2 和宽度 128，配置 DE、DE-LDS、PSD、PSD-LDS。 [DOI](https://doi.org/10.1109/TAFFC.2018.2817622) · [LibEER 模型](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/DGCNN.py) |
| Gao, Wang, Yang, Li, Ma & Chen，*A Channel-Fused Dense Convolutional Network for EEG-Based Emotion Recognition*，IEEE TCDS，2021 | 特征。DEAP 示例用 DE-LDS，初始 `1×5` 卷积融合频带，三段 dense 卷积沿电极维映射 | 保留通道融合与 dense block，修正 LibEER 中 eval 时也激活 functional dropout 的行为。LibEER CDCN 源文件顶部误指向 ACRNN，引用以论文 DOI 为准。 [DOI](https://doi.org/10.1109/TCDS.2020.2976112) · [LibEER 模型](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/CDCN.py) |
| Hochreiter & Schmidhuber，*Long Short-Term Memory*，Neural Computation，1997 | Raw。本仓库 M-001 的 Conv1d 前端、LSTM、mean/max pooling 分类器 | 保留现有分类器；v2.0 按 1 s 时窗运行，优化对照单独比较容量与训练设置。 [DOI](https://doi.org/10.1162/neco.1997.9.8.1735) · [M-001](03_Methods_Experiments/emotion/M-001_lstm/Method.md) |

LibEER 的 RGNN、GCBNet、DBN 示例采用 DE-LDS，适合后续增加图模型或传统特征模型对照。RGNN/GCBNet 须核实 DEAP 的电极图和通道常量。HSLT 示例含 DE-LDS、PSD 和 PSD-LDS，额外依赖电极分区。BiDANN 与 R2G-STNN 要求半球/区域与连续特征序列，涉及域对齐的方法还须先定义可见的目标域数据。LibEER 也有 SVM，可用扁平化 DE/PSD 补充浅层对照。当前优先覆盖已有六种模型；这些候选的 DEAP 结果均待运行。 [LibEER 训练入口](https://github.com/XJTU-EEG/LibEER/tree/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER)

### LibEER 其他数据集及获取方式

| 数据集 | 固定版本的入口 | 获取与授权 |
| --- | --- | --- |
| SEED / SEED-IV | `seed_raw`、`seediv_raw` 及官方 DE/PSD 等特征 | SJTU BCMI 官方申请，签署学术用途协议，按授权限制使用和分发。 [申请入口](https://bcmi.sjtu.edu.cn/home/seed/) · [许可](https://bcmi.sjtu.edu.cn/home/seed/resource/license/license.pdf) |
| SEED-V | `seedv_raw` | 同一 SJTU 许可覆盖 SEED-V，申请后获取。 [官方入口](https://bcmi.sjtu.edu.cn/home/seed/seed-v.html) |
| MAHNOB-HCI | `hci` | 官方帐号申请和签署 EULA，限学术用途且限制转发。 [官方入口](https://mahnob-db.eu/hci-tagging/) · [EULA](https://mahnob-db.eu/hci-tagging/media/doc/eula.pdf) |
| DREAMER | `dreamer`，`DREAMER.mat` | Zenodo 文件受限。登录后提交机构、职位、联系方式和用途申请。 [官方记录](https://zenodo.org/records/546113) |
| MPED | `mped_raw`、`mped_feature`、`mped_de_lds` | 作者仓库提供数据说明与许可申请；授权后获取。 [作者入口](https://github.com/Tengfei000/MPED) |
| FACED | `faced_de`、`faced_psd` 及 LDS 版 | 论文声明面向研究公开。Synapse 分发 BDF、预处理和 DE/PSD。下载时核对具体文件的访问条件。 [数据](https://doi.org/10.7303/syn50614194) · [论文](https://doi.org/10.1038/s41597-023-02650-w) |

其他数据集的格式和可访问性以官方页面及固定 Commit 的 loader 为准，当前只接入和读取 DEAP。 [LibEER loader](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/data_utils/load_data.py)

## 8. EXP-002 原文与代码核对

2026-12-01。Zotero 本机 API 查询时连接被拒，在配置所指馆藏用只读 SQLite 核对标题和附件。找到 Apicella 等的综述（条目 D2V73TKY、PDF 附件 8ISG76SH），已读取 PDF 的索引原文；按题名检索未命中 LibEER、TSception 或 DEAP 原始论文。下表针对这些论文使用公开原文。Apicella 等在讨论部分指出 UDA 可在训练时看见目标域无标签数据，其可用性取决于应用；仅在训练被试上拟合的跨被试协议应与这种设置分列。[综述 DOI 及 Discussion 中 DA methods challenges](https://doi.org/10.1016/j.neucom.2024.128354)

| 论文与可核对位置 | 作者原文的 DEAP 数字 | 划分、指标与代码核验 |
| --- | --- | --- |
| Koelstra 等，IEEE TAFFC 2012，§6.1–6.4、Table 7 | EEG 的 Valence ACC/F1 .576/.563，Arousal .620/.583 | 单 trial 特征、朴素贝叶斯，被试内留一 trial，F1 取两类平均。训练试次数、特征选择及聚合均与 DEAP 基准协议不同。本文单列原始研究参照，该分类器在本地的官方代码复现仍为 TODO。[DOI](https://doi.org/10.1109/T-AFFC.2011.15) · [作者接受稿 §6、Table 7](https://archive-ouverte.unige.ch/unige:47405) |
| Liu 等，LibEER，IEEE TAFFC 2025，III-B、III-E、V-B、Tables V/VI | SVM 被试内 V/A F1 .4973/.5331，跨被试 .4849/.5095。EEGNet 对应 .4785/.5326、.4974/.4894；TSception 为 .4733/.5075、.4894/.4556 | 60/20/20 三路，正文固定 seed 2024；SVM 入口对窗口预测计分。被试内与跨被试汇总方式见 EXP-002。论文 Table IV 是按原方法设置重现，用 V/VI 表作为统一协议参照。此次实际重现了 SVM 在四组的均值。V-C 的 seed、选模消融使用 SEED-IV 和 HCI，不能当作 DEAP 的效应量。[DOI](https://doi.org/10.1109/TAFFC.2025.3605833) · [正文与表 V/VI](https://arxiv.org/html/2410.09767v3#S5.T5) · [固定代码](https://github.com/XJTU-EEG/LibEER/tree/dddff9776dbdae21195fe320dff0a5ba61628a18) |
| Ding 等，TSception，IEEE TAFFC 2023，§3、§4 Table III | Valence ACC/F1 59.14%/62.33%，Arousal 61.57%/63.24% | 作者代码按被试对 trial 做 10 折外层划分，裁掉 3 s，按 4 s 分段。外层测试 trial 独立；先展平外层训练窗口再拆 train/val，会让两者共享 trial。代码的 f1_score 默认是正类 F1，Table III 为分段预测。LibEER Table IV 的原报 V/A ACC 排列与 Ding Table III 表头相反；此处按原作者表头。已用作者网络重放本地权重，未重训该论文协议。[DOI](https://doi.org/10.1109/TAFFC.2022.3169001) · [原文 Table III](https://arxiv.org/pdf/2104.02935) · [外层划分与内部验证](https://github.com/yi-ding-cs/TSception/blob/9efd666b618d006e32e6da1d30dbc79b1d190604/code/cross_validation.py#L161) · [指标函数](https://github.com/yi-ding-cs/TSception/blob/9efd666b618d006e32e6da1d30dbc79b1d190604/code/utils.py#L85) |
| Tao 等，ACRNN，IEEE TAFFC，§4.2、Table 5 | V/A Accuracy 93.72%/93.38% | 原文明确对每名被试的 800 个 32×384 窗口混洗后 10 折，来自同一 trial 的样本可以跨折。此数字度量已见 trial 的其他窗口。作者仓库的索引页仍可检索，此次 Git clone 返回 Repository not found，无法核验其当前可运行性。LibEER 重实现另有固定源码。[DOI](https://doi.org/10.1109/TAFFC.2020.3025777) · [原文 §4.2、Table 5](https://renchengsong.github.io/papers/EEG_self_att.pdf) · [作者代码地址](https://github.com/AstoncPou/ACRNN) |
| Lei 等，Impact of Trial-wise and Test Data Leakage，§3–4、Table 2 | 文中举例 Arousal 的一个模型在合并两种泄漏条件时从约 .30 升至 .90 | 三分类、1 s 窗，直接操纵是否混窗及是否接触测试结果。任务、类别数及指标与本项目不同；本地用打乱 trial 标签加 1-NN 独立验证了其中的混窗机制。[原文与 Table 2](https://ceur-ws.org/Vol-4115/paper7.pdf) |

LibEER 的 issue #4 中，提问者报告 DGCNN 用 K-fold 和三路划分得到不同成绩；仓库 owner 明确解释其无独立验证集的 K-fold 取了测试上的最好表现。#13 的 ACRNN 输入表述冲突和低分由提问者报告，本次所取 issue 无回复；#16 讨论部分模型的输入维度报错。以上没有提供一个可用于调高 DEAP 分数的通用修复。[issue #4 与 owner 回复](https://github.com/XJTU-EEG/LibEER/issues/4) · [issue #13](https://github.com/XJTU-EEG/LibEER/issues/13) · [issue #16](https://github.com/XJTU-EEG/LibEER/issues/16) · [官方 preset](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/docs/PresetSetting.md)

### 外部 benchmark 可运行性

下表中的日期是本次检出的 HEAD 提交日期。论文发表日期、文档示例版本与代码日期分别记录。

| 项目、许可、最近提交 | 已运行的部分 | 已发表或已报告的指标与协议差异 |
| --- | --- | --- |
| LibEER，MIT，2026-03-18，dddff977 | 官方 SVM、DE-LDS、split；四组完整 DEAP 本地数据 | 论文 Tables V/VI 的均值复核见上表；跨被试 pooled 窗口 F1 与 DEAP 基准协议的等权被试试次 F1 差异显著可见。[固定代码](https://github.com/XJTU-EEG/LibEER/tree/dddff9776dbdae21195fe320dff0a5ba61628a18) |
| TSception 作者的 DEAP 多模型基准，CBCR License 1.0、限非商业用途，2023-10-02，9efd666b | 真实输入、作者通道重排与 PyTorch 前向，480 个窗口同历史判决 | Table III 比较 SVM、KNN、EEGNet、三种卷积网络。验证范围是本地 checkpoint 的前向。未取得作者保存的全部权重，也未重新训练 10 折。[仓库及许可](https://github.com/yi-ding-cs/TSception/tree/9efd666b618d006e32e6da1d30dbc79b1d190604) |
| MOABB，BSD-3-Clause，2026-11-30，340c5545 | 调用未改动的 WithinSessionSplitter。在 DEAP s01 的 40 个 trial 上运行 5 折 DE + LR，每个 trial 恰好测试一次，折均 AUC .565。只验证独立划分组件与本地分类链；全套发行版声明 Python ≥3.11 | 官方结果页 Motor Imagery – Left vs Right Hand、CSP+LDA × BNCI2014_001 为 82.34±17.26%，二类 ROC-AUC。按 session 内 5 折，再按 subject/session 汇总。该运动想象数字不适用于 DEAP 情绪，亦未在此复现。[官方结果表](https://moabb.neurotechx.com/docs/paper_results.html) · [源码与许可](https://github.com/NeuroTechX/moabb/tree/340c5545265d920474588454190a64257afa4efb) · [本地运行](../runs/exp-002/20261201-162132_moabb_3978014a/result.json) |
| TorchEEG，MIT，2026-11-01，4fbe88bd | 执行官方 KFoldGroupbyTrial.build。对 4 人各 40 个 trial，五折每折 train/test 都共享全部 40 个 trial | v1.0.11 的 DEAP CCNN 教程展示相同的切分语义，还将 val_loader 传给 test；页面不给出可核实的最终准确率。仅作为划分反例。完整 TorchEEGEMO 定量表未获原文定位，记 TODO。不能把一个 splitter 的结果概括为该库的全部协议。[源码](https://github.com/torcheeg/torcheeg/blob/4fbe88bd348e4502538f3dac29d108cde6ccb54b/torcheeg/model_selection/k_fold_groupby_trial.py#L74) · [官方例程](https://torcheeg.readthedocs.io/en/v1.0.11/auto_examples/examples_deap_ccnn.html) · [论文 DOI](https://doi.org/10.1016/j.eswa.2024.123550) |

### DEAP 整人留出时的高分与可比性

本次补查覆盖了使用情绪分类协议（历史编号 BP-001）完全相同的受试者与 trial 索引、参考 LibEER 的统一三路划分、LOSO、跨数据集预训练四种情况。所核外部论文中，尚未找到同时复用 DEAP 基准协议的 20 份 split、1 s 预处理与逐被试等权试次 Macro-F1，并报告 80%–90% 的工作。本地对照及其结果可按原始预测重算。高分文献中确实有采用整名被试留出的工作；划分只说明测量了什么，不能据此判断研究者造假。[本地 16 个模型或控制的同划分结果](03_Methods_Experiments/emotion/EXP-002_evidence/baselines.md) · [LibEER Tables V/VI](https://arxiv.org/html/2410.09767v3#S5.T5)

| 研究与结果位置 | 作者报告 | 固定源码核对与证据边界 |
| --- | --- | --- |
| Meng，*Group Resonance Network: Learnable Prototypes and Multi-Subject Resonance for EEG Emotion Recognition*，2026 预印本，§4.2、Table 2 | DEAP LOSO Accuracy，Valence **90.35 ± 2.95%**，Arousal **89.40 ± 3.20%** | 官方 commit 183b1bc 给每名被试建一个外部测试折，训练参考池排除该被试；其余 31 人中的样本再随机分 10% 验证，评分等于 5 时归 High。DEAP 基准协议留出 6 个独立验证被试，评分等于 5 归 Low。用本地 32×40 个真实 trial 的被试索引和 Valence 标签调用原版 build_loso_splits，32 个折的测试被试均与训练及验证隔离。代码仓库 outputs 中有 SEED 示例，无可重算这两个 DEAP 数字的逐折预测。完整重训和在 DEAP 基准协议下的表现为 TODO。[预印本 Table 2](https://arxiv.org/pdf/2603.11119v1) · [LOSO 实现](https://github.com/renweimeng/Group-Resonance-Network/blob/183b1bc31e6be20b699fbf6b0c54c32ed77cc031/src/tasks/emotion/datasets/samplers.py#L97) · [标签边界](https://github.com/renweimeng/Group-Resonance-Network/blob/183b1bc31e6be20b699fbf6b0c54c32ed77cc031/src/tasks/emotion/datasets/deap_dataset.py#L15) · [归档输出](https://github.com/renweimeng/Group-Resonance-Network/tree/183b1bc31e6be20b699fbf6b0c54c32ed77cc031/outputs) |
| Zhang 等，*Multi-dataset Joint Pre-training of Emotional EEG Enables Generalizable Affective Computing*，NeurIPS 2025，§3.1、§3.3、Table 3 与补充 Table S9 | Table 3 的 DEAP 二分类 F1 **71.69 ± 10.38%**，同表 DE baseline **55.43 ± 1.13%**；S9 的高低 Arousal F1 **69.27 ± 1.52%** | 作者先在其他数据集预训练，再以目标数据集 1:3 的被试比例训练、测试分类头，重复 6 次。论文用中位数划分类别；公开 DEAP 路径名为 reordered_correct，loader 为已重排数据构造 20 个 Low、20 个 High，不能把这段实现直接套到按 Experiment_id 排列的 DEAP 基准协议数据。公开分类脚本将标为 Test 的被试交给 valLoader，用该 loader 的 Accuracy 选最佳 checkpoint，再用同一 loader 计算最终指标。须有独立验证被试才能与 DEAP 基准协议做严格对照。以上为对公开脚本的核查，本地未复现这组论文数字。[NeurIPS 原文](https://proceedings.neurips.cc/paper_files/paper/2025/file/f1b8d443042f376aa3654b6c68de6297-Paper-Conference.pdf) · [补充 Table S9](https://arxiv.org/html/2510.22197v1) · [DEAP loader](https://github.com/ncclab-sustech/mdJPT_nips2025/blob/bb84e89df5d05928ef3aa8645cbc339b59ed59de/src/data/io_utils.py#L421) · [选模及评估](https://github.com/ncclab-sustech/mdJPT_nips2025/blob/bb84e89df5d05928ef3aa8645cbc339b59ed59de/train_mlp_full.py#L92) |
| Ding 等，TSception，§IV、Table V | 被试内留一完整 trial，Valence 正类 F1 **65.37%**、Arousal **63.35%**；Accuracy 分别为 **62.27%**、**63.75%** | 可以泛化到当次留出的 trial。与 DEAP 基准协议每人 24/8/8 不同，外层训练池有 39 个 trial；论文的正类 F1 与 DEAP 基准协议的两类 Macro-F1 不可直接相减。[原文 Table V](https://arxiv.org/html/2104.02935) · [作者评估代码](https://github.com/yi-ding-cs/TSception/blob/9efd666b618d006e32e6da1d30dbc79b1d190604/code/cross_validation.py#L161) |

### EEGain 对应的同任务外部 benchmark

Kukhilava 等的 *Evaluation in EEG Emotion Recognition: State-of-the-Art Review and Unified Framework* 比较 DEAP、MAHNOB-HCI、AMIGOS、DREAMER、SEED、SEED-IV 上的 LOSO 与简单对照。EEGain 是这个项目可与 LibEER 并列使用的情绪识别 benchmark。官方仓库许可 **CC BY 4.0**，本次获取的默认分支最近提交为 **d6892f55，2025-05-27**。[原文 Tables II–IV](https://arxiv.org/html/2505.18175) · [固定仓库及许可](https://github.com/EmotionLab/EEGain/tree/d6892f5586181f345969651a9baedabd828bb1c5)

| DEAP LOSO，Table IV | Valence Accuracy / 正类 F1 | Arousal Accuracy / 正类 F1 |
| --- | --- | --- |
| TSception | .51 / .55 | .54 / .56 |
| EEGNet | .53 / .56 | .53 / .53 |
| DeepConvNet | .51 / .47 | .57 / .52 |
| ShallowConvNet | .53 / .61 | .56 / .57 |
| 作者的 Trivial Baseline | .57 / .56 | .59 / .58 |

EEGain 用 4 s 无重叠窗口、Low ≤ 4.5，seed 2025。公开 loader 将一人整体留作测试，然后将其余人的窗口按类别拆成 80/20 训练和验证；用验证 Accuracy 选模型。二分类的 F1 列由正类计算，另列 weighted F1。用本地 s01–s03，各取 40 个真实 trial 的前两个 4 s 刺激窗口，直接执行官方 LOSO loader 与随机初始化的 ShallowConvNet 前向。三折测试 trial 与训练/验证的重合数都是 0，训练与验证重合的 trial 数依次为 27、28、27，三个输出批次均为 8×2 有限数。这里验证组件可执行和分组语义；表中分数来自论文。[原文 Table IV](https://arxiv.org/html/2505.18175) · [LOSO 与内部验证](https://github.com/EmotionLab/EEGain/blob/d6892f5586181f345969651a9baedabd828bb1c5/eegain/data/loader.py#L157) · [指标实现](https://github.com/EmotionLab/EEGain/blob/d6892f5586181f345969651a9baedabd828bb1c5/eegain/logger/tensorboard.py#L131)

基线选择按目标区分。校验能否重现外部数字用 LibEER 官方 SVM。被试内比较同时列 DE + LR 和 DGCNN + DE-LDS，跨被试比较同时列训练多数类和已实测的 CDCN + DE-LDS、DGCNN + PSD-LDS。论文间找相似任务先看 EEGain 与 LibEER；GRN 是直接检验“高分能否迁移到 DEAP 基准协议”的候选。MOABB 可参考评估工程，其运动想象分数不构成 DEAP 情绪识别的成绩参照。[本地配对结果](03_Methods_Experiments/emotion/EXP-002_evidence/baselines.md)

## 9. EXP-003 原文与代码核对

FAT 的公开仓库在检出 `3f70685`（shallow clone，HEAD `Update README.md`）中给出模型与两份 DEAP 预处理脚本，但没有一个把 DEAP 特征接入训练的完整入口。以下核对用于界定 90.10% 的可复现范围。 [仓库](https://github.com/YanhaoHuang23/FAT)

| 论文与可核对位置 | 作者报告 | 代码与协议核对 |
| --- | --- | --- |
| Wang 等，MICCAI 2025，Table 1；§3.1 Implementation details | DEAP-Valence 90.10 ± 2.71%，Arousal 89.18 ± 3.50%，Scheme 10-fold；Adam lr 1e-3、weight decay 1e-4、200 epoch、batch 32、8 头、depth 6；使用频带缩放、正弦扰动与 Mixup | 论文称 subject-dependent 的训练和测试集都包含“来自全部被试的数据”，但未说明是逐被试建模还是全被试合并。发布代码 `preprocessing/extract_DE_trial.py` 是逐被试文件处理，按类取 3 个训练 trial、2 个测试 trial，40 个 trial 中只使用 10 个。两种口径都必须复现。 |
| `preprocessing/DEAP_extract.py` | — | 去掉前 3 s，2 s 窗、1 s 步长；频带 θ[4,7]、α[8,10]、slow α[8,13]、β[14,29]、γ[30,45] Hz；逐窗 4 阶 Butterworth `filtfilt`；DE 为 `0.5 ln(2πe·var(ddof=1))`；逐通道/频带做 `pykalman` RTS 平滑，Q=0.01、R=1、P0=1。 |
| `preprocessing/extract_DE_trial.py` | — | 每个类别取 3 个训练 trial、2 个测试 trial；z-score 的均值与标准差在训练与测试拼接后的数据上计算；使用 `np.random.seed(42)` 打乱类别内 trial 顺序。 |
| `run.py: train_dependent` | — | 每个 epoch 在测试集上计算准确率，按测试准确率保留最佳模型；训练损失为普通交叉熵，不使用 Mixup。`train_independent` 才使用 Mixup。最终报告的是窗口级准确率。 |

结论边界：90.10% 至少混合了“窗口级准确率、测试集选模、合并标准化、小测试集、划分/预处理未完全公开”等因素。复现必须把这些因素分别开关，不能把原数字直接当作公平协议下的性能上限。

## 10. 投稿稿件的相近评估工作

- Lei, Wu, Yi & Mo（2025），*Impact of Trial-wise and Test Data Leakage on EEG-Based Emotion Classification*，4DMR@IJCAI，CEUR-WS 4115。用 DEAP 三分类和六个深度模型交叉比较试次跨分区与测试集选模。本文关注固定预测之后的两维评分复算。 [论文](https://ceur-ws.org/Vol-4115/paper7.pdf)
- Pandilova et al.（2026），*Participant identity and evaluation leakage in EEG-based emotion recognition*，Frontiers in Neuroinformatics。比较被试身份、标签先验、标准化和刺激重合，并对被试与刺激做训练量匹配设计。本文的跨被试设置保留相同刺激，外推范围仅限该条件。 [论文](https://doi.org/10.3389/fninf.2026.1953177)
- Suo, Wang & Li（2026），*Checkpoint Selection and Evaluation in EEG Emotion Recognition*，arXiv:2607.27655。SEED 系列上的固定轨迹 checkpoint 比较考察选模收益在独立 trial 池能否保持。本文只在 FAT 的八名被试上直接复算同一测试集的选择增益，未估计迁移到独立数据的收益。 [预印本](https://arxiv.org/abs/2607.27655)
- Kukhilava et al.（2025），*Evaluation in EEG Emotion Recognition: State-of-the-Art Review and Unified Framework*，arXiv:2505.18175。回顾 216 篇论文并提出 EEGain，覆盖标签、指标、划分等不一致。本文补充在同一预测归档上测量评分口径导致的排序变化。 [预印本](https://arxiv.org/abs/2505.18175)

## 11. 个体与刺激交互的评估

- Cui, Zhu, Huang & Xu（2026），*Stimulus overlap confounds generalization in EEG foundation-model benchmarks*，bioRxiv。固定测试单元和训练量，检验刺激重合是否抬高预训练表示的表现。EXP-005 的独立问题是，固定两人及两段视频的标签边际后，模型是否识别相反偏好的配对布局。 [预印本](https://doi.org/10.64898/2026.10.07.757228)
- Mugnier，*On the Existence of Conditional Maximum Likelihood Estimates of the Binary Logit Model with Fixed Effects*，arXiv:2009.09998。双向条件 logit 的先行工作。EXP-005 使用 2×2 子表对加性行列效应消元，条件 logit 的恒等式本身已有先例。 [预印本](https://arxiv.org/abs/2009.09998)
