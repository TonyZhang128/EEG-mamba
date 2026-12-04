# Related Work

按研究方向分类。只录入可核实的论文；未核实的 Mamba-EEG 工作在 TODO 中标记，不生成虚构引用或数值。

## 方向：情绪 EEG 数据集

| 文献 ID | 标题 / 作者 / 年份 / 期刊会议 | DOI 或来源链接 | 核心方法 | 创新点 | 结果及原始位置 | 局限性 | 关联 RQ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RW-001 | DEAP: A Database for Emotion Analysis using Physiological Signals. Koelstra et al., 2012, IEEE Transactions on Affective Computing 3(1):18–31 | 10.1109/T-AFFC.2011.15 | 32 名被试观看 40 段音乐视频，记录 32 导 EEG 与 8 导外周生理信号，采集 valence/arousal/dominance/liking 自评 | 同时提供 EEG、外周生理与面部视频的多模态情绪数据 | 数据集描述与统计见原文；本项目未复制其数值 | 样本量小、单会话、实验室诱发情绪；跨被试泛化困难 | RQ-001 |

## 方向：序列模型

| 文献 ID | 标题 / 作者 / 年份 / 期刊会议 | DOI 或来源链接 | 核心方法 | 创新点 | 结果及原始位置 | 局限性 | 关联 RQ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RW-002 | Long Short-Term Memory. Hochreiter & Schmidhuber, 1997, Neural Computation 9(8):1735–1780 | 10.1162/neco.1997.9.8.1735 | 门控循环单元，缓解梯度消失 | 长程依赖建模的经典循环结构 | 方法论文；结果见原文 | 逐时刻递推，长序列训练并行度低 | RQ-001 |
| RW-003 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces. Gu & Dao, 2023, arXiv:2312.00752（COLM 2024） | arXiv:2312.00752 | 输入相关的 selective SSM，配合硬件感知并行扫描 | 线性时间、内容感知的序列建模 | 语言/音频/DNA 等任务结果见原文；本项目未复现其数值 | 官方高效实现依赖 CUDA/triton；纯 PyTorch 实现速度受限 | RQ-001 |

## 方向：Mamba 与 EEG 基础模型

| 文献 ID | 标题 / 作者 / 年份 / 期刊会议 | DOI 或来源链接 | 核心方法 | 创新点 | 结果及原始位置 | 局限性 | 关联 RQ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RW-006 | EEGMamba: An EEG foundation model with Mamba. Jiquan Wang, Sha Zhao, Zhiling Luo, Yangxuan Zhou, Shijian Li, Gang Pan. Neural Networks, 2025 | 10.1016/j.neunet.2025.107816 · [代码](https://github.com/wjq-learning/EEGMamba) · [权重](https://huggingface.co/weighting666/EEGMamba) | 200 点 patch 的时域卷积 + FFT 幅值嵌入；12 层 Mamba2 编码器，层间 flip token 序列（criss-cross）；大规模多数据集自监督预训练 | 把 Mamba2 与 criss-cross 结构用于 EEG 基础模型，并发布预训练权重 | 论文报告 6 个下游数据集的结果；本仓库未核实其中是否包含 DEAP，未复制任何论文数值 | 预训练语料与 DEAP 的采集、通道、采样率不同；下游适配依赖 200 Hz/200 点 patch；不同论文的下游划分与指标不可直接比较 | RQ-003 |
| RW-007 | CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding. Jiquan Wang et al., ICLR 2025 | [OpenReview](https://openreview.net/forum?id=NPNUHgHF2w) | 把 EEG 切成通道 × patch token，用双向 criss-cross Transformer 编码并自监督预训练 | EEG 基础模型的 criss-cross 表示学习 | 结果见原文；本仓库未复现 | EEGMamba 的仓库结构与 criss-cross 序列翻转来自该工作；两者不是同一模型 | RQ-003 |

## 方向：Transformer 与图注意力用于 EEG 情绪识别

| 文献 ID | 标题 / 作者 / 年份 / 期刊会议 | DOI 或来源链接 | 核心方法 | 创新点 | 结果及原始位置 | 局限性 | 关联 RQ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RW-004 | A Novel Fourier Adjacency Transformer for Advanced EEG Emotion Recognition. Jinfeng Wang, Yanhao Huang, Sifan Song, Boqian Wang, Jionglong Su, Jiaman Ding. MICCAI 2025, LNCS 15971:13–23 | 10.1007/978-3-032-05162-2_2 · [arXiv](https://arxiv.org/abs/2503.13465) · [代码](https://github.com/YanhaoHuang23/FAT) | FAL 把 cos/sin 周期分量与线性非周期分量拼接为 Q/K/V；FAA 按头分组并融合可学习通道图 | Fourier 周期建模与图注意力的结合 | Table 1：DEAP-Valence 90.10 ± 2.71%、Arousal 89.18 ± 3.50%，标注 10-fold | 论文未给出 DEAP 的窗长、标签边界、标准化与选模细节；发布代码是逐被试 6/4 划分、测试集选模、训练+测试合并标准化、窗口级准确率。90.10% 的完整口径无法仅由论文与代码唯一确定 | RQ-002 |
| RW-005 | EEG Conformer: Convolutional Transformer for EEG Decoding and Visualization. Yonghao Song, Qingqing Zheng, Bingchuan Liu, Xiaorui Yang. IEEE TNSRE 31:710–719, 2023 | 10.1109/TNSRE.2022.3230250 | 时域-空间卷积 stem + 轻量 Transformer 编码器 | 卷积归纳偏置与自注意力的组合 | 原论文报告运动想象/BCI 解码结果，不提供 DEAP 情绪分类数值 | 不是情绪识别专用模型；窗口长度、通道与任务不同，不能把原论文数值当作 DEAP 参照 | RQ-002 |

FAT Table 1 的 DEAP-Valence 一列为 KNN 67.40、SVM 65.80、LSTM 74.76、DGCNN 84.69、Conformer 80.71、FAT 90.10，整列都远高于本仓库公平协议下同模型约 0.47–0.55 的 Macro-F1。差距是整列性的；这支持“共同评估协议差异”而非单个模型结构优势的解释。[Table 1](https://arxiv.org/html/2503.13465v1#S3.T1)

## Research Gaps

| 缺口 | 文献证据 | 可验证的问题 | 与本项目关联 | 证据状态 |
| --- | --- | --- | --- | --- |
| 在完全相同的数据划分、预处理与训练预算下，Mamba 与 LSTM 在 DEAP EEG 上的差异缺少本地可复现证据 | RW-002、RW-003；DEAP 相关工作待核实 | Mamba − LSTM 的 macro-F1 配对差值是否显著 | EXP-001 | 待验证 |
| EEG 与外周生理信号的多模态融合在 DEAP 上是否优于 EEG-only | RW-001 提供多模态数据 | 融合后的指标是否稳定优于单模态 | 后续协议版本 | 未开始 |
| 被试内 5 折结果能否推广到跨被试 | RW-001 的单会话结构 | LOSO 下模型性能与方差 | 后续协议版本 | 未开始 |
| 文献报告的 DEAP 90% 与本地约 55% Macro-F1 的差距由哪些协议因素解释 | RW-004 的 90.10%；RW-005 的架构；EXP-002 的 LibEER 复核 | 在同一批被试与 trial 上逐项切换窗口级/试次级、测试集选模、合并标准化、划分规模后，指标差是否可复现 | EXP-003 | 运行中 |

比较实验数值前核对数据版本、划分、预处理与指标。不能将不同基准下的数字直接排名。

## DEAP Benchmark 与 Baseline 复现

LibEER 论文的 Benchmarks 章节给出标准划分、预处理和评价，Library 章节描述读取、特征提取、数据划分与训练模块。仓库采用 Commit `dddff9776dbdae21195fe320dff0a5ba61628a18`。其 README 的方法复现表汇总了不同原始设定，DEAP baseline 以各脚本的数据形状与显式参数为证据。 [Liu H., Yang S., Zhang Y. 等，2025，IEEE Transactions on Affective Computing](https://doi.org/10.1109/TAFFC.2025.3605833) · [论文 III–IV 节](https://arxiv.org/html/2410.09767v3) · [固定代码](https://github.com/XJTU-EEG/LibEER/tree/dddff9776dbdae21195fe320dff0a5ba61628a18)

| 文献及发表信息 | LibEER 的 DEAP 输入和核心方法 | 本仓库实现、差异和来源 |
| --- | --- | --- |
| Lawhern, Solon, Waytowich, Gordon, Hung & Lance，*EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces*，Journal of Neural Engineering，2018 | Raw。DEAP 脚本显式启用 `only_seg`，常用 128 点，也有 512 点示例；时域卷积、深度空间卷积、可分离卷积 | Braindecode 1.2.0 的 EEGNet，统一用 128 点。原论文研究多类 BCI 范式，本文结果不作为 DEAP 数值。 [DOI](https://doi.org/10.1088/1741-2552/aace8c) · [原始代码](https://github.com/vlawhern/arl-eegmodels) · [Braindecode](https://github.com/braindecode/braindecode/blob/v1.2.0/braindecode/models/eegnet.py) · [LibEER 脚本](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/EEGNet_train.py) |
| Ding, Robinson, Zhang, Zeng & Guan，*TSception: Capturing Temporal Dynamics and Spatial Asymmetry From EEG for Emotion Recognition*，IEEE TAFFC，2023 | Raw。128 点；时域多尺度卷积、左右半球空间不对称、三分支融合与全局平均池化 | 适配 LibEER 期刊版，按 14 对电极重排。Braindecode 1.2.0 的内置版本基于 2020 IJCNN 模型，使用展平分类头。 [DOI](https://doi.org/10.1109/TAFFC.2022.3169001) · [作者代码](https://github.com/yi-ding-cs/TSception) · [LibEER 模型](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/TSception.py) · [Braindecode 会议版](https://github.com/braindecode/braindecode/blob/v1.2.0/braindecode/models/tsinception.py) |
| Tao W. 等，*EEG-Based Emotion Recognition via Channel-Wise Attention and Self Attention*，IEEE TAFFC，2023 | Raw。LibEER 脚本从 `(B,C,T)` 转为 `(B,1,T,C)`，通道注意力、CNN、LSTM 和自注意力 | 用公共 Raw 接口接收 `(B,C,T)`。保留 LibEER 窗口内 CNN 输出展平成 LSTM 单步输入的结构，分类末端改为 logits。 [DOI](https://doi.org/10.1109/TAFFC.2020.3025777) · [作者代码](https://github.com/AstoncPou/ACRNN) · [LibEER 模型](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/ACRNN.py) |
| Song T., Zheng W., Song P. & Cui Z.，*EEG Emotion Recognition Using Dynamical Graph Convolutional Neural Networks*，IEEE TAFFC，2020 | 特征。DEAP 示例用 DE-LDS。每电极五频带，训练可学习邻接，经由归一化 Laplacian 和 Chebyshev 图卷积分类 | 复用 LibEER 默认 DEAP 的 order=2 和宽度 128，配置 DE、DE-LDS、PSD、PSD-LDS。 [DOI](https://doi.org/10.1109/TAFFC.2018.2817622) · [LibEER 模型](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/DGCNN.py) |
| Gao, Wang, Yang, Li, Ma & Chen，*A Channel-Fused Dense Convolutional Network for EEG-Based Emotion Recognition*，IEEE TCDS，2021 | 特征。DEAP 示例用 DE-LDS，初始 `1×5` 卷积融合频带，三段 dense 卷积沿电极维映射 | 保留通道融合与 dense block，修正 LibEER 中 eval 时也激活 functional dropout 的行为。LibEER CDCN 源文件顶部误指向 ACRNN，引用以论文 DOI 为准。 [DOI](https://doi.org/10.1109/TCDS.2020.2976112) · [LibEER 模型](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/models/CDCN.py) |
| Hochreiter & Schmidhuber，*Long Short-Term Memory*，Neural Computation，1997 | Raw。本仓库 M-001 的 Conv1d 前端、LSTM、mean/max pooling 分类器 | 保留现有分类器；v2.0 按 1 s 时窗运行，优化对照单独比较容量与训练设置。 [DOI](https://doi.org/10.1162/neco.1997.9.8.1735) · [M-001](03_Methods_Experiments/M-001_lstm/Method.md) |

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

## EXP-002 原文与代码核对

2026-12-01。Zotero 本机 API 查询时连接被拒，在配置所指馆藏用只读 SQLite 核对标题和附件。找到 Apicella 等的综述（条目 D2V73TKY、PDF 附件 8ISG76SH），已读取 PDF 的索引原文；按题名检索未命中 LibEER、TSception 或 DEAP 原始论文。下表针对这些论文使用公开原文。Apicella 等在讨论部分指出 UDA 可在训练时看见目标域无标签数据，其可用性取决于应用；仅在训练被试上拟合的跨被试协议应与这种设置分列。[综述 DOI 及 Discussion 中 DA methods challenges](https://doi.org/10.1016/j.neucom.2024.128354)

| 论文与可核对位置 | 作者原文的 DEAP 数字 | 划分、指标与代码核验 |
| --- | --- | --- |
| Koelstra 等，IEEE TAFFC 2012，§6.1–6.4、Table 7 | EEG 的 Valence ACC/F1 .576/.563，Arousal .620/.583 | 单 trial 特征、朴素贝叶斯，被试内留一 trial，F1 取两类平均。训练试次数、特征选择及聚合均与 BP 不同。本文单列原始研究参照，该分类器在本地的官方代码复现仍为 TODO。[DOI](https://doi.org/10.1109/T-AFFC.2011.15) · [作者接受稿 §6、Table 7](https://archive-ouverte.unige.ch/unige:47405) |
| Liu 等，LibEER，IEEE TAFFC 2025，III-B、III-E、V-B、Tables V/VI | SVM 被试内 V/A F1 .4973/.5331，跨被试 .4849/.5095。EEGNet 对应 .4785/.5326、.4974/.4894；TSception 为 .4733/.5075、.4894/.4556 | 60/20/20 三路，正文固定 seed 2024；SVM 入口对窗口预测计分。被试内与跨被试汇总方式见 EXP-002。论文 Table IV 是按原方法设置重现，用 V/VI 表作为统一协议参照。此次实际重现了 SVM 在四组的均值。V-C 的 seed、选模消融使用 SEED-IV 和 HCI，不能当作 DEAP 的效应量。[DOI](https://doi.org/10.1109/TAFFC.2025.3605833) · [正文与表 V/VI](https://arxiv.org/html/2410.09767v3#S5.T5) · [固定代码](https://github.com/XJTU-EEG/LibEER/tree/dddff9776dbdae21195fe320dff0a5ba61628a18) |
| Ding 等，TSception，IEEE TAFFC 2023，§3、§4 Table III | Valence ACC/F1 59.14%/62.33%，Arousal 61.57%/63.24% | 作者代码按被试对 trial 做 10 折外层划分，裁掉 3 s，按 4 s 分段。外层测试 trial 独立；先展平外层训练窗口再拆 train/val，会让两者共享 trial。代码的 f1_score 默认是正类 F1，Table III 为分段预测。LibEER Table IV 的原报 V/A ACC 排列与 Ding Table III 表头相反；此处按原作者表头。已用作者网络重放本地权重，未重训该论文协议。[DOI](https://doi.org/10.1109/TAFFC.2022.3169001) · [原文 Table III](https://arxiv.org/pdf/2104.02935) · [外层划分与内部验证](https://github.com/yi-ding-cs/TSception/blob/9efd666b618d006e32e6da1d30dbc79b1d190604/code/cross_validation.py#L161) · [指标函数](https://github.com/yi-ding-cs/TSception/blob/9efd666b618d006e32e6da1d30dbc79b1d190604/code/utils.py#L85) |
| Tao 等，ACRNN，IEEE TAFFC，§4.2、Table 5 | V/A Accuracy 93.72%/93.38% | 原文明确对每名被试的 800 个 32×384 窗口混洗后 10 折，来自同一 trial 的样本可以跨折。此数字度量已见 trial 的其他窗口。作者仓库的索引页仍可检索，此次 Git clone 返回 Repository not found，无法核验其当前可运行性。LibEER 重实现另有固定源码。[DOI](https://doi.org/10.1109/TAFFC.2020.3025777) · [原文 §4.2、Table 5](https://renchengsong.github.io/papers/EEG_self_att.pdf) · [作者代码地址](https://github.com/AstoncPou/ACRNN) |
| Lei 等，Impact of Trial-wise and Test Data Leakage，§3–4、Table 2 | 文中举例 Arousal 的一个模型在合并两种泄漏条件时从约 .30 升至 .90 | 三分类、1 s 窗，直接操纵是否混窗及是否接触测试结果。任务、类别数及指标与本项目不同；本地用打乱 trial 标签加 1-NN 独立验证了其中的混窗机制。[原文与 Table 2](https://ceur-ws.org/Vol-4115/paper7.pdf) |

LibEER 的 issue #4 中，提问者报告 DGCNN 用 K-fold 和三路划分得到不同成绩；仓库 owner 明确解释其无独立验证集的 K-fold 取了测试上的最好表现。#13 的 ACRNN 输入表述冲突和低分由提问者报告，本次所取 issue 无回复；#16 讨论部分模型的输入维度报错。以上没有提供一个可用于调高 DEAP 分数的通用修复。[issue #4 与 owner 回复](https://github.com/XJTU-EEG/LibEER/issues/4) · [issue #13](https://github.com/XJTU-EEG/LibEER/issues/13) · [issue #16](https://github.com/XJTU-EEG/LibEER/issues/16) · [官方 preset](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/docs/PresetSetting.md)

### 外部 benchmark 可运行性

下表中的日期是本次检出的 HEAD 提交日期。论文发表日期、文档示例版本与代码日期分别记录。

| 项目、许可、最近提交 | 已运行的部分 | 已发表或已报告的指标与协议差异 |
| --- | --- | --- |
| LibEER，MIT，2026-03-18，dddff977 | 官方 SVM、DE-LDS、split；四组完整 DEAP 本地数据 | 论文 Tables V/VI 的均值复核见上表；跨被试 pooled 窗口 F1 与 BP 的等权被试试次 F1 差异显著可见。[固定代码](https://github.com/XJTU-EEG/LibEER/tree/dddff9776dbdae21195fe320dff0a5ba61628a18) |
| TSception 作者的 DEAP 多模型基准，CBCR License 1.0、限非商业用途，2023-10-02，9efd666b | 真实输入、作者通道重排与 PyTorch 前向，480 个窗口同历史判决 | Table III 比较 SVM、KNN、EEGNet、三种卷积网络。验证范围是本地 checkpoint 的前向。未取得作者保存的全部权重，也未重新训练 10 折。[仓库及许可](https://github.com/yi-ding-cs/TSception/tree/9efd666b618d006e32e6da1d30dbc79b1d190604) |
| MOABB，BSD-3-Clause，2026-11-30，340c5545 | 调用未改动的 WithinSessionSplitter。在 DEAP s01 的 40 个 trial 上运行 5 折 DE + LR，每个 trial 恰好测试一次，折均 AUC .565。只验证独立划分组件与本地分类链；全套发行版声明 Python ≥3.11 | 官方结果页 Motor Imagery – Left vs Right Hand、CSP+LDA × BNCI2014_001 为 82.34±17.26%，二类 ROC-AUC。按 session 内 5 折，再按 subject/session 汇总。该运动想象数字不适用于 DEAP 情绪，亦未在此复现。[官方结果表](https://moabb.neurotechx.com/docs/paper_results.html) · [源码与许可](https://github.com/NeuroTechX/moabb/tree/340c5545265d920474588454190a64257afa4efb) · [本地运行](../runs/exp-002/20261201-162132_moabb_3978014a/result.json) |
| TorchEEG，MIT，2026-11-01，4fbe88bd | 执行官方 KFoldGroupbyTrial.build。对 4 人各 40 个 trial，五折每折 train/test 都共享全部 40 个 trial | v1.0.11 的 DEAP CCNN 教程展示相同的切分语义，还将 val_loader 传给 test；页面不给出可核实的最终准确率。仅作为划分反例。完整 TorchEEGEMO 定量表未获原文定位，记 TODO。不能把一个 splitter 的结果概括为该库的全部协议。[源码](https://github.com/torcheeg/torcheeg/blob/4fbe88bd348e4502538f3dac29d108cde6ccb54b/torcheeg/model_selection/k_fold_groupby_trial.py#L74) · [官方例程](https://torcheeg.readthedocs.io/en/v1.0.11/auto_examples/examples_deap_ccnn.html) · [论文 DOI](https://doi.org/10.1016/j.eswa.2024.123550) |

### DEAP 整人留出时的高分与可比性

本次补查覆盖了使用 BP-001 完全相同的受试者与 trial 索引、参考 LibEER 的统一三路划分、LOSO、跨数据集预训练四种情况。所核外部论文中，尚未找到同时复用 BP-001 的 20 份 split、1 s 预处理与逐被试等权试次 Macro-F1，并报告 80%–90% 的工作。本地对照及其结果可按原始预测重算。高分文献中确实有采用整名被试留出的工作；划分只说明测量了什么，不能据此判断研究者造假。[本地 16 个模型或控制的同划分结果](03_Methods_Experiments/EXP-002_evidence/baselines.md) · [LibEER Tables V/VI](https://arxiv.org/html/2410.09767v3#S5.T5)

| 研究与结果位置 | 作者报告 | 固定源码核对与证据边界 |
| --- | --- | --- |
| Meng，*Group Resonance Network: Learnable Prototypes and Multi-Subject Resonance for EEG Emotion Recognition*，2026 预印本，§4.2、Table 2 | DEAP LOSO Accuracy，Valence **90.35 ± 2.95%**，Arousal **89.40 ± 3.20%** | 官方 commit 183b1bc 给每名被试建一个外部测试折，训练参考池排除该被试；其余 31 人中的样本再随机分 10% 验证，评分等于 5 时归 High。BP 留出 6 个独立验证被试，评分等于 5 归 Low。用本地 32×40 个真实 trial 的被试索引和 Valence 标签调用原版 build_loso_splits，32 个折的测试被试均与训练及验证隔离。代码仓库 outputs 中有 SEED 示例，无可重算这两个 DEAP 数字的逐折预测。完整重训和在 BP 下的表现为 TODO。[预印本 Table 2](https://arxiv.org/pdf/2603.11119v1) · [LOSO 实现](https://github.com/renweimeng/Group-Resonance-Network/blob/183b1bc31e6be20b699fbf6b0c54c32ed77cc031/src/datasets/samplers.py#L97) · [标签边界](https://github.com/renweimeng/Group-Resonance-Network/blob/183b1bc31e6be20b699fbf6b0c54c32ed77cc031/src/datasets/deap_dataset.py#L15) · [归档输出](https://github.com/renweimeng/Group-Resonance-Network/tree/183b1bc31e6be20b699fbf6b0c54c32ed77cc031/outputs) |
| Zhang 等，*Multi-dataset Joint Pre-training of Emotional EEG Enables Generalizable Affective Computing*，NeurIPS 2025，§3.1、§3.3、Table 3 与补充 Table S9 | Table 3 的 DEAP 二分类 F1 **71.69 ± 10.38%**，同表 DE baseline **55.43 ± 1.13%**；S9 的高低 Arousal F1 **69.27 ± 1.52%** | 作者先在其他数据集预训练，再以目标数据集 1:3 的被试比例训练、测试分类头，重复 6 次。论文用中位数划分类别；公开 DEAP 路径名为 reordered_correct，loader 为已重排数据构造 20 个 Low、20 个 High，不能把这段实现直接套到按 Experiment_id 排列的 BP 数据。公开分类脚本将标为 Test 的被试交给 valLoader，用该 loader 的 Accuracy 选最佳 checkpoint，再用同一 loader 计算最终指标。须有独立验证被试才能与 BP 做严格对照。以上为对公开脚本的核查，本地未复现这组论文数字。[NeurIPS 原文](https://proceedings.neurips.cc/paper_files/paper/2025/file/f1b8d443042f376aa3654b6c68de6297-Paper-Conference.pdf) · [补充 Table S9](https://arxiv.org/html/2510.22197v1) · [DEAP loader](https://github.com/ncclab-sustech/mdJPT_nips2025/blob/bb84e89df5d05928ef3aa8645cbc339b59ed59de/src/data/io_utils.py#L421) · [选模及评估](https://github.com/ncclab-sustech/mdJPT_nips2025/blob/bb84e89df5d05928ef3aa8645cbc339b59ed59de/train_mlp_full.py#L92) |
| Ding 等，TSception，§IV、Table V | 被试内留一完整 trial，Valence 正类 F1 **65.37%**、Arousal **63.35%**；Accuracy 分别为 **62.27%**、**63.75%** | 可以泛化到当次留出的 trial。与 BP 每人 24/8/8 不同，外层训练池有 39 个 trial；论文的正类 F1 与 BP 的两类 Macro-F1 不可直接相减。[原文 Table V](https://arxiv.org/html/2104.02935) · [作者评估代码](https://github.com/yi-ding-cs/TSception/blob/9efd666b618d006e32e6da1d30dbc79b1d190604/code/cross_validation.py#L161) |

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

基线选择按目标区分。校验能否重现外部数字用 LibEER 官方 SVM。被试内比较同时列 DE + LR 和 DGCNN + DE-LDS，跨被试比较同时列训练多数类和已实测的 CDCN + DE-LDS、DGCNN + PSD-LDS。论文间找相似任务先看 EEGain 与 LibEER；GRN 是直接检验“高分能否迁移到 BP”的候选。MOABB 可参考评估工程，其运动想象分数不构成 DEAP 情绪识别的成绩参照。[本地配对结果](03_Methods_Experiments/EXP-002_evidence/baselines.md)

## EXP-003 原文与代码核对

FAT 的公开仓库在检出 `3f70685`（shallow clone，HEAD `Update README.md`）中给出模型与两份 DEAP 预处理脚本，但没有一个把 DEAP 特征接入训练的完整入口。以下核对用于界定 90.10% 的可复现范围。 [仓库](https://github.com/YanhaoHuang23/FAT)

| 论文与可核对位置 | 作者报告 | 代码与协议核对 |
| --- | --- | --- |
| Wang 等，MICCAI 2025，Table 1；§3.1 Implementation details | DEAP-Valence 90.10 ± 2.71%，Arousal 89.18 ± 3.50%，Scheme 10-fold；Adam lr 1e-3、weight decay 1e-4、200 epoch、batch 32、8 头、depth 6；使用频带缩放、正弦扰动与 Mixup | 论文称 subject-dependent 的训练和测试集都包含“来自全部被试的数据”，但未说明是逐被试建模还是全被试合并。发布代码 `preprocessing/extract_DE_trial.py` 是逐被试文件处理，按类取 3 个训练 trial、2 个测试 trial，40 个 trial 中只使用 10 个。两种口径都必须复现。 |
| `preprocessing/DEAP_extract.py` | — | 去掉前 3 s，2 s 窗、1 s 步长；频带 θ[4,7]、α[8,10]、slow α[8,13]、β[14,29]、γ[30,45] Hz；逐窗 4 阶 Butterworth `filtfilt`；DE 为 `0.5 ln(2πe·var(ddof=1))`；逐通道/频带做 `pykalman` RTS 平滑，Q=0.01、R=1、P0=1。 |
| `preprocessing/extract_DE_trial.py` | — | 每个类别取 3 个训练 trial、2 个测试 trial；z-score 的均值与标准差在训练与测试拼接后的数据上计算；使用 `np.random.seed(42)` 打乱类别内 trial 顺序。 |
| `run.py: train_dependent` | — | 每个 epoch 在测试集上计算准确率，按测试准确率保留最佳模型；训练损失为普通交叉熵，不使用 Mixup。`train_independent` 才使用 Mixup。最终报告的是窗口级准确率。 |

结论边界：90.10% 至少混合了“窗口级准确率、测试集选模、合并标准化、小测试集、划分/预处理未完全公开”等因素。复现必须把这些因素分别开关，不能把原数字直接当作公平协议下的性能上限。

## 投稿稿件的相近评估工作

- Lei, Wu, Yi & Mo（2025），*Impact of Trial-wise and Test Data Leakage on EEG-Based Emotion Classification*，4DMR@IJCAI，CEUR-WS 4115。用 DEAP 三分类和六个深度模型交叉比较试次跨分区与测试集选模。本文关注固定预测之后的两维评分复算。 [论文](https://ceur-ws.org/Vol-4115/paper7.pdf)
- Pandilova et al.（2026），*Participant identity and evaluation leakage in EEG-based emotion recognition*，Frontiers in Neuroinformatics。比较被试身份、标签先验、标准化和刺激重合，并对被试与刺激做训练量匹配设计。本文的跨被试设置保留相同刺激，外推范围仅限该条件。 [论文](https://doi.org/10.3389/fninf.2026.1953177)
- Suo, Wang & Li（2026），*Checkpoint Selection and Evaluation in EEG Emotion Recognition*，arXiv:2607.27655。SEED 系列上的固定轨迹 checkpoint 比较考察选模收益在独立 trial 池能否保持。本文只在 FAT 的八名被试上直接复算同一测试集的选择增益，未估计迁移到独立数据的收益。 [预印本](https://arxiv.org/abs/2607.27655)
- Kukhilava et al.（2025），*Evaluation in EEG Emotion Recognition: State-of-the-Art Review and Unified Framework*，arXiv:2505.18175。回顾 216 篇论文并提出 EEGain，覆盖标签、指标、划分等不一致。本文补充在同一预测归档上测量评分口径导致的排序变化。 [预印本](https://arxiv.org/abs/2505.18175)

## 个体与刺激交互的评估

- Cui, Zhu, Huang & Xu（2026），*Stimulus overlap confounds generalization in EEG foundation-model benchmarks*，bioRxiv。固定测试单元和训练量，检验刺激重合是否抬高预训练表示的表现。EXP-005 的独立问题是，固定两人及两段视频的标签边际后，模型是否识别相反偏好的配对布局。 [预印本](https://doi.org/10.64898/2026.10.07.757228)
- Mugnier，*On the Existence of Conditional Maximum Likelihood Estimates of the Binary Logit Model with Fixed Effects*，arXiv:2009.09998。双向条件 logit 的先行工作。EXP-005 使用 2×2 子表对加性行列效应消元，条件 logit 的恒等式本身已有先例。 [预印本](https://arxiv.org/abs/2009.09998)
