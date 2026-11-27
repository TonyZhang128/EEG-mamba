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

## 方向：Mamba 用于 EEG 情绪识别

TODO：待核实具体论文的标题、作者、年份、 venue、DOI 与实验协议后录入。当前不将任何未经核实的“Mamba 在 DEAP 上达到某精度”的数值写入本仓库。

## Research Gaps

| 缺口 | 文献证据 | 可验证的问题 | 与本项目关联 | 证据状态 |
| --- | --- | --- | --- | --- |
| 在完全相同的数据划分、预处理与训练预算下，Mamba 与 LSTM 在 DEAP EEG 上的差异缺少本地可复现证据 | RW-002、RW-003；DEAP 相关工作待核实 | Mamba − LSTM 的 macro-F1 配对差值是否显著 | EXP-001 | 待验证 |
| EEG 与外周生理信号的多模态融合在 DEAP 上是否优于 EEG-only | RW-001 提供多模态数据 | 融合后的指标是否稳定优于单模态 | 后续协议版本 | 未开始 |
| 被试内 5 折结果能否推广到跨被试 | RW-001 的单会话结构 | LOSO 下模型性能与方差 | 后续协议版本 | 未开始 |

比较实验数值前核对数据版本、划分、预处理与指标。不能将不同基准下的数字直接排名。
