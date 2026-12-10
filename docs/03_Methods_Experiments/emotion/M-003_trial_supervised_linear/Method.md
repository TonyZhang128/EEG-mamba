# M-003 · 用 trial 标签监督的 DE / PSD 线性基线

状态：已停止（RQ-001 于 2026-12-09 停止）；实现保留。关联 RQ-001、EXP-002。此方法为已有特征与分类器的工程参照。研究问题是能否用少量独立 trial 拟合可复现的简单决策边界。输入和划分遵循 [DEAP 基准协议 v2.0（BP-001）](../../../01_benchmark/03_1_emotion.md)。

## 算法与实现

1. 对每个 trial 的 32 导、60 秒刺激段计算 DEAP 基准协议的 DE 或 PSD，得到 float32 的 (60, 32, 5) 特征，按通道、频带展平为 (60, 160)。每份外层训练、验证、测试清单直接从 EXP-001 读取。
2. 以训练窗拟合每个特征的均值和标准差。正式外层模型使用对应历史 DGCNN 的 standardizer.npz，入口独立拟合后核对两份统计。训练 trial 的特征均值构成一条 160 维训练记录，一个 trial 在损失中仅贡献一次。被试内模型只有 24 条独立训练记录。
3. 分类器取 L2 正则 LogisticRegression 或线性核 SVC。C 在 {0.1, 1} 中由训练集内的 3 折 out-of-fold trial Macro-F1 选择，平局取 0.1。被试内按 trial 分层，跨被试按训练被试分组，每折重新拟合 scaler。SVC 内部的 Platt 概率拟合只看到外层或内折训练 trial 的均值。
4. 测试时逐窗口评分。LR 的正类概率为 sigmoid(w·z+b)，SVC 使用自身概率输出；平均 60 个窗口正类概率，≥0.5 判 High。训练和测试的观测层级在这里显式不同。每个模型及标准化器以 joblib 保存，逐窗口/逐试次预测、内层折索引、候选得分和有效训练标签均可回放。

本方法使用 CPU。每被试独立预测时，试次均值可抑制短时噪声，同时会丢失试次内动态。跨被试训练时不允许使用未见被试的全体 trial 拟合任何参数。系数受频带间相关性与正则影响，不能据此识别情绪的生理因果机制。[训练与推理](../../../../src/tasks/emotion/training/deap_classical.py) · [实验配置](../../../../configs/emotion/deap_classical.yaml) · [运行入口](../../../../scripts/emotion/deap_classical.py) · [五种子结果与误差](../EXP-002_deap_diagnosis.md)
