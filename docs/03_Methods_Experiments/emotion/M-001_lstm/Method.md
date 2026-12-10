# M-001：LSTM 基线

状态：已停止（RQ-001 于 2026-12-09 停止）；实现保留。关联问题：RQ-001。

## 算法动机

LSTM 是序列建模的经典循环基线，能够对 60 s EEG 的时序依赖建模。本方法用于回答 RQ-001 中的对照问题：在相同前端、分类头、优化器与训练轮数下，Mamba 相对 LSTM 是否存在性能差异。选择单向 LSTM 而非双向，是为了与因果的 Mamba selective scan 在信息可见性上保持一致。

## 数学原理

对输入序列 `x_t`，LSTM 递推为：

```text
i_t = σ(W_i x_t + U_i h_{t-1} + b_i)
f_t = σ(W_f x_t + U_f h_{t-1} + b_f)
o_t = σ(W_o x_t + U_o h_{t-1} + b_o)
g_t = tanh(W_g x_t + U_g h_{t-1} + b_g)
c_t = f_t ⊙ c_{t-1} + i_t ⊙ g_t
h_t = o_t ⊙ tanh(c_t)
```

其中 `h_0 = c_0 = 0`。本方法不使用注意力机制，以保持基线简单。

## 模型架构

输入 `(B, 32, 7680)`，`B` 为批次大小：

1. 前端：`Conv1d(32 → 96, kernel_size=16, stride=8, padding=7)` → `GELU` → `Dropout(0.1)`，输出 `(B, 96, 960)`。
2. 转置为 `(B, 960, 96)`，接 `LayerNorm(96)`。
3. `LSTM(input_size=96, hidden_size=96, num_layers=2, batch_first=True, dropout=0.3, bidirectional=False)`，输出 `(B, 960, 96)`。
4. 时间维 mean pooling 与 max pooling，拼接为 `(B, 192)`。
5. `Dropout(0.3)` → `Linear(192, 2)`。

可训练参数量约 20 万（实现后以代码统计为准）。输入输出均为 float32，支持 CPU/MPS。

## 实现细节

- 代码入口：`src/common/models/lstm.py`。
- 配置：`configs/emotion/lstm.yaml`。
- 训练与评估：`src/tasks/emotion/training/`、`src/evaluation/`，由 `scripts/emotion/train.sh` 调用。
- 数值稳定性：LSTM 使用默认初始化；训练时梯度裁剪阈值 1.0。
- 资源需求：单被试 32 个训练试次、序列长度 1920，显存/内存需求很低。

## 创新点与局限

- 本方法为**标准基线**，不包含新的算法创新。
- 单向 LSTM 无法利用未来时刻信息；这是为公平比较而做的选择，不代表 LSTM 的最优配置。
- 模型输出仅为分类预测，不应解释为生理因果机制。
- 未进行超参数搜索；固定配置见 DEAP 基准协议 v1.1（BP-001）。

## 实验索引

| EXP | 目的 | 记录 |
| --- | --- | --- |
| EXP-001 | 在 DEAP 上比较 LSTM 与 Mamba 的二分类性能 | [EXP-001](../EXP-001_deap_baselines.md) |
