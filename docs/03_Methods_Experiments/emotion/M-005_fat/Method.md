# M-005：Fourier Adjacency Transformer（FAT）移植与复现

状态：已停止（RQ-002 于 2026-12-09 停止）；实现保留。关联问题：RQ-002。外部来源：[YanhaoHuang23/FAT](https://github.com/YanhaoHuang23/FAT)，检出 `3f70685`。

## 算法动机

FAT 用 Fourier Analytic Linear（FAL）替换 Transformer 的 Q/K/V 线性投影，把周期成分（cos/sin）与非周期线性成分拼接；再用 Fourier Adjacent Attention（FAA）把注意力头分组，并各自融合一个可学习的通道邻接图。原作者报告 DEAP 被试内 Valence 窗口准确率 90.10% ± 2.71%。本项目的目标是复现该数值并拆解其协议来源，而不是把该架构当作已验证的改进。

## 数学原理

1. FAL：对输入 `x`，
   `Φ(x) = [cos(W_p x) ‖ sin(W_p x) ‖ W_n x + b_n]`，
   其中 `W_p` 输出 `p_ratio` 比例的维度，周期性分量分别取 cos 与 sin。
2. 图归一化：`A ← ReLU(A)`，`Ã = D^{-1/2} A D^{-1/2}`，`D = diag(Σ_j A_ij)`。
3. FAA：把 8 个注意力头的 Q 分成前后两组，每组有独立的动态图 `G_1`、`G_2` 和可学习融合权重 `w`：
   `E[:, :4] ← E[:, :4] + w_1 G_1`，`E[:, 4:] ← E[:, 4:] + w_2 G_2`，
   再做缩放点积注意力。
4. 编码器由 `depth=6` 个 block 组成，每块为 LayerNorm + FAA + Dropout + 残差，以及 LayerNorm + FFN + Dropout + 残差。
5. 分类头取 CLS token 的 LayerNorm 后线性映射。

## 模型架构

- 输入：`(B, 32, 5)`，即 32 导 × 5 频带的 DE 特征。
- Patch embedding：两个 1×1 卷积把 5 个频带映射到 40 维嵌入，附带可学习的通道-频带位置编码。
- 序列：CLS token + 32 个通道 token，正弦位置编码，6 层 Transformer。
- 输出：`(B, 2)` logits。参数量 114,812，与发布模型逐参数计数一致。

## 实现细节

- 模型：`src/common/models/fat.py`，在 `src/tasks/emotion/models/deap_baselines.py` 注册为 `FEATURE_MODELS["fat"]`。参数量 114,812 与发布模型一致；逐键载入发布模型 state dict 后，eval 模式同输入的 logits 最大绝对差为 0.0。
- FAT 原生特征：`src/tasks/emotion/dataset/fat_features.py`。按发布代码取刺激期 60 s，2 s 窗、1 s 步长，逐窗 4 阶 Butterworth 带通后计算 DE：
  `0.5 ln(2πe · var(ddof=1))`；频带为 θ[4,7]、α[8,10]、slow α[8,13]、β[14,29]、γ[30,45] Hz；每个通道/频带沿 59 个窗口做 Kalman RTS 平滑（Q=0.01、R=1、P0=1），与 `pykalman` 的 `smooth` 数值一致到 1e-15。按发布脚本的循环重算 s01 第一条 trial 的特征，与本实现的 59×32×5 数组最大绝对差为 1.5e-7。
- 复现入口：`tools/emotion/reproduce_fat.py`。支持发布代码的 `repo6_4` 划分（每类 3 训练 + 2 测试 trial）、论文声称的每人 `paper10fold`、以及把全部被试 trial 合并的 `pooled10fold`。训练默认 Adam、lr 1e-3、weight decay 1e-4、batch 32、200 epoch；可开关 Mixup 与频带缩放/正弦扰动。
- DEAP 基准协议对照：`configs/emotion/deap.yaml` 的 `experiments.fat_de_lds` 把 FAT 接到 DEAP 基准协议 v2.1（BP-001）的 1 s LibEER DE-LDS 特征上，用于同划分、同指标对照。该配置不是 FAT 原生预处理。
- 依赖：无新增；RTS 平滑为自实现，已用 `pykalman` 做数值核对。

## 发布代码中的评估口径

以下为对 `3f70685` 源码的核对，不是本项目实验结果：

- `preprocessing/extract_DE_trial.py` 对每人按类取 3 个训练 trial、2 个测试 trial，40 个 trial 中只使用 10 个；标准化统计量在训练与测试拼接后计算（`combined_data`）。
- `run.py` 的 `train_dependent` 每个 epoch 在测试集上评估，并以测试准确率保留最佳模型（`acc_test_best`）；这是测试集参与模型选择。发布代码在连续下降后回载最佳权重；本实现直接保留最佳状态，报告的“最佳测试准确率”同义。
- 报告指标是窗口级准确率，而不是试次级 Macro-F1。
- 论文正文称 DEAP 采用 10 折，且“训练和测试集都包含来自全部被试的数据”；发布代码则是逐被试的 6/4 划分。两种口径均需复现并分别报告。

## 创新点与局限

- 本文件只做忠实移植与协议拆解，不声称 FAT 在公平协议下优于已有模型。
- 1 s LibEER 特征与 FAT 原生 2 s 特征不可直接比较；两套特征分别标注。
- 发布代码的测试集选模与合并标准化属于评估泄漏，复现时必须保留原口径并同时给出移除泄漏后的对照。

## 实验索引

| EXP | 目的 | 记录 |
| --- | --- | --- |
| EXP-003 | 复现 90.10% 口径、拆解窗口/泄露/划分因素，并在 DEAP 基准协议 v2.1 下评估 | [EXP-003](../EXP-003_deap_gap_analysis.md) |
