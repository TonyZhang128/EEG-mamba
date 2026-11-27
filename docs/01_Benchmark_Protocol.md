# Benchmark Protocol

协议 ID：BP-001；版本：v1.1；状态：已确定，用于 EXP-001。

## Task

- 输入：单个试次的 60 s、32 导 EEG 序列，形状 `(32, 7680)`，采样率 128 Hz。
- 预测目标：分别进行两个独立的二分类任务：
  - valence：自评 valence ≥ 5 为 high（1），< 5 为 low（0）。
  - arousal：自评 arousal ≥ 5 为 high（1），< 5 为 low（0）。
- 输出：2 类 logits；推理时取 softmax 概率与阈值 0.5 的类别。
- 分析单位：试次（trial）；训练与评估均按被试独立进行。
- 应用场景：离线、试次级情绪维度分类；不涉及实时解码。

## Dataset

来源、版本、许可证、校验值与本地位置的唯一记录：[data/dataset.json](../data/dataset.json)。此处仅解释纳入/排除标准、被试/会话结构与样本分布。

- DEAP 预处理版（`s01.mat`–`s32.mat`），32 名被试，每名 40 个试次。
- 原始 40 通道（32 EEG + 8 外周生理）；v1 仅使用前 32 导 EEG，外周通道不参与训练与评估。
- 每试次 8064 样本 @128 Hz = 63 s，其中前 3 s（384 样本）为视频前基线。
- 标签为 1–9 连续自评（valence、arousal、dominance、liking），按上述阈值二值化。
- 全数据类别计数：valence 724 high / 556 low；arousal 754 high / 526 low。每个被试每一类均 ≥ 5 个试次（已核验）。
- 许可条款尚未核实，标记为 TODO；未提交原始数据与缓存。

## Preprocessing

- 不额外滤波：DEAP 预处理版已进行 4.0–45.0 Hz 带通与眼电伪迹处理。
- 基线校正：对每个试次、每个通道，减去前 384 样本（3 s 基线）的均值。
- 裁剪：取样本 `[384, 8064)`，得到 7680 样本（60 s）。
- 标准化：按通道 z-score；均值与标准差**只在当前 fold 的训练试次上拟合**，再应用于测试试次。
- 不做数据增强（v1）；不使用任何依赖测试集统计量的变换。
- 模型内部降采样：共享前端 `Conv1d(kernel=16, stride=8)`，将 7680 步降至 960 步（等效 16 Hz）。kernel 宽度不小于 stride，避免明显混叠。

## Data Split

- 协议：被试内分层 5 折交叉验证（within-subject stratified 5-fold CV）。
- 对每名被试的 40 个试次，分别针对 valence 与 arousal 的类别标签，使用 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` 生成折划分。
- 折划分与模型、随机种子无关；LSTM 与 Mamba 使用完全相同的折划分，保证配对比较。
- 每个 fold 使用 32 个训练试次、8 个测试试次；所有 40 个试次恰好被测试一次。
- 不设置独立验证集；超参数在协议中预注册，不使用测试集进行模型选择或早停。
- 泄漏控制：标准化器只拟合训练折；同一试次不会被拆分到不同折；v1 不使用滑窗。

## Baseline

- B1：LSTM（`M-001`），2 层单向 LSTM，hidden 96。
- B2：Mamba（`M-002`），4 个 selective SSM block，d_model 64。
- 两者使用相同风格的卷积前端、池化分类头、优化器、批大小与训练轮数；模型宽度按参数量大致对齐，具体实现以 Method 文档与配置为准。
- v1 不包含经典特征基线（如 band power + SVM）与平凡基线；相关结论不能外推到更强或更简单的基线。

## Metrics

- 主指标：macro-F1。
- 次指标：Accuracy、ROC-AUC。
- 聚合层级：
  1. 每个 fold 在 8 个测试试次上计算指标；
  2. 每名被试对 5 折取均值；
  3. 跨 32 名被试报告均值 ± 标准差（ddof=1）。
- 模型种子：42、43、44；先对每个被试在 3 个种子上取均值，再跨被试汇总。
- 推断性比较：对 32 个被试的配对差值（Mamba − LSTM）使用 Wilcoxon signed-rank 检验；报告均值差与 95% bootstrap CI（1000 次重采样，按被试重采样）。
- 两个任务分别报告；每个任务内对 3 个指标做 Holm 校正；跨任务不做合并校正（探索性）。

## Evaluation Protocol

- 训练：AdamW，lr=1e-3，weight_decay=1e-4，batch_size=8，epochs=100，grad_clip=1.0，交叉熵损失，dropout=0.3。
- 无早停、无验证集；固定训练 100 轮，取最后一轮在测试折上的指标。
- 设备：单进程默认 MPS；多 worker 模式固定使用 CPU；MPS 不可用时需显式 `--device cpu`。固定 Python/NumPy/PyTorch 种子，记录实际设备。
- 每次运行生成独立 Run ID，保存配置、git commit 与 dirty 状态、种子、数据校验值、环境、日志与指标到 `runs/<run-id>/`。
- 正式全量运行前先执行 smoke（2 被试 × 2 折 × 少量 epoch），实测耗时后再申请授权。
- 失败的 Run 保留并记录，不覆盖、不选择性删除。
- 跨被试 LOSO 与跨数据集验证不在 v1 范围内，留待后续协议版本。

## 协议变更

| 版本 | 日期 | 变更及原因 | 影响的 EXP |
| --- | --- | --- | --- |
| v0 | 初始化时 | 草案，待研究设计 | 无 |
| v1 | 2026-11-27 | 确定任务（valence+arousal 二分类）、数据（32 导 EEG）、预处理、被试内 5 折、LSTM/Mamba 基线与指标；依据用户确认的四项决策 | EXP-001 |
| v1.1 | 2026-11-27 | 前端 stride 4→8（kernel 8→16，序列 1920→960，等效 16 Hz），epochs 200→100；原因是纯 PyTorch selective scan 的实测成本，且降采样后仍保留 60 s 试次与慢速情绪动态 | EXP-001 |
