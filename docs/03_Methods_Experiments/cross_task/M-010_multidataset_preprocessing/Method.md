# M-010：多数据集预处理与经典基线

状态：试点与伪迹剔除规则修订完成；多数据集基准协议 v1.0（BP-002）已冻结，全量覆盖核验通过后进入正式执行。关联问题：RQ-005（多数据集预处理泛化性）。

## 算法动机

本方法不是新分类器，而是一套可复现的测量协议：在多个公开 EEG 数据集、多种任务上，测量每一步预处理对经典分类器的影响。目标不是刷新 SOTA，而是回答"同一套预处理决策是否跨任务一致有效"。

现有做法的问题：

- 数据集采样率、通道、标签、窗长不同，直接合并会把任务差异和预处理效应混在一起；
- 深度模型带来容量、预训练和训练预算的混杂，不适合作为预处理效应的测量工具；
- 预处理常被当作不可拆的整体，无法判断哪一步有用。

可证伪假设：

- H-A：对每个数据集，完整预处理的 macro-F1 相对格式基线的提升，95% CI 下界 > 0。
- H-B：若 H-A 只在少数任务上成立，则"通用预处理"假设被削弱，预处理应按任务定制。

## 数据契约

- 输入只读：`/Volumes/EAGET/<dataset>`；脚本不写回原始盘。
- 连续波形按数据集写入共享的 `/Users/zinnia/research/dataset/<dataset>/store/<store_id>/eeg.zarr`，不可变；每个 Run 用 `store_id` 和 SHA-256 引用，不复制波形。特征、掩码、指标按 Run 写入 `<dataset>/runs/<run_id>/`。波形与特征不提交到仓库。
- 统一 schema：BIDS-EEG 风格的 sidecar（采样率、参考、单位、通道类型）；缺失字段标 `TODO`，不臆造。
- 格式基线连续波形落盘时记录 `int16` 编解码的 `scale`、`offset` 和物理单位，并另存逐采样 `clipped` 掩码（原始 EDF ADC 数字 min/max 削顶，按目标采样率 max-pool）。所有臂从同一解码波形派生。试点检查往返误差、削顶和掩码一致性。
- 窗口以 `(recording_id, start, end)` 唯一标识，`start`、`end` 是 128 Hz 下的半开采样区间。索引保留 `subject_id` 和标签；split 归属由 `splits/fold-{k}.json` 表达，不写死在窗口索引里。掩码及特征沿用同一窗口键。写入每个 Run 的划分哈希及有效配置支持复核。
- 每个数据集独立建模，不合并训练集；跨数据集只汇总效应方向，不池化绝对指标。

## 预处理管线

顺序固定：

1. 读取连续记录；
2. 通道选择（只保留 EEG，按数据集固定清单）；
3. 重采样到 128 Hz（抗混叠由重采样器内部完成）；
4. 0.5–45 Hz 零相位 FIR 带通（滤波及之后各档）；
5. 工频陷波（CHB 60 Hz；HMC/NMT/BCI 50 Hz；CUCOVID 60 Hz）；
6. 伪迹掩码（伪迹剔除及之后各档）；
7. 切窗（用 `start/end` 索引表达，不复制波形）；
8. 逐窗口 z-score（完整预处理，在特征抽取/训练时计算）。

| 臂 | 内容 |
| --- | --- |
| 格式基线 | 1–3 + 切窗 |
| 滤波 | 格式基线 + 4–5 |
| 伪迹剔除 | 滤波 + 6（保守规则） |
| 完整预处理 | 伪迹剔除 + 8（逐窗口、逐通道 z-score） |
| ICA 臂 | 滤波 + 逐记录 ICA + 6（可选臂，先试点） |

完整预处理的逐窗口 z-score 使 `activity = var(x)` 恒为 1。B1 在完整预处理下使用 7×C 维（去掉 activity）；Hjorth 消融在格式基线到伪迹剔除三档上按 8×C 解释，在完整预处理上只比较 mobility/complexity。该规则写入配置。z-score 分母取 `max(std, 1e-6)`（µV），避免平直通道除零。

伪迹规则（伪迹剔除，2026-12-08 修订）：

- 硬剔除（窗口不可用）：
  - NaN/Inf；
  - 平直：窗口内通道 std < 1 µV；
  - 削顶：窗口内任一采样落在原始 EDF 的 ADC 数字 min/max rail（可核验的源记录削顶）。
- 质量标记（保留窗口，只写入掩码并在报告中报告比例）：
  - 高幅值：`|x|` 超过该记录 99.99 分位；
  - 幅度：超出该记录 `median ± 8×MAD` 的样本占比 > 1%（CHB 不使用此条，避免把发作误标为伪迹）。

规则参数逐记录计算，不跨 split。高幅值与 `median ± 8×MAD` 不再剔除窗口；只有非有限、平直和可核验削顶会写入 `valid=False`。CHB 自多数据集基准协议 v1.1 起使用通道级削顶掩码：窗口内 ≥9/18 通道有效即保留，被屏蔽通道的特征记缺失，训练折中位数填补。阈值使用该 recording 自身统计，属于 per-recording/transductive 规则，不使用标签；报告中明确说明。若需更严格口径，改用固定阈值或只由训练记录估计。

ICA 臂：

- 每条 recording 单独拟合 fastica，最多使用前 10 分钟连续段；
- ICLabel 固定阈值（eye/muscle 概率 > 0.8）剔除成分；
- 记录每条 recording 的成分概率与剔除数，写入 `ica/<recording>.json`；
- 是否纳入某数据集由 EXP-035 的 ICA 纳入门槛决定，不预先限定。

## 特征与分类器

B1（主）：

- 每窗口每通道 5 个 log band power + 3 个 Hjorth，共 8×C 维；
- 频带：δ 0.5–4、θ 4–8、α 8–14、β 14–30、γ 30–45 Hz；
- Welch：`nperseg=min(N,256)`，`noverlap=50%`，频带内平均功率取 `log10(max(p,1e-30))`；4 s 窗口 @128 Hz 只有 2 个 Welch 段，方差偏大；试点报告特征稳定性，若改为 `nperseg=512`，所有臂一致应用；
- Hjorth：`activity=var(x)`，`mobility=sqrt(var(dx)/var(x))`，`complexity=mobility(dx)/mobility(x)`。

B1a（Hjorth 消融）：只用 5 个 log band power，与 B1 共享特征抽取。

B3（Riemannian，仅 BCI）：

- 使用与 B1 相同的臂信号，不额外加 8–30 Hz 滤波；逐窗口协方差，Ledoit-Wolf 收缩；
- 训练集协方差的 Riemannian 均值；切线空间映射；
- LinearSVC。
- 若要做标准 MI 频带对照，另设 `B3_8-30`，并与同样 8–30 Hz 的 `B1_8-30` 比较，不与主 B1 比较。

分类器：

- `StandardScaler`（仅训练折拟合）+ `LinearSVC(C=1.0, class_weight='balanced', max_iter=10000)`；
- 主矩阵所有臂固定 `C=1.0`。只在 CHB-MIT 的验证集做 C 敏感性检查（C ∈ {0.1, 1, 10}），具体比较与报告见 EXP-035；
- 多分类 One-vs-Rest；AUC 用 `decision_function`。

## 泄漏控制

- 先写划分文件，再执行任何拟合步骤；
- 无状态变换（重采样、固定滤波、切窗）可逐记录执行；
- 有拟合参数的步骤（scaler、PCA、切线空间均值）只在训练折拟合；
- 完整预处理的 z-score 是逐窗口统计，不存在跨样本拟合；
- ICA 逐 recording 拟合，recording 不跨 split；
- 重叠窗口只在同一 recording 内，不跨 split；
- 验证集用于实现核查和预先约定的敏感性检查；测试集专用于冻结规则后的最终评价。

## 实现细节

- 代码：`src/common/preprocess/`、`src/common/features/`、`src/common/baselines/`；入口 `scripts/`。
- 配置：`configs/<task>/<dataset>.yaml`。
- 试点复用现有 `scikit-learn` 与 `claude-eeg` 依赖组。持久化使用 `zarr` 和 `pyarrow`，新增依赖需授权并纳入 `uv.lock`。
- 数值：log floor `1e-30`；Hjorth 分母加 `1e-12`；协方差收缩。
- 资源：逐 recording 流式处理，以单进程峰值内存 < 4 GB 为试点目标，使用本地 CPU。并发按数据集隔离，使用各数据集的配置与 Run 目录。公共入口、划分及评价验收按 [EXP-035 的多智能体执行策略](../EXP-035_multidataset_preprocessing_baselines.md#多智能体并行执行) 执行。

## 创新点与局限

- 不是新算法；贡献是测量协议、可复现产物和跨任务方向性证据。
- 结论绑定在"频域 + Hjorth + 线性 SVM"特征族；B3 只在 BCI 上检查特征族依赖。
- 线性模型容量有限，不能外推到深度模型。
- ICA 在临床 EEG 上有删除目标信号的风险。
- 数据集标签质量、缺失与版本差异会限制结论。

## 实验索引

| EXP | 目的 | 记录 |
| --- | --- | --- |
| EXP-035 | 多数据集预处理有效性基线 | [EXP-035](../EXP-035_multidataset_preprocessing_baselines.md) |
