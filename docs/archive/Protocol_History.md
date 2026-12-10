# 历史协议（冻结快照）

> 本文件保存被历史 EXP/Run 引用、但已从当前协议正文移除的版本。当前协议见 [../01_Benchmark_Protocol.md](../01_Benchmark_Protocol.md)。来源：git `9982b6b` 的 `docs/01_Benchmark_Protocol.md`，2026-12-09 归档。正文相对链接已按归档位置调整，文本内容未改。

## BP-001 v1.1

保留原因：EXP-001 的历史 Run 引用 v1.1。

协议 ID：BP-001；版本：v1.1；状态：已确定，用于 EXP-001。

### Task

- 输入：单个试次的 60 s、32 导 EEG 序列，形状 `(32, 7680)`，采样率 128 Hz。
- 预测目标：分别进行两个独立的二分类任务：
  - valence：自评 valence ≥ 5 为 high（1），< 5 为 low（0）。
  - arousal：自评 arousal ≥ 5 为 high（1），< 5 为 low（0）。
- 输出：2 类 logits；推理时取 softmax 概率与阈值 0.5 的类别。
- 分析单位：试次（trial）；训练与评估均按被试独立进行。
- 应用场景：离线、试次级情绪维度分类；不涉及实时解码。

### Dataset

来源、版本、许可证、校验值与本地位置的唯一记录：[DEAP 数据清单](../deap_dataset.json)。此处仅解释纳入/排除标准、被试/会话结构与样本分布。

- DEAP 预处理版（`s01.mat`–`s32.mat`），32 名被试，每名 40 个试次。
- 原始 40 通道（32 EEG + 8 外周生理）；v1 仅使用前 32 导 EEG，外周通道不参与训练与评估。
- 每试次 8064 样本 @128 Hz = 63 s，其中前 3 s（384 样本）为视频前基线。
- 标签为 1–9 连续自评（valence、arousal、dominance、liking），按上述阈值二值化。
- 全数据类别计数：valence 724 high / 556 low；arousal 754 high / 526 low。每个被试每一类均 ≥ 5 个试次（已核验）。
- 许可条款尚未核实，标记为 TODO；未提交原始数据与缓存。

### Preprocessing

- 不额外滤波：DEAP 预处理版已进行 4.0–45.0 Hz 带通与眼电伪迹处理。
- 基线校正：对每个试次、每个通道，减去前 384 样本（3 s 基线）的均值。
- 裁剪：取样本 `[384, 8064)`，得到 7680 样本（60 s）。
- 标准化：按通道 z-score；均值与标准差**只在当前 fold 的训练试次上拟合**，再应用于测试试次。
- 不做数据增强（v1）；不使用任何依赖测试集统计量的变换。
- 模型内部降采样：共享前端 `Conv1d(kernel=16, stride=8)`，将 7680 步降至 960 步（等效 16 Hz）。kernel 宽度不小于 stride，避免明显混叠。

### Data Split

- 协议：被试内分层 5 折交叉验证（within-subject stratified 5-fold CV）。
- 对每名被试的 40 个试次，分别针对 valence 与 arousal 的类别标签，使用 `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` 生成折划分。
- 折划分与模型、随机种子无关；LSTM 与 Mamba 使用完全相同的折划分，保证配对比较。
- 每个 fold 使用 32 个训练试次、8 个测试试次；所有 40 个试次恰好被测试一次。
- 不设置独立验证集；超参数在协议中预注册，不使用测试集进行模型选择或早停。
- 泄漏控制：标准化器只拟合训练折；同一试次不会被拆分到不同折；v1 不使用滑窗。

### Baseline

- B1：LSTM（`M-001`），2 层单向 LSTM，hidden 96。
- B2：Mamba（`M-002`），4 个 selective SSM block，d_model 64。
- 两者使用相同风格的卷积前端、池化分类头、优化器、批大小与训练轮数；模型宽度按参数量大致对齐，具体实现以 Method 文档与配置为准。
- v1 不包含经典特征基线（如 band power + SVM）与平凡基线；相关结论不能外推到更强或更简单的基线。

### Metrics

- 主指标：macro-F1。
- 次指标：Accuracy、ROC-AUC。
- 聚合层级：
  1. 每个 fold 在 8 个测试试次上计算指标；
  2. 每名被试对 5 折取均值；
  3. 跨 32 名被试报告均值 ± 标准差（ddof=1）。
- 模型种子：42、43、44；先对每个被试在 3 个种子上取均值，再跨被试汇总。
- 推断性比较：对 32 个被试的配对差值（Mamba − LSTM）使用 Wilcoxon signed-rank 检验；报告均值差与 95% bootstrap CI（1000 次重采样，按被试重采样）。
- 两个任务分别报告；每个任务内对 3 个指标做 Holm 校正；跨任务不做合并校正（探索性）。

### Evaluation Protocol

- 训练：AdamW，lr=1e-3，weight_decay=1e-4，batch_size=8，epochs=100，grad_clip=1.0，交叉熵损失，dropout=0.3。
- 无早停、无验证集；固定训练 100 轮，取最后一轮在测试折上的指标。
- 历史运行支持单进程 MPS 和多 worker CPU。当前入口的设备选择见 [训练设备](../../README.md#13-训练设备)。固定 Python/NumPy/PyTorch 种子，记录实际设备。
- 每次运行生成独立 Run ID，保存配置、git commit 与 dirty 状态、种子、数据校验值、环境、日志与指标到 `runs/<run-id>/`。
- 正式全量运行前先执行 smoke（2 被试 × 2 折 × 少量 epoch），实测耗时后再申请授权。
- 失败的 Run 保留并记录，不覆盖、不选择性删除。
- 跨被试 LOSO 与跨数据集验证不在 v1 范围内，留待后续协议版本。

### 协议变更

| 版本 | 日期 | 变更及原因 | 影响的 EXP |
| --- | --- | --- | --- |
| v0 | 初始化时 | 草案，待研究设计 | 无 |
| v1 | 2026-11-27 | 确定任务（valence+arousal 二分类）、数据（32 导 EEG）、预处理、被试内 5 折、LSTM/Mamba 基线与指标；依据用户确认的四项决策 | EXP-001 |
| v1.1 | 2026-11-27 | 前端 stride 4→8（kernel 8→16，序列 1920→960，等效 16 Hz），epochs 200→100；原因是纯 PyTorch selective scan 的实测成本，且降采样后仍保留 60 s 试次与慢速情绪动态 | EXP-001 |

## BP-002 版本历史

### BP-002 v1.3 (frozen 2026-12-08) · NMT 纳入修订

状态：已冻结（v1.3，2026-12-08；替代 v1.2 及 v1.1 中的 NMT 状态）。本节与 v1.2 的 CHB 队列修订共同构成当前协议；v1.1 节的其余规则继续有效，其中 NMT `blocked` 与“五项主任务 / 合格任务数 5”由本节替代。**不修改任何已有质量控制算法或阈值。**

#### 版本变更

- **v1.3（2026-12-08）**：NMT Gate G1 通过，NMT 纳入主分析，合格任务数由 5 增至 6。Zenodo 10909103 `Labels.csv` 的 2417 个 `recordname` 与本地 BIDS sidecar 的 `OriginalFilename` 唯一匹配 **2417/2417**（重复 0、未匹配 0）；2002 normal / 415 abnormal；每个 subject 恰有一条 recording。审计见 [`EXP-035_evidence/nmt_g1_audit.json`](../03_Methods_Experiments/cross_task/EXP-035_evidence/nmt_g1_audit.json)。
- NMT 任务为 recording 级 **normal vs abnormal**；4 s 窗口、2 s 步长；19 导 EEG（排除 A1/A2 参考）；200 → 128 Hz；50 Hz 陷波。
- NMT 标度：源 EDF 头标 `uV`，但 16-bit 计数对应约 ±3 mV 满量程，数值实为 mV；固定 `unit_scale: 1000` 转为 µV。该选择由 EDF 量程与临床 EEG ADC 分辨率支持，正式结果必须报告。
- NMT EDF 的 physical min/max 等于各通道自身数据范围，数字 rail 不是可核验的 ADC 饱和；关闭 `use_edf_rails`，A2 仅硬剔除 NaN/Inf 与平直（std < 1 µV）。该数据集级处理需在敏感性分析中复核。
- 本地划分：**1692 / 363 / 362**（seed 42，按 label 分层）；train/val/test 的 normal:abnormal 为 **1401:291 / 301:62 / 300:62**。原始 `loc=train/eval` 不用于本地划分，避免原始实验划分进入本地评价。

#### NMT 最低覆盖要求（frozen）

- 每个 split 必须同时含 normal 与 abnormal；train 每类 ≥100 个独立 subject，val/test 每类 ≥50 个独立 subject（参照 CUCOVID 的每组 ≥50）。
- 当前证据：train 1401/291、val 301/62、test 300/62，满足下限。
- NMT 正式训练/评价以全量覆盖核验通过为前提；Run `20261208-nmt-coverage` 已于 2026-12-08 通过。若后续复核未通过，合格任务数降为 5，按 v1.1 的五任务规则（≥4）报告。

#### NMT 当前证据

NMT 的 G1、覆盖核验、全量预处理与正式训练状态统一见 [07_Datasets.md](../01_Benchmark_Protocol.md)；B1 LinearSVC 的 A0/A3 指标见 [08_Results_Matrix.md](../06_Results_Matrix.md)。本节只保留协议要求，不复制逐 Run 状态。

#### 统计口径（v1.3）

- 六项主任务：CHB/HMC/CUCOVID/BCI 2a/BCI 2b/NMT；NMT 以 recording 级窗口 `decision_function` 均值评价，bootstrap cluster 为 subject。
- 合格任务数 6：≥4 个任务 CI 下界 > 0 才主张跨任务收益；若 NMT 覆盖核验未通过，按 5 个任务 ≥4 报告，不做事后改判。

### BP-002 v1.2 (frozen 2026-12-08) · CHB-MIT 队列修订

状态：已冻结（v1.2，2026-12-08；替代 v1.1 的 CHB 纳入结果）。**不修改任何质量控制算法或阈值**：仍为 18 导、通道级削顶掩码、≥9/18 有效通道、A3 发作窗口保留率 ≥50%。

#### 版本变更

- CHB-MIT Primary Cohort 定为 **22 名患者**：chb01, chb02, chb03, chb04, chb05, chb06, chb07, chb08, chb10, chb11, chb12, chb13, chb14, chb15, chb16, chb17, chb18, chb19, chb20, chb22, chb23, chb24。
- **chb09 排除**：v1.1 通道级规则下仅 62/139 个发作窗口有效（44.6%），平均有效通道 8.46（低于 9/18 门槛），低于 50% 保留率。chb09 的 62 个有效窗口与 139 个候选窗口全部保留，归档为 **CHB-MIT Exploratory Cohort**，不参与主分析训练和评价，也不用于主结果。
- 其余 22 名 patient 在 v1.1 规则下均满足“≥5 个有效发作窗口且保留率 ≥50%”，CHB Primary Cohort 覆盖门槛通过。
- 队列清单：`/Users/zinnia/research/dataset/chbmit/runs/20261208-chbmit-cohort-v12/metadata/chbmit_cohort.json`（候选/有效窗口、保留率、独立发作事件、平均有效通道数）。
- Primary 全量预处理、CUCOVID/BCI/HMC 的正式训练状态见 [07_Datasets.md](../01_Benchmark_Protocol.md)；A3−A0 指标见 [08_Results_Matrix.md](../06_Results_Matrix.md)。本节不再复制逐任务状态。

### BP-002 v1.1 (frozen 2026-12-08) · 多数据集预处理 Benchmark

状态：已冻结（v1.1，2026-12-08；替代 v1.0）。关联 RQ-005 / H-005 / [M-010](../03_Methods_Experiments/cross_task/M-010_multidataset_preprocessing/Method.md) / [EXP-035](../03_Methods_Experiments/cross_task/EXP-035_multidataset_preprocessing_baselines.md)。冻结后先执行全量覆盖核验，通过后才进入正式训练与评价。

#### 版本变更

- **v1.1（2026-12-08）**：CHB-MIT 的 A2 削顶处理由“窗口内任一通道削顶即剔除整窗”改为**通道级掩码**：一个窗口内至少 **9/18** 个通道同时满足非削顶、非平直、非 NaN/Inf，窗口才保留；被削顶/平直/非有限的通道在该窗口屏蔽。被屏蔽通道的特征记缺失，训练折用该特征的中位数填补后再 `StandardScaler`。其余任务的 A2 规则不变。v1.1 需重新通过 CHB 覆盖核验。
- v1.0：窗口级削顶剔除，CHB 5 名 patient 未通过 50% 保留率门槛。

#### 冻结确认

| 项目 | 冻结规则 |
| --- | --- |
| CHB-MIT | 固定 18 导共同双极；通道级削顶掩码（窗口内 ≥9/18 通道有效才保留；屏蔽通道特征记缺失并在训练折中位数填补）；p99.99 与幅度只作质量标记；`chb12_27/28/29` 排除（13 次发作） |
| HMC | 固定 4 导；保留 SN032；主分析使用统一逐窗 A2 掩码；SN032 纳入/排除仅作为敏感性分析 |
| CUCOVID | `recuperacion` 表示恢复期起点，排除到下一明确 `ojos abiertos` 或 EDF 末尾；`LLAMANDO` 主分析只作质量标记，排除重叠窗口仅作敏感性分析 |
| 统计口径 | 六项主任务（v1.3 起含 NMT：CHB/HMC/CUCOVID/BCI 2a/BCI 2b/NMT）在查看正式测试结果前锁定；ICA/B2 等 G3 |

**冻结前敏感性使用记录**：CUCOVID 的 26 人 test split（13 COVID / 13 control）已在冻结前用于 `LLAMANDO` 敏感性分析（Run `20261208-cucovid-llamando-sensitivity`），主模型与过滤模型的 subject-level 指标均为 macro-F1 0.4933、balanced accuracy 0.5000、AUC 0.6509。该结果仅用于协议冻结前的可行性检查，不作为正式测试结果或 H-005 证据；正式评价时必须如实标注该历史，CUCOVID 的确认性结论按 exploratory 处理，除非另有独立重复。

#### Task 与 Dataset 纳入

| 任务 | 独立单元 | 标签 | 主分析范围 |
| --- | --- | --- | --- |
| CHB-MIT | patient（`chb01`+`chb21` 合并，23 人） | seizure vs non-seizure | 683/686 EDF 的 18 导共同双极；`chb12_27/28/29` 排除，涉及 13 次发作 |
| HMC | subject（151 人） | W/N1/N2/N3/R | 4 导 EEG，30 s epoch，以 `_sleepscoring.edf` annotation 为准 |
| CUCOVID | subject（170 人可评价） | COVID vs control | 无光刺激闭眼静息段；排除 photic/recovery 与不可核验边界 |
| BCI 2a | subject（9 人） | 4 类运动想象 | 22 EEG，cue+[2,6] s |
| BCI 2b | subject（9 人） | 2 类运动想象 | 3 EEG，cue+[3,7.5] s |
| NMT | subject（2417 人） | normal/abnormal | v1.3 起纳入（G1 已通过）：4 s/2 s、19 导 EEG、200→128 Hz；标度与覆盖要求见 v1.3 节 |

排除规则和文件级原因必须写入 Run 的 `metadata/inventory.json`，不得只写在报告中。

#### 预处理与 A2

- 共用 A0/A1/A2/A3 定义见 M-010；所有臂共享同一候选窗口索引。
- A2 硬剔除仅限：NaN/Inf、平直（std < 1 µV）、原始 EDF 可核验 ADC 削顶。`|x| > p99.99` 与 `median ± 8×MAD` 只作质量标记，不剔除窗口（CHB 不使用幅度规则）。
- A0 存储同时保存逐采样 `clipped` 掩码；Run 报告必须给出各臂/类别 `valid` 保留率和质量标记率。
- CUCOVID 光刺激块从首个闪光/`fotoestimulacion` 到后续 `recuperacion`；无 `recuperacion` 时整段剔除。`LLAMANDO` 只作质量标记，敏感性分析另行登记。
- HMC 必须按实际 epoch 报告 train/val/test 五类覆盖；不能只报主导分期被试数。

#### Data Split 与统计

- CHB：5 折 × 5 次重复，按独立 patient 分组，按发作负担分层；正式检验前报告每个测试病人的阳性窗口数。
- BCI 2a/2b：LOSO（9 折），按 subject 隔离。
- HMC/CUCOVID：单次约 70/15/15，按主导分期/分组近似分层；先核验纳入清单再冻结。
- 每个 fold 重新拟合 scaler、特征选择和任何切线空间参考；测试集只在最终评价读取。
- 主指标 macro-F1；另报 balanced accuracy、AUC、每类 F1。二分类单类真实标签时 AUC/balanced accuracy 记缺失。
- 主检验：每个任务一次 A3 vs A0；按独立单元 bootstrap 10,000 次，报告配对差值均值与 95% CI。次要步骤（A1−A0、A2−A1、A3−A2、B1−B1a、B3−B1）标为探索性，不做跨数据集多重校正。
- 合格任务数 5（v1.3 起为 6，NMT G1 已通过）：≥4 个任务 CI 下界 > 0 才主张跨任务收益；否则按任务依赖或无证据报告。
- CHB 的 C 敏感性检查只用训练集/验证集，C ∈ {0.1, 1, 10}；主分析固定 C=1.0。

#### 窗口上限

CHB 100k（发作窗口全留，非发作抽样补齐）；HMC 全量（约 127k）；CUCOVID 全量；BCI 全量。所有臂使用同一上限和候选窗口。

#### 敏感性分析（预注册）

| 分析 | 主方案 | 敏感性方案 | 报告口径 |
| --- | --- | --- | --- |
| HMC SN032 | 保留 SN032，统一逐窗 A2 掩码 | 相同 train/val 划分，训练集纳入 vs 排除 SN032；同一验证集 | val macro-F1 / balanced accuracy / 每类 F1；不进入主判定。Run `20261208-hmc-sn032-sensitivity`：0.6216 vs 0.6220 |
| CUCOVID LLAMANDO | 只作质量标记，不改变窗口 | 同一 split/模型；排除与标记重叠窗口，零时长标记按前后各 2 s；报告两组损失窗口/被试与 subject-level 指标 | 主分析不变；敏感性单独报告，不参与 H-005 判定。Run `20261208-cucovid-llamando-sensitivity`：test 损失 control 16/1 人、COVID 4/1 人，subject-level 指标与主模型一致 |

#### 最低覆盖要求与验收证据（frozen）

| 任务 | 最低覆盖要求 | 当前证据 |
| --- | --- | --- |
| CHB-MIT | 每个纳入的测试 patient 在 A3 下至少 5 个发作窗口，且发作窗口保留率 ≥ 50%；不足者在该臂剔除并报告 | Primary 22/22 通过；chb09 62/139（44.6%）归档 Exploratory，不参与主分析。详见 [07_Datasets.md](../01_Benchmark_Protocol.md) |
| HMC | train/val/test 每一折的 W/N1/N2/N3/R 各至少 100 个 A2 有效 epoch；SN032 敏感性分析单独报告 | Run `20261208-hmc-test-coverage`：test 有效 W 3,403 / N1 2,088 / N2 7,619 / N3 3,748 / R 2,835，全部通过。Run `20261208-hmc-sn032-sensitivity`：train 9,375–34,220、val 2,056–6,663；纳入 vs 排除 SN032 的 val macro-F1 0.6216 vs 0.6220 |
| CUCOVID | 排除后每组至少 50 名被试、5,000 个窗口，且保留 ≥80% 可评价被试；不足则不得进入主矩阵 | COVID 87 人/17,161 窗口，control 83 人/19,109 窗口；恢复期按起点规则处理 |
| BCI 2a/2b | 每个 LOSO 测试 subject 的每个类别至少 10 个试次 | Run `20261208-bci2a-loso-coverage` / `20261208-bci2b-loso-coverage`：2a 每人每类 72，2b 每人每类 200，全部 9 人通过 |
| NMT | v1.3 起：train 每类 ≥100、val/test 每类 ≥50 个独立 subject，且每个 split 两类均出现 | G1 与覆盖核验均通过；train 1401/291、val 301/62、test 300/62。详见 [07_Datasets.md](../01_Benchmark_Protocol.md) |

覆盖不足时只报告该任务/该臂的可用子集，不改变其他任务；所有剔除原因写入 Run 的 `metadata/inventory.json`。六项主任务（v1.3 起含 NMT）的纳入范围、覆盖下限和统计口径必须在查看测试结果前冻结。

#### 全量覆盖核验状态

六任务覆盖状态、CHB Primary/Exploratory 队列与最终结果统一见 [07_Datasets.md](../01_Benchmark_Protocol.md) 与 [08_Results_Matrix.md](../06_Results_Matrix.md)。本节不再复制逐任务 status。

#### 激活条件（G6）

1. RQ-005/H-005 登记并冻结 BP-002 版本；
2. G0–G5 通过并记录证据；
3. CUCOVID 排除前后两组人数/时长/窗口数满足预设覆盖下限；
4. HMC SN032 等削顶记录的通道/记录处理已决定；
5. CHB 削顶造成的发作窗口损失已报告并获准；
6. 数据版本、配置、划分哈希、Run ID 与统计口径已写入 Run 记录；
7. NMT 全量覆盖核验通过并记录（train 每类 ≥100、val/test 每类 ≥50 个独立 subject）。
