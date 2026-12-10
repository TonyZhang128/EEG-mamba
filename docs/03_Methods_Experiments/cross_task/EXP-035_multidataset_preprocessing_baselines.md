# EXP-035：多数据集预处理有效性基线

> 数据集现状与最终状态见 [数据集目录](../../01_benchmark/01_datasets.md)；B1 LinearSVC 的跨数据集结果见 [结果矩阵](../../06_Results_Matrix.md)。本文件保留实验设计、Run 细节与历史记录。

状态：RQ-005/H-005 已登记，[多数据集基准协议 v1.3（BP-002）](../../archive/Protocol_History.md#bp-002-版本历史) 于 2026-12-08 冻结；全量覆盖核验通过后才进入正式训练与评价。配套方法见 [M-010](M-010_multidataset_preprocessing/Method.md)。NMT 的纳入门槛于 2026-12-08 通过（Zenodo 10909103 `Labels.csv` 与 BIDS sidecar 一一匹配 2417/2417），已完成最小预处理试点与覆盖核验；全量预处理已完成，正式训练已完成采样种子 42（`20261208-nmt-full-preprocess`、`20261208-nmt-formal-b1`）；单种子主结果未显示完整预处理相对格式基线的正向收益，多数据集基准协议要求的种子 43/44 待补。

## 目的与判定标准

验证一个可证伪假设：

- **H-A**：在每个数据集上，完整预处理的 macro-F1 相对格式基线有正提升，且按被试 bootstrap 的 95% CI 下界 > 0。评价层级与统计规则见训练与评价。
- **H-B**：若只有少数任务满足 H-A，则"通用预处理"假设被削弱，预处理应按任务定制。

判定规则按分析前确定的合格任务数预先登记，不根据结果增删任务。NMT 是否合格由 NMT 纳入门槛（G1）在分析前决定。

| 合格任务数 | 判为"支持跨任务收益"的正向任务数 |
| --- | --- |
| 6 | ≥ 4 |
| 5 | ≥ 4 |
| 4 | ≥ 3 |
| ≤ 3 | 不主张跨任务泛化，只报逐任务结果 |

正向任务定义为 Δ(完整预处理−格式基线) 的 95% CI 下界 > 0。其余情况按"任务依赖"或"无证据"报告，不做事后改判。

次要问题（描述性，不做跨数据集合并）：

- 单步边际效应：滤波−格式基线、伪迹剔除−滤波、完整预处理−伪迹剔除；
- Hjorth 是否提供额外信息：B1−B1a；
- ICA 是否优于保守伪迹规则：ICA 臂−伪迹剔除；
- 结论是否依赖特征族：B3−B1（仅 BCI 2a/2b）。

## 数据集、任务与标签

| 数据集 | 路径 | 独立单元 | 任务 | 标签来源 | 规模与已知问题 |
| --- | --- | --- | --- | --- | --- |
| CHB-MIT | `/Volumes/EAGET/CHB-MIT` | patient | seizure vs non-seizure | `chbXX-summary.txt` 的 Seizure Start/End | 24 个 case 目录，24 人均有发作；`chb01` 与 `chb21` 为同一人，合并后 23 个独立 patient；`chb24` 有 summary 和 16 次发作，可纳入。683/686 个 EDF 可映射到 18 导；`chb12_27/28/29` 因参考/单极导联排除，涉及 13 次发作。 [PhysioNet](https://physionet.org/content/chbmit/1.0.0/#methods) |
| HMC | `/Volumes/EAGET/HMC` | subject | 5 类睡眠分期 | `SNXXX_sleepscoring.txt` | 151 人、4 导 EEG、256 Hz、30 s epoch |
| NMT | `/Volumes/EAGET/NMT` | subject（1 被试 = 1 recording） | normal vs abnormal | Zenodo 10909103 `Labels.csv` 的 `recordname` ↔ BIDS sidecar `OriginalFilename` | 2417 条、19 导 EEG、200 Hz、合计 488.96 h（3.7 s–1.87 h）；`Labels.csv` 2002 normal / 415 abnormal；NMT 纳入门槛通过 |
| CUCOVID | `/Volumes/EAGET/CUCOVID` | subject | COVID vs control | `BIDS/Covid-19` / `BIDS/Controls` 目录 | 172 人（87+85）、21 导 EEG、200 Hz；比 OpenNeuro 少 1 名对照。事件表含 photic/recovery 与 discontinuity，主分析需排除光刺激段。 |
| BCI 2a | `/Volumes/EAGET/BCI/mne_data/MNE-bnci-data/database/data-sets/001-2014` | subject | 4 类运动想象 | `.mat` 的 `y` | 9 人、22 导、250 Hz |
| BCI 2b | `.../data-sets/004-2014` | subject | 2 类运动想象 | `.mat` 的 `y` | 9 人、3 导、250 Hz |

标签与窗口规则：

- **CHB-MIT**：4 s 窗口、2 s 步长。窗口与发作区间重叠 ≥ 50% 记正类；无重叠且距最近发作 ≥ 60 s 记负类；其余为不确定窗口，不参与训练和评价。18 导共同双极清单不含 `chb12_27/28/29.edf`（CS2 参考/单极导联，无法映射）；这三个文件共 13 次发作（chb12_27 6 次、chb12_28 1 次、chb12_29 6 次）从主分析排除，chb12 剩余 27 次发作/21 个文件纳入。排除记录写入 `metadata/inventory.json` 与试点报告。
- **HMC**：30 s epoch，取 W/N1/N2/N3/R 五类；`Lights off/on`、`Annotation` 等非分期事件剔除；只用 4 个 EEG 导联。分期时间轴以 `_sleepscoring.edf` 的 annotation 为准，`_sleepscoring.txt` 只做交叉核对并记录偏差。伪迹剔除的 `median ± 8×MAD` 只作质量标记，不剔除窗口；正式执行前按实际 epoch 报告各折五类覆盖，不能只报主导分期被试数。
- **NMT**：4 s 窗口、2 s 步长，标签为 recording 级 normal/abnormal，来源为 Zenodo 10909103 的 `Labels.csv`（`loc` 字段只记录原始 train/eval 划分，不用于本地划分）。NMT 纳入门槛已通过：`recordname` 与本地 2417 个 BIDS sidecar 的 `OriginalFilename` 唯一一一匹配（2417/2417，重复 0，未匹配 0）；2002 normal / 415 abnormal；每个 `sub-*` 恰有一条 recording，以 subject 作分组键。来源版本、哈希、匹配率、重复/未匹配项与被试/类别统计见 [NMT 纳入门槛审计证据](EXP-035_evidence/nmt_g1_audit.json)。
  - 幅度标度：EDF 头把物理量标为 `uV`，但 16-bit 计数对应约 ±3 mV 满量程（LSB ≈ 0.05–0.1 µV），数值实际是 mV；加载时乘 1000 转成 µV，否则典型 std 只有约 0.1 µV，伪迹剔除的 `std < 1 µV` 会误删 99.9% 窗口。该标度写入配置 `unit_scale` 与 Run 元数据。
  - 削顶：NMT EDF 的 physical min/max 等于各通道自身数据范围，数字上下限不是可核验的 ADC 饱和；因此 NMT 关闭 EDF rail 削顶检测（`artifacts.use_edf_rails: false`），伪迹剔除规则只硬剔除 NaN/Inf 与平直通道。
  - 原始 `loc=train/eval` 不用于本地划分；本地按多数据集基准协议的 70/15/15 重新分层，避免把原始实验的 train/eval 泄漏进评价。 [Zenodo 10909103](https://zenodo.org/records/10909103)
- **CUCOVID**：主分析只纳入可核验的无光刺激闭眼静息段，4 s 窗口、2 s 步长。`events.tsv` 的实际 `trial_type` 及别名：`ojos cerrados`（闭眼）、`ojos abiertos`（睁眼）、`discontinuity`（记录间隙）、`photic stimulation`（闪光事件）、`fotoestimulacion`（光刺激块标记）、`recuperacion`（恢复标记）、`LLAMANDO`（通话标注，非刺激）。
  - 闭眼段：从 `ojos cerrados` 到下一个 `ojos abiertos`；连续同类事件合并；遇 `discontinuity` 切开；记录末尾仍闭眼则延伸到 EDF 末尾。
  - 光刺激块：以连续 `photic stimulation` 事件（间隔 > 30 s 视为新块）为主，块起点取首个闪光与邻近 `fotoestimulacion` 的较早者。`recuperacion` 表示恢复期**起点**；恢复终点取其后首个 `ojos abiertos`，没有则取 EDF 末尾。从闭眼段中减去整个 `[光刺激起点, 恢复终点]`。单个孤立闪光且无邻近标记/恢复时只记 `isolated_photic` 质量事件，不单独剔除大段闭眼数据。
  - 边界无法核验：若闪光块后没有 `recuperacion`，或只有标记没有可核验终点，则整段受影响的闭眼段剔除，不做近似裁剪。
  - `recuperacion` 语义：33 名有该标记的被试中 29 名之后没有新的 `ojos abiertos`，EDF 仍继续 32.6–118.6 s（中位 75.0 s）；结合 `fotoestimulacion` 也在闪光开始附近出现，主分析按“恢复期起点”处理，终点取下一段明确睁眼或 EDF 末尾。
  - `LLAMANDO` 不改变主分析区间，但计入 `other_events_inside_closed` 质量标记，报告人数与事件数；若后续确认其代表非静息状态，再作为敏感性分析排除。
  - 正式执行前按 COVID/control 分别报告排除前后的人数、总时长和窗口数；两组剩余覆盖不足时不得进入主矩阵。伪迹剔除后若某被试无有效窗口，在该臂剔除并报告；若测试集某一类全部消失，该任务在该臂不可评价。
- **BCI 2a/2b**：以 `.mat` 的 `trial` 字段（cue 样本点）为锚点，在配置中写死相对 cue 的 `tmin/tmax`（秒），并用 MOABB 的 BNCI2014_001/004 读取结果核对事件对齐；不要使用模糊的"cue 起点取 4 s"。2a 四类，2b 两类。

## 数据划分

先核验各数据集纳入清单，再冻结数据集划分。每个 Run 在 `<dataset>/runs/<run_id>/splits/fold-{k}.json` 保存划分快照及哈希；同一 fold 内所有预处理臂复用同一划分。

| 数据集 | train / val / test | 分层方式 | 划分种子 |
| --- | --- | --- | --- |
| CHB-MIT | 试点 16 / 3 / 4 个独立 patient（正式检验见下） | 合并 `chb01`/`chb21` 后 23 人；按发作次数分高/中/低三层，测试集至少各 1 人；报告每折正类窗口数。 | 42 |
| HMC | 106 / 22 / 23 人 | 按五类比例近似分层 | 42 |
| NMT | 1692 / 363 / 362 人（70/15/15） | 按 normal/abnormal 分层；每个被试恰有一条 recording，`sub-*` 同时是 subject 与 recording ID。train/val/test 的 normal:abnormal 为 1401:291 / 301:62 / 300:62。 | 42 |
| CUCOVID | 目标 70% / 15% / 15%，人数按通过事件检查的被试确定 | 按 COVID/control 分层 | 42 |
| BCI 2a | 试点 6 / 1 / 2 人（正式 LOSO） | 按被试 | 42 |
| BCI 2b | 试点 6 / 1 / 2 人（正式 LOSO） | 按被试 | 42 |

划分文件字段：`dataset, unit, seed, train[], val[], test[], label_counts`。在每个 fold 内，同一 recording 的所有窗口只属于一个 split；重叠窗口不跨 split。

单次留出（CHB 16/3/4、BCI 6/1/2）只用于试点和流水线验收。正式检验采用 grouped CV：

- CHB：5 折 × 5 次重复，按独立 patient 分组；
- BCI 2a/2b：LOSO（9 折），按 subject；
- HMC/CUCOVID/NMT：单次 70/15/15，测试单元分别约 23/26/362，足够；
- 每个 fold 重新拟合 scaler、C 敏感性检查和窗口抽样；
- 若最终不采用 CV，CHB/BCI 标为 exploratory，并从判定规则的合格任务中剔除。

划分文件改为 `splits/fold-{k}.json`，每个 Run 只使用自己的 fold 快照。

## 预处理臂

按 [M-010](M-010_multidataset_preprocessing/Method.md) 的四档预处理与 ICA 臂定义执行。各臂使用同一候选窗口索引。主分母预注册为完整预处理保留窗口（完整预处理与伪迹剔除掩码相同）；格式基线/滤波在同一分母上评价，这一条件在分析中明确写出，并另报各臂全集指标及各类别保留率。B2 使用伪迹剔除 ∩ ICA 臂的窗口；伪迹剔除模型可复用，但指标必须在新的交集上重算。

伪迹剔除于 2026-12-08 修订：硬剔除仅限 NaN/Inf、平直通道（std < 1 µV）和原始 EDF 可核验的 ADC 削顶；`|x| > p99.99` 与 `median ± 8×MAD` 降为质量标记，不再剔除窗口（CHB 仍不使用幅度规则）。每个 Run 必须报告各臂、各类别的 `valid` 保留率及质量标记率；CHB 需单列 `chb01_03` 等受影响记录的修订前后对照。

预注册敏感性分析（不进入主判定）：HMC 在相同 train/val 划分上比较训练时纳入 vs 排除 SN032；CUCOVID 主分析只把 `LLAMANDO` 作质量标记，敏感性分析排除与标记重叠的窗口（零时长按前后各 2 s），复用同一 split/模型并报告两组损失。两项均写入已冻结的 [多数据集基准协议 v1.3](../../archive/Protocol_History.md#bp-002-版本历史)。

## 实验矩阵

| 实验 | 数据集 | 臂 | 采样种子 | 评估配置数 |
| --- | --- | --- | --- | --- |
| B1：log band power + Hjorth | 6 个任务 | 四档预处理 | CHB、NMT 用 3 个；其余全量数据用 1 个 | 12+12+4+4+4+4 = 40 |
| B1a：仅 log band power | 6 个任务 | 四档预处理 | 同上 | 40（共享特征） |
| B2：ICA 消融 | 通过 ICA 纳入门槛（G3）的数据集 | 伪迹剔除 / ICA 臂 | 同上 | 最多 20 项（6 任务满编），复用 B1 的伪迹剔除模型 |
| B3：Riemannian + SVM | BCI 2a/2b | 四档预处理 | 1 | 8 |

NMT 纳入门槛通过后按预注册的 6 任务规则，B1/B1a 各为 40 项；NMT 通过 ICA 纳入门槛后 B2 最多 20 项。正式检验改用 grouped CV 时，运行数为臂数 × 折数（× 重复次数），SVM 仍为秒级到分钟级。**多数据集基准协议 v1.3 已纳入 NMT**（六任务，≥4）；NMT 全量覆盖核验通过前不启动正式训练/评价。本轮只跑最小预处理试点。

窗口上限（仅限制训练集，四个臂完全一致，试点后定最终值）：

| 数据集 | 建议上限 | 说明 |
| --- | --- | --- |
| CHB-MIT | 100k | 发作窗口全留，非发作抽样补齐 |
| NMT | 100k | 按 recording 分层抽样 |
| HMC | 全量（约 127k） | 规模可接受 |
| CUCOVID | 全量（约 34k） | 规模小 |
| BCI | 全量 | 规模小 |

## 训练与评价

- 分类器：`StandardScaler`（训练折拟合）+ `LinearSVC(C=1.0, class_weight='balanced', max_iter=10000)`。
- 主矩阵各臂固定 `C=1.0`。CHB 的 `C ∈ {0.1, 1, 10}` 敏感性检查只使用训练集和验证集，在相同划分与采样下比较格式基线/完整预处理的差值，结果单独报告。主分析始终采用 `C=1.0`。记录各臂的 `ConvergenceWarning` 和 `n_iter_`。
- 指标：macro-F1 为主；balanced accuracy；二分类另报 AUC；多分类另报每类 F1。
- CHB、HMC、BCI 按预定窗口、epoch 或试次评价层级计算各测试被试的指标，跨被试报告 mean ± std。二分类指标遇单一真实类别时将 AUC 与 balanced accuracy 记为缺失，并报告有效被试数。
- CHB 另报事件级次要指标：每个发作是否至少有一个正类窗口、每小时误报数；不作为主判定。
- CUCOVID 在被试级、NMT 在 recording 级取窗口 `decision_function` 的均值，再以 0 为分类阈值，于测试单元之间计算 macro-F1、balanced accuracy 和 AUC。最终置信区间仍以被试为 resampling cluster。
- 配对比较：在同一测试被试集合上比较两个臂。每次 bootstrap（计划 10,000 次）同步重采样两个臂的被试，并在重采样内重算指标差。共用划分的采样种子先计算各自差值，再在同一重采样下对差值取均值。试点评估 Wilcoxon 是否适用。
- 主检验：每个数据集只做一次完整预处理 vs 格式基线；次要步骤只报效应量与 CI，标为探索性，不做跨数据集多重校正。
- 测试集只在最终评价使用；验证集只用于 C 敏感性检查和必要的实现调试。

## 试点与门槛

执行全量前必须通过：

| 门槛 | 检查 | 不通过时的处理 |
| --- | --- | --- |
| 环境与依赖门槛（G0） | 现有 `claude-eeg` 环境通过内存试点。正式落盘前，获准新增并锁定 `zarr`、`pyarrow`，通过往返读写校验，本地可用磁盘 ≥ 40 GB。 | 内存试点可先进行，正式落盘等待依赖授权或磁盘条件满足。 |
| NMT 纳入门槛（G1） | NMT 的 original recording ID 与本地 BIDS recording 可唯一匹配，具备可审计的 normal/abnormal 标签与被试分组键 | **通过（2026-12-08）**：2417/2417 唯一匹配；2002 normal / 415 abnormal；重复与未匹配均为 0；每个 subject 一条 recording。证据见 [nmt_g1_audit.json](EXP-035_evidence/nmt_g1_audit.json)。 |
| CHB 导联映射核验（G2） | CHB 纳入记录按固定顺序映射到共同双极导联，核查通道数、极性和缺失情况 | 按已核验的 18 导候选清单重新核查覆盖率。仍失败则暂停 CHB 全量并报告缺失范围。 |
| ICA 纳入门槛（G3） | ICA 单数据集总耗时 ≤ 2 h；ICLabel 剔除率合理；CHB 发作窗口前后变化可接受 | 该数据集不纳入 B2 |
| 特征抽取时限门槛（G4） | 单数据集特征抽取 ≤ 1 h | 调整窗口上限或分块策略 |
| 泄漏审计门槛（G5） | 泄漏审计单元测试：实际被试 ID 的 split 不相交，scaler 只拟合训练折，所有臂复用相同划分哈希和候选窗口 ID。 | 修复后重跑 |
| 激活门槛（G6） | RQ 与多数据集 Benchmark 协议已登记；DEAP 基准协议（BP-001）只覆盖 DEAP | 完成登记后再进入正式执行；试点可先做 |

每个数据集先从 train split 抽 3 条 recording 核对格式基线→完整预处理 + B1 的数据流、标签、通道、耗时与峰值内存；test 在最终评价前不读标签、不跑模型。小样本不足以覆盖训练和评价类别时，另用合成 fixture 检查流程。全量执行前冻结纳入与划分规则，核算耗时、磁盘和资源预算。

## 多智能体并行执行

| 智能体 | 负责范围 | 优先验收 |
| --- | --- | --- |
| 协调智能体 | 冻结公共入口、schema、配置和评价规则，分配 Run ID 与资源，验收并汇总 | 统一泄漏审计、统计口径和 Run 清单 |
| CHB-MIT | 解析发作时间与双极通道，运行试点 | `chb01`/`chb21` 同折，报告有效发作窗口及各臂保留率 |
| HMC | 核对分期标签、4 导顺序和 30 s epoch | 标签与信号时间轴一致，按被试隔离 |
| NMT | 核查标签来源、ID 映射及被试归属，NMT 纳入门槛通过后运行 | 提交映射覆盖率、两类数量及未匹配原因 |
| CUCOVID | 重建闭眼区间，核查两组纳入率 | 窗口完全落在 EDF 的有效闭眼区间 |
| BCI 2a | 核对 cue、4 类标签及会话 | 独立配置、划分和 Run ID |
| BCI 2b | 复用 BCI 读取逻辑，核对 cue、2 类标签及会话 | 独立配置、划分和 Run ID |

1. 协调智能体先用公共入口验证一个最小流程，并发派发各数据集的只读元数据核查和试点。数据集智能体负责自己的 adapter、配置与 Run，公共实现和依赖只由协调智能体整合。
2. 波形处理初始最多同时运行两个数据集进程，其中最多一个做 CHB 或 NMT 的大规模顺序读取。先关闭各进程内部多进程嵌套，比较串行和双并发的总吞吐、峰值内存及磁盘余量。共享 USB 盘争用使吞吐下降时，串行读盘并并行处理已落盘特征。
3. 每个 Run 仅读原始数据和冻结的公共配置，写入独立的 `<dataset>/runs/<run_id>/`。回报数据及配置版本、划分哈希、各折类别与窗口数、阶段日志、耗时、峰值内存、产物路径和状态。单个任务失败时保留已有产物，其他任务按各自门槛继续。重跑使用新 Run ID。
4. 协调智能体统一检查划分、窗口索引和产物完整性，通过后才纳入汇总清单。统一评价入口执行最终测试。全量运行获授权后按仓库的 `eeg-claude-worker` 约定监控或汇总多份 Run。

## 存储与产物

```
/Users/zinnia/research/dataset/
  <dataset>/
    store/<store_id>/
      eeg.zarr/                 # 格式基线：128 Hz、int16、chunk≈10 s、zstd
      store_manifest.json       # SHA-256、通道、采样率、int16 scale/offset
    runs/<run_id>/
      splits/fold-{k}.json
      index.parquet             # recording_id, subject_id, start, end, label；split 见 fold 文件
      masks/<arm>.parquet       # 伪迹剔除和可选的 ICA 臂
      features/
        B1_A0.parquet  B1_A1.parquet  B1_A2.parquet  B1_A3.parquet
        B1_A2-ICA.parquet       # 仅 B2
        B3_*.parquet            # 仅 BCI
      ica/<recording>.json      # 仅 B2
      scalers/<arm>/<baseline>/fold-{k}-<seed>.json
      dataset_card.md
```

Run 通过 `store_id` + SHA-256 引用共享波形，不复制 `eeg.zarr`。

- 格式基线连续波形按数据集共享一份（约 31 GB/数据集总量），滤波/伪迹剔除/完整预处理由格式基线确定性生成，不重复落盘；Run 不复制波形。
- 特征表与索引合计约 1–2 GB。
- B1a 读取 B1 的频带功率列。协调智能体在 EXP 汇总清单中记录验收通过的 Run ID、产物位置与划分哈希。
- 仓库只提交配置、划分文件、脚本与指标摘要；波形与特征表不提交。

## 算力与时间

- 预处理：读 199 GB 原始数据、重采样/滤波/切窗，约 1–2 h（受 USB 盘读取速度限制）。
- 特征抽取：4 个臂 × 各数据集训练窗口 + 全量验证/测试，试点后按实测更新；初估 2–4 h。
- SVM 训练与评价：约 1–2 h（含 grouped CV）。
- 合计约半天到一天，本地 CPU，不需要 GPU。

## 可追溯信息

- 协议：RQ-005/H-005 已登记，[多数据集基准协议 v1.3](../../archive/Protocol_History.md#bp-002-版本历史) 于 2026-12-08 冻结；全量覆盖核验通过后启动正式训练。
- 配置路径与 SHA-256：`configs/<task>/*.yaml`；每个 Run 的 `effective_config.json` 与 `run.json:config_sha256`。
- 划分清单、数据版本与校验值：试点 rev1 Run 的 `splits/fold-0.json`、`metadata/inventory.json`、store `store_manifest.json`；store/split SHA-256 见 [试点报告](EXP-035_evidence/pilot_report.md#产物与校验)。
- Git commit、dirty 状态、源码快照：`run.json:provenance` 与 `metadata/source.tar.gz`；试点时为 commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`、dirty。
- Python/依赖锁文件、硬件、运行时间：Python 3.10、`pyproject.toml`/`uv.lock` 的 `multidataset` 组；运行时间与峰值内存见各 Run 的 `run.json`。
- 日志、特征表与掩码：`<dataset>/runs/<run_id>/{logs,features,masks}/`。
- NMT 纳入门槛（G1）：`Labels.csv` SHA-256 `41e1364f443dc332977c98f68dac4d21fe5de1e8d45b95058c7f584b77a4f036`（Zenodo 10909103 的 `nmt_scalp_eeg_dataset/Labels.csv`）；审计与试点校验见 [EXP-035_evidence](EXP-035_evidence/nmt_g1_summary.md)。

## 结果

2026-12-08 完成五个数据集的试点（每数据集 3 条 train recording），并在同日按伪迹剔除规则修订、CHB 文件排除和 CUCOVID 无刺激区间规则重跑（`rev1`，store `pilot-v2`），未训练分类器、未评价性能。同日 NMT 纳入门槛（G1）通过后，另用 `20261208-nmt-g1-pilot-rev1-fold0`（store `pilot-v3`）完成最小试点。Run ID、窗口/标签计数、伪迹剔除保留率/质量标记、耗时、峰值内存与阻塞项见 [EXP-035 试点报告](EXP-035_evidence/pilot_report.md)。

- CHB：伪迹剔除整体保留 92.3%，seizure 73.9%；剩余 24 个被拒发作窗口全部是可核验 EDF 削顶。`chb01_03` 发作窗口由 3/21（旧 p99.99 规则）变为 21/21。`chb12_27/28/29` 排除，涉及 13 次发作。
- HMC：`median ± 8×MAD` 已成为质量标记；试点 3 人伪迹剔除保留 62.4%（W 44.3%、N1 18.3%），但 train+val 全量伪迹剔除后有效 109,594/116,334（94.2%）。SN032 因 EDF 削顶只剩 8.2% 窗口；相同验证集纳入 vs 排除 SN032 的 macro-F1 为 0.6216 vs 0.6220，主方案保留 SN032，差异登记为敏感性分析。
- CUCOVID：按“恢复期起点”规则重建后，COVID 87 人/17,161 窗口、control 83 人/19,109 窗口；COVID 41 人有光刺激段、13 人存在不可核验边界，control 2 人有光刺激段。排除后两组覆盖仍充足，可进入主矩阵；`LLAMANDO` 主分析只作质量标记，另做排除敏感性分析。
- NMT：NMT 纳入门槛通过（2417/2417 唯一匹配；2002 normal / 415 abnormal；0 重复、0 未匹配）。最小试点 3 条 train recording（sub-0002/sub-0004 abnormal、sub-0095 normal），窗口 1,030（679/351）；伪迹剔除保留 100%（1,030/1,030），无 flat/clipped/nonfinite，513 个 `amp_mad` 与 100 个高幅值质量标记；store 11 MB，特征抽取 0.81 s，峰值 RSS 527 MB。标签、被试隔离与窗口产物校验见 [nmt_pilot_verify.json](EXP-035_evidence/nmt_pilot_verify.json)，NMT 纳入门槛证据见 [nmt_g1_audit.json](EXP-035_evidence/nmt_g1_audit.json)。
- NMT 覆盖核验（`20261208-nmt-coverage`，多数据集基准协议 v1.3）：通过。train/val/test 的 normal:abnormal 为 1401:291 / 301:62 / 300:62，均满足 train 每类 ≥100、val/test 每类 ≥50；每个 split 两类均出现；split SHA-256 与试点一致。1 条 train normal 记录仅 3.685 s、无 4 s 窗口（1400/1401 可切窗）。证据见 [nmt_coverage.json](EXP-035_evidence/nmt_coverage.json)。
- NMT 全量预处理（`20261208-nmt-full-preprocess`，store `nmt-full-v1`）：2417 条 recording、877,202 窗口；train/val/test 窗口 614,779 / 128,268 / 134,155（normal:abnormal 504,106:110,673 / 106,329:21,939 / 109,961:24,194）。伪迹剔除/完整预处理保留 **100%**（877,202/877,202），无 flat/clipped/nonfinite；`amp_mad` 386,331、高幅值 62,162 为质量标记。store 8.7 GB、特征 3.3 GB；总耗时 1,714.6 s（store 830.7 s、features 704.3 s），峰值 RSS 5.5 GB。store/split/掩码/特征哈希与窗口对齐校验通过。证据见 [nmt_full_preprocess.json](EXP-035_evidence/nmt_full_preprocess.json)。
- NMT 正式训练（`20261208-nmt-formal-b1`，多数据集基准协议 v1.3，**采样种子 42 单种子初步结果**）：test 362 人（62 abnormal / 300 normal），训练窗口按 recording 分层抽 100k。B1 主结果：完整预处理 macro-F1 **0.6245** vs 格式基线 **0.6453**，Δ = **−0.0208**，subject bootstrap 95% CI **[−0.0507, 0.0091]**（跨零，点估计为负）；balanced accuracy 0.7254 vs 0.7452；AUC 0.8214 vs 0.8191。B1a 完整预处理 0.6178 vs 格式基线 0.6502。滤波/伪迹剔除与格式基线接近（NMT 无硬剔除）。**结论：单种子下 NMT 不提供完整预处理正向证据，按“无证据/方向性负向”报告。多数据集基准协议要求 NMT 使用 3 个采样种子（42/43/44）；43/44 待补，补完后按“各种子差值先计算、再在同一 bootstrap 重采样下对差值取均值”汇总，当前结果不得作为最终多任务判定。** 证据见 [nmt_formal_metrics.json](EXP-035_evidence/nmt_formal_metrics.json)。
- 全量覆盖核验（2026-12-08）：HMC test、CUCOVID、BCI 2a/2b、NMT 标签/被试覆盖通过；CHB v1.2 将 chb09 归档 Exploratory、22 人 Primary Cohort 通过。按多数据集基准协议 v1.3，六任务覆盖门槛已满足；NMT 全量预处理与正式训练均已完成。NMT 的完整预处理−格式基线 macro-F1 为 −0.0208（95% CI [−0.0507, 0.0091]），不构成 H-005 的正向证据。

## 正式训练（进行中）

多数据集基准协议 v1.3 后，CUCOVID、BCI 2a、BCI 2b、HMC、CHB Primary 已完成全量预处理与正式训练；NMT 完成采样种子 42 的正式训练。

- CUCOVID `20261208-cucovid-formal-b1`：完整预处理 macro-F1 0.4933 vs 格式基线 0.3452，差值 +0.148，subject bootstrap 95% CI [-0.112, 0.395]；CI 跨零。test 26 人已在冻结前用于敏感性，按 exploratory 报告。
- BCI 2a `20261208-bci2a-formal-loso`：完整预处理 0.3034 ± 0.0651 vs 格式基线 0.2725 ± 0.1105（9 折 LOSO），差值 +0.0309，95% CI [-0.0086, 0.0725]；B3 完整预处理 0.2372 ± 0.0807。
- BCI 2b `20261208-bci2b-formal-loso`：完整预处理 0.6842 ± 0.0691 vs 格式基线 0.6686 ± 0.0668，差值 +0.0156，95% CI [-0.0017, 0.0328]；B3 完整预处理 0.5340 ± 0.0738。
- HMC `20261208-hmc-formal-b1`：完整预处理被试 macro-F1 0.5428 ± 0.0991 vs 格式基线 0.5173 ± 0.1101；pooled 0.5759 vs 0.5518；差值 +0.0255，95% CI [-0.0009, 0.0539]。
- CHB Primary `20261208-chbmit-primary-cv`：22 人 5×5 grouped CV，完整预处理 0.4222 ± 0.0427 vs 格式基线 0.4654 ± 0.0763，Δ = -0.0432，95% CI [-0.0643, -0.0203]；完整预处理显著低于格式基线。chb09 只进入 Exploratory Cohort。

## 风险与替代解释

- **NMT 类别不平衡与异质性**：normal 2002 vs abnormal 415（4.8:1），异常记录来自多种病理，recording 级标签不提供病灶或异常类型。NMT 纳入门槛只解决标签可审计性与映射，不解决类别不平衡、时长跨度（3.7 s–1.87 h）或临床异质性；正式评价须按 recording 级报告 macro-F1、balanced accuracy 与 AUC，并检查测试集两类样本数。
- **NMT 幅度标度与削顶**：源 EDF 的 `uV` 标签与 16-bit 量程不一致，按数据量程推断为 mV 并乘 1000；该推断需在正式冻结前用更多记录或源数据文档复核。EDF physical min/max 由数据范围决定，无法核验 ADC 削顶，故关闭 rail 检测；这会漏掉真实饱和样本，需在正式版本中评估替代规则。
- CHB 发作窗口稀少，测试集 CI 可能很宽；需要报告每个测试病人的发作窗口数。原始 EDF 削顶还会移除部分发作窗口（试点 24/92），全量前需决定记录/通道处理。
- ICA 可能删除发作/异常波，尤其 CHB；ICA 纳入门槛的发作窗口检查是强制的。
- HMC 的完整预处理逐窗口 z-score 会削弱慢波幅度信息，可能表现为负效应；这是可解释结果，不是实现错误。
- CUCOVID 少 1 名对照、sidecar 时长与 EDF 不完全一致；以 EDF 实际时长为准。光刺激段在两组分布不均（试点 41/87 COVID vs 2/83 control），主分析必须排除；`LLAMANDO` 的处理口径仍需冻结。
- BCI 只有 9 名被试，跨被试 CI 会很宽；结论只作方向性参考。
- HMC 只用 4 导 EEG，睡眠分期基线偏弱；结论限于预处理比较，不是睡眠分期 SOTA。SN032 等记录存在 EDF 削顶，硬剔除后只剩 8.2% epoch，可能引入记录级选择偏差。
- 结论绑定在频域 + Hjorth + 线性 SVM 特征族；B3 只能部分检查特征族依赖。
- 本地 CPU 与 USB 盘是主要时间瓶颈；不排除因 I/O 调整窗口上限。

## 技术评估检查清单

1. **NMT（NMT 纳入门槛）**。NMT 纳入门槛已通过，多数据集基准协议 v1.3 已将其纳入六任务矩阵；最小试点与标签/被试覆盖核验均通过。正式训练前仍需复核 mV→µV 标度与削顶规则，并完成全量 store/特征构建。当前五任务结果不受影响，六任务判定尚未执行。
2. **CUCOVID**。保留闭眼方案。睁闭眼状态本身会影响 α 功率，整段混用会引入状态构成差异。冻结划分前确认各组因事件缺失或异常造成的排除人数。
3. **LinearSVC**。保留固定 `C=1.0` 与仅 CHB 的验证集敏感性检查。该主分析衡量预处理对固定分类器的效应。
4. **依赖（环境与依赖门槛）**。`zarr`、`pyarrow` 当前均未声明或锁定。先通过现有环境的内存试点，再申请新增持久化依赖，获批后在独立依赖组中用 `uv` 锁定并校验 Python 3.10 可安装性。

## 正式冻结前需解决的统计与实现问题

- CHB 的 4 名和 BCI 的 2 名测试单元不足以支持 Wilcoxon（n=4 双侧最小 p=0.125，n=2 为 0.5）。正式检验按上文改用 grouped CV；若最终不采用，CHB/BCI 降级为 exploratory。还需冻结每个任务的最少有效独立单元和多任务显著性口径。
- 共同窗口指标估计各臂都能评价的样本表现。正式冻结前定义拒绝窗口的处理规则，并核查 CUCOVID/NMT 的标签单元是否出现所有窗口被拒绝的情况。
- 试点量化 45 Hz 低通后 50/60 Hz 陷波的额外作用，核查 CUCOVID 短闭眼段的滤波边缘及睁眼信号串入情况。检查量化误差、削顶规则的拒绝率与质量标记率，以及逐窗口 z-score 对绝对幅值和 Hjorth `activity` 的影响（完整预处理下 B1 去掉 activity）。B3 已改为与 B1 同信号；若加 8–30 Hz 对照，必须与 `B1_8-30` 配对。
- 4 s 窗口 @128 Hz 的 Welch 只有 2 段，方差偏大；试点报告特征稳定性，若改 `nperseg=512`，所有臂一致应用。

## 结论与后续行动

已完成五个数据集试点、NMT 纳入门槛（G1）与标签/被试覆盖核验，并发布多数据集基准协议 v1.3 将 NMT 纳入六任务。六任务覆盖门槛已满足；下一步是全量 store/特征构建与正式训练/评价，需单独授权后启动。
