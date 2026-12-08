# EXP-035：多数据集预处理有效性基线

状态：技术评估草案。关联 RQ 待登记（多数据集预处理泛化性）。当前 [BP-001 v2.2](../01_Benchmark_Protocol.md#bp-001-v22--deap-trainvalidationtest) 适用于 DEAP，EXP-035 的正式执行待登记对应 RQ 和 Benchmark 协议。配套方法见 [M-010](M-010_multidataset_preprocessing/Method.md)。

## 目的与判定标准

验证一个可证伪假设：

- **H-A**：在每个数据集上，完整预处理臂 A3 的 macro-F1 相对格式基线 A0 有正提升，且按被试 bootstrap 的 95% CI 下界 > 0。评价层级与统计规则见训练与评价。
- **H-B**：若只有少数任务满足 H-A，则"通用预处理"假设被削弱，预处理应按任务定制。

判定规则按分析前确定的合格任务数预先登记，不根据结果增删任务。NMT 是否合格由 G1 在分析前决定。

| 合格任务数 | 判为"支持跨任务收益"的正向任务数 |
| --- | --- |
| 6 | ≥ 4 |
| 5 | ≥ 4 |
| 4 | ≥ 3 |
| ≤ 3 | 不主张跨任务泛化，只报逐任务结果 |

正向任务定义为 Δ(A3−A0) 的 95% CI 下界 > 0。其余情况按"任务依赖"或"无证据"报告，不做事后改判。

次要问题（描述性，不做跨数据集合并）：

- 单步边际效应：A1−A0、A2−A1、A3−A2；
- Hjorth 是否提供额外信息：B1−B1a；
- ICA 是否优于保守伪迹规则：A2-ICA−A2；
- 结论是否依赖特征族：B3−B1（仅 BCI 2a/2b）。

## 数据集、任务与标签

| 数据集 | 路径 | 独立单元 | 任务 | 标签来源 | 规模与已知问题 |
| --- | --- | --- | --- | --- | --- |
| CHB-MIT | `/Volumes/EAGET/CHB-MIT` | patient | seizure vs non-seizure | `chbXX-summary.txt` 的 Seizure Start/End | 24 个 case 目录，24 人均有发作；`chb01` 与 `chb21` 为同一人，合并后 23 个独立 patient；`chb24` 有 summary 和 16 次发作，可纳入。本地 EDF 数量与可用通道以试点清单为准。 [PhysioNet](https://physionet.org/content/chbmit/1.0.0/#methods) |
| HMC | `/Volumes/EAGET/HMC` | subject | 5 类睡眠分期 | `SNXXX_sleepscoring.txt` | 151 人、4 导 EEG、256 Hz、30 s epoch |
| NMT | `/Volumes/EAGET/NMT` | subject（待核查与 recording 的映射） | normal vs abnormal | **BIDS 副本中缺失**，需 Gate G1 | 2417 条、19 导 EEG，采样率和时长以各 EDF 为准 |
| CUCOVID | `/Volumes/EAGET/CUCOVID` | subject | COVID vs control | `BIDS/Covid-19` / `BIDS/Controls` 目录 | 172 人（87+85）、21 导 EEG、200 Hz；比 OpenNeuro 少 1 名对照 |
| BCI 2a | `/Volumes/EAGET/BCI/mne_data/MNE-bnci-data/database/data-sets/001-2014` | subject | 4 类运动想象 | `.mat` 的 `y` | 9 人、22 导、250 Hz |
| BCI 2b | `.../data-sets/004-2014` | subject | 2 类运动想象 | `.mat` 的 `y` | 9 人、3 导、250 Hz |

标签与窗口规则：

- **CHB-MIT**：4 s 窗口、2 s 步长。窗口与发作区间重叠 ≥ 50% 记正类；无重叠且距最近发作 ≥ 60 s 记负类；其余为不确定窗口，不参与训练和评价。
- **HMC**：30 s epoch，取 W/N1/N2/N3/R 五类；`Lights off/on`、`Annotation` 等非分期事件剔除；只用 4 个 EEG 导联。分期时间轴以 `_sleepscoring.edf` 的 annotation 为准，`_sleepscoring.txt` 只做交叉核对并记录偏差。
- **NMT**：4 s 窗口、2 s 步长，标签为 recording 级 normal/abnormal。本地 `participants.tsv` 只有 `participant_id`、`age`、`sex`。G1 通过前暂停 NMT 监督训练和评价，其余五个任务可独立进入试点。若单独获准获取原始元数据，验证来源版本、recording ID 的唯一匹配、类别覆盖和未匹配项，并核查同一被试是否有多条 recording。整套六任务的判定规则等 G1 通过后才使用。 [Zenodo 10909103](https://zenodo.org/records/10909103)
- **CUCOVID**：只用可核验的闭眼段，4 s 窗口、2 s 步长。本地 `events.tsv` 的 `trial_type` 只有 `ojos cerrados`/`ojos abiertos`，没有 `discontinuity` 事件。区间规则：从 `ojos cerrados` 开始，到下一个 `ojos abiertos` 结束；记录末尾仍闭眼则延伸到 EDF 末尾；连续同类事件合并；若 EDF 头为 `EDF+D` 或存在记录间隙，按间隙切开。窗口必须完整落在单个闭眼区间内。缺少有效窗口时，记录剔除原因及两组保留率。A2 后若某被试无有效窗口，在该臂剔除并报告；若测试集某一类全部消失，该任务在该臂不可评价。预检计数：86/87 名 COVID 和 84/85 名对照至少有 1 个 4 s 闭眼区间，该计数早于波形质量审计。
- **BCI 2a/2b**：以 `.mat` 的 `trial` 字段（cue 样本点）为锚点，在配置中写死相对 cue 的 `tmin/tmax`（秒），并用 MOABB 的 BNCI2014_001/004 读取结果核对事件对齐；不要使用模糊的"cue 起点取 4 s"。2a 四类，2b 两类。

## 数据划分

先核验各数据集纳入清单，再冻结数据集划分。每个 Run 在 `<dataset>/runs/<run_id>/splits/fold-{k}.json` 保存划分快照及哈希；同一 fold 内所有预处理臂复用同一划分。

| 数据集 | train / val / test | 分层方式 | 划分种子 |
| --- | --- | --- | --- |
| CHB-MIT | 试点 16 / 3 / 4 个独立 patient（正式检验见下） | 合并 `chb01`/`chb21` 后 23 人；按发作次数分高/中/低三层，测试集至少各 1 人；报告每折正类窗口数。 | 42 |
| HMC | 106 / 22 / 23 人 | 按五类比例近似分层 | 42 |
| NMT | 70% / 15% / 15%，按被试隔离 | 按 normal/abnormal 分层。若每个被试只有一条 recording，recording ID 可作分组键。 | 42 |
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

按 [M-010](M-010_multidataset_preprocessing/Method.md) 的 A0/A1/A2/A3/A2-ICA 定义执行。各臂使用同一候选窗口索引。主分母预注册为 A3 保留窗口（A3 与 A2 掩码相同）；A0/A1 在同一分母上评价，这一条件在分析中明确写出，并另报各臂全集指标及各类别保留率。B2 使用 A2 ∩ A2-ICA 的窗口；A2 模型可复用，但指标必须在新的交集上重算。

## 实验矩阵

| 实验 | 数据集 | 臂 | 采样种子 | 评估配置数 |
| --- | --- | --- | --- | --- |
| B1：log band power + Hjorth | 6 个任务 | A0/A1/A2/A3 | CHB、NMT 用 3 个；其余全量数据用 1 个 | 12+12+4+4+4+4 = 40 |
| B1a：仅 log band power | 6 个任务 | A0/A1/A2/A3 | 同上 | 40（共享特征） |
| B2：ICA 消融 | 通过 G3 的数据集 | A2 / A2-ICA | 同上 | 最多 20 项（6 任务满编；NMT 阻塞时 7 项 A2-ICA），复用 B1 的 A2 模型 |
| B3：Riemannian + SVM | BCI 2a/2b | A0/A1/A2/A3 | 1 | 8 |

NMT 被 G1 阻塞时，B1/B1a 各为 28 项；判定规则按合格任务数 5 的阈值执行。正式检验改用 grouped CV 时，运行数为臂数 × 折数（× 重复次数），SVM 仍为秒级到分钟级。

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
- 主矩阵各臂固定 `C=1.0`。CHB 的 `C ∈ {0.1, 1, 10}` 敏感性检查只使用训练集和验证集，在相同划分与采样下比较 A0/A3 的差值，结果单独报告。主分析始终采用 `C=1.0`。记录各臂的 `ConvergenceWarning` 和 `n_iter_`。
- 指标：macro-F1 为主；balanced accuracy；二分类另报 AUC；多分类另报每类 F1。
- CHB、HMC、BCI 按预定窗口、epoch 或试次评价层级计算各测试被试的指标，跨被试报告 mean ± std。二分类指标遇单一真实类别时将 AUC 与 balanced accuracy 记为缺失，并报告有效被试数。
- CHB 另报事件级次要指标：每个发作是否至少有一个正类窗口、每小时误报数；不作为主判定。
- CUCOVID 在被试级、NMT 在 recording 级取窗口 `decision_function` 的均值，再以 0 为分类阈值，于测试单元之间计算 macro-F1、balanced accuracy 和 AUC。最终置信区间仍以被试为 resampling cluster。
- 配对比较：在同一测试被试集合上比较两个臂。每次 bootstrap（计划 10,000 次）同步重采样两个臂的被试，并在重采样内重算指标差。共用划分的采样种子先计算各自差值，再在同一重采样下对差值取均值。试点评估 Wilcoxon 是否适用。
- 主检验：每个数据集只做一次 A3 vs A0；次要步骤只报效应量与 CI，标为探索性，不做跨数据集多重校正。
- 测试集只在最终评价使用；验证集只用于 C 敏感性检查和必要的实现调试。

## 试点与门槛

执行全量前必须通过：

| 门槛 | 检查 | 不通过时的处理 |
| --- | --- | --- |
| G0 | 现有 `claude-eeg` 环境通过内存试点。正式落盘前，获准新增并锁定 `zarr`、`pyarrow`，通过往返读写校验，本地可用磁盘 ≥ 40 GB。 | 内存试点可先进行，正式落盘等待依赖授权或磁盘条件满足。 |
| G1 | NMT 的 original recording ID 与本地 BIDS recording 可唯一匹配，具备可审计的 normal/abnormal 标签与被试分组键 | NMT 标记 `blocked`。其余数据集继续各自试点。 |
| G2 | CHB 纳入记录按固定顺序映射到共同双极导联，核查通道数、极性和缺失情况 | 按已核验的 18 导候选清单重新核查覆盖率。仍失败则暂停 CHB 全量并报告缺失范围。 |
| G3 | ICA 单数据集总耗时 ≤ 2 h；ICLabel 剔除率合理；CHB 发作窗口前后变化可接受 | 该数据集不纳入 B2 |
| G4 | 单数据集特征抽取 ≤ 1 h | 调整窗口上限或分块策略 |
| G5 | 泄漏审计单元测试：实际被试 ID 的 split 不相交，scaler 只拟合训练折，所有臂复用相同划分哈希和候选窗口 ID。 | 修复后重跑 |
| G6 | RQ 与多数据集 Benchmark 协议已登记；BP-001 只覆盖 DEAP | 完成登记后再进入正式执行；试点可先做 |

每个数据集先从 train split 抽 3 条 recording 核对 A0→A3 + B1 的数据流、标签、通道、耗时与峰值内存；test 在最终评价前不读标签、不跑模型。小样本不足以覆盖训练和评价类别时，另用合成 fixture 检查流程。全量执行前冻结纳入与划分规则，核算耗时、磁盘和资源预算。

## 多智能体并行执行

| 智能体 | 负责范围 | 优先验收 |
| --- | --- | --- |
| 协调智能体 | 冻结公共入口、schema、配置和评价规则，分配 Run ID 与资源，验收并汇总 | 统一泄漏审计、统计口径和 Run 清单 |
| CHB-MIT | 解析发作时间与双极通道，运行试点 | `chb01`/`chb21` 同折，报告有效发作窗口及各臂保留率 |
| HMC | 核对分期标签、4 导顺序和 30 s epoch | 标签与信号时间轴一致，按被试隔离 |
| NMT | 核查标签来源、ID 映射及被试归属，G1 通过后运行 | 提交映射覆盖率、两类数量及未匹配原因 |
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
      eeg.zarr/                 # A0：128 Hz、int16、chunk≈10 s、zstd
      store_manifest.json       # SHA-256、通道、采样率、int16 scale/offset
    runs/<run_id>/
      splits/fold-{k}.json
      index.parquet             # recording_id, subject_id, start, end, label；split 见 fold 文件
      masks/<arm>.parquet       # A2 和可选的 A2-ICA
      features/
        B1_A0.parquet  B1_A1.parquet  B1_A2.parquet  B1_A3.parquet
        B1_A2-ICA.parquet       # 仅 B2
        B3_*.parquet            # 仅 BCI
      ica/<recording>.json      # 仅 B2
      scalers/<arm>/<baseline>/fold-{k}-<seed>.json
      dataset_card.md
```

Run 通过 `store_id` + SHA-256 引用共享波形，不复制 `eeg.zarr`。

- A0 连续波形按数据集共享一份（约 31 GB/数据集总量），A1/A2/A3 由 A0 确定性生成，不重复落盘；Run 不复制波形。
- 特征表与索引合计约 1–2 GB。
- B1a 读取 B1 的频带功率列。协调智能体在 EXP 汇总清单中记录验收通过的 Run ID、产物位置与划分哈希。
- 仓库只提交配置、划分文件、脚本与指标摘要；波形与特征表不提交。

## 算力与时间

- 预处理：读 199 GB 原始数据、重采样/滤波/切窗，约 1–2 h（受 USB 盘读取速度限制）。
- 特征抽取：4 个臂 × 各数据集训练窗口 + 全量验证/测试，试点后按实测更新；初估 2–4 h。
- SVM 训练与评价：约 1–2 h（含 grouped CV）。
- 合计约半天到一天，本地 CPU，不需要 GPU。

## 可追溯信息

- 协议：本 EXP 与 M-010 为草案，正式执行前登记 RQ 和相应的 Benchmark 协议版本。
- 配置路径与 SHA-256：待填写。
- 划分清单、数据版本与校验值：待填写（复用上一轮审计的 SHA-256 结果）。
- Git commit、dirty 状态、源码快照：待填写。
- Python/依赖锁文件、硬件、运行时间：待填写。
- 日志、指标、特征表与图像路径：待填写。

## 结果

2026-12-08 完成五个数据集的试点（每数据集 3 条 train recording），未训练分类器、未评价性能。Run ID、窗口/标签计数、A2 保留率、耗时、峰值内存与阻塞项见 [EXP-035 试点报告](EXP-035_pilot_report.md)。关键阻塞：CHB 发作窗口 A2 保留 54.3%，HMC 整体 A2 保留 46.3%，CUCOVID 闭眼区间内混入 photic stimulation（39/87 COVID vs 2/83 control）。全量执行前需完成 G6 并决定上述协议变更。

## 风险与替代解释

- **NMT 标签缺失**是当前最大的执行阻塞；没有标签就不能把 NMT 当作监督任务。
- CHB 发作窗口稀少，测试集 CI 可能很宽；需要报告每个测试病人的发作窗口数。
- ICA 可能删除发作/异常波，尤其 CHB；G3 的发作窗口检查是强制的。
- HMC 的 A3 逐窗口 z-score 会削弱慢波幅度信息，可能表现为负效应；这是可解释结果，不是实现错误。
- CUCOVID 少 1 名对照、sidecar 时长与 EDF 不完全一致；以 EDF 实际时长为准。
- BCI 只有 9 名被试，跨被试 CI 会很宽；结论只作方向性参考。
- HMC 只用 4 导 EEG，睡眠分期基线偏弱；结论限于预处理比较，不是睡眠分期 SOTA。
- 结论绑定在频域 + Hjorth + 线性 SVM 特征族；B3 只能部分检查特征族依赖。
- 本地 CPU 与 USB 盘是主要时间瓶颈；不排除因 I/O 调整窗口上限。

## 技术评估检查清单

1. **NMT（G1）**。暂缓纳入监督矩阵。若需要完成原定六任务判定，再授权获取原始标签元数据并核验映射。五任务试点报告实际完成数和逐任务效应。
2. **CUCOVID**。保留闭眼方案。睁闭眼状态本身会影响 α 功率，整段混用会引入状态构成差异。冻结划分前确认各组因事件缺失或异常造成的排除人数。
3. **LinearSVC**。保留固定 `C=1.0` 与仅 CHB 的验证集敏感性检查。该主分析衡量预处理对固定分类器的效应。
4. **依赖（G0）**。`zarr`、`pyarrow` 当前均未声明或锁定。先通过现有环境的内存试点，再申请新增持久化依赖，获批后在独立依赖组中用 `uv` 锁定并校验 Python 3.10 可安装性。

## 正式冻结前需解决的统计与实现问题

- CHB 的 4 名和 BCI 的 2 名测试单元不足以支持 Wilcoxon（n=4 双侧最小 p=0.125，n=2 为 0.5）。正式检验按上文改用 grouped CV；若最终不采用，CHB/BCI 降级为 exploratory。还需冻结每个任务的最少有效独立单元和多任务显著性口径。
- 共同窗口指标估计各臂都能评价的样本表现。正式冻结前定义拒绝窗口的处理规则，并核查 CUCOVID/NMT 的标签单元是否出现所有窗口被拒绝的情况。
- 试点量化 45 Hz 低通后 50/60 Hz 陷波的额外作用，核查 CUCOVID 短闭眼段的滤波边缘及睁眼信号串入情况。检查量化误差、饱和规则的拒绝率，以及逐窗口 z-score 对绝对幅值和 Hjorth `activity` 的影响（A3 下 B1 去掉 activity）。B3 已改为与 B1 同信号；若加 8–30 Hz 对照，必须与 `B1_8-30` 配对。
- 4 s 窗口 @128 Hz 的 Welch 只有 2 段，方差偏大；试点报告特征稳定性，若改 `nperseg=512`，所有臂一致应用。

## 结论与后续行动

已核对 NMT 表头、CUCOVID 事件表和现有依赖，并登记按数据集并行的执行方案。试点与全量实验待执行。
