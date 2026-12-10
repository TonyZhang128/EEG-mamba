# EXP-035 多数据集预处理试点报告

> 数据集现状见 [数据集目录](../../../01_benchmark/01_datasets.md)；跨数据集结果见 [结果矩阵](../../../06_Results_Matrix.md)。本文件保留试点记录。

状态：试点完成；多数据集基准协议 v1.2（BP-002）已冻结；CUCOVID/BCI 全量预处理与正式训练已启动，HMC 全量预处理运行中，CHB Primary Cohort 待全量特征。日期：2026-12-08。关联 [EXP-035](../EXP-035_multidataset_preprocessing_baselines.md)、[M-010](../M-010_multidataset_preprocessing/Method.md) 与 [多数据集基准协议 v1.3](../../../archive/Protocol_History.md#bp-002-版本历史)。本轮只验证格式基线→完整预处理 + B1/B1a/B3 的数据流、标签、通道、耗时与内存；不训练分类器，不评价性能。

本报告对应伪迹剔除规则修订后的 `rev1` Run（store `pilot-v2`）。此前的 `pilot-v1` Run 保留作修订前对照。NMT 在纳入门槛（G1）通过后单独运行最小试点（store `pilot-v3`），其标签映射证据见 [nmt_g1_audit.json](nmt_g1_audit.json)。

## Run 清单

数据：`/Volumes/EAGET`（只读）。输出：`/Users/zinnia/research/dataset/<dataset>/{store,runs}`。Git commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`，工作区 dirty。

| 数据集 | rev1 Run ID | 独立单元 | train/val/test | 试点 recording |
| --- | --- | --- | --- | --- |
| CHB-MIT | `20261208-174014_multidataset-pilot-rev1-fold0_chbmit` | 23 patient（chb01+chb21 合并） | 16/3/4 | chb01_03, chb03_01, chb07_12 |
| HMC | `20261208-174014_multidataset-pilot-rev1-fold0_hmc` | 151 subject | 106/22/23 | SN002, SN032, SN043 |
| CUCOVID | `20261208-cucovid-rev3-pilot` | 170 subject | 118/26/26 | sub-001, sub-033, sub-055 |
| BCI 2a | `20261208-174014_multidataset-pilot-rev1-fold0_bci2a` | 9 subject | 6/1/2 | A02T, A03T, A05T |
| BCI 2b | `20261208-174014_multidataset-pilot-rev1-fold0_bci2b` | 9 subject | 6/1/2 | B02T, B03T, B05T |
| NMT | `20261208-nmt-g1-pilot-rev1-fold0` | 2417 subject（1 被试 = 1 recording） | 1692/363/362 | sub-0002, sub-0004, sub-0095 |

每个 Run 目录包含 `splits/fold-0.json`（含 SHA-256）、`index.parquet`、`masks/{A0,A1,A2,A3}.parquet`、`features/{B1,B1a,B3}_*.parquet`、`run.json`、`dataset_card.md`、`metadata/` 与 `logs/pilot.log`。五个数据集的格式基线波形在 `<dataset>/store/pilot-v2/eeg.zarr`，NMT 在 `<dataset>/store/pilot-v3/eeg.zarr`，同时保存逐采样 `clipped` 掩码；Run 只引用 `store_sha256`。

### 读取与通道映射

| 数据集 | 通道 | 原生采样率 → 128 Hz | 窗/步长 | 标签 |
| --- | --- | --- | --- | --- |
| CHB-MIT | 18 导共同双极（`T8-P8-0`→`T8-P8`） | 256 → 128 | 4 s / 2 s | seizure vs non-seizure |
| HMC | `EEG F4-M1/C4-M1/O2-M1/C3-M2` | 256 → 128 | 30 s / 30 s | W/N1/N2/N3/R |
| CUCOVID | 21 EEG（排除 ECG、`25+`） | 200 → 128 | 4 s / 2 s | COVID vs control |
| BCI 2a | 22 EEG（丢弃 3 EOG） | 250 → 128 | 4 s，cue+[2,6] | 4 类运动想象 |
| BCI 2b | `C3/Cz/C4`（丢弃 3 EOG） | 250 → 128 | 4.5 s，cue+[3,7.5] | 左右手 |
| NMT | 19 EEG（排除滤波/伪迹剔除；加载时 ×1000 把 mV 数值转为 µV） | 200 → 128 | 4 s / 2 s | normal vs abnormal（recording 级） |

## 门槛状态

| 门槛 | 本轮结果 |
| --- | --- |
| 环境与依赖门槛（G0） | 通过。`zarr 2.18.3`、`pyarrow 25.0.1`、`moabb 1.4.3` 加入 `multidataset` 依赖组并锁定；磁盘 ≥ 40 GB。MOABB 1.5.0 因移除 `BNCI2014001` 别名而破坏 braindecode 1.2.0 导入，故固定为 1.4.x。 |
| NMT 纳入门槛 | **通过（2026-12-08）**。Zenodo 10909103 `Labels.csv` 的 2417 个 `recordname` 与 2417 个 BIDS sidecar 的 `OriginalFilename` 唯一匹配（匹配率 1.000000；重复 0；未匹配 0）。2002 normal / 415 abnormal；每个 subject 恰有一条 recording。证据：[nmt_g1_audit.json](nmt_g1_audit.json) 与 [nmt_g1_summary.md](nmt_g1_summary.md)。 |
| CHB 导联映射核验（G2） | 通过（带排除）。686 个 CHB EDF 中 683 个可映射到统一 18 导双极清单；`chb12_27/28/29.edf` 为 CS2 参考或单极导联，已从主分析排除，涉及 13 次发作（6+1+6）。 |
| ICA 纳入门槛（G3） | 未执行。本轮不做 B2/ICA，无法判定 ICA 耗时与剔除率。 |
| 特征抽取时限门槛（G4） | 试点通过。各数据集特征抽取 0.67–6.2 s（3 条 recording），远低于 1 h；全量外推仍待实测。 |
| 泄漏审计门槛（G5） | 通过。split 以 patient/subject 为单元且互斥；四个臂共用同一候选窗口 ID；`StandardScaler` 只在训练行拟合。新增 NMT 映射/窗口测试后，`tests/unit` 全套 114 项通过。 |
| 激活门槛（G6） | 通过（2026-12-08）。RQ-005/H-005 已登记，多数据集基准协议 v1.3 已冻结（NMT 纳入门槛（G1）通过并纳入六任务）；CHB Primary Cohort 22 人，正式训练按数据集独立启动，NMT 待全量覆盖核验。 |

## 伪迹剔除规则修订与对照

修订后伪迹剔除的硬剔除只保留：NaN/Inf、平直（std < 1 µV）、原始 EDF 可核验 ADC 削顶。高幅值（记录 p99.99）和 `median ± 8×MAD` 只写质量标记，不再剔除窗口；CHB 仍不使用幅度规则。格式基线 store 保存逐采样 `clipped` 掩码（EDF 数字 min/max rail，按 128 Hz max-pool）。

多数据集基准协议 v1.1 进一步把 CHB 改为通道级：窗口内 ≥9/18 通道同时满足非削顶、非平直、非 NaN/Inf 才保留；被屏蔽通道的特征记 NaN，训练折中位数填补。下表“新伪迹剔除（仅削顶）”是 v1.0 的窗口级试点对照，v1.1 的全量结果见“全量覆盖核验”。

### CHB-MIT

| recording | 旧伪迹剔除（p99.99 硬剔除）non-seizure | 旧 seizure | 新伪迹剔除（仅削顶）non-seizure | 新 seizure |
| --- | ---: | ---: | ---: | ---: |
| chb01_03 | 1649/1718 | **3/21** | 1718/1718 | **21/21** |
| chb03_01 | 1694/1712 | 22/27 | 1694/1712 | 22/27 |
| chb07_12 | 6506/7095 | 25/44 | 6322/7095 | 25/44 |
| **合计** | 9849/10525 | **50/92** | 9734/10525 | **68/92** |

- `chb01_03` 的 18 个旧拒绝发作窗口全部由 p99.99 触发；新规则下 21/21 全部保留。
- 按 patient 汇总（试点）：chb01 21/21（100%）、chb03 22/27（81.5%）、chb07 25/44（56.8%）。三个试点 patient 均满足多数据集基准协议的“≥5 个发作窗口且保留率 ≥50%”覆盖下限。
- 新规则下剩余的 24 个拒绝发作窗口全部是 `chb03_01`/`chb07_12` 中可核验的 EDF 削顶，不是幅度标记。
- 主结果分母统一为完整预处理保留窗口（伪迹剔除/完整预处理掩码相同）；格式基线/滤波在同一候选窗口集合上重算指标，并另报各臂全集指标与类别保留率。这样主结果对应“各臂共同可评价”的窗口，而不是各臂各自的全集。
- 新伪迹剔除还标记了 698 个高幅值窗口（质量标记，不剔除）和 4 个平直窗口。
- `chb12_27/28/29` 的排除原因：CS2 参考或单极导联，无法构造 18 导共同双极；受影响发作数 13。chb12 纳入 21 个文件、27 次发作。

### HMC

- `median ± 8×MAD` 已成为质量标记：1642 个窗口带 `amp_mad` 标记，但不再因此剔除；214 个窗口带高幅值标记。
- 伪迹剔除仍保留 62.4%（1907/3058），因为 1151 个窗口含原始 EDF 削顶（数字满量程 ±800 µV）。这是可核验的源记录饱和，不是 p99.99 规则。
- W/N1 保留率：W 120/271（44.3%），N1 126/687（18.3%）；N2 660/979（67.4%），N3 623/624（99.8%），R 378/497（76.1%）。
- SN032：1188 个 epoch 仅保留 97 个（8.2%）；W 16/133（12.0%）、N1 23/569（4.0%）、N2 36/346（10.4%）、R 22/140（15.7%）。该记录的 4 个通道均有 2.2–7.6% 采样落在 ±800 µV rail。SN002 保留 98.5%，SN043 保留 95.4%。
- 分折五类 epoch 覆盖（不是主导分期被试数）：

| split | W | N1 | N2 | N3 | R |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 16,408 | 10,968 | 35,503 | 18,949 | 15,676 |
| val | 3,189 | 2,257 | 6,771 | 3,944 | 2,669 |
| test | 4,089 | 2,323 | 7,809 | 3,778 | 2,910 |

- 因此“val/test 无 N1”指的是**没有 N1 主导被试**（val/test 主导分期为 N2/N3/W），不是没有 N1 epoch；val/test 分别仍有 2,257/2,323 个 N1 epoch。

训练/验证侧补充覆盖（Run `20261208-hmc-sn032-sensitivity`，106 train + 22 val，store `hmc-trainval-v1`）：

| split | W | N1 | N2 | N3 | R | 合计 valid/candidate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 13,891/16,408 | 9,375/10,968 | 34,220/35,503 | 18,811/18,949 | 15,182/15,676 | 91,479/97,504 |
| val | 2,880/3,189 | 2,056/2,257 | 6,663/6,771 | 3,909/3,944 | 2,607/2,669 | 18,115/18,830 |

train+val 全量伪迹剔除后有效 109,594/116,334（94.2%）；试点 3 人的 62.4% 主要被 SN032 拉低，不能代表整体。

逐被试 × 分期表：`runs/20261208-hmc-sn032-sensitivity/metadata/hmc_coverage_by_subject_stage.csv`（128 名被试 × 5 期，含 candidate/valid/clipped/amp_mad/high_amplitude/retention）。

SN032 敏感性：相同 22 人验证集，B1_A3 + LinearSVC；训练集纳入 SN032（91,479 窗）vs 排除（91,382 窗）：

| 方案 | pooled macro-F1 | pooled balanced acc | 被试 macro-F1 mean ± std |
| --- | ---: | ---: | ---: |
| 纳入 SN032 | 0.6216 | 0.6408 | 0.5809 ± 0.1350 |
| 排除 SN032 | 0.6220 | 0.6411 | 0.5816 ± 0.1353 |

SN032 仅提供 97/91,479 个训练窗口（0.11%），纳入/排除差异 <0.001；主方案保留 SN032 与统一伪迹剔除掩码，该对照登记为敏感性分析，不进入主判定。

### CUCOVID

`events.tsv` 的实际事件类型与别名：

| 事件 | 含义 | 主分析处理 |
| --- | --- | --- |
| `ojos cerrados` | 闭眼开始 | 闭眼段起点 |
| `ojos abiertos` | 睁眼 | 闭眼段终点 |
| `discontinuity` | 记录间隙 | 切开闭眼段 |
| `photic stimulation` | 闪光事件 | 组成光刺激块 |
| `fotoestimulacion` | 光刺激块标记 | 与前闪光共同确定块起点 |
| `recuperacion` | 恢复期起点 | 排除到恢复终点（下一个 `ojos abiertos` 或 EDF 末尾） |
| `LLAMANDO` | 通话标注 | 不改变区间；写质量标记，做敏感性分析 |

区间判定：闭眼段从 `ojos cerrados` 到下一个 `ojos abiertos`，连续同类合并，遇 `discontinuity` 切开，末尾仍闭眼延伸到 EDF 末尾。光刺激块以连续闪光事件为主（间隔 > 30 s 为新块），起点取首个闪光与邻近 `fotoestimulacion` 的较早者；`recuperacion` 作为**恢复期起点**，终点取其后首个 `ojos abiertos`，没有则延到 EDF 末尾；从闭眼段中减去整个 `[光刺激起点, 恢复终点]`。若块后没有 `recuperacion`，整段受影响的闭眼段剔除。单个孤立闪光且无邻近标记/恢复时只记为 `isolated_photic` 质量事件，不单独剔除大段闭眼数据。

`recuperacion` 语义核验：33 名有该标记的被试中，29 名之后没有新的 `ojos abiertos`，EDF 仍继续 32.6–118.6 s（中位 75.0 s）；`fotoestimulacion` 也在闪光开始附近出现。因此把 `recuperacion` 解释为恢复期开始，而不是结束。按此规则，sub-033 的 650.585–858 s（光刺激 + 恢复）被移除，保留前置闭眼段和 621.11–650.585 s。

排除前后（全量 170 名可评价被试）：

| 组 | 排除前人数（可评价） | 排除前时长 | 排除前窗口 | 排除后人数 | 排除后时长 | 排除后窗口 | 光刺激人数 | 不可核验人数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| COVID | 87 | 42,751.3 s | 20,539 | 87 | 35,947.9 s | 17,161 | 41 | 13 |
| control | 83 | 40,468.4 s | 19,300 | 83 | 40,086.5 s | 19,109 | 2 | 0 |

- 另有 2 名对照（sub-086、sub-173）没有任何 4 s 闭眼段，排除前后均不计入；原始 87+85 中最终为 87+83。对照组还有 1 个孤立闪光标记，按 `isolated_photic` 质量事件处理，不剔除大段闭眼数据。
- 排除后每人窗口数：COVID min 24 / p10 59 / median 258；control min 35 / p10 72 / median 307。两组剩余覆盖充足，可进入主矩阵。
- `LLAMANDO` 位于闭眼段内：COVID 50 次/16 人，control 26 次/10 人；主分析只作质量标记；敏感性分析复用同一划分/模型，排除与有时长标记重叠的窗口（零时长按前后各 2 s），结果单独报告，不进入 H-005 判定。
- 试点 3 条 CUCOVID 记录在最终规则下为 941 个窗口（control 601、covid 340）。sub-033 的 650.585–858 s（光刺激 + 恢复期）被移除，保留其前置闭眼段和 621.11–650.585 s。

`LLAMANDO` 敏感性 Run：`20261208-cucovid-llamando-sensitivity`（全量 170 人，store `cucovid-full-v1`，B1_A3 + LinearSVC）。排除与标记重叠的窗口（有时长按区间，零时长按前后各 2 s）：

| split/group | 损失窗口 | 受影响被试 |
| --- | ---: | ---: |
| test / control | 16 | 1/13 |
| test / COVID | 4 | 1/13 |
| train / control | 76 | 7/57 |
| train / COVID | 164 | 12/61 |
| val / control | 12 | 2/13 |
| val / COVID | 16 | 3/13 |

- 主模型在 test 上的 subject-level 指标：26 人，macro-F1 0.4933，balanced accuracy 0.5000，AUC 0.6509。
- 同一模型在过滤后的 test 上、以及过滤 train 后重拟合的模型，指标与主模型完全一致；逐被试 decision score 有 ≤0.038 的变化，但没有一个被试跨过 0 阈值。因此 `LLAMANDO` 在当前全量数据上不改变被试级结论，主分析保留“只作质量标记”的方案；敏感性结果单独登记，不进入 H-005 判定。
- **冻结前测试使用记录**：上述指标使用了 test split 的 26 人（13 COVID / 13 control）及标签，发生在多数据集基准协议冻结之前。该信息已写入多数据集基准协议；CUCOVID 的正式确认性结论必须按 exploratory 处理，除非另有独立重复。

### BCI 2a / 2b

- MOABB 1.4.3 核对：2a 试点 3 人 × 6 run、2b 3 人 × 3 run，事件样本点最大差 **0**，通道名、250 Hz、interval 全部一致。
- 伪迹剔除步骤的硬剔除 0 个窗口（无削顶/平直/非有限）；2a 38 个、2b 58 个窗口仅带 `amp_mad` 质量标记。
- 窗口：2a 864（四类各 216）；2b 1,220（left 610、right 610）。
- B3：协方差上三角（2a 253 维、2b 6 维）已落盘；Riemannian 均值/切线空间只在训练折拟合，本轮未执行。

### NMT

- NMT 纳入门槛通过：`Labels.csv` 2417 行与 2417 个 BIDS sidecar 唯一匹配；重复 0、未匹配 0；2002 normal / 415 abnormal；每个 subject 一条 recording。来源与逐项统计见 [nmt_g1_audit.json](nmt_g1_audit.json)。
- 本地划分：1692 / 363 / 362（seed 42，按 label 分层）；三类 split 的 normal:abnormal 为 1401:291 / 301:62 / 300:62。原始 `loc=train/eval` 未用于本地划分。
- 试点 recording：sub-0002（abnormal，275 窗）、sub-0004（abnormal，404 窗）、sub-0095（normal，351 窗），均在 train。
- 窗口 1,030；伪迹剔除保留 100%（1,030/1,030），无 flat/clipped/nonfinite；513 个窗口带 `amp_mad`、100 个带高幅值质量标记，均不剔除。
- 幅度标度：源数值按 mV 处理，加载时 ×1000 转 µV（`unit_scale: 1000.0`）；否则典型 std≈0.1 µV，伪迹剔除的 `std < 1 µV` 会误删 99.9% 窗口。NMT EDF 的 physical min/max 等于数据范围，关闭 EDF rail 削顶检测（`use_edf_rails: false`）。
- 验证：`nmt_pilot_verify.py` 9 项检查全部通过（标签与 `Labels.csv` 一致、label code 一致、pilot 仅在 train、subject/recording 一一对应、两类均出现、四臂与特征共享窗口 ID）；`check_multidataset_artifacts.py` 通过（windows=1030，features=8）。
- 耗时：inventory 158.2 s（USB 盘争用）、store 3.4 s、features 0.81 s、总计 162.5 s；峰值 RSS 527 MB；store 11 MB。store SHA-256 `235d7f4a…cfd21`，split SHA-256 `5e3d0ee7…de85d8`。
- 修订记录：首跑 `20261208-nmt-g1-pilot-fold0`（store `pilot-v2`）按字面 µV 读取，伪迹剔除仅保留 1/1030；原因是源数值实为 mV。该 Run 与 store 保留为失败记录，本报告数值均来自 `rev1`（store `pilot-v3`）。
- 全量预处理 Run `20261208-nmt-full-preprocess`（store `nmt-full-v1`）：2417 条 recording、877,202 窗口；train/val/test 614,779 / 128,268 / 134,155（normal:abnormal 504,106:110,673 / 106,329:21,939 / 109,961:24,194）。伪迹剔除/完整预处理保留 100%，无 flat/clipped/nonfinite；`amp_mad` 386,331、高幅值 62,162 为质量标记。store 8.7 GB、特征 3.3 GB；总耗时 1,714.6 s，峰值 RSS 5.5 GB。`check_multidataset_artifacts.py` 通过（windows=877202, features=8）。正式训练未启动，待授权。证据见 [nmt_full_preprocess.json](nmt_full_preprocess.json)。

## 聚合表

| 数据集 | 窗口 | 伪迹剔除保留 | 质量标记（high_amp / amp_mad / clipped） | store 大小 | 特征耗时 | 峰值 RSS |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| CHB-MIT | 10,617 | 92.3%（seizure 73.9%） | 698 / 0 / 813 | 101 MB | 6.2 s | 1.9 GB |
| HMC | 3,058 | 62.4% | 214 / 1,642 / 1,151 | 144 MB | 4.2 s | 1.4 GB |
| CUCOVID | 941 | 100% | 9 / 125 / 0 | 13 MB | 0.7 s | 575 MB |
| BCI 2a | 864 | 100% | 4 / 38 / 0 | 41 MB | 2.1 s | 738 MB |
| BCI 2b | 1,220 | 100% | 3 / 58 / 0 | 24 MB | 1.3 s | 470 MB |
| NMT | 1,030 | 100% | 100 / 513 / 0 | 11 MB | 0.8 s | 527 MB |

## 窗口上限与全量判断

试点吞吐不构成瓶颈，EXP-035 的建议上限仍可保留：CHB 100k（发作窗口全留）、HMC 全量（约 127k）、CUCOVID 全量、BCI 全量。当前限制是数据质量与协议选择，不是运行时间或内存：

- CHB：24 个发作窗口因真实削顶不可用；全量前需决定是否接受，或对削顶通道做记录级/通道级处理。
- HMC：SN032 仅保留 8.2% epoch；全量前需决定剔除该记录、剔除削顶通道，或保留并报告选择偏差。
- CUCOVID：排除光刺激后两组覆盖充足；需确认 `LLAMANDO` 的处理口径。
- NMT：NMT 纳入门槛、覆盖核验与全量预处理均完成；正式训练已完成，完整预处理−格式基线 macro-F1 为 −0.0208（95% CI 跨零），不提供正向证据。mV→µV 标度与削顶规则仍保留为敏感性复核项。

## 全量覆盖核验（多数据集基准协议 v1.3）

冻结后先执行覆盖核验，未进入正式训练/评价。

| 任务 | 核验 Run | 结果 |
| --- | --- | --- |
| CHB-MIT | `20261208-chbmit-full-coverage-chlevel-v11` | **未通过**：通道级 ≥9/18 规则下 22/23 patient 通过；仅 chb09 62/139（44.6%）低于 50% |
| HMC | `20261208-hmc-test-coverage` | 通过：test 伪迹剔除后有效 W 3,403 / N1 2,088 / N2 7,619 / N3 3,748 / R 2,835，均 ≥100 |
| CUCOVID | 全量审计（store `cucovid-full-v1`） | 通过：COVID 87 人/17,161 窗口，control 83 人/19,109 窗口 |
| BCI 2a | `20261208-bci2a-loso-coverage` | 通过：9 人 × 4 类，每人每类 72 试次 |
| BCI 2b | `20261208-bci2b-loso-coverage` | 通过：9 人 × 2 类，每人每类 200 试次 |
| NMT | `20261208-nmt-coverage` | **通过**：train 1401/291、val 301/62、test 300/62；每 split 两类均出现；1 条 3.685 s 记录无 4 s 窗口（1400/1401 可切窗）；split SHA 与试点一致 |

CHB v1.1 逐人 candidate/valid 表见 `runs/20261208-chbmit-full-coverage-chlevel-v11/run.json:by_patient`；通道级规则为窗口内 ≥9/18 通道有效。核验只读取 138 个含发作 EDF。

| patient | seizure valid/candidate | retention | pass |
| --- | ---: | ---: | --- |
| chb01 | 327/327 | 1.000 | yes |
| chb02 | 88/88 | 1.000 | yes |
| chb03 | 205/206 | 0.995 | yes |
| chb04 | 158/191 | 0.827 | yes |
| chb05 | 180/281 | 0.641 | yes |
| chb06 | 80/80 | 1.000 | yes |
| chb07 | 121/164 | 0.738 | yes |
| chb08 | 462/462 | 1.000 | yes |
| chb09 | 62/139 | 0.446 | **no** |
| chb10 | 226/226 | 1.000 | yes |
| chb11 | 402/405 | 0.993 | yes |
| chb12 | 507/507 | 1.000 | yes |
| chb13 | 275/275 | 1.000 | yes |
| chb14 | 87/87 | 1.000 | yes |
| chb15 | 1007/1007 | 1.000 | yes |
| chb16 | 49/49 | 1.000 | yes |
| chb17 | 149/149 | 1.000 | yes |
| chb18 | 160/160 | 1.000 | yes |
| chb19 | 87/119 | 0.731 | yes |
| chb20 | 151/151 | 1.000 | yes |
| chb22 | 102/102 | 1.000 | yes |
| chb23 | 215/215 | 1.000 | yes |
| chb24 | 258/264 | 0.977 | yes |

v1.1 将失败 patient 从 5 名降到 1 名（chb09 62/139，44.6%）；其余 22 人全部通过。通道级掩码下，被削顶通道的特征在 parquet 中记 NaN，正式训练按训练折中位数填补后再 StandardScaler。多数据集基准协议 v1.2 已决定将 chb09 排除出 Primary Cohort、归档为 Exploratory；不降低 9/18 与 50% 门槛。CHB Primary Cohort 的正式训练仍需先完成全量 store/特征。

最终队列清单：`data/chbmit/preprocessed/20261208-chbmit-cohort-v12/metadata/chbmit_cohort.json`（逐人候选/有效窗口、保留率、独立发作事件、平均有效通道）。Primary Cohort 22 人，平均有效通道 10.83–18.00；Exploratory Cohort 仅 chb09（139 个候选窗口，62 个有效，平均有效通道 8.46）。chb09 的 139 个窗口保留在 `metadata/chb09_exploratory_windows.parquet`，不进入主分析训练/评价。

## 全量预处理状态

| 数据集 | Run | 状态 |
| --- | --- | --- |
| CUCOVID | `20261208-cucovid-full-preprocess` | 完成：170 条记录/36,270 窗口/8 张特征表 |
| BCI 2a | `20261208-bci2a-full-preprocess` | 完成：9 条记录/2,592 窗口/12 张特征表 |
| BCI 2b | `20261208-bci2b-full-preprocess` | 完成：9 条记录/3,680 窗口/12 张特征表 |
| HMC | `20261208-hmc-full-preprocess` | 完成：151 条记录/137,243 窗口/129,287 伪迹剔除后有效/8 张特征表 |
| CHB-MIT | `20261208-chbmit-primary-full-preprocess` | 完成：22 人、654 recording、1,613,363 窗口；完整预处理 seizure 5,296/5,515（96.0%）、non-seizure 99.72%；8 张特征表；store `chbmit-primary-v1` |

## 正式训练（多数据集基准协议 v1.3）

| 数据集 | Run | 状态与主结果 |
| --- | --- | --- |
| CUCOVID | `20261208-cucovid-formal-b1` | 完成：完整预处理 macro-F1 0.4933 vs 格式基线 0.3452，差值 +0.148，subject bootstrap 95% CI [-0.112, 0.395]（跨零）。test 26 人已在冻结前用于敏感性，按 exploratory 报告 |
| BCI 2a | `20261208-bci2a-formal-loso` | 完成：完整预处理 0.3034 ± 0.0651 vs 格式基线 0.2725 ± 0.1105（9 折 LOSO）；差值 +0.0309，95% CI [-0.0086, 0.0725]；B3 完整预处理 0.2372 ± 0.0807 |
| BCI 2b | `20261208-bci2b-formal-loso` | 完成：完整预处理 0.6842 ± 0.0691 vs 格式基线 0.6686 ± 0.0668（9 折 LOSO）；差值 +0.0156，95% CI [-0.0017, 0.0328]；B3 完整预处理 0.5340 ± 0.0738 |
| HMC | `20261208-hmc-formal-b1` | 完成：完整预处理被试 macro-F1 0.5428 ± 0.0991 vs 格式基线 0.5173 ± 0.1101；pooled 0.5759 vs 0.5518；配对 bootstrap 差值 +0.0255，95% CI [-0.0009, 0.0539] |
| CHB-MIT | `20261208-chbmit-primary-cv` | 完成：22 人 5×5 grouped CV；完整预处理被试 macro-F1 0.4222 ± 0.0427 vs 格式基线 0.4654 ± 0.0763；差值 -0.0432，95% CI [-0.0643, -0.0203]；chb09 仅 Exploratory |
| NMT | `20261208-nmt-formal-b1` | 采样种子 42 完成（初步）：B1 完整预处理 0.6245 vs 格式基线 0.6453，Δ −0.0208，95% CI [−0.0507, 0.0091]（跨零）；B1a 完整预处理 0.6178 vs 格式基线 0.6502；test 362 人（62/300）。多数据集基准协议要求 3 个采样种子，43/44 待补 |

CUCOVID、HMC、BCI 2a/2b、NMT 的完整预处理−格式基线配对 bootstrap 95% CI 均跨零；CHB-MIT 的完整预处理−格式基线差值为 -0.0432，95% CI [-0.0643, -0.0203]，完全为负。当前五任务均不构成 H-005 的正向证据。所有正式 Run 都保存 `metrics.json`、`metadata/leakage_audit.json` 与源码快照。

## 产物与校验

| 数据集 | store SHA-256 | split SHA-256 |
| --- | --- | --- |
| CHB-MIT | `ca5b4c98887e647e50fb8c695927c584d04eb8a8a23bb44499f9f7cc2ef8c248` | `b5267636a1b49f70a3d137e65d110ca31346c40b814ffda10f2485a233cf30e4` |
| HMC | `f6caaab68e43affb0a61b52c5b47618be5123631987dc6c9f7342a6be7f7efe1` | `186600228517ec69724fcf45819807e7c25af0ad5a46056eba6b55e9b755c4fd` |
| CUCOVID | `ff054b473714e3e1e368617cd83e3b8736292b0f4bc6b8fc1a149be28b858c78` | `ba31914e683ae6c0446df107f089be70c01605d78699f62d9975d8706f6f6c2b` |
| BCI 2a | `4f528523184c6db8c41284b0b2ebc069f6cc8334d8b3ade491b2654dae1ca18d` | `be6928ca7a2e2b4488d2a0dcd0de63c8101c391d8acf0d33d1458c61668dec28` |
| BCI 2b | `de59564b7bcf1561b6503cbf389021c4323143ce185199b7cad71eaf6f7986f1` | `de2b7bdec5e285f9407b1bf7bf5ea8a7f216d06e0a520a19e7d8e0473507b071` |
| NMT | `235d7f4a3cde1b870927c3ce271ffa1e381d5e7af27aafe985ca4b36a09cfd21` | `5e3d0ee7b0ce6665e227d6038f7a87cda40c349a7201e274dbf0708d0cde85d8` |

每个 Run 还包含 `metadata/source.tar.gz`（源码快照）、`metadata/inventory.json`（含排除原因与分组审计）和 `metadata/chb_montage_audit.json`（CHB）或 `metadata/moabb_check.json`（BCI）。所有 Run 通过完整性复核：manifest/store SHA-256、`clipped` 掩码 SHA-256、split 哈希一致；四档预处理与 B1/B1a/B3 的 `window_id` 集合等于 `index.parquet`。

复现命令（每个数据集单独进程）：

```bash
for ds in chbmit hmc cucovid bci2a bci2b nmt; do
  PYTHONPATH=. uv run --locked --group multidataset \
    python -m scripts.cross_task.multidataset_pilot --config configs/<task>/$ds.yaml
done
```

验证命令：

```bash
uv run --locked --group multidataset pytest -q \
  tests/cross_task/test_multidataset_splits.py \
  tests/cross_task/test_multidataset_features.py \
  tests/cross_task/test_multidataset_loaders.py \
  tests/cross_task/test_multidataset_store.py

for ds in chbmit hmc cucovid bci2a bci2b; do
  PYTHONPATH=. uv run --locked --group multidataset \
    python -m scripts.cross_task.check_multidataset_artifacts \
    --dataset-dir /Users/zinnia/research/dataset/$ds \
    --run-id 20261208-174014_multidataset-pilot-rev1-fold0_$ds
done

PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.check_multidataset_artifacts \
  --dataset-dir /Users/zinnia/research/dataset/nmt \
  --run-id 20261208-nmt-g1-pilot-rev1-fold0

PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.clinical_binary.nmt_pilot_verify \
  --config configs/clinical_binary/nmt.yaml \
  --run-dir /Users/zinnia/research/EEG-mamba/runs/20261208-nmt-g1-pilot-rev1-fold0

PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.full_coverage_check --dataset nmt --run-id 20261208-nmt-coverage
```

## 未执行与待决

- 测试单元标签只用于冻结分层划分；未读取测试波形或窗口标签，未为 test split 构建 store/特征、未训练模型。
- 未训练分类器、未评价 macro-F1/CI；H-005 尚无结果。
- 未执行 B2/ICA（ICA 纳入门槛）与 B3 切线空间训练；B3 仅保存协方差特征。
- NMT：NMT 纳入门槛已通过，多数据集基准协议 v1.3 已将其纳入六任务；最小试点、覆盖核验、全量预处理完成，正式训练完成采样种子 42（`20261208-nmt-formal-b1`），43/44 待补。种子 42 的完整预处理 0.6245 vs 格式基线 0.6453，Δ −0.0208，95% CI [−0.0507, 0.0091]（跨零），不构成正向证据。其余全量覆盖核验：HMC/CUCOVID/BCI 通过，CHB 仅 chb09 未通过（v1.2 已将其归档 Exploratory）。
- CHB v1.2 已决定：Primary Cohort 22 人，chb09 归档 Exploratory；未降低 9/18 与 50% 门槛。CHB Primary 全量 store/特征尚未构建。HMC 保留 SN032、CUCOVID `LLAMANDO` 只标记已在冻结规则中确定。
- 试点结束后 `/Volumes/EAGET` 可能被卸载；再次运行前需重新挂载。
- 未执行 `git commit`/`git push`；源码、配置与文档留在工作区。
