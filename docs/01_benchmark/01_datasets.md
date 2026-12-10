# Benchmark 数据集

## 1. 当前数据集

下表的采样率以项目实际输入计。DEAP 从官方预处理版进入项目，原始采集频率见下文。窗口是主配置，模型专用例外见任务页。数据大小是 A0 波形 store 的本地实测值（GB，2026-12-10，`du -sk store/<store_id>`；DEAP 为 `deap/` 缓存），不含 `preprocessed/` 与原始数据。

| dataset_id | 数据集 | 任务 | 独立单元 / n | 通道 | 输入→项目采样率 | 窗口 / 步长（s） | 数据大小（GB） | 来源与版本 | 许可 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `deap` | DEAP | [情绪分类](03_1_emotion.md) | subject / 32 | 32 EEG | 128→128 Hz | 1 / 1 | 1.28 | [官方 MATLAB 预处理版](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/readme.html) | [学术研究 EULA](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/doc/eula.pdf)，限制再分发 |
| `chbmit` | CHB-MIT | [癫痫检测](03_2_seizure.md) | patient / 22 Primary | 18 双极 | 256→128 Hz | 4 / 2 | 14.87 | [PhysioNet 1.0.0](https://physionet.org/content/chbmit/1.0.0/) | ODC-By 1.0 |
| `hmc` | HMC | [睡眠分期](03_3_sleep.md) | subject / 151 | 4 EEG | 256→128 Hz | 30 / 30 | 11.57 | [PhysioNet 1.1](https://physionet.org/content/hmc-sleep-staging/1.1/) | CC BY 4.0 |
| `bci2a` | BCI Competition IV 2a | [运动想象](03_4_motor_imagery.md) | subject / 9 | 22 EEG | 250→128 Hz | 4 / 4 | 0.12 | [BNCI2014_001 1.0](https://bnci-horizon-2020.eu/database/data-sets) | CC BY-ND 4.0 |
| `bci2b` | BCI Competition IV 2b | [运动想象](03_4_motor_imagery.md) | subject / 9 | 3 EEG | 250→128 Hz | 4.5 / 4.5 | 0.07 | [BNCI2014_004 1.0](https://bnci-horizon-2020.eu/database/data-sets) | CC BY-ND 4.0 |
| `cucovid` | CUCOVID | [临床 EEG 二分类](03_5_clinical_binary.md) | subject / 170 | 21 EEG | 200→128 Hz | 4 / 2 | 0.71 | [OpenNeuro ds008082 v1.0.0](https://openneuro.org/datasets/ds008082/versions/1.0.0) | CC0 1.0 |
| `nmt` | NMT | [临床 EEG 二分类](03_5_clinical_binary.md) | subject / 2417 | 19 EEG | 200→128 Hz | 4 / 2 | 8.75 | [Zenodo 10909103](https://zenodo.org/records/10909103) | CC BY 4.0 |

DEAP 再分发遵循 EULA；BCI 2a/2b 衍生数据再分发需逐项核对。机器可读许可及 `redistributable` 字段见外部 `catalog.csv` 与各数据集的 `dataset_description.json`。

## 2. 队列与数据质量

### 2.1 DEAP

- **数据情况**：本机有官版 MATLAB `s01.mat`–`s32.mat`，每位被试一个会话、40 个 trial。每个文件有 32 导 EEG 和 8 导外周信号，项目使用 EEG，按 Geneva 顺序。官版输入由 512 Hz BDF 降至 128 Hz。
- **标签情况**：valence 与 arousal 二分类，`bounds=[5,5]`，≤5 为低类、>5 为高类，中间评分剔除。缓存实测 valence 572 low／708 high（16 个等于 5），arousal 543 low／737 high（17 个等于 5）。
- **数据集来源**：[官方 MATLAB 预处理版](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/readme.html)；[DEAP 论文](https://doi.org/10.1109/T-AFFC.2011.15) · [数据清单](../deap_dataset.json)。
- **其他**：学术研究 EULA，限制再分发。本机 `data/raw` 指向的 `DEAP/data_original` 为空；未来使用原始 BDF 时需依据事件切分并核对 Twente、Geneva 通道顺序。

### 2.2 CHB-MIT

- **数据情况**：686 个 EDF 中有 683 个可映射为共同双极导联；`chb12_27/28/29` 的参考或单极导联排除，共涉及 13 次发作（6／1／6）。`chb01` 与 `chb21` 合并为同一 patient。覆盖核验纳入 22 位 Primary patient，chb09 保留为 Exploratory 队列。
- **标签情况**：窗级二分类 seizure（1）／non-seizure（0）。正式主队列 A3 保留 5,296／5,515 发作窗（96.0%）和 99.72% 非发作窗。
- **数据集来源**：[PhysioNet 1.0.0](https://physionet.org/content/chbmit/1.0.0/)。本地队列 JSON、全量预处理库存及 A3 掩码见[划分与预处理](02_splits_preprocessing.md#2-多数据集波形与产物)。
- **其他**：ODC-By 1.0。chb09 有效发作窗为 62／139（44.6%），只用于 Exploratory，不参与主分析。

### 2.3 HMC

- **数据情况**：151 个被试保留在主队列。SN032 的 EDF 削顶导致 A3 仅保留 97／1,188 epoch。
- **标签情况**：按 `_sleepscoring.edf` 注释切 30 s 无重叠 epoch，标签 W、N1、N2、N3、R；跳过 Lights off/on、Annotation 等非分期事件。W、N1 的保留比例低于 N2、N3 和 R。
- **数据集来源**：[PhysioNet 1.1](https://physionet.org/content/hmc-sleep-staging/1.1/)。质量数字来源为 HMC 全量 A3 掩码，`_sleepscoring.txt` 用于核对。
- **其他**：CC BY 4.0。

### 2.4 BCI Competition IV 2a

- **数据情况**：正式输入使用训练标记为 `T` 的会话，9 人各一条会话；22 导 EEG，250→128 Hz。2a 有 2,592 个试次窗，A2/A3 硬剔除均为 0。全量掩码同时包含 `high_amplitude` 和 `amp_mad` 质量标记。
- **标签情况**：四类运动想象，左手（1）、右手（2）、双脚（3）、舌头（4）。
- **数据集来源**：[BNCI2014_001 1.0](https://bnci-horizon-2020.eu/database/data-sets)。事件在试点用 MOABB 1.4.3 的 BNCI2014_001 核验。
- **其他**：CC BY-ND 4.0，衍生数据再分发需逐项核对。

### 2.5 BCI Competition IV 2b

- **数据情况**：正式输入使用训练标记为 `T` 的会话，9 人各一条会话；C3、Cz、C4 三导 EEG，250→128 Hz。2b 有 3,680 个试次窗，A2/A3 硬剔除均为 0。全量掩码同时包含 `high_amplitude` 和 `amp_mad` 质量标记。
- **标签情况**：两类运动想象，左手（1）、右手（2）。
- **数据集来源**：[BNCI2014_004 1.0](https://bnci-horizon-2020.eu/database/data-sets)。事件在试点用 MOABB 1.4.3 的 BNCI2014_004 核验。
- **其他**：CC BY-ND 4.0，衍生数据再分发需逐项核对。

### 2.6 CUCOVID

- **数据情况**：原始 172 人（87 COVID／85 control），可评价 170 人（87／83）。13 名 COVID 被试有无法核验边界的片段；两名对照无 4 s 可用闭眼段。
- **标签情况**：COVID（1）／control（0）。正式索引含 17,162 个 COVID 窗、19,108 个 control 窗，共 36,270 个。按 `events.tsv` 的睁／闭眼事件分段，仅取可核验的无光刺激闭眼静息。
- **数据集来源**：[OpenNeuro ds008082 v1.0.0](https://openneuro.org/datasets/ds008082/versions/1.0.0)。测试集使用史见[临床任务](03_5_clinical_binary.md#1-cucovid)。
- **其他**：CC0 1.0。

### 2.7 NMT

- **数据情况**：2,417 名被试与 2,417 条 recording 一一对应。正式划分以 subject 为单位，外部 `catalog.csv` 的 `unit=recording` 表示评价记录粒度。全量索引有 877,202 个窗，覆盖全部 2,417 名被试。
- **标签情况**：normal（0）／abnormal（1），2002 normal／415 abnormal。Zenodo `Labels.csv` 的 `recordname` 与 BIDS sidecar 的 `OriginalFilename` 一对一匹配 2417／2417，无重复或未匹配。
- **数据集来源**：[Zenodo 10909103](https://zenodo.org/records/10909103)；`nmt_source/zenodo-10909103/Labels.csv` 是标签来源。
- **其他**：CC BY 4.0。旧清单中的短记录说法见[核验差异](02_splits_preprocessing.md#8-nmt)。

## 3. 本地目录与可用状态

项目 `data/` 是指向 `/Users/zinnia/research/dataset/` 的符号链接入口。每个数据集目录有 `dataset_description.json`、`manifest.csv` 和 `README.md`。用 manifest 的 `kind`、`target` 及 checksum 说明区分源数据、Store 和派生产物。正式 Run 记录见仓库 `runs/<run_id>/`，可复用训练输入位于数据集目录的 `preprocessed/<run_id>/`；DEAP 缓存结构见[划分与预处理](02_splits_preprocessing.md#1-deap)。

2026-12-10 本机核验可访问全部七个派生数据入口。DEAP 官版 MATLAB 文件可读。CHB-MIT、HMC、BCI 2a/2b、CUCOVID、NMT 的 `raw` 链接指向未挂载的 `/Volumes/EAGET/`。源卷是否可用影响重建；现有缓存与预处理产物已单独核验。

当前可见的额外资产包括 `data/eegmmidb-1.0.0` 和 `data/pretrained`；`nmt_source/zenodo-10909103/Labels.csv` 是 NMT 的标签来源。DREAMER、FACED 等外部数据的实验阶段见[研究概览](../00_Research_Overview.md)，此处的 Benchmark 只计表内数据集。

## 4. 维护与校验

更新数据集时，先核对实际 `data/`、原始入口、产物 manifest 和有效配置，再更新 [DATASETS](../../tools/build_dataset_records.py) 中的记录。外部 catalog 和 manifest 由生成器维护。

```bash
uv run --locked python -m tools.build_dataset_records
uv run --locked python -m tools.check_benchmark_doc
bash scripts/check.sh
```
