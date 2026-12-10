# Benchmark Protocol 与数据集目录

状态：2026-12-09 按任务重构。本文件是当前 benchmark 的唯一规范来源：任务、数据、划分、预处理、基线、指标与评价规则。正文按任务组织；每个任务先写共享协议，再用数据集差异表列出该任务下各数据集的取值。数据集级事实以 `catalog.csv` 与 `dataset_description.json` 为准，§1.1 的表格由 `tools/check_benchmark_doc.py` 校验。历史 Run 的 `protocol` 字段保留旧编号，映射见 §7.8。冻结历史见 [archive/](archive)。跨数据集结果见 [06_Results_Matrix.md](06_Results_Matrix.md)。

## 1. 跨任务索引与数据集目录

### 1.1 当前 Benchmark 数据集

状态列是 informative，随 Run 更新；规范规则见第 2–6 节。状态列使用可读任务名；`catalog.csv` 的 `status` 字段保留历史 protocol 编号，映射见 §7.8。机器可读版本是 `/Users/zinnia/research/dataset/catalog.csv`，数值型字段以它为准。

| dataset_id | 名称 | 任务 | 独立单元 / n | 通道 | 原生→项目采样率 | 窗口 / 步长 | 划分 | Store | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `deap` | DEAP | 情绪分类（§2） | subject / 32 | 32 EEG | 128→128 Hz | 1 / 1 s（60 s trial） | 被试内 24/8/8；跨被试 20/6/6 | `processed/deap` | 180 个正式 Run（情绪分类 v2.0）；v2.1/v2.2 增加 Conformer/FAT/EEGMamba |
| `chbmit` | CHB-MIT | 癫痫检测（§3） | patient / 22 Primary | 18 双极 | 256→128 Hz | 4 / 2 s | 5 折 × 5 次 grouped CV | `chbmit-primary-v1` | Primary 22 人完成；chb09 Exploratory |
| `hmc` | HMC | 睡眠分期（§4） | subject / 151 | 4 EEG | 256→128 Hz | 30 / 30 s | 106 / 22 / 23 | `hmc-full-v1` | 正式 B1 完成 |
| `cucovid` | CUCOVID | 临床 EEG 二分类（§6） | subject / 170 | 21 EEG | 200→128 Hz | 4 / 2 s | 118 / 26 / 26 | `cucovid-full-v1` | 正式 B1 完成；exploratory |
| `bci2a` | BCI Competition IV 2a | 运动想象（§5） | subject / 9 | 22 EEG | 250→128 Hz | 4 / 4 s（cue+[2,6]） | LOSO 9 折 | `bci2a-full-v1` | 正式 LOSO 完成 |
| `bci2b` | BCI Competition IV 2b | 运动想象（§5） | subject / 9 | 3 EEG | 250→128 Hz | 4.5 / 4.5 s（cue+[3,7.5]） | LOSO 9 折 | `bci2b-full-v1` | 正式 LOSO 完成 |
| `nmt` | NMT | 临床 EEG 二分类（§6） | subject / 2417（每条 recording 对应一名被试） | 19 EEG | 200→128 Hz | 4 / 2 s | 1692 / 363 / 362 | `nmt-full-v1` | seed 42 完成；43/44 待补 |

### 1.2 数据质量、排除与已知问题

- **DEAP**：官方预处理版 32 被试 × 40 trial；32 导 EEG + 8 导外周，只使用 32 导 EEG。标签规则为 low ≤ 5 / high > 5：valence 572 low / 708 high（16 个恰等于 5），arousal 543 low / 737 high（17 个恰等于 5）。
- **CHB-MIT**：683/686 个 EDF 可映射到 18 导共同双极；`chb12_27/28/29` 因 CS2 参考/单极导联排除，涉及 13 次发作。chb09 在通道级规则下仅 62/139 个发作窗口有效（44.6%），归档为 Exploratory，不进入 Primary 主分析。Primary 队列在完整预处理下的发作窗口保留 5,296/5,515（96.0%），non-seizure 保留 99.72%。
- **HMC**：151 人、4 导、30 s epoch；SN032 因 EDF 削顶仅保留 97/1188 个 epoch（8.2%），主方案保留并做纳入/排除敏感性分析。W/N1 的保留率低于 N2/N3/R。
- **CUCOVID**：原始 172 人（87+85），可评价 170 人（87 COVID / 83 control）；只取无光刺激闭眼静息段，排除 photic/recovery 与不可核验边界。13 名 COVID、0 名 control 存在不可核验边界；2 名 control 没有 4 s 闭眼段。`LLAMANDO` 主分析只作质量标记。正式 Run 的窗口数为 COVID 17,162 / control 19,108（合计 36,270）。test 26 人在协议冻结前用于敏感性分析，因此正式结论按 exploratory 报告。
- **BCI 2a/2b**：伪迹剔除步骤的硬剔除 0 个窗口；仅有 `amp_mad` 质量标记。2a 2,592 窗口（9 人 × 4 类 × 72），2b 3,680 窗口。事件对齐用 MOABB 1.4.3 核对，试点最大差 0。
- **NMT**：2417 名被试、每人恰一条 recording（subject 与 recording 1:1）；2002 normal / 415 abnormal；1 条 train normal 记录仅 3.685 s，无 4 s 窗口（1400/1401 可切窗）。候选窗口 877,202；训练集按 recording 分层抽样上限 100k。源 EDF 头标 `uV`，但 16-bit 计数对应约 ±3 mV 满量程，按 `unit_scale: 1000` 转为 µV；EDF physical min/max 等于各通道数据范围，关闭 `use_edf_rails`，伪迹剔除规则只硬剔除 NaN/Inf 与平直。

### 1.3 许可与再分发

DEAP 仅学术研究 EULA，限制再分发；CHB-MIT 为 ODC-By 1.0；HMC 为 CC BY 4.0；CUCOVID 为 CC0 1.0；BCI 2a/2b 为 CC BY-ND 4.0，衍生数据再分发需单独核对；NMT 为 CC BY 4.0。逐数据集许可证、来源与 `redistributable` 以 `catalog.csv` / `dataset_description.json` 为准。

### 1.4 目录布局与记录文件

```text
/Users/zinnia/research/dataset/
  catalog.csv                     # 每个数据集一行
  _assets/                        # eegmmidb、pretrained 等非 benchmark 资产
  <dataset_id>/
    dataset_description.json      # 数据集级元数据
    manifest.csv                  # 文件/产物 -> SHA-256/字节/来源
    README.md                     # dataset card
    raw -> <source>               # 原始数据只读入口
    store/<store_id>/             # 格式基线波形（zarr；DEAP 为 processed cache）
    runs/<run_id>/                # 每次运行产物
```

### 1.5 未纳入当前 Benchmark 的本地数据

这些目录存在，但不参与当前任务与结果矩阵；不要把它们和七个 benchmark 数据集混在一起报告。

| 数据 | 本地位置 | 状态 |
| --- | --- | --- |
| DREAMER | `/Users/zinnia/research/dataset/DREAMER` | 本地评估入口已用人工 MATLAB 数据验证；官方文件需授权，未取得 |
| FACED | `/Users/zinnia/research/dataset/FACED` | 公开结构预检；未批量导入波形 |
| SEED / SEED-IV / SEED-V | `/Users/zinnia/research/dataset/SEED*` | 本地目录存在；SJTU 许可，未接入当前 protocol |
| MAHNOB-HCI | `/Users/zinnia/research/dataset/MAHNOB-HCI` | 本地目录存在；EULA 限制，未接入 |
| MPED | `/Users/zinnia/research/dataset/MPED` | 本地目录存在；未接入 |
| SeizeIT2 / Helsinki / Nakanishi2015 / BNCI2014_004 | `/Volumes/EAGET/...` | 原始盘存在；未纳入当前 benchmark |
| harmnqeeg_cross_spec / 脑电-精分双向 | `/Volumes/EAGET/...` | 原始盘存在；未审计，不引用 |

### 1.6 维护与校验

```bash
cd /Users/zinnia/research/EEG-mamba
uv run --locked python -m tools.build_dataset_records   # catalog + per-dataset records + data/ links
uv run --locked python -m tools.build_results_matrix    # docs/06_Results_Matrix.csv
uv run --locked python -m tools.check_benchmark_doc     # 本文件 §1.1 与 catalog.csv 对账
bash scripts/check.sh                                    # ruff + docs + benchmark 表 + pytest
```

新增数据集时，在 `tools/build_dataset_records.py` 的 `DATASETS` 中增加一条 spec，建好 `<dataset_id>/store` 与 `runs`，再运行脚本。不要手工编辑 `catalog.csv` 或 `manifest.csv`；它们由脚本生成。本文件 §1.1 的表是摘要，机器可读版本以 `catalog.csv` 为准。

```bash
# data/ 下只能有符号链接
find data -maxdepth 1 -mindepth 1 ! -type l

# 每个数据集记录可解析
for d in deap chbmit hmc cucovid bci2a bci2b nmt; do
  python -m json.tool /Users/zinnia/research/dataset/$d/dataset_description.json >/dev/null
  test -s /Users/zinnia/research/dataset/$d/manifest.csv
done

# 结果矩阵可解析
python -c "import pandas as pd; print(pd.read_csv('docs/06_Results_Matrix.csv').shape)"
```

## 2. 情绪分类

### 2.1 任务定义与共享协议

情绪分类在单个 trial 上预测二分类标签：Valence（效价）或 Arousal（唤醒度）。DEAP 是当前唯一数据集；后续加入同一任务的数据集沿用本节的标签边界、trial 级评价与指标，数据集差异写入 §2.2。

- 每个 trial 单独预测。按 `label_process` 的实际分支顺序，`bounds=[5,5]` 时低类为 ≤5、高类为 >5。若配置上下界不同，恰等于下界归低类，恰等于上界归高类，两者之间的试次剔除。
- 本地标签核验。Valence 低 / 高为 572 / 708，恰等于 5 的试次有 16 个。Arousal 为 543 / 737，恰等于 5 的试次有 17 个。
- 主指标为 trial 级 Macro-F1；同一 trial 的多个窗口先聚合为 trial 概率，再计算指标。指标定义与统计口径见 §7.1。

### 2.2 数据集差异表（DEAP）

| 项目 | DEAP |
| --- | --- |
| 被试 / 试次 | 32 人 × 40 trial；每人单会话 |
| 通道 | 官方 40 导中的前 32 导 EEG；后 8 导为外周生理信号，不使用 |
| 采样率 | 官方预处理版 128 Hz；原始 BDF 为 512 Hz |
| 窗口 / 步长 | 1 s / 1 s；每 trial 60 个窗口 |
| 输入 | 官方 MATLAB 预处理版 `s01.mat`–`s32.mat`，`data=(40,40,8064)`、`labels=(40,4)`；按清单所列 Geneva 顺序读取；LibEER 预处理 loader 读取对应 Python `s01.dat`–`s32.dat` |
| 划分 | 被试内 24/8/8；跨被试 20/6/6；每任务 seed 42–46 |
| Store | `processed/deap` |
| 许可 | 仅学术研究 EULA；限制再分发 |
| 状态 | 180 个正式 Run（v2.0）；v2.1/v2.2 增加 Conformer/FAT/EEGMamba |

采用官方 MATLAB 预处理版，已降至 128 Hz，完成 4–45 Hz 带通、眼电伪迹处理和通道重排。当前 `raw` 指该版本的时域波形；原始 512 Hz BDF 不在本地，本地工作副本和缓存位于外部数据目录。若未来引入原始 BDF，需依据事件切分，并核对 Twente 与 Geneva 通道顺序。`LibEER` 的预处理 loader 读取对应 Python 文件。 [数据清单](deap_dataset.json) · [DEAP 论文](https://doi.org/10.1109/T-AFFC.2011.15) · [官方说明](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/readme.html) · [EULA](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/doc/eula.pdf) · [LibEER loader](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/data_utils/load_data.py)

### 2.3 数据划分

| 协议 | 训练 / 验证 / 测试 | 样本隔离 | 重复 |
| --- | --- | --- | --- |
| Subject-dependent | 每人各 24 / 8 / 8 个 trial | 按任务标签分组，组内 shuffle，剩余试次补齐至 24/8/8。每被试训练一个模型 | 每任务 seed 42–46 |
| Subject-independent | 每次各 20 / 6 / 6 人 | 按种子 shuffle 被试，保留每人全部 trial。每个 cohort 训练一个模型 | 每任务 seed 42–46 |

先生成分组索引，再从各组 trial 切窗。两种表示使用相同的任务、种子和分组。被试内的类别分层随任务标签变化，跨被试的分组随种子变化且同种子的两个任务使用同一批被试。每份 `splits.json` 记录零基 trial index、被试 ID、标签和所属集合。同一受试者的不同试次可以出现在被试内协议的不同集合。同一被试在不同种子的跨被试测试集合中可能重复出现。LOSO 属于可选补充。 [LibEER split.py](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/data_utils/split.py) · [LibEER setting.py](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/config/setting.py)

### 2.4 预处理与特征提取

- 基线为刺激前 3 s。默认 `libeer` 把 384 点重排为 3 个 128 点段，逐通道和逐相位求均值，并从刺激期每个对应相位扣除。之后保留 60 s 刺激期。配置可复核 `dc_mean` 或 `none`，对照需单独登记。模型取官方 128 Hz 数据，项目层不再做全带重采样或 0.3–50 Hz 带通。
- 默认窗口和步长均 1 s，每试次 60 个窗口。LibEER DEAP 示例中 Raw EEG 常用 128 点/128 点，部分 Arousal EEGNet 示例使用 512 点/128 点。本协议选择共用 1 s 网格，所有表示按同一窗口起止计算。
- 特征频带为 δ [0.5,4]、θ [4,8]、α [8,14]、β [14,30]、γ [30,50] Hz，与 LibEER 论文一致。官版带通导致 δ 与 45 Hz 以上成分受到衰减，解释频带效应时考虑该限制。
- DE。每个 trial、通道、频带用 3 阶 Butterworth 双向带通，按窗口计算样本方差 `v`（`ddof=1`）和 `0.5 × log₂(2πe × max(v, 1e-30))`。采用等价的 SOS 滤波。
- PSD。使用 SciPy Welch/Hamming，`nperseg` 等于整窗口点数。对频带内（含端点）的实际频率 bin 计算 `10 × log₁₀(max(PSD, 1e-30))` 后取均值。默认 1 s 时 bin 间隔 1 Hz。实现遵循 LibEER 的频带平均 dB 定义，用频率掩码支持非整数边界及不同窗口，保留重叠设置下最后一个完整窗口。
- DE-LDS / PSD-LDS。复用 LibEER 逐 trial 的 Kalman 更新，先验协方差 0.01、过程噪声 0.0001、观测噪声 1。初值使用同一 trial 的特征均值，适用于完整 trial 可获得的离线评估。滤波与 LDS 不跨 trial。
- Raw EEG 沿训练窗口和时间维按通道拟合 z-score。手工特征仅沿训练窗口维按通道 × 频带拟合 z-score。验证和测试复用同一份训练统计及标准差下限 `1e-6`。 [LibEER preprocess.py](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/data_utils/preprocess.py)
- EEGMamba 使用相同的逐通道训练统计 z-score。标准化后，模型内部把 60 s 窗口从 128 Hz 线性插值到 200 Hz；该重采样只服务于发布前端的 200 点 patch，其他模型不做重采样。

### 2.5 基线

| 输入 | 形状 | Baseline |
| --- | --- | --- |
| Raw EEG | `(B,32,128)`、float32 | Braindecode EEGNet、EEG Conformer；TSception 期刊版、ACRNN、Conv-LSTM |
| Raw EEG（整试次） | `(B,32,7680)`、float32 | 预训练 EEGMamba（200 Hz 内部重采样、60 个 200 点 patch） |
| Handcrafted Features | `(B,32,5)`、float32 | DGCNN 配 DE、DE-LDS、PSD、PSD-LDS；CDCN 配 DE-LDS；FAT 配 DE-LDS |

Braindecode 1.2.0 与当前 Python 3.10 锁定环境兼容。Raw EEG 模型使用 `EEGModuleMixin` 及 `n_chans`、`n_outputs`、`n_times`、`sfreq` 元数据。TSception 模型内部保留 14 对左右半球通道，其余 Raw EEG 模型使用全部 32 导。特征模型使用 `n_chans` 和 `n_features`，所有分类器返回 `(B,2)` logits。传入交叉熵前保留 logits。DGCNN 保留可学习邻接、2 阶 Chebyshev 项和 LibEER 的参数范数正则。CDCN 在 eval 模式禁用 dropout。Raw EEG 与频带特征的结果分组报告，DE 和 PSD 使用同一架构的 DGCNN 做受控比较。Fusion 为可选研究方向。 [Braindecode 1.2.0](https://github.com/braindecode/braindecode/tree/v1.2.0) · [模型引用](02_Related_Work.md)

v2.1 新增两个已有模型的适配，不改变任务、数据、划分、预处理或指标。EEG Conformer 使用 Braindecode 1.2.0 实现，输入 1 s、128 点，时域卷积 25 点，池化 25 点/步长 5，得到约 16 个 token，编码器 6 层、10 头。FAT 使用发布架构（40 维嵌入、6 层、8 头、动态图），接入本任务 1 s LibEER DE-LDS 特征，参数量 114,812。FAT 原生的 2 s 窗、非标准五频带与 LDS 预处理另见 [M-005](03_Methods_Experiments/emotion/M-005_fat/Method.md)，两种输入不合并报告。

v2.2 新增预训练 EEGMamba 基线，不改变任务、标签、划分、指标与其他模型的预处理。EEGMamba 是整试次级模型：数据配置为该实验单独设置窗口 60 s、步长 60 s，每个 trial 一个样本 `(B,32,7680)`；模型内部线性插值到 200 Hz（12000 点），切成 60 个 200 点 patch，即 1920 个 token，经 12 层含 criss-cross flip 的 Mamba2 编码器，对通道与 patch 平均后线性分类。checkpoint 来自 `weighting666/EEGMamba`，逐键严格载入。其他 Raw 基线仍使用 1 s 窗口。该配置的选模、训练上限与其他配置一致，训练超参取发布微调脚本的 lr 1e-4、weight decay 5e-2，batch 8；发布脚本的 1:5 分模块学习率、CosineAnnealingLR 与 label smoothing 0.1 未启用。详见 [M-006](03_Methods_Experiments/emotion/M-006_eegmamba/Method.md) 与 [EXP-004](03_Methods_Experiments/emotion/EXP-004_eegmamba_baseline.md)。

### 2.6 评价协议与配置

- [configs/emotion/deap.yaml](../configs/emotion/deap.yaml) 统一数据配置、窗口、划分、种子、输入、架构和训练设定。默认 AdamW、30 epoch、batch 64、学习率 0.001、weight decay 0.0001、梯度裁剪 1.0。模型例外及参数以有效配置为准。
- Baseline 固定上限训练。Tuned 各含两个预设候选（baseline、regularized），每个候选采用相同 30 epoch 上限。Regularized 配置包含模型专属容量、Dropout、学习率或 batch 调整，以及增强训练配置。增强配置为 validation plateau 调度、耐心 6 epoch 的 Early Stopping、weight decay 0.001，训练期 Raw EEG 可添加标准差 0.02 的标准化单位 Gaussian 噪声。
- 以验证 trial Macro-F1 最大的 checkpoint 为准，并列取验证窗口交叉熵最低，其次取最早 epoch 或先列出的候选。Tuned 仅对选中模型评估测试集。LSTM 消融预先登记 baseline、compact、stable、regularized 四组，分别考察容量、增强训练配置与组合。
- Test 每个窗口输出正类概率，按 trial 平均概率，`p(high) ≥ 0.5` 判为高类。EEGMamba 的每个 trial 只有 1 个窗口（整试次），因此试次概率等于该窗口概率；其余配置仍为 60 个 1 s 窗口的平均。模型选型、超参数和 epoch 均由验证集决定。训练和验证曲线为窗口交叉熵与准确率，训练曲线基于当轮训练 minibatch；早停后跨被试曲线在每个 epoch 仅平均当轮仍在运行的模型。
- v2.0 初始实现默认使用 CPU。当前入口可选择设备，实际设备记录在有效配置与日志中，详见 [训练设备](../README.md#13-训练设备)。Run 包含 YAML/有效配置、数据和源码快照、依赖和 Git 状态、划分、训练日志、候选验证分数、所选 checkpoint、标准化器、窗口/试次预测、指标和图像。轻量 Smoke Test 使用 1 名被试或 2/1/1 跨被试、每 trial 前 2 个窗口、2 epoch。其结果用于流程核验。

### 2.7 指标与统计

指标定义见 §7.1。DEAP 特有口径：

- 按 seed 和任务输出每个测试被试的完整 trial 指标，再对该 seed 的被试指标无权平均。组内离散程度用样本标准差，且提供全体测试 trial 池化指标。跨 seed 汇总每次被试均值，再报告均值、样本标准差和逐 seed 分布，注明有效组数。
- 混淆矩阵按 trial 池化，计数与按真实类别行归一化两版。另生成各被试 Accuracy、Macro-F1、训练/验证曲线和按 protocol × task 分组的模型及表示对照图。配对对照使用共同 seed 及一致的分组哈希。测试被试可能跨 seed 重复，分布图用于描述重复运行变动。

### 2.8 来源与版本

采用 LibEER 的 DEAP 预设比例、标签边界、试次分组、基线校正和频带特征作为参考。实现固定在 Commit `dddff9776dbdae21195fe320dff0a5ba61628a18`，已核对预设文档、参数文档、加载、特征、划分、模型训练脚本与论文 III-B 至 III-D。LibEER 通用训练以所选验证指标选 checkpoint，部分脚本在验证集缺失时以测试集替代。v2.0 每次划分均设置独立验证集，并以试次级指标为主。论文 DOI 为 `10.1109/TAFFC.2025.3605833`。 [论文](https://arxiv.org/html/2410.09767v3) · [PresetSetting.md](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/docs/PresetSetting.md) · [SettingParameters.md](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/docs/SettingParameters.md) · [训练与指标实现](https://github.com/XJTU-EEG/LibEER/tree/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER)

**版本变更**：

| 版本 | 日期 | 变更 | 影响 |
| --- | --- | --- | --- |
| v2.0 | 2026-11-27 | 对齐 LibEER DEAP 三路划分、边界标签和试次内分析，统一 Braindecode Raw EEG 模型、频带特征及训练、验证、评价记录 | EXP-001 v2.0 |
| v2.1 | 2026-12-01 | 新增 EEG Conformer 与 FAT baseline；不改变 Task、Dataset、Data Split、Preprocessing 与 Metrics | EXP-003 |
| v2.2 | 2026-12-02 | 新增预训练 EEGMamba baseline；该实验单独使用整试次窗口（60 s）并在模型内 128→200 Hz 重采样；其他配置不变 | EXP-004 |

当前规则沿用情绪分类协议 v2.2。2026-12-09 的文档重构见 §7.8。

## 3. 癫痫检测

### 3.1 任务定义与共享协议

癫痫检测在 4 s 窗口上判断 seizure vs non-seizure，窗口步长 2 s。当前数据集为 CHB-MIT；后续加入同一任务的数据集沿用本节的窗口标签规则、通道级伪迹掩码与窗口级评价。

- 窗口标签：与发作区间重叠 ≥ 50% 记正类；无重叠且距最近发作 ≥ 60 s 记负类；其余为不确定窗口，不参与训练和评价。
- 导联：固定 18 导共同双极。一个窗口内至少 9/18 个通道同时满足非削顶、非平直、非 NaN/Inf，窗口才保留；被削顶/平直/非有限的通道在该窗口屏蔽。被屏蔽通道的特征记缺失，训练折用该特征的中位数填补后再 `StandardScaler`。
- 伪迹剔除的硬剔除仅限：NaN/Inf、平直（std < 1 µV）、原始 EDF 可核验 ADC 削顶。`|x| > p99.99` 与 `median ± 8×MAD` 只作质量标记，不剔除窗口。CHB 不使用幅度规则。
- 主指标为窗口级 Macro-F1；按测试 patient 汇总后报告 mean ± std。另报 balanced accuracy、AUC 与每类 F1。指标定义见 §7.1。
- 主分析固定 `C=1.0`。C 敏感性检查只用训练集/验证集，C ∈ {0.1, 1, 10}，结果单独报告。

### 3.2 数据集差异表（CHB-MIT）

| 项目 | CHB-MIT |
| --- | --- |
| 独立单元 | patient；`chb01` + `chb21` 合并，Primary 22 人 |
| 通道 | 18 导共同双极 |
| 采样率 | 256→128 Hz |
| 窗口 / 步长 | 4 / 2 s |
| 划分 | 5 折 × 5 次 grouped CV，按 patient 分组 |
| Store | `chbmit-primary-v1` |
| 许可 | ODC-By 1.0 |
| 状态 | Primary 22 人完成；chb09 Exploratory |

**Primary Cohort（22 人）**：chb01, chb02, chb03, chb04, chb05, chb06, chb07, chb08, chb10, chb11, chb12, chb13, chb14, chb15, chb16, chb17, chb18, chb19, chb20, chb22, chb23, chb24。**chb09 排除**：通道级规则下仅 62/139 个发作窗口有效（44.6%），平均有效通道 8.46（低于 9/18 门槛），低于 50% 保留率；其 62 个有效窗口与 139 个候选窗口全部保留，归档为 **CHB-MIT Exploratory Cohort**，不参与主分析训练和评价，也不用于主结果。

683/686 个 EDF 可映射到 18 导共同双极；`chb12_27/28/29` 因 CS2 参考/单极导联排除，涉及 13 次发作（chb12_27 6 次、chb12_28 1 次、chb12_29 6 次）。Primary 队列在完整预处理下的发作窗口保留 5,296/5,515（96.0%），non-seizure 保留 99.72%。排除规则和文件级原因写入 Run 的 `metadata/inventory.json`，不得只写在报告中。

### 3.3 数据划分

- CHB：5 折 × 5 次重复，按独立 patient 分组，按发作负担分层；正式检验前报告每个测试病人的阳性窗口数。
- 每个 fold 重新拟合 scaler、特征选择和任何切线空间参考；测试集只在最终评价读取。
- 划分快照写入 `splits/fold-{k}.json`；同一 fold 内所有预处理臂复用同一划分。窗口上限见 §7.4。

### 3.4 预处理与伪迹剔除

- 四档预处理定义见 §7.2；所有臂共享同一候选窗口索引。CHB 陷波 60 Hz。
- CHB 通道级掩码与中位数填补见 §3.1；Run 报告必须给出各臂/类别 `valid` 保留率和质量标记率。
- CHB 的 C 敏感性检查只用训练集/验证集，C ∈ {0.1, 1, 10}；主分析固定 C=1.0。
- 特征与经典基线：B1 = log band power + Hjorth + LinearSVC；B1a = 仅 log band power。B3 不用于 CHB；B2 仅在通过 ICA 纳入门槛（G3）后启用。

### 3.5 基线

CHB 启用 B1（log band power + Hjorth）与 B1a（仅 log band power）；B2 仅在通过 ICA 纳入门槛（G3）后启用；B3 不用于 CHB。分类器定义见 §7.3；C 敏感性见 §3.4。

### 3.6 指标与评价协议

- 主指标 macro-F1；另报 balanced accuracy、AUC、每类 F1。按测试 patient 汇总 mean ± std。二分类单类真实标签时 AUC/balanced accuracy 记缺失。
- 事件级次要指标：每个发作是否至少有一个正类窗口、每小时误报数；不作为主判定。
- 主检验：完整预处理 vs 格式基线；按 patient bootstrap 10,000 次，报告配对差值均值与 95% CI。次要步骤标为探索性，不做跨数据集多重校正。
- 窗口上限 100k（发作窗口全留，非发作抽样补齐）；所有臂使用同一上限和候选窗口。

### 3.7 覆盖门槛、敏感性与证据

| 项目 | 规则 / 证据 |
| --- | --- |
| 最低覆盖 | 每个纳入的测试 patient 在完整预处理下至少 5 个发作窗口，且发作窗口保留率 ≥ 50%；不足者在该臂剔除并报告 |
| 当前证据 | Primary 22/22 通过；最低保留率 64.06%（chb05），最低有效发作窗口 49（chb16）。chb09 62/139（44.6%）归档 Exploratory。队列与窗口计数见 `data/chbmit/preprocessed/20261208-chbmit-cohort-v12/metadata/chbmit_cohort.json` |
| 敏感性 | C ∈ {0.1, 1, 10} 仅用训练/验证集；主分析 C=1.0 |

### 3.8 来源与版本

当前规则沿用原多数据集基准协议中 CHB 的 v1.2 队列规则（v1.1 基础规则 + v1.2 Primary Cohort 修订）。历史 v1.0/v1.1 的窗口级削顶规则已废弃，冻结全文见 [archive/Protocol_History.md](archive/Protocol_History.md#bp-002-版本历史)。变更记录见 §7.8。

## 4. 睡眠分期

### 4.1 任务定义与共享协议

睡眠分期在 30 s epoch 上做五分类：W / N1 / N2 / N3 / R。当前数据集为 HMC；后续加入同一任务的数据集沿用本节的 epoch 级标注、评价与覆盖规则。

- 标签来源以 `_sleepscoring.edf` 的 annotation 为准；`_sleepscoring.txt` 只做交叉核对并记录偏差。`Lights off/on`、`Annotation` 等非分期事件剔除。
- 固定 4 导 EEG。伪迹剔除的硬剔除仅限 NaN/Inf、平直（std < 1 µV）、原始 EDF 可核验 ADC 削顶；`|x| > p99.99` 与 `median ± 8×MAD` 只作质量标记，不剔除窗口。
- 主指标 macro-F1；另报 balanced accuracy 与每类 F1。按测试 subject 汇总 mean ± std。指标定义见 §7.1。
- 正式执行前必须按实际 epoch 报告 train/val/test 五类覆盖，不能只报主导分期被试数。

### 4.2 数据集差异表（HMC）

| 项目 | HMC |
| --- | --- |
| 独立单元 | subject；151 人 |
| 通道 | 4 EEG：F4-M1、C4-M1、O2-M1、C3-M2 |
| 采样率 | 256→128 Hz |
| 窗口 / 步长 | 30 / 30 s（epoch） |
| 划分 | 106 / 22 / 23，按主导分期近似分层 |
| Store | `hmc-full-v1` |
| 许可 | CC BY 4.0 |
| 状态 | 正式 B1 完成 |

SN032 因 EDF 削顶仅保留 97/1188 个 epoch（8.2%），主方案保留并做纳入/排除敏感性分析。W/N1 的保留率低于 N2/N3/R。

### 4.3 数据划分

- HMC：单次约 70/15/15，按主导分期近似分层；先核验纳入清单再冻结。
- 每个 fold 重新拟合 scaler、特征选择和任何切线空间参考；测试集只在最终评价读取。
- 划分 seed 42；划分快照写入 `splits/fold-{k}.json`。窗口上限见 §7.4。

### 4.4 预处理与特征

- 四档预处理定义见 §7.2；所有臂共享同一候选窗口索引。HMC 陷波 50 Hz；`amp_mad` 只作质量标记。
- 特征与经典基线：B1 = log band power + Hjorth + LinearSVC；B1a = 仅 log band power。B3 不用于 HMC；B2 仅在通过 ICA 纳入门槛（G3）后启用。
- 必须按实际 epoch 报告各 split 五类覆盖；不能只报主导分期被试数。

### 4.5 基线

HMC 启用 B1（log band power + Hjorth）与 B1a（仅 log band power）；B2 仅在通过 ICA 纳入门槛（G3）后启用；B3 不用于 HMC。分类器定义见 §7.3。

### 4.6 指标与评价协议

- 主指标 macro-F1；另报 balanced accuracy、每类 F1。按测试 subject 汇总 mean ± std。
- 主检验：完整预处理 vs 格式基线；按 subject bootstrap 10,000 次，报告配对差值均值与 95% CI。次要步骤标为探索性。
- 窗口上限：全量（137,243）；所有臂使用同一上限和候选窗口。

### 4.7 覆盖门槛、敏感性与证据

| 项目 | 规则 / 证据 |
| --- | --- |
| 最低覆盖 | train/val/test 每个 split 的 W/N1/N2/N3/R 各至少 100 个伪迹剔除后有效 epoch |
| 当前证据 | test 有效 W 3,403 / N1 2,088 / N2 7,619 / N3 3,748 / R 2,835，全部通过（`runs/20261208-hmc-test-coverage`） |
| 敏感性 | SN032 纳入 vs 排除：相同 train/val 划分与同一验证集；val macro-F1 / balanced accuracy / 每类 F1；不进入主判定。结果见 EXP-035 与 Run `20261208-hmc-sn032-sensitivity` |

### 4.8 来源与版本

当前规则沿用原多数据集基准协议中 HMC 的 v1.1 规则与 v1.3 统计口径。变更记录见 §7.8。

## 5. 运动想象

### 5.1 任务定义与共享协议

运动想象在 cue 后的固定时间窗上做分类：BCI Competition IV 2a 为 4 类（左手、右手、双脚、舌头），2b 为 2 类（左手、右手）。两个数据集共享同一套事件对齐、LOSO、预处理臂与指标；差异见 §5.2。

- 事件对齐以 `.mat` 的 `trial` 字段（cue 样本点）为锚点，在配置中写死相对 cue 的 `tmin/tmax`（秒）；用 MOABB 的 BNCI2014_001/004 读取结果核对事件对齐，不使用模糊的“cue 起点取 4 s”。
- 划分：LOSO（9 折），按 subject 隔离；每个 fold 重新拟合 scaler、特征选择和任何切线空间参考；测试集只在最终评价读取。
- 预处理：四档定义见 §7.2；所有臂共享同一候选窗口索引。BCI 陷波 50 Hz；`amp_mad` 只作质量标记；硬剔除 0 个窗口。
- 主指标 macro-F1；另报 balanced accuracy 与每类 F1。按测试 subject 汇总 mean ± std。指标定义见 §7.1。
- 最低覆盖：每个 LOSO 测试 subject 的每个类别至少 10 个试次。

### 5.2 数据集差异表（BCI 2a vs 2b）

| 项目 | BCI 2a | BCI 2b |
| --- | --- | --- |
| 类别 | 4 类：left_hand / right_hand / feet / tongue | 2 类：left_hand / right_hand |
| 独立单元 | subject / 9 | subject / 9 |
| 通道 | 22 EEG | 3 EEG：C3、Cz、C4 |
| 采样率 | 250→128 Hz | 250→128 Hz |
| 窗口 / 步长 | 4 / 4 s | 4.5 / 4.5 s |
| cue 窗口 | cue+[2,6] s | cue+[3,7.5] s |
| 试次 | 每人每类 72 | 每人每类 200–220 |
| 窗口数 | 2,592（9 × 4 × 72） | 3,680 |
| 划分 | LOSO 9 折 | LOSO 9 折 |
| Store | `bci2a-full-v1` | `bci2b-full-v1` |
| 许可 | CC BY-ND 4.0；衍生数据再分发需单独核对 | 同左 |
| 状态 | 正式 LOSO 完成 | 正式 LOSO 完成 |

### 5.3 数据划分

- BCI 2a/2b：LOSO（9 折），按 subject 隔离。
- 每个 fold 重新拟合 scaler、特征选择和任何切线空间参考；测试集只在最终评价读取。
- 划分快照写入 `splits/fold-{k}.json`；同一 fold 内所有预处理臂复用同一划分。窗口上限见 §7.4。

### 5.4 预处理与特征

- 四档预处理定义见 §7.2；所有臂共享同一候选窗口索引。BCI 陷波 50 Hz；`amp_mad` 只作质量标记；A2 硬剔除 0 个窗口。
- 特征：B1 = log band power + Hjorth；B1a = 仅 log band power；B3 = Riemannian + SVM。B2 仅在通过 ICA 纳入门槛（G3）后启用。

### 5.5 基线

BCI 2a/2b 启用 B1（log band power + Hjorth）、B1a（仅 log band power）与 B3（Riemannian + SVM）；B2 仅在通过 ICA 纳入门槛（G3）后启用。分类器定义见 §7.3。

### 5.6 指标与评价协议

- 主指标 macro-F1；另报 balanced accuracy、每类 F1。按测试 subject 汇总 mean ± std。
- 主检验：完整预处理 vs 格式基线；按 subject bootstrap 10,000 次，报告配对差值均值与 95% CI。次要步骤标为探索性。
- 窗口上限：全量；所有臂使用同一上限和候选窗口。

### 5.7 覆盖门槛与证据

| 项目 | 规则 / 证据 |
| --- | --- |
| 最低覆盖 | 每个 LOSO 测试 subject 的每个类别至少 10 个试次 |
| 当前证据 | 2a 每人每类 72；2b 每人每类 200–220；9/9 通过（`runs/20261208-bci2a-loso-coverage`、`runs/20261208-bci2b-loso-coverage`） |

### 5.8 来源与版本

当前规则沿用原多数据集基准协议中 BCI 2a/2b 的 v1.1 规则与 v1.3 统计口径。事件对齐使用 MOABB 1.4.3。变更记录见 §7.8。

## 6. 临床 EEG 二分类

### 6.1 任务定义与共享协议

临床 EEG 二分类把 EEG 判为两类中的一个：CUCOVID 为 COVID vs control，NMT 为 normal vs abnormal。两个数据集的临床问题与标签语义不同，但共享二分类评价流程：窗口分数先在独立单元内平均，再以 0 为阈值判类，按独立单元计算指标与 bootstrap。

- 独立单元：CUCOVID 为 subject；NMT 为 subject（每条 recording 对应一名被试，subject 与 recording 等价）。
- 评价层级：CUCOVID 在被试级、NMT 在 recording 级取窗口 `decision_function` 的均值，再以 0 为分类阈值；最终置信区间以被试为 resampling cluster。
- 主指标 macro-F1；另报 balanced accuracy 与 AUC。二分类单类真实标签时 AUC/balanced accuracy 记缺失。指标定义见 §7.1。
- 预处理：四档定义见 §7.2；所有臂共享同一候选窗口索引。硬剔除规则同 §7.2。
- 经典基线：B1 = log band power + Hjorth + LinearSVC；B1a = 仅 log band power；B2 仅在通过 ICA 纳入门槛（G3）后启用；B3 不用于本任务。
- 后续加入同一任务的数据集沿用本节的窗内平均、阈值 0 与 subject bootstrap；数据集差异写入 §6.2。

### 6.2 数据集差异表（CUCOVID vs NMT）

| 项目 | CUCOVID | NMT |
| --- | --- | --- |
| 临床问题 | COVID vs control | normal vs abnormal |
| 独立单元 | subject / 170 | subject / 2417（每条 recording 对应一名被试） |
| 通道 | 21 EEG | 19 EEG |
| 采样率 | 200→128 Hz | 200→128 Hz |
| 窗口 / 步长 | 4 / 2 s | 4 / 2 s |
| 划分 | 118 / 26 / 26 | 1692 / 363 / 362 |
| 陷波 | 60 Hz | 50 Hz |
| 数据集级处理 | 排除 photic/recovery；`LLAMANDO` 只作质量标记 | `unit_scale: 1000`（mV→µV）；关闭 `use_edf_rails` |
| Store | `cucovid-full-v1` | `nmt-full-v1` |
| 许可 | CC0 1.0 | CC BY 4.0 |
| 状态 | 正式 B1 完成；exploratory（test 在冻结前用于敏感性分析） | seed 42 完成；43/44 待补 |

### 6.3 CUCOVID 专用规则

- 主分析只纳入可核验的无光刺激闭眼静息段，4 s 窗口、2 s 步长。`events.tsv` 的实际 `trial_type` 及别名：`ojos cerrados`（闭眼）、`ojos abiertos`（睁眼）、`discontinuity`（记录间隙）、`photic stimulation`（闪光事件）、`fotoestimulacion`（光刺激块标记）、`recuperacion`（恢复标记）、`LLAMANDO`（通话标注，非刺激）。
- 闭眼段：从 `ojos cerrados` 到下一个 `ojos abiertos`；连续同类事件合并；遇 `discontinuity` 切开；记录末尾仍闭眼则延伸到 EDF 末尾。
- 光刺激块：以连续 `photic stimulation` 事件（间隔 > 30 s 视为新块）为主，块起点取首个闪光与邻近 `fotoestimulacion` 的较早者。`recuperacion` 表示恢复期**起点**；恢复终点取其后首个 `ojos abiertos`，没有则取 EDF 末尾。从闭眼段中减去整个 `[光刺激起点, 恢复终点]`。单个孤立闪光且无邻近标记/恢复时只记 `isolated_photic` 质量事件，不单独剔除大段闭眼数据。
- 边界无法核验：若闪光块后没有 `recuperacion`，或只有标记没有可核验终点，则整段受影响的闭眼段剔除，不做近似裁剪。
- `recuperacion` 语义：33 名有该标记的被试中 29 名之后没有新的 `ojos abiertos`，EDF 仍继续 32.6–118.6 s（中位 75.0 s）；结合 `fotoestimulacion` 也在闪光开始附近出现，主分析按“恢复期起点”处理，终点取下一段明确睁眼或 EDF 末尾。
- `LLAMANDO` 不改变主分析区间，但计入 `other_events_inside_closed` 质量标记，报告人数与事件数；若后续确认其代表非静息状态，再作为敏感性分析排除。
- 正式 Run 的窗口数：COVID 87 人 / 17,162 窗口，control 83 人 / 19,108 窗口。伪迹剔除后若某被试无有效窗口，在该臂剔除并报告；若测试集某一类全部消失，该任务在该臂不可评价。
- 覆盖门槛：排除后每组至少 50 名被试、5,000 个窗口，且保留 ≥ 80% 可评价被试；不足则不得进入主矩阵。
- **冻结前敏感性使用记录**：CUCOVID 的 26 人 test split（13 COVID / 13 control）已在冻结前用于 `LLAMANDO` 敏感性分析。该结果仅用于协议冻结前的可行性检查，不作为正式测试结果或跨任务收益假设的证据；正式评价时必须如实标注该历史，CUCOVID 的确认性结论按 exploratory 处理，除非另有独立重复。

### 6.4 NMT 专用规则

- 被试与 recording 1:1：2417 名被试、每人恰一条 recording；每个 `sub-*` 同时是 subject 与 recording ID。
- 标签来源为 Zenodo 10909103 的 `Labels.csv`（`loc` 字段只记录原始 train/eval 划分，不用于本地划分）。`recordname` 与本地 2417 个 BIDS sidecar 的 `OriginalFilename` 唯一一一匹配（2417/2417，重复 0，未匹配 0）；2002 normal / 415 abnormal。
- 本地划分 1692 / 363 / 362（seed 42，按 label 分层）；train/val/test 的 normal:abnormal 为 1401:291 / 301:62 / 300:62。原始 `loc=train/eval` 不用于本地划分，避免原始实验划分进入本地评价。
- 幅度标度：EDF 头把物理量标为 `uV`，但 16-bit 计数对应约 ±3 mV 满量程（LSB ≈ 0.05–0.1 µV），数值实际是 mV；加载时乘 1000 转成 µV，否则典型 std 只有约 0.1 µV，伪迹剔除的 `std < 1 µV` 会误删 99.9% 窗口。该标度写入配置 `unit_scale` 与 Run 元数据；正式结果必须报告该选择，并在敏感性分析中复核。
- 削顶：NMT EDF 的 physical min/max 等于各通道自身数据范围，数字上下限不是可核验的 ADC 饱和；因此 NMT 关闭 EDF rail 削顶检测（`artifacts.use_edf_rails: false`），伪迹剔除规则只硬剔除 NaN/Inf 与平直通道。
- 候选窗口 877,202（normal 720,396 / abnormal 156,806）；train/val/test 窗口 614,779 / 128,268 / 134,155。训练集按 recording 分层抽样上限 100k；所有臂使用同一上限和候选窗口。
- 覆盖门槛：train 每类 ≥100、val/test 每类 ≥50 个独立 subject，且每个 split 两类均出现。当前证据：train 1401/291、val 301/62、test 300/62，全部通过。审计见 [nmt_g1_audit.json](03_Methods_Experiments/cross_task/EXP-035_evidence/nmt_g1_audit.json)。

### 6.5 数据划分

- CUCOVID：单次约 70/15/15（118 / 26 / 26），按 COVID/control 分层；先核验纳入清单再冻结。
- NMT：1692 / 363 / 362（seed 42，按 label 分层）。
- 每个 fold 重新拟合 scaler、特征选择和任何切线空间参考；测试集只在最终评价读取。
- 划分快照写入 `splits/fold-{k}.json`；同一 fold 内所有预处理臂复用同一划分。窗口上限见 §7.4。

### 6.6 预处理与特征

- 四档预处理定义见 §7.2；所有臂共享同一候选窗口索引。
- CUCOVID：陷波 60 Hz；光刺激/恢复段排除规则见 §6.3；`LLAMANDO` 只作质量标记。
- NMT：陷波 50 Hz；`unit_scale: 1000`；关闭 `use_edf_rails`；伪迹剔除只硬剔除 NaN/Inf 与平直。
- 特征：B1 = log band power + Hjorth；B1a = 仅 log band power。B3 不用于本任务。

### 6.7 基线

CUCOVID 与 NMT 启用 B1（log band power + Hjorth）与 B1a（仅 log band power）；B2 仅在通过 ICA 纳入门槛（G3）后启用；B3 不用于本任务。分类器定义见 §7.3。

### 6.8 指标与评价协议

- CUCOVID 在被试级、NMT 在 recording 级取窗口 `decision_function` 的均值，再以 0 为分类阈值，于测试单元之间计算 macro-F1、balanced accuracy 和 AUC。
- 主检验：完整预处理 vs 格式基线；按独立单元 bootstrap 10,000 次，报告配对差值均值与 95% CI。次要步骤标为探索性，不做跨数据集多重校正。
- 窗口上限：CUCOVID 全量；NMT 候选窗口全量 877,202，训练集按 recording 分层抽样上限 100k。所有臂使用同一上限和候选窗口。

### 6.9 覆盖门槛、敏感性与证据

| 项目 | 规则 / 证据 |
| --- | --- |
| CUCOVID 覆盖 | 排除后每组至少 50 名被试、5,000 个窗口，且保留 ≥80% 可评价被试。当前 COVID 87 人 / 17,162 窗口，control 83 人 / 19,108 窗口，通过 |
| NMT 覆盖 | train 每类 ≥100、val/test 每类 ≥50 个独立 subject，且每个 split 两类均出现。当前 train 1401/291、val 301/62、test 300/62，通过 |
| HMC SN032 敏感性 | 见 §4.7 |
| CUCOVID `LLAMANDO` 敏感性 | 主分析只作质量标记；敏感性方案复用同一 split/模型，排除与标记重叠窗口（零时长标记按前后各 2 s），报告两组损失窗口/被试与 subject-level 指标；不参与主判定。结果见 RUN `20261208-cucovid-llamando-sensitivity` |

### 6.10 来源与版本

当前规则沿用原多数据集基准协议中 CUCOVID 的 v1.3 规则与 NMT 的 v1.3 规则。NMT 纳入门槛（G1）于 2026-12-08 通过；审计证据见 [EXP-035_evidence](03_Methods_Experiments/cross_task/EXP-035_evidence)。变更记录见 §7.8。

## 7. 跨任务规则

### 7.1 指标定义与统计

- 主指标 Macro-F1。另记 Accuracy、Macro Precision、Macro Recall、Balanced Accuracy、基于正类概率的 ROC-AUC。两类固定为 `[0,1]`，Precision / Recall / F1 的零除贡献记 0。只有一个真实类别时，Balanced Accuracy 与 ROC-AUC 写为 `null`，汇总时排除并报告有效样本数。两类均存在时，Balanced Accuracy 等于 Macro Recall。
- 按独立单元输出指标，再对该单元集合无权平均；组内离散程度用样本标准差，并提供全体测试单元池化指标。跨 seed 汇总每次单元均值，再报告均值、样本标准差和逐 seed 分布，注明有效组数。
- 主检验：每个任务一次完整预处理 vs 格式基线；按独立单元 bootstrap 10,000 次，报告配对差值均值与 95% CI。次要步骤（滤波−格式基线、伪迹剔除−滤波、完整预处理−伪迹剔除、经典基线 B1−B1a、B3−B1）标为探索性，不做跨数据集多重校正。
- 配对比较：在同一测试单元集合上比较两个臂；每次 bootstrap 同步重采样两个臂的单元，并在重采样内重算指标差。共用划分的采样种子先计算各自差值，再在同一重采样下对差值取均值。
- 合格任务数 6：≥4 个任务 CI 下界 > 0 才主张跨任务收益；若 NMT 覆盖核验未通过，按 5 个任务 ≥4 报告，不做事后改判。否则按任务依赖或无证据报告。
- 六项主任务与统计口径在查看正式测试结果前锁定；v1.3 不修改任何已有质量控制算法或阈值，本次重构也不修改。
- NMT 以 recording 级窗口 `decision_function` 均值评价，bootstrap cluster 为 subject；NMT 每个 subject 恰有一条 recording，因此 subject 与 recording 等价。

### 7.2 预处理四档与伪迹剔除

四档定义沿用 [M-010](03_Methods_Experiments/cross_task/M-010_multidataset_preprocessing/Method.md)：

- **A0 格式基线**：只解码、重采样到 128 Hz、切窗。
- **A1 滤波**：加 0.5–45 Hz 带通与工频陷波。
- **A2 伪迹剔除**：加坏窗/坏通道剔除。
- **A3 完整预处理**：加逐窗口、逐通道 z-score。
- 所有臂共享同一候选窗口索引。伪迹剔除的硬剔除仅限：NaN/Inf、平直（std < 1 µV）、原始 EDF 可核验 ADC 削顶。`|x| > p99.99` 与 `median ± 8×MAD` 只作质量标记，不剔除窗口（CHB 不使用幅度规则）。
- CHB 通道级掩码：一个窗口内至少 9/18 个通道同时满足非削顶、非平直、非 NaN/Inf，窗口才保留；被屏蔽通道的特征记缺失，训练折用该特征的中位数填补后再 `StandardScaler`。
- 格式基线存储同时保存逐采样 `clipped` 掩码；Run 报告必须给出各臂/类别 `valid` 保留率和质量标记率。
- 每个 fold 重新拟合 scaler、特征选择和任何切线空间参考；测试集只在最终评价读取。

各数据集陷波频率：

| 数据集 | 陷波 |
| --- | --- |
| DEAP | 无项目层陷波；官方预处理已做 4–45 Hz 带通 |
| CHB-MIT | 60 Hz |
| HMC | 50 Hz |
| CUCOVID | 60 Hz |
| BCI 2a/2b | 50 Hz |
| NMT | 50 Hz |

### 7.3 经典基线

| 基线 | 定义 | 适用范围 |
| --- | --- | --- |
| B1 | log band power + Hjorth + `LinearSVC(C=1.0, class_weight='balanced', max_iter=10000)` | 全部跨任务 benchmark 任务 |
| B1a | 仅 log band power + 同一 LinearSVC | 全部跨任务 benchmark 任务 |
| B2 | ICA 消融 | 通过 ICA 纳入门槛（G3）的数据集 |
| B3 | Riemannian + SVM | 仅 BCI 2a/2b |

分类器统一 `StandardScaler`（训练折拟合）。主矩阵各臂固定 `C=1.0`；CHB 的 C 敏感性检查只用训练集和验证集，C ∈ {0.1, 1, 10}，结果单独报告。

### 7.4 窗口上限

| 数据集 | 上限 | 说明 |
| --- | --- | --- |
| CHB-MIT | 100k | 发作窗口全留，非发作抽样补齐 |
| HMC | 全量（137,243） | 规模可接受 |
| CUCOVID | 全量 | 规模小 |
| BCI 2a/2b | 全量 | 规模小 |
| NMT | 候选全量 877,202；训练抽样上限 100k | 按 recording 分层抽样 |

所有臂使用同一上限和候选窗口；上限只限制训练集。

### 7.5 覆盖门槛汇总

| 任务 / 数据集 | 最低覆盖要求 | 当前证据 |
| --- | --- | --- |
| 情绪分类 / DEAP | 无覆盖门槛；仅试次内/跨被试划分 | — |
| 癫痫检测 / CHB-MIT | 每个纳入的测试 patient 至少 5 个发作窗口，且发作窗口保留率 ≥ 50% | Primary 22/22 通过；chb09 62/139 归档 Exploratory |
| 睡眠分期 / HMC | 每个 split 的 W/N1/N2/N3/R 各至少 100 个有效 epoch | test W 3,403 / N1 2,088 / N2 7,619 / N3 3,748 / R 2,835，通过 |
| 运动想象 / BCI 2a/2b | 每个 LOSO 测试 subject 每类至少 10 个试次 | 9/9 通过 |
| 临床 EEG 二分类 / CUCOVID | 每组至少 50 名被试、5,000 个窗口，且保留 ≥80% 可评价被试 | COVID 87 人 / 17,162 窗口；control 83 人 / 19,108 窗口，通过 |
| 临床 EEG 二分类 / NMT | train 每类 ≥100、val/test 每类 ≥50 个独立 subject，且每个 split 两类均出现 | train 1401/291、val 301/62、test 300/62，通过 |

覆盖不足时只报告该任务/该臂的可用子集，不改变其他任务；所有剔除原因写入 Run 的 `metadata/inventory.json`。

### 7.6 敏感性分析

| 分析 | 主方案 | 敏感性方案 | 报告口径 |
| --- | --- | --- | --- |
| HMC SN032 | 保留 SN032，统一逐窗伪迹剔除掩码 | 相同 train/val 划分，训练集纳入 vs 排除 SN032；同一验证集 | val macro-F1 / balanced accuracy / 每类 F1；不进入主判定。结果见 EXP-035 与 Run `20261208-hmc-sn032-sensitivity` |
| CUCOVID LLAMANDO | 只作质量标记，不改变窗口 | 同一 split/模型；排除与标记重叠窗口，零时长标记按前后各 2 s；报告两组损失窗口/被试与 subject-level 指标 | 主分析不变；敏感性单独报告，不参与跨任务收益判定。结果见 EXP-035 与 Run `20261208-cucovid-llamando-sensitivity` |

**冻结前敏感性使用记录**：CUCOVID 的 26 人 test split 已在冻结前用于 `LLAMANDO` 敏感性分析；正式评价时必须如实标注，CUCOVID 的确认性结论按 exploratory 处理。

### 7.7 激活条件（G0–G6）

1. 研究问题与多数据集 benchmark 版本登记并冻结；
2. 六项门槛（G0–G5）通过并记录证据；
3. CUCOVID 排除前后两组人数/时长/窗口数满足预设覆盖下限；
4. HMC SN032 等削顶记录的通道/记录处理已决定；
5. CHB 削顶造成的发作窗口损失已报告并获准；
6. 数据版本、配置、划分哈希、Run ID 与统计口径已写入 Run 记录；
7. NMT 全量覆盖核验通过并记录（train 每类 ≥100、val/test 每类 ≥50 个独立 subject）。

### 7.8 版本、变更与历史映射

**当前版本**：2026-12-09 按任务重构。规则内容等价于原 DEAP 基准协议 v2.2 与原多数据集基准协议 v1.3；本次只改变组织方式，并按机器记录修正以下过期表述：

| 修正项 | 旧表述 | 现表述 / 依据 |
| --- | --- | --- |
| NMT 训练窗口上限 | §3.5 写“NMT 全量（877,202 窗口）” | 候选窗口全量 877,202；训练集按 recording 分层抽样上限 100k。依据 `nmt.yaml` `train_cap: 100000` 与 Run `20261208-nmt-formal-b1` 的 `train_window_cap` |
| NMT 独立单元 | catalog 写 `recording`，config 写 `subject` | 统一为 subject（每条 recording 对应一名被试，subject 与 recording 1:1）。依据 `runs/20261208-nmt-full-preprocess/metadata/inventory.json` |
| 陷波频率 | §3.3 只对 NMT 提到 50 Hz | 逐数据集写入 §7.2：CHB/CUCOVID 60 Hz，HMC/BCI/NMT 50 Hz |
| HMC 覆盖口径 | §3.7 写“每一折” | 改为“每个 split”；HMC 是单次 holdout，不是 CV |
| CUCOVID 窗口数 | §3.7 写 COVID 17,161 / control 19,109 | 正式 Run 为 COVID 17,162 / control 19,108。依据 `runs/20261208-cucovid-full-preprocess/run.json` |
| HMC 窗口数 | §3.5 写“约 127k” | 正式 Run 为 137,243。依据 `runs/20261208-hmc-full-preprocess/run.json` |

**历史编号映射**：

| 当前任务 / 章节 | 历史协议 | 说明 |
| --- | --- | --- |
| 情绪分类（§2） | DEAP 基准协议（BP-001）v2.2 | v2.0/v2.1/v2.2 的模型与实验见 EXP-001/003/004 |
| 癫痫检测（§3） | 多数据集基准协议（BP-002）v1.1–v1.3 | CHB Primary 22 人；v1.2 队列规则 |
| 睡眠分期（§4） | 多数据集基准协议（BP-002）v1.1–v1.3 | HMC |
| 运动想象（§5） | 多数据集基准协议（BP-002）v1.1–v1.3 | BCI 2a/2b |
| 临床 EEG 二分类（§6） | 多数据集基准协议（BP-002）v1.1–v1.3 | CUCOVID + NMT |

历史 Run 的 `protocol` 字段（`BP-001 v2.0`、`BP-001 v2.2`、`BP-002 v1.0`–`v1.3`）是 provenance，不随本文档重命名；引用这些 Run 时保留原值。冻结全文见 [archive/Protocol_History.md](archive/Protocol_History.md)。多数据集协议于 2026-12-08 冻结；本次重构沿用冻结规则。多数据集实验与证据见 [EXP-035](03_Methods_Experiments/cross_task/EXP-035_multidataset_preprocessing_baselines.md)。本次重构不修改任何质量控制算法或阈值。

**变更记录**：

| 日期 | 变更 | 原因 | 影响的 EXP/Run |
| --- | --- | --- | --- |
| 2026-12-09 | 按任务重构为 §2–§6；§7 集中跨任务规则；修正 NMT 上限/单元、陷波、HMC 口径与窗口数、CUCOVID 窗口数 | 原文档按协议组织，数据集事实分散且部分过期；按任务组织便于新增数据集 | EXP-035；`20261208-chbmit-primary-cv`、`20261208-bci2a-formal-loso`、`20261208-bci2b-formal-loso`、`20261208-hmc-formal-b1`、`20261208-cucovid-formal-b1`、`20261208-nmt-formal-b1` |

## 8. 状态与结果入口

- 数据集现状、目录布局与记录文件：本文件 §1；机器可读版本为 `dataset/catalog.csv`。
- 跨数据集结果： [06_Results_Matrix.md](06_Results_Matrix.md)。
- 研究问题、假设与进度： [00_Research_Overview.md](00_Research_Overview.md)。
- Run 记录： `docs/03_Methods_Experiments/` 与 `runs/`。
- 冻结历史协议： [archive/](archive)。
