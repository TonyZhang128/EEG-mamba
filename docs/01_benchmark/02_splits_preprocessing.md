# 数据划分与预处理

先冻结独立单元与集合，再切窗和拟合。一个单元在同一折内只属于一个集合。标准化、缺失值填补和切线空间参考等跨样本统计每折仅用训练集拟合，验证和测试复用训练参数。保存实际成员、种子和划分哈希。无验证集的固定配置按预先登记参数执行。

## 0. 评价协议与拟合范围

**协议命名。** 按泛化目标命名，而不是按数据量：`cross_subject` 表示测试单元的整个被试/病人在训练折中不出现；`cross_session` 表示同一被试跨 session 留出；`within_session` 表示同一 session 内按 trial 或窗口划分。窗口和试次只随所属独立单元整体进入某一集合。

**拟合范围。** 跨样本统计（中位数、`StandardScaler`、切线空间参考、ICA、基于标签或分布的阈值）只在训练折拟合；逐样本变换（A0 解码/重采样、A1 FIR、A3 逐窗 z-score、DE/PSD/Hjorth、DEAP 基线校正、LDS）与划分顺序无关。标准化路径的折内契约见 [fold.py](../../src/common/preprocess/fold.py) 的 `FoldTransform`；切线空间继续使用 [riemannian.py](../../src/common/features/riemannian.py) 的 `fit_tangent`/`transform_tangent`，同样只在训练折拟合。训练入口在 `metadata/evaluation_protocol.json` 记录 `fit_scope` 与 `test_used_for_model_selection`。

**协议与出处。** 下表记录当前正式 Run 的协议、单元、重采样和外部依据。测试集参与选模为"否"表示选模只用训练/验证折或预注册固定配置。

| 数据集 | 协议 | 单元 | 重采样 | 测试集参与选模 | 外部依据 |
| --- | --- | --- | --- | --- | --- |
| DEAP 被试内 | within_session | trial | 每被试 60/20/20，seed 42–46 | 否 | [LibEER](https://github.com/XJTU-EEG/LibEER) 的 subject-dependent 0.6/0.2/0.2 |
| DEAP 被试间 | cross_subject | subject | 20/6/6 被试，seed 42–46 | 否 | [LibEER](https://github.com/XJTU-EEG/LibEER) 的 cross-subject；本项目比例近似 60/20/20 |
| CHB-MIT | cross_subject | patient | 分层 5 折 × 5 seed（42–46） | 否 | [Ali et al. 2024](https://doi.org/10.1098/rsos.230601) 比较 subject-wise 5 折、LOO 与随机划分；本项目为 5 折 × 5 seed |
| HMC | cross_subject | subject | 单次分层 holdout 106/22/23，seed 42 | 否 | [PhysioNet 1.1](https://physionet.org/content/hmc-sleep-staging/1.1/) 与 [Alvarez-Estevez & Rijsman 2021](https://doi.org/10.1371/journal.pone.0256111)；数据集未规定 split |
| BCI 2a/2b | cross_subject | subject | LOSO 9 折 | 否 | [MOABB](https://github.com/NeuroTechX/moabb) 的 `CrossSubjectEvaluation`；官方竞赛是 cross-session（不同天训练/测试），本项目正式 Run 只用 T 会话并按被试 LOSO |
| CUCOVID | cross_subject | subject | 单次分层 holdout 118/26/26，seed 42 | 否 | [NEMAR on008082](https://nemar.org/dataset/on008082) 与派生 [Zenodo 划分](https://zenodo.org/records/23531371)：participant-disjoint，seed 42；派生比例为 120/52 |
| NMT | cross_subject | subject | 分层 holdout 1692/363/362，seed 42 | 否 | [NMT 论文](https://www.frontiersin.org/articles/10.3389/fnins.2021.755817/full)：官方划分在 recording 级，recording 与 subject 一一对应；本项目按 subject 重划 |

**报告口径。** 轮转测试（LOSO、k 折）给出交叉验证估计；单次固定留出给出 external validation 估计，两者不混写。跨 seed 报告每次单元均值、跨 seed 均值和标准差；主检验仍按独立单元 bootstrap。`splits.json` 或 `splits/cv.json` 记录成员、seed 和哈希。

**DEAP 固定测试的取舍。** 当前保留 seed 42–46 的重复划分。改成"固定测试 + 变动训练/验证"会改变冻结协议，并使 180 个已归档 Run 与后续结果不可比。若下一版协议需要更干净的 external validation 估计，应单独登记版本、固定一次测试集并重跑对照，而不是在本版内改划分。

## 1. DEAP

**划分。** Subject-dependent 每位被试独立训练一个模型。以任务标签分组并打乱，每类先取向下取整的 20% 测试、20% 验证、60% 训练，余下试次打乱补齐到 24／8／8。Subject-independent 先打乱 32 人，依次取 6 人测试、6 人验证、20 人训练；每人所有可用试次同组，每组训练一个模型。两种协议均用 seed 42–46。跨被试同一 seed 的 valence 与 arousal 共用被试，同一被试可以随不同 seed 进入不同集合。不同表示共用划分。LOSO 是补充方案。划分实现见 [deap_benchmark.py](../../src/tasks/emotion/dataset/deap_benchmark.py)。

**输入和刺激基线。** 官方 MATLAB `s01.mat`–`s32.mat` 每人的 `data` 为 `(40,40,8064)`、`labels` 为 `(40,4)`。官方已经从 512 降至 128 Hz，做过 4–45 Hz 带通、眼电伪迹处理和通道重排。项目取前 32 导 EEG，保留 128 Hz。设 $b_{c,k,p}$ 是通道 $c$ 的刺激前第 $k$ 秒、相位 $p$ 的样本，$s_{c,t}$ 是刺激期样本，$t=0,\ldots,7679$。默认 `libeer` 计算

$$
\bar b_{c,p}=\frac13\sum_{k=0}^2 b_{c,k,p},\qquad
x_{c,t}=s_{c,t}-\bar b_{c,t\bmod 128}.
$$

`dc_mean` 从每个刺激样本扣除该通道 384 点的均值；`none` 直接取 60 s 刺激期。两项作为单独登记的对照。默认窗长与步长各 128 点，共 60 窗；保留最后一个完整窗。部分 LibEER EEGNet Arousal 示例使用 512 点／128 点，当前协议使用统一 1 s 网格。EEGMamba 独用 60 s 整试次窗，标准化后在模型内部从 128 Hz 线性插值到 200 Hz。

**特征。** 五频带 δ [0.5,4]、θ [4,8]、α [8,14]、β [14,30]、γ [30,50] Hz。官版带通会衰减 δ 和 45 Hz 以上成分。DE 先按 trial、通道、频带用 3 阶 Butterworth SOS 双向滤波，再取各窗样本方差 $v$（`ddof=1`）。PSD 用 SciPy Welch/Hamming，`nperseg` 等于窗口点数，1 s 网格的频率分辨率为 1 Hz。对频带 $b$，令 $F_b$ 为含两端点的实际频率 bin，分别计算

$$
\operatorname{DE}=\tfrac12\log_2(2\pi e\max(v,10^{-30})),\qquad
\operatorname{PSD}_{b}=\frac{1}{|F_b|}\sum_{f\in F_b}10\log_{10}\max(P(f),10^{-30}).
$$

DE-LDS 和 PSD-LDS 逐 trial、通道、频带更新。现有实现设 $K_0=0.01/1.01$、$P_0=(1-K_0)0.01$、$\hat z_0=\bar z+K_0(z_0-0.01)$，其中 $\bar z$ 是整个 trial 的特征均值。对后续窗口，

$$
P_j^- = P_{j-1}+0.0001,\quad K_j=\frac{P_j^-}{P_j^-+1},\quad
\hat z_j=\hat z_{j-1}+K_j(z_j-\hat z_{j-1}),\quad P_j=(1-K_j)P_j^-.
$$

全试次均值初始化适用于离线评估。滤波与 LDS 都限制在 trial 内。Raw EEG 逐通道沿训练窗口和时间维拟合 $\mu,\sigma$；手工特征逐通道、频带沿训练窗口维拟合。两者使用 $(x-\mu)/\max(\sigma,10^{-6})$，总体方差计算 $\sigma$。实现见 [deap_features.py](../../src/tasks/emotion/dataset/deap_features.py)。

**产物。** `data/deapdata/` 解析到 `/Users/zinnia/research/dataset/DEAP/raw/`。配置中的 `data/processed/deap/` 与 `data/deap/deap/` 解析到 `/Users/zinnia/research/dataset/DEAP/deap/`，包含 `X_eeg.npy`（`float32[32,40,32,8064]`）、连续标签 `y.npy`（`[32,40,4]`）、`meta.json`、`source_sha256.json` 和另行物化的 `fat/features.npy`。直接取前述缓存，默认基线校正、切窗和训练折标准化由训练入口执行。历史缓存 `meta.json` 的二分类文案与现行 `classify` 边界不同，实际由连续标签和有效配置生成二值标签。Run 根目录记录 `splits.json`，含零基 trial index、被试与标签；汇总记录其 SHA-256。本机归档的 180 个正式 Run 可从[实验结果索引](../03_Methods_Experiments/emotion/EXP-001_v2_results/README.md)追溯。 [缓存构建入口](../../tools/emotion/prepare_deap.py) · [训练入口](../../src/tasks/emotion/training/deap_run.py)

## 2. 多数据集波形与产物

**多阶段处理。** CHB-MIT、HMC、BCI 2a/2b、CUCOVID 和 NMT 使用同一候选窗口 ID 比较四档。A0 解码、选择通道与区间、抗混叠重采样到 128 Hz、切窗；A1 在重采样后对连续片段做 0.5–45 Hz 零相位 FIR 带通，再做配置指定的零相位 FIR 陷波；A2 在 A1 上增加质量掩码；A3 对 A2 波形逐窗逐通道 z-score。A2 与 A3 使用同一有效掩码，报告各档、各类别的有效率和质量标记率。实现采用 MNE `reflect_limited` 边界填充。 [arms.py](../../src/common/preprocess/arms.py) · [pipeline.py](../../src/common/preprocess/pipeline.py)

设输入采样率为 $f_s$、目标为 $128$，$g=\gcd(f_s,128)$，多相重采样比为 $(u,d)=(128/g,f_s/g)$。上采样、低通和抽取的等价表达为 $x_r[m]=\sum_n x[n]h_r[md-nu]$。FIR 带通和陷波分别与其脉冲响应卷积，$y=x_r*h_{\text{band}}*h_{\text{notch}}$，实现按 MNE 零相位对齐。

A0 Store 保存逐片段逐通道 int16 编码。$s=(x_{\max}-x_{\min})/65535$，常量通道取 $s=1$；$o=x_{\min}+32768s$，$q=\operatorname{clip}(\operatorname{round}((x-o)/s),-32768,32767)$，读回 $x\approx qs+o$。`eeg.zarr` 同时保存从原始采样率投影到目标网格的逐采样 `clipped` 掩码；降采样按采样区间取逻辑最大值。滑窗长度 $L$、步长 $S$、片段长度 $N$ 均以采样点计，候选窗为 $[iS,iS+L)$，$0\le i\le\lfloor(N-L)/S\rfloor$；$N<L$ 时没有完整窗。睡眠标注和运动 cue 单独指定起点。 [store.py](../../src/common/preprocess/store.py) · [windows.py](../../src/common/preprocess/windows.py)

**质量掩码和标准化。** 通道硬标记为存在 NaN/Inf、平直（$\sigma_{c,w}<1\,\mu\mathrm V$，窗内总体标准差）或存在可核验的 ADC 削顶。对 EDF，若校准斜率、偏移、单位系数为 $a,b,u$，数字轨为 $d_+,d_-=-d_+-1$，则物理轨为 $(a d_\pm+b)u$；样本落在轨附近或超轨即标记，容差为 $0.25au$。没有可核验数字轨时，使用该数据集的专用规则。除 CHB-MIT 通道级策略外，任一通道硬标记即使该窗失效。 [edf_clipping.py](../../src/common/preprocess/edf_clipping.py)

质量标记使用同一记录的 A1 波形：$p=Q_{0.9999}(|y|)$ 来自该记录所有通道和采样点，窗中任一点 $|y|>p$ 即记 `high_amplitude`。对每通道 $m_c=\operatorname{median}_t y_{c,t}$、$d_c=\operatorname{median}_t|y_{c,t}-m_c|$，若有通道的窗内超过 1% 采样点满足 $|y_{c,t}-m_c|>8d_c$，记 `amp_mad`。两种幅度标记均不触发硬剔除。CHB 关闭 `amp_mad`，实际掩码仍计算 `high_amplitude` 供审计。A3 计算 $\mu_{cw}=L^{-1}\sum_t y_{cwt}$、$\sigma_{cw}^2=L^{-1}\sum_t(y_{cwt}-\mu_{cw})^2$，输出 $(y_{cwt}-\mu_{cw})/\max(\sigma_{cw},10^{-6})$，每窗独立。 [masks.py](../../src/common/preprocess/masks.py)

**划分和落盘。** HMC、CUCOVID、NMT 的 holdout 按独立单元分层。测试配额按各层比例用最大余数法分配，验证配额按剩余各层分配，并给训练留出各层样本；每层依 seed 打乱后依次取测试、验证、训练。预处理划分写入下表目录的 `splits/fold-0.json` 与同名 `.sha256`；CHB 正式 CV 和 BCI 正式 LOSO 的划分另见各节。 [splits.py](../../src/common/preprocess/splits.py)

| 数据集 | A0 波形目录 | 全量预处理产物目录 |
| --- | --- | --- |
| CHB-MIT | `data/chbmit/store/chbmit-primary-v1/` | `data/chbmit/preprocessed/20261208-chbmit-primary-full-preprocess/` |
| HMC | `data/hmc/store/hmc-full-v1/` | `data/hmc/preprocessed/20261208-hmc-full-preprocess/` |
| BCI 2a | `data/bci2a/store/bci2a-full-v1/` | `data/bci2a/preprocessed/20261208-bci2a-full-preprocess/` |
| BCI 2b | `data/bci2b/store/bci2b-full-v1/` | `data/bci2b/preprocessed/20261208-bci2b-full-preprocess/` |
| CUCOVID | `data/cucovid/store/cucovid-full-v1/` | `data/cucovid/preprocessed/20261208-cucovid-full-preprocess/` |
| NMT | `data/nmt/store/nmt-full-v1/` | `data/nmt/preprocessed/20261208-nmt-full-preprocess/` |

A0 目录内有 `eeg.zarr` 和 `store_manifest.json`。全量产物有 `index.parquet`（候选窗索引）、`masks/{A0,A1,A2,A3}.parquet`、`features/{B1,B1a}_<arm>.parquet`、`metadata/inventory.json` 与 `effective_config.json`；BCI 另有 `features/B3_<arm>.parquet`。A1–A3 波形在提取时计算，落盘产物是掩码和特征。索引和掩码按 `window_id` 对齐。正式特征读取、特征公式和训练折处理见[基线](04_baselines.md#2-多数据集经典基线)。配置中默认的试点 Store 或 holdout 要与正式 Run 区分。 [全量预处理入口](../../scripts/cross_task/multidataset_full_preprocess.py) · [产物校验入口](../../scripts/cross_task/check_multidataset_artifacts.py)

## 3. CHB-MIT

- **划分。** 覆盖库存有 23 名候选 patient，`chb01` 与 `chb21` 已合并。预处理侧车的 16／3／4 是候选库存 holdout，正式产物排除 chb09，因此窗口来自 22 人。正式 CV 按发作负担层在 patient 上做五折五次，seed 42–46；每折训练／测试为 18／4 或 17／5。正式固定配置无独立验证折；敏感性选参只能用训练和验证。正式 25 份成员记录在 `data/chbmit/preprocessed/20261208-chbmit-primary-cv/splits/cv.json`。训练保留全部发作窗并抽取非发作窗补至 100,000，测试使用全量合格窗。
- **预处理。** 256 → 128 Hz，固定 18 导共同双极，4 s 窗、2 s 步长，60 Hz 陷波。设窗 $W$、发作区间 $E_j$，若 $\max_j|W\cap E_j|\ge0.5|W|$，标发作。无重叠且距最近发作至少 60 s，或该记录无发作，标非发作；其余剔除。A2/A3 在 $\sum_{c=1}^{18}\mathbf1\{c\text{ 无硬标记}\}\ge9$ 时保留该窗；屏蔽通道的特征记缺失，训练折中位数填补后再做 `StandardScaler`。
- **证据。** 队列、纳入和 chb09 探索性窗位于 `data/chbmit/preprocessed/20261208-chbmit-cohort-v12/metadata/`（`chbmit_cohort.json`、`primary_patients.txt`、`chb09_exploratory_windows.parquet`）。全量索引有 1,613,363 个主队列候选窗，A3 有效 1,608,674。 [配置](../../configs/seizure/chbmit.yaml) · [正式 CV 入口](../../scripts/seizure/chbmit_cv_train.py)

## 4. HMC

- **划分。** 151 人按主导睡眠分期近似分层，seed 42，106／22／23 人，所有 epoch 随被试归组。用全量窗，A3 掩码给出实际各类覆盖。
- **预处理。** 取 F4-M1、C4-M1、O2-M1、C3-M2 四导，256 → 128 Hz。按 `_sleepscoring.edf` 的 W、N1、N2、N3、R 注释切 30 s／30 s epoch；`_sleepscoring.txt` 作核对，移除 Lights off/on、Annotation 等非分期事件。50 Hz 陷波，A2/A3 应用整窗硬剔除并保留幅度质量标记。SN032 在主分析保留被试并使用相同掩码。137,243 候选 epoch，129,287 在 A3 有效。 [配置](../../configs/sleep/hmc.yaml)

## 5. BCI 2a

- **划分。** 正式 LOSO 共九折，按索引中排序的 subject 逐一留出，8 人训练／1 人测试，无独立验证折，训练窗全量。全量目录的 `fold-0.json` 是 seed 42 的 6／1／2 预处理核验划分。正式划分由入口从索引重建，Run 的 `metrics.json` 记录各测试被试。
- **预处理。** 每人使用 `T` 会话，22 EEG，250 → 128 Hz。以 `.mat` 的 `trial`（从 1 起计）为锚，原采样率下的 cue 秒数为 $(\mathrm{trial}-1)/250$，取相对 cue 的 [2,6) s，4 s 窗／4 s 步长，每试次一窗。标签为左手、右手、双脚、舌头。50 Hz 陷波，完整 A2 准则和质量标记同本页第 2 节；实测 2,592 窗，硬剔除 0。MOABB 1.4.3 BNCI2014_001 核对试点事件对齐最大差为 0。 [配置](../../configs/motor_imagery/bci2a.yaml)

## 6. BCI 2b

- **划分。** 正式 LOSO 共九折，按索引中排序的 subject 逐一留出，8 人训练／1 人测试，无独立验证折，训练窗全量。全量目录的 `fold-0.json` 是 seed 42 的 6／1／2 预处理核验划分。正式划分由入口从索引重建，Run 的 `metrics.json` 记录各测试被试。
- **预处理。** 读取配置选定的 `T` 会话数据，使用 C3、Cz、C4，250 → 128 Hz。以 `.mat` 的 `trial`（从 1 起计）为锚，原采样率下的 cue 秒数为 $(\mathrm{trial}-1)/250$，取相对 cue 的 [3,7.5) s，4.5 s 窗／4.5 s 步长，每试次一窗。标签为左手、右手。50 Hz 陷波，完整 A2 准则和质量标记同本页第 2 节；实测 3,680 窗，硬剔除 0。MOABB 1.4.3 BNCI2014_004 核对试点事件对齐最大差为 0。 [配置](../../configs/motor_imagery/bci2b.yaml)

## 7. CUCOVID

- **划分。** seed 42，按 COVID/control 分层，118／26／26 人。各集合 COVID:control 为 61:57／13:13／13:13。同一被试整段记录同组，训练窗全量。
- **预处理。** 按事件确定可核验的无光刺激闭眼区间。闭眼段为 `ojos cerrados` 至下一 `ojos abiertos`，合并连续同类事件，遇 `discontinuity` 切开，末尾仍闭眼则到 EDF 结束。从闭眼段扣除光刺激开始到恢复结束的区间。闪光事件间隔超过 30 s 分新块，起点取首个闪光与邻近 `fotoestimulacion` 的较早者；`recuperacion` 为恢复开始，终点取下一次睁眼或记录结束。受影响且边界无法核验的段整段排除；无邻近标记或恢复的孤立闪光仅记 `isolated_photic`。主分析 `LLAMANDO` 只记质量。 [区间处理实现](../../src/tasks/clinical_binary/loaders/cucovid.py)
- **波形。** 21 导，200 → 128 Hz，每个可用闭眼片段独立切 4 s／2 s，60 Hz 陷波，应用整窗硬剔除及两个幅度质量标记。全量 36,270 个窗，A3 全部保留。 [配置](../../configs/clinical_binary/cucovid.yaml)

## 8. NMT

- **划分。** seed 42 按 normal/abnormal 分层，1692／363／362 人，各集合 normal:abnormal 为 1401:291／301:62／300:62。被试和 recording 一一对应，源 `loc=train/eval` 仅用于 provenance。冻结规则要求按 recording 分层抽取训练窗且上限为 100,000；正式入口在训练被试内按各记录的有效窗口数分配比例配额（四舍五入、每记录至少取 1 窗且不超过可用数），合并后超出全局上限时再无放回抽至上限，各臂复用同一组窗口。
- **标签与预处理。** `Labels.csv` 的 `recordname` 与 BIDS sidecar 的 `OriginalFilename` 唯一匹配。19 导，200 → 128 Hz，4 s／2 s，50 Hz 陷波。原 EDF 头标 `uV`，但满量程约 ±3 mV，加载器输出为 $x_{\mu V}=x_{\mathrm{MNE,V}}\cdot10^6\cdot1000$，额外因子由 `unit_scale` 记录。源 EDF physical min/max 等于各通道本身范围，关闭 `use_edf_rails`；A2/A3 只按 NaN/Inf 或平直硬剔除，并保留幅度质量标记。标度须在正式报告披露并在敏感性分析复核。 [配置](../../configs/clinical_binary/nmt.yaml) · [加载实现](../../src/tasks/clinical_binary/loaders/nmt.py) · [标签审计](../03_Methods_Experiments/clinical_binary/EXP-042_evidence/nmt_g1_audit.json)
- **核验差异。** 旧 per-dataset 记录称有一条 3.685 s train normal 记录不可切窗。当前正式 `nmt-full-v1` manifest 的最短片段为 512 点（4 s），全量索引和 A3 掩码均覆盖 2417 人，其中 train normal 1401 人都有有效窗。候选和 A3 有效窗均为 877,202，按集合为 614,779／128,268／134,155。现有正式证据以 Store、索引和掩码为准。TODO（原始卷未挂载）：核实旧短记录对应的 EDF 或数据版本。
