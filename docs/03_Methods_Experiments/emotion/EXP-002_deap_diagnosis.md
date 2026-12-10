# EXP-002 · DEAP 接近随机的原因与同协议基线

2026-12-01，本机 CPU。关联 [M-003](M-003_trial_supervised_linear/Method.md)、RQ-001、EXP-001 和 DEAP 基准协议 v2.0（BP-001）。正式阶梯共用归档划分、输入数据指纹、刺激期和训练集归一化规则。本文的协议变体仅用于诊断。[完整阶梯、区间与检验](EXP-002_evidence/baselines.md) · [文献与外部 benchmark](../../02_Related_Work.md#8-exp-002-原文与代码核对) · [DEAP 基准协议](../../01_benchmark/03_1_emotion.md)

## 三个问题的回答

1. **已排查的管线错误没有解释低分。** 原始 MATLAB 波形、评分、划分、逐窗至逐试次聚合和历史指标均通过核对。固定 commit 的官方 SVM 在两项任务、两种划分下均复现论文的 Accuracy 和 F1 均值。历史 LSTM 有足够容量拟合训练集，跨被试 ACRNN 对 High 有明显偏置，8 个验证 trial 的分数也有很大抽样波动。各因素的证据不同，现有对照不能给它们分配统一的因果百分比。
2. **推荐 DE + LogisticRegression 作为被试内可复现参照。** 五种子 Valence 为 0.5546，Arousal 为 0.5114。对 LSTM 的配对增益分别为 0.0678 和 0.0607，两项经 16 个比较 Holm 校正后仍显著。Valence 相对历史最佳 DGCNN + DE-LDS 的增益为 0.0108，95% CI [−0.0110, 0.0320]。跨被试两项均有历史模型胜过这条 LR。全协议、全任务显著刷新已有最好成绩这一验收项仍未达到。
3. **能量化的是已达到的范围。** LibEER 论文 V、VI 表中所列模型的最高 F1，被试内 V/A 分别为 53.41% / 55.34%，跨被试为 57.72% / 50.95%。其计算单位与 DEAP 基准协议不同。TSception 原文中整试次隔离、10 折的结果约为六成，训练数据较多且评价方式不同。ACRNN 的 93% 有同一 trial 的窗口跨折的直接原文证据。以上结果都不能估计 DEAP 的性能上限，也不能用来判定所有 90% 论文。[LibEER Tables V–VI](https://arxiv.org/html/2410.09767v3#S5.T5) · [TSception Table III](https://arxiv.org/pdf/2104.02935) · [ACRNN §4.2、Table 5](https://renchengsong.github.io/papers/EEG_self_att.pdf)

## 源数据与历史结果审计

逐一读取 s01–s32 的 MATLAB 文件，重算 SHA-256，检查每个文件的 40 × 40 × 8064 波形与 40 × 4 评分。所有 EEG 样本取前 32 导、转换至缓存的 float32 后逐点相等，四列评分逐行相等。8064 点对应 63 秒，其中 384 点用于刺激前基线，余下 7680 点分成 60 个 1 秒窗。以原始评分重算，Valence Low/High 为 572/708，其中 16 个等于 5；Arousal 为 543/737，其中 17 个等于 5。归档缓存 meta.json 带有 v1 的 “≥5 为 High” 注记，实际 v2 预测与 ≤5 为 Low 全部一致。缓存保存连续评分，审计沿用原指纹。[源文件清单与计数](../../../runs/exp-002/20261201-161903_audit_68c647e4/mat_audit.json)

180 个历史正式 Run 共有 20 个独立的 protocol × task × seed 对照组。逐组验证分区互斥、类别、被试与 trial 数、输入及划分 SHA-256；逐 Run 验证测试主键覆盖、窗口 0–59 的完整性、概率均值、阈值和池化及逐被试指标。重算 2,678,400 条窗口、44,640 条试次记录，记录数含不同模型与种子的重复。未发现标签、试次索引、预测或汇总指标错配。[180 个 Run 的独立复算](../../../runs/exp-002/20261201-161903_audit_68c647e4/audit.csv)

本机只有 MATLAB 发布版。DEAP 官方说明明确预处理文件按视频 Experiment_id 排列，participant_ratings 的 Trial 列是观看顺序。若取得该表，应按 Participant_id 与 Experiment_id 接回源文件行。本次验证到了 MATLAB 行键，缺少原生 Python .dat、独立评分表与播放日志，无法复核同一上游发布物内部的视频身份。两个任务均保留等于 5 的样本。[官方说明，Participant ratings / Preprocessed data](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/readme.html)

## LibEER 自身数字与差距定位

固定 dddff9776dbdae21195fe320dff0a5ba61628a18，论文 seed 2024。本机以 MATLAB 原始精度重做官方 loader 的三秒相位扣除，执行上游 preset、preprocess、标签逻辑（被试内）、split 和 SVM 分类器。跨被试直接按已核对的 >5 标签构造训练向量。沿用默认 0.3–50 Hz 额外带通、DE-LDS 和不加训练 z-score 的 RBF SVC。为免导入与任务无关的图模型，只加载上游 SVM.py，重放 svm_train.py 的拟合、预测和 RNG 顺序。这里复现的是组件与论文均值；原始 Python 序列化输入和未改动的整套 CLI 环境仍属 TODO。预置均值绝对容差 0.01，四组 F1 的绝对差均小于 0.00005，Accuracy 的绝对差均小于 0.00008。[官方划分与源码快照](../../../runs/exp-002/20261201-160530_libeer_90729a64) · [跨被试 Run](../../../runs/exp-002/20261201-160752_libeer-cross_683c0d11) · [官方 SVM 入口](https://github.com/XJTU-EEG/LibEER/blob/dddff9776dbdae21195fe320dff0a5ba61628a18/LibEER/svm_train.py)

| 划分与任务 | 论文 Acc / F1 | 本机同口径 Acc / F1 | 用同一批预测改算 DEAP 基准协议风格逐被试试次 F1 |
| --- | --- | --- | ---: |
| 被试内 Valence | .5417 / .4973 | .541732 / .497317 | .49815 |
| 被试内 Arousal | .6349 / .5331 | .634831 / .533103 | .52932 |
| 跨被试 Valence | .4958 / .4849 | .495833 / .484878 | .37155 |
| 跨被试 Arousal | .5148 / .5095 | .514722 / .509485 | .38200 |

官方 SVM 给出窗口硬判决，表末列按窗口票数聚合，平票取 High。被试内作者报告的离散度与按 32 人用总体标准差计算基本一致（本机 F1 的 V/A 为 .18916/.14388）。跨被试入口对一个 cohort 返回一个池化值，当前源码和单个 seed 的产物未给出论文括号内标准差的计算来源。该部分未复现。DEAP 基准协议的五种子标准差衡量另一种变动。[论文 III-E、Tables V/VI](https://arxiv.org/html/2410.09767v3#S3.SS5)

**保持算法固定逐层替换。** 被试内用 seed 42、s01–s04、Valence。DE-LDS + LR 以 trial 均值训练，窗口概率取均值后判别。依次替换数据精度、划分、特征，最后才改为官方 SVM 的整个拟合与投票规则。

| 固定顺序 | 逐被试窗口 F1 | 逐被试试次 F1 |
| --- | ---: | ---: |
| 项目数据、归档 split、项目 DE-LDS、LR | .67083 | .67083 |
| 换回 MATLAB 原始精度 | .67083 | .67083 |
| 换固定 commit 的 split 和种子重置顺序 | .70056 | .70893 |
| 换官方额外带通和 DE-LDS | .69990 | .70893 |
| 换官方 RBF-SVM、逐窗拟合、硬投票 | .69501 | .68036 |

同 seed 时跨实现的 8 个测试 trial，s01–s04 各重合 8、4、2、2 个。LibEER 在每个训练单元重置全局 RNG，DEAP 基准协议的划分生成器连续推进；比例一致不足以保证逐 trial 一致。四名被试中，每人首个 trial 关闭额外带通后，官方与项目 DE-LDS 最大绝对差小于 5e−7；同样输入下，默认 PSD 的平均绝对差为 0.133–0.163 dB。官方 PSD 默认带边为 [1,4]、[4,8]、[8,14]、[14,31]、[31,50]，DEAP 基准协议使用协议中的频带。四人阶梯是定位工具，分数不得外推到 32 人。[逐层结果](../../../runs/exp-002/20261201-160530_libeer_90729a64/results.csv) · [逐元素误差与 split 重合](../../../runs/exp-002/20261201-160530_libeer_90729a64/numeric_parity.json)

**跨被试的完整 cohort 对照。** 从 DEAP 基准协议的 seed 42 的 DE-LDS + LR 起步，换到官方 seed 2024 的 cohort，之后固定该 cohort。每行只替换所列部分。下表为试次级逐被试 F1，最后一行单独显示最终模型的窗口池化指标。逐窗拟合在 C 固定时也会改变正则项相对于样本损失的权重。

| 替换步骤 | Valence | Arousal |
| --- | ---: | ---: |
| DEAP 基准协议 split、特征、训练标准化、trial 均值拟合 LR | .39618 | .36349 |
| 换官方划分和 seed | .32366 | .33772 |
| 换官方特征 | .33540 | .33772 |
| LR 改逐窗拟合 | .36958 | .39237 |
| 去除 z-score，与官方 SVM 入口对齐 | .35861 | .39273 |
| 换官方 RBF-SVM | .37155 | .38200 |
| 同一个 SVM 改以官方池化窗口 F1 计分 | .48488 | .50948 |

Valence 的 cohort 替换改变 −.0725，特征替换改变 +.0117。Arousal 的 cohort 替换改变 −.0258，换官方特征时试次决策不变。两项任务中，最终改用官方汇总方式分别改变 +.1133、+.1275。各步给出沿此替换顺序的实测差值，包括测试人群不同产生的波动；反向顺序或多因素交互尚未估计。[各步模型、split、预测与结果](../../../runs/exp-002/20261201-161652_cross-parity_03e9b8c5/results.csv)

**固定全部五种子的 DEAP 基准协议 split、DE-LDS 和标准化器，只换分类器及其训练规则。** RBF-SVM 相对 DGCNN 的被试内 V/A 差值为 +.0078 / −.0053，跨被试为 −.0420 / −.0112。官方 SVM 换回 DEAP 基准协议的结果没有揭示一个被项目模型普遍漏掉的大幅增益。窗口概率、内外层训练统计与按被试汇总必须同时对齐，才能解释剩余差距。[完整同条件比较](EXP-002_evidence/baselines.md)

## 过拟合、塌缩与校准

- **LSTM。** 被试内 Valence 的 160 个被试 × seed 单元，第 1 到 30 轮的平均 train loss 从 .627 降至 .011，validation loss 从 .786 升至 3.126。106/160 个单元有多个 epoch 并列最佳验证 F1，选择 epoch 中位数为 7。对 seed 42 的 s01–s04 取各自已选 checkpoint，重采样 8 个验证 trial，F1 标准差 .161–.181；s01 的 95% 区间为 [.111, .795]。这是固定 checkpoint 的分数波动。历史档案缺少每轮验证概率，换一组 8 个 trial 后究竟会选哪一轮尚无法重建。[逐单元选模](../../../runs/exp-002/20261201-160924_checkpoints_1f6541c6/checkpoint_selection.csv) · [验证集重放](../../../runs/exp-002/20261201-160924_checkpoints_1f6541c6/replay.csv)
- **ACRNN。** 跨被试 Arousal，真实 High 占 57.2%，判 High 占 90.2%，Low 召回 47/514 = 9.1%。平均 p(High) 为 .662，五种子平均 Brier 为 .269。149 条 p(High) > .8 的记录平均预测 .839，真实 High 比例仅 .517。同一模型的五种子平均池化窗口 F1 为 .4477，池化试次 F1 为 .4168。类别决策偏置与过度自信均可直接观测，其生理或优化根因仍待验证。[历史预测复算](../../../runs/exp-002/20261201-161903_audit_68c647e4/audit.csv)
- **独立前向。** Braindecode EEGNet 直接加载 checkpoint，与逐层 PyTorch functional 前向在抽查样本上 logits 最大差为 0。EEGNet、LSTM 合计 6,720 个测试窗口对比历史 CUDA 预测，窗口和试次的类别全部相同；14 个抽查单元有 8 个超出预设概率绝对误差 .0002，最大差 .00316。因此跨设备概率的严格容差未通过，计算后端贡献尚未隔离。TSception 作者网络接入历史权重与作者通道顺序后，s01 的 480 个窗口决策也全部一致，概率最大差 .00141。均为推理验证；此次没有重新训练深度模型。[CPU 重放](../../../runs/exp-002/20261201-160924_checkpoints_1f6541c6) · [作者实现重放](../../../runs/exp-002/20261201-161549_external-controls_53249d73/tsception.json)
- **训练正、负对照。** s01 各取两个 High、两个 Low 训练 trial，两项任务的 DE + LR 均可在训练集达到试次 F1 1.0。训练标签在每人内部以 trial 为单位打乱后，被试内 Valence 的五种子 F1 降至约 .480。另用相同四人的 DE-LDS、1-NN 和打乱后的 trial 标签，五折中若每个 trial 的窗口进入两边，窗口 Accuracy 和试次 F1 都为 1.000；整 trial 隔离时分别为 .5539 和 .5034。LDS 使用同一 trial 的均值，混窗时会暴露 trial 身份。本阳性对照用于验证泄漏机制，未计入正式阶梯。[泄漏对照逐 fold](../../../runs/exp-002/20261201-161549_external-controls_53249d73/leakage.csv)

## 小规模选择实验

预先固定 DE + LR、C=.1、seed 42，在 s01–s04 的归档验证 trial 上评估，逐人等权。阈值实验两臂均在排除评分 5 的同一批验证 trial 上计分；其余被试内变体共用原始八个验证 trial。63 秒变体将经过相同相位校正的基线窗也作为输入。4 秒窗保留每秒一个起点。所有实测 GPU 成本均为 **0 GPU 小时**。每项 CPU 拟合与评分秒数、共同特征提取秒数均在 Run 内。[逐人结果、样本数与秒数](../../../runs/exp-002/20261201-160714_prototype_41b1a872/prototype.csv) · [共享特征提取成本](../../../runs/exp-002/20261201-160714_prototype_41b1a872/feature_cost.json)

| 选择 | 被试内验证 Macro-F1，Valence / Arousal | 当前建议与边界 |
| --- | --- | --- |
| =5 保留 / 删除 | 共同验证样本上 .6881 / .3528 → .7286 / .3528 | 主表继续保留。全数据仅 16 / 17 个等于 5，四人观察不足以支持改阈值 |
| 60 s / 63 s | .7048 / .3528 → .7048 / .4256 | 主表使用 60 s 刺激段。63 s 同时引入刺激前信息，微型样本仅 Arousal 上升 |
| 1 s / 4 s，步长均为 1 s | .7048 / .3528 → .7048 / .3875 | 主表维持 1 s。4 s 用作独立敏感性分析 |
| 被试训练窗 z-score / 全部 32 人的训练窗 z-score | .7048 / .3528 → .4083 / .4861 | 被试内继续只用本人的训练数据。全局变体共享其他人的训练统计，两任务方向相反。跨被试新人的全程均值涉及目标域访问，当前归档协议只使用源被试训练统计 |
| 20 人训练 / 留一目标人、25 人训练、另留 6 人 | 同两位目标人 V .2821 → .4212，A .3649 → .4088 | 两人来自原 validation，原 6 个测试被试始终保留。这里同时增加了训练人数。LOSO 的两个目标折支持另设完整分析；DEAP 基准协议仍使用固定三路划分 |
| 改进参照模型 | 训练端 3 折选择的 DE + LR 在五种子被试内两任务均优于 LSTM | 被试内保留可解释的 LR 及 DGCNN + DE-LDS 对照，跨被试保留 CDCN + DE-LDS / DGCNN + PSD-LDS 参照。研究主线由用户决定 |

## 复现与验收

运行环境为仓库的 uv 锁定依赖。以下命令从项目根目录执行。每个计算入口建立新 Run，保存源码 tar、Git commit/dirty 状态、数据四项指纹、配置、环境、日志、结果与逐文件 SHA-256。训练入口另含模型、训练分区、窗口及试次预测。统计与审计 Run 通过源 Run、输入哈希和键引用既有预测。本次所有计算在本机完成。远端 EXP-001 历史产物沿用原本地归档。

```bash
uv run --locked python -m tools.emotion.audit_deap_v2
uv run --locked python -m scripts.emotion.deap_classical --pilot
uv run --locked python -m scripts.emotion.deap_classical
uv run --locked python -m scripts.emotion.evaluate_deap_baselines <classical-run>  # 形成基础统计 Run
uv run --locked python -m tools.emotion.deap_libeer_parity <pinned-LibEER-checkout>
uv run --locked python -m tools.emotion.deap_libeer_cross <pinned-LibEER-checkout>
uv run --locked python -m tools.emotion.deap_cross_parity <libeer-cross-run>
uv run --locked python -m tools.emotion.deap_matched_svm <pinned-LibEER-checkout> <statistics-run>
uv run --locked python -m scripts.emotion.evaluate_deap_baselines <classical-run> --svm-runs <matched-svm-run>
uv run --locked python -m tools.emotion.deap_prototypes
uv run --locked python -m tools.emotion.deap_checkpoint_audit
```

外部源码的 commit 与组件入口见下方文献表。TorchEEG 组件需额外可导入 lmdb 1.7.3、xmltodict 0.14.2，本次放在临时目录。外部对照可用 `python -m tools.emotion.deap_external_controls <TorchEEG-checkout> <TSception-checkout>` 和 `python -m tools.emotion.deap_moabb_check <MOABB-checkout>` 重放。MOABB 只载入原版 splitter 模块，与完整工具包的环境要求分别记录。[外部验证](../../02_Related_Work.md#8-exp-002-原文与代码核对)

[Run 索引与校验记录](EXP-002_evidence/runs.md) 列出每次执行（含中断或失败）、使用的归档和两次完整重放。

原生 .dat 与独立评分 CSV 审计、官方深度模型从头重训、跨设备概率严格一致、超越四组历史最强模型以及 DEAP 的性能上限仍为 TODO。研究主线、是否换任务、额外预算、“足够好”的门槛以及对 v2 的最终定性保留给用户。[所有本地 Run，包括失败记录](../../../runs/exp-002)

## 固定预测的评分口径复算

2026-12-02，在既有 DEAP 基准协议 v2.0 的 180 个归档 Run 上交叉比较两项评分选择：逐窗判决或平均概率后逐试次判决，以及先算被试 F1 再等权平均或先池化混淆计数再算 F1。四种口径共享标签、模型、分区和窗口概率。试次的 60 个窗口、试次标签与划分、按 seed 的旧试次指标均复核通过。以被试为重采样簇，跨 seed 复用权重，生成 9,999 次配对 bootstrap。区间以已有拟合和共享刺激为条件。

相对逐被试试次 Macro-F1，仅池化试次计数使 36 个模型 × 任务 × 协议组合增加 3.3–18.7 个百分点。只换评分单元至窗口时变化为 −0.6 至 +5.2 个百分点。同时换两项时，四组内分别反转 6、14、5、11 对配置顺序，每组共 36 对。被试内 Arousal 的首位配置从 DGCNN + DE-LDS 换为 EEGNet。这些是回顾性排名，不代表首位配置之间有统计显著差异。[Run 复算结果与清单](../../../runs/exp-002/20261202-180838_aggregation-audit_72dd1028)

![四组任务与协议在三种评分口径下的模型排序反转数](../../figs/EXP-002/scoring-rank-reversals.png)

每格表示相对被试等权试次 Macro-F1 反转的模型配对数。每组 9 个配置，共 36 对。图中数字来自 [rank_reversals.csv](../../../runs/exp-002/20261202-180838_aggregation-audit_72dd1028/rank_reversals.csv)。

~~~bash
uv run --locked python -m tools.emotion.deap_aggregation_audit
~~~
