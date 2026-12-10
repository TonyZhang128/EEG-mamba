# 癫痫检测协议

## 1. CHB-MIT 输入与标签

使用 18 导共同双极 EEG，256 → 128 Hz，4 s 窗、2 s 步长。单窗与任一次发作重叠至少 50% 为 seizure（1）；无重叠且距最近发作至少 60 s，或记录无发作，为 non-seizure（0）；排除其余不确定窗。`chb01` 与 `chb21` 属同一个 patient。导联无法映射的 `chb12_27/28/29` 排除，涉及 13 次发作；逐文件原因写入库存。 [数据质量](01_datasets.md#2-队列与数据质量) · [配置](../../configs/seizure/chbmit.yaml)

Primary 包含 chb01–chb08、chb10–chb20、chb22–chb24，共 22 人。chb09 的有效发作窗为 62／139（44.6%），平均有效通道 8.46，全部候选窗保留在 Exploratory 队列，主分析使用 Primary。 [队列与产物](02_splits_preprocessing.md#3-chb-mit)

## 2. 划分与预处理

- Primary 按发作负担分层，在 patient 上做五折五次 grouped CV，seed 42–46，每折通常 17–18 人训练、4–5 人测试。固定配置用独立测试折，无验证折。正式执行前报告各测试 patient 的阳性窗口，正式 CV 用 `splits/cv.json`。训练保留全部有效发作窗并抽取非发作窗补到 100,000；各臂复用同一窗口，测试保留全量合格窗。
- A0 选导联、解码、重采样、切窗。A1 追加 0.5–45 Hz 零相位带通和 60 Hz 陷波。A2 屏蔽被削顶、平直（std <1 µV）或含 NaN/Inf 的通道，至少 9／18 导有效才保留窗。幅度规则用于质量审计，`amp_mad` 关闭，`high_amplitude` 只记录。A3 对有效窗逐窗逐通道 z-score。 [算法、公式与产物](02_splits_preprocessing.md#3-chb-mit)

## 3. 基线、测试和报告

B1 使用 Welch log band power + Hjorth，B1a 仅 Welch log band power。通道屏蔽后的特征置缺失，训练折拟合列中位数和 `StandardScaler`，再拟合 `LinearSVC(C=1.0)`。C ∈ {0.1,1,10} 的敏感性分析限训练／验证数据并单独报告。B2 通过 ICA 纳入门槛后启用。 [基线实现](04_baselines.md#2-多数据集经典基线)

逐测试窗预测，按 patient 求 Macro-F1，再汇总患者无权均值和样本标准差。另报 Balanced Accuracy、AUC、每类 F1；单真实类别的 Balanced Accuracy、AUC 记缺失。事件级次要指标为至少一个阳性窗命中的发作比例和每小时误报数。主比较在相同 A3 有效窗上比较 B1 A3−A0，先汇总每位患者跨重复的分数差，再对患者配对 bootstrap 10,000 次取 95% CI。报告各档／各类有效率和质量标记率。次要步骤按探索性分析报告。

正式 `20261208-chbmit-primary-cv` 的汇总实际采用总体标准差（`ddof=0`），跳过只有一个真实类别的 patient，并输出 Macro-F1、Balanced Accuracy。AUC、每类 F1 和事件级指标属于协议要求的补充输出。 [正式 CV 入口](../../scripts/seizure/chbmit_cv_train.py)

## 4. 覆盖门槛与版本

每个测试 patient 在 A3 下至少有 5 个有效发作窗，且发作窗保留率 ≥50%。不足者在该臂剔除并报告；Primary 22／22 通过。队列核验的最低保留率 64.06%（chb05），最低有效发作窗 49（chb16）；主队列全量的 A3 发作窗保留 5,296／5,515（96.0%），非发作窗保留 99.72%。

采用 BP-002 v1.1 基础规范与 v1.2 Primary 队列修订。更早的整窗削顶规则见冻结历史。 [历史协议](../archive/Protocol_History.md#bp-002-版本历史) · [结果矩阵](../06_Results_Matrix.md)
