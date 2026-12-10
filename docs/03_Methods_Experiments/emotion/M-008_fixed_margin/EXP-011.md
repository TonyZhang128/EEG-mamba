# EXP-011 · DREAMER 独立队列验证

状态：DEAP 模型和计划已冻结。DREAMER 数据文件需要授权。关联 [M-008](Method.md)、RQ-004。

## 目的与判定

检验生理表示的双向条件预测能否跨队列复现。主候选在完整 DEAP 上训练后封存。DREAMER 标签完全用于独立测试，不允许更新归一化、参数、方向、尺度权重、阈值或模型排序。Valence 和 Arousal 分别报告。预测、设计与统计检验固定后，单任务预指定 α=.025。报告整表固定边际 log score、逐块合并 e、全局方向 Monte Carlo p 和标签覆盖。e 合并与方向检验预先择一为正式检验，见研究循环计划。阴性且预估功效不足时只报告未建立正向证据。

## 输入与表征

- 官方 DREAMER 基准含 23 人、18 刺激与 14 导 EEG，报告采样率 128 Hz。数据文件、身份键、刺激键、标签排序、有效长度、单位仍需用授权原始文件复核。 [DREAMER 原文](https://doi.org/10.1109/JBHI.2017.2688239) · [原始数据申请](https://zenodo.org/records/546113)
- 两队列使用共同 14 导和最后 60 秒刺激。对波形施加相同 4–45 Hz 滤波，再按 trial 内每通道幅值标准化。取 1 秒窗的 DE，计算四个频带的 trial 均值。该固定输入是跨硬件的离线探针；trial 内尺度归一化会移除绝对振幅。数据集硬件和上游处理差异仍在。运行前须确认 EEG 各通道单位和索引。
- 阈值固定为 DEAP 高类 >5、DREAMER 高类 >3。阈值按各量表中点确定，恰等于中点归低类。任何空支持和仅一类小块都保留并报告。
- DEAP 开发期比较过逐试次和条件目标。独立队列主模型固定为同训练集标准化和 L2 正则下的逐试次 LogisticRegression。Mini-tiling 与冻结 EEGMamba 均为开发对照。此选择于接触 DREAMER 文件前做出。
- 以固定种子打乱真实被试和刺激 ID，各轴均匀分成不超过 8 的组。用所有矩形，不能按边际、预测方向或得分跳过测试块。若记录包含多站点，站点列和作为已预定的效应条件。缺失数据、固定刺激顺序或其他文档化依赖触发统计审阅，冻结主模型保持原状。
- EEG 设备差异会改变信号幅度与谱形。正或负结果的外推仅限指定共享表征与预测器。

## 可追溯信息

配置 [deap_external_locked.yaml](../../../../configs/emotion/deap_external_locked.yaml)。开发 Run 保存共同通道、特征参数、DEAP 数据哈希、标准化参数、模型系数和输入输出布局。独立验证不更新此配置；若发现事实不符，先登记协议偏离，再决定是否有可用确认性设计。

## 开发队列结果

使用全部 1,280 条 DEAP 试次、14 导 × 4 频带，共 56 维。两个任务正类各 708、737。训练只生成模型参数，无外部样本性能结论。

- 配置 SHA-256 为 9e1b8a8b02c375548ccd2b832a62ee040544e144ec2b72ceb1cb97691dbc6cec。
- 冻结 probe SHA-256 为 8edc477dfe6197397e8cda94d4366c84fc5f698f00d6fa24d938ab72b2e25a47。
- [模型、训练参数与完整清单](../../../../runs/exp-011/20261202-192418_external-probe_461df961) · [外部验证执行计划](Research_Loop.md)

- [独立复跑的相同 SHA-256](../../../../runs/exp-011/20261202-192603_external-probe_a6ac1b90)。

## 本地评估入口

冻结 probe 与源数据均为本地读入。先用 [评估脚本](../../../../tools/emotion/evaluate_dreamer_locked.py) 的预检模式只输出矩阵覆盖和可用数，主结果生成前选择 e 合并口径。缺失试次按实际观测掩码推理。已用人工构造的 MATLAB 文件测试了嵌套结构、通道顺序和缺失格子。未读取授权 DREAMER 文件，因此官方数据结构与结果仍需实际复核。

~~~bash
uv run --locked python -m tools.emotion.evaluate_dreamer_locked "$DREAMER_MAT" "$PROBE_RUN" --preflight
uv run --locked python -m tools.emotion.evaluate_dreamer_locked "$DREAMER_MAT" "$PROBE_RUN" --combine mean
~~~

若预先约定的独立性审阅通过，主合并口径可选联合混合，见 [实验计划](Research_Loop.md)。[TorchEEG 公开解析实现](https://torcheeg.readthedocs.io/en/stable/_modules/torcheeg/datasets/module/emotion_recognition/dreamer.html)
