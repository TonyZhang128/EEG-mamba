# 2026-12-03 · 继续推进条件解码研究

## 当前目标

本轮沿用 RQ-004，重点核对缺失、观测标签链接、有限支持、统计功效和独立实验可执行性。并行复核同工作区新增的 EEGMamba 正式基线，避免已有对照状态更新后继续沿用旧判断。仍处于研究阶段。

## 本轮证据索引

| 实验 | 问题 | 决策 |
| --- | --- | --- |
| [EXP-012](EXP-012_missing_trial_conditional_information.md) | 掩码与未建模倾斜改变什么 | 用掩码而非零填充定义条件支持。报告可识别维度及 log-range 偏离。 |
| [EXP-013](EXP-013_missing_geometry_calibration.md) | 同试次数下，缺失几何和隐藏倾斜影响多大 | 21 批运行与独立验收已完成。北京时间 01:14:09–06:14:11，单调计时 18,000.414 秒。 |
| [EXP-014](../EXP-014_eegmamba_paired.md) | 正式 DEAP 基准协议 v2.2（BP-001）是否存在配对优势 | 跨被试 Valence 较高的点估计不足以支持优势。被试内两个任务的 F1 劣势保留。 |
| [EXP-015](../EXP-015_eegmamba_probability.md) | 为什么原始 Brier 与 F1 不同向 | 双轴留出校准消除了跨被试 Valence 的大部分 Brier 差距。两类指标分开解释。 |
| [EXP-016](EXP-016_latent_additivity_vs_logit.md) | 潜在可加性是否决定观测可加性 | Gaussian 阈值和翻转误差可诱发非加性 logit。加入链接错设作为真实研究限制。 |
| [EXP-017](EXP-017_three_level_rating_support.md) | 保留三档评分能否恢复支持 | 结构条件信息增加，行为阳性对照可见，已测 EEG 没有明确优势。三档只作模型压力测试。 |
| [EXP-018](EXP-018_fixed_direction_small_effect.md) | 样本能否排除小效应 | DE 置信集合包含 0 且仍覆盖超过 +.25 的效应。避免把未检出写成等效。 |
| [EXP-019](EXP-019_external_power_frozen_scale.md)、[EXP-020](EXP-020_masked_additive_projection.md) | DREAMER 尺寸与分数尺度的条件功效 | 冻结幅度的模拟检出率很低。开发性去量纲后改善，缺失仍减少功效。冻结权重与历史方案留存。 |
| [EXP-021](EXP-021_label_free_blocks_fisher.md) | 不读标签调整分块能否提高信息 | 依据观测子图和固定得分优化，真实外部队列保留预锁分块，优先改进后续收集。 |
| [EXP-022](EXP-022_conditional_covariance_global_test.md) | 用训练块的条件协方差能否提升全局检验 | Fisher 在固定弱方向上损失功效，原对角版本保留。 |
| [EXP-023](EXP-023_global_cross_score_direction.md) | 为什么更完整的协方差可能降低功效 | 无向边的零方差公式近似匹配独立 Monte Carlo。Fisher 在顶谱方向放大零方差。 |
| [EXP-024](EXP-024_equivalence_conditional_power.md) | 何时足以排除小效应 | 独立规划下，等效性往往需要比检出较大效应更多的有效矩形。 |
| [EXP-025](EXP-025_sequential_batch_monitoring.md) | 何时可以逐批看结果 | 在预定条件分布与隔离设计成立时，用 e-process 监测；共享潜在方向会破坏适用条件。 |
| [EXP-026](EXP-026_conditional_diameter_sharp_bound.md) | 缺失支持下 log-range 上界能否更紧 | 归约为最小费用流，直接计算可行布局的加权直径。 |
| [EXP-027](EXP-027_label_dependent_missingness.md) | 什么缺失机制会直接改变参考零分布 | 只依赖输入的缺失和标签依赖缺失须分开；后者需要保留律或偏离敏感性。 |
| [EXP-028](EXP-028_repeated_rating_mechanisms.md) | 重复评分会不会自动提高条件有效性 | 两类生成机制的多数投票方向相反。未来研究保留逐次访视评分。 |
| [EXP-029](EXP-029_portable_electrode_double_holdout.md) | 便携前端在同域双留出是否已有优势 | 暂无正向证据，重训结果与外部冻结模型分开。 |
| [EXP-030](EXP-030_external_cohort_structure_audit.md) | 哪些公开替代研究可考虑 | FACED 核实有自评与视频键；DENS 确认许可及文件布局，还需核对刺激对齐。 |
| [EXP-031](EXP-031_faced_playback_block_plan.md) | 处理 FACED 播放块是否有重要影响 | 按播放分组可消除组常量，足以解释为什么外部研究不能随意混组。 |
| [EXP-032](EXP-032_playback_position_drift_audit.md) | 播放组内漂移是否也能消除 | 分半消去阶跃但不能消除组内线性坡度。下一步先审实际顺序。 |

可用 [本地复跑脚本](../../../../scripts/emotion/deap_masked_loop.sh) 从已核验 Run 一次重建本轮快实验。它不启动五小时模拟或 AutoDL。

## 下一轮独立验证

1. 取得授权的 DREAMER 原始文件。先用只报告形状和可用计数的预检验证元数据。对 trial 缺失机制、刺激顺序、通道、标签尺度及条件独立假设作盲法审阅。
2. 使用 [EXP-011 冻结 DEAP probe](../M-008_fixed_margin/EXP-011_dreamer_external_validation.md) 跑外部评估。原日程和参数留存。先决定当前设计只支持 e 平均，还是可启用事前约定的联合混合。数据许可规则与失败保留要求同仓库。
3. 如果预计方向效应 .25 的功效不足 80%，将小队列用作外部定向检验与效应估计。等效性只有在足够信息的独立研究可考虑。记录原始尺度、观测支持投影尺度与额外确认性队列的角色。
4. 如需在前瞻采集中逐批检查，先预定最大有效块数、阈值与 e-process。未经审阅的交叉训练和潜在簇不启用联合序贯合并。
5. 若要比较真正潜在反应而非单次二值标签，设计独立重复评分或多次访视。冻结单次响应与重复一致性指标，估计评分误差，并检查二档、三档和观测模型之间的假设；不通过修改当前 Benchmark 阈值解决。
6. 如果独立研究未检出，最终按置信集合与设计灵敏度判定。若两项假设中的阳性对照、样本量和条件模型不能接受，继续收集合适数据，暂停稿件。

[官方数据权限](https://zenodo.org/records/546113) · [预检和评估代码](../../../../tools/emotion/evaluate_dreamer_locked.py)

开放副本并非已有数据。FACED 有潜在的更大共享刺激设计。其固定效价格组、记录时长、双采样率、有效标签和授权数据预算是明确的前置审计项。DENS 的公开元数据作为备选。同套冻结 DREAMER 参数不会被改写。 [候选数据结构与许可](EXP-030_external_cohort_structure_audit.md)

## 外部启动条件

| 候选 | 执行条件 | 证据类型 |
| --- | --- | --- |
| DREAMER | 本地授权文件，用已锁定模型与真实缺失图试验 | 检验跨设备、跨队列可运行性及方向，弱效应未必有足够功效 |
| FACED | 获批限定范围的波形读入；先核对事件级自评和视频键、实际播放块位次、时长、通道交集与采样率 | 足够规模时，用单独冻结的跨数据方案评估预测。不能把固定刺激情感类别作为个体标签替代 |
| DENS | 验证行为记录与 EEG onset、共享刺激编号及可用性 | 具备足够交叉后作为外部重复候选 |

FACED 的模拟证明忽略组顺序可能产生显著偏差；即使按组也不能假定组内漂移不存在。外部实测前确定观测设计、先验冻结参数与敏感性阈值。未获取批量数据。

## 本轮验收

94 项 pytest 测试、Ruff 与锁文件检查均通过。11 个快实验阶段复跑的 26 份关键指标和 NumPy 结果一致，40 个相关 Run 中的 432 个文件核对通过。五小时作业的阴性模拟场景由独立验收从全部原始批次补齐。代码、理论、已保存结果和计划均在仓库与本地 Run 中；跨队列 EEG 性能尚未产生。

[五小时结果与时长记录](EXP-013_missing_geometry_calibration.md)
