# EXP-047：CUCOVID 外部 SOTA 基线

状态：计划，尚未运行。关联 RQ-006 / H-006 / H-007；共享方法、输入契约、阶段门槛与两种口径见 [Benchmark 基线第 3 节](../../01_benchmark/04_baselines.md#3-外部-eegmamba-基线)；任务协议见 [临床 EEG 二分类协议](../../01_benchmark/03_5_clinical_binary.md#1-cucovid)。本记录只保留 CUCOVID。

## 目的与判定标准

- **H-006（任务匹配）**：FEMBA-TUAB 在 CUCOVID 上的 subject macro-F1 高于“完整预处理 + LinearSVC”（B1 A3），按 subject 配对 bootstrap 的 95% CI 下界 > 0。
- **H-007（frozen probe）**：FEMBA、LuMamba、SAMBA、EEGMamba 的冻结编码器 + 线性 probe 在 CUCOVID 上高于 B1 A3，配对 CI 下界 > 0。
- 合并判定按 RQ-006 预注册规则；CUCOVID 的确认性结论仍按 exploratory 解读。

## 协议与配置

- 划分、事件区间、窗口、标签与指标沿用 [临床 EEG 二分类协议](../../01_benchmark/03_5_clinical_binary.md#1-cucovid)：170 名可评价被试、118/26/26 holdout、无光刺激闭眼段内 4 s/2 s 窗；外部方法只改输入适配层。
- FEMBA-TUAB：22 导 × 1280 点 @256 Hz、5 s 默认输入，需重采样、补/裁到 5 s，并写 HDF5 适配器；先 frozen probe，再评估 fine-tune。
- Frozen probe：对 FEMBA、LuMamba、SAMBA、EEGMamba 冻结编码器提取 A3 窗口嵌入，训练线性分类器；每个被试先聚合窗口分数，再在测试被试间计算指标。
- 原生协议与本地协议分开报告；权重与许可证见[工程手册第 11 节](../../05_Engineering_Runbook.md#11-外部基线权重与许可证)。

## 分阶段计划

| 阶段 | 本任务范围 | 进入下一阶段的条件 |
| --- | --- | --- |
| P0 | BioFoundation、SAMBA、EEGMamba 仓库各 1 个 batch 冒烟 | 依赖、CUDA/triton、输入形状与峰值显存记录完整 |
| P1 | FEMBA-TUAB frozen probe 在 1 个验证折跑通 | 训练稳定、泄漏审计通过 |
| P2 | 四个 foundation 模型 × CUCOVID frozen probe | 至少两个模型产出指标 |
| P3 | FEMBA-TUAB fine-tune 或全折正式 Run | 算力授权与 P2 结果 |

## 算力与时间

需在 AutoDL 有卡模式运行。RQ-006 全矩阵估计 40–80 GPU 小时；CUCOVID 只有 170 人、36,270 窗，P2/P3 成本低于 BCI/HMC。任务开始前询问完成后是否关机，默认关机。

## 风险与替代解释

- 测试集标签在协议冻结前已用于 `LLAMANDO` 敏感性，外部方法的确认性结论只能按 exploratory 报告，除非有独立重复。
- 光刺激段分布极不均衡；外部方法的适配层若改变片段选择，会改变组间构成，必须复用同一闭眼段索引。
- FEMBA/LuMamba 的 TUEG 预训练是否覆盖 CUCOVID 需核对。
- 170 人、单次 holdout，外部大模型的容量优势与小样本方差难以分离；需要配对差值与逐被试结果。

## 可追溯信息

- 外部仓库固定 commit：BioFoundation `d4484fe`、SAMBA `096c92f`、EEGMamba `dbc83fa`。
- 权重 SHA-256 与许可证：[工程手册第 11 节](../../05_Engineering_Runbook.md#11-外部基线权重与许可证)。
- 每个 Run 保存 `effective_config.json`、`run.json:provenance`、`metadata/source.tar.gz`、划分哈希与泄漏审计。
- 原生协议与本地协议的差异写入 `porting_notes.md`。

## 结果

尚未运行。

## 分析

待运行后填写：FEMBA-TUAB 原生协议 vs 本地协议差距、foundation probe 排序、适配成本与收益、失败项。

## 结论与后续行动

待运行后填写。若外部方法在本地协议下没有优于 B1 A3，按负结果报告，并区分“方法本身”与“输入适配/小样本”两种解释。
