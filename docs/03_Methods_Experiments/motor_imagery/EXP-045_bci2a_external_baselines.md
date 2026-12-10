# EXP-045：BCI 2a 外部 SOTA 基线

状态：计划，尚未运行。关联 RQ-006 / H-006 / H-007；共享方法、输入契约、阶段门槛与两种口径见 [Benchmark 基线第 3 节](../../01_benchmark/04_baselines.md#3-外部-eegmamba-基线)；任务协议见 [运动想象协议](../../01_benchmark/03_4_motor_imagery.md#1-bci-competition-iv-2a)。本记录只保留 BCI 2a。

## 目的与判定标准

- **H-006（任务匹配）**：EEG-ConvMamba 在 BCI 2a 上的四类 macro-F1 高于“完整预处理 + LinearSVC”（B1 A3），按 subject 配对 bootstrap 的 95% CI 下界 > 0。
- **H-007（frozen probe）**：FEMBA、LuMamba、SAMBA、EEGMamba 的冻结编码器 + 线性 probe 在 BCI 2a 上高于 B1 A3，配对 CI 下界 > 0。
- 合并判定按 RQ-006 预注册规则；单任务不单独改判。

## 协议与配置

- 划分、窗口、标签与指标沿用 [运动想象协议](../../01_benchmark/03_4_motor_imagery.md#1-bci-competition-iv-2a)：9 人 T 会话、22 导、250→128 Hz、cue+[2,6) s 的 4 s 窗，按 subject 做 LOSO。
- EEG-ConvMamba：先按作者 subject-dependent 设置在 1 名被试跑通；正式本地基线改为 LOSO，每折 8 人训练、1 人验证、1 人测试，并在同一 7/1/1 划分上重跑 B1 A3 作配对控制。输入 128→250 Hz 重采样、22 导 × 1000 点。
- Frozen probe：对 FEMBA、LuMamba、SAMBA、EEGMamba 冻结编码器提取 A3 窗口嵌入，训练 `StandardScaler` + LogisticRegression/LinearSVC，`C` 由验证被试选择；嵌入池化按各模型 README。
- 原生协议与本地协议分开报告；权重与许可证见[工程手册第 11 节](../../05_Engineering_Runbook.md#11-外部基线权重与许可证)。

## 分阶段计划

| 阶段 | 本任务范围 | 进入下一阶段的条件 |
| --- | --- | --- |
| P0 | EEG-ConvMamba、BioFoundation、SAMBA、EEGMamba 仓库各 1 个 batch 冒烟 | 依赖、CUDA/triton、输入形状与峰值显存记录完整 |
| P1 | EEG-ConvMamba + 1 名被试原生 → LOSO 试点 | 训练稳定、泄漏审计通过 |
| P2 | 四个 foundation 模型 × BCI 2a frozen probe | 至少两个模型产出指标 |
| P3 | EEG-ConvMamba 扩到 9 折 LOSO；FEMBA 可选 fine-tune | 算力授权与 P2 结果 |

## 算力与时间

需在 AutoDL 有卡模式运行。RQ-006 全矩阵估计 40–80 GPU 小时；EEG-ConvMamba 的 LOSO 与 250 Hz 输入占 P1/P3 的主要部分。任务开始前询问完成后是否关机，默认关机。

## 风险与替代解释

- BCI 只有 9 人，CI 会很宽；排序可能不稳定，需报告逐被试结果而不是只报均值。
- 本地协议把作者 subject-dependent 设置改成 LOSO，适配层改动改变了训练条件，差异不能全部归因于方法。
- EEG-ConvMamba 原生输入为 250 Hz/1000 点，本地 A0 为 128 Hz，重采样会引入额外信息损失。
- FEMBA/LuMamba 的 TUEG 预训练是否覆盖 BCI 数据需核对；EEGMamba 作参照，不计入外部新基线。

## 可追溯信息

- 外部仓库固定 commit：EEG-ConvMamba `a4448ed`、BioFoundation `d4484fe`、SAMBA `096c92f`、EEGMamba `dbc83fa`。
- 权重 SHA-256 与许可证：[工程手册第 11 节](../../05_Engineering_Runbook.md#11-外部基线权重与许可证)。
- 每个 Run 保存 `effective_config.json`、`run.json:provenance`、`metadata/source.tar.gz`、划分哈希与泄漏审计。
- 原生协议与本地协议的差异写入 `porting_notes.md`。

## 结果

尚未运行。

## 分析

待运行后填写：EEG-ConvMamba 原生协议 vs 本地协议差距、foundation probe 排序、适配成本与收益、失败项。

## 结论与后续行动

待运行后填写。若外部方法在本地协议下没有优于 B1 A3，按负结果报告，并区分“方法本身”与“输入适配/小样本”两种解释。
