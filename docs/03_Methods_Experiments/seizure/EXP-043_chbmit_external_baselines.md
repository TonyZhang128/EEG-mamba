# EXP-043：CHB-MIT 外部 SOTA 基线

状态：计划，尚未运行。关联 RQ-006 / H-006 / H-007；共享方法、输入契约、阶段门槛与两种口径见 [Benchmark 基线第 3 节](../../01_benchmark/04_baselines.md#3-外部-eegmamba-基线)；任务协议见 [癫痫检测协议](../../01_benchmark/03_2_seizure.md)。本记录只保留 CHB-MIT。

## 目的与判定标准

- **H-006（任务匹配）**：EvoBrain 在 CHB-MIT 上的 macro-F1 高于“完整预处理 + LinearSVC”（B1 A3），按 patient 配对 bootstrap 的 95% CI 下界 > 0。
- **H-007（frozen probe）**：FEMBA（TUAB）、LuMamba、SAMBA、EEGMamba 的冻结编码器 + 线性 probe 在 CHB-MIT 上高于 B1 A3，配对 CI 下界 > 0。
- 合并判定按 RQ-006 预注册规则：至少 3/5 个任务成立才主张“外部 SOTA 优于经典基线”；单任务不单独改判。

## 协议与配置

- 划分、窗口、标签与指标沿用 [癫痫检测协议](../../01_benchmark/03_2_seizure.md)：22 人 Primary Cohort、5 折 × 5 次 grouped CV、4 s/2 s 窗；外部方法只改输入适配层。
- EvoBrain：按 patient 分组，先做 1 名 patient 的端到端试点，再扩到 22 人；公共仓库缺 `data/dataloader_chb.py`，需自写 CHB loader，18 双极导联映射/补齐到 19 节点，重采样到 200 Hz。
- Frozen probe：对 FEMBA-TUAB、LuMamba、SAMBA、EEGMamba 冻结编码器提取 A3 窗口嵌入，训练 `StandardScaler` + LogisticRegression/LinearSVC，`C` 由验证折选择；嵌入池化按各模型 README。
- 原生协议与本地协议分开报告；原生结果只用于检查“方法是否跑对”，不进入 H-006/H-007。
- 权重与许可证见[工程手册第 11 节](../../05_Engineering_Runbook.md#11-外部基线权重与许可证)。

## 分阶段计划

| 阶段 | 本任务范围 | 进入下一阶段的条件 |
| --- | --- | --- |
| P0 | EvoBrain、BioFoundation、SAMBA、EEGMamba 仓库各 1 个 batch 冒烟 | 依赖、CUDA/triton、输入形状与峰值显存记录完整 |
| P1 | EvoBrain + 1 名 patient 端到端；与同折 B1 A3 配对 | 训练稳定、泄漏审计通过 |
| P2 | 四个 foundation 模型 × CHB-MIT frozen probe | 至少两个模型产出指标 |
| P3 | EvoBrain 扩到 22 人 5×5 CV | 算力授权与 P2 结果 |

## 算力与时间

所有候选依赖 `mamba_ssm`/CUDA，本机 macOS 无法执行正式 Run；需在 AutoDL 有卡模式运行。RQ-006 全矩阵估计 40–80 GPU 小时（P0 2–4、P1 10–20、P2 10–20、P3 20–40）；本任务按 P2/P3 分摊，单独授权后启动。任务开始前询问完成后是否关机，默认关机。

## 风险与替代解释

- EvoBrain 的 CHB 支持不完整，需自写 loader；适配成本高，不能承诺与 TUSZ 结果同量级。
- FEMBA/LuMamba 的 TUEG 预训练可能覆盖 TUAB/TUSL，需核对是否与 CHB 重叠，避免把泄漏当收益。
- CHB 只有 22 人，外部方法参数量远大于线性基线，小样本下排序可能不稳定；需要多种子或重复 CV。
- 论文数字来自不同划分与预处理；本记录只主张同一本地协议下的实测。

## 可追溯信息

- 外部仓库固定 commit：EvoBrain `f48dbbd`、BioFoundation `d4484fe`、SAMBA `096c92f`、EEGMamba `dbc83fa`。
- 权重 SHA-256 与许可证：[工程手册第 11 节](../../05_Engineering_Runbook.md#11-外部基线权重与许可证)。
- 每个 Run 保存 `effective_config.json`、`run.json:provenance`、`metadata/source.tar.gz`、划分哈希与泄漏审计。
- 原生协议与本地协议的差异写入 `porting_notes.md`，包括重采样、通道映射、归一化与分类头改动。

## 结果

尚未运行。

## 分析

待运行后填写：EvoBrain 原生协议 vs 本地协议差距、foundation probe 排序、适配成本与收益、失败项。

## 结论与后续行动

待运行后填写。若外部方法在本地协议下没有优于 B1 A3，按负结果报告，并区分“方法本身”与“输入适配/小样本”两种解释。
