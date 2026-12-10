# EXP-044：HMC 外部 SOTA 基线

状态：计划，尚未运行。关联 RQ-006 / H-006 / H-007；共享方法、输入契约、阶段门槛与两种口径见 [Benchmark 基线第 3 节](../../01_benchmark/04_baselines.md#3-外部-eegmamba-基线)；任务协议见 [睡眠分期协议](../../01_benchmark/03_3_sleep.md)。本记录只保留 HMC。

## 目的与判定标准

- **H-006（任务匹配）**：FEMBA-TUSL 在 HMC 上的五类 macro-F1 高于“完整预处理 + LinearSVC”（B1 A3），按 subject 配对 bootstrap 的 95% CI 下界 > 0。
- **H-007（frozen probe）**：FEMBA、LuMamba、SAMBA、EEGMamba 的冻结编码器 + 线性 probe 在 HMC 上高于 B1 A3，配对 CI 下界 > 0。
- 合并判定按 RQ-006 预注册规则；单任务不单独改判。

## 协议与配置

- 划分、epoch、标签与指标沿用 [睡眠分期协议](../../01_benchmark/03_3_sleep.md)：151 人 106/22/23 holdout，30 s/30 s epoch，W/N1/N2/N3/R 五类；外部方法只改输入适配层。
- FEMBA：默认 22 导 × 1280 点 @256 Hz、5 s，支持替代蒙太奇/窗长；HMC 的 4 导 30 s epoch 需按模型允许的蒙太奇与窗长适配，先 frozen probe，再 fine-tune。
- SAMBA：`signals [B,C,T]` + `positions [C,3]`，可变 C/T，适合 HMC 的 30 s 长上下文；需提供 4 个电极的 3D 坐标。
- LuMamba、EEGMamba：与 FEMBA/DEAP 集成共用适配器思路；EEGMamba 作本地参照，不重复计入“外部新基线”。
- 原生协议与本地协议分开报告；权重与许可证见[工程手册第 11 节](../../05_Engineering_Runbook.md#11-外部基线权重与许可证)。

## 分阶段计划

| 阶段 | 本任务范围 | 进入下一阶段的条件 |
| --- | --- | --- |
| P0 | BioFoundation、SAMBA、EEGMamba 仓库各 1 个 batch 冒烟 | 依赖、CUDA/triton、输入形状与峰值显存记录完整 |
| P1 | FEMBA-TUSL frozen probe 在 1 个验证折跑通 | 训练稳定、泄漏审计通过 |
| P2 | 四个 foundation 模型 × HMC frozen probe | 至少两个模型产出指标 |
| P3 | FEMBA-TUSL fine-tune 或全折正式 Run | 算力授权与 P2 结果 |

## 算力与时间

需在 AutoDL 有卡模式运行。RQ-006 全矩阵估计 40–80 GPU 小时；HMC 的 30 s 长序列显存占用较高，P2/P3 按实测调整 batch。任务开始前询问完成后是否关机，默认关机。

## 风险与替代解释

- HMC 只有 4 导 EEG，与 FEMBA/SAMBA 的默认蒙太奇差异大，适配层改动多时难以把差异归因于方法本身。
- 30 s 长序列使显存与吞吐成为瓶颈；SAMBA 的 released checkpoint 走 Mamba-2 fused path，需要 `mamba_ssm`。
- FEMBA/LuMamba 的 TUEG 预训练是否覆盖 HMC 需在 model card/论文中核对。
- HMC 基线本身较弱，外部模型的提升可能来自容量而非表示质量；需与同容量随机初始化或线性 probe 对照。

## 可追溯信息

- 外部仓库固定 commit：BioFoundation `d4484fe`、SAMBA `096c92f`、EEGMamba `dbc83fa`。
- 权重 SHA-256 与许可证：[工程手册第 11 节](../../05_Engineering_Runbook.md#11-外部基线权重与许可证)。
- 每个 Run 保存 `effective_config.json`、`run.json:provenance`、`metadata/source.tar.gz`、划分哈希与泄漏审计。
- 原生协议与本地协议的差异写入 `porting_notes.md`。

## 结果

尚未运行。

## 分析

待运行后填写：FEMBA-TUSL 原生协议 vs 本地协议差距、foundation probe 排序、适配成本与收益、失败项。

## 结论与后续行动

待运行后填写。若外部方法在本地协议下没有优于 B1 A3，按负结果报告，并区分“方法本身”与“输入适配/小样本”两种解释。
