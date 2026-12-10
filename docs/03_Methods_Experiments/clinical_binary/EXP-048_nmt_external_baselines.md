# EXP-048：NMT 外部 SOTA 基线

状态：计划，尚未运行。关联 RQ-006 / H-006 / H-007；共享方法、输入契约、阶段门槛与两种口径见 [Benchmark 基线第 3 节](../../01_benchmark/04_baselines.md#3-外部-eegmamba-基线)；任务协议见 [临床 EEG 二分类协议](../../01_benchmark/03_5_clinical_binary.md#2-nmt)。本记录只保留 NMT。

## 目的与判定标准

- **H-006（任务匹配）**：FEMBA-TUAB 在 NMT 上的 recording macro-F1 高于“完整预处理 + LinearSVC”（B1 A3），按 subject 配对 bootstrap 的 95% CI 下界 > 0。
- **H-007（frozen probe）**：FEMBA、LuMamba、SAMBA、EEGMamba 的冻结编码器 + 线性 probe 在 NMT 上高于 B1 A3，配对 CI 下界 > 0。
- 合并判定按 RQ-006 预注册规则；单任务不单独改判。

## 协议与配置

- 划分、标度、窗口、标签与指标沿用 [临床 EEG 二分类协议](../../01_benchmark/03_5_clinical_binary.md#2-nmt)：2417 人、1692/363/362 holdout、19 导、4 s/2 s 窗；外部方法只改输入适配层。
- FEMBA-TUAB：22 导 × 1280 点 @256 Hz、5 s 默认输入；NMT 为 19 导，需通道映射/补零、重采样与补/裁到 5 s。先 frozen probe，再评估 fine-tune。
- Frozen probe：对 FEMBA、LuMamba、SAMBA、EEGMamba 冻结编码器提取 A3 窗口嵌入，训练线性分类器；每条 recording 先聚合窗口分数，再在测试 recording 间计算指标。
- 单位校正（`unit_scale: 1000`）必须在适配层入口复用，不能重复放大或按字面 µV 读取。
- 原生协议与本地协议分开报告；权重与许可证见[工程手册第 11 节](../../05_Engineering_Runbook.md#11-外部基线权重与许可证)。

## 分阶段计划

| 阶段 | 本任务范围 | 进入下一阶段的条件 |
| --- | --- | --- |
| P0 | BioFoundation、SAMBA、EEGMamba 仓库各 1 个 batch 冒烟 | 依赖、CUDA/triton、输入形状与峰值显存记录完整 |
| P1 | FEMBA-TUAB frozen probe 在 1 条验证 recording 跑通 | 训练稳定、泄漏审计通过 |
| P2 | 四个 foundation 模型 × NMT frozen probe | 至少两个模型产出指标 |
| P3 | FEMBA-TUAB fine-tune 或正式 holdout Run | 算力授权与 P2 结果 |

## 算力与时间

需在 AutoDL 有卡模式运行。RQ-006 全矩阵估计 40–80 GPU 小时；NMT 有 2417 条 recording、877,202 窗，P2 特征提取是主要成本。任务开始前询问完成后是否关机，默认关机。

## 风险与替代解释

- 类别不平衡（normal:abnormal ≈ 4.8:1）与异常异质性会放大 macro-F1 方差；外部模型可能只学到主导类。
- 19 导输入与 FEMBA/SAMBA 默认蒙太奇差异大，补零/映射会改变信息量；差异不能全部归因于方法。
- 单位标度是数据级推断，适配层若处理不一致会造成幅度量级错误。
- FEMBA/LuMamba 的 TUEG 预训练可能覆盖 TUAB/TUSL，需核对与 NMT 的重叠。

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
