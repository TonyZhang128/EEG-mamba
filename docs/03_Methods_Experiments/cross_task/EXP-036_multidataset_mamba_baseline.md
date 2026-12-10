# EXP-036：外部 SOTA EEG+Mamba 基线复现与本地评测

状态：计划。关联 RQ：RQ-006；关联方法：外部实现（EEG-ConvMamba、EvoBrain、FEMBA、LuMamba、SAMBA），本地参照 [M-006](../emotion/M-006_eegmamba/Method.md)；关联协议：[多数据集基准协议 v1.3（BP-002）](../../archive/Protocol_History.md#bp-002-版本历史)。

## 目标修订（2026-12-08）

原计划用本地 M-002/M-011 的简化 Mamba 作为主基线，目标是“可修改的本地控制组”。该目标已撤销：主基线改为**已发表、有可核验代码仓库的 SOTA EEG+Mamba 方法**，在本地多数据集基准协议划分上重跑；后续改进以这些外部方法为参照，而不是以本地简化实现为参照。

[M-011](M-011_multidataset_mamba/Method.md) 标记为已放弃，仅保留历史记录，不进入本 EXP 的基线矩阵。

## 目的与判定标准

在多数据集基准协议 v1.3 的六任务上，建立由外部已发表方法组成的基线矩阵，回答：

- 任务匹配的 SOTA 方法（EEG-ConvMamba 对 BCI、EvoBrain 对 CHB-MIT、FEMBA 对睡眠/异常）在本地划分上能达到什么水平；
- 预训练 Mamba 基础模型（FEMBA、LuMamba、SAMBA、EEGMamba）的 frozen backbone 在六任务上的线性可分性；
- 这些外部方法与完整预处理 + LinearSVC（EXP-035）、EEGMamba（M-006）的差距，以及“论文原生协议”和“多数据集基准协议的本地协议”之间的差距。

主假设：

- **H-006**：在任务匹配的数据集上，外部 SOTA 方法的 macro-F1 高于完整预处理 + LinearSVC，按独立单元配对 bootstrap 的 95% CI 下界 > 0；至少 3/5 个任务成立才主张“外部 SOTA 优于经典基线”。
- **H-007**：frozen foundation probe（FEMBA/LuMamba/SAMBA/EEGMamba）在 ≥3/6 个任务上高于完整预处理 + LinearSVC。

描述性问题（不参与主判定）：

- 每个方法的原生协议分数与多数据集基准协议的本地协议分数的差值，由哪些输入/训练条件解释；
- 同一任务上不同基础模型的排序是否稳定；
- 适配成本（输入重采样、通道映射、数据加载器改写）与收益是否匹配。

工程成功标准：

1. P0：五个外部仓库各完成 1 个 batch 的前向/反向冒烟，记录依赖、CUDA/triton 状态、输入形状和峰值显存。
2. P1：EEG-ConvMamba 在 BCI 2a、EvoBrain 在 CHB-MIT 至少各完成一个被试/病人的端到端 Run。
3. P2：至少两个 foundation 模型（FEMBA/SAMBA/LuMamba/EEGMamba）在 ≥4 个任务上产出 frozen probe 指标。
4. 所有本地 Run 有划分快照、有效配置、泄漏审计、逐被试/逐折指标与预测；test 只评价一次。

失败与停止规则：

- 仓库在固定 commit 上无法复现其自身 README 的最小命令，记录错误并换下一个候选，不把“跑不通”写成“方法无效”。
- 输入契约无法在不改变多数据集基准协议划分/窗口的前提下对齐时，该方法标为“不可比”，只报原生协议结果，不进入 H-006/H-007。
- 连续 3 个种子低于多数类基线，按负结果报告，不在 test 上调参。

## 候选方法与本地映射

选择标准：已正式发表或已被会议接收；有可核验的官方仓库；代码至少覆盖训练或评估；任务与本地六任务之一匹配，或是可跨任务的 EEG 基础模型。

| 方法 | 发表 | 任务 | 本地数据集 | 代码 / 权重 | 输入契约 | 适配工作 | 优先级 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **EEG-ConvMamba** (RW-011) | BSPC 2026 | 运动想象 | BCI 2a、BCI 2b | [代码](https://github.com/Jianxi-Huang/EEG-ConvMamba)，无权重 | 22 导 × 1000 点 @250 Hz，4 类，subject-dependent | 本地 128 Hz 重采样到 250 Hz；2b 改为 3 导/2 类头；LOSO 外层包装；依赖 `mamba_ssm` | P1 |
| **EvoBrain** (RW-012) | NeurIPS 2025 Spotlight | 癫痫检测/预测 | CHB-MIT | [代码](https://github.com/Kotoge/EvoBrain)，无权重 | 19 节点、200 Hz、FFT 特征 `input_dim=100` | 公共仓库缺 `data/dataloader_chb.py`（`main.py` 有 CHBMIT 分支但文件不存在）；需补 CHB loader，18 双极导联映射/补齐到 19 节点，重采样到 200 Hz；依赖 `mamba_ssm` | P1 |
| **FEMBA** (RW-008) | EMBC 2025 | EEG 基础模型 | HMC、CUCOVID、NMT、BCI | [代码](https://github.com/pulp-bio/BioFoundation) + [权重](https://huggingface.co/PulpBio/FEMBA) | 默认 22 导 × 1280 点 @256 Hz、5 s；支持替代蒙太奇/窗长 | 本地重采样到 256 Hz，补/裁到 5 s；写 HDF5 适配器；先 frozen probe，再 fine-tune；依赖 `mamba_ssm` | P1 |
| **LuMamba** (RW-009) | EUSIPCO 2026 | EEG 基础模型 | 六任务 | [代码](https://github.com/pulp-bio/BioFoundation) + [权重](https://huggingface.co/PulpBio/LuMamba) | 128 slices、拓扑不变编码 | 与 FEMBA 共用 BioFoundation 适配器；先 frozen probe；依赖 `mamba_ssm` | P2 |
| **SAMBA** (RW-010) | NeurReps 2026 | 长上下文 EEG 基础模型 | 六任务，尤其 HMC 30 s | [代码](https://github.com/Jiazhen-Hong/SAMBA) + [权重](https://huggingface.co/Dcode-AI/SAMBA-2s) | `signals [B,C,T]` + `positions [C,3]`，可变 C/T | 为每个数据集提供 10-20 电极 3D 坐标；frozen probe；released checkpoint 走 Mamba-2 fused path，需 `mamba_ssm` | P2 |
| **EEGMamba**（本地参照，RW-006） | Neural Networks 2025 | EEG 基础模型 | 六任务 | [代码](https://github.com/wjq-learning/EEGMamba) + [权重](https://huggingface.co/weighting666/EEGMamba) | 200 Hz、200 点 patch | 已有 DEAP 集成（M-006）；多数据集需重采样到 200 Hz 并切 patch；作为参照，不重复计入“外部新基线” | 参照 |

不进入本矩阵：MSGM（无训练循环）、EEG-ChiMamba/SWIM/SUMamba（任务不匹配）、Mamba Meets Sleep（非 SOTA、单通道）、SlimSeiz/CFSPMNet/PA-TCNet/NeuroNet（部分实现）、miMamba/BiT-MamSleep/BioMamba 等（无代码）。

## 协议与配置

- 协议：多数据集基准协议 v1.3 的六任务划分、窗口、指标与统计口径。外部方法只允许在**输入适配层**改动：重采样、通道选择/映射、补零/裁剪、方法自身规定的归一化、分类头维度。不得改动 split、窗口定义、测试集使用规则。
- 每条外部方法记录两种口径：
  1. **原生协议**：尽量按作者 README/论文的设置跑，用于检查“我们是否把方法跑对”；
  2. **多数据集基准协议的本地协议**：同一划分、同一指标，用于与完整预处理 LinearSVC/EEGMamba 比较。
  两者分开报告，不混用数字。
- 任务匹配方法的训练/验证/测试：
  - EEG-ConvMamba：先在 1 名被试上按其 subject-dependent 设置跑通；正式本地基线改为 LOSO，test 被试留出，验证被试从训练被试中固定留 1 名，其余训练；同一 7/1/1 划分上重跑完整预处理 LinearSVC 作配对控制。
  - EvoBrain：按 patient 分组，使用多数据集基准协议的 CHB 5 折 × 5 次重复；先做 1 名 patient 的端到端试点，再扩到 22 人 Primary Cohort。
- Foundation frozen probe：对每个任务，用冻结编码器提取完整预处理窗口的嵌入，训练线性分类器（`StandardScaler` + LogisticRegression/LinearSVC，C 由 val 选择），test 只评价一次。嵌入的池化方式按各模型 README（FEMBA 的 classifier token/mean；SAMBA 的 encoder 输出池化）。
- 配置与入口（待新增）：
  - `scripts/baselines/external_mamba/`：每个方法一个适配器与训练/评估入口；
  - `configs/external/<method>_<dataset>.yaml`：输入契约、重采样、通道映射、batch、epoch、优化器；
  - 所有 Run 写入 `<dataset>/runs/<run_id>/`，保存 `effective_config.json`、`metrics.json`、`predictions.parquet`、`metadata/leakage_audit.json`。

## 分阶段计划

| 阶段 | 范围 | 产出 | 进入下一阶段的条件 |
| --- | --- | --- | --- |
| P0：仓库冒烟 | 五个仓库，各 1 个 batch | 依赖/版本、CUDA/triton 状态、前向/反向、输入形状、峰值显存 | 至少 3/5 通过；失败项记录错误与缺失文件 |
| P1：任务匹配试点 | EEG-ConvMamba + BCI 2a（1 被试原生 → LOSO）；EvoBrain + CHB（1 病人） | 2 个端到端 Run、原生 vs 本地协议差距 | 训练稳定、指标有限、泄漏审计通过 |
| P2：foundation frozen probe | FEMBA/LuMamba/SAMBA/EEGMamba × 六任务 | 每模型 × 每任务的线性 probe 指标 | 至少 2 个模型 × 4 个任务完成 |
| P3：正式本地基线 | P1 方法扩到全被试/全折；FEMBA fine-tune 1–2 个任务 | 完整基线矩阵、配对比较 | 算力授权与 P2 结果 |

## 算力与时间

所有候选都依赖 `mamba_ssm`/CUDA（SAMBA 的 portable backend 不能加载 released checkpoint），本机 macOS 无法执行正式 Run；P0–P3 需在 AutoDL 有卡模式运行。

| 阶段 | 估计 GPU 小时 | 说明 |
| --- | --- | --- |
| P0 | 2–4 | 环境、`mamba_ssm` 编译、五仓库 1-batch 冒烟 |
| P1 | 10–20 | EEG-ConvMamba BCI 2a LOSO；EvoBrain CHB 试点 |
| P2 | 10–20 | 四模型 × 六任务 frozen probe（特征提取为主） |
| P3 | 20–40 | 全折正式 Run；FEMBA fine-tune 1–2 个任务 |
| 合计 | 40–80 | 按历史约 ¥2.2/GPU 小时，约 ¥90–180 |

正式训练属于高资源任务，须先说明计划并取得授权；AutoDL 任务开始前按项目约定询问任务完成后是否关机，默认关机。本计划不启动任何训练。

## 风险与替代解释

- **输入契约差异是主要成本**：EEG-ConvMamba 250 Hz/1000 点、EvoBrain 19 节点/200 Hz/FFT、FEMBA 256 Hz/1280 点、SAMBA 可变长 + 坐标。适配层改得越多，越难把差异归因于方法本身。
- **EvoBrain 的 CHB 支持不完整**：公共仓库缺 `dataloader_chb.py`；需要自己写 loader，工作量按“高”计，不能承诺与 TUSZ 结果同量级。
- **许可证**：EEG-ConvMamba、EvoBrain（MIT）、SAMBA（无 LICENSE）、FEMBA（代码 Apache-2.0/权重 CC-BY-ND-4.0）各不相同；不随仓库分发权重。
- **预训练语料重叠**：FEMBA/LuMamba 的 TUEG 预训练可能覆盖 TUAB/TUSL；本地 HMC/CHB/CUCOVID/NMT 是否重叠需在 model card/论文中核对，避免把泄漏当收益。
- **“SOTA”不可直接比较**：论文数字来自不同划分、预处理和指标；本地只主张“在同一多数据集基准协议下的实测”，不主张复现了论文分数。
- **小样本**：BCI 只有 9 人，CHB 22 人；CI 会很宽，排序可能不稳定。

## 可追溯信息

- 协议：多数据集基准协议 v1.3；本 EXP 只增加输入适配层与训练设置，不改协议。
- 外部仓库固定 commit：EEG-ConvMamba `a4448ed`、EvoBrain `f48dbbd`、BioFoundation `d4484fe`、SAMBA `096c92f`、EEGMamba `dbc83fa`。
- 权重：FEMBA、LuMamba、SAMBA-2s/100s、EEGMamba 的本地文件、SHA-256 与许可证见 [weights_manifest](EXP-036_evidence/weights_manifest.md)。
- 每个 Run 保存 `effective_config.json`、`run.json:provenance`、`metadata/source.tar.gz`、划分哈希与泄漏审计。
- 原生协议与本地协议的差异写入每个方法的 `porting_notes.md`，包括重采样、通道映射、归一化与分类头改动。

## 结果

尚未运行。

## 分析

待运行后填写：各方法原生协议 vs 本地协议的差距、任务匹配方法与 foundation probe 的排序、适配成本与收益、失败项。

## 结论与后续行动

待运行后填写。若外部 SOTA 在本地协议下没有优于完整预处理 LinearSVC，按负结果报告，并区分“方法本身”与“输入适配/小样本”两种解释；后续 Mamba 改进以本矩阵中表现最好的方法为参照，而不是以本地 M-011 为参照。
