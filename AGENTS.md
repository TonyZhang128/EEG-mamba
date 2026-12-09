# EEG-mamba Agent 工作规范

使用中文沟通，保留代码标识符、文件路径和技术术语原文。本文件维护仓库级 Agent 规则。

## 1. 任务入口与授权

- 从 [README](README.md) 查项目入口、目录和验证命令。涉及研究设计、训练、评估或结论时，先确认相关 RQ、假设及适用协议。 [Research Overview](docs/00_Research_Overview.md) · [Benchmark Protocol](docs/01_Benchmark_Protocol.md)
- 常规读取、编辑和轻量验证可直接执行。删除重要文件、覆盖结果、大规模重构、修改 Benchmark 协议等不可逆操作须先确认；长期训练、大规模搜索、批量下载须先说明计划和成本，再取得授权。
- `git commit`、`git push` 和创建远程仓库须由用户明确要求。
- AutoDL 操作按 `autodl-autogpu` 技能和实例约定执行；持续监控或只读汇总多份 Run 时，按 `eeg-claude-worker` 技能委派并验收报告。 [AutoDL 约定](#5-autodl)

## 2. 科研与评估

- Benchmark Protocol 是任务、数据、预处理、划分、基线、指标和评价流程的唯一来源；正文只保留当前版本，冻结历史见 `docs/archive/`。修改规则须记录原因与受影响的 EXP/Run，不新开版本节。
- 数据集现状维护在 `docs/01_Benchmark_Protocol.md`，跨数据集结果维护在 `docs/06_Results_Matrix.md`。01 只保留当前规则与数据集摘要，不复制逐 Run 状态；新增或更新数据集时先跑 `tools/build_dataset_records.py` 与 `tools/build_results_matrix.py`。
- 先按协议划分，再切窗、拟合预处理和训练；按研究问题隔离被试、会话、试次及窗口。每折独立拟合标准化、特征选择和 PCA，再用于验证和测试。有验证集时用它选模调参，测试集只做最终评估。
- 公平比较须对齐划分、预处理、指标和训练条件。报告多种子或跨被试、跨会话统计及不确定性，区分单次最佳与重复运行结果。
- 优先简单、可解释、可复现的方法；新增复杂模块须对应可证伪假设。区分假设、观测结果、统计关联与因果结论。合成数据只验证流程，真实性能须由真实数据支持；未核实的文献、数据或结果标 `TODO`。

## 3. 实验记录与回传

- Method 记录算法设计，EXP 记录实验方案与分析，Run 记录一次实际执行。创建前检查全仓库 ID，确保唯一；在 `docs/03_Methods_Experiments/` 按模板创建 `M-xxx_name/Method.md` 和 `EXP-xxx.md`。 [Method 模板](.agents/templates/Method.md) · [Experiment 模板](.agents/templates/Experiment.md)
- 每次执行分配新 Run ID，保存有效配置、Git commit 与 dirty 状态、可恢复源码或补丁、数据版本与校验值、划分、种子、环境、日志和指标。保留历史、失败及中断记录，如实报告负面结果。
- 服务器 Run 结束后，按原 Run ID 和目录结构回传完整产物；失败或中断时回传已生成的产物和日志。用远端文件清单核对范围，再逐文件比对 SHA-256。默认白名单之外的产物另行回传并校验；回传和校验通过后方可报告完成。 [同步规范](docs/05_Engineering_Runbook.md#4-下行只回传-run-记录)
- 研究目标、问题、假设及进度写入 Research Overview；文献记录书目信息、方法、结果出处、局限与研究缺口，关键论断引用原始来源；发现和决策关联 EXP、Run 与证据，原始指标直接链接产物。 [Research Overview](docs/00_Research_Overview.md) · [Related Work](docs/02_Related_Work.md) · [Research Findings](docs/04_Research_Findings.md)
- 导入的旧文档保留原件、来源、哈希和合并位置；协议冲突、重复 ID 和历史结果标注来源与核验状态，保留待核对的分歧。

## 4. 工程与交付

- 先检查现有实现、接口和依赖，优先复用，做满足任务的最小改动。模型与算法放 `src/`，通用函数放 `src/utils/`，配置放 `configs/`，训练及评估入口放 `scripts/`，独立工具放 `tools/`。
- 用配置传递数据路径、超参数和设备；新算法注明输入输出形状、dtype、device 和参数含义，按需验证梯度与数值稳定性。用 `uv` 管理依赖，保持 `pyproject.toml` 与 `uv.lock` 一致；引入大型依赖、框架或数据集须获授权。
- `.gitignore` 排除原始数据、密钥、虚拟环境、缓存和大型权重。按改动范围执行相关检查，如实记录失败及原因。

## 5. AutoDL

- skill: autodl-autogpu（这台实例的开关机、切换模式与跑任务都用它，不直接 ssh 起任务，也不请用户手动开关机）
- 关机确认（必须）：任何任务开始前，先询问我“任务完成后是否关机”；默认关机。我未明确要求保持开机时，任务结束即关机，不得自行决定保持开机。
- instance_id: 32de4894e4-ed9fa09f
- ssh_alias: autodl-eeg
- data_dir: /root/autodl-tmp
- env_setup: export PATH=/root/miniconda3/bin:$PATH && cd /root/autodl-tmp/eeg-mamba && source .venv/bin/activate
- gpu_used: 已用 13.67 有卡 GPU 小时、约 1.43 无卡小时、约 ￥29.94（截至 2026-12-03，ctl usage 的估算）；模式用法与预算在本机的授权记录里（ctl auth show）
- idle_minutes: 15
- deadline: 不设
- console_timer: 不设
- environment: 2026-12-02 已在服务器建好 `.venv`（Python 3.10.22、torch 2.13.0+cu130、braindecode 1.2.0）；无卡模式下 `torch.cuda.is_available()` 为 False，实验需切到有卡模式
- `tools/sync_server.py` 从本段读取 `instance_id`、`ssh_alias`、`data_dir`。
