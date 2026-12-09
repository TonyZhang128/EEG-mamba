# EEG-mamba Agent 工作规范

使用中文沟通，保留代码标识符、文件路径和技术术语原文。本文件是每次会话加载的行为契约：只写不可协商的规则、授权边界，以及发现问题时该读哪份文档。过程步骤和一次性状态不写在这里。

## 0. 优先级与作用域

- 冲突时按此顺序（约定，harness 不保证）：用户当前指令 > 本文件 > 全局 `CLAUDE.md` > skill > 默认行为。行为规则以本文件为准；协议事实以 [Benchmark Protocol](docs/01_Benchmark_Protocol.md) 为准；操作步骤以 [Engineering Runbook](docs/05_Engineering_Runbook.md) 为准。能由 harness 保证的只有 `.claude/settings.json` 里的规则。
- 本文件适用于主会话。委派子会话时，把 §1、§2、§3 的要求写进委派提示；子会话不会自动继承本文件。AutoDL 开关机与服务器任务按 `autodl-autogpu` 技能，持续监控或只读汇总多份 Run 按 `eeg-claude-worker` 技能委派并验收报告。
- 任务开始先读 [README](README.md) 的入口和验证命令；研究设计、训练、评估或结论先确认 [Research Overview](docs/00_Research_Overview.md) 的 RQ/假设与 [Benchmark Protocol](docs/01_Benchmark_Protocol.md) 的协议。

## 1. 授权边界

- 可直接执行：读取、编辑、轻量验证（`pytest`、`ruff`、smoke）。
- 须先确认：删除重要文件、覆盖已有结果、大规模重构、修改 Benchmark 协议、长期训练、大规模搜索、批量下载。
- 须用户明确要求：`git commit`、`git push`、创建远程仓库。
- AutoDL：任务开始前问“完成后是否关机”，默认关机；用户未明确要求保持开机时，任务结束即关机。实例操作按 §0 的技能约定，不直接 SSH 起任务。
- 可执行的部分见 [`.claude/settings.json`](.claude/settings.json)；settings 覆盖不到、需要判断的，按本节处理。

## 2. 研究完整性（不可协商）

- `docs/01_Benchmark_Protocol.md` 是任务、数据、预处理、划分、基线、指标和评价流程的唯一来源；正文只保留当前版本，冻结历史在 `docs/archive/`。修改规则须记录原因与受影响的 EXP/Run，不新开版本节。
- 先按协议划分，再切窗、拟合预处理和训练；按研究问题隔离被试、会话、试次及窗口。每折独立拟合标准化、特征选择和 PCA，再用于验证和测试；有验证集时用它选模调参，测试集只做最终评估。
- 公平比较须对齐划分、预处理、指标和训练条件。报告多种子或跨被试、跨会话统计及不确定性，区分单次最佳与重复运行结果。
- 优先简单、可解释、可复现的方法；新增复杂模块须对应可证伪假设。区分假设、观测结果、统计关联与因果结论。合成数据只验证流程，真实性能须由真实数据支持；未核实的文献、数据或结果标 `TODO`。
- 任务便利不能覆盖本节；用户明确要求例外时，先说明影响，再执行并记录偏离。保留负面结果和失败记录。

## 3. 记录与回传（不可协商）

- Method 记录算法设计，EXP 记录实验方案与分析，Run 记录一次实际执行。创建前检查全仓库 ID，确保唯一；在 `docs/03_Methods_Experiments/` 按模板创建 `M-xxx_name/Method.md` 和 `EXP-xxx.md`。 [Method 模板](.agents/templates/Method.md) · [Experiment 模板](.agents/templates/Experiment.md)
- 每次执行分配新 Run ID，保存有效配置、Git commit 与 dirty 状态、可恢复源码或补丁、数据版本与校验值、划分、种子、环境、日志和指标。保留历史、失败及中断记录，如实报告负面结果。`runs/` 中已存在的文件不可覆盖；`tools/guard_runs.py` 在 `PreToolUse` 拦截对已有文件的 Write/Edit，`tests/unit/test_guard_runs.py` 校验该行为。
- 服务器 Run 结束后，按原 Run ID 和目录结构回传；失败或中断时回传已生成的产物和日志。用远端文件清单核对范围，再逐文件比对 SHA-256；白名单之外的产物另行回传并校验。回传和校验通过后方可报告完成。 [同步规范](docs/05_Engineering_Runbook.md#4-下行只回传-run-记录)
- 研究目标、问题、假设及进度写 `docs/00`；文献写 `docs/02`，记录书目信息、方法、结果出处、局限与研究缺口，关键论断引用原始来源；发现和决策写 `docs/04`，关联 EXP、Run 与证据，原始指标直接链接产物。 [Research Overview](docs/00_Research_Overview.md) · [Related Work](docs/02_Related_Work.md) · [Research Findings](docs/04_Research_Findings.md)
- 数据集与结果矩阵的维护触发见 [Docs 索引 §5](docs/README.md#5-维护触发条件)；新增或更新数据集时先跑 `tools/build_dataset_records.py` 与 `tools/build_results_matrix.py`。
- 导入的旧文档保留原件、来源、哈希和合并位置；协议冲突、重复 ID 和历史结果标注来源与核验状态，保留待核对的分歧。

## 4. 工程约定（默认，可按任务调整）

- 先检查现有实现、接口和依赖，优先复用，做满足任务的最小改动。模型与算法放 `src/`，通用函数放 `src/utils/`，配置放 `configs/`，训练及评估入口放 `scripts/`，独立工具放 `tools/`。
- 用配置传递数据路径、超参数和设备；新算法注明输入输出形状、dtype、device 和参数含义，按需验证梯度与数值稳定性。用 `uv` 管理依赖，保持 `pyproject.toml` 与 `uv.lock` 一致；引入大型依赖、框架或数据集须获授权。
- `.gitignore` 排除原始数据、密钥、虚拟环境、缓存和大型权重。按改动范围执行相关检查（`pytest`、`ruff`），如实记录失败及原因。

## 5. AutoDL

实例参数与守护设置不写在本文件，避免换服务器时修改常驻契约。它们在本机的 `.autodl/autodl.local.md`（换服务器时只改这里），由 `CLAUDE.md` 导入，供 `autodl-autogpu` 技能与 `tools/sync_server.py` 读取；模板见 `.agents/autodl.example.md`。关机确认规则见 §1。

## 6. 修改本文件

- 新增规则先判断类型：必须/绝不能发生的，写成 `.claude/settings.json` 的 `ask`/`deny`、hook 或脚本检查；需要判断的，才留在本文件。
- 每次改动按 [AGENTS 评审](.agents/AGENTS-EVAL.md) 的 5 维 rubric 自评，并跑其中 8 个场景；违反次数不下降不合入。
- 不把过程步骤、一次性状态或过期日期写进本文件；过程放 `docs/05` 或 skill，机器状态放 `.autodl/` 并交给对应技能维护。
