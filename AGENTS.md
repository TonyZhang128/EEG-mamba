# EEG-mamba Agent 工作规范

使用中文沟通，保留代码标识符、文件路径和技术术语的原文。本文件维护仓库级 Agent 规则。

## 任务入口与授权

- 从 [README](README.md) 查项目入口、目录和验证命令。涉及研究设计、训练、评估或结论时，先确认相关 RQ、假设及适用的协议版本。 [Research Overview](docs/00_Research_Overview.md) · [Benchmark Protocol](docs/01_Benchmark_Protocol.md)
- 常规读取、编辑和轻量验证可直接执行。未获授权时，删除重要文件、覆盖结果、大规模重构、修改 Benchmark 协议及其他不可逆操作须先确认。长期训练、大规模搜索、批量下载等高资源任务须先说明计划和估算成本，再取得授权。
- 遇到权限限制时申请授权。`git commit`、`git push` 和创建远程仓库须由用户明确要求。
- Codex 持续监控实验、等待已授权 Run，或只读汇总多份 Run 日志与指标时，按技能委派本机 Claude Code（DeepSeek）并验收报告。使用 AutoDL 时按 `autodl-autogpu` 技能和实例约定执行。 [eeg-claude-worker](.agents/skills/eeg-claude-worker/SKILL.md) · [AutoDL 约定](CLAUDE.md#autodl)

## 科研与评估

- Benchmark Protocol 是任务、数据、预处理、划分、基线、指标和评价流程的唯一来源。获批修改后更新版本并记录原因。遇到执行失败，记录原因，经授权后方可变更研究目标、假设或评价协议。
- 数据集现状统一维护在 `docs/07_Datasets.md`，跨数据集结果统一维护在 `docs/08_Results_Matrix.md`。协议文档只保留规则，不复制数据集状态；新增或更新数据集时先跑 `tools/build_dataset_records.py` 与 `tools/build_results_matrix.py`。
- 先按协议划分，再切窗、拟合预处理和训练。按研究问题隔离被试、会话、试次及其窗口。每折独立在训练集拟合标准化、特征选择和 PCA 等步骤，再应用到验证和测试集。有验证集时用它选模和调参，测试集仅用于最终评估。
- 公平比较须对齐数据划分、预处理、指标及训练条件。按协议报告多种子或跨被试、跨会话统计及适用的不确定性，区分单次最佳与重复运行结果。
- 优先采用简单、可解释、可复现的方法。新增复杂模块须对应可证伪的研究假设。区分假设、观测结果、统计关联与因果结论。合成数据可验证流程，真实性能须由真实数据支持。未核实的文献、数据或结果标记为 `TODO`。

## 实验记录与回传

- Method 记录算法设计，EXP 记录实验方案与分析，Run 记录一次实际执行。创建前检查全仓库 ID，确保各类 ID 唯一。在 `docs/03_Methods_Experiments/` 下按模板创建 `M-xxx_name/Method.md` 和 `EXP-xxx.md`。 [Method 模板](.agents/templates/Method.md) · [Experiment 模板](.agents/templates/Experiment.md)
- 每次执行分配新 Run ID。保存有效配置、Git commit 与 dirty 状态、可恢复的源码或补丁、数据版本与校验值、划分、种子、环境、日志和指标。保留历史、失败及中断记录，并如实报告负面结果。
- 服务器 Run 结束后，按原 Run ID 和目录结构回传完整产物。失败或中断时回传已生成的产物和日志。用远端文件清单核对回传范围，再逐文件比对 SHA-256。默认同步范围以白名单为准，其余 Run 产物须另行回传并校验。回传和校验均通过后方可报告实验任务完成。 [本地与服务器同步规范](docs/05_Local_Server_Sync.md#4-下行只回传-run-记录)
- 研究目标、问题、假设及进度写入 Research Overview。文献条目记录书目信息、方法、结果出处、局限与研究缺口，关键论断引用原始来源。研究发现和决策关联 EXP、Run 与证据，原始指标直接链接产物。 [Research Overview](docs/00_Research_Overview.md) · [Related Work](docs/02_Related_Work.md) · [Research Findings](docs/04_Research_Findings.md)
- 导入的旧文档作为研究资料，保留原件、来源、哈希和合并位置。协议冲突、重复 ID 和历史结果标注来源与核验状态，保留待核对的分歧。

## 工程与交付

- 先检查现有实现、接口和依赖，优先复用，做满足任务的最小改动。模型与算法放 `src/`，通用函数放 `src/utils/`，配置放 `configs/`，训练及评估入口放 `scripts/`，独立工具放 `tools/`。
- 使用配置传递数据路径、超参数和设备。新算法注明输入输出形状、dtype、device 和参数含义，按需验证梯度与数值稳定性。用 `uv` 管理依赖，保持 `pyproject.toml` 与 `uv.lock` 一致。引入大型依赖、框架或数据集须获授权。
- 用 `.gitignore` 排除原始数据、密钥、虚拟环境、缓存和大型权重。按改动范围执行相关检查，如实记录失败及原因。
- 交付时简述改动、实际验证和待解决事项。涉及实验时，附 Run ID、记录路径与证据支持的结论。明确标注未执行、失败和未核验的事项。
