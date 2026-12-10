# EEG-mamba Agent 工作规范

使用中文沟通，保留代码标识符、文件路径和技术术语原文。本文件只写自动化检查覆盖不到的规则。

## 0. 优先级与分工

- 冲突时：用户当前指令 > 本文件 > 全局 `CLAUDE.md` > skill > 默认行为。
- 协议事实以 [Benchmark Protocol](docs/01_benchmark/README.md) 为准，操作步骤以 [Engineering Runbook](docs/05_Engineering_Runbook.md) 为准，三者不互相复述。
- 委派子会话时把 §1、§2 写进提示；子会话不继承本文件。AutoDL 开关机按 `autodl-autogpu`，持续监控按 `eeg-claude-worker`。

## 1. 授权边界

- 可直接读取、编辑、运行 `bash scripts/check.sh`。
- 须先确认：删除重要文件、覆盖已有结果、大规模重构、修改 Benchmark 协议、长期训练、大规模搜索、批量下载。
- `git commit`、`git push`、创建远程仓库只在用户明确要求时执行。
- AutoDL：任务开始前问是否关机，默认关机；用户未要求保持开机时，任务结束即关机。
- [`.claude/settings.json`](.claude/settings.json) 的 `ask`/`deny`、`tools/guard_runs.py` 和测试是可执行下限；本节负责它们管不到的判断。

## 2. 研究完整性（不可协商）

- `docs/01_benchmark/` 是任务、数据、预处理、划分、基线、指标和评价流程的唯一来源；冻结历史在 `docs/archive/`。改规则须记录原因与受影响的 EXP/Run。
- 先划分再切窗、拟合和训练；每折独立拟合；有验证集时用它选模调参，测试集只做最终评估；按研究问题隔离被试、会话、试次及窗口。
- 对齐划分、预处理、指标和训练条件；报告多种子或跨被试统计与不确定性，区分单次最佳与重复结果。
- 优先简单、可解释、可复现的方法；复杂模块须对应可证伪假设。区分假设、观测、关联与因果；合成数据只验证流程；未核实的内容标 `TODO`。
- 保留负面结果和失败记录；用户要求偏离时先说明影响，再执行并记录。

## 3. 记录与回传

- 新记录用 `uv run --locked python -m tools.new_record method --task <task> ...` 或 `... experiment --task <task> ...`（挂在已有方法目录下时用 `--method <M-xxx>`）创建；记录写入 `docs/03_Methods_Experiments/<task>/`，ID 与实验索引由脚本维护。
- 命名一律「编号 + 简称」：文件/目录名用 `<ID>_<lower_snake_case 简称>`（如 `EXP-037_deap_window_sweep.md`、`M-012_mamba_ablation/`），正文标题与引用用 `<ID> 中文简称`（如 `A3 完整预处理`）；禁止只写裸编号（如 `EXP-034`、`A10`）。配置键、CSV 字段值与 Run ID 保持机器格式。
- Run 产物与 provenance 由训练入口生成；`runs/` 只增不改（Write/Edit 与直接 `rm`/`mv` 由 hook 拦截）。服务器 Run 按原 ID 回传，默认不同步权重，确需时只保留 best checkpoint；`tools/sync_server.py verify` 校验后再报完成（规范见 docs/05 §4）。
- 研究目标/假设写 [docs/00](docs/00_Research_Overview.md)，文献写 [docs/02](docs/02_Related_Work.md)，发现/决策写 [docs/04](docs/04_Research_Findings.md)；数据集与矩阵按 [Docs 索引 §5](docs/README.md#5-维护触发条件) 重建。

## 4. 工程约定

- 先复用现有实现；任务代码放 `src/tasks/<task>/`，通用实现放 `src/common/`，配置放 `configs/<task>/`，入口放 `scripts/<task>/`，工具放 `tools/<task>/`；仓库级工具与门禁留在 `tools/`、`scripts/` 根。数据路径、超参数和设备走配置。
- 依赖用 `uv`，保持锁文件一致；新算法注明形状、dtype、device 与数值稳定性；提交前跑 `bash scripts/check.sh`。

## 5. AutoDL

实例参数在 `.autodl/autodl.local.md`，由 `CLAUDE.md` 导入，供 `autodl-autogpu` 与 `tools/sync_server.py` 读取；模板 `.agents/autodl.example.md`。关机规则见 §1。

## 6. 修改本文件

- 新规则先写成 settings/hook/测试；需要判断的才留在这里。
- 改动按 [AGENTS 评审](.agents/AGENTS-EVAL.md) 自评；`bash scripts/check.sh` 必须通过。
