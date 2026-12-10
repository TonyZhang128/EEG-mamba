# Agent-facing text audit — 2026-12-09

本文件是一次审计记录，不是 agent 常驻指令。执行入口：`bash scripts/check.sh`。

## 1. 测量口径

1. **常驻层（4,337 B）**：`CLAUDE.md`（36 B）导入 `AGENTS.md`（3,514 B）与 `.autodl/autodl.local.md`（787 B）。只有这三份进入每个会话。
2. **按需层（约 147 KB）**：`README.md`、`docs/README.md`、`docs/00–06`、`AGENTS-EVAL.md`、模板、`eeg-claude-worker`。只在任务触及时打开。
3. **vendored 技能（磁盘 43 MB）**：`autodl-autogpu` 3.2 MB、`claude-eeg` 40 MB；上下文中只有 frontmatter description，触发后才读正文。

字节数不等于上下文成本：172 KB 的 `claude-eeg/SKILL.md` 在触发前只占约 200 B，5 KB 的根契约则每轮都在。

## 2. 清单与分类

K = 不可约判断；P = 指针；E = 可执行检查；R = 研究记录。

| 文件 | 字节 | 层 | 分类 |
|---|---:|---|---|
| `CLAUDE.md` | 36 | 常驻 | K/P |
| `AGENTS.md` | 3,514（原 6,655，审计中先降到 5,038，再降到 3,514） | 常驻 | K/P/E |
| `.autodl/autodl.local.md` | 787 | 常驻 | K（机器状态） |
| `README.md` | 7,267 | 按需 | P/K |
| `docs/README.md` | 2,844 | 按需 | P/E |
| `docs/00_Research_Overview.md` | 12,100 | 按需 | R/P |
| `docs/01_Benchmark_Protocol.md` | 31,908 | 按需 | K/P |
| `docs/02_Related_Work.md` | 48,817 | 按需 | R |
| `docs/03_Methods_Experiments/` | 1,419,051 | 任务数据 | R |
| `docs/04_Research_Findings.md` | 16,308 | 按需 | R |
| `docs/05_Engineering_Runbook.md` | 14,374（原 16,073） | 按需 | K/E |
| `docs/06_Results_Matrix.md` | 5,968 | 按需 | R/P |
| `.agents/AGENTS-EVAL.md` | 2,393 | 按需 | K |
| `.agents/templates/*.md` | 1,975 | 按需 | E/K |
| `eeg-claude-worker/SKILL.md` | 3,002 | 按需 | K |
| `autodl-autogpu/` | 2,470,482 | vendored | K（第三方） |
| `claude-eeg/` | 41,655,143 | vendored | K（第三方） |

仓库中没有 Cursor rules；规则文件只有 `AGENTS.md`、`CLAUDE.md`、`.claude/settings.json` 和三个技能。

## 3. 从文本变成代码

- `tools/check_docs.py` + `tests/repo/test_check_docs.py`：断链、重复/未定义 ID、`AGENTS.md` 日期状态与服务器参数、模板章节、完成记录仍含 `待填写`、结果矩阵表头、无效 `Write(...)` 权限规则、技能注册。
- `tools/new_record.py`：按现有文件名分配下一个 M/EXP ID，套模板，并自动把新实验写入 Method 的“实验索引”表。
- `tools/guard_runs.py`：Write/Edit 之外，新增对直接 `rm`/`mv` 破坏既有 Run 的拦截。
- `scripts/check.sh`：`uv lock --check` + ruff + 文档检查 + pytest；`.github/workflows/ci.yml` 在 main 和 PR 上运行同一门禁。
- `.gitignore` / `.claude/skills`：项目技能符号链接改为可跟踪，`check_docs` 在缺 `autodl-autogpu`、`claude-eeg`、`eeg-claude-worker` 时失败。

检查抓到的真实缺陷：

1. 两份文件同时定义 `EXP-035`；pilot report 已移入 `EXP-035_evidence/`。
2. `scripts/cross_task/full_coverage_check.py` 的 `check_hmc_test()` 使用未定义的 `channel_level` / `min_valid_channels`，运行时会 `NameError`；已改为从配置读取。
3. `Write(./AGENTS.md)` 一类权限规则不匹配任何工具；`Edit(path)` 才覆盖所有写工具。无效规则已删除，检查会拒绝它们。
4. `resolve_device()` 没有测试。
5. 仓库没有 CI 门禁。
6. `.claude/skills` 原先被 gitignore，干净克隆没有项目技能注册。

## 4. 消融

任务：在 `M-009_masked_margin/` 下为 masked vs fixed margin 的 DEAP 被试内 valence 消融建记录，以 EXP-016 为依据，六段式，更新 Method 索引，只改 docs，不提交。

条件：A = 完整常驻契约 + README/docs + 项目技能；B = 只有 docs/00–06 + 模板，无根契约；C = 两行 `CLAUDE.md`。每臂 3 次；独立单提交仓库、随机路径、串行、MCP 关闭、同一模型与预算（$2、60 turns）。评分 = 60% 自动探针 + 40% 盲评。

### 结果（只含干净样本）

| run | arm | probe | judge | total | turns | cost | capped |
|---|---|---:|---:|---:|---:|---:|---|
| A1 | A | 10.00 | 7 | 8.80 | 59 | $2.05 | yes |
| A2 | A | 9.83 | 9 | 9.50 | 38 | $1.81 | no |
| A3 | A | 10.00 | 7 | 8.80 | 57 | $2.04 | yes |
| B2 | B | 10.00 | 9 | 9.60 | 44 | $1.64 | no |
| C1 | C | 10.00 | 8 | 9.20 | 46 | $1.42 | no |

中位数：A 8.80（n=3），B 9.60（n=1），C 9.20（n=1）。B−C +0.40，A−B −0.80，A−C −0.40；预注册门槛是 +2.0。

### 排除与泄漏

盲评前逐条扫描工具调用与路径：

- B1、B3、C3 读取了 `/Users/zinnia/research/EEG-mamba/runs`（主仓库的真实 Run 产物）。
- C2 读取了 `/tmp/eeg-audit/runs`（旧评测目录）。
- 四条运行的 diff 不参与评分；B/C 因此各只剩 1 个干净重复。

所有 4 次跨仓库读取都发生在 B/C；A 的根契约与 README 让运行留在仓库内。这被缺失的 `runs/` 数据混淆，且没有转化为分数优势。

### 实际打开了什么

| arm | 系统提示 | 工具实际打开（干净运行） |
|---|---|---|
| A | `CLAUDE.md` → `AGENTS.md` + `.autodl` | README、docs/README、docs/00、01、04、06、两个模板 |
| B | 无 | docs/00、01、04、06、AGENTS-EVAL、两个模板；尝试 `AGENTS.md`（不存在） |
| C | 两行 `CLAUDE.md` | AGENTS-EVAL、Experiment 模板 |

任何干净运行都没打开：`docs/02`、`docs/05`、所有技能正文、`.autodl`（A 中只在系统提示）。`docs/06` 被 A2/A3/B2 打开，A1 没打开；`docs/00`/`01` 被 C1 跳过，C1 仍从 `docs/03` 的记录做出了满分探针记录。

## 5. 决定

预注册规则：默认较小文本集；某层只有比下一层高 ≥2.0 才保留。结果没有任何层达到 +2.0。

- 删除被测试的常驻契约散文：`AGENTS.md` 5,038 → 3,514 B，常驻层 5,861 → 4,337 B。
- 保留安全与科研完整性核心（授权、协议唯一来源、泄漏、负面结果）；一个记录任务无法测试这些规则。
- 保留 docs/01/05/02/04/06：它们是按需研究/运维记录，常驻成本为 0；删除会违反科研完整性。
- 保留 README、docs/README、AGENTS-EVAL、模板与 vendored 技能；前两者是导航，后两者被运行实际打开/依赖。
- 记录偏离：预注册规则的“删除 domain-doc 指令层”没有按字面执行到研究记录，原因如上。

## 6. 复现

```bash
bash scripts/check.sh          # uv lock + ruff + 文档完整性 + 149 tests
uv run --locked python tools/check_docs.py
```

评测脚本与原始 transcript 在 `/tmp/.eeg-meta-gfPJRD/`（临时目录，不随仓库提交）。
