# EEG-mamba

**面向 EEG 任务的 benchmark，以及在 benchmark 上解决 challenge 的 Mamba 方法创新。**

**研究定位：** 先建立可复现、防泄漏、口径明确的 EEG 多任务 benchmark，再在这个 benchmark 上检验并创新 Mamba 类方法。重点不是“把 Mamba 套到 EEG 上”，而是先回答“EEG 任务到底难在哪、现有分数是否可信”，再针对暴露出的 challenge 做方法创新。

**核心研究问题：** 在 7 个数据集、8 个分类任务上，(1) 评价口径与数据泄漏能在多大程度上改变模型排名？(2) 在统一 grouped split 与受控训练预算下，selective SSM 相对 LSTM/CNN/Transformer 的收益来自哪个 EEG-specific inductive bias？(3) 哪些收益可以跨数据集复现、哪些只是任务依赖？完整 RQ、假设与状态见 [Research Overview](docs/00_Research_Overview.md)。

**当前阶段：** benchmark 与评价审计优先；方法创新以 benchmark 暴露的 challenge 为输入，不以“替换 backbone”为目标。数据集、任务、划分与指标见 [Benchmark Protocol](docs/01_benchmark/README.md)；跨数据集结果见 [结果矩阵](docs/06_Results_Matrix.md)；评价审计稿在本地 `paper/manuscript`（不跟踪）；冻结历史见 [archive](docs/archive)。

**待解决的 challenge：** 长程依赖、跨通道拓扑、非平稳、低信噪比、小样本；每个 challenge 对应一个可证伪的 EEG-specific Mamba 假设，而不是一个“万能 backbone”。

## 1. 环境、数据与执行

环境由 `uv` 管理，Python 3.10 锁定在 `.python-version`，依赖以 `pyproject.toml` / `uv.lock` 为准。环境构建与依赖同步后，用 `bash scripts/check.sh` 跑全部检查（ruff、文档完整性、pytest）；排障见 [工程手册](docs/05_Engineering_Runbook.md)。

### 1.1 数据

项目通过 `data/` 中的相对符号链接访问外部数据和缓存。多数据集的 `store/` 保存 A0 波形，`preprocessed/` 保存候选窗、掩码和特征；DEAP 使用 MATLAB 预处理波形的独立缓存。数据集清单、任务、划分、通道、采样率与许可证以 [数据集](docs/01_benchmark/01_datasets.md) 和 `dataset/catalog.csv` 为准；DEAP 的来源与 EULA 另见 [数据清单](docs/deap_dataset.json)。

### 1.2 训练与评估

DEAP 的入口在 `scripts/emotion/deap.sh`，配置在 `configs/emotion/deap.yaml`；多数据集入口是 `scripts/cross_task/multidataset_*.py`，每个数据集对应 `configs/<task>/<dataset_id>.yaml`（映射见 `src/common/preprocess/config.py` 的 `DATASET_CONFIGS`）。通用入口为 `scripts/emotion/train.sh` 与 `scripts/evaluate.sh`。所有实验按 [Benchmark Protocol](docs/01_benchmark/README.md) 的划分与指标运行；每次执行分配新的 Run ID，产物写入 `runs/<run_id>/` 或 `<dataset_id>/runs/<run_id>/`，包含有效配置、数据与源码快照、划分、种子、日志、预测和指标。跨运行汇总写入 `results/`。历史命令与旧协议记录见 [EXP-001](docs/03_Methods_Experiments/emotion/EXP-001_deap_baselines.md) 与 [协议历史](docs/archive/Protocol_History.md)。

### 1.3 训练设备

`training.device: auto` 依次检测 CUDA、MPS、CPU；命令行 `--device` 优先，显式指定的设备不可用时报错。GPU 训练每次一个进程；按被试并行用 `--device cpu --workers 8`。实际设备写入有效配置和运行日志。

### 1.4 同步与调度

本地 Git 是唯一事实源；服务器是临时执行环境，同步由 `scripts/sync_to_server.sh` 完成，回传按 Run ID 与产物白名单校验。完整规则见 [工程化配置与运行手册](docs/05_Engineering_Runbook.md)。AutoDL 实例参数在 `.autodl/autodl.local.md`（换服务器时只改这里，`CLAUDE.md` 导入）；首次在新机器上从 `.agents/autodl.example.md` 复制并填写。单节点调度器入口为 `python -m src.common.scheduler`，调度参数、产物 manifest 与排障见 [05 §5.2/§9](docs/05_Engineering_Runbook.md#52-调度器)。

### 1.5 ClaudeEEG 环境（可选）

`.agents/skills/claude-eeg/` 提供可选的 EEG 工具链验证，依赖 `claude-eeg` dependency group，输入为 PhysioNet EEGMMIDB 1.0.0 的 S001–S003 R04/R08 EDF 与 `SHA256SUMS.txt`；入口为 `tools.claude_eeg_smoke`。该验证不进入 benchmark 主矩阵。

## 2. 项目结构

```text
project/
├── AGENTS.md / CLAUDE.md / README.md
├── pyproject.toml / uv.lock / .python-version
├── docs/
│   ├── 00_Research_Overview.md
│   ├── 01_benchmark/                # 数据集、划分与预处理、任务协议、基线
│   ├── 02_Related_Work.md
│   ├── 03_Methods_Experiments/
│   │   ├── emotion/                  # DEAP 方法与实验记录
│   │   ├── seizure/                  # CHB-MIT 实验记录
│   │   ├── sleep/                    # HMC 实验记录
│   │   ├── motor_imagery/            # BCI 2a/2b 实验记录
│   │   └── clinical_binary/          # CUCOVID/NMT 实验记录
│   ├── 04_Research_Findings.md
│   ├── 05_Engineering_Runbook.md     # 服务器、同步、调度
│   ├── 06_Results_Matrix.md          # 跨数据集结果
│   ├── README.md                     # docs 索引与映射
│   ├── archive/                      # 冻结协议与验证记录
│   └── figs/
├── src/
│   ├── common/                       # 共享：preprocess / features / baselines / models / modules / scheduler / utils
│   ├── tasks/
│   │   ├── emotion/                  # DEAP dataset / models / training / evaluation
│   │   ├── seizure/loaders/
│   │   ├── sleep/loaders/
│   │   ├── motor_imagery/loaders/
│   │   └── clinical_binary/loaders/
│   └── registry.py                   # 数据集 adapter 注册表
├── configs/
│   ├── emotion/ | seizure/ | sleep/ | motor_imagery/ | clinical_binary/
│   └── cross_task/ | infra/
├── scripts/
│   ├── check.sh / evaluate.sh / scheduler.sh / sync_to_server.sh / tensorboard.sh
│   ├── emotion/ | seizure/ | sleep/ | motor_imagery/ | clinical_binary/
│   └── cross_task/
├── tools/
│   ├── check_docs.py / check_benchmark_doc.py / build_dataset_records.py / build_results_matrix.py / new_record.py / guard_runs.py / sync_server.py
│   ├── emotion/
│   └── cross_task/
├── tests/
│   ├── tasks/emotion/ | cross_task/ | repo/ | infra/ | common/
├── data/                             # 外部数据目录的符号链接
├── runs/                             # 运行产物
├── results/                          # 跨运行汇总
└── paper/                            # 本地稿件，不跟踪
```

## 3. 研究约定

规则以 [AGENTS.md](AGENTS.md) 为准，README 不重复。研究主线是 benchmark → challenge → method innovation；不以单点 SOTA 数字为目标。协议、划分与指标见 [Benchmark Protocol](docs/01_benchmark/README.md)；方法与实验记录见 [03](docs/03_Methods_Experiments)；RQ、假设与进度见 [00](docs/00_Research_Overview.md)。修改规则的验收见 [AGENTS 评审](.agents/AGENTS-EVAL.md)。

## 4. 文档导航

- [科研与工程规则](AGENTS.md)
- [Docs 索引](docs/README.md)
- [Research Overview](docs/00_Research_Overview.md)
- [Benchmark Protocol & Dataset Catalog](docs/01_benchmark/README.md)
- [Related Work](docs/02_Related_Work.md)
- [Methods & Experiments](docs/03_Methods_Experiments)
- [Research Findings](docs/04_Research_Findings.md)
- [工程化配置与运行手册](docs/05_Engineering_Runbook.md)
- [结果矩阵](docs/06_Results_Matrix.md)
- [实验结果图表](docs/figs/README.md)
- [归档](docs/archive)
