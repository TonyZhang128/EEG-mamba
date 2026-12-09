# EEG-mamba

> **核心研究问题：** DEAP 被试内 5 折下，Mamba 与 LSTM 在 EEG 情绪二分类上的性能差异如何？（RQ-001）

**研究目标：** 在 DEAP（32 被试、32 导 EEG、128 Hz）上建立可复现的 valence/arousal 二分类基线，并在相同划分与训练预算下比较 LSTM 与 Mamba。当前仅使用 EEG；多模态融合留待后续协议。

**当前 benchmark：** DEAP 与 CHB-MIT、HMC、CUCOVID、BCI 2a/2b、NMT 同级。数据集、任务、划分与指标见 [Benchmark Protocol](docs/01_Benchmark_Protocol.md)；跨数据集结果见 [结果矩阵](docs/06_Results_Matrix.md)；冻结历史见 [archive](docs/archive/)。

## 1. 快速开始

环境：Git、uv、Python 3.10（`.python-version`）。

```bash
uv sync --locked
uv lock --check
uv run --locked pytest -q
```

### 1.1 数据

将 DEAP 官方预处理版 `s01.mat`–`s32.mat` 放到外部数据根目录，建立 `data/` 相对符号链接，再生成缓存与数据集记录。完整目录约定见 [01 §1.4–1.5](docs/01_Benchmark_Protocol.md#14-目录布局与记录文件)。

```bash
dataset_root=/Users/zinnia/research/dataset
ln -sfn ../../dataset/DEAP/data_preprocessed_matlab data/deapdata
ln -sfn ../../dataset/DEAP/data_original data/raw
ln -sfn ../../dataset/processed data/processed
uv run --locked python tools/prepare_deap.py
uv run --locked python tools/build_dataset_records.py
uv run --locked python tools/fetch_eegmamba_weights.py   # 12.7 MB，Git 忽略
```

数据来源、版本与许可证见 [DEAP 数据清单](docs/deap_dataset.json)。

### 1.2 训练与评估

```bash
# 全部配置 smoke
bash scripts/deap.sh --experiment all --smoke

# 正式 LSTM：两种划分 × 两种标签 × 5 seeds
bash scripts/deap.sh --experiment lstm --output-root runs/deap-lstm

# CUDA 并行两个 Run
bash scripts/deap.sh --experiment eegnet lstm --device cuda --jobs 2 --output-root runs/deap-cuda

# 单个受控配置 + 验证集选模
bash scripts/deap.sh --experiment dgcnn_psd --protocol subject-independent --task valence --seed 42 --variant tuned

# 预训练 EEGMamba（整试次 60 s）
bash scripts/deap.sh --experiment eegmamba --protocol subject-dependent --task valence --seed 42

# 聚合
uv run --locked python -m tools.report_deap --runs runs/deap-lstm/*/ --out runs/deap-lstm-report
```

配置见 [configs/deap.yaml](configs/deap.yaml)。每个 Run 保存有效配置、数据 SHA-256、划分、源码快照、模型、预测、曲线和图表。README 不再列 BP-001 v1.1 的历史命令；旧记录见 [EXP-001](docs/03_Methods_Experiments/EXP-001_deap_baselines.md) 与 [协议历史](docs/archive/Protocol_History.md)。

### 1.3 训练设备

`training.device: auto` 依次检测 CUDA、MPS、CPU；命令行 `--device` 优先，显式指定的设备不可用时报错。GPU 训练每次一个进程；按被试并行用 `--device cpu --workers 8`。实际设备写入有效配置和运行日志。

### 1.4 同步与调度

本地 Git 是唯一事实源；服务器是临时执行环境。完整规则见 [工程化配置与运行手册](docs/05_Engineering_Runbook.md)。

```bash
bash scripts/sync_to_server.sh up
bash scripts/sync_to_server.sh data --checksum
bash scripts/sync_to_server.sh down
```

AutoDL 实例参数在 `.autodl/autodl.local.md`（换服务器时只改这里，`CLAUDE.md` 导入）。首次在新机器上从 `.agents/autodl.example.md` 复制并填写。

单节点调度器：

```bash
uv run --locked python -m src.scheduler doctor
uv run --locked python -m src.scheduler submit --name <job> --gpu-count 1 --gpu-mem-mb <mb> --cpu-threads <n> --walltime <s> -- <command>
uv run --locked python -m src.scheduler run
```

调度参数、产物 manifest 与排障见 [05 §5.2/§9](docs/05_Engineering_Runbook.md#52-调度器)。

### 1.5 ClaudeEEG 环境（可选）

`.agents/skills/claude-eeg/` 提供 EEG 工具链验证。准备 PhysioNet EEGMMIDB 1.0.0 的 S001–S003 R04/R08 EDF 与 `SHA256SUMS.txt`：

```bash
uv sync --locked --group claude-eeg
uv run --locked --group claude-eeg python -m tools.claude_eeg_smoke \
  --data-dir data/eegmmidb-1.0.0 --output-root runs
```

## 2. 项目结构

```text
project/
├── AGENTS.md / CLAUDE.md / README.md
├── pyproject.toml / uv.lock / .python-version
├── docs/
│   ├── 00_Research_Overview.md
│   ├── 01_Benchmark_Protocol.md      # 数据集目录 + BP-001/BP-002 当前规则
│   ├── 02_Related_Work.md
│   ├── 03_Methods_Experiments/
│   ├── 04_Research_Findings.md
│   ├── 05_Engineering_Runbook.md     # 服务器、同步、调度
│   ├── 06_Results_Matrix.md          # 跨数据集结果
│   ├── README.md                     # docs 索引与映射
│   ├── archive/                      # 冻结协议与验证记录
│   └── figs/
├── src/
│   ├── dataset/deap.py
│   ├── models/{lstm,mamba,eegmamba}.py
│   ├── modules/selective_scan.py
│   ├── scheduler/
│   ├── training/{loop,run}.py
│   ├── evaluation/{metrics,summarize}.py
│   └── utils/{env,seed}.py
├── configs/{deap,lstm,mamba,scheduler}.yaml
├── scripts/{deap,train,evaluate,scheduler}.sh
├── data/                             # 外部数据目录的符号链接
├── tools/
├── runs/                             # 运行产物
├── results/                          # 跨运行汇总
├── tests/unit/
└── paper/
```

## 3. 研究约定

规则以 [AGENTS.md](AGENTS.md) 为准，README 不重复。协议、划分与指标见 [Benchmark Protocol](docs/01_Benchmark_Protocol.md)；方法与实验记录见 [03](docs/03_Methods_Experiments/)；RQ、假设与进度见 [00](docs/00_Research_Overview.md)。修改规则的验收见 [AGENTS 评审](.agents/AGENTS-EVAL.md)。

## 4. 文档导航

- [科研与工程规则](AGENTS.md)
- [Docs 索引](docs/README.md)
- [Research Overview](docs/00_Research_Overview.md)
- [Benchmark Protocol & Dataset Catalog](docs/01_Benchmark_Protocol.md)
- [Related Work](docs/02_Related_Work.md)
- [Methods & Experiments](docs/03_Methods_Experiments/)
- [Research Findings](docs/04_Research_Findings.md)
- [工程化配置与运行手册](docs/05_Engineering_Runbook.md)
- [结果矩阵](docs/06_Results_Matrix.md)
- [实验结果图表](docs/figs/README.md)
- [归档](docs/archive/)
