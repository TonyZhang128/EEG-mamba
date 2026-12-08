# EEG-mamba

> **核心研究问题：** 在 DEAP 的被试内 5 折协议下，Mamba 与 LSTM 在 EEG 情绪二分类上的性能差异如何？（RQ-001，进行中）

**研究目标：** 在 DEAP 预处理数据（32 被试、32 导 EEG、128 Hz）上建立可复现的 valence/arousal 二分类基线，并在相同数据划分与训练预算下比较 LSTM 与 Mamba。当前阶段仅使用 EEG；外周生理信号的多模态融合留待后续协议版本。

**多数据集方向：** DEAP 与 CHB-MIT、HMC、CUCOVID、BCI 2a/2b、NMT 同属当前 benchmark，地位相同；统一状态、目录布局与记录文件见 [数据集目录](docs/07_Datasets.md)，跨数据集结果见 [结果矩阵](docs/08_Results_Matrix.md)。

**当前阶段：** BP-001 v2.2 在 v2.1 的 EEG Conformer 与 FAT 之上新增预训练 EEGMamba 基线（整试次输入、发布权重）。v1.1 的 LSTM 结果见 EXP-001 历史部分；文献高分口径的复现与差距分析见 [EXP-003](docs/03_Methods_Experiments/EXP-003_deap_gap_analysis.md)；EEGMamba 的移植与实验状态见 [EXP-004](docs/03_Methods_Experiments/EXP-004_eegmamba_baseline.md)。

**数据集与结果：** 数据集现状、目录布局和每数据集记录见 [数据集目录](docs/07_Datasets.md)；跨数据集经典基线（LinearSVC/SVM）结果见 [结果矩阵](docs/08_Results_Matrix.md)。这两份文档是正式状态入口，协议文档只保留规则。

## 1. 快速开始

环境：Git、uv、Python **3.10**（记录于 `.python-version`）。依赖声明见 `pyproject.toml`，锁定结果见 `uv.lock`。

```bash
uv sync --locked
uv lock --check
uv run --locked pytest -q
```

Braindecode 1.2.0 与仓库现有 Python 3.10、PyTorch 2.13.0 一并锁定。

### ClaudeEEG 分析环境

本地 Skill 位于 `.agents/skills/claude-eeg/`，来源为 [ClaudeEEG 固定提交](https://github.com/Krish-mal15/ClaudeEEG/tree/d87361259a2d02eb138a03031779dbefa2491ecc)。用项目 `.venv` 安装上游 README 列出的 EEG 工具包：

```bash
uv sync --locked --group claude-eeg
```

[PhysioNet EEGMMIDB 1.0.0](https://physionet.org/content/eegmmidb/1.0.0/) 的公开数据可用于验证 MNE 预处理、Welch PSD 和 Braindecode EEGNet 训练与推理。将 `S001`–`S003` 的 `R04` 和 `R08` EDF 文件及官方 `SHA256SUMS.txt` 放在 `data/eegmmidb-1.0.0/` 后，从项目根目录运行：

```bash
uv run --locked --group claude-eeg python -m tools.claude_eeg_smoke \
  --data-dir data/eegmmidb-1.0.0 --output-root runs
```

每次运行会创建单独的 `claude-eeg-smoke-*` 目录。这是运动想象的环境验证，当前 DEAP Benchmark 使用 BP-001 v2.2。

### 训练设备

两个入口都使用配置中的 `training.device: auto`，依次检测 CUDA、MPS 和 CPU。Apple Silicon Mac 使用 MPS，有 NVIDIA GPU 的 Linux 服务器使用 CUDA。命令行的 `--device` 优先；显式指定的 GPU 不可用时会报错。可用 `--device cuda:0` 选择指定的 CUDA 设备。

```bash
# Apple Silicon Mac
bash scripts/deap.sh --device mps --experiment lstm --protocol subject-dependent --task valence --smoke

# NVIDIA Linux
bash scripts/deap.sh --device cuda --experiment lstm --protocol subject-dependent --task valence --smoke
```

`scripts/train.sh` 同样支持 `--device mps` 和 `--device cuda`。GPU 训练每次使用一个进程。按被试多进程并行时使用 `--device cpu --workers 8`。Smoke Test 沿用所选设备，实际设备写入有效配置和运行日志。

### Linux 服务器通过国内镜像安装

服务器具备 uv 和 Python 3.10 后，从仓库根目录执行以下命令。依赖版本和 SHA-256 均来自 `uv.lock`，下载使用阿里云 PyPI 镜像。

```bash
test -x .venv/bin/python || uv venv --python 3.10
requirements_file=$(mktemp)
uv export --locked --no-emit-project --output-file "$requirements_file"
uv pip sync --require-hashes --default-index https://mirrors.aliyun.com/pypi/simple/ "$requirements_file"
```

### 数据准备

通过 DEAP 官方渠道申请预处理 MATLAB 数据，将 `s01.mat`–`s32.mat` 放到外部数据根目录。当前工作区已完成下列链接配置，并复用核验后的缓存。新工作区可建立相同布局。数据集根目录、每数据集 `dataset_description.json`、`manifest.csv` 与 `README.md` 的约定见 [数据集目录](docs/07_Datasets.md)；项目 `data/` 下只放相对符号链接。

```bash
dataset_root=/Users/zinnia/research/dataset
mkdir -p data "$dataset_root/DEAP/data_preprocessed_matlab" "$dataset_root/DEAP/data_original" "$dataset_root/processed"
# 相对链接，避免把 U 盘挂载路径写死；从项目根目录执行。
ln -sfn ../../dataset/DEAP/data_preprocessed_matlab data/deapdata
ln -sfn ../../dataset/DEAP/data_original data/raw
ln -sfn ../../dataset/processed data/processed
uv run --locked python tools/prepare_deap.py
# 七个 benchmark 数据集的目录、catalog.csv、manifest.csv 与 data/ 链接
uv run --locked python tools/build_dataset_records.py
```

首次构建生成 `data/processed/deap/{X_eeg.npy,y.npy,meta.json,source_sha256.json}`。若已有缓存，可直接运行下列命令。数据来源、版本和许可证见 [DEAP 数据清单](docs/deap_dataset.json)。

EEGMamba 基线需要发布权重（12.7 MB，Git 忽略）。下载并校验 SHA-256：

```bash
uv run --locked python tools/fetch_eegmamba_weights.py
```

### 同步到 AutoDL

本地 Git 是唯一事实源；服务器只接收源码、锁文件、数据、权重和运行所需的配置。上行与下行规则见 [本地与服务器同步规则](docs/05_Local_Server_Sync.md)。

```bash
bash scripts/sync_to_server.sh up                 # 源码 + provenance 侧车文件
bash scripts/sync_to_server.sh data --checksum    # DEAP 缓存 + EEGMamba 权重（首次）
bash scripts/sync_to_server.sh down               # 回传 Run 记录，不含权重
```

### LibEER DEAP Benchmark（BP-001 v2.2）

```bash
# 轻量验证全部配置、两种划分和两种标签
bash scripts/deap.sh --experiment all --smoke

# 正式 LSTM 基线，默认两种划分、两种标签和五个种子
bash scripts/deap.sh --experiment lstm --output-root runs/deap-lstm

# CUDA 同时执行两个独立 Run
bash scripts/deap.sh --experiment eegnet lstm --device cuda --jobs 2 --output-root runs/deap-cuda

# 单个受控配置及验证集候选选择
bash scripts/deap.sh --experiment dgcnn_psd --protocol subject-independent --task valence --seed 42 --variant tuned

# 预训练 EEGMamba（整试次 60 s，需先下载权重）
bash scripts/deap.sh --experiment eegmamba --protocol subject-dependent --task valence --seed 42
```

默认从 [configs/deap.yaml](configs/deap.yaml) 读取数据协议、训练和各模型超参数。聚合时提供已完成的 Run 目录。默认聚合正式运行；聚合 Smoke Test 时加 `--smoke`。

`--jobs` 默认是 1。CUDA 有足够可用显存时，每个进程将归一化后的训练和验证窗口分别缓存到 GPU，并在各自的 Run 目录写入结果。

```bash
uv run --locked python -m tools.report_deap --runs runs/deap-lstm/*/ --out runs/deap-lstm-report
```

每次 Run 保存有效配置、数据 SHA-256、划分、源码快照、模型、预测、验证曲线和测试图。外部数据链接与运行产物由 Git 忽略。正式运行预计成本和结果状态见 [EXP-001](docs/03_Methods_Experiments/EXP-001_deap_baselines.md)。

### 历史 LSTM/Mamba 实验（BP-001 v1.1）

```bash
# smoke：2 被试 × 2 折 × 3 epoch
bash scripts/train.sh --config configs/lstm.yaml --smoke
bash scripts/train.sh --config configs/mamba.yaml --smoke

# 正式运行（示例：8 个 CPU worker，按被试并行）
bash scripts/train.sh --config configs/mamba.yaml --device cpu --workers 8 --tag formal
bash scripts/train.sh --config configs/lstm.yaml --device cpu --workers 8 --tag formal

# 汇总与配对统计（默认只纳入 32 被试、5 折的完整 run）
bash scripts/evaluate.sh --min-subjects 32

# TensorBoard：查看单个 run 或全部 runs
bash scripts/tensorboard.sh runs/<run-id>/tensorboards
bash scripts/tensorboard.sh runs
```

每次运行写入 `runs/<run-id>/`，包括配置、环境、数据校验值、源码快照、日志、折指标及其试次索引，以及 `tensorboards/<subject>/`。跨运行汇总写入 `results/`。TensorBoard 记录每个 fold 的 `train_loss` 与最终 `test_loss/test_macro_f1/test_accuracy/test_roc_auc`。

### GPU 作业调度器（单节点）

`src/scheduler` 提供一个持久队列 + 资源感知调度器：每个 job 声明 `gpu_mem_mb`、`cpu_threads` 和 `walltime`，调度器按 LPT + backfill + best-fit packing 分配 GPU/CPU 槽位，并记录 GPU 遥测与产物 SHA-256。配置见 `configs/scheduler.yaml`；`gpus: auto` 通过 `nvidia-smi` 探测，MPS/MIG 显式配置。

```bash
# 检查 CPU/GPU、MPS、DCGM 与绑核支持
uv run --locked python -m src.scheduler doctor

# 入队。-- 之后是实际命令；SCHEDULER_OUTPUT_DIR 由调度器注入
uv run --locked python -m src.scheduler submit \
  --name eegmamba-s42 --batch exp-004 \
  --gpu-count 1 --gpu-mem-mb 16000 --cpu-threads 4 --walltime 3600 \
  -- bash scripts/deap.sh --experiment eegmamba --protocol subject-dependent \
     --task valence --seed 42 --device cuda --output-root '$SCHEDULER_OUTPUT_DIR'

# 常驻调度；或 --drain 处理到队列为空后退出
uv run --locked python -m src.scheduler run
uv run --locked python -m src.scheduler run --drain

# 控制平面：状态、日志、makespan/JCT、工作负载刻画、产物校验
uv run --locked python -m src.scheduler status --json
uv run --locked python -m src.scheduler logs <job-id>
uv run --locked python -m src.scheduler stats --batch exp-004 --json
uv run --locked python -m src.scheduler report --batch exp-004 --json
uv run --locked python -m src.scheduler manifest <job-id>
uv run --locked python -m src.scheduler verify <manifest.json> <root>
```

每个 attempt 写入 `<state_dir>/jobs/<job-id>/attempt-N/`：`stdout.log`、`stderr.log`、`metrics.json`、`gpu_samples.csv`、`job.json` 和 `manifest.json`。`$SCHEDULER_OUTPUT_DIR`、`$SCHEDULER_JOB_DIR`、`$SCHEDULER_JOB_ID` 由调度器展开，命令里要用单引号包住，避免本地 shell 先展开为空。MPS 需要先启动 `nvidia-cuda-mps-server`；MIG 实例在配置中作为独立设备列出。真实 GPU 并发、MPS 与 `deap_run.py` 入口已在 RTX 4090 上验证，记录见 [调度器文档](docs/06_Scheduler.md#6-验证记录)。

## 2. 项目结构

```text
project/
├── AGENTS.md / CLAUDE.md / README.md
├── pyproject.toml / uv.lock / .python-version
├── docs/
│   ├── 00_Research_Overview.md
│   ├── 01_Benchmark_Protocol.md          # BP-001 v2.2 与历史协议
│   ├── 02_Related_Work.md
│   ├── 03_Methods_Experiments/
│   │   ├── M-001_lstm/Method.md
│   │   ├── M-002_mamba/Method.md
│   │   └── EXP-001_deap_baselines.md
│   ├── 04_Research_Findings.md
│   └── figs/                            # 随 Git 分发的实验展示图
├── src/
│   ├── dataset/deap.py                   # 加载、预处理、被试内折划分
│   ├── models/{lstm,mamba,eegmamba}.py
│   ├── modules/selective_scan.py         # 纯 PyTorch 分块 selective scan
│   ├── scheduler/                        # 单节点 GPU 作业调度器
│   ├── training/{loop,run}.py
│   ├── evaluation/{metrics,summarize}.py
│   └── utils/{env,seed}.py
├── configs/{deap,lstm,mamba,scheduler}.yaml
├── scripts/{deap,train,evaluate,scheduler}.sh
├── data/                                 # 外部数据目录的符号链接
├── tools/prepare_deap.py
├── runs/                                 # 实际运行产物
├── results/                              # 跨运行汇总
├── tests/unit/
└── paper/
```

## 3. 研究约定

- 协议、划分与指标以 [Benchmark Protocol](docs/01_Benchmark_Protocol.md) 为唯一来源；当前 Benchmark 版本为 **BP-001 v2.2**。历史 LSTM/Mamba 实验使用 v1.1。
- 方法与实验记录见 [Methods & Experiments](docs/03_Methods_Experiments/)；研究问题、假设与进度见 [Research Overview](docs/00_Research_Overview.md)。
- 不做测试集调参；标准化器只在训练折拟合；不覆盖历史 Run，不删除失败记录。
- 研究进展与结论只引用真实运行结果；尚未运行的实验不得写成已完成。

## 4. 文档导航

- [科研与工程规则](AGENTS.md)
- [Research Overview](docs/00_Research_Overview.md)
- [Benchmark Protocol](docs/01_Benchmark_Protocol.md)
- [Related Work](docs/02_Related_Work.md)
- [Methods & Experiments](docs/03_Methods_Experiments/)
- [实验结果图表](docs/figs/README.md)
- [Research Findings](docs/04_Research_Findings.md)
- [本地与服务器同步规则](docs/05_Local_Server_Sync.md)
- [单节点 GPU 作业调度器](docs/06_Scheduler.md)
