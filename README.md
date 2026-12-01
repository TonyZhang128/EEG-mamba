# EEG-mamba

> **核心研究问题：** 在 DEAP 的被试内 5 折协议下，Mamba 与 LSTM 在 EEG 情绪二分类上的性能差异如何？（RQ-001，进行中）

**研究目标：** 在 DEAP 预处理数据（32 被试、32 导 EEG、128 Hz）上建立可复现的 valence/arousal 二分类基线，并在相同数据划分与训练预算下比较 LSTM 与 Mamba。当前阶段仅使用 EEG；外周生理信号的多模态融合留待后续协议版本。

**当前阶段：** BP-001 v2.1 在 v2.0 的 LibEER 风格三路划分与六种 Baseline 上新增 EEG Conformer 与 FAT。v1.1 的 LSTM 结果见 EXP-001 历史部分；文献高分口径的复现与差距分析见 [EXP-003](docs/03_Methods_Experiments/EXP-003_deap_gap_analysis.md)。

## 1. 快速开始

环境：Git、uv、Python **3.10**（记录于 `.python-version`）。依赖声明见 `pyproject.toml`，锁定结果见 `uv.lock`。

```bash
uv sync --locked
uv lock --check
uv run --locked pytest -q
```

Braindecode 1.2.0 与仓库现有 Python 3.10、PyTorch 2.13.0 一并锁定。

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

通过 DEAP 官方渠道申请预处理 MATLAB 数据，将 `s01.mat`–`s32.mat` 放到外部数据根目录。当前工作区已完成下列链接配置，并复用核验后的缓存。新工作区可建立相同布局。

```bash
dataset_root=/Users/zinnia/research/dataset
mkdir -p data "$dataset_root/DEAP/data_preprocessed_matlab" "$dataset_root/DEAP/data_original" "$dataset_root/processed"
ln -s "$dataset_root/DEAP/data_preprocessed_matlab" data/deapdata
ln -s "$dataset_root/DEAP/data_original" data/raw
ln -s "$dataset_root/processed" data/processed
uv run --locked python tools/prepare_deap.py
```

首次构建生成 `data/processed/deap/{X_eeg.npy,y.npy,meta.json,source_sha256.json}`。若已有缓存，可直接运行下列命令。数据来源、版本和许可证见 [DEAP 数据清单](docs/deap_dataset.json)。

### LibEER DEAP Benchmark（BP-001 v2.1）

```bash
# 轻量验证全部配置、两种划分和两种标签
bash scripts/deap.sh --experiment all --smoke

# 正式 LSTM 基线，默认两种划分、两种标签和五个种子
bash scripts/deap.sh --experiment lstm --output-root runs/deap-lstm

# CUDA 同时执行两个独立 Run
bash scripts/deap.sh --experiment eegnet lstm --device cuda --jobs 2 --output-root runs/deap-cuda

# 单个受控配置及验证集候选选择
bash scripts/deap.sh --experiment dgcnn_psd --protocol subject-independent --task valence --seed 42 --variant tuned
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

## 2. 项目结构

```text
project/
├── AGENTS.md / CLAUDE.md / README.md
├── pyproject.toml / uv.lock / .python-version
├── docs/
│   ├── 00_Research_Overview.md
│   ├── 01_Benchmark_Protocol.md          # BP-001 v2.1 与历史协议
│   ├── 02_Related_Work.md
│   ├── 03_Methods_Experiments/
│   │   ├── M-001_lstm/Method.md
│   │   ├── M-002_mamba/Method.md
│   │   └── EXP-001_deap_baselines.md
│   └── 04_Research_Findings.md
├── src/
│   ├── dataset/deap.py                   # 加载、预处理、被试内折划分
│   ├── models/{lstm,mamba}.py
│   ├── modules/selective_scan.py         # 纯 PyTorch 分块 selective scan
│   ├── training/{loop,run}.py
│   ├── evaluation/{metrics,summarize}.py
│   └── utils/{env,seed}.py
├── configs/{deap,lstm,mamba}.yaml
├── scripts/{deap,train,evaluate}.sh
├── data/                                 # 外部数据目录的符号链接
├── tools/prepare_deap.py
├── runs/                                 # 实际运行产物
├── results/                              # 跨运行汇总
├── tests/unit/
└── paper/
```

## 3. 研究约定

- 协议、划分与指标以 [Benchmark Protocol](docs/01_Benchmark_Protocol.md) 为唯一来源；当前 Benchmark 版本为 **BP-001 v2.1**。历史 LSTM/Mamba 实验使用 v1.1。
- 方法与实验记录见 [Methods & Experiments](docs/03_Methods_Experiments/)；研究问题、假设与进度见 [Research Overview](docs/00_Research_Overview.md)。
- 不做测试集调参；标准化器只在训练折拟合；不覆盖历史 Run，不删除失败记录。
- 研究进展与结论只引用真实运行结果；尚未运行的实验不得写成已完成。

## 4. 文档导航

- [科研与工程规则](AGENTS.md)
- [Research Overview](docs/00_Research_Overview.md)
- [Benchmark Protocol](docs/01_Benchmark_Protocol.md)
- [Related Work](docs/02_Related_Work.md)
- [Methods & Experiments](docs/03_Methods_Experiments/)
- [Research Findings](docs/04_Research_Findings.md)
