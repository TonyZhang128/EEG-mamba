# EEG-mamba

> **核心研究问题：** 在 DEAP 的被试内 5 折协议下，Mamba 与 LSTM 在 EEG 情绪二分类上的性能差异如何？（RQ-001，进行中）

**研究目标：** 在 DEAP 预处理数据（32 被试、32 导 EEG、128 Hz）上建立可复现的 valence/arousal 二分类基线，并在相同数据划分与训练预算下比较 LSTM 与 Mamba。当前阶段仅使用 EEG；外周生理信号的多模态融合留待后续协议版本。

**当前阶段：** 数据管线、LSTM/Mamba、训练与评估代码已实现并通过单测与 smoke；尚无正式实验结论。

## 1. 快速开始

环境：Git、uv、Python **3.10**（记录于 `.python-version`）。依赖声明见 `pyproject.toml`，锁定结果见 `uv.lock`。

```bash
uv sync --locked
uv lock --check
uv run --locked pytest -q
```

本项目的 Python 与 PyTorch 版本由 uv 缓存中的 torch 2.13.0（cp310 ABI）决定；若本机缓存不可复用，`uv sync --locked` 会联网补齐。

### 数据准备

原始 DEAP 预处理版 `.mat` 放在 `data/deapdata/`（`s01.mat`–`s32.mat`，不提交）。首次运行前生成 float32 缓存：

```bash
uv run --locked python tools/prepare_deap.py
```

输出 `data/processed/deap/`：`X_eeg.npy`、`y.npy`、`meta.json`、`source_sha256.json`。数据来源、通道、标签与校验值记录在 `data/dataset.json`。

### 训练与评估

```bash
# smoke：2 被试 × 2 折 × 3 epoch
bash scripts/train.sh --config configs/lstm.yaml --smoke
bash scripts/train.sh --config configs/mamba.yaml --smoke

# 正式运行（示例：8 个 CPU worker，按被试并行）
bash scripts/train.sh --config configs/mamba.yaml --workers 8 --tag formal
bash scripts/train.sh --config configs/lstm.yaml --workers 8 --tag formal

# 汇总与配对统计（默认只纳入 32 被试、5 折的完整 run）
bash scripts/evaluate.sh --min-subjects 32

# TensorBoard：查看单个 run 或全部 runs
bash scripts/tensorboard.sh runs/<run-id>/tensorboards
bash scripts/tensorboard.sh runs
```

每次运行写入 `runs/<run-id>/`（config、env、run.log、metrics.jsonl、history.jsonl、summary.json、`tensorboards/<subject>/`）；跨运行汇总写入 `results/`。TensorBoard 记录每个 fold 的 `train_loss` 与最终 `test_loss/test_macro_f1/test_accuracy/test_roc_auc`。多 worker 模式下 worker 使用 CPU，避免共享 MPS。

## 2. 项目结构

```text
project/
├── AGENTS.md / CLAUDE.md / README.md
├── pyproject.toml / uv.lock / .python-version
├── docs/
│   ├── 00_Research_Overview.md
│   ├── 01_Benchmark_Protocol.md          # BP-001 v1.1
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
├── configs/{lstm,mamba}.yaml
├── scripts/{train,evaluate}.sh
├── data/                                 # deapdata/ 与 processed/ 均不提交
├── tools/prepare_deap.py
├── runs/                                 # 实际运行产物
├── results/                              # 跨运行汇总
├── tests/unit/
└── paper/
```

## 3. 研究约定

- 协议、划分与指标以 [Benchmark Protocol](docs/01_Benchmark_Protocol.md) 为唯一来源；当前版本 **BP-001 v1.1**。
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
