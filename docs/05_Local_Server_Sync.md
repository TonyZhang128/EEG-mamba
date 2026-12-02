# 本地与服务器同步规则

状态：已建立，2026-12-02。关联：[AGENTS.md](../AGENTS.md) 的 Run 产物同步要求、[README](../README.md)、`## AutoDL` 段。

## 1. 原则

本地 Git 工作区是**唯一事实源（single source of truth）**；AutoDL 实例是**不可变（immutable）临时执行环境**。服务器只保留运行必需的输入和尚未回传的产物，不承担长期存储。

- **数据就近计算（data locality）**：DEAP 缓存约 1.3 GB，放服务器数据盘，实验只读，不反复上传。
- **产物可追溯（provenance）**：每个 Run 记录代码 commit、dirty 状态、配置、数据指纹、划分和源码快照。
- **环境靠重建，不靠拷贝**：服务器不接收 `.venv`，只按 `uv.lock` 重建。
- **权重不默认回传**：`.pt` / `.pth` / `.ckpt` 留在服务器，本地只保留 `weights.json` 指针。
- **不删除、不覆盖**：同步不使用 `rsync --delete`；Run 目录一经产生即不可覆盖。

## 2. 目录布局

| 内容 | 本地 | 服务器 |
| --- | --- | --- |
| 代码 | 仓库根目录 | `/root/autodl-tmp/eeg-mamba`（无 `.git`） |
| 环境 | `.venv`（不上传） | `/root/autodl-tmp/eeg-mamba/.venv`（`uv sync --locked` 重建） |
| DEAP 缓存 | `data/processed/deap`（符号链接） | `/root/autodl-tmp/eeg-mamba/data/processed/deap`（真实目录） |
| EEGMamba 权重 | `data/pretrained/eegmamba` | 同路径 |
| Run 产物 | `runs/<run-id>/` | `runs/<run-id>/`（只读镜像，不二次编辑） |
| 汇总报告 | `results/` | `results/` |

服务器上的 `data/processed` 是只读输入区；`runs/` 与 `results/` 是可写产物区。代码进入服务器后不应手动修改。

## 3. 上行：只传运行必需

`bash scripts/sync_to_server.sh up` 上传：

| 上传 | 说明 |
| --- | --- |
| `src/`、`scripts/`、`configs/`、`tools/`、`tests/` | 源码与入口 |
| `pyproject.toml`、`uv.lock`、`.python-version` | 环境重建依据 |
| `.source-state.json` | 本地 commit / dirty / manifest 指纹，见第 6 节 |

不上传：`.git/`、`docs/`、`paper/`、`.agents/`、`.claude/`、历史 `runs/`、`results/`、`.venv/`、`__pycache__/`、日志、密钥、`.env`、原始 `.mat` 数据。

`bash scripts/sync_to_server.sh data --checksum` 上传：

| 上传 | 大小 | 说明 |
| --- | --- | --- |
| `data/processed/deap/` | 约 1.3 GB | 含 `X_eeg.npy`、`y.npy`、`meta.json`、`source_sha256.json`、`fat/` |
| `data/pretrained/eegmamba/` | 12.7 MB | 发布 checkpoint，SHA-256 `b452bb29…916f4fe` |

`data/raw/` 与 `data/deapdata/` 只有重建缓存时才需要，默认不上传。

## 4. 下行：只回传 Run 记录

`bash scripts/sync_to_server.sh down [--run <run-id>]` 按以下白名单回传：

| 回传 | 示例 |
| --- | --- |
| 配置与元数据 | `config.yaml`、`config.json`、`env.json`、`data.json`、`splits.json`、`selection.json` |
| 指标与预测 | `summary.json`、`test_metrics.json`、`history*.csv`、`trial_predictions.csv`、`window_predictions.csv` |
| 日志与源码快照 | `run.log`、`source.tar.gz` |
| 小文件产物 | `figures/*.png`、`standardizer.npz` |
| 汇总报告 | `results/` 下的报告与小图 |

**不回传**：`model.pt`、`*.pth`、`*.ckpt`、`tensorboards/`、`*.npy`、除 `standardizer.npz` 外的 `*.npz`。

每台实例的权重留在服务器 `runs/<run-id>/`；`down` 会为每个 Run 写本地 `runs/<run-id>/weights.json`，记录远程路径、字节数和 SHA-256。需要某个权重时单独拉取，不进入默认同步。

## 5. 命令

```bash
# 上行：源码 + provenance 侧车文件
bash scripts/sync_to_server.sh up --dry-run
bash scripts/sync_to_server.sh up

# 上行：数据与权重（首次建议 --checksum）
bash scripts/sync_to_server.sh data --dry-run
bash scripts/sync_to_server.sh data --checksum

# 校验
bash scripts/sync_to_server.sh verify --scope code
bash scripts/sync_to_server.sh verify --scope data

# 下行：全部新 Run，或指定 Run
bash scripts/sync_to_server.sh down
bash scripts/sync_to_server.sh down --run 20261202-124635_eegmamba_subject-dependent_valence_s42_baseline_smoke_12031823
bash scripts/sync_to_server.sh verify --scope run --run <run-id>
```

`--run` 接受 Run ID，也接受 `<output-root>/<run-id>`。只给 ID 时会在 `runs/` 下一层内查找，因此 `--output-root runs/deap-lstm` 产生的 Run 也能回传；本地统一落到 `runs/<run-id>/`。

脚本先从 `CLAUDE.md` 的 `## AutoDL` 段读取 `instance_id`、`ssh_alias`、`data_dir`，再调用 `ctl check` 核对实例主机名，之后才执行 `rsync`。使用 `rsync` 而不是 `ctl push/pull` 的原因是后者不支持 include/exclude 白名单和增量校验。

## 6. 无 `.git` 的 provenance

服务器不接收 `.git`，但 `src/utils/env.py` 的 Run 记录需要 commit 与源码快照：

1. `up` 在本地生成 `.source-state.json`：`commit`、`branch`、`dirty`、`dirty_files`、`source_paths`、`generated_at`、`manifest_sha256`。
2. 该文件上传到服务器仓库根目录。
3. `git_state()` 在 `git rev-parse HEAD` 失败时读取侧车文件，写入 `env.json` 的 `commit`、`dirty` 和 `source_state`。
4. `snapshot_source()` 在 `git ls-files` 失败时改为遍历 `src/`、`scripts/`、`configs/`、`tools/`、`pyproject.toml`、`uv.lock`、`.python-version`，并把 `.source-state.json` 一并打进每个 Run 的 `source.tar.gz`。

因此服务器上的 Run 仍然能回答“这次运行对应本地哪个 commit、是否 dirty、源码是什么”。代价是：**服务器上的代码不能手改**；一旦手改，侧车文件与快照都会失真。

## 7. 第一次在服务器上建环境

当前 `## AutoDL` 的 `env_setup` 指向 conda base（Python 3.8.10），与仓库要求的 Python 3.10 不符。服务器环境按以下步骤重建（只用锁文件，不上传 `.venv`）：

```bash
cd /root/autodl-tmp/eeg-mamba
conda create -y -n eegmamba python=3.10
source /root/miniconda3/etc/profile.d/conda.sh && conda activate eegmamba
pip install uv -i https://pypi.tuna.tsinghua.edu.cn/simple
uv sync --locked --python /root/miniconda3/envs/eegmamba/bin/python
```

`uv sync --locked` 必须使用默认的 `pypi.org` 索引：`uv.lock` 记录了 `braindecode` 等包的来源是 `https://pypi.org/simple`，把 `UV_DEFAULT_INDEX` 改成镜像会报 “the index for locked package is no longer configured”。2026-12-02 实测该实例访问 PyPI 约 1.2 MB/s，可以完成安装。

如果 PyPI 太慢，改用锁文件导出的 requirements（不修改 `uv.lock`）：

```bash
# 本地
uv export --locked --no-emit-project --output-file requirements.txt
# 上传后，在服务器 .venv 中
uv pip sync requirements.txt --require-hashes \
  --default-index https://pypi.tuna.tsinghua.edu.cn/simple
```

之后 `uv run --locked` 只校验并使用已填充的 `.venv`，不再从镜像解析包。

2026-12-02 实测结果：`/root/autodl-tmp/eeg-mamba/.venv` 约 5.0 GB，Python 3.10.22，torch 2.13.0+cu130，braindecode 1.2.0；`uv run --locked` 可直接运行。服务器上 9 个非数据测试通过，2 个需要 checkpoint 的测试待数据上传完成后复跑。

建好后把 `## AutoDL` 的 `env_setup` 改成：

```text
env_setup: cd /root/autodl-tmp/eeg-mamba && source .venv/bin/activate
```

并移除该段的 `TODO`。若 `uv sync --locked` 因镜像缺包失败，先在本地用 `uv export --locked` 生成带哈希的 requirements，再按 README 的服务器安装步骤执行。

## 8. 运行与回传规则

1. 服务器上的实验必须从 `/root/autodl-tmp/eeg-mamba` 启动，使用 `uv run --locked` 或已激活的 `.venv`。
2. 每个 Run 产生独立 Run ID；本地与服务器都不得覆盖历史 Run。
3. 一批实验结束后立即 `down`，逐个 Run 运行 `verify --scope run`。权重不回传，但 `weights.json` 必须落地。
4. 服务器不是备份：AutoDL 连续关机 15 天后释放实例并清空数据。释放前必须确认所有 `summary.json` 已本地存在。
5. 数据盘只放 `/root/autodl-tmp`；不要往系统盘写数据集或 Run 产物。
6. 无卡模式只有 0.5 核 / 2 GB 内存，无法在 1.26 GB DEAP 缓存上训练；无卡只用于传数据、建环境和轻量脚本，实验必须切到有卡模式。
   - 2026-12-02 实测：无卡 CPU smoke（EEGMamba、frozen、s01、2 epoch）在写出 `standardizer.npz` 后约 100 s 被 SIGKILL（rc=137），未进入第一个 epoch。已回传 `runs/20261202-144047_..._a179c2d7/` 的 8 个记录文件并通过 SHA-256 校验；该 Run 作为失败记录保留。
7. 控制台定时关机与空闲关机的设置见 `## AutoDL` 段；长任务启动前检查是否会跑过关机时刻。

## 9. 待办

- 切到有卡模式后，先跑一次正式 smoke，再启动 EXP-004 的正式网格。
- 当前守护进程的 `env_setup` 仍是 arm 时写入的 conda base；`## AutoDL` 已更新为 `.venv`，但需要重新 arm 才会对 `ctl run` 生效。在此之前的服务器任务应显式 `source .venv/bin/activate`。
- 决定是否偶尔拉回小模型权重；当前默认不拉。

已完成（2026-12-02）：代码上行与校验（99 文件）、DEAP 缓存与权重上行（1.29 GiB、5 个关键文件 SHA-256 一致）、服务器 Python 3.10 环境、无 `.git` provenance、checkpoint 单元测试（5 项通过）、失败 Run 的回传与校验。
