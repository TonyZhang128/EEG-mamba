# 工程化配置与运行手册（Engineering Runbook）

状态：2026-12-09 由 `05_Local_Server_Sync.md` 与 `06_Scheduler.md` 合并。面向操作者：本地 Git 是唯一事实源；AutoDL 实例是临时执行环境；单节点 GPU 调度器在同一台服务器上排队执行 Run。历史调度器验证记录见 [archive/scheduler_validation.md](archive/scheduler_validation.md)。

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

上传数据集前，先到 `/root/autodl-fs`（AutoDL 文件存储挂载点）查看是否已有挂载的数据集；已有则只读复用，不重复上传。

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

**不回传**：默认不同步 `model.pt`、`*.pth`、`*.ckpt`、`tensorboards/`、`*.npy`、除 `standardizer.npz` 外的 `*.npz`。

**只保留 best 权重**：确需同步权重时，每个 Run 只同步验证集最优（best）checkpoint；中间 step/epoch checkpoint 和非最优权重不同步，留在服务器。

每台实例的权重留在服务器 `runs/<run-id>/`；`down` 会为每个 Run 写本地 `runs/<run-id>/weights.json`，记录远程路径、字节数和 SHA-256。需要某个权重时单独拉取，不进入默认同步。

## 5. 命令

### 5.1 同步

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

脚本先从 `.autodl/autodl.local.md` 的 `## AutoDL` 段读取 `instance_id`、`ssh_alias`、`data_dir`，再调用 `ctl check` 核对实例主机名，之后才执行 `rsync`。使用 `rsync` 而不是 `ctl push/pull` 的原因是后者不支持 include/exclude 白名单和增量校验。

该文件由 `CLAUDE.md` 导入；`autodl-autogpu` 技能读同一段。首次在新机器上：`mkdir -p .autodl && cp .agents/autodl.example.md .autodl/autodl.local.md`，填入实例参数。`tests/repo/test_sync_server.py` 校验模板包含必需键，并检查 `AGENTS.md` 不再内联这些参数。

### 5.2 调度器

```bash
# 检查 CPU/GPU、MPS、DCGM 与绑核支持
uv run --locked python -m src.common.scheduler doctor

# 入队。-- 之后是实际命令；SCHEDULER_OUTPUT_DIR 由调度器注入
uv run --locked python -m src.common.scheduler submit \
  --name eegmamba-s42 --batch exp-004 \
  --gpu-count 1 --gpu-mem-mb 16000 --cpu-threads 4 --walltime 3600 \
  -- bash scripts/emotion/deap.sh --experiment eegmamba --protocol subject-dependent \
     --task valence --seed 42 --device cuda --output-root '$SCHEDULER_OUTPUT_DIR'

# 常驻调度；或 --drain 处理到队列为空后退出
uv run --locked python -m src.common.scheduler run
uv run --locked python -m src.common.scheduler run --drain

# 控制平面：状态、日志、makespan/JCT、工作负载刻画、产物校验
uv run --locked python -m src.common.scheduler status --json
uv run --locked python -m src.common.scheduler logs <job-id>
uv run --locked python -m src.common.scheduler stats --batch exp-004 --json
uv run --locked python -m src.common.scheduler report --batch exp-004 --json
uv run --locked python -m src.common.scheduler manifest <job-id>
uv run --locked python -m src.common.scheduler verify <manifest.json> <root>
```

命令中的 `$SCHEDULER_*` 占位符由调度器展开，需用单引号包住；MPS 需先启动 `nvidia-cuda-mps-server`。完整约定见 §9.5。

## 6. 无 `.git` 的 provenance

服务器不接收 `.git`，但 `src/common/utils/env.py` 的 Run 记录需要 commit 与源码快照：

1. `up` 在本地生成 `.source-state.json`：`commit`、`branch`、`dirty`、`dirty_files`、`source_paths`、`generated_at`、`manifest_sha256`。
2. 该文件上传到服务器仓库根目录。
3. `git_state()` 在 `git rev-parse HEAD` 失败时读取侧车文件，写入 `env.json` 的 `commit`、`dirty` 和 `source_state`。
4. `snapshot_source()` 在 `git ls-files` 失败时改为遍历 `src/`、`scripts/`、`configs/`、`tools/`、`pyproject.toml`、`uv.lock`、`.python-version`，并把 `.source-state.json` 一并打进每个 Run 的 `source.tar.gz`。

因此服务器上的 Run 仍然能回答“这次运行对应本地哪个 commit、是否 dirty、源码是什么”。代价是：**服务器上的代码不能手改**；一旦手改，侧车文件与快照都会失真。

## 7. 服务器环境重建

当前状态（2026-12-02 已建立）：`/root/autodl-tmp/eeg-mamba/.venv` 约 5.0 GB，Python 3.10.22，torch 2.13.0+cu130，braindecode 1.2.0；日常使用 `source .venv/bin/activate`。只有重建环境时才执行下面的步骤（只用锁文件，不上传 `.venv`）：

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

重建后把 `.autodl/autodl.local.md` 的 `env_setup` 设为：

```text
env_setup: cd /root/autodl-tmp/eeg-mamba && source .venv/bin/activate
```

## 8. 运行与回传规则

1. 服务器上的实验必须从 `/root/autodl-tmp/eeg-mamba` 启动，使用 `uv run --locked` 或已激活的 `.venv`。
2. 每个 Run 产生独立 Run ID；本地与服务器都不得覆盖历史 Run。
3. 一批实验结束后立即 `down`，逐个 Run 运行 `verify --scope run`。权重不回传，但 `weights.json` 必须落地。
4. 服务器不是备份：AutoDL 连续关机 15 天后释放实例并清空数据。释放前必须确认所有 `summary.json` 已本地存在。
5. 数据盘只放 `/root/autodl-tmp`；不要往系统盘写数据集或 Run 产物。
6. 无卡模式只有 0.5 核 / 2 GB 内存，无法在 1.26 GB DEAP 缓存上训练；无卡只用于传数据、建环境和轻量脚本，实验必须切到有卡模式。
   - 2026-12-02 实测：无卡 CPU smoke（EEGMamba、frozen、s01、2 epoch）在写出 `standardizer.npz` 后约 100 s 被 SIGKILL（rc=137），未进入第一个 epoch。已回传 `runs/20261202-144047_..._a179c2d7/` 的 8 个记录文件并通过 SHA-256 校验；该 Run 作为失败记录保留。
7. 控制台定时关机与空闲关机的设置见 `.autodl/autodl.local.md`；长任务启动前检查是否会跑过关机时刻。

## 9. 单节点 GPU 调度器

### 9.1 目标与边界

调度器面向单台 Linux 服务器的研究 run：每个 run 声明 `gpu_mem_mb`、`cpu_threads` 和 `walltime_sec`，进入持久队列；调度器按 makespan 优先、平均 JCT 辅助的目标做 LPT + backfill + best-fit packing，并记录 GPU 遥测与产物 SHA-256。它不处理多机放置、网络拓扑或跨节点数据迁移。

### 9.2 模块

职责见 `src/common/scheduler/` 的模块 docstring 与 `python -m src.common.scheduler --help`；端到端 smoke 用 `tools/scheduler_smoke.py`。

### 9.3 调度策略

1. **资源模型**：每张 GPU 有总显存、`max_jobs`（MPS 时 >1）和 `memory_headroom_mb`；MIG 实例作为独立设备列出。CPU 用核数分配并绑定。
2. **第一遍 LPT**：按 `priority` 降序、`walltime_sec` 降序放置，避免长作业被短作业流持续推迟。
3. **第二遍 backfill**：剩余作业按 `walltime_sec` 升序，把短作业塞进剩余显存/CPU 槽位。
4. **GPU 选择**：在满足显存与 `max_jobs` 的卡中选剩余显存最小者（best-fit），减少碎片。
5. **目标**：`stats` 同时报告 makespan、平均 JCT、P95 JCT 与吞吐；`report` 按作业名汇总实际时长、峰值显存、SM active 与 memory BW。

`walltime_sec` 和 `gpu_mem_mb` 是声明值，不是实测值。先跑一批 `report`，再用实际分布回填提交参数。

### 9.4 执行与隔离

- 每个 job 一个子进程组；`CUDA_VISIBLE_DEVICES` 设为分到的 GPU/MIG id。
- `mps.enabled` 或该 GPU 的 `mps: true` 时注入 `CUDA_MPS_PIPE_DIRECTORY` 与可选的 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`。MPS 服务器需事先启动；`doctor` 会报告 `nvidia-cuda-mps-server` 是否在运行。
- Linux 上用 `os.sched_setaffinity` 绑核；同时设置 `OMP_NUM_THREADS`、`MKL_NUM_THREADS` 等线程变量，降低 CPU 超订。
- walltime 到点先 `SIGTERM`，5 秒后 `SIGKILL`；cancel 与 preempt 走同一进程组信号路径。
- 调度器重启时，仍存活的原进程标记为 `orphaned`，不自动接管；需要人工确认后 `retry`。这是当前版本的明确限制。

### 9.5 产物与校验

每个 attempt 目录：

```text
<state_dir>/jobs/<job-id>/attempt-N/
├── stdout.log
├── stderr.log
├── metrics.json
├── gpu_samples.csv
├── job.json
├── manifest.json
└── output/            # 默认 artifact root；命令可用 $SCHEDULER_OUTPUT_DIR
```

`manifest.json` 对 artifact root 下每个普通文件记录 SHA-256。`scheduler manifest <job-id>` 打印，`scheduler verify <manifest> <root>` 校验。命令可用 `SCHEDULER_JOB_ID`、`SCHEDULER_JOB_DIR`、`SCHEDULER_OUTPUT_DIR` 定位输出；命令参数里的这三个占位符由调度器展开，使用时要加单引号，避免本地 shell 先展开为空。`--artifact-dir` 可指向命令自己写的目录，同样支持这三个占位符。

### 9.6 已知限制

- 不做 cgroup 硬限制；CPU 只绑核，显存只按声明值记账，实际 OOM 仍由进程自己处理。
- MPS/MIG 的创建不由调度器负责；MIG 需要手动在配置中列出实例 id。
- MIG 实例的 `nvidia-smi`/DCGM 遥测可能返回 `N/A`。
- 单个调度器进程独占状态目录（文件锁）；不支持多调度器同时管理同一实例。
- 调度器重启不接管仍存活的子进程；需要人工 `retry`。

## 10. 待办

- 用两类实际 run（例如 EEGNet 与 EEGMamba）做 workload characterization，确定 `gpu_mem_mb`/`walltime` 默认值。
- 对比 MPS 开/关的吞吐与单作业 slowdown，而不仅是“能并发”。
- 若换到 A100/H100 等支持 MIG 的机器，再评估 MIG 隔离与遥测。
- 决定是否偶尔拉回小模型权重；当前默认不拉。
- 更换 GPU、实例或驱动后，重跑 `tools/scheduler_smoke.py` 并把新记录追加到 [archive/scheduler_validation.md](archive/scheduler_validation.md)。

## 11. 外部基线权重与许可证

下载日期：2026-12-08。全部文件仅本地只读核验：Safetensors 头部可解析，`.pth` 为可读的 PyTorch zip；未加载进模型、未前向、未训练。权重与波形均不提交仓库（`.gitignore` 已排除 `data/*`、`*.pth`、`*.ckpt`）。

| 模型 | 本地文件 | 大小（bytes） | SHA-256 | 来源 | 上游版本 | 许可证 | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EEGMamba | `data/pretrained/eegmamba/pretrained_EEGMamba.pth` | 13,313,895 | `b452bb29ecf1d6131ba82a50c6e13823ec1d660d9009d013e691d19b2916f4fe` | [HF weighting666/EEGMamba](https://huggingface.co/weighting666/EEGMamba) | HF `0b060d87acd6f23bf1d0b852bf1726064f335f97`；代码 `dbc83fa` | MIT | 基础模型对照；本仓库已在 M-006/EXP-004 使用 |
| FEMBA base（TUAB） | `data/pretrained/femba/TUAB_FEMBA_base.safetensors` | 186,477,548 | `f9c670bd200080cae3d417dc49baa0f1347bfa728d2236fd8a97ab0d40772733` | [HF PulpBio/FEMBA](https://huggingface.co/PulpBio/FEMBA) `TUAB/FEMBA_base.safetensors` | HF `8c84bf16d8c98c4e17fa2425d27895ff6d7460ac`；代码 `d4484fe` | CC-BY-ND-4.0 | 异常/癫痫方向 frozen 或 fine-tune 对照 |
| FEMBA base（TUSL） | `data/pretrained/femba/TUSL_FEMBA_base.safetensors` | 186,477,548 | `3a35b63ab5fcdb2ad33aaec3f6cd2b86302e1274657163f18802db6114d055a2` | [HF PulpBio/FEMBA](https://huggingface.co/PulpBio/FEMBA) `TUSL/FEMBA_base.safetensors` | 同上 | CC-BY-ND-4.0 | 睡眠分期（HMC）对照 |
| LuMamba | `data/pretrained/lumamba/LuMamba_LeJEPA_reconstruction_128slices.safetensors` | 16,793,276 | `72b97c9b9cb1ff67b8fafbdd183d5f4016285fd4cd97bdb467defd8d404b89fa` | [HF PulpBio/LuMamba](https://huggingface.co/PulpBio/LuMamba) | HF `fd3da57e346d4930b8cec5629ebeb14512b0d809`；代码 `d4484fe` | CC-BY-ND-4.0 | 拓扑不变基础模型对照 |
| SAMBA-2s | `data/pretrained/samba/SAMBA-2s.safetensors` | 4,280,064 | `b8bd7eeda94944872199b3604050cb1acc391c6d1d657a846554b0bd66f811d1` | [HF Dcode-AI/SAMBA-2s](https://huggingface.co/Dcode-AI/SAMBA-2s) | HF `e5532879765b4809b77b3c6c605e41348e8887ba`；代码 `096c92f` | 未明确 | 短窗基础模型对照 |
| SAMBA-100s | `data/pretrained/samba/SAMBA-100s.safetensors` | 4,257,540 | `e0d5fb8df308c2c11438cb1199ff1c372ed77f7c868acea036c5e7c2216ce6d4` | [HF Dcode-AI/SAMBA-100s](https://huggingface.co/Dcode-AI/SAMBA-100s) | HF `3a235a136b3c1c19e23249ff7b4f48cdf93e8912`；代码 `096c92f` | 未明确 | 长窗基础模型对照 |
| EEG-Mamba-S | `data/pretrained/eeg-mamba-s/chbmitmodel.pth` | 4,518,469 | `bfb4f81adacd694cb3b0c5207790a97db5cfee2372ab1d1d1017ddad4aecf32c` | [GitHub majoanne/EEG-Mamba-S](https://github.com/majoanne/EEG-Mamba-S) `chbmitmodel.pth` | 仓库 `352f5da`（default branch `master`） | 未明确 | CHB-MIT 任务参照；模型输入为 2 通道，不能直接套本地 18 导 |

**未下载。** `FEMBA_large`（TUAB/TUSL，各 294 MB）与 `TUAR` 权重：本阶段只用 base；需要更大容量或伪迹任务时再取。LuMamba 的另外三个变体只取 `LeJEPA_reconstruction_128slices`，其余按需。EEG-ConvMamba、EvoBrain、MSGM、SUMamba、SMEEG、SlimSeiz 未提供权重。代码仓库只记录 commit，不克隆；需要运行时再固定版本获取。

**许可证边界。** FEMBA/LuMamba 代码为 Apache-2.0，权重为 CC-BY-ND-4.0：可原样使用与再分发，但不得发布基于权重的衍生模型。若后续对 Mamba 的修改涉及发布权重，需重新评估。SAMBA、EEG-Mamba-S 及多数任务仓库无明确 LICENSE：仅按“公开可见”记录，不视为开源；不随仓库分发，不用于再发布。权重下载不等于获得数据授权；原始数据集仍按各自许可使用。

## 12. 验证记录

历史验证摘要（本地、AutoDL 无卡/有卡、服务器环境）与命令输出见 [archive/scheduler_validation.md](archive/scheduler_validation.md)。当前验证入口是 `bash scripts/check.sh`。
