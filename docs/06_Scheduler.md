# 单节点 GPU 作业调度器

状态：实现与本地、AutoDL 无卡/有卡验证完成，2026-12-02。真实 CUDA 并发、MPS 与项目入口已在 RTX 4090 上跑通。关联：[README](../README.md#gpu-作业调度器单节点)、[AGENTS.md](../AGENTS.md) 的 Run 产物同步要求。

## 1. 目标与边界

调度器面向单台 Linux 服务器的研究 run：每个 run 声明 `gpu_mem_mb`、`cpu_threads` 和 `walltime_sec`，进入持久队列；调度器按 makespan 优先、平均 JCT 辅助的目标做 LPT + backfill + best-fit packing，并记录 GPU 遥测与产物 SHA-256。它不处理多机放置、网络拓扑或跨节点数据迁移。

## 2. 模块

| 文件 | 职责 |
| --- | --- |
| `src/scheduler/models.py` | JobSpec、Job、GpuSpec/MigSpec、Resources 与状态常量 |
| `src/scheduler/config.py` | `configs/scheduler.yaml`、`nvidia-smi` 自动探测、MPS/MIG 配置校验 |
| `src/scheduler/store.py` | SQLite 持久队列、事件日志、取消/重试/抢占/重启恢复、makespan/JCT 统计 |
| `src/scheduler/policy.py` | 纯函数调度策略：LPT、短作业回填、显存/CPU 装箱 |
| `src/scheduler/executor.py` | 子进程启动、`CUDA_VISIBLE_DEVICES`、MPS 环境、CPU 绑核、walltime、遥测采样、产物 manifest |
| `src/scheduler/telemetry.py` | `nvidia-smi` 快照与可选 `dcgmi dmon` SM/DRAM 活动解析 |
| `src/scheduler/artifacts.py` | 递归 SHA-256 manifest 与校验 |
| `src/scheduler/cli.py` | `submit/run/status/logs/stats/report/manifest/verify/doctor` 等控制平面 |
| `tools/scheduler_smoke.py` | 本机/服务器端到端 smoke：CPU、假 GPU 环境注入、可选真实 CUDA |

## 3. 调度策略

1. **资源模型**：每张 GPU 有总显存、`max_jobs`（MPS 时 >1）和 `memory_headroom_mb`；MIG 实例作为独立设备列出。CPU 用核数分配并绑定。
2. **第一遍 LPT**：按 `priority` 降序、`walltime_sec` 降序放置，避免长作业被短作业流持续推迟。
3. **第二遍 backfill**：剩余作业按 `walltime_sec` 升序，把短作业塞进剩余显存/CPU 槽位。
4. **GPU 选择**：在满足显存与 `max_jobs` 的卡中选剩余显存最小者（best-fit），减少碎片。
5. **目标**：`stats` 同时报告 makespan、平均 JCT、P95 JCT 与吞吐；`report` 按作业名汇总实际时长、峰值显存、SM active 与 memory BW。

`walltime_sec` 和 `gpu_mem_mb` 是声明值，不是实测值。先跑一批 `report`，再用实际分布回填提交参数。

## 4. 执行与隔离

- 每个 job 一个子进程组；`CUDA_VISIBLE_DEVICES` 设为分到的 GPU/MIG id。
- `mps.enabled` 或该 GPU 的 `mps: true` 时注入 `CUDA_MPS_PIPE_DIRECTORY` 与可选的 `CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`。MPS 服务器需事先启动；`doctor` 会报告 `nvidia-cuda-mps-server` 是否在运行。
- Linux 上用 `os.sched_setaffinity` 绑核；同时设置 `OMP_NUM_THREADS`、`MKL_NUM_THREADS` 等线程变量，降低 CPU 超订。
- walltime 到点先 `SIGTERM`，5 秒后 `SIGKILL`；cancel 与 preempt 走同一进程组信号路径。
- 调度器重启时，仍存活的原进程标记为 `orphaned`，不自动接管；需要人工确认后 `retry`。这是当前版本的明确限制。

## 5. 产物与校验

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

## 6. 验证记录

### 本地（macOS，CPU）

- `uv run --locked pytest -q`：70 passed。
- `uv run --locked ruff check src/scheduler tests/... tools/scheduler_smoke.py`：通过。
- `uv run --locked python tools/scheduler_smoke.py --fake-gpu`：CPU 两作业 overlap=true；假 GPU 两作业同卡 overlap=true，`CUDA_VISIBLE_DEVICES=0`，`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50`。
- 通过调度器运行真实 `scripts/deap.sh` LSTM smoke（CPU，1 名被试、2 epoch）：completed，3.0 s，manifest 校验 21 个 Run 产物文件通过。

### AutoDL 无卡模式（Linux，Python 3.8.10）

- `python tools/scheduler_smoke.py`：CPU 两作业 overlap=true，均 completed，manifest 校验通过；`cpu_affinity_supported=true`。
- `python tools/scheduler_smoke.py --fake-gpu`：假 GPU 两作业同卡 overlap=true，均 completed，`CUDA_VISIBLE_DEVICES=0`，MPS 百分比 50，manifest 校验通过。
- 服务器 `nvidia-smi` 在无卡模式不可用，torch 2.0.0+cu118 的 `cuda.is_available()=False`，因此未做真实 CUDA 采样。

### AutoDL 有卡模式（RTX 4090 24 GB，Python 3.10.22，torch 2.13.0+cu130）

- `python tools/scheduler_smoke.py --gpu`：CPU 两作业 overlap=true；GPU 两作业同卡（`gpu_ids=["0","0"]`）overlap=true，均 completed，manifest 校验通过；遥测 35 个样本，峰值显存 1422 MB，max GPU util 11%，max memory util 1%。
- 启动 `nvidia-cuda-mps-server` 后重跑同一 smoke：`doctor.mps_server=true`；两作业同卡 overlap=true，36 个样本，峰值显存 1027 MB，max GPU util 12%；任务结束后 MPS server 已停止（`pgrep` 无残留）。
- 通过调度器运行 `deap_run.py` 的 LSTM smoke（`--smoke --device cuda`）：completed，10.34 s，GPU 0，峰值显存 531 MB，manifest 校验 21 个 Run 产物文件通过。Run ID `20261202-151416_lstm_subject-dependent_valence_s42_baseline_smoke_b7ba9491` 已按 `sync_to_server.sh down` 回传本地，20 个记录文件 SHA-256 校验通过，`model.pt` 保留为 `weights.json` 指针。
- 服务器未安装 `dcgmi`，SM active / DRAM 字段走 `nvidia-smi` 回退；RTX 4090 不支持 MIG，MIG 路径只做了配置与放置单元测试。

### 待做

- 用两类实际 run（例如 EEGNet 与 EEGMamba）做 workload characterization，确定 `gpu_mem_mb`/`walltime` 默认值。
- 对比 MPS 开/关的吞吐与单作业 slowdown，而不仅是“能并发”。
- 若换到 A100/H100 等支持 MIG 的机器，再评估 MIG 隔离与遥测。

## 7. 已知限制

- 不做 cgroup 硬限制；CPU 只绑核，显存只按声明值记账，实际 OOM 仍由进程自己处理。
- MPS/MIG 的创建不由调度器负责；MIG 需要手动在配置中列出实例 id。
- MIG 实例的 `nvidia-smi`/DCGM 遥测可能返回 `N/A`。
- 单个调度器进程独占状态目录（文件锁）；不支持多调度器同时管理同一实例。
- 调度器重启不接管仍存活的子进程；需要人工 `retry`。
