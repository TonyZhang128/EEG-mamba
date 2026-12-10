# 调度器验证记录（冻结）

> 冻结快照。来源：git `9982b6b` 的 `docs/06_Scheduler.md` §6，2026-12-09 归档。当前 runbook 见 [../05_Engineering_Runbook.md](../05_Engineering_Runbook.md)。保留原因：RTX 4090 上的真实并发、MPS 与项目入口验证证据。

## 6. 验证记录

### 本地（macOS，CPU）

- `uv run --locked pytest -q`：70 passed。
- `uv run --locked ruff check src/common/scheduler tests/... tools/scheduler_smoke.py`：通过。
- `uv run --locked python -m tools.scheduler_smoke --fake-gpu`：CPU 两作业 overlap=true；假 GPU 两作业同卡 overlap=true，`CUDA_VISIBLE_DEVICES=0`，`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=50`。
- 通过调度器运行真实 `scripts/emotion/deap.sh` LSTM smoke（CPU，1 名被试、2 epoch）：completed，3.0 s，manifest 校验 21 个 Run 产物文件通过。

### AutoDL 无卡模式（Linux，Python 3.8.10）

- `python -m tools.scheduler_smoke`：CPU 两作业 overlap=true，均 completed，manifest 校验通过；`cpu_affinity_supported=true`。
- `python -m tools.scheduler_smoke --fake-gpu`：假 GPU 两作业同卡 overlap=true，均 completed，`CUDA_VISIBLE_DEVICES=0`，MPS 百分比 50，manifest 校验通过。
- 服务器 `nvidia-smi` 在无卡模式不可用，torch 2.0.0+cu118 的 `cuda.is_available()=False`，因此未做真实 CUDA 采样。

### AutoDL 有卡模式（RTX 4090 24 GB，Python 3.10.22，torch 2.13.0+cu130）

- `python -m tools.scheduler_smoke --gpu`：CPU 两作业 overlap=true；GPU 两作业同卡（`gpu_ids=["0","0"]`）overlap=true，均 completed，manifest 校验通过；遥测 35 个样本，峰值显存 1422 MB，max GPU util 11%，max memory util 1%。
- 启动 `nvidia-cuda-mps-server` 后重跑同一 smoke：`doctor.mps_server=true`；两作业同卡 overlap=true，36 个样本，峰值显存 1027 MB，max GPU util 12%；任务结束后 MPS server 已停止（`pgrep` 无残留）。
- 通过调度器运行 `deap_run.py` 的 LSTM smoke（`--smoke --device cuda`）：completed，10.34 s，GPU 0，峰值显存 531 MB，manifest 校验 21 个 Run 产物文件通过。Run ID `20261202-151416_lstm_subject-dependent_valence_s42_baseline_smoke_b7ba9491` 已按 `sync_to_server.sh down` 回传本地，20 个记录文件 SHA-256 校验通过，`model.pt` 保留为 `weights.json` 指针。
- 服务器未安装 `dcgmi`，SM active / DRAM 字段走 `nvidia-smi` 回退；RTX 4090 不支持 MIG，MIG 路径只做了配置与放置单元测试。
