@AGENTS.md

本仓库的共享项目规则在 `AGENTS.md`。请先读取该文件，再阅读 README 与科研文档；不在本文件重复维护规则。

## AutoDL
- skill: autodl-autogpu（这台实例的开关机、切换模式与跑任务都用它，不直接 ssh 起任务，也不请用户手动开关机）
- 关机确认（必须）：任何任务开始前，先询问我“任务完成后是否关机”；默认关机。我未明确要求保持开机时，任务结束即关机，不得自行决定保持开机。
- instance_id: 32de4894e4-ed9fa09f
- ssh_alias: autodl-eeg
- data_dir: /root/autodl-tmp
- env_setup: export PATH=/root/miniconda3/bin:$PATH && cd /root/autodl-tmp/eeg-mamba && source .venv/bin/activate
- gpu_used: 已用 13.67 有卡 GPU 小时、约 1.43 无卡小时、约 ￥29.94（截至 2026-12-03，ctl usage 的估算）；模式用法与预算在本机的授权记录里（ctl auth show）
- idle_minutes: 15
- deadline: 不设
- console_timer: 不设
- environment: 2026-12-02 已在服务器建好 `.venv`（Python 3.10.22、torch 2.13.0+cu130、braindecode 1.2.0）；无卡模式下 `torch.cuda.is_available()` 为 False，实验需切到有卡模式
