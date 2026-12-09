<!-- 本机 AutoDL 配置；由 CLAUDE.md 导入，autodl-autogpu 技能与 tools/sync_server.py 读取。 -->

## AutoDL

- instance_id: 32de4894e4-ed9fa09f
- ssh_alias: autodl-eeg
- data_dir: /root/autodl-tmp
- env_setup: export PATH=/root/miniconda3/bin:$PATH && cd /root/autodl-tmp/eeg-mamba && source .venv/bin/activate
- gpu_used: 已用 13.67 有卡 GPU 小时、约 1.43 无卡小时、约 ￥29.94（截至 2026-12-03，ctl usage 的估算）；模式用法与预算在本机的授权记录里（ctl auth show）
- idle_minutes: 15
- deadline: 不设
- console_timer: 不设
- environment: 2026-12-02 已在服务器建好 `.venv`（Python 3.10.22、torch 2.13.0+cu130、braindecode 1.2.0）；无卡模式下 `torch.cuda.is_available()` 为 False，实验需切到有卡模式
