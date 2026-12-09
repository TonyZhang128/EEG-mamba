# AutoDL 本机配置模板

复制到 `.autodl/autodl.local.md`，填入本机实例参数。`CLAUDE.md` 会导入该文件；`autodl-autogpu` 技能与 `tools/sync_server.py` 读取 `## AutoDL` 段。

## AutoDL

- instance_id: <控制台实例 ID>
- ssh_alias: <~/.ssh/config 里的别名>
- data_dir: /root/autodl-tmp
- env_setup: source /root/miniconda3/etc/profile.d/conda.sh && conda activate base
- gpu_used: 尚未记录
- idle_minutes: 15
- deadline: 不设
- console_timer: 不设
- environment: 尚未记录
