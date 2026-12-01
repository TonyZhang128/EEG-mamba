# EXP-003 · Run 索引

本目录索引 EXP-003 的实际执行。所有 Run 由 `tools/reproduce_fat` 或 `scripts/deap.sh` 生成，目录位于 `runs/exp-003/` 与 `runs/exp-003-bp/`。每个 Run 保存有效配置、环境、数据指纹、划分、逐 epoch 历史、逐 trial 预测、汇总指标和 `sha256.json`（`deap_run` 生成的 Run 以 `summary.json` 与 `splits.json` 为准）。

| Run ID | 协议/任务 | 设置 | 状态 | 说明 |
| --- | --- | --- | --- | --- |
| [20261201-174631_fat-repro_repo6_4_valence_norm-combined_sel-test_s42_pilot_bf009f8c](../../../runs/exp-003/20261201-174631_fat-repro_repo6_4_valence_norm-combined_sel-test_s42_pilot_bf009f8c/) | repo6_4 / Valence | 8 被试、200 epoch、合并标准化、测试集选模 | 完成 | 发布代码口径的 8 被试试点 |
| [20261201-175332_fat-repro_paper10fold_valence_norm-combined_sel-test_s42_pilot10_1c739a5f](../../../runs/exp-003/20261201-175332_fat-repro_paper10fold_valence_norm-combined_sel-test_s42_pilot10_1c739a5f/) | paper10fold / Valence | s01、10 折、60 epoch、合并标准化、测试集选模 | 完成 | 每人 10 折的 60 epoch 试点；窗口准确率 0.6932 |
| [20261201-174616_fat-repro_repo6_4_valence_norm-combined_sel-test_s42_smoke_3ba609ad](../../../runs/exp-003/20261201-174616_fat-repro_repo6_4_valence_norm-combined_sel-test_s42_smoke_3ba609ad/) | repo6_4 / Valence | 1 被试、2 epoch | 完成 | 流程 Smoke Test，不纳入结论 |
| [20261201-181100_fat-repro_pooled10fold_valence_norm-subject_combined_sel-test_s42_pooled8_132e7b33](../../../runs/exp-003/20261201-181100_fat-repro_pooled10fold_valence_norm-subject_combined_sel-test_s42_pooled8_132e7b33/) | pooled10fold / Valence | 8 被试、增强开启 | 失败 | MPS 不接受 float64 增强样本；已将增强结果显式转为 float32 后重跑。 |
| [20261201-181215_fat-repro_pooled10fold_valence_norm-subject_combined_sel-test_s42_smoke_d2f9df4c](../../../runs/exp-003/20261201-181215_fat-repro_pooled10fold_valence_norm-subject_combined_sel-test_s42_smoke_d2f9df4c/) | pooled10fold / Valence | 8 被试、2 epoch | 完成 | 增强 dtype 修复后的 Smoke Test |
| [20261201-181305_fat-repro_pooled10fold_valence_norm-subject_combined_sel-test_s42_pooled8_b584aaae](../../../runs/exp-003/20261201-181305_fat-repro_pooled10fold_valence_norm-subject_combined_sel-test_s42_pooled8_b584aaae/) | pooled10fold / Valence | 8 被试、2 折、40 epoch、Mixup+增强 | 完成 | 全被试合并划分的试点；窗口 0.6367 ± 0.0517，试次 F1 按折 0.6667、按被试 0.6259。40 epoch 不是论文的 200 epoch，只能作为下界 |
| [20261201-183205_eegconformer_subject-dependent_valence_s42_baseline_formal_c17922fc](../../../runs/exp-003-bp/20261201-183205_eegconformer_subject-dependent_valence_s42_baseline_formal_c17922fc/) | BP-001 v2.1 被试内 / Valence | EEG Conformer、seed 42 | 完成 | 公平协议（验证集选模、训练集标准化、试次 Macro-F1）；被试 Macro-F1 0.5069 ± 0.1650，池化 0.5695 |
| [20261201-184609_fat_de_lds_subject-dependent_valence_s42_baseline_formal_84829be5](../../../runs/exp-003-bp/20261201-184609_fat_de_lds_subject-dependent_valence_s42_baseline_formal_84829be5/) | BP-001 v2.1 被试内 / Valence | FAT + DE-LDS、seed 42 | 完成 | 公平协议；被试 Macro-F1 0.4774 ± 0.1910，池化 0.5069 |
| [20261201-185653_fat-repro_repo6_4_valence_norm-train_sel-last_s42_fair-last8_6bca3103](../../../runs/exp-003/20261201-185653_fat-repro_repo6_4_valence_norm-train_sel-last_s42_fair-last8_6bca3103/) | repo6_4 / Valence | 8 被试、200 epoch、仅训练集标准化、末轮 | 完成 | 去除测试集选模与合并标准化；窗口 0.4936、试次 F1 0.3667 |
| [20261201-190204_fat-repro_repo6_4_valence_norm-train_sel-val_s42_fair-val8_c74a38fb](../../../runs/exp-003/20261201-190204_fat-repro_repo6_4_valence_norm-train_sel-val_s42_fair-val8_c74a38fb/) | repo6_4 / Valence | 8 被试、200 epoch、仅训练集标准化、验证集选模 | 完成 | 验证集只有 2 trial；窗口 0.5000、试次 F1 0.4542 |

## 复现命令

```bash
# 发布代码口径（逐被试 6/4）
uv run --locked python -m tools.reproduce_fat --protocol repo6_4 --task valence --epochs 200 --selection test --normalize combined --device mps --output-root runs/exp-003

# 每人 10 折
uv run --locked python -m tools.reproduce_fat --protocol paper10fold --subjects 0 --folds 10 --epochs 200 --mixup --augment --device mps --output-root runs/exp-003

# 全被试合并 10 折（8 被试试点；去掉 --subjects 即为 32 被试）
uv run --locked python -m tools.reproduce_fat --protocol pooled10fold --subjects 0 1 2 3 4 5 6 7 --folds 10 --limit-folds 2 --epochs 40 --mixup --augment --normalize subject_combined --device mps --output-root runs/exp-003

# BP-001 v2.1 公平协议
bash scripts/deap.sh --experiment eegconformer fat_de_lds --protocol subject-dependent --device mps --output-root runs/exp-003-bp
```

## 汇总

```bash
uv run --locked python -m tools.summarize_fat_repro --runs runs/exp-003/* --exclude-smoke
```

机器生成表见 [fat_repro_summary.md](fat_repro_summary.md)；该表由 `--exclude-smoke` 生成，正式结论以 [EXP-003 主文](../EXP-003_deap_gap_analysis.md) 的表格为准。
