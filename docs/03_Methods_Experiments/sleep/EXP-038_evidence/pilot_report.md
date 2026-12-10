# HMC 预处理试点报告

状态：试点完成（2026-12-08）。关联 [EXP-038 HMC 预处理有效性基线](../EXP-038_hmc_preprocessing_baseline.md)；协议见 [睡眠分期协议](../../../01_benchmark/03_3_sleep.md) 与 [划分与预处理](../../../01_benchmark/02_splits_preprocessing.md#4-hmc)。本报告只验证 A0→A3 + B1/B1a 的数据流、标签、通道、耗时与内存，不训练分类器（SN032 敏感性除外）。

## Run 清单

数据：`/Volumes/EAGET`（只读）。输出：`/Users/zinnia/research/dataset/hmc/{store,runs}`。Git commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`，工作区 dirty。

| rev1 Run ID | 独立单元 | train/val/test | 试点 recording |
| --- | --- | --- | --- |
| `20261208-174014_multidataset-pilot-rev1-fold0_hmc` | 151 subject | 106/22/23 | SN002, SN032, SN043 |

Run 目录包含 `splits/fold-0.json`（含 SHA-256）、`index.parquet`、`masks/{A0,A1,A2,A3}.parquet`、`features/{B1,B1a}_*.parquet`、`run.json`、`dataset_card.md`、`metadata/` 与 `logs/pilot.log`。格式基线波形在 `hmc/store/pilot-v2/eeg.zarr`，另存逐采样 `clipped` 掩码；Run 只引用 `store_sha256`。

## 读取与通道映射

| 通道 | 原生采样率 → 128 Hz | 窗/步长 | 标签 |
| --- | --- | --- | --- |
| `EEG F4-M1/C4-M1/O2-M1/C3-M2` | 256 → 128 | 30 s / 30 s | W/N1/N2/N3/R |

## 共享试点条件

- G0（环境与依赖）：通过。`zarr 2.18.3`、`pyarrow 25.0.1`、`moabb 1.4.3` 加入 `multidataset` 依赖组并锁定；磁盘 ≥ 40 GB。
- G4（特征抽取时限）：试点通过。HMC 特征抽取 4.2 s（3 条 recording），全量外推仍待实测。
- G5（泄漏审计）：通过。split 以 subject 为单元且互斥；四档共用同一候选窗口 ID；`StandardScaler` 只在训练行拟合。
- G6（激活）：通过（2026-12-08）。RQ-005/H-005 已登记，多数据集基准协议 v1.3 已冻结。

## 伪迹剔除与覆盖

- `median ± 8×MAD` 已成为质量标记：1,642 个窗口带 `amp_mad` 标记，不再因此剔除；214 个窗口带高幅值标记。
- 伪迹剔除保留 62.4%（1907/3058），因为 1,151 个窗口含原始 EDF 削顶（数字满量程 ±800 µV）。这是可核验的源记录饱和，不是 p99.99 规则。
- W/N1 保留率：W 120/271（44.3%），N1 126/687（18.3%）；N2 660/979（67.4%），N3 623/624（99.8%），R 378/497（76.1%）。
- SN032：1,188 个 epoch 仅保留 97 个（8.2%）；W 16/133（12.0%）、N1 23/569（4.0%）、N2 36/346（10.4%）、R 22/140（15.7%）。该记录 4 个通道均有 2.2–7.6% 采样落在 ±800 µV rail。SN002 保留 98.5%，SN043 保留 95.4%。

分折五类 epoch 覆盖（不是主导分期被试数）：

| split | W | N1 | N2 | N3 | R |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 16,408 | 10,968 | 35,503 | 18,949 | 15,676 |
| val | 3,189 | 2,257 | 6,771 | 3,944 | 2,669 |
| test | 4,089 | 2,323 | 7,809 | 3,778 | 2,910 |

“val/test 无 N1”指的是没有 N1 主导被试（val/test 主导分期为 N2/N3/W），不是没有 N1 epoch；val/test 分别仍有 2,257/2,323 个 N1 epoch。

训练/验证侧补充覆盖（Run `20261208-hmc-sn032-sensitivity`，106 train + 22 val，store `hmc-trainval-v1`）：

| split | W | N1 | N2 | N3 | R | 合计 valid/candidate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 13,891/16,408 | 9,375/10,968 | 34,220/35,503 | 18,811/18,949 | 15,182/15,676 | 91,479/97,504 |
| val | 2,880/3,189 | 2,056/2,257 | 6,663/6,771 | 3,909/3,944 | 2,607/2,669 | 18,115/18,830 |

train+val 全量伪迹剔除后有效 109,594/116,334（94.2%）；试点 3 人的 62.4% 主要被 SN032 拉低，不能代表整体。逐被试 × 分期表：`runs/20261208-hmc-sn032-sensitivity/metadata/hmc_coverage_by_subject_stage.csv`（128 名被试 × 5 期，含 candidate/valid/clipped/amp_mad/high_amplitude/retention）。

## SN032 敏感性

相同 22 人验证集，B1_A3 + LinearSVC；训练集纳入 SN032（91,479 窗）vs 排除（91,382 窗）：

| 方案 | pooled macro-F1 | pooled balanced acc | 被试 macro-F1 mean ± std |
| --- | ---: | ---: | ---: |
| 纳入 SN032 | 0.6216 | 0.6408 | 0.5809 ± 0.1350 |
| 排除 SN032 | 0.6220 | 0.6411 | 0.5816 ± 0.1353 |

SN032 仅提供 97/91,479 个训练窗口（0.11%），纳入/排除差异 <0.001；主方案保留 SN032 与统一伪迹剔除掩码，该对照登记为敏感性分析，不进入主判定。

## 全量预处理

Run `20261208-hmc-full-preprocess`（store `hmc-full-v1`）：151 条记录、137,243 窗口、129,287 伪迹剔除后有效、8 张特征表。

## 聚合表

| 数据集 | 窗口 | 伪迹剔除保留 | 质量标记（high_amp / amp_mad / clipped） | store 大小 | 特征耗时 | 峰值 RSS |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| HMC | 3,058 | 62.4% | 214 / 1,642 / 1,151 | 144 MB | 4.2 s | 1.4 GB |

## 产物与校验

| store SHA-256 | split SHA-256 |
| --- | --- |
| `f6caaab68e43affb0a61b52c5b47618be5123631987dc6c9f7342a6be7f7efe1` | `186600228517ec69724fcf45819807e7c25af0ad5a46056eba6b55e9b755c4fd` |

每个 Run 包含 `metadata/source.tar.gz` 与 `metadata/inventory.json`。所有 Run 通过完整性复核：manifest/store SHA-256、`clipped` 掩码 SHA-256、split 哈希一致；四档与 B1/B1a 的 `window_id` 集合等于 `index.parquet`。

## 复现

```bash
PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.multidataset_pilot --config configs/sleep/hmc.yaml

PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.check_multidataset_artifacts \
  --dataset-dir /Users/zinnia/research/dataset/hmc \
  --run-id 20261208-174014_multidataset-pilot-rev1-fold0_hmc
```
