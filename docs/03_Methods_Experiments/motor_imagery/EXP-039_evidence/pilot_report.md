# BCI 2a 预处理试点报告

状态：试点完成（2026-12-08）。关联 [EXP-039 BCI 2a 预处理有效性基线](../EXP-039_bci2a_preprocessing_baseline.md)；协议见 [运动想象协议](../../../01_benchmark/03_4_motor_imagery.md#1-bci-competition-iv-2a) 与 [划分与预处理](../../../01_benchmark/02_splits_preprocessing.md#5-bci-2a)。本报告只验证 A0→A3 + B1/B1a/B3 的数据流、标签、通道、耗时与内存，不训练分类器。

## Run 清单

数据：`/Volumes/EAGET/BCI`（只读）。输出：`/Users/zinnia/research/dataset/bci2a/{store,runs}`。Git commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`，工作区 dirty。

| rev1 Run ID | 独立单元 | train/val/test | 试点 recording |
| --- | --- | --- | --- |
| `20261208-174014_multidataset-pilot-rev1-fold0_bci2a` | 9 subject | 6/1/2 | A02T, A03T, A05T |

Run 目录包含 `splits/fold-0.json`（含 SHA-256）、`index.parquet`、`masks/{A0,A1,A2,A3}.parquet`、`features/{B1,B1a,B3}_*.parquet`、`run.json`、`dataset_card.md`、`metadata/moabb_check.json` 与 `logs/pilot.log`。格式基线波形在 `bci2a/store/pilot-v2/eeg.zarr`，另存逐采样 `clipped` 掩码；Run 只引用 `store_sha256`。

## 读取与通道映射

| 通道 | 原生采样率 → 128 Hz | 窗/步长 | 标签 |
| --- | --- | --- | --- |
| 22 EEG（丢弃 3 EOG） | 250 → 128 | 4 s，cue+[2,6) | 4 类运动想象 |

## 共享试点条件

- G0（环境与依赖）：通过。`zarr 2.18.3`、`pyarrow 25.0.1`、`moabb 1.4.3` 加入 `multidataset` 依赖组并锁定；磁盘 ≥ 40 GB。
- G4（特征抽取时限）：试点通过。BCI 2a 特征抽取 2.1 s（3 条 recording），全量外推仍待实测。
- G5（泄漏审计）：通过。split 以 subject 为单元且互斥；四档共用同一候选窗口 ID；`StandardScaler` 与 B3 切线空间只在训练行拟合。
- G6（激活）：通过（2026-12-08）。RQ-005/H-005 已登记，多数据集基准协议 v1.3 已冻结。

## 事件对齐与窗口

- MOABB 1.4.3 核对：2a 试点 3 人 × 6 run，事件样本点最大差 **0**，通道名、250 Hz、interval 全部一致。
- 伪迹剔除步骤的硬剔除 0 个窗口（无削顶/平直/非有限）；38 个窗口仅带 `amp_mad` 质量标记。
- 窗口：864（四类各 216）。
- B3：协方差上三角 253 维已落盘；Riemannian 均值/切线空间只在训练折拟合，试点未执行训练。

## 全量预处理与覆盖

Run `20261208-bci2a-full-preprocess`（store `bci2a-full-v1`）：9 条记录、2,592 窗口、12 张特征表。覆盖核验 Run `20261208-bci2a-loso-coverage` 通过：9 人 × 4 类，每人每类 72 试次。

## 聚合表

| 数据集 | 窗口 | 伪迹剔除保留 | 质量标记（high_amp / amp_mad / clipped） | store 大小 | 特征耗时 | 峰值 RSS |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| BCI 2a | 864 | 100% | 4 / 38 / 0 | 41 MB | 2.1 s | 738 MB |

## 产物与校验

| store SHA-256 | split SHA-256 |
| --- | --- |
| `4f528523184c6db8c41284b0b2ebc069f6cc8334d8b3ade491b2654dae1ca18d` | `be6928ca7a2e2b4488d2a0dcd0de63c8101c391d8acf0d33d1458c61668dec28` |

每个 Run 包含 `metadata/source.tar.gz`、`metadata/inventory.json` 与 `metadata/moabb_check.json`。所有 Run 通过完整性复核：manifest/store SHA-256、`clipped` 掩码 SHA-256、split 哈希一致；四档与 B1/B1a/B3 的 `window_id` 集合等于 `index.parquet`。

## 复现

```bash
PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.multidataset_pilot --config configs/motor_imagery/bci2a.yaml

PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.check_multidataset_artifacts \
  --dataset-dir /Users/zinnia/research/dataset/bci2a \
  --run-id 20261208-174014_multidataset-pilot-rev1-fold0_bci2a
```
