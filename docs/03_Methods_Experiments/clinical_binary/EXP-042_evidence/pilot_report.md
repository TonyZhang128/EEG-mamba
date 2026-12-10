# NMT 预处理试点报告

状态：试点、纳入门槛、覆盖核验与全量预处理完成（2026-12-08）。关联 [EXP-042 NMT 预处理有效性基线](../EXP-042_nmt_preprocessing_baseline.md)；协议见 [临床 EEG 二分类协议](../../../01_benchmark/03_5_clinical_binary.md#2-nmt) 与 [划分与预处理](../../../01_benchmark/02_splits_preprocessing.md#8-nmt)。本报告只验证 A0→A3 + B1/B1a 的数据流、标签、通道、耗时与内存；正式训练只使用了采样种子 42（见 EXP-042 结果）。

## Run 清单

数据：`/Volumes/EAGET/NMT`（只读）。输出：`/Users/zinnia/research/dataset/nmt/{store,runs}`。Git commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`，工作区 dirty。

| Run ID | 独立单元 | train/val/test | 试点 recording |
| --- | --- | --- | --- |
| `20261208-nmt-g1-pilot-rev1-fold0` | 2417 subject（1 被试 = 1 recording） | 1692/363/362 | sub-0002, sub-0004, sub-0095 |

Run 目录包含 `splits/fold-0.json`（含 SHA-256）、`index.parquet`、`masks/{A0,A1,A2,A3}.parquet`、`features/{B1,B1a}_*.parquet`、`run.json`、`dataset_card.md`、`metadata/` 与 `logs/pilot.log`。格式基线波形在 `nmt/store/pilot-v3/eeg.zarr`，另存逐采样 `clipped` 掩码；Run 只引用 `store_sha256`。

## 读取与通道映射

| 通道 | 原生采样率 → 128 Hz | 窗/步长 | 标签 |
| --- | --- | --- | --- |
| 19 EEG（排除滤波/伪迹剔除参考；加载时 ×1000 把 mV 数值转为 µV） | 200 → 128 | 4 s / 2 s | normal vs abnormal（recording 级） |

## 共享试点条件

- G0（环境与依赖）：通过。`zarr 2.18.3`、`pyarrow 25.0.1`、`moabb 1.4.3` 加入 `multidataset` 依赖组并锁定；磁盘 ≥ 40 GB。
- G4（特征抽取时限）：试点通过。NMT 特征抽取 0.81 s（3 条 recording），全量 704.3 s，均在门槛内。
- G5（泄漏审计）：通过。split 以 subject 为单元且互斥；四档共用同一候选窗口 ID；`StandardScaler` 只在训练行拟合。新增 NMT 映射/窗口测试后，`tests/unit` 全套 114 项通过。
- G6（激活）：通过（2026-12-08）。RQ-005/H-005 已登记，多数据集基准协议 v1.3 已冻结。

## NMT 纳入门槛（G1）

**通过（2026-12-08）**。Zenodo 10909103 `Labels.csv` 的 2417 个 `recordname` 与 2417 个 BIDS sidecar 的 `OriginalFilename` 唯一匹配（匹配率 1.000000；重复 0；未匹配 0）。2002 normal / 415 abnormal；每个 subject 恰有一条 recording。证据：[nmt_g1_audit.json](nmt_g1_audit.json) 与 [nmt_g1_summary.md](nmt_g1_summary.md)。

## 试点结果

- 本地划分：1692 / 363 / 362（seed 42，按 label 分层）；三类 split 的 normal:abnormal 为 1401:291 / 301:62 / 300:62。原始 `loc=train/eval` 未用于本地划分。
- 试点 recording：sub-0002（abnormal，275 窗）、sub-0004（abnormal，404 窗）、sub-0095（normal，351 窗），均在 train。
- 窗口 1,030；伪迹剔除保留 100%（1,030/1,030），无 flat/clipped/nonfinite；513 个窗口带 `amp_mad`、100 个带高幅值质量标记，均不剔除。
- 幅度标度：源数值按 mV 处理，加载时 ×1000 转 µV（`unit_scale: 1000.0`）；否则典型 std≈0.1 µV，伪迹剔除的 `std < 1 µV` 会误删 99.9% 窗口。NMT EDF 的 physical min/max 等于数据范围，关闭 EDF rail 削顶检测（`use_edf_rails: false`）。
- 验证：`nmt_pilot_verify.py` 9 项检查全部通过（标签与 `Labels.csv` 一致、label code 一致、pilot 仅在 train、subject/recording 一一对应、两类均出现、四臂与特征共享窗口 ID）；`check_multidataset_artifacts.py` 通过（windows=1030，features=8）。
- 耗时：inventory 158.2 s（USB 盘争用）、store 3.4 s、features 0.81 s、总计 162.5 s；峰值 RSS 527 MB；store 11 MB。store SHA-256 `235d7f4a…cfd21`，split SHA-256 `5e3d0ee7…de85d8`。
- 修订记录：首跑 `20261208-nmt-g1-pilot-fold0`（store `pilot-v2`）按字面 µV 读取，伪迹剔除仅保留 1/1030；原因是源数值实为 mV。该 Run 与 store 保留为失败记录，本报告数值均来自 `rev1`（store `pilot-v3`）。

## 覆盖核验

Run `20261208-nmt-coverage` 通过：train normal/abnormal 1401/291、val 301/62、test 300/62；每 split 两类均出现；1 条 train normal 记录 3.685 s 无 4 s 窗口（1400/1401 可切窗）；split SHA-256 与试点一致。证据见 [nmt_coverage.json](nmt_coverage.json)。

## 全量预处理

Run `20261208-nmt-full-preprocess`（store `nmt-full-v1`）：2417 条 recording、877,202 窗口；train/val/test 614,779 / 128,268 / 134,155（normal:abnormal 504,106:110,673 / 106,329:21,939 / 109,961:24,194）。伪迹剔除/完整预处理保留 100%，无 flat/clipped/nonfinite；`amp_mad` 386,331、高幅值 62,162 为质量标记。store 8.7 GB、特征 3.3 GB；总耗时 1,714.6 s（store 830.7 s、features 704.3 s），峰值 RSS 5.5 GB。`check_multidataset_artifacts.py` 通过（windows=877202, features=8）。证据见 [nmt_full_preprocess.json](nmt_full_preprocess.json)。

## 聚合表

| 数据集 | 窗口 | 伪迹剔除保留 | 质量标记（high_amp / amp_mad / clipped） | store 大小 | 特征耗时 | 峰值 RSS |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| NMT | 1,030 | 100% | 100 / 513 / 0 | 11 MB | 0.8 s | 527 MB |

## 产物与校验

| store SHA-256 | split SHA-256 |
| --- | --- |
| `235d7f4a3cde1b870927c3ce271ffa1e381d5e7af27aafe985ca4b36a09cfd21` | `5e3d0ee7b0ce6665e227d6038f7a87cda40c349a7201e274dbf0708d0cde85d8` |

每个 Run 包含 `metadata/source.tar.gz` 与 `metadata/inventory.json`。所有 Run 通过完整性复核：manifest/store SHA-256、`clipped` 掩码 SHA-256、split 哈希一致；四档与 B1/B1a 的 `window_id` 集合等于 `index.parquet`。

## 复现

```bash
PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.multidataset_pilot --config configs/clinical_binary/nmt.yaml

PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.check_multidataset_artifacts \
  --dataset-dir /Users/zinnia/research/dataset/nmt \
  --run-id 20261208-nmt-g1-pilot-rev1-fold0

PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.clinical_binary.nmt_pilot_verify \
  --config configs/clinical_binary/nmt.yaml \
  --run-dir /Users/zinnia/research/EEG-mamba/runs/20261208-nmt-g1-pilot-rev1-fold0

PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.full_coverage_check --dataset nmt --run-id 20261208-nmt-coverage
```
