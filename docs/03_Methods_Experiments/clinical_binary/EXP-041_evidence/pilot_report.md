# CUCOVID 预处理试点报告

状态：试点完成（2026-12-08）。关联 [EXP-041 CUCOVID 预处理有效性基线](../EXP-041_cucovid_preprocessing_baseline.md)；协议见 [临床 EEG 二分类协议](../../../01_benchmark/03_5_clinical_binary.md#1-cucovid) 与 [划分与预处理](../../../01_benchmark/02_splits_preprocessing.md#7-cucovid)。本报告只验证 A0→A3 + B1/B1a 的数据流、标签、通道、耗时与内存，不训练分类器（`LLAMANDO` 敏感性除外）。

## Run 清单

数据：`/Volumes/EAGET/CUCOVID`（只读）。输出：`/Users/zinnia/research/dataset/cucovid/{store,runs}`。Git commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`，工作区 dirty。

| rev3 Run ID | 独立单元 | train/val/test | 试点 recording |
| --- | --- | --- | --- |
| `20261208-cucovid-rev3-pilot` | 170 subject | 118/26/26 | sub-001, sub-033, sub-055 |

Run 目录包含 `splits/fold-0.json`（含 SHA-256）、`index.parquet`、`masks/{A0,A1,A2,A3}.parquet`、`features/{B1,B1a}_*.parquet`、`run.json`、`dataset_card.md`、`metadata/` 与 `logs/pilot.log`。格式基线波形在 `cucovid/store/pilot-v2/eeg.zarr`，另存逐采样 `clipped` 掩码；Run 只引用 `store_sha256`。

## 读取与通道映射

| 通道 | 原生采样率 → 128 Hz | 窗/步长 | 标签 |
| --- | --- | --- | --- |
| 21 EEG（排除 ECG、`25+`） | 200 → 128 | 4 s / 2 s | COVID vs control |

## 共享试点条件

- G0（环境与依赖）：通过。`zarr 2.18.3`、`pyarrow 25.0.1`、`moabb 1.4.3` 加入 `multidataset` 依赖组并锁定；磁盘 ≥ 40 GB。
- G4（特征抽取时限）：试点通过。CUCOVID 特征抽取 0.7 s（3 条 recording），全量外推仍待实测。
- G5（泄漏审计）：通过。split 以 subject 为单元且互斥；四档共用同一候选窗口 ID；`StandardScaler` 只在训练行拟合。
- G6（激活）：通过（2026-12-08）。RQ-005/H-005 已登记，多数据集基准协议 v1.3 已冻结。

## 事件区间规则

`events.tsv` 的实际事件类型与别名：

| 事件 | 含义 | 主分析处理 |
| --- | --- | --- |
| `ojos cerrados` | 闭眼开始 | 闭眼段起点 |
| `ojos abiertos` | 睁眼 | 闭眼段终点 |
| `discontinuity` | 记录间隙 | 切开闭眼段 |
| `photic stimulation` | 闪光事件 | 组成光刺激块 |
| `fotoestimulacion` | 光刺激块标记 | 与前闪光共同确定块起点 |
| `recuperacion` | 恢复期起点 | 排除到恢复终点（下一个 `ojos abiertos` 或 EDF 末尾） |
| `LLAMANDO` | 通话标注 | 不改变区间；写质量标记，做敏感性分析 |

区间判定：闭眼段从 `ojos cerrados` 到下一个 `ojos abiertos`，连续同类合并，遇 `discontinuity` 切开，末尾仍闭眼延伸到 EDF 末尾。光刺激块以连续闪光事件为主（间隔 > 30 s 为新块），起点取首个闪光与邻近 `fotoestimulacion` 的较早者；`recuperacion` 作为**恢复期起点**，终点取其后首个 `ojos abiertos`，没有则延到 EDF 末尾；从闭眼段中减去整个 `[光刺激起点, 恢复终点]`。若块后没有 `recuperacion`，整段受影响的闭眼段剔除。单个孤立闪光且无邻近标记/恢复时只记为 `isolated_photic` 质量事件，不单独剔除大段闭眼数据。

`recuperacion` 语义核验：33 名有该标记的被试中，29 名之后没有新的 `ojos abiertos`，EDF 仍继续 32.6–118.6 s（中位 75.0 s）；`fotoestimulacion` 也在闪光开始附近出现。因此把 `recuperacion` 解释为恢复期开始，而不是结束。按此规则，sub-033 的 650.585–858 s（光刺激 + 恢复）被移除，保留前置闭眼段和 621.11–650.585 s。

排除前后（全量 170 名可评价被试）：

| 组 | 排除前人数（可评价） | 排除前时长 | 排除前窗口 | 排除后人数 | 排除后时长 | 排除后窗口 | 光刺激人数 | 不可核验人数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| COVID | 87 | 42,751.3 s | 20,539 | 87 | 35,947.9 s | 17,161 | 41 | 13 |
| control | 83 | 40,468.4 s | 19,300 | 83 | 40,086.5 s | 19,109 | 2 | 0 |

- 另有 2 名对照（sub-086、sub-173）没有任何 4 s 闭眼段，排除前后均不计入；原始 87+85 中最终为 87+83。对照组还有 1 个孤立闪光标记，按 `isolated_photic` 质量事件处理，不剔除大段闭眼数据。
- 排除后每人窗口数：COVID min 24 / p10 59 / median 258；control min 35 / p10 72 / median 307。两组剩余覆盖充足，可进入主矩阵。
- `LLAMANDO` 位于闭眼段内：COVID 50 次/16 人，control 26 次/10 人；主分析只作质量标记；敏感性分析复用同一划分/模型，排除与有时长标记重叠的窗口（零时长按前后各 2 s），结果单独报告，不进入 H-005 判定。
- 试点 3 条 CUCOVID 记录在最终规则下为 941 个窗口（control 601、covid 340）。

## `LLAMANDO` 敏感性

Run `20261208-cucovid-llamando-sensitivity`（全量 170 人，store `cucovid-full-v1`，B1_A3 + LinearSVC）。排除与标记重叠的窗口（有时长按区间，零时长按前后各 2 s）：

| split/group | 损失窗口 | 受影响被试 |
| --- | ---: | ---: |
| test / control | 16 | 1/13 |
| test / COVID | 4 | 1/13 |
| train / control | 76 | 7/57 |
| train / COVID | 164 | 12/61 |
| val / control | 12 | 2/13 |
| val / COVID | 16 | 3/13 |

- 主模型在 test 上的 subject-level 指标：26 人，macro-F1 0.4933，balanced accuracy 0.5000，AUC 0.6509。
- 同一模型在过滤后的 test 上、以及过滤 train 后重拟合的模型，指标与主模型完全一致；逐被试 decision score 有 ≤0.038 的变化，但没有一个被试跨过 0 阈值。主分析保留“只作质量标记”的方案；敏感性结果单独登记，不进入 H-005 判定。
- **冻结前测试使用记录**：上述指标使用了 test split 的 26 人（13 COVID / 13 control）及标签，发生在多数据集基准协议冻结之前。CUCOVID 的正式确认性结论必须按 exploratory 处理，除非另有独立重复。

## 全量预处理与覆盖

Run `20261208-cucovid-full-preprocess`（store `cucovid-full-v1`）：170 条记录、36,270 窗口、8 张特征表。全量审计通过：COVID 87 人/17,161 窗口，control 83 人/19,109 窗口。

## 聚合表

| 数据集 | 窗口 | 伪迹剔除保留 | 质量标记（high_amp / amp_mad / clipped） | store 大小 | 特征耗时 | 峰值 RSS |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| CUCOVID | 941 | 100% | 9 / 125 / 0 | 13 MB | 0.7 s | 575 MB |

## 产物与校验

| store SHA-256 | split SHA-256 |
| --- | --- |
| `ff054b473714e3e1e368617cd83e3b8736292b0f4bc6b8fc1a149be28b858c78` | `ba31914e683ae6c0446df107f089be70c01605d78699f62d9975d8706f6f6c2b` |

每个 Run 包含 `metadata/source.tar.gz` 与 `metadata/inventory.json`。所有 Run 通过完整性复核：manifest/store SHA-256、`clipped` 掩码 SHA-256、split 哈希一致；四档与 B1/B1a 的 `window_id` 集合等于 `index.parquet`。

## 复现

```bash
PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.multidataset_pilot --config configs/clinical_binary/cucovid.yaml

PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.check_multidataset_artifacts \
  --dataset-dir /Users/zinnia/research/dataset/cucovid \
  --run-id 20261208-cucovid-rev3-pilot
```
