# CHB-MIT 预处理试点报告

状态：试点完成（2026-12-08）。关联 [EXP-037 CHB-MIT 预处理有效性基线](../EXP-037_chbmit_preprocessing_baseline.md)；协议见 [癫痫检测协议](../../../01_benchmark/03_2_seizure.md) 与 [划分与预处理](../../../01_benchmark/02_splits_preprocessing.md#3-chb-mit)。本报告只验证 A0→A3 + B1/B1a 的数据流、标签、通道、耗时与内存，不训练分类器。

## Run 清单

数据：`/Volumes/EAGET`（只读）。输出：`/Users/zinnia/research/dataset/chbmit/{store,runs}`。Git commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`，工作区 dirty。

| rev1 Run ID | 独立单元 | train/val/test | 试点 recording |
| --- | --- | --- | --- |
| `20261208-174014_multidataset-pilot-rev1-fold0_chbmit` | 23 patient（chb01+chb21 合并） | 16/3/4 | chb01_03, chb03_01, chb07_12 |

Run 目录包含 `splits/fold-0.json`（含 SHA-256）、`index.parquet`、`masks/{A0,A1,A2,A3}.parquet`、`features/{B1,B1a}_*.parquet`、`run.json`、`dataset_card.md`、`metadata/`（含 `chb_montage_audit.json`）与 `logs/pilot.log`。格式基线波形在 `chbmit/store/pilot-v2/eeg.zarr`，另存逐采样 `clipped` 掩码；Run 只引用 `store_sha256`。

## 读取与通道映射

| 通道 | 原生采样率 → 128 Hz | 窗/步长 | 标签 |
| --- | --- | --- | --- |
| 18 导共同双极（`T8-P8-0`→`T8-P8`） | 256 → 128 | 4 s / 2 s | seizure vs non-seizure |

## 共享试点条件

- G0（环境与依赖）：通过。`zarr 2.18.3`、`pyarrow 25.0.1`、`moabb 1.4.3` 加入 `multidataset` 依赖组并锁定；磁盘 ≥ 40 GB。
- G4（特征抽取时限）：试点通过。CHB 特征抽取 6.2 s（3 条 recording），全量外推仍待实测。
- G5（泄漏审计）：通过。split 以 patient 为单元且互斥；四档共用同一候选窗口 ID；`StandardScaler` 只在训练行拟合。
- G6（激活）：通过（2026-12-08）。RQ-005/H-005 已登记，多数据集基准协议 v1.3 已冻结。

## CHB 导联映射核验（G2）

通过（带排除）。686 个 CHB EDF 中 683 个可映射到统一 18 导双极清单；`chb12_27/28/29.edf` 为 CS2 参考或单极导联，已从主分析排除，涉及 13 次发作（6+1+6）。`chb12` 纳入 21 个文件、27 次发作。

## 伪迹剔除规则修订与对照

修订后硬剔除只保留：NaN/Inf、平直（std < 1 µV）、原始 EDF 可核验 ADC 削顶。高幅值（记录 p99.99）和 `median ± 8×MAD` 只写质量标记；CHB 不使用幅度规则。格式基线 store 保存逐采样 `clipped` 掩码（EDF 数字 min/max rail，按 128 Hz max-pool）。多数据集基准协议 v1.1 起 CHB 改为通道级：窗口内 ≥9/18 通道同时满足非削顶、非平直、非 NaN/Inf 才保留；被屏蔽通道的特征记 NaN，训练折中位数填补。

下表“新伪迹剔除（仅削顶）”是 v1.0 的窗口级试点对照：

| recording | 旧伪迹剔除（p99.99 硬剔除）non-seizure | 旧 seizure | 新伪迹剔除（仅削顶）non-seizure | 新 seizure |
| --- | ---: | ---: | ---: | ---: |
| chb01_03 | 1649/1718 | **3/21** | 1718/1718 | **21/21** |
| chb03_01 | 1694/1712 | 22/27 | 1694/1712 | 22/27 |
| chb07_12 | 6506/7095 | 25/44 | 6322/7095 | 25/44 |
| **合计** | 9849/10525 | **50/92** | 9734/10525 | **68/92** |

- `chb01_03` 的 18 个旧拒绝发作窗口全部由 p99.99 触发；新规则下 21/21 全部保留。
- 按 patient 汇总（试点）：chb01 21/21（100%）、chb03 22/27（81.5%）、chb07 25/44（56.8%）。三个试点 patient 均满足“≥5 个发作窗口且保留率 ≥50%”的覆盖下限。
- 新规则下剩余 24 个拒绝发作窗口全部是 `chb03_01`/`chb07_12` 中可核验的 EDF 削顶，不是幅度标记。
- 主结果分母统一为完整预处理保留窗口（伪迹剔除/完整预处理掩码相同）；格式基线/滤波在同一候选窗口集合上重算指标，并另报各臂全集指标与类别保留率。
- 新伪迹剔除还标记了 698 个高幅值窗口（质量标记，不剔除）和 4 个平直窗口。

## 覆盖核验与队列

CHB v1.1 逐人 candidate/valid 表见 `runs/20261208-chbmit-full-coverage-chlevel-v11/run.json:by_patient`；通道级规则为窗口内 ≥9/18 通道有效。核验只读取 138 个含发作 EDF。

| patient | seizure valid/candidate | retention | pass |
| --- | ---: | ---: | --- |
| chb01 | 327/327 | 1.000 | yes |
| chb02 | 88/88 | 1.000 | yes |
| chb03 | 205/206 | 0.995 | yes |
| chb04 | 158/191 | 0.827 | yes |
| chb05 | 180/281 | 0.641 | yes |
| chb06 | 80/80 | 1.000 | yes |
| chb07 | 121/164 | 0.738 | yes |
| chb08 | 462/462 | 1.000 | yes |
| chb09 | 62/139 | 0.446 | **no** |
| chb10 | 226/226 | 1.000 | yes |
| chb11 | 402/405 | 0.993 | yes |
| chb12 | 507/507 | 1.000 | yes |
| chb13 | 275/275 | 1.000 | yes |
| chb14 | 87/87 | 1.000 | yes |
| chb15 | 1007/1007 | 1.000 | yes |
| chb16 | 49/49 | 1.000 | yes |
| chb17 | 149/149 | 1.000 | yes |
| chb18 | 160/160 | 1.000 | yes |
| chb19 | 87/119 | 0.731 | yes |
| chb20 | 151/151 | 1.000 | yes |
| chb22 | 102/102 | 1.000 | yes |
| chb23 | 215/215 | 1.000 | yes |
| chb24 | 258/264 | 0.977 | yes |

v1.1 将失败 patient 从 5 名降到 1 名（chb09 62/139，44.6%）；其余 22 人全部通过。多数据集基准协议 v1.2 决定将 chb09 排除出 Primary Cohort、归档为 Exploratory；不降低 9/18 与 50% 门槛。最终队列清单：`data/chbmit/preprocessed/20261208-chbmit-cohort-v12/metadata/chbmit_cohort.json`。Primary Cohort 22 人，平均有效通道 10.83–18.00；Exploratory Cohort 仅 chb09（139 个候选窗口，62 个有效，平均有效通道 8.46），其窗口保留在 `metadata/chb09_exploratory_windows.parquet`，不进入主分析。

## 全量预处理

Run `20261208-chbmit-primary-full-preprocess`（store `chbmit-primary-v1`）：22 人、654 recording、1,613,363 窗口；完整预处理 seizure 5,296/5,515（96.0%）、non-seizure 99.72%；8 张特征表。

## 聚合表

| 数据集 | 窗口 | 伪迹剔除保留 | 质量标记（high_amp / amp_mad / clipped） | store 大小 | 特征耗时 | 峰值 RSS |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| CHB-MIT | 10,617 | 92.3%（seizure 73.9%） | 698 / 0 / 813 | 101 MB | 6.2 s | 1.9 GB |

## 产物与校验

| store SHA-256 | split SHA-256 |
| --- | --- |
| `ca5b4c98887e647e50fb8c695927c584d04eb8a8a23bb44499f9f7cc2ef8c248` | `b5267636a1b49f70a3d137e65d110ca31346c40b814ffda10f2485a233cf30e4` |

每个 Run 包含 `metadata/source.tar.gz`（源码快照）、`metadata/inventory.json`（含排除原因与分组审计）和 `metadata/chb_montage_audit.json`。所有 Run 通过完整性复核：manifest/store SHA-256、`clipped` 掩码 SHA-256、split 哈希一致；四档与 B1/B1a 的 `window_id` 集合等于 `index.parquet`。

## 复现

```bash
PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.multidataset_pilot --config configs/seizure/chbmit.yaml

PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.cross_task.check_multidataset_artifacts \
  --dataset-dir /Users/zinnia/research/dataset/chbmit \
  --run-id 20261208-174014_multidataset-pilot-rev1-fold0_chbmit
```
