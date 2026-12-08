# 数据集目录（Data Catalog）

状态：2026-12-08 执行。本文件是**数据集现状的唯一来源**（single source of truth）。协议规则见 [Benchmark Protocol](01_Benchmark_Protocol.md)；跨数据集结果见 [Results Matrix](08_Results_Matrix.md)。BP-001 / BP-002 只作为协议 ID 引用，不再作为数据集状态的分区；DEAP 与六个多数据集任务在这里地位相同。

机器可读版本：`/Users/zinnia/research/dataset/catalog.csv`。每个数据集目录另有 `dataset_description.json`、`manifest.csv`、`README.md`。

## 1. 当前 Benchmark 数据集

| dataset_id | 名称 | 任务 | 独立单元 / n | 通道 | 原生→项目采样率 | 窗口 / 步长 | 划分 | Store | 状态 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `deap` | DEAP | valence / arousal 二分类 | subject / 32 | 32 EEG | 128→128 Hz | 1 s / 1 s（60 s trial） | 被试内 24/8/8；跨被试 20/6/6 | `processed/deap` | 180 个正式 Run（v2.0）；v2.1/v2.2 增加 Conformer/FAT/EEGMamba |
| `chbmit` | CHB-MIT | seizure vs non-seizure | patient / 22 Primary | 18 双极 | 256→128 Hz | 4 s / 2 s | 5 折 × 5 次 grouped CV | `chbmit-primary-v1` | Primary 22 人完成；chb09 Exploratory |
| `hmc` | HMC | 5 类睡眠分期 | subject / 151 | 4 EEG | 256→128 Hz | 30 s / 30 s | 106 / 22 / 23 | `hmc-full-v1` | 正式 B1 完成 |
| `cucovid` | CUCOVID | COVID vs control | subject / 170 | 21 EEG | 200→128 Hz | 4 s / 2 s | 118 / 26 / 26 | `cucovid-full-v1` | 正式 B1 完成；exploratory |
| `bci2a` | BCI Competition IV 2a | 4 类运动想象 | subject / 9 | 22 EEG | 250→128 Hz | 4 s / 4 s（cue+[2,6]） | LOSO 9 折 | `bci2a-full-v1` | 正式 LOSO 完成 |
| `bci2b` | BCI Competition IV 2b | 2 类运动想象 | subject / 9 | 3 EEG | 250→128 Hz | 4.5 s / 4.5 s（cue+[3,7.5]） | LOSO 9 折 | `bci2b-full-v1` | 正式 LOSO 完成 |
| `nmt` | NMT | normal vs abnormal | recording / 2417 | 19 EEG | 200→128 Hz | 4 s / 2 s | 1692 / 363 / 362 | `nmt-full-v1` | seed 42 完成；43/44 待补 |

### 1.1 数据质量、排除与已知问题

- **DEAP**：官方预处理版 32 被试 × 40 trial；32 导 EEG + 8 导外周，只使用 32 导 EEG。标签规则为 low ≤ 5 / high > 5：valence 572 low / 708 high（16 个恰等于 5），arousal 543 low / 737 high（17 个恰等于 5）。历史文档中 724/556、754/526 是 `high ≥ 5` 的旧口径，不再作为当前计数。
- **CHB-MIT**：683/686 个 EDF 可映射到 18 导共同双极；`chb12_27/28/29` 因 CS2 参考/单极导联排除，涉及 13 次发作。chb09 在通道级规则下仅 62/139 个发作窗口有效（44.6%），归档为 Exploratory，不进入 Primary 主分析。Primary A3 发作窗口保留 5,296/5,515（96.0%），non-seizure 保留 99.72%。
- **HMC**：151 人、4 导、30 s epoch；SN032 因 EDF 削顶仅保留 97/1188 个 epoch（8.2%），主方案保留并做纳入/排除敏感性分析（val macro-F1 0.6216 vs 0.6220）。W/N1 的保留率低于 N2/N3/R。
- **CUCOVID**：原始 172 人（87+85），可评价 170 人（87 COVID / 83 control）；只取无光刺激闭眼静息段，排除 photic/recovery 与不可核验边界。13 名 COVID、0 名 control 存在不可核验边界；2 名 control 没有 4 s 闭眼段。`LLAMANDO` 主分析只作质量标记。test 26 人在协议冻结前用于敏感性分析，因此正式结论按 exploratory 报告。
- **BCI 2a/2b**：A2 硬剔除 0 个窗口；仅有 `amp_mad` 质量标记。2a 2,592 窗口（9 人 × 4 类 × 72），2b 3,680 窗口。事件对齐用 MOABB 1.4.3 核对，试点最大差 0。
- **NMT**：2417 条 recording、2002 normal / 415 abnormal；1 条 train normal 记录仅 3.685 s，无 4 s 窗口（1400/1401 可切窗）。源 EDF 头标 `uV`，但 16-bit 计数对应约 ±3 mV 满量程，按 `unit_scale: 1000` 转为 µV；EDF physical min/max 等于各通道数据范围，关闭 `use_edf_rails`，A2 只硬剔除 NaN/Inf 与平直。

**许可**：DEAP 仅学术研究 EULA，限制再分发；CHB-MIT 为 ODC-By 1.0；HMC 为 CC BY 4.0；CUCOVID 为 CC0 1.0；BCI 2a/2b 为 CC BY-ND 4.0，衍生数据再分发需单独核对；NMT 为 CC BY 4.0。逐数据集许可证、来源与 `redistributable` 以 `catalog.csv` / `dataset_description.json` 为准。

## 2. 目录布局

```
/Users/zinnia/research/dataset/
  catalog.csv                     # 每个数据集一行
  _assets/                        # eegmmidb、pretrained 等非 benchmark 资产
  <dataset_id>/
    dataset_description.json      # 数据集级元数据
    manifest.csv                  # 文件/产物 -> SHA-256/字节/来源
    README.md                     # dataset card
    raw -> <source>               # 原始数据只读入口
    store/<store_id>/             # A0 波形（zarr；DEAP 为 processed cache）
    runs/<run_id>/                # 每次运行产物
```

`raw` 是符号链接：DEAP 指向 `data_preprocessed_matlab`，其余指向 `/Volumes/EAGET/...`。U 盘卸载后该链接悬空，但 `store/` 与 `runs/` 仍在本地磁盘。

## 3. 记录文件

### `catalog.csv`

一行一个数据集，列：`dataset_id, name, task, unit, n_units, channels, native_sfreq, sfreq, window_s, step_s, split, split_sha256, store_id, store_sha256, status, license, redistributable, root, manifest`。

### `dataset_description.json`

数据集级元数据，字段包括 `DatasetID`、`Name`、`Task`、`Unit`、`NUnits`、`Channels`、`NativeSamplingRate`、`SamplingRate`、`WindowSeconds`、`StepSeconds`、`Split`、`SplitSHA256`、`StoreID`、`StoreSHA256`、`Source`、`License`、`Status`、`Exclusions`。许可证未核实的字段标 `TODO`，不臆造。

### `manifest.csv`

逐产物记录：`dataset_id, kind, path, target, sha256, bytes, source, license, notes`。`kind` 为 `raw` / `store` / `processed` / `run` / `record`。Store 的 SHA-256 直接取自 `store_manifest.json`；Run 的 SHA-256 取 `metrics.json`（存在时）；raw 目录在只读 U 盘上，不计算目录级校验和。

## 4. `data/` 符号链接

项目 `data/` 下只放相对符号链接，不放实体文件：

```
data/
  deap -> ../../dataset/DEAP
  chbmit -> ../../dataset/chbmit
  hmc -> ../../dataset/hmc
  cucovid -> ../../dataset/cucovid
  bci2a -> ../../dataset/bci2a
  bci2b -> ../../dataset/bci2b
  nmt -> ../../dataset/nmt
  deapdata -> ../../dataset/DEAP/data_preprocessed_matlab
  raw -> ../../dataset/DEAP/data_original
  processed -> ../../dataset/processed
  eegmmidb-1.0.0 -> ../../dataset/_assets/eegmmidb-1.0.0
  pretrained -> ../../dataset/_assets/pretrained
```

`deapdata`、`raw`、`processed` 是兼容旧入口的别名；新代码优先使用 `data/<dataset_id>/`。

## 5. 其他本地数据（未纳入当前 Benchmark）

这些目录存在，但不参与当前 RQ / 结果矩阵；不要把它们和七个 benchmark 数据集混在一起报告。

| 数据 | 本地位置 | 状态 |
| --- | --- | --- |
| DREAMER | `/Users/zinnia/research/dataset/DREAMER` | 本地评估入口已用人工 MATLAB 数据验证；官方文件需授权，未取得 |
| FACED | `/Users/zinnia/research/dataset/FACED` | 公开结构预检；未批量导入波形 |
| SEED / SEED-IV / SEED-V | `/Users/zinnia/research/dataset/SEED*` | 本地目录存在；SJTU 许可，未接入当前 protocol |
| MAHNOB-HCI | `/Users/zinnia/research/dataset/MAHNOB-HCI` | 本地目录存在；EULA 限制，未接入 |
| MPED | `/Users/zinnia/research/dataset/MPED` | 本地目录存在；未接入 |
| SeizeIT2 / Helsinki / Nakanishi2015 / BNCI2014_004 | `/Volumes/EAGET/...` | 原始盘存在；未纳入当前 benchmark |
| harmnqeeg_cross_spec / 脑电-精分双向 | `/Volumes/EAGET/...` | 原始盘存在；未审计，不引用 |

## 6. 维护方式

```bash
cd /Users/zinnia/research/EEG-mamba
uv run --locked python tools/build_dataset_records.py   # catalog + per-dataset records + data/ links
uv run --locked python tools/build_results_matrix.py    # docs/08_Results_Matrix.csv
```

新增数据集时，在 `tools/build_dataset_records.py` 的 `DATASETS` 中增加一条 spec，建好 `<dataset_id>/store` 与 `runs`，再运行脚本。不要手工编辑 `catalog.csv` 或 `manifest.csv`；它们由脚本生成。

## 7. 校验

```bash
# data/ 下只能有符号链接
find data -maxdepth 1 -mindepth 1 ! -type l

# 每个数据集记录可解析
for d in deap chbmit hmc cucovid bci2a bci2b nmt; do
  python -m json.tool /Users/zinnia/research/dataset/$d/dataset_description.json >/dev/null
  test -s /Users/zinnia/research/dataset/$d/manifest.csv
done

# 结果矩阵可解析
python -c "import pandas as pd; print(pd.read_csv('docs/08_Results_Matrix.csv').shape)"
```
