# NMT 纳入门槛（G1）审计摘要（2026-12-08）

结论：**NMT 纳入门槛通过**。完整机器可读证据见 [`nmt_g1_audit.json`](nmt_g1_audit.json)，审计脚本为 [`scripts/clinical_binary/nmt_g1_audit.py`](../../../../scripts/clinical_binary/nmt_g1_audit.py)。

## 来源版本

| 项目 | 值 |
| --- | --- |
| Zenodo record | [10909103](https://zenodo.org/records/10909103)（DOI `10.5281/zenodo.10909103`） |
| 容器文件 | `NMT.zip`，13,415,695,628 bytes |
| 成员路径 | `nmt_scalp_eeg_dataset/Labels.csv` |
| 本地文件 SHA-256 | `41e1364f443dc332977c98f68dac4d21fe5de1e8d45b95058c7f584b77a4f036` |
| 大小 / CRC32 | 83,804 bytes / `f67b51bf` |
| 本地路径 | `/Users/zinnia/research/dataset/nmt_source/zenodo-10909103/Labels.csv` |
| 获取方式 | HTTP Range 读取 zip 中央目录后仅取该成员，未下载完整 zip |
| 版本标识 | Zenodo API 未提供独立 version 字段；以 record ID + DOI + 成员路径 + SHA-256/CRC32 作为可复核的版本标识 |

`Labels.csv` 列：`recordname,label,age,gender,loc`，共 2417 行。`loc` 是原始作者的 train/eval 划分（2232 / 185），本仓库不用于本地划分。

## 匹配（recordname ↔ BIDS `OriginalFilename`）

| 指标 | 值 |
| --- | --- |
| `Labels.csv` 行数 / 唯一 `recordname` | 2417 / 2417 |
| 本地 BIDS subject / sidecar 数 | 2417 / 2417 |
| 唯一匹配 | **2417** |
| 匹配率 | **1.000000** |
| `recordname` 重复 | 0 |
| `OriginalFilename` 重复 | 0 |
| 标签无 sidecar | 0 |
| sidecar 无标签 | 0 |
| sidecar 读取错误 | 0 |
| 一个 subject 多条 recording | 0 |

## 标签与被试分组

| 项目 | 值 |
| --- | --- |
| normal / abnormal | **2002 / 415**（4.8:1） |
| 每个标签的 subject 数 | normal 2002 / abnormal 415 |
| subject 总数 | 2417（1 被试 = 1 recording） |
| 性别 | male 1608 / female 808 / not specified 1 |
| 年龄 | 0–96 岁，中位 21，缺失 0 |
| 原始 `loc` | train 2232 / eval 185 |

分组键：BIDS `sub-*` 即 subject，同时是该被试唯一 recording 的 ID。本地 70/15/15 分层划分为 train 1692（1401 normal / 291 abnormal）、val 363（301/62）、test 362（300/62），seed 42。

## EDF 覆盖

- 全部 2417 个 sidecar：`SamplingFrequency=200.0`、`EEGChannelCount=21`（19 导 EEG + 滤波/伪迹剔除参考）。
- 时长：最短 3.685 s，中位 700.995 s，最长 6747.995 s；合计 488.96 h。极短记录可能没有 4 s 窗口。
- 24 个等距 EDF 头抽样：24/24 为 200 Hz、21 导，通道集合完全一致（`FP1…CZ,A1,A2`）。

## 幅度标度与削顶

- EDF 头的 physical dimension 写作 `uV`，但 16-bit 计数覆盖约 ±3 的物理范围；若数值实为 mV，16-bit LSB≈0.05–0.1 µV（符合临床 EEG ADC），典型 std 约 40–700 µV；若按字面 `uV`，LSB≈0.0001 µV 且典型 std≈0.1 µV，不符合。故按 mV 处理，加载时乘 1000 转为 µV（配置 `unit_scale: 1000.0`）。
- NMT EDF 的 physical min/max 等于各通道自身数据范围，数字上下限不构成可核验的 ADC 饱和；配置 `artifacts.use_edf_rails: false`，伪迹剔除规则只硬剔除 NaN/Inf 与平直（std < 1 µV）。
- 这两项是数据集级实现选择，已写入配置与 Run 元数据；正式冻结前需用更多记录或源文档复核标度。

## 后续覆盖核验

多数据集基准协议 v1.3（BP-002）的 NMT 标签/被试覆盖核验 Run `20261208-nmt-coverage` 通过：train normal/abnormal 1401/291、val 301/62、test 300/62；每 split 两类均出现；1 条 train normal 记录 3.685 s 无 4 s 窗口。证据见 [`nmt_coverage.json`](nmt_coverage.json)。

## 复现

```bash
PYTHONPATH=. uv run --locked --group multidataset \
  python -m scripts.clinical_binary.nmt_g1_audit \
    --bids-root /Volumes/EAGET/NMT \
    --labels-csv /Users/zinnia/research/dataset/nmt_source/zenodo-10909103/Labels.csv \
    --out docs/03_Methods_Experiments/clinical_binary/EXP-042_evidence/nmt_g1_audit.json \
    --header-sample 24
```
