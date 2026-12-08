# EXP-035 多数据集预处理试点报告

状态：试点完成，未进入全量执行。日期：2026-12-08。关联 [EXP-035](EXP-035_multidataset_preprocessing_baselines.md) 与 [M-010](M-010_multidataset_preprocessing/Method.md)。本轮只验证 A0→A3 + B1/B1a/B3 的数据流、标签、通道、耗时与内存；不训练分类器，不评价性能，不修改协议。

## Run 清单

数据：`/Volumes/EAGET`（只读）。输出：`/Users/zinnia/research/dataset/<dataset>/{store,runs}`。Git commit `9f5b720ab610263c3ec84e1d50ab820bd03a9463`，工作区 dirty。

| 数据集 | Run ID | 独立单元 | train/val/test | 试点 recording |
| --- | --- | --- | --- | --- |
| CHB-MIT | `20261208-171233_multidataset-pilot-fold0_chbmit` | 23 patient（chb01+chb21 合并） | 16/3/4 | chb01_03, chb03_01, chb07_12 |
| HMC | `20261208-171233_multidataset-pilot-fold0_hmc` | 151 subject | 106/22/23 | SN002, SN032, SN043 |
| CUCOVID | `20261208-171233_multidataset-pilot-fold0_cucovid` | 170 subject | 118/26/26 | sub-001, sub-033, sub-055 |
| BCI 2a | `20261208-171233_multidataset-pilot-fold0_bci2a` | 9 subject | 6/1/2 | A02T, A03T, A05T |
| BCI 2b | `20261208-171233_multidataset-pilot-fold0_bci2b` | 9 subject | 6/1/2 | B02T, B03T, B05T |
| NMT | — | — | — | `blocked`（G1） |

每个 Run 目录包含 `splits/fold-0.json`（含 SHA-256）、`index.parquet`、`masks/{A0,A1,A2,A3}.parquet`、`features/{B1,B1a,B3}_*.parquet`、`run.json`、`dataset_card.md`、`metadata/` 与 `logs/pilot.log`。A0 波形在 `<dataset>/store/pilot-v1/eeg.zarr`，Run 只引用 `store_sha256`。

### 读取与通道映射

| 数据集 | 通道 | 原生采样率 → 128 Hz | 窗/步长 | 标签 |
| --- | --- | --- | --- | --- |
| CHB-MIT | 18 导共同双极（`T8-P8-0`→`T8-P8`） | 256 → 128 | 4 s / 2 s | seizure vs non-seizure |
| HMC | `EEG F4-M1/C4-M1/O2-M1/C3-M2` | 256 → 128 | 30 s / 30 s | W/N1/N2/N3/R |
| CUCOVID | 21 EEG（排除 ECG、`25+`） | 200 → 128 | 4 s / 2 s | COVID vs control |
| BCI 2a | 22 EEG（丢弃 3 EOG） | 250 → 128 | 4 s，cue+[2,6] | 4 类运动想象 |
| BCI 2b | `C3/Cz/C4`（丢弃 3 EOG） | 250 → 128 | 4.5 s，cue+[3,7.5] | 左右手 |

## 门槛状态

| 门槛 | 本轮结果 |
| --- | --- |
| G0 | 通过。`zarr 2.18.3`、`pyarrow 25.0.1`、`moabb 1.4.3` 加入 `multidataset` 依赖组并锁定；磁盘 ≥ 40 GB。MOABB 1.5.0 因移除 `BNCI2014001` 别名而破坏 braindecode 1.2.0 导入，故固定为 1.4.x。 |
| G1 | NMT `blocked`：`participants.tsv` 只有 `participant_id/age/sex`，无 normal/abnormal 标签。 |
| G2 | 部分通过。686 个 CHB EDF 中 683 个可映射到统一 18 导双极清单；`chb12_27/28/29.edf` 为 CS2 参考或单极导联，无法映射，需排除并报告。 |
| G3 | 未执行。本轮不做 B2/ICA，无法判定 ICA 耗时与剔除率。 |
| G4 | 试点通过。各数据集特征抽取 0.82–6.1 s（3 条 recording），远低于 1 h；全量外推仍待实测。 |
| G5 | 通过。split 以 patient/subject 为单元且互斥；四个臂共用同一候选窗口 ID；`StandardScaler` 只在训练行拟合（`src/baselines/linear_svc.py`）。新增 18 项单元测试通过，全套 104 项通过。 |
| G6 | 未通过（预期）。RQ 与多数据集 Benchmark 协议尚未登记；本轮仅试点。 |

## 逐数据集结果

### CHB-MIT

- 标签：`summary.txt` 的 Seizure Start/End；4 s 窗/2 s 步长；正类重叠 ≥ 50%，负类无重叠且距发作 ≥ 60 s，其余丢弃。
- 18 导双极：`T8-P8-0` 归一为 `T8-P8`；`--*`/`.*` 占位通道丢弃。`chb12` 中 3 个文件不可映射（见 G2）。
- 窗口：10,617（seizure 92，non-seizure 10,525）；试点记录 chb01_03、chb03_01、chb07_12。
- A2：整体保留 93.2%；**seizure 窗口仅保留 54.3%（50/92）**，chb01_03 仅 3/21。主因是 saturation 规则（`|x| > 该记录 p99.99`）。
- 耗时/内存：store 首次构建 4.6 s（复用 0.6 s），特征 6.1 s，峰值 RSS 2.1 GB。
- 阻塞：saturation 规则与发作高幅形态冲突；全量前需决定是否对 CHB 停用/放宽该规则，或把饱和判定改为逐通道掩码并在报告中重算共同分母。

### HMC

- 标签：`_sleepscoring.edf` 的 annotation；30 s epoch；W/N1/N2/N3/R。试点 3 人的 EDF annotation 与 `_sleepscoring.txt` 逐条一致（3,058 条，0 缺失/多余）；全量 151 人的同一核对在 inventory 阶段执行，但本轮只把试点 3 人的结果持久化到 store manifest。
- 窗口：3,058（N1 687、N2 979、N3 624、R 497、W 271）。
- A2：整体保留 **46.3%**；N1 15.6%、W 27.3%、N2 51.9%、N3 59.5%、R 71.6%。主因是逐记录 `median ± 8×MAD` 幅度规则；SN032 的 4 个通道均有 4.7–11.0% 样本超出阈值，导致 91.6% 窗口被拒。
- 耗时/内存：store 首次构建 6.5 s（复用 0.7 s），特征 4.1 s，峰值 RSS 1.6 GB。
- 分层口径：暂以主导分期为 stratum。151 人中主导 N2 111、W 26、N3 11、N1 3；N1 的 3 人全部落入 train，val/test 无 N1。正式执行前需确认这是否满足“按五类比例近似分层”。
- 阻塞：幅度规则对睡眠慢波/整夜漂移过于严格；全量前需修订 A2 或明确接受按臂选择后的样本构成，否则 A3 效应会被系统性筛选混杂。

### CUCOVID

- 标签：`BIDS/Covid-19`=1、`BIDS/Controls`=0；闭眼区间按 `ojos cerrados` 到下一个 `ojos abiertos`，遇 `discontinuity` 切开；窗口完整落在区间内。
- 纳入：170 人（87 COVID、83 control；sub-086、sub-173 因无完整 4 s 闭眼窗口剔除）。划分 118/26/26。
- 窗口：1,045（control 705、covid 340；试点为 sub-033 control、sub-001 covid、sub-055 control）。
- A2：保留 82.5%（control 85.7%、covid 75.9%）。
- 耗时/内存：store 首次构建 0.5 s（复用 0.08 s），特征 0.82 s，峰值 RSS 572 MB。
- **协议偏差与阻塞**：`events.tsv` 实际包含 `discontinuity`（75 人）、`photic stimulation`/`fotoestimulacion`、`recuperacion`、`LLAMANDO`，与 EXP-035 中“只有 ojos cerrados/ojos abiertos”不符。更关键的是，**39/87 名 COVID 与 2/83 名对照的闭眼区间内包含 photic stimulation**（试点 sub-033 有 556 条）。按当前闭眼规则，两组会混入不同的刺激构成，COVID vs control 可能被光刺激伪迹驱动。全量前必须排除 photic 段或单独分层，并更新 EXP-035 的事件假设。

### BCI 2a / 2b

- 读取：`.mat` 的 `trial`（1-based 试次起点）为锚点；2a `tmin/tmax=[2,6]`、22 EEG + 3 EOG；2b `[3,7.5]`、3 EEG + 3 EOG；EOG 列丢弃。
- MOABB 核对：2a 试点 3 人 × 6 run、2b 3 人 × 3 run，事件样本点最大差 **0**，通道名、250 Hz、interval 全部一致。
- 窗口：2a 864（四类各 216）；2b 1,220（left 610、right 610）。
- A2：2a 93.3%，2b 95.3%。
- B3：协方差上三角（2a 253 维、2b 6 维）已落盘；Riemannian 均值/切线空间只在训练折拟合，本轮未执行。
- 耗时/内存：2a 特征 2.2 s / 756 MB；2b 1.5 s / 637 MB。无阻塞。

## 聚合表

| 数据集 | 窗口 | A2 保留 | store 大小 | 特征耗时 | 峰值 RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| CHB-MIT | 10,617 | 93.2%（seizure 54.3%） | 93 MB | 6.1 s | 2.1 GB |
| HMC | 3,058 | 46.3% | 108 MB | 4.1 s | 1.6 GB |
| CUCOVID | 1,045 | 82.5% | 12 MB | 0.82 s | 572 MB |
| BCI 2a | 864 | 93.3% | 38 MB | 2.2 s | 756 MB |
| BCI 2b | 1,220 | 95.3% | 16 MB | 1.5 s | 637 MB |

## 窗口上限建议

试点吞吐不构成瓶颈，EXP-035 的建议上限仍可保留：CHB 100k（发作窗口全留）、HMC 全量（约 127k）、CUCOVID 全量（约 34k）、BCI 全量。当前真正的限制是 A2 的样本选择（CHB 发作、HMC 睡眠 epoch、CUCOVID 光刺激），不是运行时间或内存。

## 产物与校验

| 数据集 | store SHA-256 | split SHA-256 |
| --- | --- | --- |
| CHB-MIT | `6f800849b9224671ec2d4f76444303cb767f8b5c3c2386748c6782d9a79e5ff1` | `243f6c664cb3181ca486bdecd74aaae7e75fa3503a3a5c9f8e5575b7119a9a83` |
| HMC | `14e72be518ad8c09d4a40d6a4cf8238675ad572531c63794f2eb12d422107376` | `186600228517ec69724fcf45819807e7c25af0ad5a46056eba6b55e9b755c4fd` |
| CUCOVID | `e493b7f3c77b36dd0e4cb490273224ec09502ffd56f4168f64b99f52c35e30a2` | `c2a45e1f1a2142a12fedde30bead6095217eccbab360877a36ef0aa09286c9ee` |
| BCI 2a | `ab3fafe05ddc8c021cc2cfaf45570743b616f06a0ecc863056e603a311e6efb2` | `be6928ca7a2e2b4488d2a0dcd0de63c8101c391d8acf0d33d1458c61668dec28` |
| BCI 2b | `81174f6fb9a4c7556c0294581280a814c399660226607df26b9aa714e0211097` | `de2b7bdec5e285f9407b1bf7bf5ea8a7f216d06e0a520a19e7d8e0473507b071` |

每个 Run 还包含 `metadata/source.tar.gz`（源码快照）与 `metadata/inventory.json`。所有 Run 均通过完整性复核：manifest/store SHA-256 重算一致；split 哈希一致；A0–A3 与 B1/B1a/B3 的 `window_id` 集合等于 `index.parquet`；掩码四个臂行数一致。

复现命令（每个数据集单独进程，便于得到逐数据集峰值内存；NMT 只输出 blocked）：

```bash
for ds in chbmit hmc cucovid bci2a bci2b nmt; do
  PYTHONPATH=. uv run --locked --group multidataset \
    python scripts/multidataset_pilot.py --config configs/multidataset/$ds.yaml
done
```

验证命令：

```bash
uv run --locked --group multidataset pytest -q \
  tests/unit/test_multidataset_splits.py \
  tests/unit/test_multidataset_features.py \
  tests/unit/test_multidataset_loaders.py \
  tests/unit/test_multidataset_store.py

for ds in chbmit hmc cucovid bci2a bci2b; do
  PYTHONPATH=. uv run --locked --group multidataset \
    python scripts/check_multidataset_artifacts.py \
    --dataset-dir /Users/zinnia/research/dataset/$ds
done
```

## 未执行与待决

- 测试单元的标签只用于冻结分层划分（CHB 发作负担、HMC 主导分期、CUCOVID 分组）；未读取测试波形或窗口标签，未为 test split 构建 store/特征、未训练模型。
- 未训练分类器、未评价 macro-F1/CI；H-A/H-B 尚无结果。
- 未执行 B2/ICA（G3）与 B3 切线空间训练；B3 仅保存协方差特征。
- NMT 仍阻塞；G6 的 RQ/Benchmark 协议未登记，全量执行前必须完成。
- 全量前需决定：CHB saturation 规则、HMC 幅度规则、CUCOVID photic 区间处理；这三项属于协议变更，需授权并更新 EXP-035/M-010。
- 试点结束后 `/Volumes/EAGET` 已卸载；再次运行前需重新挂载原始数据盘。已生成的 store/特征/掩码不受影响。
- 未执行 `git commit`/`git push`；源码、配置与文档留在工作区。
