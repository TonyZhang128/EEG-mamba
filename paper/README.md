# ICML 2027 历史稿件（暂停投稿）

**When Scoring Changes the Winner in EEG Emotion Recognition**

2026-12-02 起暂停投稿与写作。此目录保留前一轮评估审计稿件。当前实证工作见 [EXP-005](../docs/03_Methods_Experiments/emotion/M-007_conditional_eeg/EXP-005_individual_response_discrimination.md)。

稿件按 ICML 2027 的 **Datasets, Evaluations and Benchmarks** 类别准备。主结果是 DEAP 在固定预测下的评分与排序敏感性审计，论据来自既有的九种配置、两项任务和两种评估协议。EEGMamba 暂无正式结果，稿件没有用 Smoke Test 推断性能。

## 文件

- [匿名 PDF](manuscript/anonymous.pdf) 使用官方 ICML 2027 样式，正文结束于第 5 页，附参考文献和附录共 8 页。含 Impact Statement 和 AI Disclosure Statement。
- [匿名复现 ZIP](supplementary/anonymous-reproduction.zip) 包含解析与评分代码、历史训练配置和聚合 CSV。附件从新目录解压后可逐字节再生正文图与 LaTeX 表。历史训练入口已在本机用 EEGNet、CPU、1 被试和 2 epoch 通过 Smoke Test。
- [LaTeX 源文件](manuscript/main.tex)、[参考文献](manuscript/references.bib) 和 [复现说明](supplementary/README.md)。

## 证据

| 分析 | 可核对记录 |
| --- | --- |
| 180 个归档 Run 的四口径复算、模型排序、被试簇 bootstrap | [Run 与 SHA-256 清单](../runs/exp-002/20261202-180838_aggregation-audit_72dd1028) |
| FAT 两条训练臂与同轨迹选模复算 | [Run 与 SHA-256 清单](../runs/exp-002/20261202-180838_fat-selection-audit_b5c48877) |
| 归档预测、LibEER SVM 论文均值与试次身份阳性对照 | [EXP-002](../docs/03_Methods_Experiments/emotion/EXP-002_deap_diagnosis.md) |
| FAT 公开代码与全量结果缺口 | [EXP-003](../docs/03_Methods_Experiments/emotion/EXP-003_deap_gap_analysis.md) |

两项复算重复运行所得 CSV 完全一致，最终两次运行的 22 个文件均通过 SHA-256 清单校验。另用 scikit-learn 和独立排名计算复核 144 项分数、24 组排名对照。仓库 70 项 pytest 测试全部通过。附件的历史训练源码依赖本地 Git 枚举，已在说明中补上初始化命令。首次 Smoke 的失败产物与后续成功的 Smoke 都保留在 [附件验证目录](../runs/icml-supplement-smoke)。

## 投稿前由作者确认

- PDF 和可选代码附件已本地准备。请作者核定结论、署名、共同作者同意情况和 AI 披露的完整性。稿件证据限于 DEAP，共享刺激条件下的跨被试结果无法推断新刺激或跨数据集性能。
- 官方公告列出的 OpenReview 开放日期为 **2027 年 1 月 8 日**。摘要截止 **1 月 15 日 19:59**，全文截止 **1 月 23 日 19:59**，均为北京时间。正式提交前核对最新公告和作者账号。 [征稿启事](https://icml.cc/Conferences/2027/CallForPapers) · [作者说明](https://icml.cc/Conferences/2027/AuthorInstructions) · [AI 披露](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors) · [OpenReview](https://openreview.net/group?id=ICML.cc/2027/Conference)

## 本地重建

从仓库根目录执行以下命令。生成 PDF 后将构建目录中的 main.pdf 复制到 manuscript/anonymous.pdf。

~~~bash
uv run --locked python paper/manuscript/build_evidence.py \
  runs/exp-002/20261202-180838_aggregation-audit_72dd1028 \
  runs/exp-002/20261202-180838_fat-selection-audit_b5c48877
(cd paper/manuscript && tectonic --outdir /tmp main.tex)
~~~
