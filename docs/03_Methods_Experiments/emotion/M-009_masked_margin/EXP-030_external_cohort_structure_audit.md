# EXP-030 · 独立队列的公开结构核查

状态：结构预检。关联 [EXP-011](../M-008_fixed_margin/EXP-011_dreamer_external_validation.md)。

## 判定

现有 DREAMER 方案仍需访问授权。另查可公开研究的 FACED 和 DENS，优先核对数据许可、语义标签（个体自评还是刺激固定赋值）、共同刺激键、设备和时间。核查只读取小体积目录和 BIDS 标签字典；不打开试次标签和值，不请求波形或大规模数据。不使用数据集网站的自动生成摘要当作唯一来源。

若全部标签来自刺激级固定标签，则每列观测均为 0 或均为 1，固定列和时全部可观测格子固定，唯一布局一般使 e=1。该数据不能验证个体×刺激反应。即使参与者/视频数足够，也需查每试次的独立标签来源、缺失和刺激顺序。

## 数据量和权限

FACED 与 DENS 的公开 NEMAR 副本可用于计划。FACED 目录约 31.4 GB，DENS 约 4.46 GB。当前没有授权批量导入波形。允许结构预检不意味着当前冻结 14 导、60 秒对应的 DREAMER 模型可直接用于这些队列。通道、频率或刺激窗不一致时，在读取独立标签前另写迁移设计。

## 预检结果

固定版本 FACED v1.1.4 确认 123 个被试目录，许可 CC BY 4.0。BIDS 事件字典有 video_index、Valence、Arousal、Liking、Familiarity 等，另有 emotion_label 和 binary_label。前者的个体自评才是目标标签候选。DENS v1.0.0 确认 40 个目录、CC0、单个被试示例含独立行为文件与事件文件。DENS 尚未核对完整刺激对齐，两队列都未请求个体波形或试次标签。九个小文件均有来源与哈希。

- [元数据清单](../../../../runs/exp-030/20261203-041853_external-design-metadata_14dd9c58)
- [FACED NEMAR DOI](https://doi.org/10.82901/nemar.nm000112) · [DENS NEMAR DOI](https://doi.org/10.82901/nemar.on003751)
