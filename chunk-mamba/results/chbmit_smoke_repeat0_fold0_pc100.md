# CHB-MIT Chunk-Mamba 小样本试点

> 这是固定 `repeat=0, fold=0` 上的平衡小样本试点结果，不是完整 5×5
> 患者级评测，不能直接作为正式性能结论。

## 数据与模型

- 预处理：A3，18 个双极导联，128 Hz，4 秒窗口（512 采样点）。
- 采样：训练、验证、测试各 100 个发作窗和 100 个非发作窗。
- 测试患者：`chb01, chb05, chb07, chb08, chb12`。
- 模型：CNN Patch Embedding + Local/Global Mamba。
- 配置：
  - `d_model=32`
  - `patch_length=32, patch_stride=32`，得到 16 个 Patch
  - `chunk_size=4`，得到 4 个 Chunk
  - `temporal_stride=2`，下采样后 `L'=2`
  - Global 特征宽度 `F=64`，内层宽度 `d_inner=128`
  - 总参数量：57,890
  - Global Mamba 参数量：31,552
- 训练：AdamW，`lr=1e-3`，`weight_decay=1e-2`，batch size 32，15 epochs，
  seed 123；按验证集 AUROC 选择第 10 轮。
- 运行耗时：334.1 秒（包含从 zarr 读取、滤波和 z-score 600 个窗口）。
- CUDA 峰值显存：约 329.9 MiB。

## 结果

| 数据集 | Loss | AUROC | Accuracy | Balanced Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Train | 0.5957 | 0.8084 | 0.6700 | 0.6700 | 0.6516 |
| Dev | 0.7649 | 0.6537 | 0.5950 | 0.5950 | 0.5619 |
| Test | 0.7911 | 0.5952 | 0.5400 | 0.5400 | 0.5038 |

## 观察

- 训练集与验证/测试集存在明显差距，15 个 epoch 后训练 loss 继续下降而验证效果
  回落，说明这个小样本配置容易过拟合。
- 测试 AUROC 为 0.5952，高于随机水平，但 Balanced Accuracy 和 Macro-F1 仍较弱，
  说明当前模型在跨患者小样本上只学到有限的可迁移信号。
- 同一固定划分、同样每类 100 窗的已有 CMamba 小样本结果为
  Test AUROC 0.5378、Balanced Accuracy 0.5250、Macro-F1 0.5230。
  Chunk-Mamba 本次 AUROC 和 Balanced Accuracy 更高，Macro-F1 略低；由于只跑
  一个 fold 且输入表示不同，这一比较仅作方向参考。

## 复现命令

```powershell
cd D:\PythonProject\EEG-mamba-wy
.\.venv\Scripts\python.exe -B scripts\seizure\train_chunk_mamba_smoke.py `
  --per-class 100 --epochs 15 --batch-size 32 --device cuda
```
