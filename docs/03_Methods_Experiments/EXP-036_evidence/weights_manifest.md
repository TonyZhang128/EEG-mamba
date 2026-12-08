# EXP-036 预训练权重清单

下载日期：2026-12-08。全部文件仅本地只读核验：Safetensors 头部可解析，`.pth` 为可读的 PyTorch zip；未加载进模型、未前向、未训练。权重与波形均不提交仓库（`.gitignore` 已排除 `data/*`、`*.pth`、`*.ckpt`）。

| 模型 | 本地文件 | 大小（bytes） | SHA-256 | 来源 | 上游版本 | 许可证 | 用途 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EEGMamba | `data/pretrained/eegmamba/pretrained_EEGMamba.pth` | 13,313,895 | `b452bb29ecf1d6131ba82a50c6e13823ec1d660d9009d013e691d19b2916f4fe` | [HF weighting666/EEGMamba](https://huggingface.co/weighting666/EEGMamba) | HF `0b060d87acd6f23bf1d0b852bf1726064f335f97`；代码 `dbc83fa` | MIT | 基础模型对照；本仓库已在 M-006/EXP-004 使用 |
| FEMBA base（TUAB） | `data/pretrained/femba/TUAB_FEMBA_base.safetensors` | 186,477,548 | `f9c670bd200080cae3d417dc49baa0f1347bfa728d2236fd8a97ab0d40772733` | [HF PulpBio/FEMBA](https://huggingface.co/PulpBio/FEMBA) `TUAB/FEMBA_base.safetensors` | HF `8c84bf16d8c98c4e17fa2425d27895ff6d7460ac`；代码 `d4484fe` | CC-BY-ND-4.0 | 异常/癫痫方向 frozen 或 fine-tune 对照 |
| FEMBA base（TUSL） | `data/pretrained/femba/TUSL_FEMBA_base.safetensors` | 186,477,548 | `3a35b63ab5fcdb2ad33aaec3f6cd2b86302e1274657163f18802db6114d055a2` | [HF PulpBio/FEMBA](https://huggingface.co/PulpBio/FEMBA) `TUSL/FEMBA_base.safetensors` | 同上 | CC-BY-ND-4.0 | 睡眠分期（HMC）对照 |
| LuMamba | `data/pretrained/lumamba/LuMamba_LeJEPA_reconstruction_128slices.safetensors` | 16,793,276 | `72b97c9b9cb1ff67b8fafbdd183d5f4016285fd4cd97bdb467defd8d404b89fa` | [HF PulpBio/LuMamba](https://huggingface.co/PulpBio/LuMamba) | HF `fd3da57e346d4930b8cec5629ebeb14512b0d809`；代码 `d4484fe` | CC-BY-ND-4.0 | 拓扑不变基础模型对照 |
| SAMBA-2s | `data/pretrained/samba/SAMBA-2s.safetensors` | 4,280,064 | `b8bd7eeda94944872199b3604050cb1acc391c6d1d657a846554b0bd66f811d1` | [HF Dcode-AI/SAMBA-2s](https://huggingface.co/Dcode-AI/SAMBA-2s) | HF `e5532879765b4809b77b3c6c605e41348e8887ba`；代码 `096c92f` | 未明确 | 短窗基础模型对照 |
| SAMBA-100s | `data/pretrained/samba/SAMBA-100s.safetensors` | 4,257,540 | `e0d5fb8df308c2c11438cb1199ff1c372ed77f7c868acea036c5e7c2216ce6d4` | [HF Dcode-AI/SAMBA-100s](https://huggingface.co/Dcode-AI/SAMBA-100s) | HF `3a235a136b3c1c19e23249ff7b4f48cdf93e8912`；代码 `096c92f` | 未明确 | 长窗基础模型对照 |
| EEG-Mamba-S | `data/pretrained/eeg-mamba-s/chbmitmodel.pth` | 4,518,469 | `bfb4f81adacd694cb3b0c5207790a97db5cfee2372ab1d1d1017ddad4aecf32c` | [GitHub majoanne/EEG-Mamba-S](https://github.com/majoanne/EEG-Mamba-S) `chbmitmodel.pth` | 仓库 `352f5da`（default branch `master`） | 未明确 | CHB-MIT 任务参照；模型输入为 2 通道，不能直接套本地 18 导 |

## 未下载

- `FEMBA_large`（TUAB/TUSL，各 294 MB）与 `TUAR` 权重：本阶段只用 base；需要更大容量或伪迹任务时再取。
- `LuMamba` 的另外三个变体：只取 `LeJEPA_reconstruction_128slices`，其余按需。
- EEG-ConvMamba、EvoBrain、MSGM、SUMamba、SMEEG、SlimSeiz：仓库未提供权重。
- NeuralNet/任务专用 checkpoint 以外的代码仓库：只记录 commit，不克隆；需要运行时再固定版本获取。

## 许可证边界

- FEMBA/LuMamba 代码为 Apache-2.0，权重为 **CC-BY-ND-4.0**：可原样使用与再分发，但不得发布基于权重的衍生模型。若后续对 Mamba 的修改涉及发布权重，需重新评估。
- SAMBA、EEG-Mamba-S 及多数任务仓库无明确 LICENSE：仅按“公开可见”记录，不视为开源；不随仓库分发，不用于再发布。
- 权重下载不等于获得数据授权；原始数据集仍按各自许可使用。
