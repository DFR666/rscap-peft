# E0 环境与数据自检报告（进行中）

- 日期：2026-12-15
- 方案版本：v1.2
- 机器：联想 Y7000P（Windows），NVIDIA GeForce RTX 4060 Laptop GPU

## 1. 硬件与系统

| 项目 | 结果 | 说明 |
|---|---|---|
| GPU | RTX 4060 Laptop GPU，**8188 MiB** 显存，驱动 573.24 | `nvidia-smi` 确认；WMI 的 AdapterRAM 只报 4GB 是 32 位限制，以 nvidia-smi 为准 |
| 磁盘 | C: 49.9GB 可用；D: 233.8GB；E: 245.2GB | 项目与数据放 E:（工作区）；C 盘空间偏紧 |
| WSL | **被本机安全策略禁用**（`wsl.exe` 在黑名单中，无法从命令行启动） | 改走 **Windows 原生**路线；本方案不依赖 mamba/CUDA 编译，纯 PyTorch 可在 Windows 跑 |
| Java | 未安装 | `pycocoevalcap` 的 SPICE 需要 Java；BLEU/METEOR/ROUGE-L/CIDEr 不需要。见第 5 节处理方案 |

## 2. Python 与依赖

| 项目 | 结果 |
|---|---|
| 系统 Python | 3.12.10；默认 `python` 为 3.13.12（WorkBuddy 自带，不用于项目） |
| 本地 conda 环境 | `E:\Anaconda3\envs\plant_cbm`：**Python 3.10.20 + torch 2.6.0+cu124 + torchvision 0.21.0+cu124 + transformers 5.20.2 + timm 1.0.28**；实测 `torch.cuda.is_available() == True`（RTX 4060） |
| 项目 venv | `rscap-peft\.venv`（基于 `plant_cbm` 的 Python 3.10.20，`--system-site-packages` 继承 torch/transformers/timm 等） |
| uv 补装的小包 | peft 0.21.3、accelerate 1.15.0、datasets 5.2.0、einops、pycocoevalcap、pyyaml |
| 已踩的坑 | uv 安装 peft 时自动往 venv 装了 CPU 版 `torch 2.14.1+cpu` 并遮蔽本地 CUDA 版 → 已 `uv pip uninstall torch` 回退，验证 `torch 2.6.0+cu124`、`cuda True` |
| 清理 | 已停掉缓慢的 cu126 torch 下载；`uv cache clean` 删除 **9.4GB** 缓存 |
| 已验证 | torch / torchvision / transformers / peft / accelerate / datasets / einops / yaml / pycocoevalcap 全部可导入，CUDA 可用 |

## 3. 网络与下载源

| 源 | 状态 | 备注 |
|---|---|---|
| PyPI | 200 | pip/uv 安装可用 |
| download.pytorch.org（cu124 / cu126） | 200 | 选 cu126（RTX 4060 支持） |
| ModelScope | 200 | 可作模型/数据镜像备选 |
| HuggingFace（huggingface.co / hf-mirror.com） | git 协议可用（`git ls-remote` 成功） | curl HEAD 返回 000 是代理问题，git 拉取正常；可用 `HF_ENDPOINT=https://hf-mirror.com` 兜底 |
| GitHub | git 协议可用；curl 直连不稳定 | 数据集/仓库用 git clone |
| Google Drive / MEGA / BaiduPan | 未测试 | RSICD 官方 README 提供 MEGA/GoogleDrive/Baidu 三种网盘链接，需人工下载 |

## 4. 数据源确认

| 数据集 | 来源 | 状态 |
|---|---|---|
| RSICD | `github.com/abenual/RSICD_optimal`（含 `RSICD_images.zip`、`dataset_rsicd.json`，10,921 图 × 5 句） | git 仓库可访问；下一步 clone 或走 MEGA/网盘 |
| UCM-Captions | 同 README 的 BaiduPan / MEGA 链接；另查 HF/ModelScope 镜像 | 待下载 |
| Sydney-Captions | 同上 | 待下载 |
| NWPU-Captions | 作者页（待查） | 可选 |
| Sentinel2Cap | arXiv 2605.03189 附带（待查可下载性） | 可选 |

## 5. 发现的问题与处理决定

0. **（更新）改用本地已有环境**：E 盘 `Anaconda3\envs` 下多个环境已装 torch（plant_cbm / ecg / aiops 等），其中 `plant_cbm` 的 torch 2.6.0+cu124 可直接用 RTX 4060 → 放弃下载 3GB 级 torch，改在其上建 venv 并只补装小包；慢下载的 uv 缓存已清空（9.4GB）。E 盘未发现本地缓存的 BLIP/CLIP 权重或 RSICD/UCM/Sydney 数据集（仅 HF 缓存里有 timm resnet18）。

1. **WSL 不可用** → 方案改为 Windows 原生 venv；BLIP/CLIP 均为纯 PyTorch 推理与训练，无自定义 CUDA 扩展依赖，风险可控。计划书 E0 与风险表同步更新（v1.2）。
2. **Java 缺失导致 SPICE 不可用** → 两个选项：
   - A. 安装便携版 OpenJDK（Temurin 8/17 解压即用，设置 `JAVA_HOME`）后启用 SPICE；
   - B. 主表只报 BLEU-1/2/3/4、METEOR、ROUGE-L、CIDEr-D（论文中说明 SPICE 因环境原因未报）。
   先按 B 推进，时间允许再补 A。
3. **默认 `python` 为 3.13 自带解释器** → 所有命令统一用 `.venv\Scripts\python.exe` 或 `uv run --python .venv`，避免装错环境。
4. **curl 直连 GitHub/HF 返回 000** → 下载一律用 git / huggingface_hub（走 git 协议）或镜像源，不用 curl。

## 6. E0 完成情况（G0 判定：通过）

- [x] `torch.cuda.is_available() == True`（torch 2.6.0+cu124，RTX 4060 Laptop，空闲显存 6.93/8.00 GB，算力 8.9）
- [x] 下载 BLIP-base（989MB）与 CLIP ViT-B/32（605MB）到 `models/`，`src/smoke_test.py` 通过：BLIP 生成正常（224M 参数），CLIPScore 可计算（示例 25.64）
- [x] 打印 BLIP `named_modules()`，确定 LoRA 目标：文本自注意力 `text_decoder.bert.encoder.layer.N.attention.self.{query,key,value}` + `attention.output.dense`（A）；交叉注意力 `...crossattention.*`（B）；FFN `intermediate.dense`/`output.dense`（C）；视觉 `vision_model.encoder.layers.N.self_attn.qkv` + `mlp.fc1/fc2`（D）。实测可训练参数：A 或 B 各 1.18M（0.52%）、A+B 2.36M（1.04%）、A+B+C 3.83M（1.68%）、A+B+C+D 5.90M（2.57%）
- [x] 数据集（HF 镜像，已解压到 `data/processed/`，官方划分直接采用）：

| 数据集 | train | val | test | 每图描述数 | 重复 MD5 | 跨划分重叠 |
|---|---|---|---|---|---|---|
| RSICD | 8,734 | 1,094 | 1,093 | 5 | 0 | 0 |
| UCM-Captions | 1,680 | 210 | 210 | 5 | 0 | 0 |
| Sydney-Captions | 497 | 58 | 58 | 5 | 0 | 0 |

- [x] 指标自检：`scripts/check_metrics.py` 通过（BLEU-4=1.0、ROUGE-L=1.0、CIDEr=10.0 对完全相同句子）；**注意 METEOR 与 SPICE 都需要 Java**（pycocoevalcap 的 METEOR 调 jar），本机无 Java → 先只报 BLEU-1/2/3/4、ROUGE-L、CIDEr
- [x] 100 样本过拟合（LoRA A+B, r=16, 4 epochs, 100 图, 14.1s）：loss 3.8066 → 2.5552，生成示例 "some planes are parked at an airport terminal"（参考："Many aircraft are parked next to a long building in an airport."）
- [x] 训练/评估脚本冒烟通过：`src/train.py`（full/lora/linear）、`src/evaluate.py`（base/lora）
- [x] **G0 判定：通过**（数据/脚本/过拟合自检全部正常，可进入 E1）

## 7. E0 备注（偏差与待办）

- **官方划分替代自切分**：RSICD/UCM/Sydney 的 json/parquet 自带官方 train/val/test，直接采用（与文献可比），不再用 seed=42 自切；seed 仅用于训练打乱与少样本子集抽样。
- **Sydney 镜像规模**：`isaaccorley/Sydney-Captions` 只有 613 图（497/58/58），而文献常引 889 图 → 记录在案，后续若审稿要求可换 `JialingZhang/Sydney_captions` 核对；不影响 RSICD/UCM 主实验。
- **Java 缺失**：METEOR、SPICE 暂不可报；E1 后再考虑装便携 JDK（约 40MB）补齐。
- **待办**：Google Scholar/WoS 补充检索（已在 NOVELTY_ASSESSMENT 用 WebSearch 做了两轮，可再补）；E1 zero-shot 结果已出（见 EXPERIMENT_LOG）。
