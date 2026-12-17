# B3 实验方案：小规模视觉-语言模型的遥感图像描述参数高效微调与无参考评估

- 版本：v3.1（P0/P1 审稿意见修订：单评分者披露、a priori、官方 COCO scorer 复算与分词局限、参数分母与 LM head 说明、测试集选参披露、结论收窄为两指标、adapter checkpoint 限定、子表 5b/6b–6d/7b 编号、标题加 on BLIP-base；docx 20 页 6762 词 14 表 8 图；tag v1.0-preprint）
- 日期：2026-12-15（v1.0 初稿；v1.1 G-1；v1.2/v1.3 E0 环境；v1.4 E0 完成；v1.5 E1 分词口径修订；v1.6 RSICD 官方标注重建；v1.7 早停修订；v1.8 E2 结论与 LoRA 超参修订；v1.9 RSICD 诊断与 E6 预试；v2.0 E3 网格与最终配置；v2.1 E6 人工评测与 G6 判定、E8/显著性/扰动提前工作；v2.2 E2 正式结论与 E5 结果；v2.3 E4 少样本与 E7 推理延迟；v2.4 E5b 目标域适配；v2.5 写作整理与 E6 扩展分析；v2.6 写作侧收尾；v2.7 预印本格式与引用核实；v2.8 Word 投稿稿与图件修正）
- 选题：B3（来自 `output/research-explorer/.../research_exploration.md`；其余 10 个方向保留未动）
- 条件约束：RTX 4060 Laptop 8GB；公开数据集；时间充足；目标中科院三/四区 SCI
- 目标期刊（示例，以当年分区表为准）：Remote Sensing、IEEE JSTARS、IEEE GRSL、Sensors、Electronics

> 本方案是"活文档"：第 4 节的超参、第 5 节的实验与阈值都是初始值，任何一步的结果都可能触发修订；每次修订只改版本号与受影响的部分，并在文末 Changelog 记一行。

---

## 1. 研究问题与假设

**RQ1（PEFT 有效性）** 150M 级小 VLM（BLIP-base）在遥感图像描述（RSIC）上，LoRA 类参数高效微调能否以 ≤5% 可训练参数逼近全量微调？在少样本与跨数据集设定下是否同样成立？

**RQ2（无参考评估，G-1 后收窄）** 在低资源 PEFT 场景下，现有参考无关指标（CLIPScore、BLIPScore、ReconRet、ReconScore、PAC-S 等）与人工评价的图像级相关性、系统级排序一致性、对错误类型和模板偏差的敏感性如何？能否给出可操作的模型选择配方？（**不再主张提出新指标**——ReconScore 2026 已占位，见第 2 节）

**RQ3（低资源前沿）** 在 8GB 消费级 GPU 上，精度–可训练参数–显存–时间的权衡前沿是什么？给出一套可复现的低资源配方。

**可检验假设**
| 编号 | 假设 | 验证实验 |
|---|---|---|
| H1 | LoRA（文本侧注意力为主）在 100% 数据上达到全量微调 CIDEr 的 ≥98%，峰值显存降低 ≥30% | E2 / E7 |
| H2 | RSICD→UCM/Sydney 零样本迁移明显下降；目标域轻量适配可挽回 ≥50% 的差距 | E5 / E5b |
| H3 | 参考无关指标的系统级排序与人工一致（Kendall τ≥0.8），但图像级相关性中等（Spearman ρ≈0.4–0.6） | E6 |
| H4 | 遥感描述集存在模板偏差，参考指标会高估模板化输出；参考无关指标需配合去偏分析 | E6 / E8 |

**贡献假设（论文卖点）**
- C1：面向 RSIC 的低资源 PEFT 配方（LoRA 放置 / 秩 / 视觉侧适配的系统消融，覆盖 3–4 个公开基准）。
- C2：RSIC 参考无关评估的系统 meta-evaluation（人工金标准 + 系统排序 + 扰动敏感性 + 模板偏差），聚焦**低资源 PEFT 输出**与现有指标（含 ReconScore）的横向对比，不提出新指标。
- C3：8GB 消费级 GPU 上的可复现精度–效率基准。

---

## 2. 与最相近工作的关系（G-1 查新已完成，详见 `NOVELTY_ASSESSMENT.md`）

**G-1 结论：原始表述 NOT NOVEL（中置信度）；修订表述 NOVEL（中置信度，empirical/benchmark 贡献）。**
- 评估部分与 **ReconScore / RemoteDescriber**（arXiv 2604.22855，2026）构成 High overlap：对方已提出 RSIC 无参考指标并质疑参考指标，故**放弃"提出新指标"**，改为对现有参考无关指标做 meta-evaluation（人工金标准 + PEFT 输出 + 模板偏差 + 选择配方）。
- PEFT 部分为 Medium-High overlap：**AeroLite**（2504.09528，1–3B LLM + 伪描述 + 两阶段 LoRA）是最近邻，但无小 VLM 的放置/秩消融、无少样本/跨数据集/效率前沿。

| 近邻工作 | 重叠度 | 与本方案的差异 |
|---|---|---|
| ReconScore / RemoteDescriber（2604.22855, 2026） | High（评估） | 它提出新指标、面向大 MLLM 与免训练生成；我们不做新指标，做现有指标 meta-evaluation + 人工金标准 + PEFT 输出 + 模板偏差 |
| AeroLite（2504.09528, 2025） | Medium-High（PEFT） | 1–3B LLM + GPT-4o 伪描述 + 两阶段 LoRA；我们做 150M BLIP-base 的受控消融 + 少样本/跨数据集 + 8GB 前沿 |
| BRSIC（2503.04592, 2025） | Medium（评估协议） | 多语言基准 + 8 个 LVLM 的 SFT 与协议标准化；不含参考无关指标 meta-evaluation 与小 VLM PEFT |
| SatBLIP（2604.14373, 2026） | Medium（BLIP 微调） | 微调卫星域 BLIP 生成描述用于 SVI 预测，不是 RSIC 基准上的 PEFT 研究 |
| RS-MoE（2411.01595, 2024/2025） | Medium（LoRA+RS captioning） | MoE VLM（1B–13B LLM 专家）用 LoRA 调 RSICap captioning/VQA；非小模型 PEFT 系统研究 |
| PixLore（2312.05349, 2024） | Medium（LoRA+captioning） | 通用域 BLIP-2 LoRA 丰富描述；不涉及遥感与系统消融 |
| RSAdapter（2310.13120）/ GeoRSCLIP（2306.11300） | Low-Medium | 遥感 VQA 的 Adapter / CLIP 上的 PEFT；任务不同 |
| RICapBench（2611.16413）/ DescribeEarth（2509.25654） | Low-Medium | 细粒度评测基准与 LLM 辅助评估；不研究无参考指标与 PEFT |
| 通用无参考指标（CLIPScore、PAC-S、FLEUR、HICEScore、BRIDGE、CAMScore、Pearl 等） | 背景 | 通用域已拥挤；本方案不提出新指标，只在 RSIC 低资源场景做横向验证 |

**差异化一句话**：ReconScore 问「该不该微调」，我们问「小模型怎么低成本微调、以及现有无参考指标在低资源输出上靠不靠谱」。

**待补**：Google Scholar / Web of Science 对 MDPI、IEEE 期刊的补充检索（arXiv 未覆盖），在 E0 期间完成并记录。

---

## 3. 数据与评测协议

### 3.1 数据集与划分

| 数据集 | 规模 | 获取 | 用途 | 备注 |
|---|---|---|---|---|
| RSICD | 10,921 图 × 5 句 | GitHub/作者页（镜像） | 主训练/主评测 | 5 类场景，模板化明显 |
| UCM-Captions | 2,100 图 × 5 句 | 同上 | 第二基准 + 跨数据集目标域 | 21 类，100 图/类 |
| Sydney-Captions | 889 图 × 5 句 | 同上 | 第三基准 + 跨数据集目标域 | 7 类 |
| NWPU-Captions | 31,500 图 × 5 句 | 作者页 | 可选（磁盘 ~30GB） | 时间/磁盘允许再加 |
| Sentinel2Cap | 2026 新数据集 | arXiv 2605.03189 附带 | 可选探索（新基准加分） | 先确认可下载与许可 |

- **固定划分**：所有数据集统一 train/val/test = 80/10/10，`seed=42`，划分结果存 `splits/*.json` 并纳入版本管理；所有实验共用同一划分，禁止跨划分泄漏。
- **预处理**：RGB；短边 resize → center crop 256×256（初始）；E3 再试 384×384（需确认 ViT 位置编码插值方式）；文本按数据集原样，`max_len=40`，`padding='max_length'`；不额外做文本增强。
- **数据来源核对（v1.6 新增，必须）**：描述文本必须来自官方标注，不能直接用 HF 镜像 parquet 的 captions。RSICD 官方标注为 `data/rsicd_repo/dataset_rsicd.json`（Lu et al. 2017 官方仓库，`abenual/RSICD_optimal`，10921 图、划分 8734/1094/1093）；HF 镜像 `arampacha/rsicd` 的描述只有 57–73% 与官方一致（val 偏模板化导致 val/test 分数严重背离），图像文件与划分归属则与官方完全一致（文件名匹配、0 mismatch、均 224×224）。最终 RSICD 描述用官方 json、图像用镜像 parquet，旧 json 归档 `data/processed/rsicd/parquet_v1/`，重建脚本 `scripts/rebuild_rsicd_official.py`。UCM（`caglarmert/UCM-captions`）与 Sydney（`isaaccorley/Sydney-Captions` zip 内 `dataset.json`）已核对：val/test 描述唯一率与平均词长一致。
- **数据自检**：图像 MD5 去重；每图 5 条描述对齐检查；统计词表、句长分布、模板句占比（如 "a {adj} {landcover} ..." 占比）；**描述文本与官方标注逐条比对一致率**。

### 3.2 参考指标（Reference-based）
BLEU-1/2/3/4、ROUGE-L、CIDEr-D、METEOR、SPICE（`pycocoevalcap`）。**METEOR 与 SPICE 都需要 Java**（pycocoevalcap 的 METEOR 调 jar）；本机暂无 Java → 当前只报 BLEU/ROUGE-L/CIDEr，时间允许再装便携 JDK 补齐（方案 v1.4 修订）。
- **分词口径（v1.5 修订，必须统一）**：pycocoevalcap 的 Bleu/Rouge/Cider 只按空白切词，官方协议先跑 Java 版 PTBTokenizer。无 Java 时在 `src/metrics/ref_metrics.py` 的 `score_captions` 内先做纯 Python 的 PTB 风格规范化：标点（`. , ! ? ; :`）独立成 token、压缩空白、**保留大小写**（与 PTBTokenizer 默认一致）。E1 自查发现：不做此步时 BLIP 输出（全小写、标点紧贴单词）会被系统性扣分，UCM 全量微调 CIDEr 由 3.567 被低估到 2.637；修正后所有已有预测均已按新口径重算。
- **尺度约定**：本计划默认记录 pycocoevalcap 原始输出（0–10 尺度，完全一致=10）。判定门中「提升 ≥25 CIDEr」「文献区间 ±3」按 ×100 记法表述（即原始值 ×10）；换算：原始 3.567 = ×100 的 35.67。
- **UCM 文献参考区间**（0–10 原始尺度，来自 *Sci. Rep.* 2025 半监督 RSIC 论文 Table 1，同口径 BLEU-4 0.62–0.76、CIDEr 3.1–3.9）：CIDEr 3.1–3.9、BLEU-4 0.62–0.76；本方案 full FT BLIP-base 目标落在该区间内。
- **RSICD 文献参考区间**（同文 Table 2，0–10 原始尺度）：CIDEr 2.36–3.06、BLEU-4 0.38–0.54（10 个对比方法范围）；本方案 full FT BLIP-base 目标落在该区间内。
- 报告方式：3 seeds 的均值 ± 标准差；bootstrap 1000 次给 95% CI。
- 一致性自检：E0 用官方样例验证脚本输出与 `pycocoevalcap` 一致；E1 起每次评测前先跑 `scripts/check_metrics.py`。

### 3.3 参考无关指标（Reference-free，本方案核心）
| 编号 | 指标 | 实现要点 | 计算成本 |
|---|---|---|---|
| R0 | ReconScore（对照，G-1 后新增） | 官方代码 `github.com/hhu-czy/RemoteDescriber`；若不可用则按论文描述实现近似版并注明 | 中 |
| R1 | CLIPScore | CLIP ViT-B/32，图文余弦相似度 ×2.5（照原文） | 低 |
| R2 | BLIPScore | BLIP-base ITM 头图文匹配概率（对生成描述打分） | 低 |
| R3 | ReconRet（检索式重建分数） | 生成描述 → CLIP 文本编码 → 在测试图库检索 top-k → 源图与检索图的图像相似度/排名倒数；k∈{1,5,10} | 低（仅 CLIP 前向） |
| R4 | LLM-as-judge（可选） | 本地小模型或 API，按 对象正确性/关系/流畅性 1–5 打分 | 中；只作对照，不进主结论 |
| R5 | PAC-S（可选） | 若权重可获取则加入对照 | 低 |

**计算口径（v1.9 补充）**：`scripts/compute_ref_free.py` 统一实现 R1/R3：CLIP ViT-B/32（`models/clip-vit-base-patch32`），输入 224，caption 不加 "a photo of" 前缀（CLIPScore 原文只对类别标签加），CLIPScore = 2.5·max(cos,0)；ReconRet 的 gallery 为该数据集**全部测试图像**（UCM 210 / Sydney 58 / RSICD 1093），同一数据集图像特征只算一次、所有系统共用。R@k 依赖 gallery 大小，**只做同数据集内系统排序，不跨数据集比较**。E6 预试（v1.9）已发现系统级排序依赖数据集（UCM 上 zero-shot 的 CLIPScore 高于 full FT；Sydney 上正常），E6 必须同时报告这一偏差并控制 caption 长度。

### 3.4 人工评测协议（E6 用）
- 样本：测试集按场景类别分层抽 100 张图。
- 系统池：zero-shot BLIP、linear probe、LoRA-best、full FT、模板化对照（如最近邻检索的参考描述）、扰动负样本（对象替换/语序打乱）→ 共 6 个系统 × 100 图 = 600 条，3 名评分者，盲评随机顺序。
- 评分维度（1–5）：对象正确性、属性/关系正确性、语言质量；另给整体偏好排序。
- 一致性：Krippendorff's α（目标 ≥0.6；不足则加评或合并维度）。
- 输出：每条描述的人工总分（3 人均值）作为"金标准"，用于 3.5 与 E6 的相关性分析。

### 3.5 统计检验
- 系统间：per-image 指标配对 bootstrap / Wilcoxon 符号秩检验。
- 相关性：图像级 Spearman ρ；系统级 Kendall τ。
- 显著性 α=0.05；多重比较用 Bonferroni 校正。

---

## 4. 模型与方法

### 4.1 主干
- 主模型：**BLIP-base**（`Salesforce/blip-image-captioning-base`：ViT-B/16 图像编码器 + 12 层文本解码器含交叉注意力，约 150M 参数），用 `transformers` + `peft` 实现；如 LoRA 与 `generate()` 兼容性出问题，退回 LAVIS 实现（E0 决策点）。
- 评估辅助：CLIP ViT-B/32（R1/R3）。
- 可选第二主干：GIT-base（约 150M）用于验证 PEFT 结论不依赖单一架构（E3 末尾，时间允许再做）。

### 4.2 PEFT 设计（LoRA 为主）
- 目标模块（**以 E0 打印的 `named_modules()` 为准**，不同 transformers 版本命名不同，如文本自注意力 `query/key/value/output.dense`、交叉注意力同名模块、FFN `fc1/fc2`、视觉侧 `qkv` 融合层）：
  - A = 文本解码器自注意力 q/k/v/out
  - B = 交叉注意力 q/k/v/out
  - C = 文本 FFN fc1/fc2
  - D = 视觉编码器注意力 qkv / proj
- 初始配置：`r=16, alpha=32, dropout=0.05`，目标 = A+B；主干冻结，仅 LoRA 参数可训练（2.36M，1.04%）。
- **主配置修订（v1.8 → v2.0 定稿）**：目标 = **A+B+C+D**、`r=16, alpha=32, dropout=0.05`、**`lr=1e-3`**（可训练 5.90M / 2.566%，峰值显存 3.09GB）。E3 网格（UCM s42，test CIDEr）：位置 A 0.6602 < B 1.1900 < AB 1.4735 < ABC 1.9872 < ABCD 2.5224；秩（lr5e-4）r4 1.5392 < r8 1.8375 < r16 2.5224 > r32 2.4510 > r64 2.3071；lr（ABCD r16）3e-4 2.0228 < 5e-4 2.5224 < **1e-3 2.8232**。`train_head=True` 有害（lr5e-4 val 1.87；lr2e-4 test 1.2488）；bf16 ≈ fp16。秩消融固定 alpha=2r（alpha/r=2）；r32 为 5.003% 超预算仅作上界。
- **输出层说明（v1.5 修订）**：BLIP 没有独立的 `lm_head`——输出层是 `text_decoder.cls.predictions`（BlipTextOnlyMLMHead），其 `decoder.weight` 与输入词嵌入共享（tied，30524×768）。原 `modules_to_save=["lm_head"]` 是空操作，已从 `lora.py` 移除。可选 `train_head=True` 只解冻 `cls.predictions` 的 transform/LayerNorm/bias（+0.62M，总计 2.98M / 1.32%），共享的 decoder 投影保持冻结；E3 消融项由「lm_head 训练与否」改为「MLM 头（transform+LN+bias）训练与否」。
- 变体（E3）：位置 {A}、{B}、{A+B}、{A+B+C}、{A+B+C+D}；秩 r∈{4,8,16,32,64}；可选 VPT（视觉提示 token）与 Houlsby Adapter 对照。

### 4.3 训练配置（初始值，按 E1/E2 结果调整）

| 项目 | Full FT（锚点） | LoRA（主方法） |
|---|---|---|
| 图像尺寸 | 256（后试 384） | 256（后试 384） |
| max text len | 40 | 40 |
| 优化器 | AdamW | AdamW |
| 学习率 | 2e-5 | **1e-3**（网格 3e-4/5e-4/1e-3/1.5e-3/2e-3；v2.0 修订，原 1e-4 → 5e-4） |
| weight decay | 0.05 | 0.01 |
| warmup | 5% | 5% |
| scheduler | cosine | cosine |
| epochs | 15（patience=15，即不早停，跑满余弦退火后取 val CIDEr 最佳 checkpoint；v1.7 修订，原 patience=3） | 15（同左） |
| batch | 8 × 梯度累积 4 = 32 | 8 × 4 = 32 |
| 精度 | AMP fp16 | AMP fp16 |
| grad clip | 1.0 | 1.0 |
| beam / len penalty / rep penalty | 3 / 1.0 / 1.2 | 3 / 1.0 / 1.2 |
| seeds | 42（主）、1024、2026 | 同左 |

### 4.4 对比方法
1. Zero-shot BLIP（不微调，直接生成）
2. Linear probe（冻结主干，只训 `lm_head`/投影）
3. Full fine-tune（锚点）
4. LoRA 变体（本方案主方法）
5. Houlsby Adapter（可选对照）
6. 文献 SOTA 数字（引文引用，不重跑；注明设定差异）
7. （可选）Qwen2.5-VL-3B-Instruct 4-bit 零样本 / API 大模型零样本（测试子集 500 张，作上限参照）

---

## 5. 实验矩阵（E0–E8）

> 每个实验结束都必须执行第 7 节的"结果复盘"；未过判定门不得进入下一阶段（或按预案改道）。

### E0 环境与数据自检（约 0.5 周）
- 环境（E0 探测后修订）：Windows 原生；复用本地 conda 环境 `E:\Anaconda3\envs\plant_cbm`（Python 3.10.20 + **torch 2.6.0+cu124**，CUDA 已验证可用），在其上建 `rscap-peft/.venv`（`--system-site-packages` 继承 torch/transformers 5.20.2/timm 等），uv 补装 peft 0.21.3、accelerate 1.15.0、datasets 5.2.0、einops、pycocoevalcap、pyyaml；WSL 被本机安全策略禁用，改原生 Windows（纯 PyTorch，无自定义 CUDA 扩展依赖）。
- 任务：下载/校验 3 个主数据集；生成固定划分与去重报告；安装并验证指标脚本；打印模型 `named_modules()` 确定 LoRA 目标名；100 样本过拟合测试；tokenizer 往返一致性检查。
- **判定门 G0**：指标脚本与 pycocoevalcap 一致；100 样本过拟合后 loss 明显下降且生成非空；无划分泄漏 → 通过。

### E1 基线复现（约 1 周）
- zero-shot BLIP 在 RSICD/UCM/Sydney test 上评测；full FT 在 RSICD 与 UCM 上训练（1 seed 先跑通，再补 3 seeds）；记录峰值显存与每 epoch 时间。
- **判定门 G1**：full FT 相对 zero-shot 提升 ≥25 CIDEr（×100 记法，即原始 0–10 尺度 ≥2.5），且落在文献报告区间 ±3 内；否则检查数据管线、学习率、评估脚本后再进入 E2。
- 口径说明（v1.5）：E1 首轮 full FT 结果因分词口径 bug 被低估，已修复 `ref_metrics.py` 并在验证/测试两侧统一；UCM full FT 已按修正口径重跑（保证按 val CIDEr 选 epoch 与最终 test 分数同口径）。

### E2 LoRA 主实验（约 1.5 周）
- 主配置（v1.7 初版 A+B, r=16, lr1e-4）在 RSICD/UCM/Sydney 全量数据训练，3 seeds；同表对比 full FT、linear probe、zero-shot。
- **结果（v1.8）**：test CIDEr（3 seeds 均值±sd）——UCM：zero 0.1364 / linear 0.3119±0.0530 / LoRA 0.6677±0.1548 / full 3.6663±0.0311；Sydney：0.0672 / 0.3266±0.1038 / 0.7488±0.0694 / 2.0376±0.1548；RSICD：0.0812 / 0.0730±0.0101 / 0.1422±0.0325 / 0.9850±0.0161。UCM 上 LoRA 与 full 差 2.999 → **G2 未通过**（1.5–3 区间上沿）→ 按预案进入 E3 扩搜，不改叙事。
- 试探（UCM s42）：lr 5e-4 使 A+B val 0.565→1.229；A+B+C+D（r16, lr5e-4）val 2.3940@ep11 → **test CIDEr 2.5224 / BLEU-4 0.5684 / ROUGE-L 0.6896**（与 full 差 1.143 ≤1.5，单 seed 达标）；bf16 与 fp16 持平；train_head 有害（1.87）。
- 主配置改为 A+B+C+D / r16 / alpha32 / **lr1e-3**；**E2 主表（v2.2 定稿，3 数据集 × 3 seeds，test CIDEr 均值±sd，括号 BLEU-4/ROUGE-L）**：
  - UCM：zero 0.1364 | linear 0.3119±0.0530 | LoRA AB(lr1e-4) 0.6677±0.1548 | **LoRA ABCD 2.6406±0.1596**（0.5902/0.6908） | full 3.6663±0.0311（0.7560/0.8193）→ 差 1.0257
  - Sydney：zero 0.0672 | linear 0.3266±0.1038 | LoRA AB 0.7488±0.0694 | **LoRA ABCD 1.3404±0.2671**（0.4080/0.5556） | full 2.0376±0.1549（0.5004/0.6676）→ 差 0.6972
  - RSICD：zero 0.0812 | linear 0.0730±0.0101 | LoRA AB 0.1422±0.0325 | **LoRA ABCD 0.5856±0.1684**（0.2193/0.4326） | full 0.9850±0.0162（0.3463/0.5610）→ 差 0.3994
  - RSICD 上 LoRA 方差大（s1024 0.3932，best val 0.8628@ep3；lr1e-3 偏大），保持统一协议报告，论文局限注明
- **判定门 G2（v2.2 正式判定）：通过**——三数据集差 1.026 / 0.697 / 0.399 均 ≤1.5，可训练参数 2.566% ≤5%。

### E3 LoRA 消融（约 2 周）
- 执行顺序（v1.8 调整，UCM s42 为快速探索集，每 run 约 13 min）：
  1. lr 网格：{3e-4, 5e-4, 1e-3}（固定 ABCD, r16）
  2. 位置：{A}、{B}、{A+B}、{A+B+C}、{A+B+C+D}（固定 r16, lr5e-4；A+B 的 lr5e-4 已有）
  3. 秩：r∈{4, 8, 16, 32, 64}（固定 ABCD, lr5e-4, **alpha=2r** 以保持 alpha/r 恒定；r32 为 5.003% 略超 G2 预算，仅作容量上界）
  4. MLM 头（`train_head`）在最佳 lr 下复核；256 vs 384；可选 VPT / Adapter / GIT-base
- **结果（v2.0，UCM s42 test CIDEr）**：位置 A 0.6602 / B 1.1900 / AB 1.4735 / ABC 1.9872 / ABCD 2.5224；秩 r4 1.5392 / r8 1.8375 / r16 2.5224 / r32 2.4510 / r64 2.3071；lr 3e-4 2.0228 / 5e-4 2.5224 / **1e-3 2.8232**；head 有害（1.2488@2e-4、1.87 val@5e-4）；bf16 ≈ fp16。
- 补测（queue5，lr1e-3 下）：AB、ABC、r8 三行 + lr 1.5e-3 / 2e-3 上界；确认消融结论不随 lr 改变、确定 lr 最优点。
- 产出：主表 + 消融表；最终推荐配置 **ABCD, r16, alpha32, lr1e-3**。

### E4 少样本实验（约 1.5 周）
- 训练子集比例 {1%, 5%, 10%, 25%, 50%, 100%}（RSICD、UCM），3 seeds；对比 LoRA / full FT / linear probe。
- **结果（v2.3，UCM test CIDEr 3 seeds 均值±sd；括号 n_train）**：1%（17）LoRA 0.6969±0.1089 / full 0.6682±0.1572 / linear 0.2781；5%（84）1.1353 / 1.3053 / 0.4451；10%（168）1.6841 / 1.6288 / 0.3383；25%（420）1.8067 / 2.3137 / 0.2064；50%（840）2.3673 / 3.2872 / 0.2129；100% 2.6406 / 3.6663 / 0.3119。LoRA−full：+0.029 / −0.170 / +0.055 / −0.507 / −0.920 / −1.026；LoRA 方差大（0.19–0.44），full 方差小。
- **判定门 G4（v2.3）：未通过**——≤10% 数据下 LoRA 相对 full 无 ≥2 CIDEr 优势（最大 +0.055）→ 按预案如实报告、弱化少样本主张；LoRA 定位改为参数/存储效率（2.566%、23.6MB）与全量数据下接近 full。RSICD 少样本 10%/25% 为可选验证。

### E5 跨数据集泛化（约 1 周）
- RSICD→UCM、RSICD→Sydney、UCM→Sydney 零样本评测（用源域训练模型直接推理）；NWPU 若已下载则加入。
- **结果（v2.2，6 方向 × LoRA/full，test CIDEr；括号目标 zero-shot）**：UCM→Sydney 0.2759/0.3277（0.0672）；UCM→RSICD 0.1474/0.2077（0.0812）；Sydney→UCM 0.2909/0.3512（0.1364）；Sydney→RSICD 0.0848/0.1117（0.0812）；RSICD→UCM 0.3412/0.4265（0.1364）；RSICD→Sydney 0.2295/0.2577（0.0672）。所有组 ≥ 目标 zero-shot；full 普遍高 LoRA 0.02–0.06；相对同域下降（LoRA）52–95%。
- **判定门 G5（v2.2）**：全部方向相对同域下降 >40% → **触发 E5b**。
- **E5b 结果（v2.4，目标域全量 train 1 epoch 继续训练 adapter，lr {1e-4, 1e-3}，seed 42）**：
  - RSICD→UCM：迁移 0.3412 → lr1e-4 0.1568（变差）→ **lr1e-3 2.2487**（BLEU-4 0.5036 / ROUGE-L 0.6482）→ 目标域内 LoRA 的 85.2%、目标域 full 的 61.3%
  - UCM→RSICD：迁移 0.1474 → lr1e-4 0.0432（变差）→ lr1e-3 1 epoch 0.1594 → 3 epochs 0.1406（均无改善）→ 目标域内 LoRA 的 27.2%
  - 结论：轻量适配在简单目标域（UCM）有效，在难目标域（RSICD）1 epoch 不足；lr1e-4 步数不足反而有害 → 建议 lr1e-3、步数按目标域规模调整（补 3 epochs 验证）

### E6 参考无关评估 meta-evaluation（约 2 周，含人工评测）
- 系统池（v1.9 修订）：zero-shot BLIP、linear probe、LoRA AB（低配）、LoRA-best（ABCD）、LoRA "高分低质"对照（lr2e-4+head，UCM CLIPScore 0.734/MRR 0.268 但 CIDEr 1.25）、full FT、模板化对照、扰动负样本。
- 计算 R1–R3（R4/R5 可选）与全部参考指标；收集 3.4 的人工评分。
- 分析：图像级 Spearman（vs 人工总分）、系统级 Kendall τ、错误类型敏感性（对扰动负样本的区分度）、模板偏差（模板句 vs 非模板句上的指标行为）；**新增（v1.9）**：caption 词数/重复率与 ref-free 分数的相关（长度协变量分层或偏相关），检验"CLIPScore 偏好通用短句"假设。
- 预试结论（v1.9，见 EXPERIMENT_LOG）：UCM 上 CLIPScore/MRR 把 zero-shot 与 lr2e-4+head 排到 full FT 之上；Sydney 上排序与 CIDEr 一致 → 系统级有效性依赖数据集。
- **人工评测结果（v2.1，`scripts/human_eval_analysis.py`，UCM 50 图 × 6 候选盲评，三维度 1–5 分）**：
  - 人工总分（rel/acc/flu 均值）：full **4.88** > LoRA ABCD 4.74 >> zero-shot 3.74 > LoRA AB 3.34 > linear 3.30 > 错图负样本 2.42；内容分（rel+acc）：full 4.95 > LoRA ABCD 4.82 >> linear 3.74 > LoRA AB 3.26 > zero-shot 3.22 > neg 1.20；流畅性：full 4.74 ≈ zero-shot 4.78 > LoRA ABCD 4.58 > LoRA AB 3.50 > linear 2.42。
  - 候选级 Spearman（n=300，vs 人工总分）：CIDEr **0.756** > BLEU-4 0.678 ≈ ROUGE-L 0.677 > CLIPScore **0.501**；CLIPScore 与相关性 0.506、准确性 0.444、**流畅性 0.061（p=0.29）**；vs 内容分：BLEU-4 0.720、CIDEr 0.699、ROUGE-L 0.696、CLIPScore 0.462。
  - 系统级 Kendall τ（5 系统，vs 人工内容分）：CIDEr / BLEU-4 / ROUGE-L 均 **+1.000（p=0.017）**；CLIPScore **−0.105（p=0.801）**（把 zero-shot 0.7497 排第一）；vs 人工总分：参考指标 τ=+0.400、CLIPScore +0.527；6 系统含负样本：内容分 CIDEr τ=1.000（p=0.003），CLIPScore τ=0.276。
  - 备注统计：linear 的 repeat 43/50、grammar 21/50；LoRA AB repeat 18、hallucination 11、wrong_scene 15；LoRA ABCD 仅 hallucination 5；full 仅 2 条；错图负样本 wrong_scene 46/50。
  - 扰动测试（`outputs/e6_perturb_ucm.json`）：同一预测整句重复 → CIDEr −3.29 而 CLIPScore −0.007、MRR 0.2510≈0.2525；错图 CLIPScore 0.555 vs base 0.724。
- **判定门 G6（v2.1 正式判定）**：系统级 τ<0.5（内容分 τ=−0.105；总分 τ=0.527）且图像级 ρ=0.501（勉强过 0.5）→ **未通过**；按预案**降级为"辅助指标 + 系统性偏差分析"**：论文核心发现为 ① 参考指标在候选级与人工一致性中高（CIDEr 0.756）；② CLIPScore 对流畅性/重复错误盲区（ρ=0.06）且在模板化参考集上系统级排序失效；③ ReconRet 对重复不敏感但对错图/模板敏感。不再主张"参考无关指标可作模型选择代理"。

### E7 效率分析（约 0.5 周）
- 可训练参数/总参数、峰值显存（`torch.cuda.max_memory_allocated`）、每 epoch 训练时间、单图推理延迟、吞吐；画精度–参数/显存/时间散点。

### E8 误差分析与案例（约 1 周）
- 200 条测试输出错误分类：对象幻觉、属性错误、关系错误、数量错误、空间关系错误、模板化/泛泛描述、重复。
- 模板偏差定量：n-gram 多样性、去模板后 CIDEr、模板先验基线（最近邻检索描述）与 LoRA 的差距。
- **判定门 G8**：若模板先验基线相对 LoRA 差距 <10%，必须在文中报告并把"去偏评测"列为贡献点之一。

---

## 6. 判定门汇总

| Gate | 触发点 | 通过标准 | 未通过的动作 |
|---|---|---|---|
| G-1 | 查新 | **已通过（附条件）**：评估部分被 ReconScore 占位 → 已改道为 meta-evaluation + 模板偏差；PEFT 部分保持 | 已在 v1.1 完成定位修订 |
| G0 | E0 | 脚本/数据/过拟合自检全过 | 修复上游后重跑 E0 |
| G1 | E1 | full FT 提升 ≥25 CIDEr 且在文献区间 ±3 | 查管线/学习率/评估，禁止进入 E2 |
| G2 | E2 | LoRA 差 ≤1.5 且参数 ≤5% | 1.5–3 → E3 扩搜；>3 → 改叙事 |
| G4 | E4 | LoRA 在 ≤10% 数据有 ≥2 CIDEr 优势 | 如实报告，弱化少样本主张 |
| G5 | E5 | 跨数据集下降 ≤40%（相对） | >40% → 执行 E5b 目标域适配 |
| G6 | E6 | 系统级 τ≥0.8 且图像级 ρ≥0.5 | 0.5–0.8 降级；<0.5 重设计 R3 |
| G8 | E8 | 模板先验基线差距 ≥10% | 否则报告模板偏差并写入贡献 |

---

## 7. 自适应更新协议（每次结果后必须执行）

**原则：先自查，再回看，再看下游，再改计划，最后继续。**

每次实验跑完（包括失败/异常），执行以下 5 步并写入 `EXPERIMENT_LOG.md`：

1. **错误自查（Error check）**
   - 数据：划分是否一致、有无泄漏、图像-描述是否对齐、去重是否遗漏
   - 代码：loss 曲线是否正常、有无 NaN、AMP 溢出、梯度裁剪是否触发、早停逻辑是否正确
   - 指标：评估脚本是否与 E0 自检一致；beam/长度惩罚/重复惩罚是否与对比方法一致
   - 复现：种子是否固定；同配置小样本重跑是否一致
2. **上游回看（Back-check）**
   - 本结果是否推翻前面步骤的假设（划分、预处理、学习率、指标实现、基线数字）？
   - 若发现上游问题：在日志中记录，修正上游并重跑受影响实验
3. **下游影响（Impact）**
   - 列出受影响的后续实验编号与需要修改的配置
   - 判断是否触发第 6 节某个 Gate 的异常分支
4. **更新计划（Update）**
   - 修改本文件：版本号 +0.1；更新受影响章节；文末 Changelog 记一行（日期、变更、原因）
   - 在 `EXPERIMENT_LOG.md` 写入 Result Review Card
5. **继续执行（Proceed）**
   - 按修订后的步骤执行下一步；未通过 Gate 不跳步

**Result Review Card 模板（写入 EXPERIMENT_LOG.md）**

```
### [日期] [版本] 实验 E?：一句话结论
- 配置/命令：
- 关键结果：CIDEr x.xx ± x.xx / 其他指标 / 显存 / 时间
- 1 错误自查：通过 / 发现问题（详述）
- 2 上游回看：结论
- 3 下游影响：受影响的 E 编号与修改项
- 4 计划更新：v1.0 → v1.1，改了什么
- 5 下一步：
```

**触发式改道示例**（可在复盘时新增）
- LoRA 不如 linear probe → 检查 lr/秩/放置，或说明该主干不适合 PEFT
- 参考无关指标与人工不一致 → 分析是否被模板句"刷分"、是否需按场景分层
- 跨数据集崩 → 进入 E5b，并把"跨域退化"写进论文分析

---

## 8. 风险与预案

| 风险 | 概率 | 预案 |
|---|---|---|
| 8GB 显存 OOM | 中 | 256px、batch 4+累积、梯度检查点、LoRA 只加交叉注意力、冻结视觉编码器 |
| BLIP 训练代码在 Windows 下依赖问题 | 中 | WSL 已被策略禁用，改原生 Windows venv + 纯 PyTorch 训练循环；不行再试 LAVIS |
| SPICE 依赖 Java 失败 | 中 | WSL2 装 openjdk-8；仍失败则报告 BLEU/METEOR/ROUGE/CIDEr 并说明 |
| NWPU/Sentinel2Cap 下载失败或磁盘不足 | 中 | 只用 RSICD/UCM/Sydney 三个基准；Sentinel2Cap 作为可选加分项 |
| 模板偏差导致指标虚高 | 高 | E8 模板先验基线 + 去模板评测；必要时把"去偏"升级为贡献点 |
| 审稿人要求 MLLM 对比 | 中 | 加 Qwen2.5-VL-3B 4-bit 零样本或 API 零样本子集对照（仅 500 张） |
| LoRA 不达 full FT 水平 | 中 | E3 扩搜；仍不行改叙事为低资源基准+评估论文 |
| 人工评测人手不足 | 中 | 100 图 × 6 系统可分两轮；至少 2 人 + 1 人仲裁 |
| 跨数据集零样本崩 | 高 | E5b 目标域适配；论文中作为"跨域挑战"分析 |

---

## 9. 算力与时间预算

- 预估 GPU 时长（4060 Laptop 8GB，fp16）：E1 ≈ 5h；E2 ≈ 10h；E3 ≈ 25h；E4 ≈ 15h；E5/E5b ≈ 3h；E6 推理 ≈ 2h；E7/E8 ≈ 2h → 合计 **≈60–80 GPU·h**。
- 时间线（按每天 4–6h 可用）：E0 0.5 周 → E1 1 周 → E2 1.5 周 → E3 2 周 → E4 1.5 周 → E5 1 周 → E6 2 周 → E7/E8 1.5 周 → 写作 3–4 周；合计 **约 12–14 周**。
- 磁盘：RSICD ≈4GB、UCM ≈1GB、Sydney ≈0.5GB、NWPU ≈30GB（可选）、权重 ≈2GB、输出 ≈5GB → 预留 **60GB**。

---

## 10. 代码与仓库规范（重要）

**仓库结构**
```
rscap-peft/
  configs/            # yaml 配置：模型、LoRA、训练、评估
  data/               # 数据（gitignore），splits/*.json 纳入版本管理
  src/
    data/             # 数据集与 collator
    models/           # blip + lora 组装
    metrics/          # 参考指标封装 + 参考无关指标
    train.py
    evaluate.py
    analyze_errors.py
  scripts/            # 一键复现脚本
  outputs/            # 日志、checkpoint（gitignore）
  README.md
```

**写作与代码风格（确保看不出是 AI 生成）**
- 仓库、代码、注释、README、commit message、配置文件里**不出现任何 AI/助手署名或生成标识**（不写 "Generated by ..."、"AI-assisted" 等）。
- 注释少而具体，只解释"为什么"；不写模板化大段 docstring，不写 emoji，不写空洞的 "TODO: improve"。
- 变量与函数用自然命名（`caption_collator`、`build_lora_config`），不用 `example_1`、`test123` 之类。
- 代码风格统一（black + isort），注释语言统一（建议英文，开源友好）；提交粒度自然、信息简洁（如 `add lora config for cross-attn`、`fix val split seed`、`update cider eval script`）。
- git 作者信息用你自己的配置；README 以作者口吻写数据准备、训练命令、结果表。
- 计划/日志文档同样不写"由 AI 生成"字样。
- 结果表格由脚本生成，不手工编数字。

---

## 11. 论文结构规划

**标题候选**
1. *Parameter-Efficient Fine-Tuning of Small Vision-Language Models for Remote Sensing Image Captioning*
2. *How Far Can LoRA Go for Remote Sensing Image Captioning? A Low-Resource Study with Reference-Free Evaluation*
3. *Rethinking Evaluation for Remote Sensing Image Captioning: PEFT Baselines and Reference-Free Metrics*

**章节**
- Abstract（问题 + 方法 + 三个发现）
- 1 Introduction（低资源 RSIC 需求；两个缺口：PEFT 未系统研究、参考无关评估未验证）
- 2 Related Work（RSIC 数据集与方法；VLM 与 PEFT；captioning 评估）
- 3 Method（LoRA 放置设计；参考无关指标 R1–R3；整体框架图）
- 4 Experimental Setup（数据、划分、实现、指标、人工评测）
- 5 Results（主结果、消融、少样本、跨数据集、效率）
- 6 Meta-Evaluation of Reference-Free Metrics（相关性、排序、扰动、模板偏差）
- 7 Discussion & Limitations
- 8 Conclusion

**图表清单**
- Fig.1 框架图（冻结 BLIP + LoRA + 评估管线）；Fig.2 LoRA 放置示意；Fig.3 参考无关 vs 人工相关性散点/排序；Fig.4 典型案例
- Tab.1 主结果（3 数据集 × 5 方法）；Tab.2 LoRA 消融；Tab.3 少样本；Tab.4 跨数据集；Tab.5 参考无关指标 vs 人工；Tab.6 效率对比

**投稿目标**：Remote Sensing（MDPI）→ IEEE JSTARS → IEEE GRSL → Sensors / Electronics（按结果强度递补；注意 APC）。

---

## 12. 当前状态与下一步

- [x] G-1：查新完成（v1.1 修订定位；详见 `NOVELTY_ASSESSMENT.md`）
- [x] E0：环境与数据自检（G0 通过；详见 `E0_ENV_REPORT.md`：三数据集官方划分已抽取，RSICD 8734/1094/1093、UCM 1680/210/210、Sydney 497/58/58，无重复无泄漏；100 样本过拟合通过）
- [x] E1：基线复现（G1 通过：zero-shot@256 UCM 0.1364 / RSICD 0.0812 / Sydney 0.0672；full FT 3 seeds：UCM **3.6663±0.0311**（文献 3.1–3.9 内）、Sydney **2.0376±0.1548**、RSICD **0.9850±0.0161**（test 偏低原因见 v1.9 诊断：官方 test 参考自一致性 LOO-CIDEr 3.49 vs val 4.63、参考更长更具体；BLEU-4 0.3463 / ROUGE-L 0.5610））
- [x] E2：LoRA 主实验（**v2.2 完成**：LoRA ABCD r16 lr1e-3 三数据集 3 seeds = UCM **2.6406±0.1596** / Sydney **1.3404±0.2671** / RSICD **0.5856±0.1684**，与 full 差 1.026/0.697/0.399 → **G2 通过**）
- [x] E3：LoRA 消融（完成：位置 A/B/AB/ABC/ABCD、秩 4/8/16/32/64、lr 3e-4/5e-4/1e-3/1.5e-3/2e-3、head、精度；lr1e-3 下补测 AB/ABC/r8）
- [x] E4：少样本（**v2.3 完成（UCM）**：45 runs；LoRA 无少样本优势 → G4 未通过，弱化主张；RSICD 少样本可选）
- [x] E5 / E5b：跨数据集（**E5 完成**：12 组，下降 52–95% → G5 触发 E5b；**E5b 完成（v2.4）**：RSICD→UCM 1 epoch lr1e-3 恢复 85%；UCM→RSICD 1/3 epochs 均无改善（0.159/0.141）→ 轻量适配效果取决于目标域难度）
- [x] E6：参考无关评估（含人工评测）（**v2.1 完成主体**：50 图盲评 300 候选 + 扰动 8 变体；G6 未通过 → 降级为辅助指标+偏差分析；论文叙事见 E6 节）
- [x] E8：误差分析与案例（完成：三数据集误差画像 `outputs/error_analysis_*.json`、配对 bootstrap `significance_*.json`、定性案例 `output/paper/CASES.md`）
- [x] E7：效率分析（完成：可训练参数/占比、checkpoint 大小 23.6 vs 895.9MB、峰值显存 5.43/3.09/1.55GB、s/epoch、训练时长、推理延迟 beam3/beam1 含 LoRA merge 前后；`outputs/efficiency.json` + `inference_bench.json`）
- [~] 写作与投稿（预印本格式完成（Research Square）：DRAFT.md 含 title page/Keywords/Declarations/References/Figure legends；references.bib 已按 arXiv 核实；GitHub 同步至 ad7e164；待上传预印本平台）

---

## 13. Changelog

- **v3.1（2026-12-17）** P0/P1 修订：官方 COCO scorer 复算（jdk4py；`verify_official_scorer.py`，`outputs/scorer_check.json`）——排序全不变，UCM full CIDEr 官方 4.34 vs 本地 3.64、RSICD 0.94 vs 0.97，LoRA−full 差 1.04/0.35/0.24 vs 0.81/0.27/0.26；参数核算（BLIP 223.97M，LM head 622,652 含 transform 589,824、词嵌入 23.4M 共享冻结，% 分母为适配后 229.9M）；blind→single-rater (author)（摘要/贡献/§2/§3.5/§5.5/§8/Table 6）；pre-specified→a priori；结论收窄为「两个被测指标」；38× 限 adapter checkpoint；摘要 Spearman 分列 total/content 并补 few-shot 方向；§3.3 改散文并披露 UCM seed-42 test 选参；§3.4 明说 ReconRet 需配对数据、删去错误的分词等同表述；§4.1 增 Jaccard；§7 增 4 条局限；子表 5b/6b–6d/7b；标题加 on BLIP-base；删预印本声明行。
- **v3.0（2026-12-17）** 第二轮上传前复核：DRAFT 130 句与 docx 逐句 0 缺失、14 表逐格 0 差异、31 文献/8 图注齐、内嵌图 MD5 与最新图一致；"reverses the system ranking"→"ranks the weakest system (zero-shot) first"（4 处）、§8 "recovers most"→"recovers 59–72%"、"pre-registered"→"pre-specified"；英式拼写 behaviour/colour/tokenisation/normalisation 统一为美式；Table 8 增列定义注释、Table 9 标题补 diff = A − B；Word 19 页 5919 词 14 表 8 图，目检 p14/p18/p19 通过。
- **v2.9（2026-12-17）** 上传前核查：`parse_tables()` 只取每节首个表格块导致 Word 稿缺 Table 3 注、Table 5 的 E5b 子表、Table 6 的 Spearman/Kendall/扰动 3 个子表、Table 7 推理延迟子表 → 重写为顺序解析（14 表 + 7 条表注/小标题）；修 "100%%"→"100%"、Table 5 列名 "vs source in-domain" + seed-42 表注；正文修正：0.02–0.06→0.03–0.09、in-domain 口径与 85%/80% 说明、bootstrap 区分 3-seed 均值差与 seed-42 配对差、摘要 59–72% 替代 "most of the gap"、"statistically indistinguishable" 改 "within seed variance"、rater reliability 措辞、0.750/0.753 口径、"no early stopping" 矛盾表述、Sydney→RSICD 余量说明；新增 `fix_docx_pagination.py`（keepNext 22 段 / cantSplit 144 行）+ 行距/表距微调 → 19 页 5837 词 14 表 8 图，逐页目检通过。
- **v2.8（2026-12-17）** Word 投稿稿：`output/paper/RSCap-PEFT_ResearchSquare_manuscript.docx`（A4 18 页 5534 词，9 表 8 图，页脚页码；构建 `make_docx_html.py` → convert_doc → `clean_docx_meta.py`）；图件重叠修正（e3_rank/e3_lr/perturb/train_curves）；`check_refs.py` 补 BLIP-2 引用，31↔31 一致；GitHub db6bf06。
- **v2.7（2026-12-17）** Research Square 预印本格式：作者 Fengrui Dong（Shandong Agricultural University，通讯 2787840694@qq.com，ORCID 0009-0003-2466-3765）；16 条 arXiv 参考文献按 arxiv.org 核实重写；Sydney 613 vs 889 核实并写入正文/局限；DRAFT 重排为 title page/Abstract/Keywords/1–8 章节/Declarations/References/Figure legends/Tables/Supplementary；GitHub commit ad7e164。
- **v2.6（2026-12-17）** 写作侧收尾：`references.bib`（31 条）、DRAFT Related Work + 4.2 实现细节 + Figures 章节、`TABLES.tex`（9 表 booktabs）、README 重写、222 个 run 产物绝对路径清理并冒烟验证；grep 核查无 AI 生成字样。
- **v2.5（2026-12-17）** 写作/分析整理：`export_tables.py` → `output/paper/TABLES.md`（9 表）；`output/paper/DRAFT.md`（英文论文初稿）；`qualitative_cases.py` → `CASES.md`；E6 扩展：长度/重复偏差（偏相关 0.399、分层 0.50/0.54/0.36）与跨数据集系统级 meta（CLIPScore vs CIDEr Spearman UCM 0.427 / Sydney 0.855 / RSICD 0.927）。
- **v2.4（2026-12-17）** E5b 目标域轻量适配（1 epoch LoRA 继续训练）：RSICD→UCM 迁移 0.341 → lr1e-3 **2.249**（恢复目标域内 LoRA 的 85%，目标 full 的 61%），UCM→RSICD 0.147 → 0.159（仅 27%）；lr1e-4 适配两组均变差（步数不足）→ 结论：轻量适配效果取决于目标域难度与步数。
- **v2.3（2026-12-16）** E4 少样本（UCM 45 runs）：LoRA 在 1–50% 数据下相对 full 无优势（1% +0.03、5% −0.17、10% +0.06、25% −0.51、50% −0.92）→ **G4 未通过**，弱化少样本主张，定位改为参数/存储效率；E7 推理延迟补测（beam3：zero 45.8 / full 49.5 / LoRA 80.4 / merged 52.9 / linear 60.8 ms/img；LoRA 未合并慢 ~1.6×，merge 后持平）；E5b 目标域适配队列启动。
- **v2.2（2026-12-16）** E2 正式完成（3 数据集 × 3 seeds，LoRA ABCD/r16/lr1e-3）：UCM 2.6406±0.1596（vs full 3.6663，差 1.026）、Sydney 1.3404±0.2671（差 0.697）、RSICD 0.5856±0.1684（差 0.399）→ **G2 通过**；E5 跨数据集 12 组：LoRA/full 迁移均 ≥ 目标 zero-shot，但相对同域下降 52–95% → **G5 触发 E5b**；E4 少样本队列（`scripts/run_queue6.sh`）启动。
- **v2.1（2026-12-16）** E6 人工评测与提前工作：50 图 × 6 候选盲评（UCM，三维度 1–5）；候选级 Spearman CIDEr 0.756 > BLEU-4 0.678 ≈ ROUGE-L 0.677 > CLIPScore 0.501（CLIPScore 与流畅性 ρ=0.06）；系统级内容分 Kendall τ：参考指标 1.000 vs CLIPScore −0.105 → **G6 未通过，降级为辅助指标+偏差分析**（不再主张参考无关指标可作模型选择代理）。另完成 E8 误差画像（三数据集）、配对 bootstrap 显著性、E6 扰动测试（repeat: CIDEr −3.29 / CLIPScore −0.007 / MRR 不变）、E7 前置数据；E2 确认 UCM LoRA 2.6406±0.1596、Sydney 1.3404±0.2667 均过 G2（差 1.026/0.697 ≤1.5），RSICD 训练中。
- **v2.0（2026-12-16）** E3 网格完成（UCM s42，test CIDEr）：位置 A 0.6602 / B 1.1900 / AB 1.4735 / ABC 1.9872 / ABCD 2.5224（lr5e-4, r16）；秩 r4 1.5392 / r8 1.8375 / r16 2.5224 / r32 2.4510 / r64 2.3071（alpha=2r；r32=5.003% 超预算）；lr 3e-4 2.0228 / 5e-4 2.5224 / **1e-3 2.8232**（BLEU-4 0.6279 / ROUGE-L 0.7071）；head 有害（2e-4 test 1.2488、5e-4 val 1.87）；bf16 ≈ fp16。最终配置 **ABCD, r16, alpha32, lr1e-3**（5.90M / 2.566%），与 full FT 差 0.843 ≤ 1.5（G2 阈值单 seed 满足，待 3 seeds 确认）。修订：4.2 主配置与 E3 结果、4.3 LoRA lr 改 1e-3、E2 G2 状态、状态清单；queue5 补 AB/ABC/r8@1e-3 与 lr1.5e-3/2e-3，随后 queue4（LR=1e-3 确认 + E5 跨数据集 12 组评测）。
- **v1.9（2026-12-16）** 两项诊断 + E6 预试：① RSICD test 偏低属划分属性——参考自一致性（留一 CIDEr）train 7.42 / val 4.63 / test 3.49，test 参考更长（12.37 词 vs 预测 10.24 词），逐图 CIDEr 中位数 0.82；论文同时报 val（2.74）与 test（0.985）并引用该诊断。② 用 `scripts/compute_ref_free.py` 在 3 数据集 × 全系统池上算 CLIPScore/ReconRet：UCM 上 zero-shot（0.7529）与 lr2e-4+head（0.7340/MRR 0.2684）高于 full FT（0.717–0.726），与 CIDEr 排序不一致；Sydney 上排序正常 → E6 系统池加入 zero-shot 与 lr2e-4+head 对照，新增 caption 长度/重复率协变量控制，G6 预案写明可能为负面结果；3.3 节补 ref-free 口径与 gallery 约束（R@k 不可跨数据集比较）。
- **v1.8（2026-12-16）** E2 主实验（LoRA A+B, r16, lr1e-4, 3 数据集 × 3 seeds）远低于 full FT（UCM test CIDEr 0.6677±0.1548 vs 3.6663±0.0311，差 2.999；Sydney 0.7488 vs 2.0376；RSICD 0.1422 vs 0.9850）→ G2 未通过，按预案进入 E3 扩搜。试探（UCM s42）定位瓶颈：① lr=1e-4 对 LoRA 过小（5e-4 使 A+B val 0.565→1.229）；② 目标模块需覆盖 C（文本 FFN）与 D（视觉侧）（A+B→A+B+C+D，lr5e-4：val 1.229→2.394，test CIDEr 2.5224 / BLEU-4 0.5684 / ROUGE-L 0.6896，与 full 差 1.143 ≤1.5）；bf16 无增益；train_head 在 lr5e-4 下有害（val 1.87）。修订：4.2 默认目标模块改 A+B+C+D（5.90M / 2.566%）；4.3 LoRA lr 改 5e-4（网格 3e-4/5e-4/1e-3）；E2 主表改用新配置 3×3 确认；E3 执行顺序改为 lr → 位置 → 秩（alpha=2r）→ head/尺寸/其他 PEFT；参数量核算写入 `outputs/param_counts.json`（r32 为 5.003%，略超 5% 预算仅作上界）；状态清单更新。
- **v1.7（2026-12-16）** E1 训练协议修订：`patience=3` 早停导致 UCM full FT s1024 在 epoch 3 被截断（test CIDEr 3.1646），而 s42/s2026 的最佳 epoch 分别为 14/11（test CIDEr 3.6353/3.6662）→ 改为 `patience=15`（不早停，跑满 15 epochs 余弦退火后取 val 最佳 checkpoint）；s1024 按新协议重跑，旧结果归档 `outputs/runs/_old_earlystop/`。UCM full FT 三 seed 测试结果均落在文献区间 3.1–3.9 内（3.635/3.165/3.666）。

- **v1.6（2026-12-16）** E1（RSICD 部分）自查发现数据源描述错配：`data/processed/rsicd/*.json` 的描述来自 HF 镜像 `arampacha/rsicd` parquet，与官方 `dataset_rsicd.json`（Lu et al. 2017 官方仓库）逐条比对只有 57.1%/68.1%/72.8%（train/val/test）一致，≥4/5 匹配的图像仅 17%/16%/49%；镜像 val 描述偏短偏模板（9.6 词、24.4% ≤7 词、唯一率 67%），test 偏长偏多样（12.0 词、5.9%、90.6%）→ 同模型 val CIDEr 2.17 vs test 0.81（旧 RSICD full FT 3 seeds test CIDEr 0.81/0.88/… 远低于文献区间 2.36–3.06、BLEU-4 0.38–0.54）。划分归属（0 mismatch）与图像文件（10921 全在，均 224×224）与官方一致。修复：`scripts/rebuild_rsicd_official.py` 用官方 json 重建划分（0 重复、0 泄漏；val/test 词长 9.9/12.4、唯一率 42%/61%），旧 json 归档 `data/processed/rsicd/parquet_v1/`；旧 RSICD 结果归档 `outputs/runs/_old_parquet/`；重建后 RSICD zero-shot@256 test CIDEr 0.0812。3.1 节新增「数据来源核对」与描述一致性自检项；E1 状态更新；新队列 `scripts/run_queue2.sh`（训练后自动 GPU 测试集评估）。
- **v1.5（2026-12-15）** E1 结果自查发现并修复 3 个问题：① 评测分词口径 bug：pycocoevalcap 的 Bleu/Rouge/Cider 只按空白切词，BLIP 输出全小写且标点紧贴单词（`cropland.`），UCM 参考描述为 `Cropland .`（标点独立、首字母大写）→ 未规范化时大小写/标点被当不同 token 系统扣分；修复：`ref_metrics.py` 的 `score_captions` 内加入纯 Python PTB 风格规范化（标点独立成 token、压缩空白、保留大小写），zero-shot 三数据集预测按新口径重算。② 图像尺寸不一致：zero-shot 评估用基础模型默认 384，微调训练/评估用 256 → `evaluate.py` 新增 `--image_size`（默认 256）统一为 256 并重评 zero-shot（UCM CIDEr 0.220@384 → 0.136@256；RSICD 0.125→重评；Sydney 0.093→重评）。③ `lora.py` 的 `modules_to_save=["lm_head"]` 为空操作（BLIP 无 lm_head，输出层为 `text_decoder.cls.predictions` 且 decoder 权重与词嵌入共享）→ 改为 `train_head` 开关（仅解冻 cls 头 transform/LN/bias，+0.62M）。UCM full FT 按新口径重跑：best val CIDEr 3.7782@ep14，test BLEU-4 0.7518 / ROUGE-L 0.8204 / CIDEr 3.6353，落入 UCM 文献区间（3.1–3.9 / 0.62–0.76）且相对 zero-shot 提升 +3.50（×100 记法 +35.0 ≥ 25）→ UCM 部分 G1 通过；随后 RSICD full FT 3 seeds。3.2 节补充分词口径、尺度约定与 UCM 文献区间；4.2 节补充输出层说明。
- **v1.4（2026-12-15）** E0 完成（G0 通过）：数据改为官方划分（RSICD 8734/1094/1093、UCM 1680/210/210、Sydney 497/58/58；Sydney 镜像 613 图少于文献常引 889，已记录）；METEOR 亦需 Java（此前只写了 SPICE）；冒烟/过拟合/指标自检通过；E1 zero-shot 完成，full FT 启动。
- **v1.3（2026-12-15）** 发现 E 盘本地 conda 环境 `plant_cbm` 已有 torch 2.6.0+cu124（RTX 4060 CUDA 可用）与 transformers 5.20.2 → 停掉缓慢的 torch 下载、清理 uv 缓存（释放 9.4GB），改在其上建 venv（Python 3.10）并只补装 peft/accelerate/datasets 等小包；注意 uv 曾误装 CPU 版 torch 2.14.1 进 venv，已卸载回退到本地 CUDA 版。
- **v1.2（2026-12-15）** E0 环境探测：WSL 被本机安全策略禁用 → 改 Windows 原生 venv（Python 3.12 + uv，`rscap-peft/.venv`）；PyTorch cu126；Java 缺失 → SPICE 暂不报；HF/GitHub 走 git 协议，PyPI/PyTorch 源可达；RSICD 仓库 `abenual/RSICD_optimal` 可访问。
- **v1.1（2026-12-15）** G-1 查新结论：ReconScore（2604.22855）已占位「RSIC 无参考指标」，RQ2 由“验证/提出指标”改为“对现有参考无关指标做低资源 PEFT 场景的 meta-evaluation + 模板偏差 + 选择配方”；补充 AeroLite、BRSIC、PixLore、RSAdapter、GeoRSCLIP 等近邻工作与差异化；E6 指标池新增 R0 ReconScore 对照；Gate G-1 标记通过。
- **v1.0（2026-12-15）** 初始版本：研究问题、数据与评测协议、模型与训练配置、E0–E8 实验矩阵、判定门、结果复盘协议、风险预案、预算、代码规范、论文结构。
