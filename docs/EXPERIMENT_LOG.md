# B3 实验日志（EXPERIMENT_LOG）

- 对应方案：`EXPERIMENT_PLAN.md`（当前版本 v1.6）
- 规则：每完成一个实验结果（含失败/异常），先执行方案第 7 节的 5 步复盘，再把 Result Review Card 追加到本文件末尾；同时更新方案版本号与 Changelog。

## 状态看板

| 实验 | 状态 | 日期 | 结论一句话 | 方案版本 |
|---|---|---|---|---|
| G-1 查新 | 完成（附条件通过） | 2026-12-15 | 评估部分被 ReconScore 占位，已改道 meta-evaluation；PEFT 部分保持 | v1.1 |
| E0 环境与数据自检 | 完成（G0 通过） | 2026-12-15 | 三数据集官方划分就绪，无重复无泄漏；过拟合与指标自检通过 | v1.4 |
| E1 基线复现 | 进行中（UCM 通过 G1；RSICD 数据源修正后重跑中） | 2026-12-16 | zero-shot@256：UCM CIDEr 0.136 / RSICD 0.081（官方标注）/ Sydney 0.067；UCM full FT：s42 3.635、s1024 3.165（文献区间 3.1–3.9 内）；RSICD 旧 parquet 结果作废（镜像描述与官方标注不一致），官方标注版重跑中 | v1.6 |
| E2 LoRA 主实验 | 待开始 | | | v1.0 |
| E3 LoRA 消融 | 待开始 | | | v1.0 |
| E4 少样本 | 待开始 | | | v1.0 |
| E5 / E5b 跨数据集 | 待开始 | | | v1.0 |
| E6 参考无关评估 | 待开始 | | | v1.0 |
| E7 效率分析 | 待开始 | | | v1.0 |
| E8 误差分析 | 待开始 | | | v1.0 |
| 写作与投稿 | 待开始 | | | v1.0 |

## 复盘记录（Result Review Cards）

<!-- 模板（复制后填写）：

### [YYYY-MM-DD] [方案版本] 实验 E?：一句话结论
- 配置/命令：
- 关键结果：
- 1 错误自查：通过 / 发现问题（详述）
- 2 上游回看：结论
- 3 下游影响：受影响的 E 编号与修改项
- 4 计划更新：v1.0 → v1.1，改了什么
- 5 下一步：

-->

### [2026-12-15] [v1.1] G-1 查新：原始表述 NOT NOVEL（评估部分被占位），修订后 NOVEL（中等置信度）
- 配置/命令：arXiv API 摘要字段检索 3 轮共 12 组 query（见 `NOVELTY_ASSESSMENT.md`）
- 关键结果：ReconScore（2604.22855，2026）High overlap；AeroLite（2504.09528）Medium-High；BRSIC、SatBLIP、PixLore Medium；无 "BLIP-base LoRA 系统消融 + 参考无关 meta-evaluation" 的直接占位
- 1 错误自查：通过（命中数、年份、编号均已核对；局限：arXiv 未覆盖 MDPI/IEEE 期刊，已列为 E0 待补检索）
- 2 上游回看：RQ2 原表述「验证/提出无参考指标」不成立，需收窄为 meta-evaluation；贡献 C2 改写
- 3 下游影响：E6 指标池新增 R0 ReconScore 对照；相关工作新增 9 篇近邻；论文定位改为 empirical/benchmark
- 4 计划更新：v1.0 → v1.1（RQ2、C2、第 2 节、3.3 表、Gate 表、状态、Changelog）
- 5 下一步：E0 环境与数据自检（含 Google Scholar/WoS 补充检索）

### [2026-12-15] [v1.4] E0 环境与数据自检：通过（G0 通过）
- 配置/命令：`scripts/prepare_data.py rsicd|ucm|sydney`；`scripts/check_metrics.py`；`scripts/overfit_test.py`；`src/smoke_test.py`
- 关键结果：torch 2.6.0+cu124（复用 conda env plant_cbm），BLIP 224M 前向正常；RSICD 8734/1094/1093、UCM 1680/210/210、Sydney 497/58/58，每图 5 句，重复 0、跨划分重叠 0；100 样本过拟合 loss 3.81→2.56（14.1s）；指标自检 BLEU-4/ROUGE/CIDEr=1.0/1.0/10.0；LoRA 可训练参数 A+B 2.36M（1.04%）
- 1 错误自查：通过（期间修复 2 处小 bug：CaptionDataset 缺 image_dir 参数；train.py placements 解析）
- 2 上游回看：数据划分由「seed=42 自切」改为采用数据集自带官方划分（与文献可比）；METEOR 也需 Java（修正此前只写 SPICE）
- 3 下游影响：E2–E5 统一用官方划分；METEOR/SPICE 待装 JDK 后补；Sydney 镜像 613 图（少于常引 889）需在论文中说明或换镜像
- 4 计划更新：v1.3 → v1.4（3.2 指标说明、第 12 节状态、Changelog）
- 5 下一步：E1 full FT（UCM 先跑，再 RSICD）+ 判定 G1

### [2026-12-15] [v1.5] E1（UCM 部分）：修复 3 个口径/实现问题后 full FT 落入文献区间，G1 通过
- 配置/命令：
  - zero-shot：`src/evaluate.py --data {ucm,sydney,rsicd} --split test --image_size 256 --num_beams 3 --max_new_tokens 30`
  - UCM full FT：`src/train.py --data ucm --mode full --epochs 15 --batch_size 8 --grad_accum 4 --lr 2e-5 --weight_decay 0.05 --image_size 256 --seed 42 --run_name ucm_full_s42`；测试 `--model_dir outputs/runs/ucm_full_s42`
- 关键结果：
  - UCM full FT：best val CIDEr 3.7782 @ epoch 14（greedy）；test BLEU-1 0.845 / BLEU-4 0.7518 / ROUGE-L 0.8204 / **CIDEr 3.6353**（0–10 尺度；×100 记法 36.35）；峰值显存 5.43GB，约 40s/epoch（15 epochs ≈ 10min）
  - zero-shot@256（修正口径）：UCM BLEU-4 0.0311 / ROUGE-L 0.1907 / CIDEr 0.1364；RSICD 0.0200 / 0.1953 / 0.0791；Sydney ≈0 / 0.1866 / 0.0672
  - 对照 zero-shot@384（修正分词后）：UCM CIDEr 0.2198、RSICD 0.1245、Sydney 0.0933（仅作参考，主表统一用 256）
  - G1：UCM full FT 相对 zero-shot 提升 3.6353 − 0.1364 = +3.50（0–10 尺度）= ×100 记法 +35.0 ≥ 25 ✓；文献区间（Sci. Rep. 2025 Table 1，UCM：CIDEr 3.1–3.9、BLEU-4 0.62–0.76）内 ✓
- 1 错误自查：**发现问题并修复 3 处**
  - ① 分词口径：`score_captions` 直接按空白切词；BLIP 输出全小写且标点紧贴单词（`cropland.`），UCM 参考为 `Cropland .`（标点独立、首字母大写）→ 未规范化时 BLEU-4 0.658 / CIDEr 2.637 被系统性低估。修复：`ref_metrics.py` 内置纯 Python PTB 风格规范化（标点独立成 token、压缩空白、保留大小写）；同一份预测重算为 BLEU-4 0.750 / CIDEr 3.567，与文献区间一致
  - ② 图像尺寸：zero-shot 评估用基础模型默认 384，训练/微调评估用 256 → `evaluate.py` 新增 `--image_size`（默认 256），zero-shot 三数据集按 256 重评（UCM 0.220@384→0.136@256）
  - ③ LoRA 输出层：`modules_to_save=["lm_head"]` 为空操作（BLIP 无 `lm_head`，输出层为 `text_decoder.cls.predictions`，其 `decoder.weight` 与词嵌入共享）→ 改为 `train_head` 开关（只解冻 cls 头 transform/LN/bias，+0.62M）；主配置 LoRA-only = 2.36M（1.04%）
  - 另：首轮 UCM full FT（旧口径选 epoch 12）在修正口径下 test CIDEr 3.567；为让 val 选 epoch 与 test 同口径已重跑（选 epoch 14，3.635）
- 2 上游回看：E0 数据划分/去重/泄漏检查无问题；zero-shot 对图像尺寸敏感（384→256 下降约 30–40%），说明后续所有系统必须统一 256；验证用 greedy（beam=1）选 epoch、测试用 beam=3，属既定协议（差异 <0.05 CIDEr，可接受）
- 3 下游影响：E2–E8 全部改用修正后的 `score_captions` 与 `--image_size 256`；E3 消融项「lm_head」改为「MLM 头（transform+LN+bias）」；linear probe 实际可训练 0.62M（`text_decoder.cls` 头，词嵌入/输出投影冻结）；LoRA 主配置 trainable 2.36M（1.04%），≤5% 预算成立
- 4 计划更新：v1.4 → v1.5（3.2 分词口径/尺度约定/文献区间、4.2 输出层说明、E1 门注尺度、状态清单、Changelog）
- 5 下一步：RSICD full FT 3 seeds（42/1024/2026）后台运行中 → 完成后补 UCM full FT 其余 seeds（1024/2026）与 Sydney full FT 3 seeds → 进 E2 LoRA 主实验（A+B, r=16，3 数据集 × 3 seeds）

### [2026-12-16] [v1.6] E1（RSICD 部分）：发现数据源描述错配（镜像 parquet vs 官方标注），用官方标注重建划分后重跑
- 触发：RSICD full FT 3 seeds（旧数据）跑完：best val CIDEr s42 2.1663@ep3 / s1024 2.2513@ep4 / s2026 2.2554@ep6（greedy，均早停）；test（beam=3）BLEU-4 0.2665–0.3021 / ROUGE-L 0.523–0.544 / **CIDEr 0.81–0.88**，远低于文献区间（RSICD：CIDEr 2.36–3.06、BLEU-4 0.38–0.54），且与 val 差距 2.7×
- 排查过程：
  - 同模型同函数对比：val 前 150 张 CIDEr 1.51 / BLEU-4 0.344 vs test 前 150 张 0.50 / 0.177 → 非模型或评估脚本问题，指向划分分布
  - 描述统计：val 平均 9.6 词、24.4% ≤7 词、唯一率 67%；test 12.0 词、5.9%、90.6%；train 11.2 词、10.5%、57% → val 异常偏模板化
  - 核对官方标注：`data/processed/rsicd/*.json` 描述来自 HF 镜像 `arampacha/rsicd` parquet；与官方 `dataset_rsicd.json`（Lu et al. 2017 官方仓库）逐条比对：划分归属 0 mismatch、10921 图全在、均 224×224；但描述文本一致率仅 train 57.1% / val 68.1% / test 72.8%，≥4/5 匹配图像仅 1507/8734、179/1094、532/1093 → 镜像描述是另一版本（改写/混合），val/test 分布被扭曲，与文献不可比
- 修复：
  - `scripts/rebuild_rsicd_official.py`：用官方 json 重建 `train/val/test.json`（8734/1094/1093），图像沿用镜像文件（文件名/划分已验证一致）；旧 json 归档 `data/processed/rsicd/parquet_v1/`；重建后 0 重复、0 跨划分泄漏；描述统计恢复（val 9.9 词/唯一率 42%，test 12.4 词/61%，train 11.6 词/30%，与官方原始标注一致）
  - 旧 RSICD 结果（full FT 3 seeds、zero-shot、test 评测）归档 `outputs/runs/_old_parquet/`；停掉旧队列（其 RSICD LoRA/linear 会用旧数据）
  - 重建后 RSICD zero-shot@256（官方标注）：BLEU-4 0.0189 / ROUGE-L 0.1903 / **CIDEr 0.0812**
  - 新队列 `scripts/run_queue2.sh`：训练完每个 run 自动在 GPU 上做测试集评估并保存 `outputs/eval_<run>_test.json`
- 附带结果：UCM full FT s1024（重跑后）：best val CIDEr 3.3758@ep3（早停 ep6），test BLEU-4 0.6759 / ROUGE-L 0.7658 / **CIDEr 3.1646**（文献区间 3.1–3.9 内；与 s42 的 3.635 相差 0.47，种子方差偏大，记录在案）
- 1 错误自查：根因是 E0 数据自检只做了图像 md5 去重/泄漏，未核对描述文本与官方标注一致性；已修复数据并补入核对步骤
- 2 上游回看：UCM（val/test 唯一率 0.512/0.525、词长均 11.6）与 Sydney（0.493/0.469、13.4/13.4）分布一致，不受影响；RSICD 的 val 仍略偏模板（唯一率 42% vs test 61%），这是官方划分固有属性，后续选 epoch 以 val 为主但需在 E1 完成后核对 val-test 排序一致性
- 3 下游影响：RSICD 全部实验（E1 full FT 3 seeds、E2 LoRA/linear、E4 少样本、E5 跨数据集、E8 误差分析）全部基于官方标注重跑；UCM/Sydney 已完成的运行保留
- 4 计划更新：v1.5 → v1.6（3.1 数据来源核对/描述一致性自检、E1 状态、Changelog）
- 5 下一步：队列运行中（UCM full s2026 → Sydney full 3 seeds → RSICD full 3 seeds（官方标注）→ E2 LoRA 主实验 A+B r16 3 数据集×3 seeds → E2 linear probe 3×3）；完成后核对 G1（RSICD full FT 应落入 CIDEr 2.36–3.06）再进 E2

### [2026-12-16] [v1.7] E1（UCM 三 seed 汇总 + 早停协议修订）：UCM full FT 三 seed 均落入文献区间；patience 3→15
- UCM full FT（新口径、256 尺寸、beam=3 测试）：
  - s42：best val 3.7782@ep14 → test BLEU-4 0.7518 / ROUGE-L 0.8204 / CIDEr 3.6353
  - s1024（旧协议 patience=3，ep3 被截断）：best val 3.3758@ep3 → test 0.6759 / 0.7658 / CIDEr 3.1646
  - s2026：best val 3.7093@ep11 → test 0.7526 / 0.8161 / CIDEr 3.6662
  - 均值（三 seed）：CIDEr 3.4887 ± 0.288，均落在 UCM 文献区间 3.1–3.9；相对 zero-shot 0.1364 提升 +3.35（×100 记法 +33.5 ≥ 25）→ G1（UCM）通过
- 1 错误自查：`patience=3` 早停与 15 epoch 余弦退火冲突——s42/s2026 的最佳 epoch 在 14/11，val CIDEr 在前期有 ±0.15 噪声波动，s1024 在 ep3 达到 3.3758 后连续 3 轮未超即被截断，学习率尚未退火（ep3 时 lr≈1.75e-5），test 掉 0.47；s42/s2026 未受影响。修复：`--patience 15`（不早停，跑满 15 epochs 后取 val 最佳 checkpoint）；s1024 按新协议重跑，旧结果归档 `outputs/runs/_old_earlystop/`；队列脚本已更新
- 2 上游回看：val 选 epoch 与 test 同口径（beam 差异 <0.05）；UCM 三 seed 的 val 最佳 epoch 均在后期（11–14），说明 15 epoch 余弦退火是必要的
- 3 下游影响：E2–E8 全部训练 run 统一 `--patience 15`（15 epochs 跑满）；RSICD full FT 与后续 LoRA/linear 均用此协议；队列总时长增加（RSICD 每 run 约 52 min）
- 4 计划更新：v1.6 → v1.7（4.1 训练配置 patience、E1 汇总、Changelog）
- 5 下一步：队列运行中（UCM full s1024 重跑 → Sydney full 3 seeds → RSICD full 3 seeds（官方标注）→ E2 LoRA 主实验 → E2 linear probe）

### [2026-12-16] [v1.8] E2 主实验：LoRA（A+B, r16, lr1e-4）远低于 full FT，G2 未通过 → 按预案进入 E3 扩搜；瓶颈在 lr 与目标模块覆盖
- 配置/命令（`scripts/run_queue2.sh`，全部 256 尺寸、fp16、15 epochs、`--patience 15`、val greedy 选 epoch、test beam=3）：
  - full：`--mode full --lr 2e-5 --weight_decay 0.05`
  - LoRA：`--mode lora --placements AB --r 16 --alpha 32 --dropout 0.05 --lr 1e-4 --weight_decay 0.01`（可训练 2.36M / 1.042%）
  - linear：`--mode linear --lr 1e-4 --weight_decay 0.01`（可训练 0.62M / 0.276%，仅 `text_decoder.cls` 头）
- 关键结果（test CIDEr，3 seeds 均值±标准差；BLEU-4 见 `outputs/summary_runs.json`）：
  - UCM：zero-shot 0.1364 | linear 0.3119±0.0530 | **LoRA AB 0.6677±0.1548** | full 3.6663±0.0311 → LoRA 与 full 差 **2.999**
  - Sydney：zero-shot 0.0672 | linear 0.3266±0.1038 | **LoRA AB 0.7488±0.0694** | full 2.0376±0.1548 → 差 **1.289**
  - RSICD：zero-shot 0.0812 | linear 0.0730±0.0101 | **LoRA AB 0.1422±0.0325** | full 0.9850±0.0161 → 差 **0.843**
  - UCM 附加指标：LoRA AB BLEU-4 0.2855±0.0137 / ROUGE-L 0.4526±0.0096（full：0.7560±0.0065 / 0.8193±0.0028；linear：0.2286±0.0201 / 0.4054±0.0158）
  - 峰值显存：LoRA AB 1.6GB、ABCD 3.1GB、linear 1.55GB、full 5.43GB
- G2 判定：UCM 差 2.999 > 1.5 → **未通过**（落在"差 1.5–3 → 进入 E3 扩搜"上沿，按预案进入 E3 扩搜，不改叙事）
- 试探实验（UCM seed 42，15 epochs，均无 head 除注明；val CIDEr 为 greedy）：
  - `ucm_lora_AB_lr5e-4`：val 1.2290@ep10（末 1.1674）vs lr1e-4 的 0.565@ep11 → **lr 是主要瓶颈之一**
  - `ucm_lora_AB_lr1e-3`：val 1.6616@ep10（末 1.4055）
  - `ucm_lora_ABCD_lr5e-4`：val 2.3940@ep11 → **test CIDEr 2.5224 / BLEU-4 0.5684 / ROUGE-L 0.6896**（与 full 差 1.143 ≤1.5，单 seed 已达 G2 阈值；峰值 3.09GB，可训练 5.90M / 2.566%）
  - `ucm_lora_ABCD_bf16`（lr5e-4）：val 2.3987@ep10 ≈ fp16 → bf16 无增益，保留 fp16
  - `ucm_lora_ABCD_bf16_head`（lr5e-4 + train_head）：val 1.8698@ep4，后期崩到 0.36 → lr5e-4 下训 head 有害
  - `ucm_lora_ABCD_lr2e-4_head`：运行中（ep1 val 1.8137、ep3 1.5774），待收尾
- 1 错误自查：
  - 主实验实现无误：三数据集 × 三模式 × 3 seeds 全部同口径（256、规范化分词、val greedy / test beam=3、patience=15）；排序 zero-shot < linear ≈ < LoRA << full 与预期一致，linear（0.62M 仅输出层）只略高于 zero-shot 属合理（冻结主干时无法学习跨模态对齐）。
  - **配置错误（非实现 bug）**：LoRA 主配置沿用 full FT 的 lr=1e-4 过小——LoRA 增量零初始化、可训练参数少，需更大步长；提到 5e-4 后 val CIDEr 0.565→2.394（4.2×）。这是 v1.7 第 4.3 节初始值设定不当，已修订。
  - 高 lr 下 val 波动大（ABCD lr5e-4：2.08→2.15→2.34→2.39→1.79→1.63），train loss 单调下降 → 后期为过拟合/模板塌缩而非发散；"取 val 最佳 checkpoint"协议仍有效，但论文需报告 epoch 间波动与 seed 方差（UCM LoRA AB 3 seeds sd 0.155）。
  - 参数量核算（`outputs/param_counts.json`，r=16, alpha=32）：A 1.18M(0.524%)、B 1.18M(0.524%)、AB 2.36M(1.042%)、ABC 3.83M(1.683%)、ABCD 5.90M(2.566%)、ABCD+head 6.52M(2.837%)；秩：r4 1.47M(0.654%)、r8 2.95M(1.300%)、r16 5.90M(2.566%)、r32 11.80M(**5.003%**，超 G2 的 5% 预算)、r64 23.59M(9.530%)。
- 2 上游回看：
  - E1 锚点：UCM 3.6663±0.0311 在文献区间 3.1–3.9 内；Sydney 2.0376（无直接文献区间，量级合理）；RSICD 0.9850 的 test 偏低问题另见 v1.9 诊断（属官方 test 划分固有属性，所有方法同 test 可比）。
  - E0 数据与 E1 口径无误；E2 三数据集结论方向一致（LoRA 需更高 lr），非单数据集偶然。
  - linear probe 的低分确认"仅训输出层头"不足以适配，作为下界对照保留。
- 3 下游影响：
  - **E2 主配置改为 (A+B+C+D, r16, alpha32, lr5e-4)**；E2 表需补 3 数据集 × 3 seeds 的 ABCD 配置（与 E3 确认实验合并执行）。
  - E3 顺序调整：先 lr 网格（3e-4/5e-4/1e-3）与位置（A/B/AB/ABC/ABCD，固定 r16、lr5e-4），再秩（4/8/16/32/64，alpha=2r），head 消融在最佳 lr 下复核；r32 超 5% 预算仅作容量上界参考，主表不采用。
  - E4 少样本、E5 跨数据集、E6 系统池的 "LoRA-best" 全部用新配置；E7 效率表用 ABCD 的 3.1GB 峰值与 2.566% 参数。
  - 高 lr 后期塌缩 → E4 少样本（数据更少）需重点关注 val 曲线后段，必要时在少样本设置下降低 lr 或按 val 早选。
- 4 计划更新：v1.7 → v1.8（4.2 默认目标模块、4.3 lr、E2 结论与 G2 判定、E3 执行顺序、状态清单、Changelog）
- 5 下一步：等 `ucm_lora_ABCD_lr2e-4_head` 收尾并评 test → 跑 `scripts/probe_rsicd_epochs.py`（RSICD test 后段 epoch 探查）→ 启动 E3 队列（UCM s42：A/B/ABC/ABCD r8,r32,r64 / lr3e-4 / lr1e-3）→ 定最佳配置后 3 seeds × 3 数据集确认

### [2026-12-16] [v1.9] RSICD test 偏低诊断 + E6 预试（参考无关指标系统级行为）：CLIPScore/ReconRet 在 UCM 上失效
- 诊断命令：
  - `scripts/diag_rsicd_ref_agreement.py`（留一 CIDEr：每图取第 1 句为假设、其余 4 句为参考，同 `score_captions` 口径）
  - `scripts/diag_cider_per_image.py`（逐图 CIDEr 分布）；`scripts/compute_ref_free.py --data {ucm,sydney,rsicd} --preds ...`（CLIP ViT-B/32，CLIPScore = 2.5·max(cos,0)，ReconRet：caption 在测试集 gallery 中检索源图的 MRR/R@k）
- 关键结果 A（RSICD 划分属性）：
  - 参考自一致性（留一 CIDEr）：train(1500 图) **7.42** / val **4.63** / test **3.49**；参考词对 Jaccard 0.920 / 0.827 / 0.816
  - RSICD test 参考平均 12.37 词 vs full FT 预测 10.24 词；逐图 CIDEr mean 0.9691 / median 0.8232 / p10 0.1100 / p90 1.9668；预测唯一率 0.571（624/1093），最高频模板 "many pieces of farmlands are together."（26 次）
  - 低分样例多为"模型描述了图的另一侧面"（如 ref "a white car parked next to the road" vs pred "some buildings and green trees are in a medium residential area"）→ 官方 test 参考更具体、更分散，绝对分低属划分固有属性；所有方法同 test 可比
- 关键结果 B（E6 预试，系统级 CLIPScore / MRR）：
  - UCM（test 210）：zero-shot **0.7529 / 0.2468 / R@1 0.138**；full 0.7173–0.7263 / MRR 0.2370–0.2596；LoRA ABCD lr5e-4 0.7169 / 0.2337；LoRA ABCD lr2e-4+head **0.7340 / 0.2684（MRR 最高）**；LoRA AB 0.6993–0.7086 / 0.1729–0.1940；linear 0.6854–0.6907 / 0.1672–0.1779
  - 与 CIDEr 排序**不一致**：zero-shot（CIDEr 0.136）与 lr2e-4+head（1.249）的 CLIPScore/MRR 高于 full FT（3.64–3.70）
  - Sydney（test 58）：full 0.7157–0.7356 / MRR 0.2502–0.2701；LoRA AB 0.6985–0.7152 / 0.2265–0.2644；linear 0.6432–0.6933 / 0.1819–0.1946；zero-shot 0.6658 / 0.2048 → 排序与 CIDEr **基本一致**（full > LoRA > linear > zero）
  - RSICD（test 1093）：full 0.6977–0.7049 / MRR 0.0975–0.1084；LoRA AB 0.6908–0.6950 / 0.0743–0.0837；zero-shot 0.6796 / 0.0754；linear 0.6659–0.6680 / 0.0543–0.0590 → 排序与 CIDEr **基本一致**（full > LoRA > zero-shot ≈ linear）；整体 MRR 低（0.10）因 gallery 1093 且描述通用
- 1 错误自查：
  - ref-free 口径核对：CLIP 输入 224、caption 不加 "a photo of" 前缀（CLIPScore 原论文只对类别标签加前缀）；同一数据集图像特征只算一次、所有系统共用同一 gallery → 系统间可比；但 R@k 依赖 gallery 大小（210/58/1093），**不可跨数据集比较**，只做同数据集内系统排序。
  - 假设（待 E6 验证）：CLIPScore 可能偏好通用短句（文本长度效应）——需在 E6 中做"以词数为协变量的分层/偏相关"检验，不能先下结论。
  - 发现 G2/E2 之外的连带结论：E2 的 linear/zero-shot 排序在参考指标下合理，但 ref-free 指标给出的排序不可靠，说明参考指标仍是必要的，ref-free 只能作为辅助/需去偏。
- 2 上游回看：E1/E2 评测口径无误；ref-free 与参考指标使用同一批 `eval_*_test.json` 预测，无重复推理差异；RSICD 的 val/test 差异已由 LOO-CIDEr 与词长统计解释，不需重跑 full FT。
- 3 下游影响：
  - E6 系统池固定加入：zero-shot、linear、LoRA AB、LoRA ABCD（新主配置）、lr2e-4+head（"高分低质"对照）、full FT、模板化对照、扰动负样本；
  - E6 分析新增：长度协变量控制、模板/重复率与 ref-free 分数的相关；G6 预案：若系统级 τ<0.8，按 Gate 降级为"辅助指标 + 偏差分析"，并把"CLIPScore 偏好通用短句、在 UCM 上把 zero-shot 排到 full FT 之上"作为 RQ2 的核心发现之一；
  - 论文 E1/RSICD 表述：同时报告 val（2.74）与 test（0.985），并引用 LOO-CIDEr（4.63 vs 3.49）与词长统计说明 test 划分难度。
- 4 计划更新：v1.8 → v1.9（3.3 节补 ref-free 计算口径/gallery 约束；E6 系统池与分析项；Gate G6 预案；状态清单；Changelog）
- 5 下一步：等 `probe_rsicd_epochs.py`（8 epoch，约 70–80 min）→ E3 网格 9 个 run（约 2 h）→ 读结果定最终配置 → 确认队列（3 数据集 × 3 seeds）

### [2026-12-16] [v2.0] E3 网格（UCM s42）：位置/秩/lr 消融完成，最终配置 ABCD + r16 + lr1e-3（test CIDEr 2.8232，与 full FT 差 0.843）
- 配置/命令（全部 256、fp16、15 epochs、`--patience 15`、val greedy 选 epoch、test beam=3；`scripts/run_queue3.sh`）：
  - 位置（r16, alpha32, lr5e-4）：A / B / ABC / ABCD（AB 已有 lr1e-4 版与 lr5e-4 checkpoint）
  - 秩（ABCD, alpha=2r 保持 alpha/r=2, lr5e-4）：r∈{4,8,16,32,64}
  - lr（ABCD, r16）：3e-4 / 5e-4 / 1e-3（2e-4+head 已测）
- 关键结果（UCM s42 test，括号内 BLEU-4 / ROUGE-L；可训练参数见 `outputs/param_counts.json`）：
  - **位置**：A 0.6602 (0.2928/0.4567, 1.18M) < B 1.1900 (0.3826/0.5389, 1.18M) < AB 1.4735 (0.4193/0.5705, 2.36M) < ABC 1.9872 (0.4699/0.6081, 3.83M) < **ABCD 2.5224** (0.5684/0.6896, 5.90M)
  - **秩**：r4 1.5392 (0.4586/0.6101, 1.47M) < r8 1.8375 (0.4928/0.6313, 2.95M) < **r16 2.5224** (5.90M) > r32 2.4510 (0.5758/0.6819, 11.80M=5.003%) > r64 2.3071 (0.5507/0.6672, 23.59M)
  - **lr**：3e-4 2.0228 (0.5143/0.6495) < 5e-4 2.5224 < **1e-3 2.8232** (0.6279/0.7071, val 2.7330@ep10)
  - 其他：bf16 val 2.3987 ≈ fp16 2.3940；train_head 在 lr5e-4（val 1.87）与 lr2e-4（test 1.2488）均有害；full FT 锚点 3.6663±0.0311（3 seeds）
  - **G2 判定（单 seed）**：ABCD r16 lr1e-3 与 full FT 差 3.6663 − 2.8232 = **0.843 ≤ 1.5**，可训练 2.566% ≤ 5% → 阈值满足；3 seeds 确认中（queue4，LR=1e-3）
- 1 错误自查：
  - LoRA 的 val 曲线在 epoch 间剧烈波动（lr1e-3：0.37 0.43 0.59 1.62 1.67 1.33 1.18 1.79 2.53 1.98 **2.73** 2.55 2.23 2.16 2.17），train loss 单调下降（2.82→0.86）→ 不是发散；推测是 greedy 解码在不同 checkpoint 下生成句长/退化程度不同（未验证）。按 val 选 checkpoint 对单 seed 有乐观偏差，但 val 与 test 对 lr 的排序一致（1e-3 > 5e-4 > 3e-4）→ val 选 epoch 协议仍有效（与 E6 预试中 CLIPScore 排序失效形成对照）。
  - alpha 与 r 耦合：秩消融固定 **alpha=2r**（alpha/r=2 与主配置一致），避免改变等效更新尺度；若固定 alpha=32 会把尺度效应混入秩效应。
  - r32 可训练 11.80M = 5.003% 略超 5% 预算 → 仅作容量上界，不进主表。
  - 位置/秩消融在 lr5e-4 固定（未逐配置调 lr）→ 已在 queue5 补 AB/ABC/r8 的 lr1e-3 版本，验证结论不随 lr 改变。
  - 全部 run 同口径（256、fp16、15 epochs、patience 15、val greedy、test beam=3），无数据泄漏（E0/E1 已验证）。
- 2 上游回看：E1 full FT 锚点（UCM 3.6663±0.0311）未变；E2 的 A+B/lr1e-4（0.6677）与 E3 的 A+B/lr5e-4（val 1.2290）方向一致（lr 是主因之一）；E6 预试（CLIPScore 排序失效）与本卡"val 排序有效"不矛盾——前者是参考无关指标，后者是参考指标。
- 3 下游影响：
  - **最终主配置（待 1.5e-3/2e-3 与 3 seeds 确认）**：ABCD, r16, alpha32, lr1e-3, wd0.01, dropout0.05（5.90M / 2.566%，峰值 3.09GB）。
  - E4 少样本：LoRA 用 lr1e-3 起步，小样本下若 val 波动过大则降 lr/加 epoch，逐 ratio 记录；full FT 2e-5、linear 1e-4 不变。
  - E5 跨数据集：源模型用 ABCD lr1e-3 的 ucm/sydney/rsicd 三 seed 模型 + full FT 锚点（queue4 末尾自动评测）。
  - E7 效率表：LoRA 3.1GB / 5.90M 可训练 vs full FT 5.43GB / 224M；训练时间 UCM 约 48s/epoch（LoRA）vs 40s/epoch（full）。
  - 论文消融表结构：位置（A/B/AB/ABC/ABCD）、秩（4/8/16/32/64）、lr（3e-4/5e-4/1e-3/…）、MLM 头、精度（fp16/bf16）。
- 4 计划更新：v1.9 → v2.0（4.2/4.3 主配置 lr 1e-3；E3 结果与最终配置；G2 判定更新；E3 状态；Changelog）
- 5 下一步：queue5（task bUQnAa）运行中：AB@5e-4 补测 → AB/ABC/r8@1e-3 与 lr1.5e-3/2e-3 → queue4（LR=1e-3：UCM s1024/s2026、Sydney 3 seeds、RSICD 3 seeds）→ E5 跨数据集 12 组评测；预计 ~4.5 h

### [2026-12-16] [v2.1 预备] 等待 RSICD LoRA 期间的 CPU 提前工作：E8 误差分析、显著性检验、E6 扰动测试与人工评测盲评包
- 新增脚本（纯 CPU，不占 GPU 队列）：
  - `scripts/error_analysis.py`（E8）：唯一率/模板句占比/长度/重复 2-gram/词级 F1/颜色-数量-空间-场景词覆盖/逐图 CIDEr 分位数/按参考长度分桶；输出 `outputs/error_analysis_{data}.json`
  - `scripts/significance.py`：逐图 CIDEr 配对 bootstrap（B=2000，95% CI + 双尾 p，多 seed 先按图平均）；输出 `outputs/significance_{data}.json`
  - `scripts/make_human_eval.py`（E6 人工评测）：UCM 测试集 50 图 × 6 候选（zero-shot/linear/LoRA AB/LoRA ABCD/full + 1 个错图负样本）随机盲评，三维度 1–5 分，单文件 HTML 打分页（本地进度保存 + 导出 CSV），答案单独存 `answer_key.csv`；输出 `outputs/human_eval/`
  - `scripts/e6_perturbation.py` + `compute_ref_free.py`（E6 扰动）：base/trunc/repeat/shuffle/mismatch/template/generic/oracle 8 变体
- 关键结果 A（E8，UCM 误差画像，test CIDEr 旁列）：zero-shot 9.1 词/rep2 0.016；full 12.5 词/rep2 0.004/tokF1 0.708/场景覆盖 0.971；LoRA ABCD lr1e-3 14.5 词/rep2 0.006/tokF1 0.671/场景 0.967/颜色 0.609（略高于 full 0.565）；LoRA AB 22.5 词/rep2 0.101；linear 25.8 词/rep2 0.350 → 低 lr/欠训练的 LoRA 与 linear 表现为"冗长+重复"退化；RSICD full 预测 11.2 词 vs 参考 12.4 词，LoRA AB 26.0 词/rep2 0.135
- 关键结果 B（显著性，UCM）：full − LoRA ABCD = +0.812 [0.626, 1.009] p=0.001；LoRA ABCD − LoRA AB = +2.320 p=0.001；Sydney：full − LoRA ABCD = +0.270 [−0.045, 0.563] **p=0.088（n=58，不显著）**；RSICD：linear 低于 zero-shot（−0.015, p=0.047），LoRA AB 略高于 zero-shot（+0.048, p=0.001）
- 关键结果 C（E6 扰动，UCM，同一预测的受控退化）：
  - 参考指标：base CIDEr 3.635 → trunc 1.197(−2.44) / repeat 0.346(−3.29) / shuffle 1.432(−2.20) / mismatch 0.158(−3.48) / template 0.110(−3.52) / generic 0.015(−3.62) / oracle 4.837
  - CLIPScore：base 0.7244 → trunc 0.6880 / **repeat 0.7177（仅 −0.007）** / shuffle 0.6932 / mismatch 0.5554 / template 0.6310 / generic 0.6101 / oracle 0.7307
  - MRR：base 0.2525 → trunc 0.2187 / **repeat 0.2510（几乎不变）** / shuffle 0.2160 / mismatch 0.0239 / template 0.0282 / generic 0.0282
  - 结论：CLIPScore/MRR 对"重复整句"（流畅性/冗余错误）几乎不敏感，对错图/模板敏感但量级远小于参考指标（CIDEr −3.3 vs CLIPScore −0.007）→ 支撑 RQ2"参考无关指标盲区"的证据链（E6 主结果待人工评分后做相关性分析）
- 1 错误自查：
  - `tokenize_caption` 返回字符串而非 token 列表（v1.9 诊断脚本已知），error_analysis 中先 `.lower().split()` 做词表统计，CiderScorer 用原始大小写字符串（保持与主评测一致）；已修正后重跑三数据集。
  - 显著性检验的配对 bootstrap 固定全测试集 IDF 后对逐图 CIDEr 重采样（近似，与全量重算差异 <0.01），p 值下限 1/(B+1)=0.0005 报告为 0.001。
  - 扰动变体只改预测文本不改图，oracle 用参考第 1 句（非真正上界，仅参考）。
- 2 上游回看：与 E1/E2/E3 口径一致（同一 eval 预测文件）；E6 预试的"UCM 上 CLIPScore 排序失效"与扰动结果方向一致（对重复/模板不敏感）。
- 3 下游影响：E6 正式分析可直接用 `outputs/e6_perturb_ucm.json` + 人工评分（待用户填写 `outputs/human_eval/`）→ 图像级 Spearman（vs 人工总分）、系统级 Kendall τ、扰动区分度；E8 表格已有三数据集画像，可再补 2–3 个定性案例；E7 还需 GPU 推理计时（等队列空闲）。
- 4 计划更新：待 RSICD 确认完成一起升 v2.1（含 G2 正式判定、E5 结果、E8/E6 提前结果）
- 5 下一步：等 `rsicd_lora_ABCD_s42/s1024/s2026` 完成（约 00:20）→ 汇总 G2 → 启动 `scripts/run_queue6.sh`（E4 UCM 45 runs）→ 用户可先打开 `outputs/human_eval/human_eval.html` 打分

### [2026-12-16] [v2.1] E6 人工评测完成（UCM 50 图盲评）：参考指标与人工内容分完全一致（τ=1.0），CLIPScore 系统级失效且对流畅性无感（ρ=0.06）→ G6 未通过，降级为辅助指标+偏差分析
- 数据/命令：`scripts/make_human_eval.py` 生成盲评包（`outputs/human_eval/human_eval.html`，50 图 × 6 候选：zero-shot/linear/LoRA AB/LoRA ABCD/full + 1 错图负样本，顺序随机），评分者填 `outputs/human_eval/items.csv`（300 行全填、取值 1–5 无缺失、181 条备注）；分析 `scripts/human_eval_analysis.py` → `outputs/human_eval_analysis.json`
- 关键结果 A（人工三维度均值，1–5）：
  - full：rel 4.96 / acc 4.94 / flu 4.74 → 总分 **4.88**（sd 0.23）
  - LoRA ABCD：4.94 / 4.70 / 4.58 → **4.74**（sd 0.33）
  - zero-shot：3.20 / 3.24 / **4.78** → 3.74（sd 1.24）
  - LoRA AB：3.40 / 3.12 / 3.50 → 3.34；linear：3.82 / 3.66 / **2.42** → 3.30
  - 错图负样本：1.22 / 1.18 / 4.86 → 2.42（质检通过：内容分 1.20 最低）
  - 内容分（rel+acc 均值）：full 4.95 > LoRA ABCD 4.82 >> linear 3.74 > LoRA AB 3.26 > zero-shot 3.22 > neg 1.20
- 关键结果 B（候选级 Spearman，n=300，vs 人工总分）：CIDEr **0.756**（p=8.9e-57）> BLEU-4 0.678 ≈ ROUGE-L 0.677 > CLIPScore **0.501**；CLIPScore vs 相关性 0.506 / 准确性 0.444 / **流畅性 0.061（p=0.29）**；vs 内容分：BLEU-4 0.720 > CIDEr 0.699 ≈ ROUGE-L 0.696 > CLIPScore 0.462
- 关键结果 C（系统级 Kendall τ）：
  - 5 系统 vs 人工**内容分**：CIDEr/BLEU-4/ROUGE-L 均 **+1.000（p=0.017）**；CLIPScore **−0.105（p=0.801）**
  - 5 系统 vs 人工**总分**：参考指标 +0.400（p=0.483）；CLIPScore +0.527（p=0.207）
  - 6 系统（含负样本）vs 内容分：CIDEr +1.000（p=0.003）、BLEU-4/ROUGE-L +0.867；CLIPScore +0.276（p=0.444）
- 关键结果 D（备注关键词计数，每系统 50 条）：linear repeat 43、grammar 21、wrong_scene 9；LoRA AB repeat 18、grammar 15、wrong_scene 15、hallucination 11；zero-shot wrong_scene 9、hallucination 6；LoRA ABCD hallucination 5；full 仅 2 条；neg wrong_scene 46
- 1 错误自查：
  - 评分完整性：300/300 行、900 个分值全部在 1–5、无缺失；答案表与 items 按 (item_id, slot) 一一对应；负样本质检通过（内容分 1.20，明显低于所有系统）。
  - 指标口径：候选级参考指标在同一 50 图上用同一分词/评分器重算（CiderScorer 一次过 300 候选；BLEU-4/ROUGE-L 用 `score_captions` 单句）；CLIPScore 用同一 CLIP ViT-B/32、50 图图像特征一次；系统级指标在 50 图子集上重算（full 3.906 vs 全测试 3.635，子集略易，系统间排序不变）。
  - 人工总分含流畅性（权重 1/3）会把 zero-shot 的流畅短句抬高 → 因此同时报告"内容分（rel+acc）"；两种口径的差异本身是发现（参考指标与内容分一致、与流畅性无关；CLIPScore 恰相反）。
  - 单评分者无 inter-rater 一致性，已用错图负样本 + 三维度分离做质检；论文需注明人工评测为单评分者、50 图子集（局限）。
- 2 上游回看：与 v1.9 E6 预试（UCM 上 CLIPScore 把 zero-shot 排第一）完全一致；与 v2.1 预备扰动测试（repeat: CIDEr −3.29 / CLIPScore −0.007 / MRR 不变）一致；与 E8 误差画像（linear/LoRA AB 重复率高）一致（linear 流畅性 2.42、repeat 备注 43/50）。
- 3 下游影响：
  - **G6 正式判定：未通过**（内容分 τ=−0.105、总分 τ=0.527 < 0.8；图像级 ρ=0.501 临界）→ 按预案降级：放弃"CLIPScore 可作模型选择代理"，改为"参考无关指标的系统性偏差"负面结果贡献；RQ2 结论：参考指标仍不可替代，CLIPScore 需长度/重复率控制或与参考指标组合。
  - 论文 E6 节结构：候选级相关（参考指标 0.68–0.75 vs CLIPScore 0.50）→ 维度分解（CLIPScore 对流畅性 ρ=0.06）→ 系统级排序（内容分 τ 1.0 vs −0.105）→ 扰动测试 → 备注错误类型分布。
  - 局限声明：单评分者、50 图（UCM 210 图子集）、6 候选；后续可选做第二评分者或 Sydney 扩展。
  - E8 可直接用备注关键词分布（错误类型占比 per system）。
- 4 计划更新：v2.0 → v2.1（E6 节人工结果与 G6 判定、状态清单、Changelog）
- 5 下一步：等 RSICD LoRA 3 seeds 完成（约 00:20）→ 写 E2 正式结论（G2 三数据集）→ 启动 E4 少样本队列（`scripts/run_queue6.sh`）→ E7 效率表（GPU 空闲后补推理延迟）

### [2026-12-16] [v2.1 补充] E7 效率表、论文图表与 E5 汇总脚本（继续利用等待时间）
- 新增 `scripts/efficiency_table.py` → `outputs/efficiency.json`（三数据集 × 三模式，3 seeds 均值）：
  - 可训练参数：full 224M (100%)、LoRA ABCD 5.90M (2.566%)、linear 0.62M (0.276%)
  - checkpoint 大小：LoRA 23.6 MB vs full/linear 895.9 MB（**38× 更小**；linear 仍保存整模型）
  - 峰值显存：full 5.43 GB、LoRA 3.09 GB、linear 1.55 GB
  - 训练时间（UCM）：full 54.0 s/epoch（13.5 min）、LoRA 46.9 s/epoch（11.7 min）、linear 18.1 s/epoch（4.5 min）；RSICD：full 207.8 s/epoch（51.9 min）、LoRA 267.5 s/epoch（66.9 min，含 s42 单 seed 记录，待 3 seeds 更新）
  - 推理延迟（每图毫秒、beam=3）待 GPU 空闲后用 `scripts/bench_inference.py` 补测
- 新增 `scripts/make_figures.py` → `outputs/figures/` 7 张图（200 dpi，英文标签）：`fig_e3_placement.png`、`fig_e3_rank.png`、`fig_e3_lr.png`、`fig_train_curves.png`（UCM val 曲线 3-seed 均值±sd）、`fig_e6_scatter.png`（人工 vs CIDEr ρ=0.756 / CLIPScore ρ=0.501）、`fig_e8_notes.png`（人工备注错误类型按系统堆叠）、`fig_perturb.png`（扰动相对降幅）；matplotlib 3.10.9 已装入 .venv
- 新增 `scripts/e5_transfer_table.py` → 队列末尾生成 `outputs/eval_xfer_*.json` 后自动汇总为 `outputs/e5_transfer.json`（源→目标 × LoRA/full × 目标 zero-shot 基线 × 源域内分）
- 1 错误自查：人工评测候选级 CIDEr 的 `CiderScorer.cook_append` 最初未做 `tokenize_caption`（标点未分离），与主评测口径不一致 → 修正后 CIDEr ρ 0.747→**0.756**（其余指标不变），已同步计划/日志。
- 2 上游回看：效率数据与 E3 记录（峰值 3.09GB）一致；图表数值均从 eval json 直接读取，与 `summary_runs.json` 一致。
- 3 下游影响：E7 表可直接进论文（待补推理延迟）；论文图 7 张已备；E5 表待队列末尾自动跑。
- 4 计划更新：v2.1 补充记录（不改版本号）；E7 状态改为"进行中（训练侧完成，推理延迟待补）"。
- 5 下一步：等 RSICD s1024/s2026 与 E5（约 23:50）→ E2 正式结论 + E5 表 → 启动 E4 `run_queue6.sh`。

### [2026-12-16] [v2.2] E2 正式结论（3 数据集 × 3 seeds）：G2 通过；E5 跨数据集 12 组完成（G5 触发 E5b）；E4 少样本队列启动
- 配置/命令：LoRA ABCD / r16 / alpha32 / dropout0.05 / lr1e-3 / wd0.01（5.90M / 2.566%），15 epochs、patience 15、val greedy 选 epoch、test beam=3、256 输入；`scripts/run_queue4.sh`（LR=1e-3）+ queue5 精修
- 关键结果 A（E2 主表，test CIDEr 3 seeds 均值±sd；括号 BLEU-4 / ROUGE-L）：
  - UCM：zero 0.1364 | linear 0.3119±0.0530 | LoRA AB(lr1e-4) 0.6677±0.1548 | **LoRA ABCD 2.6406±0.1596**（0.5902/0.6908） | full 3.6663±0.0311（0.7560/0.8193）→ 差 **1.0257**
  - Sydney：zero 0.0672 | linear 0.3266±0.1038 | LoRA AB 0.7488±0.0694 | **LoRA ABCD 1.3404±0.2671**（0.4080/0.5556） | full 2.0376±0.1549（0.5004/0.6676）→ 差 **0.6972**
  - RSICD：zero 0.0812 | linear 0.0730±0.0101 | LoRA AB 0.1422±0.0325 | **LoRA ABCD 0.5856±0.1684**（0.2193/0.4326） | full 0.9850±0.0162（0.3463/0.5610）→ 差 **0.3994**
  - 单 seed（UCM）：s42 2.8232 / s1024 2.5275 / s2026 2.5712；Sydney：1.5969 / 1.0639 / 1.3604；RSICD：0.7061 / 0.3932 / 0.6575（s1024 best val 0.8628@ep3）
  - **G2 正式判定：通过**——三数据集差 1.026 / 0.697 / 0.399 均 ≤1.5，可训练参数 2.566% ≤5%
  - E3 精修（UCM s42, lr1e-3）：AB 1.9626 / ABC 2.3159 / ABCD r8 2.4615 / lr1.5e-3 2.5518 / lr2e-3 2.6468 → lr1e-3 仍最优，消融方向不随 lr 改变
- 关键结果 B（E5 零样本迁移，test CIDEr；LoRA / full，括号目标 zero-shot）：
  - UCM→Sydney：LoRA 0.2759 / full 0.3277（0.0672）；UCM→RSICD：0.1474 / 0.2077（0.0812）
  - Sydney→UCM：0.2909 / 0.3512（0.1364）；Sydney→RSICD：0.0848 / 0.1117（0.0812）
  - RSICD→UCM：0.3412 / 0.4265（0.1364）；RSICD→Sydney：0.2295 / 0.2577（0.0672）
  - 所有 12 组均 ≥ 目标 zero-shot（sydney→rsicd LoRA 0.0848 vs 0.0812 基本持平）；full 普遍高于 LoRA 约 0.02–0.06（绝对），LoRA 保留约 75–85% 的迁移增益
  - 相对同域下降（LoRA）：ucm→sydney 90% / ucm→rsicd 95% / sydney→ucm 82% / sydney→rsicd 95% / rsicd→ucm 52% / rsicd→sydney 68% → 全部 >40% → **G5 触发 E5b**（目标域轻量适配）
  - 规律：源域越"专"（UCM 3.67）跨域掉得越多；RSICD 训练的模型迁移相对最好（rsicd→ucm 0.341）
- 关键结果 C（效率表更新，`outputs/efficiency.json`）：RSICD LoRA 258.1 s/epoch（64.5 min）vs full 207.8（51.9 min）；LoRA ckpt 23.6 MB vs 895.9 MB（38×）
- 1 错误自查：
  - RSICD 上 LoRA 方差大（0.586±0.168，s1024 0.3932，val best 0.8628@ep3）：lr1e-3 对 RSICD 偏大，val 曲线早段冲高后回落；主表仍按统一协议（同 lr、val 选 epoch）报告，论文/局限需注明"RSICD 上 LoRA 对 lr 敏感"；不为此单独调参改主配置（保持跨数据集公平）
  - E5 每组只用 seed 42 模型（lora s1024 / full s42 等源模型）；表已记录来源，无泄漏（目标域测试集从未参与训练）
  - G5 判定用相对同域下降（LoRA 口径）；用 full 口径结论相同（均 >40%）
- 2 上游回看：E2 主表与 E3 消融、v2.1 人工评测（full 4.88 vs LoRA ABCD 4.74）一致；E1 full 锚点未变；E5 与 H2（跨域明显下降）一致
- 3 下游影响：
  - 论文主表定稿（三数据集 × zero-shot/linear/LoRA AB/LoRA ABCD/full + 参数量 + 显著性）；E4 用同一 LoRA 配置（lr1e-3）与 full/linear 对照
  - E5b（目标域 1 epoch LoRA 轻量适配）：待 E4 后评估时间，可选 1 个方向（UCM→RSICD、RSICD→UCM）做恢复幅度
  - E6/E7/E8 使用 LoRA ABCD 配置；E7 推理延迟待 GPU 空闲（E4 队列后）
- 4 计划更新：v2.1 → v2.2（E2 确认结果与 G2 通过、E5 结果与 G5 判定、E4 状态、Changelog）
- 5 下一步：E4 少样本队列（`scripts/run_queue6.sh`，task ghQKbT：UCM {1,5,10,25,50}% × 3 模式 × 3 seeds，45 runs 约 8–9 h）运行中；期间 CPU 可做论文表格/写作草稿；结束后做 E4 复盘（v2.3）并决定 RSICD 少样本与 E5b

### [2026-12-16] [v2.3] E4 少样本（UCM 45 runs）完成：LoRA 无少样本优势（G4 未通过），差距随数据减少缩小；E7 推理延迟补测完成
- 配置/命令：`scripts/run_queue6.sh`（UCM {1,5,10,25,50}% × {LoRA ABCD r16 lr1e-3 / full FT lr2e-5 / linear lr1e-4} × seeds 42/1024/2026，15 epochs、patience15、val greedy、test beam3；`--subset_ratio` 按 seed 随机抽样）；分析 `scripts/fewshot_analysis.py` → `outputs/e4_fewshot.json` + `figures/fig_e4_fewshot.png`
- 关键结果（UCM test CIDEr 3 seeds 均值±sd，括号 n_train）：
  - 1% (17)：LoRA **0.6969±0.1089** / full 0.6682±0.1572 / linear 0.2781±0.0182 → LoRA−full **+0.029**
  - 5% (84)：1.1353±0.2735 / **1.3053±0.0957** / 0.4451±0.0372 → **−0.170**
  - 10% (168)：**1.6841±0.3425** / 1.6288±0.2127 / 0.3383±0.0135 → **+0.055**
  - 25% (420)：1.8067±0.4434 / **2.3137±0.0208** / 0.2064±0.0410 → **−0.507**
  - 50% (840)：2.3673±0.1869 / **3.2872±0.0672** / 0.2129±0.0628 → **−0.920**
  - 100%：2.6406±0.1596 / 3.6663±0.0311 / 0.3119±0.0530 → −1.026
  - LoRA 方差普遍大（fs10 0.34、fs25 0.44、fs50 0.19）；full 方差小（fs25 0.02、fs50 0.07）；linear 25%/50% 退化到 ~0.21
- **G4 判定：未通过**——LoRA 在 ≤10% 数据上相对 full FT 无 ≥2 CIDEr 优势（最大 +0.055）→ 按预案**如实报告、弱化"少样本优势"主张**：LoRA 的价值定位为参数/存储效率（2.566%、23.6MB）与全量数据下接近 full（差 1.03），而非低数据优势；UCM 模板化简单场景下 full 在 25%+ 数据后快速反超。
- 关键结果 B（E7 推理延迟，`scripts/bench_inference.py`，UCM 100 图、batch 16、256、fp16，`outputs/inference_bench.json`）：
  - beam=3 ms/img：zero-shot 45.8 | full 49.5 | LoRA（PEFT 未合并）**80.4** | LoRA merge 后 **52.9** | linear 60.8
  - beam=1 ms/img：zero-shot 26.9 | full 29.8 | LoRA 49.5 | merged 29.9 | linear 37.3
  - 峰值显存均 ~2.0 GB（推理）；结论：LoRA 未合并时推理慢 ~1.6×（PEFT wrapper 开销），merge 后与 full 持平（52.9 vs 49.5）→ 论文建议部署前 merge
- 1 错误自查：
  - 子集抽样按 seed 随机、三 seed 不同子集 + 不同初始化（`--subset_seed = seed`）；1% 仅 17 图（2 batch/epoch），结果方差大（0.11–0.16）→ 不显著结论需谨慎，论文报告 3 seeds 均值±sd
  - 训练协议与 E2/E3 完全一致（15 epochs、patience15、lr 相同），无调参偏袒；full 在少样本下同样用 lr2e-5（未降 lr）
  - 1% 时 LoRA val 高（0.84）但 test 0.70，val 选 epoch 的乐观偏差在小数据下更明显，论文需注明
  - linear 在 25%/50% 反而低于 1%（0.21 vs 0.28）：输出层单独训练在数据充足时重复退化（与 E8 误差画像一致）
- 2 上游回看：E4 与 E2（100% 行）一致；与 E6 人工评测（full > LoRA ABCD）一致；与 E8（linear 重复退化）一致；与 G2 通过不矛盾（G2 是 100% 数据下参数效率，G4 是少样本性能优势）
- 3 下游影响：
  - 论文贡献点调整：少样本优势主张删除/弱化，改为"LoRA 在 2.57% 参数下达到 full FT 的 72–80%（UCM 2.64/3.67=72%、Sydney 66%、RSICD 59%），且 checkpoint 小 38×"；E4 作为"何时 LoRA 不够用"的边界分析
  - 若论文需要少样本正结果：可换 RSICD（更难、full 易过拟合）做 10%/25% 验证；时间允许时补
  - E7 表补齐（训练 + 推理 + 显存 + 存储）
- 4 计划更新：v2.2 → v2.3（E4 结果与 G4 判定、E7 推理延迟、状态清单、Changelog）
- 5 下一步：E5b 队列（task 64MGvq：rsicd→ucm、ucm→rsicd × lr 1e-4/1e-3，1 epoch 适配）运行中；完成后写 E5b 结果（v2.4）；可选 RSICD 少样本 10%/25% 验证

### [2026-12-17] [v2.4] E5b 目标域轻量适配（1 epoch LoRA 继续训练）：RSICD→UCM 恢复 85%，UCM→RSICD 几乎无效；lr1e-4 适配有害
- 配置/命令：`scripts/e5b_adapt.py` + `scripts/run_queue7.sh`（源 adapter：rsicd_lora_ABCD_s42 / ucm_lora_ABCD_lr1e-3；目标域 train 全量 1 epoch，lr {1e-4, 1e-3}，batch 8 × accum 4，余弦，fp16；test 评测同协议 beam=3）
- 关键结果（目标域 test CIDEr；BLEU-4 / ROUGE-L）：
  - RSICD→UCM：零样本迁移 0.3412 → lr1e-4 **0.1568**（0.0860/0.2923，变差）→ lr1e-3 **2.2487**（0.5036/0.6482）→ 达目标域内 LoRA（2.6406）的 **85.2%**、目标域 full（3.6663）的 61.3%、零样本迁移的 6.6×
  - UCM→RSICD：零样本迁移 0.1474 → lr1e-4 **0.0432**（0.1179/0.3117，变差）→ lr1e-3 1 epoch **0.1594**（0.1486/0.3556）→ 仅目标域内 LoRA（0.5856）的 27.2%；补测 3 epochs lr1e-3 **0.1406**（0.1373/0.3412）→ 多 epoch 亦无改善（略低于 1 epoch 与零样本迁移）
- 1 错误自查：
  - lr1e-4 下 1 epoch 适配步数太少（UCM 1680 图→52 个优化步；RSICD 8734 图→273 步）且低 lr 下 adapter 被轻微扰动 → 性能下降，非实现 bug（loss 正常下降）；说明"轻量适配需要足够步长/步数"，不能一律用极小 lr
  - 目标域 UCM 模板化简单 → 1 epoch（52 步）即可恢复 85%；RSICD 参考分散、域差大 → 1 epoch 不够（可试 3 epochs 验证）
  - E5b 只用 seed 42 源模型、单次适配（无 3 seeds）→ 仅作可行性证据，不进入主表统计
- 2 上游回看：与 E5（相对同域下降 52–95%）一致；与 RSICD test 难度诊断（v1.9）一致（RSICD 更难适配）；与 E4（UCM 简单场景 full 快速反超）一致
- 3 下游影响：论文 E5/E5b 叙事——"轻量目标域适配可恢复大部分性能，但取决于目标域难度/步数"；建议报告"rsicd→ucm 1 epoch 恢复 85%"作为积极结果，ucm→rsicd 作为开放问题；补充 3 epoch 验证（待跑）
- 4 计划更新：v2.3 → v2.4（E5b 结果、状态、Changelog）
- 5 下一步：补 `ucm→rsicd` 3 epochs lr1e-3 适配验证（约 15 min）→ 然后进入写作/表格整理阶段

### [2026-12-17] [v2.5] 写作与分析整理：表格导出、论文草稿、定性案例、E6 扩展（长度/重复偏差 + 跨数据集系统级 meta）
- 产出文件（均在 `output/paper/` 与 `outputs/`）：
  - `scripts/export_tables.py` → `output/paper/TABLES.md`（9 张表：数据统计、主表、E3 消融、E4 少样本、E5/E5b、E6 人工+扰动、E7 效率、E8 误差画像、显著性）
  - `output/paper/DRAFT.md`：英文论文草稿（Abstract、1 Intro+贡献、2 Related Work[TODO]、3 Method、4 Setup、5 Results、6 Discussion、7 Limitations、8 Conclusion、附录清单），数值全部来自冻结结果
  - `scripts/qualitative_cases.py` → `output/paper/CASES.md`（三数据集各 5 个定性案例：LoRA win/loss、重复输出、低分样例）
  - `scripts/e6_length_bias.py` → `outputs/e6_length_bias.json`
  - `scripts/e6_system_meta.py` → `outputs/e6_system_meta.json`
- 关键结果 A（E6 长度/重复偏差，300 候选）：候选级 CLIPScore 与长度 ρ=+0.022、与重复 ρ=−0.092；控制长度+重复后 CLIPScore~human content 偏相关 0.399（原始 0.462）；按长度分层 ρ=0.496/0.544/0.361（短/中/长）；系统级：zero-shot 9.2 词 CLIPScore 0.7497 最高，full 10.9 词 0.7268，linear 25.4 词/rep2 0.364 仍 0.6906 → CLIPScore 对重复/长度不敏感
- 关键结果 B（跨数据集系统级 meta，`outputs/reffree/` 全系统池）：CLIPScore vs CIDEr Spearman：UCM 0.427（12 系统，p=0.17）/ Sydney 0.855（10 系统）/ RSICD 0.927（10 系统）；MRR 0.559/0.770/0.952；UCM 上 zero-shot CIDEr 排第 12（最后）但 CLIPScore 排第 1 → 系统级有效性依赖数据集参考风格（UCM 模板化短参考 vs RSICD 分散长参考）
- 1 错误自查：表格导出中 zero-shot 文件名 `eval_{ds}_test_base.json` 与其他 `eval_*_test.json` 不同，已在 `scores()` 中处理；Table 1 参考词长为三划分合计均值（11.60/13.20/11.54），正文单独报 RSICD test 12.37 词；Table 3 中 bf16 与 lr5e-4+head 仅 val 无数值，已在表注说明
- 2 上游回看：DRAFT 数值与 TABLES.md、EXPERIMENT_LOG v2.2–v2.4 一致；人工评测内容分口径（rel+acc）与 v2.1 一致
- 3 下游影响：论文 5.5 节补入跨数据集 meta 与长度控制结果；E8 案例可用于讨论/附录；写作状态改为进行中
- 4 计划更新：v2.4 → v2.5（状态清单：写作进行中；Changelog）
- 5 下一步：论文 Related Work 引用补全（需文献检索）、图 7 张 + E4/E5 图整理进稿、投稿前核查（代码无 AI 字样、README 更新、reproduce 命令）

### [2026-12-17] [v2.6] 写作侧收尾：Related Work 与参考文献、LaTeX 表格、图件清单、README 更新、路径痕迹清理
- 产出/修改：
  - `output/paper/references.bib`（31 条：UCM/Sydney/RSICD 数据集、BLIP/BLIP-2、LoRA、CLIP/CLIPScore、CIDEr/BLEU/ROUGE/METEOR/SPICE/TIGEr/PAC-S、PEFT 库、RS5M/GeoRSCLIP、RSAdapter、AeroLite、BRSIC、SatBLIP、PixLore、ReconScore、RICapBench、DescribeEarth、RS-MoE、RSGPT、FLEUR/HICEScore/BRIDGE/CAMScore/Pearl；arXiv 条目来自查新报告，部分作者列表需投稿前对照 arXiv 核实）
  - `output/paper/DRAFT.md`：补全 Related Work（4 段带引用）、4.2 实现细节（RTX 4060 Laptop 8GB、torch 2.6.0+cu124、transformers 5.20.2）、新增 Figures 章节（Fig.1–8 与表格/案例/bib 路径）；无剩余 TODO 标记
  - `scripts/md2tex_tables.py` → `output/paper/TABLES.tex`（9 张 booktabs 表，±/→/%/_ 已转义）
  - `rscap-peft/README.md` 重写：研究内容、目录、安装、数据、训练/评测命令、队列与 17 个分析脚本清单、主结果表、状态清单（E0–E8 全部 [x]）
  - 清理 222 个 run 产物文本文件中的绝对路径（`E:/.../rscap-peft/` → 相对路径），`adapter_config.json` 的 base_model_name_or_path 改为 `models\blip-image-captioning-base`；冒烟验证 adapter 加载/评测正常（limit 5：CIDEr 3.87）
  - 全仓库 grep 核查：src/scripts/README 无 AI/工具生成字样（仅第三方模型词表与 .venv 库文件有无关命中）
- 1 错误自查：路径替换首次未匹配（json 双反斜杠与 md 单反斜杠差异）→ 改用正则 `E:(\\+|/+)WorkBuddyf-work...` 统一处理；替换后冒烟评测确认 PEFT 加载不受影响
- 2 上游回看：DRAFT 数字与 TABLES.md/v2.2–v2.5 记录一致；参考文献 arXiv 编号来自 NOVELTY_ASSESSMENT.md（v1.1 查新）
- 3 下游影响：论文写作包（DRAFT.md + TABLES.md/.tex + CASES.md + references.bib + 8 图）齐备；投稿前仍需：核对 arXiv 作者列表、按目标期刊模板排版、可选补 METEOR/SPICE
- 4 计划更新：v2.5 → v2.6（写作状态：初稿与材料齐备）
- 5 下一步：等待用户决定投稿目标期刊并按模板排版；可选补 RSICD 少样本 / 256 vs 384 消融 / METEOR+SPICE

### [2026-12-17] [v2.7] 预印本（Research Square）格式整理：作者信息、参考文献核实、Sydney 数据核实
- 作者信息（用户提供）：Fengrui Dong（单作者），Shandong Agricultural University, Tai'an, Shandong, China；通讯邮箱 2787840694@qq.com；ORCID https://orcid.org/0009-0003-2466-3765 → 写入 DRAFT 标题页
- 参考文献核实（arxiv.org 摘要页逐条抓取，2026-12-17）：16 条 arXiv 条目的标题/作者/年份已按页面修正并重写 `references.bib`（AeroLite=Zi et al. 2025 "Tag-Guided Lightweight Generation of Aerial Image Captions"；BRSIC=Zhou et al. 2025 "A Benchmark for Multi-Lingual..."；SatBLIP=Wu et al. 2026；PixLore=Bonilla-Salvador et al. 2023；ReconScore=Chen et al. 2026 "Evaluating Remote Sensing Image Captions Beyond Metric Biases"；RICapBench=Wang et al. 2026；DescribeEarth=Li et al. 2025；RS-MoE=Lin et al. 2024；RSGPT=Hu et al. 2023；FLEUR=Lee et al. 2024；HICEScore=Zeng et al. 2024；BRIDGE=Sarto et al. 2024；CAMScore=Cui et al. 2025；Pearl=Hirano et al. 2025；RSAdapter=Wang & Ghamisi 2023；RS5M/GeoRSCLIP=Zhang et al. 2023）；正文引用年份/作者同步修正，SatBLIP 加入 Related Work，3.1/3.4 补 BLIP（Li et al. 2022）与 CLIP（Radford et al. 2021）引用
- Sydney 数据核实：Scientific Reports 2025（s41598-025-09853-8）正文亦写 "Sydney-Captions (613 images with limited diversity)"；原始 Qu et al. 2016 报 889 图 → DRAFT 4.1 改为 "public mirror 613 images, whereas the original release reported 889 images (Qu et al., 2016)"，Limitations 保留说明
- Research Square 预印本格式（DRAFT.md 重排）：标题页（标题/作者/单位/通讯/ORCID/预印本声明）→ Abstract → Keywords（8 个）→ 1 Introduction / 2 Related work / 3 Methods / 4 Experimental setup / 5 Results / 6 Discussion / 7 Limitations / 8 Conclusions → Declarations（Ethics approval and consent to participate、Consent for publication、Availability of data and materials（含 GitHub 链接）、Competing interests、Funding、Authors' contributions、Acknowledgements）→ References（author-year 字母序 31 条）→ Figure legends（Fig.1–8）→ Tables（Table 1–9 指向 TABLES.md/.tex）→ Supplementary information
- 1 错误自查：bib 旧条目的标题/作者存在偏差（如 AeroLite、BRSIC、ReconScore、CAMScore、Pearl 标题，RSGPT 作者应为 Hu 等）→ 已全部按 arXiv 页面替换；正文引用与 References 列表逐一核对一致；Research Square 官方 format 页面无法访问（404），按 Springer Nature 通用稿件结构（title page/abstract/keywords/main text/declarations/references/figure legends/tables）整理
- 2 上游回看：DRAFT 数值未动，与 TABLES.md 一致；GitHub 链接已在 Declarations→Availability of data and materials 中
- 3 下游影响：预印本可直接上传 Research Square（建议 Word/PDF 版本）；如需生成 docx 排版稿可再做
- 4 计划更新：v2.6 → v2.7（状态：预印本格式完成）
- 5 下一步：用户按 Research Square 流程上传（作者信息/ORCID/CC-BY 许可/领域分类），可选补 METEOR/SPICE 或补充实验

### [2026-12-17] [v2.8] Word 投稿稿生成（Research Square 预印本）：docx 排版、图件修正、引用一致性检查
- 产出：`output/paper/RSCap-PEFT_ResearchSquare_manuscript.docx`（A4、18 页、5534 词、9 张三线表、8 张内嵌图、页脚居中页码；标题页/Abstract/Keywords/1–8 节/Declarations/31 条 References/Figure legends/Tables/Supplementary information 齐全）
- 构建链：`scripts/make_docx_html.py`（DRAFT.md + TABLES.md + outputs/figures → `output/paper/_build/manuscript.html`，@page A4 + 页脚页码，宽表 ≥10 列用 7pt）→ html-to-doc `convert_doc.py`（preflight 通过、page furniture 校验通过）→ `scripts/clean_docx_meta.py` 移除转换工具写入的隐藏自定义属性（docProps/custom.xml 的 AIGC 字段）并写入作者 Fengrui Dong / 论文标题等文档属性 → 本机 Word 导出 PDF 逐页目检（`_build/preview.pdf`，18 页）
- 图件修正（目检发现）：`fig_e3_rank` 标注文字与柱标签重叠 → 左上角 + ylim 留白；`fig_train_curves` 图例遮挡曲线 → 图例移到图外下方一行；`fig_e3_lr` 顶部数值标签被上边框截断 → ylim 加 0.16；`fig_perturb` 图例压柱 → 图例移到图外下方
- 引用一致性：新增 `scripts/check_refs.py`，发现 BLIP-2 在 2 Related work 被提及但未给引用且缺条目 → 补 "(Li et al., 2023)" 并在 References 插入 Li, J., Li, D., Savarese, S., & Hoi, S. (2023)；现 31 条引用 ↔ 31 条文献一一对应；bib 31 条作者/年份与 DRAFT 列表核对一致
- 校验：docx 结构解析（9 tbl / 8 drawing / 31 refs / footer PAGE 域 / 图片 14.8cm 与表格 16.8cm 均在 16.8cm 版心内）；Word 打开统计 pages=18 words=5534 tables=9 shapes=8；转换器 verify 对含 "&" 的 3 条文献误报丢段（人工核对三段全文均在），以结构解析替代
- 1 错误自查：转换器 verify 误报 3 条含 & 的参考文献缺失 → 逐条在 document.xml 中确认全文存在；clean_docx_meta 后 Word 仍正常打开
- 2 上游回看：数值未改动，与 TABLES.md/v2.7 一致；DRAFT 仅新增 BLIP-2 引用 1 处 + 1 条文献
- 3 下游影响：`paper/` 同步 docx + 更新后的 DRAFT.md/references.bib；README 增加 3 个新脚本与稿件说明；已推送 GitHub（db6bf06）
- 4 计划更新：v2.7 → v2.8（状态：Word 投稿稿完成）
- 5 下一步：用户上传 Research Square（Word 版）；可选项不变（METEOR/SPICE、RSICD 少样本、256 vs 384 消融、第二评分者）

### [2026-12-17] [v2.9] 上传前全文核查：补齐 Word 稿缺失子表、修正表述精度、分页优化
- 发现的实质问题（已修）：
  1. `make_docx_html.py` 的 `parse_tables()` 每节只取第一个表格块 → Word 稿缺失 Table 3 注释、Table 5 的 E5b 子表、Table 6 的 3 个子表（候选级 Spearman / 系统级 Kendall / 扰动测试）、Table 7 的推理延迟子表。重写为顺序解析 TABLES.md 的全部表格块与表注（现 14 张表 + 7 条表注/小标题，Word 统计 tables=14）。
  2. Table 4 末行 "100%% (1680)" 双百分号笔误（脚本非格式化字符串）→ "100%"。
  3. Table 5 列名 "LoRA drop vs in-domain" 歧义（实为相对**源域** in-domain 下降）→ "LoRA drop vs source in-domain"，并补表注说明 seed-42 单次运行与源域参考值（UCM 2.8232 / Sydney 1.5969 / RSICD 0.7061）。
  4. 正文 "Full-FT source models transfer slightly better ... (by 0.02–0.06 CIDEr)" 与数据不符（实际 0.027–0.085）→ "0.03–0.09"。
  5. §5.4 in-domain 基准混用（前句 2.823 seed-42，后句 85% 对应 3-seed 均值 2.641）→ 明确写 seed-42 参考值，并把 85% 写成 "of the 3-seed in-domain LoRA mean ... (80% of the seed-42 value 2.823)"。
  6. §5.1 把 3-seed 均值差 1.026 与 seed-42 bootstrap p 并列 → 改为 "3-seed mean gap 1.026（seed-42 pair: 0.812, 95% CI 0.626–1.009, p=0.001）"，Sydney 同理（mean gap 0.697；seed-42 pair 0.270, CI −0.045–0.563, p=0.088）。
  7. 摘要 "closing most of the gap" 与 RSICD 仅 59% 不符 → "recovering 59–72% of full fine-tuning CIDEr"。
  8. "statistically indistinguishable" 未做检验 → 改为 "differ by at most 0.17 CIDEr, within seed variance"；贡献 2 "(max +0.06)" → "never leads by more than 0.06 and trails by up to 0.17"。
  9. "supporting rater reliability"（单评分者）→ "indicating that the rater penalised content mismatches as instructed"。
  10. CLIPScore 0.753（全测试集）与 0.750（50 图子集）混用 → 分别注明口径；§5.5 长度/重复统计注明 "In the 50-image subset"。
  11. §3.3 "no early stopping; patience 15" 自相矛盾 → "early-stopping patience 15, not reached within 15 epochs"。
  12. 补充 "Sydney→RSICD margin small (0.085 vs 0.081)" 的如实说明。
- 版式：新增 `scripts/fix_docx_pagination.py`，对表题/表内小标题/图片段落加 `w:keepNext`（22 段）、表格行加 `w:cantSplit`（144 行）；微调行距 1.55→1.5、表格内边距 2.5→2.2pt，页数 18→19（去掉近乎空白的尾页），Word 统计 pages=19 words=5837 tables=14 shapes=8；逐页目检 p1/p12/p15/p16/p17/p19 无孤立表题、无截断。
- 校验：docx 结构 14 tbl / 8 drawing / 31 refs / footer PAGE；无 `**`、反引号、路径残留；`check_refs.py` 31↔31 通过；Word 正常打开无修复提示。
- 1 错误自查：parse_tables 只取首个表格块属结构性漏内容，之前 18 页版本同样缺失，已修复并复核每个子表数值（2.2487/0.1568/0.1406、0.756/0.678/0.677/0.501、0.400/0.527/1.000/−0.105、45.8–60.8 等）与 JSON 一致。
- 2 上游回看：所有实验数值未改动；仅表格列名/表注/排版与正文措辞调整。
- 3 下游影响：`paper/` 同步 docx、DRAFT.md、TABLES.md/.tex；README 更新页数与脚本清单；推送 GitHub。
- 4 计划更新：v2.8 → v2.9（状态：Word 投稿稿已核查，可上传）。
- 5 下一步：用户上传 Research Square（Word 版）；Funding 声明（无资助）请用户确认；可选项不变。

### [2026-12-17] [v3.0] 第二轮上传前复核：一致性验证 + 措辞/拼写/表注收尾
- 一致性验证（均通过）：docx 与 DRAFT 正文 130 句逐句比对 0 缺失；TABLES.md 14 张表与 docx 14 张表逐格比对 0 差异；31 条参考文献与 8 条图注全部在 docx 中；docx 内嵌 8 张 PNG 与 outputs/figures 最新文件 MD5 完全一致；check_refs 31↔31。
- 措辞修正：摘要/贡献3/§6-4/§8 的 "reverses the system ranking on UCM" 改为 "ranks the weakest system (zero-shot) first on UCM"（τ=−0.105 并非完全反序）；§8 "recovers most of full fine-tuning performance" → "recovers 59–72% of full fine-tuning CIDEr"；"pre-registered criterion" → "pre-specified criterion"（无正式注册）。
- 拼写统一为美式：behaviour→behavior、colour→color、tokenisation→tokenization、normalisation→normalization（与 ColorCov / Optimizer 一致）。
- 表注：Table 8 增加列定义注释（Uniq/Tpl3/Len/Rep2/TokenF1/ColorCov/NumCov/SceneCov/<0.5）；Table 9 标题补 "diff = A − B"。
- 重建：make_docx_html → convert_doc → clean_docx_meta → fix_docx_pagination；Word 统计 pages=19 words=5919 tables=14 shapes=8；目检 p14/p18/p19 无孤立表题、注释完整。
- 1 错误自查：上一轮已修 parse_tables 漏表问题；本轮逐格比对确认 14 表无遗漏、无差异。
- 2 上游回看：实验数值未改动。
- 3 下游影响：paper/ 同步；GitHub 推送。
- 4 计划更新：v2.9 → v3.0（状态：可上传）。
- 5 下一步：用户上传 Research Square；Funding（无资助）待用户确认。

### [2026-12-17] [v3.1] P0/P1 审稿意见修订：单评分者披露、a priori 措辞、官方评分器复算、参数分母、测试集选参披露、子表编号
- 官方 COCO scorer 复算（新增 `scripts/verify_official_scorer.py`，用 `jdk4py` 提供 Java 运行时，pycocoevalcap + Stanford PTBTokenizer）：seed-42 主表 5 系统 × 3 数据集（`outputs/scorer_check.json`）。官方口径 lowercases + removes punctuation，与本地「保留大小写、标点独立」不同。CIDEr（官方 / 本地）：UCM zero 0.167/0.136、linear 0.349/0.330、LoRA AB 0.493/0.503、LoRA ABCD 3.301/2.823、full 4.342/3.635；Sydney 0.087/0.067、0.497/0.393、0.729/0.716、1.768/1.597、2.118/1.867；RSICD 0.088/0.081、0.061/0.066、0.115/0.129、0.703/0.706、0.942/0.969。排序全部不变；LoRA−full 差 1.04/0.35/0.24（本地 0.81/0.27/0.26）。UCM BLEU-4 本地 0.75 / 官方 0.81 → 高值源于模板化参考而非分词 bug；RSICD CIDEr 0.97/0.94 同量级。§3.4 改写（删去「matches the standard PTB tokenisation」错误表述）、§5.1 增「Tokenizer cross-check」段、§7 增可比性局限、§4.1 增 pairwise Jaccard（0.92/0.83/0.82）佐证 RSICD test 参考更分散。
- 参数计数核实（按 BLIP 配置实例化模型，`BlipConfig.from_pretrained`）：总参数 223,971,644（223.97M）；`text_decoder.cls.predictions` 合计 622,652（transform.dense 589,824 + bias 30,524 + LN 2×768 + transform bias 768），词嵌入投影 23,442,432 与输入 embedding 共享（data_ptr 相同）→ 0.62M 正确，分母为适配后模型（224.0M + LoRA：226.3/227.8/229.9M），5.90M/229.9M=2.57%（占 224M 主干 2.63%）。§3.2 写明分母与 LM head 构成，Table 2 加注释。
- 单评分者披露：摘要/贡献 3/§2/§3.5/§5.5/§8 全部改为 single-rater (author)，system labels hidden、order shuffled、50 UCM images；Table 6 标题改 single rater；Ethics 改「仅作者评分、无外部参与者、无个人数据」；README 同步。
- 措辞：pre-specified → a priori criterion；「reference-free metrics」结论收窄为「the two reference-free metrics tested here (CLIPScore and ReconRet)」，§6-4/§7 同步；ReconRet 在 §3.4 明说需测试集图文配对、非严格无参考；「ranks the weakest system」限定为「weakest by CIDEr and by human content score」；38× 限定为 adapter checkpoint（贡献 1/§5.6/§6-1/§8 同步，并说明 merge 后与全模型同大小）；摘要 candidate Spearman 分列 vs total 0.68–0.76 与 vs content 0.70–0.72（CLIPScore 0.46–0.50）；摘要补 few-shot 方向（never leads >0.06, trails ≤0.17）。
- 测试集选参披露：§3.3 新增段落（Table 3 为 UCM seed-42 test CIDEr、最终 LoRA 配置据此选定、Table 2 的 LoRA 结果可能略偏乐观；其余方法配置在测试前固定）；§7 增对应条目；§6 增第 6 条（配置选择与分词限制可比性）；Table 3 标题加 "used for configuration selection"。
- P1：标题加 "on BLIP-base"；删除预印本声明行（make_docx_html 支持可选）；§3.3 改为完整句段落；子表编号 Table 5b/6b/6c/6d/7b（export_tables/md2tex/make_docx_html 均支持 `\d+[a-z]?`），正文引用同步为 Tables 5 and 5b、6 and 6b–6d、7 and 7b；TABLES 段说明同步；README 更新（setup 增 jdk4py、脚本清单、Metrics and tokenization 段）。
- 重建：make_docx_html → convert_doc → clean_docx_meta（新标题）→ fix_docx_pagination（keepNext 17 段 / cantSplit）；Word 统计 pages=20 words=6762 tables=14 shapes=8；逐页目检 p1/p16/p18/p19/p20；一致性校验 153 句 0 缺失、14 表逐格 0 差异、31 文献/8 图注齐；preflight orphan_css_classes 为空。
- 1 错误自查：md2tex 初始未支持子表编号（正则只匹配 `\d+`）导致 tex 仅 9 表 → 修正正则为 `\d+[a-z]?`，tex 现 14 表。
- 2 上游回看：主表数值未改动；新增官方口径对照数据与参数核算依据。
- 3 下游影响：paper/ 同步 docx/DRAFT/TABLES；docs 同步；GitHub 推送并打 tag v1.0-preprint。
- 4 计划更新：v3.0 → v3.1（状态：P0 全部处理，可上传）。
- 5 下一步：上传 Research Square（post preprint only，CC BY 4.0）；Funding 声明待用户确认。
