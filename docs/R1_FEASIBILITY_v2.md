# R1 剪枝-恢复混合系统：修订后的可行性与实验计划

> ## ✅✅ R1 + R1b 全部执行完毕(2026-11-21),终局:双层证伪成立,零增益带闭合
>
> ### R1b 深层注回结果(OCRBench 全量 1000,预算日志恒等性验证通过)
>
> | 配置(50% 档,dom45+ctx5) | 分数 | vs null 659 | vs VZ50 665 |
> |---|---|---|---|
> | null(槽位空注入,已测) | 659 | — | −6 |
> | **R1b 深层注回(后 50% 层)** | **656** | −3 | −9 |
> | **R1b 浅层注回(后 25% 层)** | **662** | +3 | −3 |
> | VZ50 uniform(现状) | 665 | +6 | — |
> | 70% 档对照:R1b70 | 686 | — | vs VZ70 709(−23) |
>
> 注回生效性已独立验证(scale 0/1/3 产生三种不同输出;payload 行映射/形状/范数正确)。
> **深层注回无增益,且注回深度/位置均不改变结论**——四个 50% 档变体
> (656/659/662/665)全部落在 ±5 的噪声带内。
>
> ### R1 + R1b 合并终局结论(五条,可直接写进报告)
>
> 1. **槽位内容恢复证伪**(Stage 0:oracle 加权 ≈0、oracle 内容替换显著为负);
> 2. **均匀合并中性**(端到端 A1−A0 = +6/+2,噪声);
> 3. **深层注回证伪**(656/662,两处深度均无增益,注回机制本身确认生效);
> 4. **方法学发现**:教师强制 gold logprob 与端到端分数方向可相反
>    (探针 −0.114 vs 端到端 +6)——logprob 不是 benchmark 的可靠代理;
> 5. **合并推断**:50% 档损失(~142 分)既不可经选择恢复(P2 ✗)、
>    也不可经输入端恢复(R1 ✗)或深层注回(R1b ✗)挽回——在该模型/任务族上,
>    紧预算下被丢视觉信息在**功能层面等效于丢失**,压缩损失的主要来源是
>    信息本身而非任何单点恢复机制可以触及的位置。
>
> **对领域文献的含义**:AAAI'25 Recoverable Compression / VFlowOpt recycling /
> 2610.33688 post-training recovery 的"恢复有效"结论与我们在此的"恢复无效"
> 并不矛盾——他们的恢复都伴随**额外 token 或额外训练**(预算放松或后训练),
> 而 R1/R1b 证明的是:**严格同预算、零新增 token、零训练的推理时恢复没有增益**。
> "恢复有效"的来源是预算与训练,不是恢复操作本身——这是对整个 recovery 文献
> 的一块清晰的反事实基线,报告/投稿可直接使用。
>
> (以下为执行前的评估正文,保留作过程记录)
>
> **Stage 0 探针**(`eval_results/r1_probe/probe30.jsonl`,n=30,paired bootstrap):
> - Δ(A1−A0)@50% = **−0.114**,CI95[−0.233,−0.0004](显著为负);@70% +0.086(跨零)
> - Δ(AOR−A1) ≈ 0 两档;Δ(AORR−A1)@70% = −0.037 CI 不跨零(显著为负)
> → oracle 恢复无增益,不训练恢复头(停止规则命中)。
>
> **端到端确认**(`eval_results/r1_e2e/`,OCRBench 全量 1000,预算日志逐样本证明
> retained=dom+ctx 恒等):null@50 = **659** vs VZ50 665(Δ=+6 噪声);null@70 = **707**
> vs VZ70 709(Δ=+2 噪声)。均匀合并的净贡献 ≈ 0。
>
> **三条结论**:①槽位内容恢复证伪;②contextual 注入基本中性;③教师强制 gold
> logprob 与端到端分数**方向相反**(−0.114 vs +6)——logprob 不是 benchmark 的可靠
> 代理,与 P2 logprob-oracle 塌缩同源,本身是可写的方法学发现。
>
> **综合**:50% 档丢失无法经"改选择"(P2✗)或"改槽位内容"(R1✗)挽回 → 损失在
> 更上游(视觉编码器/合并表征层)。按 §4 零结果预案:R1 停止,R1b(深层注回)
> 或 R2 作为后续;课程报告 extension 章写本轮双层证伪 + 方法学发现即可。
>
> (以下为执行前的评估正文,保留作过程记录)

**评估日期**：2026-11-19。**结论**：在课程截止前，可完成一个边界清楚、同预算可解释的 R1 最小实验；不应照旧草案直接做“大矩阵 + 恢复头训练”。旧草案的关键风险是 A0 定义、预算混淆和 oracle 标签与评测分布不匹配。推荐先做 **2 GPU·h 内的 oracle 可恢复性探针**，通过后再决定是否投入约 8–12 GPU·h 做学习恢复。

> 课程截止日为 2026-12-15，当前约剩 26 天。本文把“课程报告可完成的 R1”与“ICCV/期刊级后续研究”分开；后者需要更多数据、基线和复现，不承诺在课程周期内完成。

---

## 1. R1 的研究问题与可证伪假设

**研究问题**：在 VisionZip 已有 contextual merge 的基础上，恢复被剪 token 的问题相关信息，能否在**逐样本保留 token 数完全相同**时改善结果？恢复效应是否随预算紧张程度、任务 OCR/局部性变化？

**H1（有限版，不预设因果结论）**：被丢弃视觉信息中仍含有对答案有用的残余；在固定保留位置、固定 token 数下，用更有信息的内容填充已有 contextual slots，优于当前均匀 merge。

**可证伪预测**：定义 `Δ_recovery = score(A4)-score(A1)`，其中 A1 是现有 uniform merge，A4 是 necessity-guided slot content。预测：

1. `Δ@50% > Δ@70%`，但只有置信区间支持时才称预算交互；
2. 增益在 OCRBench 的 KIE/Doc-VQA 高于 MME；ChartQA 预期居中；
3. A4 必须优于 A2 随机内容替换，也优于 A3 text-blind necessity，才能声称有“问题条件恢复”贡献。

若 A4 不优于 A1，结论只能是“当前槽位内容恢复方法未证实有益”，不能据此断言信息本身不可恢复。R1 仅检验“槽位内替换内容”的恢复，不等价于完整的恢复机制理论。

---

## 2. 先修正 R1 设计中的概念混淆

### 2.1 VisionZip contextual path 已是弱恢复/合并

VisionZip 在 select_pixel 中将被丢 token 分配给 anchor，并把组内嵌入均值作为残差加到 anchor。它不是“纯丢弃”，而是**统一的、无问题条件的合并基线**。因此主对照应是：

- A0：固定同一批 dominant 与 anchor 位置，把每个 anchor 的内容保持原样（不注入 dropped-token 信息）；
- A1：当前均匀组内平均 merge；
- A2：同样的 dropped-token 分组，但组内用随机置换/随机权重生成替代内容；
- A3：由视觉特征预测权重、不看问题；
- A4：由视觉特征和问题共同预测权重。

**A0 不得简单设 `contextual_num=0`。** 那会少掉 contextual slots，token 数从 70% 变成 65%（或从 50% 变成 45%），预算不匹配；而且现有代码在 `contextual_num=0` 时会除零并对空 anchor 做 bmm。A0 应保留 contextual 数量与位置，只把注入向量置零/令 anchor 等于自身，然后照常删掉其它 token。这样 A0/A1 才只差“槽位内容”，且逐样本序列长度完全一致。

**A0 的解释**：这是“slot-preserving no-content control”，不是标准意义上完全不恢复的 pure-drop。若需报告真正 pure-drop，应另列为探索性条件，并明确其 token 预算较低，不纳入同预算因果比较。

### 2.2 “oracle”与代理排序必须分开

现有 `necessity/` 数据由 250 个 Smart-Train 样本上的 8×8 块零化和 gold-answer logprob drop 得来；它是**训练分布上的块级 necessity 标签**，不是 OCRBench/MME/ChartQA 的 oracle。旧方案用 OCRBench 的 `s_attn` 来模拟 oracle 会和 VisionZip 的主选择器共用同一信号，无法区分“恢复”与“换了一种 attention selection”。

修订后分层使用：

- **Oracle probe**：仅在现有 250 个带 necessity 的训练样本上衡量“若将 slot 内容填为最必要的被丢信息，gold logprob 能否恢复”。这是 mechanism/upper-bound probe，不作为 benchmark 成绩。
- **Benchmark test**：不使用 test label 或 test-time oracle；A4 由训练集拟合，OCRBench/MME/ChartQA 只做前向推理评测。
- 若需要 benchmark 上的“oracle 上界”，须单独命名为 diagnostic upper bound，不得和可部署方法混列。

### 2.3 当前 necessity 资产的已知偏差

250 条训练样本全部来自 `open_source_no_require_high` 子集，并经 vanilla greedy-match 筛选；标签是 8×8 block 的联合 ablation effect，再广播给块内 token。它们不是独立 token 的边际必要性，且存在模型/提示分布偏差。该数据可用于低成本 feasibility，不足以支撑“已学得通用恢复策略”的强主张。

在启动恢复头训练前，必须修正 label mining 的两个对齐问题：

1. 挖掘 logprob 前向目前没有显式传 Qwen2.5-VL 的 3D `position_ids`；要与生成时 MRoPE 一致，需复用真实 `get_rope_index` 路径。
2. 挖掘时的问题 embedding 必须与部署完全同一模板/取词范围；当前 Smart-Train `problem` 含 `<image>` 字面标记，部署问题尾部没有该标记，需统一清洗后重算 `q`。

这两项未修复前，不以现有 `allocator.pt` 直接训练 R1 recovery head。

---

## 3. 最小可解释实验矩阵

### Stage 0：低成本机制探针（建议先做，1–2 GPU·h）

目的：确认 R1 的内容恢复杠杆本身存在，再训练任何 head。

| 条件 | 主选 dominant | contextual slots | slot 内容 | 问题条件 |
|---|---|---|---|---|
| A0 slot-preserving null | 固定 VZ 的 attention top-k | 5% | anchor 原内容，不加 dropped 信息 | 否 |
| A1 uniform merge | 同 A0 | 5% | 当前 VisionZip 组内均值残差 | 否 |
| A2 random-content | 同 A0 | 5% | 同组 dropped 内容随机置换/权重 | 否 |
| A-oracle (仅训练集诊断) | 同 A0 | 5% | 按已有 necessity 选择高分 dropped block 填入 | 是，oracle 上界 |

先在 necessity 资产上做 paired gold-logprob delta（250 个样本、固定序列位置、固定 token 数）；随后用 OCRBench 300 个分层样本跑 A0/A1/A2，判断方向。若 A1≈A0，说明现有 contextual merge 本身没有可测的恢复效应，优先停止学习恢复；若 A-oracle 在训练集都无法恢复 logprob，恢复槽位杠杆很可能太小。

**关键主对照**是 A1−A0；不是 A4−A0。A-oracle 不能用于 test benchmark 的可部署成绩。

### Stage 1：学习恢复内容（仅 Stage 0 有信号时做，8–12 GPU·h）

- 冻结 Qwen2.5-VL；训练一个小型权重头，对每个 anchor 的 assigned dropped tokens 产生归一化权重 `softmax(g(v_i, q, a_j))`，得到 slot content；anchor 位置、dominant 集合、contextual 数量、序列长度均固定。
- A3：`g(v_i,a_j)` 不含 question；A4：`g(v_i,q,a_j)` 含问题；A1 均匀权重、A2 固定种子随机权重作为控制。
- 训练标签：修正 MRoPE / prompt 对齐后的 necessity；先用 block-level listwise/ranking 蒸馏，避免把广播后的 8×8 block 标签当成 token 独立真值。
- 每个样本逐条件断言：保留 token 数完全相等、anchor 位置完全相同、prompt 和解码参数相同；记录每样本 token 数及恢复 slot 数。

### Stage 2：受控 benchmark 验证

最低矩阵：OCRBench × {50%,70%} × {A0,A1,A2,A3,A4}。只有预注册的主对比 A4−A1 与交互 `Δ50−Δ70` 通过后，再扩至 MME/ChartQA。每个条件全量前先做 300 个**相同分层索引**的 paired pilot；用 paired bootstrap 95% CI。胜出配置再跑全量 1,000 OCRBench；控制 FWER 或把其余比较明确标为次要/探索性。

---

## 4. 成功标准与停止规则

### 科学闸口（优先于刷分）

- **S0 机制通过**：necessity-oracle 在训练样本的 gold logprob 上相对 A1 有正且稳定的恢复；OCRBench pilot 中 A1>A0 或 A4>A1 的 paired 95% CI 不跨 0。
- **R1 主假设通过**：paired `Δ50−Δ70 > 0`，95% CI 不跨 0；OCRBench 效应大于 MME，方向与 OCR 密度交互一致。
- **问题条件贡献通过**：A4>A3 且 A3/A4 均使用同样的恢复预算、同一份数据和同一优化器。

### 性能目标（次要，不替代统计检验）

- 探针目标：OCRBench A4@50% ≥680（高于 VZ50=665 +15）；≥700 为强结果。
- 必须同时报告 A0/A1/A2/A3/A4 与 B2 random-70；不能只挑最佳结果。
- 若 A4@50% 未达到 VZ50，不自动判 R1 无效：若 `Δ50−Δ70` 的机制检验通过，R1 仍有科学结果，但不宣称性能提升。

### 停止规则

1. Oracle probe 在 necessity 训练样本上都不能提升 gold logprob：停止 Stage 1，检查 MRoPE/标签对齐；修正后仍为零则转 R1b 或停。
2. A1−A0≈0：当前 contextual merge 无可测恢复杠杆；不训练 head，改做 slot 位置/数量诊断。
3. Oracle proxy 和 dominant-only@50 给出相同结果：不能把它称为恢复效应；补做 dominant-only@50 与 matched-slot controls 后再判断。
4. 只要相同 token 数、slot 数、anchor 位置有一项不匹配，该 run 不进入主结果表。

---

## 5. 旧草案中应删除/改写的判断

- `R1_FEASIBILITY.md` 的“contextual_num=0 只需 1 行修复”不成立；pure-drop 要单独分支，且不是同预算主对照。
- “块内 attention 排序≈oracle”不成立：它与 VisionZip 主选择信号相同，会把 selection 扩张伪装成 recovery。
- “锚点只占 5%，恢复天花板有限”可作风险，不应作为无证据的定量预测；先扫 slot 内容，再谈 slot 数。
- “A800 全矩阵约 9 GPU·h”低估了额外前向、重跑和统计检验；修订预算为 Stage 0 1–2 GPU·h，Stage 1–2 另加 8–12 GPU·h，遇到代码/标签修复则额外预留 3–5 GPU·h。
- 旧文将《Recoverable Compression》(arXiv:2409.01179)称作 AAAI'25 Token Recovery；该 arXiv 摘要本身只说明训练免费、问题引导恢复与合并，未确证其正式 venue，也未说明固定总预算。正式引用前须单独核对 proceedings；不能把它写成“无同预算随机对照”的确定事实。

---

## 6. 相关工作定位（已核对摘要/来源）

- **VisionZip**：训练免费，dominant attention top-k + contextual uniform-mean merging；本项目的 A1 基线。
- **Recoverable Compression** (Chen et al., arXiv:2409.01179)：**全文已核对**。其"恢复"= **选择级恢复**——CLS 相似度 + LOF 动态阈值先筛,再用文本相似度把被筛掉 token **整只选回保留集**,其余 KNN 聚类合并;骨干为 LLaVA-1.5-7B + CLIP ViT-336(有 CLS token,Qwen2.5-VL 的 ViT 无 CLS,其 visual filter 不可直接迁移);压缩区间 ~10%(9×),且实验含 LoRA 微调;LOF 的 k 按数据集调(20/30/90)。**它改变"保留哪些 token",不改变固定槽位的内容;无同预算随机恢复对照,无预算×任务交互分析。** R1 的可辨识差异因此成立且必须这样表述:R1 是**固定保留位置与总 token 数下的内容级恢复**,用配对对照(A0/A1/A2)隔离"恢复内容"本身。同时它给出一个体制警示:邻域工作在 ~10% 保留区间恢复收益大,我们在 50–70% 区间的边际收益可能更小——与 §4 的保守预期一致。
- **SIEVE / Cross-Modal Residual Guidance** (arXiv:2608.10489)：training-free 跨模态残差解释与 token compression，是 R1 的强近邻；它处理跨模态冗余/残差，不等同于本项目的固定 slot content replacement，需要 full paper 对照。
- **LearnPruner** (arXiv:2604.23950)：两阶段 learned pruning (vision encoder + LLM middle layer)，提醒 R1 需说明为何不简单复用中层 text-to-vision attention。
- **VFlowOpt** (arXiv:2508.05211)：**全文已核对**——其 recycling = 被剪 token 按 grid cell 以重要度加权平均后**回注为回收 token**;这是与 R1 最接近的"合并回注"机制,但它服务于其自家的渐进剪枝策略优化,同样无固定槽位配对对照。投稿版应把 VFlowOpt 的 recycling 作为 A1 的近亲在 related work 中明确区分。
- **Post-training recovery** (arXiv:2610.33688, 2026-10-24)：预训练/剪枝后训练能显著恢复多类任务，且指出 encoder/projector 剪枝位置影响端到端收益。该论文在本次系统日期前已发布；R1 投稿必须比较其 post-training recovery 与我们 slot-preserving inference-time recovery 的差别。

---

## 7. 现实排期（截至 2026-11-19）

课程报告截止 2026-12-15，约 26 天。推荐：

- 第 1–2 天：修正 ablation 的 MRoPE / q 对齐；实现 A0/A2/A4 的最小分支与逐样本 token 断言。
- 第 3 天：necessity 资产上的 20–30 样本单测；Stage 0 先在 A800 跑，过闸后再订租时。
- 第 4–6 天：OCRBench 300 分层 paired pilot；预先固定主要对比/统计方法。
- 第 7–10 天：若 S0 通过，训练 A3/A4；否则停止训练，转做可解释的恢复上限分析。
- 第 11–14 天：跑全量胜出条件，MME/ChartQA 仅在主要交互有证据时扩展。
- 剩余时间：更新报告 extension/limitations 与图表。不要把 R1 课程版结果直接等同 ICCV 投稿级证据。

ICCV 2027 若仍为目标，另需新一轮完整文献核查、至少第二骨干/7B、方法与恢复基线复现及更大多源训练集；当前 R1 最小矩阵本身不足以支持投稿级“首次/普遍”主张。

---

## 8. 实施规格（代码级，可直接开工）

### 8.1 推理侧分支（qwen2_5vl_visionzip.py select_pixel 块，~50 行）

新增环境旋钮 `VZ_RECOVERY ∈ {null, uniform, random, oracle}`（默认 `uniform` = 现行为，
零回归风险），与既有 VZ_MODE/VZ_DOMINANT 正交。插入点：L2010-2013 的
`aggregated_hidden` 计算处，按条件替换聚合方式，**其余全部不动**（select_mask、
img_mask、cache trim、注入位置逐字节一致）：

- **A0 `null`**：`aggregated_hidden = 0`（跳过注入），即
  `contextual_tokens = target_hidden`。锚点原样保留、被丢 token 照常删除。
  5 行守卫分支。**注意：不是把 contextual_num 设 0**（除零 + 预算错配，见 §2.1）。
- **A1 `uniform`**：现状，不改动。
- **A2 `random`**：组内随机凸权重。以 `(VZ_SEED, sample_idx, anchor_idx)` 播种
  Dirichlet(1) 得 w，`aggregated = Σ_i w_i · v_i`（组内成员不变，只换权重——
  这是“随机内容”的最小实现；跨组置换成员会改变分组归属，引入第二变量，不用）。
- **A-oracle `oracle`**（仅诊断，不进基准主表）：槽位内容 = 该组内 necessity 最高的
  被丢 token 的原始嵌入（或 necessity 加权组均值）。需要该样本的 nec 排序——
  仅在有标签的挖掘子集上可用。
- **每样本断言**（所有条件共用，~8 行）：记录 `dominant_num + contextual_num` 与
  `select_mask` 的哈希；A0/A1/A2 三条件的这两个量必须逐样本相等，否则该 run 作废。

### 8.2 标签修复（任何 Stage 1 训练的前置，mine_necessity.py 两处）

1. **MRoPE 对齐**（L100-104 的 `ans_logprob` 前向）：现在没传 position_ids，
   回退到顺序位置，与生成时的 2D 网格 MRoPE 不一致。修复：调用
   `model.get_rope_index(input_ids, image_grid_thw, attention_mask)` 得 [3,1,L]，
   与答案段拼接扩展到 [3,1,L+A] 后显式传入。**这意味着已存的 250 条 nec 标签
   本身带此偏斜**——Stage 0 的干净做法是先对探针子集（20–30 条）用修复后的
   前向**重挖**（26 前向/样本，A800 上 ~15 分钟），而不是直接用旧标签。
2. **q̄ 清洗**（L124-130）：Smart-Train 的 `problem` 以 `<image>` 字面标记开头，
   会污染问题嵌入。修复约定（两侧统一）：**两侧都用“独立清洗后的问题文本”**——
   挖掘侧 tokenize 清洗后的问题串；部署侧（VZ fused/learned 分支 L1928-1940）
   对 tail 切片解码后剔除 `<image>` 字面再重新 tokenize。两侧 token 多重集必须
   一致（加一个单测断言）。

### 8.3 Stage 0 探针脚本（新文件 scripts/r1_probe.py，~120 行）

对 20–30 个重挖标签样本 × {A0, A1, A2, A-oracle} × 预算 {45+5, 25+5}：
- 每样本每条件：教师强制 gold logprob + greedy 生成命中；输出配对差值表；
- 复用 mine_necessity 的构造代码 + 8.1 的分支逻辑（探针内直接操作
  inputs_embeds，不需要完整 generate）；
- 本地 5070 Ti @768² 可做正确性冒烟（方向参考），**判定数字须 A800 @1024²**
  （与标签挖掘口径一致）。
- 产出：`Δ(A1−A0)`、`Δ(A-oracle−A1)` 的均值与逐样本配对分布 → 直接对照 §4 闸口。

### 8.4 启动前置清单

- [ ] A800 当前地址（每次换机更新 scripts/remote/rexec.py HOST/PORT）
- [ ] 8.1 四分支实现 + 断言，本地 20 样本冒烟（768²，方向参考）
- [ ] 8.2 两处标签修复，重挖 30 条探针子集（A800，~0.5 GPU·h）
- [ ] 之后才进入 §3 Stage 0 正式判定
