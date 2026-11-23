# 进一步研究方向规划(Research Roadmap)

**基线**:课程报告 v1(已快照于 `report_archive/v1_20260927/`,OCRBench 766/807 @30% 省,粒度二象性 + OCR 密度定律)。
**文献调研完成于 2026-09-27**,来源见文末链接。

---

## 1. 领域地图与我们的位置

2025-2026 的视觉 token 剪枝已从"提出选择器"进入"理解失效机理"阶段:

| 工作 | 核心主张 | 与我们的关系 |
|---|---|---|
| **When Token Pruning is Worse than Random**(CVPR 2026) | 深层 attention 不可靠("vanishing token information"),剪枝可劣于随机 | **方法学最近邻**:同样用随机对照;但他们的解释变量是**网络深度**,我们是**任务 OCR 密度 × 决策粒度**。必须引用并差异化:我们把"何时劣于随机"从层间现象提升为任务/预算/粒度的三变量定律 |
| **LearnPruner**(arXiv 2604.23950) | attention 是有缺陷的重要性准则 | 佐证我们 r=0.13 正交性发现;他们没做同预算随机对照 |
| **VisionSelector**(arXiv 2510.16598) | 可微 Top-K 端到端学习剪枝 | P2 的竞争基线;他们的监督是任务损失,无 oracle 蒸馏 |
| **AIM**(ICCV 2025,54+ 引用) | training-free 宽预算范围自适应推理 | 必备基线(宽预算曲线对比) |
| **AdaptInfer / IVTP / DyToS / SelfBudgeter** | question-aware / 预算感知选择 | 我们的 P1 预算头属于此家族,但唯一带同预算随机对照 + 双粒度诊断 |
| **Q-Zoom**(2026.04)/ **VisionThink**(NeurIPS) | query-aware 自适应感知 / RL 分辨率切换 | 样本级决策的两大对手;Q-Zoom 明确批评"暴力分辨率缩放"——与我们样本级信号有效性的发现互补 |
| **Token Recovery**(AAAI 2025)+ **Cross-Modal Residual Guidance**(2608.10489) | 剪枝后恢复被丢 token,缓解不可逆性 | **直接攻击我们的不可逆性论点** → 同时给出我们最自然的下一步(见 R1) |

**缺口(我们能填)**:
1. 没有人给出**跨粒度统一定律**:现有工作要么只做 token 级(CVPR'26)、要么只做样本/分辨率级(VisionThink/Q-Zoom),我们的"粒度二象性 + OCR 密度梯度"是唯一横跨两者的实证框架;
2. 没有人在**严格同预算 + 随机对照**下比较"学习样本级 vs 学习 token 级"的边际收益;
3. 恢复机制(AAAI'25)与预算分配(我们)尚未结合——我们的框架对它有一个**可证伪预测**(见 R1)。

---

## 2. 三个研究方向(按 学术价值/成本 排序)

### R1 剪枝-恢复混合系统:不可逆性的可控实验(首选)

**科学问题**:我们的不可逆性假说说"token 级失效因为信息不可恢复"。若给剪枝系统加恢复机制
(被丢 token 经轻量投影在需要时回注,AAAI'25 式),**失效边界应当收缩**——具体预测:
恢复机制对 50% 档的增益 ≫ 70% 档(紧预算下被丢信息更多),且 OCR 密集基准增益最大。

- **为什么是首选**:这是本文框架的**可证伪外推**,无论结果正负都可发表——预测成立→不可逆性
  因果链闭合;不成立→恢复机制有别的瓶颈,同样是新知识。
- **实验设计**:budget ∈ {50%,70%} × {纯剪枝, 剪枝+恢复} × 3 基准;恢复头为 2 层 MLP,
  监督 = 恢复前后答案正确性差(复用我们的挖掘管线)。对照:B2 随机 + 固定档。
- **算力**:~15 GPU·h(挖掘 5h + 训练 2h + 评测 8h)。A800 一周内可完成。
- **风险**:恢复机制实现复杂度中等;若增益被 contextual 合并(VisionZip 已有)抵消,
  需消融两者交互。

### R2 端到端可学习分配器 v2:修复 50% 塌缩(方法主线)

**科学问题**:P2 的 logprob 蒸馏在紧预算失效。改用 **answer-correctness 监督 +
可微 Top-K**(VisionSelector 式 straight-through),并把挖掘目标从"每块独立消融"
升级为**贪心反向选择序**(真正 oracle,成本 ~30 GPU·h,块级优化到 ~5)。

- **假设**:50% 档塌缩主因是 (a) logprob≠正确性;(b) 标签分布单一(全来自
  no_require_high 子集,报告局限已披露)。v2 修正两者。
- **实验**:50%/70% × 3 基准,vs VisionSelector(复现)、attention、随机、v1。
- **算力**:~40 GPU·h。
- **里程碑判据**:50% 档 > 665(VZ50)即方法学成立;≥ 700 则与 70% 档形成
  "学习型全预算曲线",直接对标 AIM。

### R3 跨粒度预算分配的统一实证研究(视野最大,风险最高)

**科学问题**:把"粒度二象性 + OCR 密度定律"做成**可量化的定律**:定义任务的
信息局部性指标(information locality,如 OCR 密度代理 / 需高分辨率样本占比),
验证它能否预测任何分配系统(样本级/token 级/分辨率级)的边际收益曲线。

- **做法**:Smart-Val 的 use_tool 比例、OCRBench 十类、ChartQA 两个 split、
  MME 十四类——每类算"局部性指标"与"恢复比例"的回归;扩到 7B 验证规模不变性。
- **交付**:一张"任务画像 → 最优分配粒度"的决策图,给实践者选型依据。
- **算力**:主要是复用已有数据 + 7B 补充实验 ~25 GPU·h。
- **风险**:指标可能退化为"OCR 密度"的同义词(需构造反例任务,如低密度但高局部性的
  counting/grounding 任务——MME count 子集现成)。

---

## 3. 时间线与目标会议(检索于 2026-09-27,日期需官网复核)

| 会议 | 截稿(预计) | 适配方向 | 可行性 |
|---|---|---|---|
| CVPR 2027 workshop | ~2027 年 1-3 月 | v1 报告直接扩写 | 高 |
| ICCV 2027 | **~2027 年 3 月**(约 5.5 个月) | R1+R2(主投) | **推荐主线** |
| ICML 2027 | ~2027 年 1 月底 | R1+R3(偏分析) | 紧,仅当 R1 十二周内出 |
| CVPR 2028 | ~2027 年 11 月 | R1+R2+R3 完整体 | 保底 |

**建议节奏**:10 月完成 R1(可证伪实验,决定叙事走向)→ 11-12 月 R2 →
1 月冻结结果、补 7B → 2 月成稿 → 3 月投 ICCV 2027。课程报告 12/15 提交不受影响。

## 4. 与课程报告的关系

课程报告(v1)已完整可交。R1 的结果无论正负都应回写进课程报告的
extension/附录(手册鼓励"propose a meaningful extension",而我们将拥有它的实证);
正式投稿版本则以 R1+R2 为核心,课程报告的粒度二象性降为 motivation 章节。

## 5. 检索来源

- When Token Pruning is Worse than Random (CVPR 2026): cvpr.thecvf.com/virtual/2026/poster/36277
- LearnPruner: arxiv.org/html/2604.23950v1;openreview.net/forum?id=Dxb6gBJHby
- VisionSelector: arxiv.org/html/2510.16598v2
- AIM (ICCV 2025): github.com/LaVi-Lab/AIM
- Q-Zoom (2026.04): arxiv.org(query-aware adaptive perception)
- Token Recovery (AAAI 2025): ojs.aaai.org/index.php/AAAI/article/view/32229
- Cross-Modal Residual Guidance: alphaxiv.org/abs/2608.10489
- VScan (2026.01)、STS (2606.03569)、TOPS (2606.27161)、SCOPE (NeurIPS 2025)、
  AdaptInfer、IVTP (ECCV 2024)、DyToS、SelfBudgeter
- 综述:ACL 2026 "Reducing Token Redundancy in LVLMs";github.com/ZLKong/Awesome-Collection-Token-Reduction
