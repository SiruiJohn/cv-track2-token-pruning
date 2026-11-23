# 计算机视觉期末项目方案

**选题**：Adaptive Visual Token Pruning for Vision-Language Models（Track 2）
**起点工作**：VisionZip (CVPR 2025)，Qwen2.5-VL-3B
**硬件**：单张 RTX 4090 (24GB)
**提交截止**：2026-12-15
**文档建立**：2026-09-18

---

## 1. 项目定位

### 1.1 领域现状

| 工作 | 粒度 | 决策方式 | 是否用文本 | 训练成本 | 信息可否恢复 |
|---|---|---|---|---|---|
| VisionZip (CVPR'25) | token 级 | 固定比例，无决策 | 否（作者自称 text-agnostic） | 无 | 否 |
| FastV / SparseVLM | token 级 | 固定比例/阈值 | 部分 | 无 | 否 |
| VisionThink (NeurIPS'25) | **整图分辨率级** | RL 学习，二值 | 是（经模型推理） | **32 张 GPU** | 是（第二轮看原图） |

VisionThink 已经占用了"固定比例不如逐样本自适应"这一动机，并且在相近 token 预算下同时超过了 VisionZip 与 FastV/SparseVLM。因此本项目**不与之在平均分上竞争**，而是开一个新维度。

### 1.2 贡献声明（报告的核心论点）

> 现有 token 剪枝方法在**预算的空间分配**上是均匀的。本文提出一种**训练免费的、question-aware 的空间非均匀预算分配**方法：在**总 token 数完全不变**的前提下，把预算向与问题语义相关的区域倾斜。由于总量不变，任何性能变化都可归因于"分配"而非"投入更多 token"。

这一框架有三个天然优势：

1. **绕过 VisionThink 的竞争**——它做分辨率级、二值、整图决策；本项目做 token/区域级、连续分配。
2. **训练免费**——不需要 RL、不需要奖励模型、不需要 32 张卡。
3. **实验上可严格归因**——固定总预算使得与"随机重分配"这一控制组可直接对比，排除了"自适应方法只是花了更多 token"这一常见质疑。

### 1.3 与已有工作的明确差异（必须写入报告）

- 相对 **VisionZip**：预算不再全局固定。VisionZip 的 `dominant_num`/`contextual_num` 是两行常量，且 contextual 锚点按**等间距**采样（`qwen2_5vl_visionzip.py:1929`），即空间上刻意为均匀——这正是要被挑战的假设。
- 相对 **VisionThink**：决策粒度是 token/区域而非整图分辨率；无需训练；单张 4090 即可生效。VisionThink 论文自身把"灵活分辨率""引入裁剪等工具"列为未来工作，本工作落在其公开留白处。
- 相对 **text-aware 类方法**（SparseVLM 等）：核心区别是**固定总预算**，因此可以干净地回答"问题感知到底带来了什么"。

---

## 2. 研究问题

**RQ1（诊断）** VisionZip 的固定、text-agnostic 预算在哪里失败？失败是否在空间上集中、是否与问题类型相关？

**RQ2（方法）** 在总预算不变的前提下，question-aware 的空间非均匀分配能否改善精度/效率权衡？

**RQ3（分析）** 收益如何随问题类型（OCR/计数/空间推理 vs 全局属性）、预算档位、模型规模变化？能否缩小 VisionThink 指出的 OCR 差距？

RQ1 为 RQ2 提供动机；RQ3 是报告深度的主要来源，也是手册评分重点。

---

## 3. 方法设计

### 3.1 代码落点

全部改动集中在 `VisionZip/code/Qwen2_5_VL/qwen2_5vl_visionzip.py` 的 **1914–1968 行**（`Qwen2_5_VLForConditionalGeneration.forward` 内的 `if select_pixel:` 块）。

选择此处的原因：第 1946 行 `img_mask = (input_ids == self.config.image_token_id)[0]` 表明 **`input_ids` 在此作用域内可得**，即做 question-aware 改造不需要跨模块传递文本信息。这是选择 Qwen2.5-VL 实现而非 LLaVA 实现的核心理由。

### 3.2 信号构造

1. **视觉重要性**（沿用 VisionZip）：视觉塔最后一个 block 的 `attn_logits`，经 `attn_mean` 聚合，得到每 token 重要性 `s_attn ∈ R^T`。
2. **问题相关性**（新增）：从 `input_ids` 中截取问题文本 token，经 `embed_tokens` 后池化得到 `q_text ∈ R^d`；对每个视觉 token 的隐藏状态算余弦相似度，得到 `s_rel ∈ R^T`。
   - 简化起点：`q_text` 用问题 token 嵌入的均值池化。
   - 备选：取最后一个问题 token 的嵌入；或在少量样本上验证后再决定。
3. **融合**：`s = normalize(s_attn) · normalize(s_rel)^α`（乘积形式优先，因两项都非负且量纲不同；α 做消融）。或 `s = α·norm(s_attn) + (1-α)·norm(s_rel)`。

### 3.3 分配策略（分两级实施）

**方法 A（最小改动，用于验证信号有效性）**
把 `torch.topk(attn_logits, dominant_num)`（第 1918 行）替换为按融合分数 `s` 取 top-B。总预算 B 与 baseline 完全相同。这一步只回答"问题相关性信号是否有用"。

**方法 B（主要贡献，空间分配）**
1. 把 LLM 侧视觉 token 网格（1024px 输入约 37×37）划分为粗粒度块（4×4 或 8×8）。
2. 计算每块的**相关性质量**（块内 `s_rel` 之和）。
3. 按质量比例分配预算，带下限防止整块被饿死：`B_i ∝ (mass_i)^γ`，`Σ B_i = B`。
4. 块内按融合分数 `s` 保留 top-`B_i`，其余走 VisionZip 既有的 contextual 合并路径。
5. **额外杠杆**：把第 1928–1930 行的等间距锚点采样 `torch.arange(0, N, step)` 改为相关性加权采样。这是与 dominant 选择相互独立的第二个旋钮。

### 3.4 必须保持不变的量

- 总保留 token 数（`dominant_num + contextual_num`）逐样本与 baseline 严格相同。
- 视觉塔前向与 `attn_logits` 计算逻辑不动（保证注意力开销可比）。
- 不引入任何训练。

---

## 4. 实验方案

### 4.1 评测框架

使用 **lmms-eval**（VisionZip 与 VisionThink 均基于此），保证结果可比。Qwen2.5-VL 路径需将 `from transformers import Qwen2_5_VLForConditionalGeneration` 换为 VisionZip 的实现。

### 4.2 基准选择（磁盘体积已实测，见下表）

**核心批（必须完成，合计约 1.5GB）**
| 基准 | 样本数 | 磁盘 | 覆盖的能力 | 依据 |
|---|---|---|---|---|
| OCRBench | 1,000（实测） | 0.14 GB | 强 OCR | VisionThink 报告此处掉点最重（81.5→70.5 @50%） |
| ChartQA | ~2,500 | 0.15 GB | 强 OCR / 图表推理 | 同上，第二强 OCR 信号 |
| MMVet | ~200 | 0.13 GB | 通用开放式 | 极便宜，VisionThink 报告此处有提升 |
| MME | 2,374 | 1.73 GB | 弱 OCR / 计数 / 位置 | VisionThink 报告此处几乎无损 |

**扩展批（合计约 3.5GB）**：POPE (1.02GB)、MMBench (1.05GB)、RealWorldQA (1.36GB)。

**明确排除**：**GQA 体积 60.19GB、testdev 共 12,578 条**，在 batch_size=1 下单纯生成就要数十小时，性价比最差。选题文档虽然建议 GQA，但 MME 的 count/position 子集与 MMBench 已能覆盖同类的空间与属性推理能力。若确需 GQA，只取 testdev 的 2,000 条子集。

DocVQA (24.20GB) 与 TextVQA (16.20GB) 同理排除；若需 OCR 类扩展，优先 ChartQA。

### 4.2b 已核实的关键资产：VisionThink-Smart-Val（0.55GB）

VisionThink 发布的 `Senqiao/VisionThink-Smart-Val` 带有 **`use_tool` 布尔真值标签**，字段为：

```
images, doc_id, problem, solution, original_answer, data_source,
info: { id, tgt_height, tgt_width, use_tool }
```

`use_tool` 表示该样本是否**确实需要高分辨率**才能答对，由 VisionThink 用 8 次 rollout 的双分辨率正确率统计得出（论文 §3.5）。这对本项目是一个意外的高价值资产，用途有三：

1. **在花 GPU 时间跑基准之前，先用它验证问题相关性信号**。只需一次前向取得相关性分数，不需要生成，即可计算信号对 `use_tool` 的预测能力（AUC / 准确率）。这是对 RQ2 前提最廉价的检验。
2. **与 VisionThink 的 RL 策略直接对比**：在同一集合上跑 `VisionThink-Efficient`，记录其工具调用决策，比较"训练免费的判据"与"RL 学出的策略"的一致率。一致率高即为一个有分量的结论。
3. **`data_source` 字段直接给出每个样本来自哪个基准**，可免费获得按问题类型的细分分析，服务于 RQ3。

**这使方案的实验性价比显著提升**：信号验证阶段几乎不耗 GPU，只有确认信号有效后才投入全量基准评测。

### 4.2c 资产清单（体积均为实测）

| 资产 | 体积 | 用途 |
|---|---|---|
| Qwen2.5-VL-3B-Instruct | 7.51 GB (bf16) | 主实验模型 |
| Qwen2.5-VL-7B-Instruct | 16.58 GB (bf16) | 跨规模对照（可选） |
| VisionThink-Efficient | 16.58 GB | RL 参照上界（可选运行） |
| VisionThink-Smart-Val | 0.55 GB | **带标签的诊断集** |
| VisionThink-General-Val | 0.36 GB | 备用验证集 |
| 核心批四个基准 | 1.5 GB | |
| 扩展批三个基准 | 3.5 GB | |
| **合计（主实验路线）** | **约 9.6 GB** | 不含可选模型 |

注意：`VisionThink-Smart-Train` (20.74GB) 与 `General-Train` (91.09GB) 是 RL 训练数据，本项目**训练免费，不需要下载**。

### 4.3 对照与 baseline

| 编号 | 对象 | 作用 |
|---|---|---|
| B0 | Vanilla Qwen2.5-VL-3B（100% token） | 上界 |
| B1 | VisionZip 固定比例（70%/50%/30% 保留） | 主 baseline，需复现官方数字做 sanity check |
| B2 | **随机重分配（总预算相同）** | **最重要控制组**：隔离"分配"与"预算" |
| B3 | 视觉重要性正向 + 问题相关性反向（打乱） | 排除"任意扰动都有效"的可能 |
| B4 | 等间距锚点 vs 相关性加权锚点 | 单独评估 §3.3-5 这一杠杆 |
| B5 | FastV / SparseVLM | 引用已发表数字，不自行复现 |
| B6 | VisionThink-Efficient（已发布模型） | RL 参照上界，引用/可选运行 |
| B7 | Oracle 分配（小样本，基于消融得出的"必需 token"） | 显示方法上限，说明还有多少空间 |

**B2 是本研究方法学上的关键。** 若 B2 与本文方法结果接近，说明收益来自预算重分配本身而非 question-awareness，必须如实报告。

### 4.4 指标

- 精度：各基准官方指标（lmms-eval 默认）
- 效率：保留 token 数、峰值显存、prefill 延迟、端到端延迟
- 派生指标：**精度保留率**（本文 / vanilla），便于与 VisionThink 的 Fig.1 风格直接对比

### 4.5 消融

- 融合权重 α / γ
- 块粒度：4×4、8×8、per-token
- 预算档位：10%、30%、50%、70%
- 问题编码方式（均值池化 vs 末位 token）
- 锚点采样方式（等间距 vs 加权）
- **按问题类型细分**（本报告最重要的分析，直接对应 RQ3）

### 4.6 公平性说明（必须写入报告）

1. VisionZip 类方法需手工计算全量注意力（`qwen2_5vl_visionzip.py:221`），与 FlashAttention2 / vLLM 不兼容。因此**与 VisionThink 的延迟、显存数字不可直接比较**，token 数应作为首要效率指标，延迟作为次要指标并注明前提。VisionThink 论文自身也承认其对比是"尽量对齐 token 消耗"而非严格同条件。
2. VisionThink 是 7B，本项目是 3B，跨规模比较需明确标注。
3. 裁判统一使用 lmms-eval 的确定性指标，不使用 GPT-4o，保证可复现。

---

## 5. 时间表（共 13 周，Sep 18 → Dec 15）

| 周 | 日期 | 任务 | 里程碑 |
|---|---|---|---|
| W1 | 9/18–9/24 | 组队；环境搭建；下载模型与数据集；跑通 vanilla baseline | |
| W2 | 9/25–10/1 | 复现 VisionZip 各档位；搭建统一评测 harness；测单样本耗时 | **9/30 组队截止（iSpace）** |
| W3 | 10/2–10/8 | RQ1 诊断：构建"必需 token"代理指标；小样本消融 | |
| W4 | 10/9–10/15 | RQ1 收尾：失败的空间集中性分析；报告骨架 | **10/15 RQ1 交付 + Go/No-Go ①** |
| W5 | 10/16–10/22 | 方法 A 实现与首轮结果；确认文本信号有效性 | |
| W6 | 10/23–10/29 | 方法 A 对照实验（含 B2 随机控制） | **10/29 Go/No-Go ②** |
| W7 | 10/30–11/5 | 方法 B（块级分配）实现；开始撰写方法章节 | |
| W8 | 11/6–11/12 | 方法 B 调优与消融；锚点杠杆实验 | |
| W9 | 11/13–11/19 | 核心批全量评测（OCRBench / MME / GQA 子集） | |
| W10 | 11/20–11/26 | 扩展批；问题类型细分分析； | **11/26 代码冻结** |
| W11 | 11/27–12/3 | 可视化 demo；撰写实验与分析章节 | |
| W12 | 12/4–12/10 | 报告全文；内部评审；demo 录制 | |
| W13 | 12/11–12/15 | 定稿与提交 | **12/15 提交截止** |

**写作策略**：W4 建骨架，W7 起每完成一块就写入对应章节。不要留到最后两周。

---

## 6. Go/No-Go 决策闸口

### 闸口 ①（10/15，RQ1 之后）
若诊断分析无法显示 VisionZip 的失败是空间集中或问题相关的，则 RQ2 的动机不成立。
→ **转轨**：转为纯分析型项目，框架改为"Text-agnostic token 剪枝的失效边界：一项实证研究"，对照 VisionThink 的发现给出解释。手册明确不要求性能提升，扎实的分析同样得到好评价。

### 闸口 ②（10/29，方法 A 之后）
若方法 A 相对 B2（随机重分配）无优势，说明文本相关性信号无效。
→ **两条路**：(a) 换文本信号（末位 token / 粗粒度问题类型分类）；(b) 转向 RQ3 的深度分析，把"token 级 question-aware 无益、而 VisionThink 的 resolution 级自适应有益"这一**对比性结论**作为主要发现。这一结论本身有解释力：token 剪枝不可逆，分辨率升级可恢复。

---

## 7. 风险登记

| 风险 | 影响 | 应对 |
|---|---|---|
| HuggingFace / GitHub 直连被阻断 | 无法下载模型与数据集 | **已定位**：系统代理 `127.0.0.1:7897`，需显式导出 `https_proxy`/`http_proxy`（见 §12） |
| ~~VisionThink 发布模型不可得~~ | ~~无法做直接对照~~ | **风险已解除**：两个模型与四个数据集均已核实可下载 |
| batch_size=1 导致评测吞吐过低 | 实验跑不完 | W2 立即测单样本耗时并倒推；核心批只留 3 个基准；GQA 抽子集 |
| VisionZip baseline 无法复现 | 主 baseline 失效 | 官方 README 给出 Qwen2.5-VL 各档位数字可对照；预留环境调试时间 |
| 结果全为负面 | 报告无贡献 | 闸口①②的转轨方案；负面但有解释力的结论仍符合手册标准 |
| 显存爆掉 | 实验中断 | `max_pixels` 压到 1024×1024（最紧可到 1280×1280）；见 §9 |
| C 盘可用空间不足（当前 92GB） | 数据集放不下 | **风险大幅降低**：核心+扩展批仅约 5GB，加 3B 模型共约 13GB；即便加 7B 与 VisionThink 模型也不到 50GB。原 GQA(60GB) 已排除 |
| 裁判/API 依赖 | 网络与配额不稳定 | 不使用 GPT-4o，统一用 lmms-eval 确定性指标 |

---

## 8. 交付物

1. **报告**（必需）：NeurIPS 2026 格式，正文 ≥4 页（不含参考文献）
   - 结构：引言 → 相关工作（含 VisionZip / VisionThink 差异化）→ 诊断分析 → 方法 → 实验 → 分析 → 局限
2. **代码仓库**：可复现，包含一键评测脚本与配置
3. **可视化 demo**（强烈建议）：在图像上叠加"保留/合并"的 token 网格并按相关性着色，直观展示空间分配。VisionZip 仓库自带 gradio demo 可作起点。
4. **演示视频**（建议）：3–5 分钟，讲清诊断发现与方法
5. **附录**：完整消融表、失败案例画廊

---

## 9. 环境参数（4090 24GB 基线配置）

以下配置已从 Hugging Face 的 `config.json` **实测核实**（2026-09-18）：

### 9.1 Qwen2.5-VL-3B-Instruct 架构（实测）

| 部分 | 参数 | 值 |
|---|---|---|
| text_config | num_hidden_layers | 36 |
| | hidden_size | 2048 |
| | num_attention_heads | 16 |
| | num_key_value_heads | 2（GQA） |
| | intermediate_size | 11008 |
| | vocab_size | 151936 |
| | tie_word_embeddings | true |
| | max_position_embeddings | 128000 |
| **vision_config** | **depth** | **32** |
| | **hidden_size** | **1280** |
| | **num_heads** | **16** |
| | patch_size | 14 |
| | spatial_merge_size | 2 |
| | window_size | 112 |
| | **fullatt_block_indexes** | **[7, 15, 23, 31]** |
| | out_hidden_size | 2048 |
| torch_dtype | | bfloat16 |

关键含义：**`fullatt_block_indexes` 包含 31，即最后一个 block 是全注意力层**。VisionZip 恰在最后一个 block 取 `attn_logits`，因此它计算的确实是一个完整的 T×T 矩阵——实现自洽，同时也解释了显存开销的来源。

token id 与代码常量一致性也已核实：`image_token_id=151655`（对应代码 `image_pad_token = 151655`）、`eos_token_id=151645`（对应代码中的 151645）。

参数量与体积（实测）：

| 模型 | 参数量 | bf16 权重 |
|---|---|---|
| Qwen2.5-VL-3B-Instruct | 3,754,622,976 (3.75B) | **7.51 GB** |
| Qwen2.5-VL-7B-Instruct | 8,292,166,656 (8.29B) | **16.58 GB** |

### 9.2 运行配置

| 项 | 值 | 说明 |
|---|---|---|
| 模型 | Qwen2.5-VL-3B-Instruct | 权重 7.51 GB |
| `max_pixels` | 1024×1024 | **必须下调**。默认 2048×2048 会让注意力矩阵达 ~15GB(bf16) |
| `min_pixels` | 512×512 | |
| batch size | 1 | VisionZip Qwen2.5-VL 实现硬约束（NaViT 变长 token） |
| 精度 | bf16 | 与 `config.json` 默认一致 |
| 峰值显存估算 | ~13–15 GB | 权重 7.51 + 激活 + 注意力矩阵 |
| 系统内存 | ≥32GB | |

**注意力开销公式**（自行核算用）：`bytes = num_heads × T² × dtype_size`，其中 `T = (H/14) × (W/14)`（ViT 侧 patch 数），`num_heads = 16`。

参考量级（bf16，仅注意力矩阵本身，`= 32 × T²` 字节）：

| 输入 | T | 矩阵大小 |
|---|---|---|
| 512×512 | 1,369 | 0.06 GB |
| 1024×1024 | 5,476 | 0.96 GB |
| 1280×1280 | 8,464 | 2.29 GB |
| 2048×1024 | 10,714 | 3.67 GB |
| 1536×1536 | 12,100 | 4.69 GB |
| 2048×2048 | 21,609 | **14.94 GB** |

（对照：LLM 侧视觉 token 数 = T / 4，因 `spatial_merge_size = 2`。1024×1024 输入约 1,369 个视觉 token 进入 LLM。）

---

## 10. 分工建议（3 人）

- **A：基础设施与 baseline**。环境、模型/数据下载、lmms-eval harness、VisionZip 复现、耗时基准。
- **B：诊断与分析**。RQ1 的"必需 token"代理指标、空间集中性分析、问题类型标注与细分、可视化。
- **C：方法实现**。融合信号、块级分配、锚点采样改造、消融实验、控制组 B2/B3。

若独自完成，按 W1→W2→W3→W5 的顺序串行执行，核心批基准可再压缩一个。

---

## 11. W1–W2 立即可执行清单

**环境与合规**
1. **9/30 前完成 iSpace 组队**（本选题是手册列出的 Track 2 题目，无需发邮件注册自选题）。
2. 安装 Python 环境（本机目前只有 Windows Store 占位符，`python` 不可用）。建议 Miniconda。
3. 配置代理：`export https_proxy=http://127.0.0.1:7897` 与 `http_proxy`（否则 HF/GitHub 均不可达）。
4. 安装依赖：`torch` + `transformers` + `lmms-eval` + VisionZip（`pip install -e .`）。
5. 确认 4090 归属（自购 / 实验室 / 云租，云租 4090 约 2–3 元/小时）。

**数据与模型**
6. 下载 Qwen2.5-VL-3B-Instruct（7.51GB）。
7. 下载核心批四个基准：OCRBench、ChartQA、MMVet、MME（合计仅 1.5GB）。
8. 下载 **VisionThink-Smart-Val（0.55GB）**——带 `use_tool` 标签的诊断集。
9. 可选：下载 VisionThink-Efficient（16.58GB）用于 RQ3 对照。**训练数据不要下载**（总计 111GB，本项目训练免费）。

**验证与基线**
10. 跑通 vanilla Qwen2.5-VL-3B 在 OCRBench 上的评测，确认接近公开值（1,000 条）。
11. 接入 VisionZip（改 import），在 70% / 50% 两档上复现，与官方 README 表格对照。
12. **测出单样本耗时**（决定实验规模的唯一剩余变量），据此倒推核心批总 GPU 时间。
13. 用一张 2048×2048 的图做显存探针，确认 `max_pixels` 阈值。
14. **尽早做信号可行性预检**：在 Smart-Val 上跑一次前向，取得问题相关性分数，算它对 `use_tool` 的预测能力（AUC/准确率）。这一步不需要生成、几乎不耗 GPU，却能在大规模实验前判断 RQ2 的前提是否成立——是最高性价比的前置验证。

---

## 12. 核实状态（2026-09-18 更新）

### 已核实（通过 Hugging Face API / config.json 实测）

- [x] `vision_config` 实际配置：depth 32 / hidden 1280 / 16 heads / patch 14 / merge 2 / fullatt [7,15,23,31]
- [x] Qwen2.5-VL-3B 参数量 3.75B，bf16 体积 7.51 GB
- [x] Qwen2.5-VL-7B 参数量 8.29B，bf16 体积 16.58 GB
- [x] **VisionThink-Efficient 与 VisionThink-General 均可下载**（各 8.29B，基于 Qwen2.5-VL-7B，最后更新 2025-07-23）
- [x] VisionThink 四个数据集均可下载，含 **Smart-Val 的 `use_tool` 真值标签**
- [x] 各基准磁盘体积：OCRBench 0.14GB / ChartQA 0.15GB / MMVet 0.13GB / POPE 1.02GB / MMBench 1.05GB / RealWorldQA 1.36GB / MME 1.73GB / TextVQA 16.20GB / DocVQA 24.20GB / **GQA 60.19GB**
- [x] OCRBench 样本数 = 1,000
- [x] VisionThink-Smart-Train = 18,761 条
- [x] `image_token_id=151655`、`eos_token_id=151645` 与代码常量一致

### 仍需实测

- [ ] VisionThink-Smart-Val 的确切样本数（HF 服务端无法解析该 arrow 格式，只有 0.55GB，下载后即可确认）
- [ ] 单样本实测耗时（**这是决定实验规模的唯一剩余变量，优先在 W1 完成**）
- [ ] MME / ChartQA / MMVet 的精确样本数（公开值分别为 2,374 / 2,500 / ~200，未逐一实测）

### 网络环境（已实测）

本机系统代理为 `127.0.0.1:7897`（Clash 类），但**未写入环境变量**。在 Git Bash 中使用时需显式导出：

```bash
export https_proxy=http://127.0.0.1:7897
export http_proxy=http://127.0.0.1:7897
```

未设置时 `huggingface.co` / `github.com` 直连均失败（OCRBench 等数据集与模型必须走代理）。Python 环境尚未安装（仅有 Windows Store 占位符，`python` 不可用），需在 W1 先装 Anaconda 或 Miniconda。
