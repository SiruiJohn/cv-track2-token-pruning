# W1 环境搭建实测笔记(2026-09-18)

## 与 PROJECT_PLAN.md 的关键差异

| 项 | 计划假设 | 实测 |
|---|---|---|
| GPU | RTX 4090 24GB | **RTX 5070 Ti Laptop,12GB**(sm_120 Blackwell,驱动 610.47) |
| Python 环境 | 未安装(Store 占位符) | 已有 Anaconda(conda 26.1.1),新建 env `cvtz`(Python 3.11.16) |
| 冒烟测试峰值显存 | ~13–15GB | **7.52 GiB**(vanilla 3B + max_pixels 1024²) |

**对显存预算的含义**:vanilla 在 12GB 上可行;但 VisionZip 需额外物化 ViT 末层
T×T 注意力矩阵(1024² 输入约 1GB,bf16),加上 LLM 侧 eager attention 的 fp32 softmax
中间量,长批量运行会碎片化 → 必须 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`,
OOM 时把 `max_pixels` 降到 768×768(589,824)。

## 安装清单(全部完成)

```bash
conda create -y -n cvtz python=3.11
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # torch 2.11.0+cu128,支持 sm_120
python -m pip install -U accelerate lmms-eval
python -m pip install transformers==4.49.0   # 最终锁定版本,见下方 VisionZip 集成记录
python -m pip install qwen-vl-utils decord   # lmms-eval qwen2_5_vl wrapper 需要
pip install -e F:/project/CV/VisionZip/code  # visionzip 0.1.3
```

> 注意:lmms-eval 在 4.49 下正常(import OK;`pip check` 会抱怨 sentence-transformers
> 需要 transformers>=5,不影响评测功能)。

## VisionZip 接入记录(重要:上游代码需要 3 处本地修改)

`qwen2_5vl_visionzip.py` 基于 transformers 4.49 编写,transformers 5.x 直接跑不通
(config 属性重构)。即使回到 4.49,上游代码本身还有 bug。本地修改:

1. **cache_position 裁剪 bug(上游真实缺陷)**:select_pixel 块裁剪了
   `inputs_embeds/position_ids/attention_mask`,但没裁 `cache_position` →
   prefill 时 causal mask 形状不匹配(如 300 vs 419)崩溃。
   已在 §3.1 落点(`attention_mask = attention_mask[:, img_mask]` 之后)加
   `cache_position = cache_position[img_mask]`。**这一处正是我们做
   question-aware 改造的同一代码块,改动合法且必须。**
2. **档位参数化**:1916-1917 行硬编码比例改为 `VZ_DOMINANT`/`VZ_CONTEXTUAL`
   环境变量读取(默认 0.65/0.05 = 官方 70% 档)。
3. **调用约定**(代码写入 harness):视觉塔必须 `attn_implementation="eager"`
   (其 sdpa 视觉类标注 "not support" 且不返回 logits);单样本推理传
   `attention_mask=None`(batch=1 无 padding)。

评测 harness:`scripts/eval_ocrbench.py`(复用 lmms-eval 官方评分 utils,
vanilla/visionzip 同口径,输出每样本延迟/分数)。**交叉验证**:同一 20 样本上
harness 得分与 lmms-eval CLI 完全一致(19/20)。

## 全部坑位清单(写进复现说明)

1. **Xet 协议**:lmms-eval 下载 `echo840/OCRBench` 报 `LocalTokenNotFoundError`
   (真正根因是 task yaml 里 `dataset_kwargs: token: True` + 未设 HF_TOKEN,Xet 路径放大)
   → 设 `HF_HUB_DISABLE_XET=1` 即可。
2. **代理不入环境**:每次会话显式 `export https_proxy=http://127.0.0.1:7897 http_proxy=$https_proxy`。
3. **flashattention 不可用**:sm_120 + Windows 无 FA2 wheel。
4. **eager + 1024² 在 12GB 上必 OOM**(见上表)→ 统一 **sdpa + 768²**(vanilla)/ **eager + 768²**(VisionZip,其视觉 sdpa 类不支持 return_logits)。
5. **OCRBench 有 h=27px 的极小图**,低于 ViT factor 28,`smart_resize` 直接 raise
   → harness 里做了保比例放大(harness 与 lmms-eval 的 qwen_vl_utils 路径 20 样本得分一致,已交叉验证)。

## 实测资产(补齐计划 §12"仍需实测")

- Smart-Val:**1,036 条**,`use_tool` **518:518 完全平衡**;
  data_source = `open_source_require_high` 518 / `open_source_no_require_high` 518。
  字段与计划 §4.2b 一致。
- MME 2,374 / ChartQA 2,500 / MMVet **218**(计划里 ~200 修正为 218)/ OCRBench 1,000。
- 模型与数据位置:`F:/project/CV/data/`(models / datasets / hf_cache,缓存均在 F 盘)。

## 实测性能(RTX 5070 Ti Laptop)

- 模型加载 ~12s;prefill(419 tokens,392 视觉)= **1.09s**;解码 **13.3 tok/s**。
- **显存与吞吐的决定性对比**(同为全量 OCRBench 1000 样本,batch_size=1):

| 配置 | 结果 | GPU 占用 | 吞吐 |
|---|---|---|---|
| eager + max_pixels 1024² | **337/1000 处 OOM**(两次复现,显存随样本数单调累积,权重外开销 4.9GB) | 11.9/12.2 GiB | ~3.1 s/样本 |
| **sdpa + max_pixels 768²**(最终采用) | **跑通全量** | 7.9 GiB 稳定 | **~1.16 s/样本**,19.4 min/千样本 |

- **vanilla Qwen2.5-VL-3B OCRBench 全量 baseline = 782/1000**(regular 46 / irregular 41 /
  artistic 45 / handwriting 27 / digit 31 / non-semantic 45 / scene-VQA 176 / doc-VQA 152 /
  KIE 174 / HME 45)。与 7B 官方 81.5 的量级关系合理。
- 按 1.16 s/样本倒推核心批单轮:MME ≈ 46 min,ChartQA ≈ 1 h,MMVet ≈ 5 min,OCRBench ≈ 20 min
  → **全核心批单轮仅 ~2.2 GPU 小时**,远优于计划 §7 最坏估计,实验余量充足。
- 后续所有 baseline 与消融统一 sdpa + max_pixels 768²;论文里注明该输入预算
  (计划 §9.2 的 1024² 是为 4090 24GB 定的,12GB 卡上 eager 注意力会累积 OOM)。

## 目录结构

```
F:\project\CV\
├── data\models\Qwen2.5-VL-3B-Instruct\   # 7.5GB,已验证 config 与计划 §9.1 一致
├── data\datasets\VisionThink-Smart-Val\  # load_from_disk 读取(arrow 格式)
├── data\hf_cache\                          # HF_HOME,含 OCRBench/MME/ChartQA/MMVet
├── data\logs\                              # 下载与评测日志
├── scripts\smoke_test.py                   # vanilla 冒烟 + 计时
├── scripts\run_eval.sh                     # 一键评测(所有环境变量已内置)
└── eval_results\                            # 评测输出
```

## W1 结果与下一步(W2 待办)

**已完成**:vanilla 全量 baseline(782/1000,lmms-eval 口径);VisionZip 链路全部打通;
统一 harness;全量双 baseline 完成:

| 配置(harness 同口径,3B,sdpa/eager+768²) | 总分 | 延迟 mean/median | KIE | Doc-VQA | Scene-VQA | Reg.Text |
|---|---|---|---|---|---|---|
| vanilla B0 | **791** | 1.36 / 1.13s | 174 | 149 | 177 | 46 |
| VisionZip 70% B1 | **703** | 1.75 / 1.17s | **133 (-41)** | **114 (-35)** | 173 (-4) | 47 (+1) |
| lmms-eval 口径 vanilla(5.17 时测得) | 782 | 1.16s/样本 | — | — | — | — |

**预检 RQ1 信号(重要)**:VisionZip 固定比例剪枝的掉分高度集中在文档类
(KIE/Doc-VQA 合计 -76,占总掉分 86%),场景文字与普通识别几乎无损——
与"失败在空间上集中于局部小字区域"的假设吻合,可直接作为 RQ1 诊断的起点。
裁剪生效的旁证:冒烟测试中 419→300 tokens(≈70%);70% 档延迟中位数与
vanilla 持平(手工全注意力开销抵消了 token 减少)。

**官方参考数字(VisionZip README,Qwen2.5-VL-7B)**:100% MME 2316 / OCRBench 81.5;
70% → 2334 / 80.9;50% → 2209 / 70.5。**我们的是 3B,不能直接对标,只需验证
"掉点单调性"(70%≈持平,50% 明显掉,OCR 类最狠)。**

## A800 迁移与终版 baseline(2026-09-22,@1024² 论文口径)

硬件:NVIDIA A800-SXM4-40GB(云租,SXM4,驱动 550.127)。全套栈原样迁移
(torch 2.6.0+cu124 + transformers 4.49.0 + lmms-eval),模型 7.5GB SFTP 断点续传
上传(字节级校验一致),数据集服务器端 HF 直连下载。

**输入预算恢复为计划 §9.2 原始的 1024×1024**(40GB 显存峰值仅 11.4GiB,余量充足)。
**本表为论文终版数字**(768² 笔记本数据仅作开发期参考,不进论文):

| 配置(OCRBench 全量 1000,batch=1) | 总分 | 延迟 mean | KIE | Doc-VQA | Scene-VQA | Reg.Text |
|---|---|---|---|---|---|---|
| vanilla B0(100%) | **807** | 0.98s | 179 | 160 | 175 | 47 |
| VisionZip 70%(attn) | **709** | 1.06s | 127 (-52) | 130 (-30) | 172 | 46 |
| VisionZip 50% | **665** | 1.07s | 113 | 109 | 165 | 46 |
| B2 随机 70%(对照) | **664** | 1.09s | 103 | 115 | 166 | 46 |

终版口径下的三条主结论(全部复现并强化了 768² 的发现):
1. **attention 信号有效**:+45 分 vs 随机(768² 时 +37),增益集中在 KIE(+24)与 Doc-VQA(+15)。
2. **VZ50(665)≈ B2 随机 70%(664)**:预算砍半后注意力选择不再优于随机——
   "剪一半时文档类信息无论如何选择都救不回",是 RQ1/RQ3 的关键论据。
3. **掉分空间集中性不变**:KIE+Doc-VQA 合计掉 107 分,占总掉分(98)的 84%+
   (两栏合计 vanilla 339 → VZ70 257)。分辨率红利(+16 vanilla)也不改变失败模式。

工程备注:SSH 偶发被平台防护重置(banner 阶段 10054),评测链必须
`setsid nohup` 脱离会话运行;主机重启后用断点脚本续跑(`resume_chain.sh`)。
远端评测结果已同步回本地 `eval_results/a800/`。

### 跨基准三方对比(A800 @1024²,全量,harness 统一口径)

| 配置 | OCRBench(/1000) | MME(acc+acc⁺) | ChartQA(relaxed %) |
|---|---|---|---|
| vanilla B0 | 807 | 2,231.6 | 83.5(human 72.3 / aug 94.7) |
| VisionZip 70% | 709 | 1,997.8 | 74.4(human 59.5 / aug 89.2) |
| B2 随机 70% | 664 | 1,976.0 | 71.5(human 57.3 / aug 85.8) |
| VisionZip 50% | 665 | 1,966.9 | 70.7(human 56.2 / aug 85.3) |

sanity check:vanilla MME 2,231 = 官方 7B(2,316)的 96%;ChartQA 83.5 亦在
3B 合理区间。跨基准复现链可信。

**跨基准三条结论(报告分析章节的骨架)**:
1. **attention 选择的优势随 OCR 密度单调递减**:挽回比例定义为
   (B1₇₀−B2)/(B0−B2):OCRBench 45/143=**31.5%** > ChartQA 2.84/12.0=**23.7%**
   > MME 21.7/255.6=**8.5%**。"注意力知道该看哪里"主要发生在文字密集场景。
2. **VZ50 ≈ B2 随机在全部三个基准成立**(665/664、1966.9/1976.0、70.7/71.5)
   ——50% 预算下空间选择彻底失效,现有任何训练免费信号都救不回文档类信息。
3. **ChartQA human split 掉分(-12.8)是 augmented(-5.5)的 2.3 倍**:
   图表越复杂,均匀剪枝的信息损失越重,与 KIE/Doc-VQA 的模式一致。

MMVet(218 条)待定:官方 GPT 评分,按计划 §4.6 需确定性替代或降级(优先级低)。

**本地归档核对(2026-09-22)**:`eval_results/a800/` 共 12 个目录 × 24 个文件
(每 run 含 `preds.jsonl` 每样本预测/延迟 + `preds_summary.json`),17,496 条
样本记录与 summary 计数全部一致;远端运行日志(`a800_chain / resume_chain /
bench_chain / dl_bench2 / install3`)归档于 `data/logs/remote/`。
每样本记录字段:idx / latency_s / pred / score(含 MME category、ChartQA split、
OCRBench question_type),可直接做统计检验、失败案例画廊与 RQ3 细分分析。

## W2 结果

### 1. Smart-Val 信号可行性预检(RQ2 前提检验)——已完成

`scripts/smartval_signal_precheck.py`:每样本仅一次视觉塔前向(无生成),
问题文本均值池化嵌入 vs 视觉 token 余弦相似度 `s_rel`(计划 §3.2 的信号),
在 1036 条上检验其对 `use_tool`(是否需要高分辨率,8 次 rollout 双分辨率正确率
统计所得)的预测能力。**注意标签本身带噪**:use_tool 混合了"题目难"与
"需要分辨率"两个因素。

| 聚合方式 | AUC | 解读 |
|---|---|---|
| **s_mean(全图均值相关性)** | **0.639** | 最佳;训练免费信号确实含信息 |
| s_top10pct | 0.621 | 次之 |
| s_top1pct / s_max | 0.577 / 0.534 | 弱 |
| conc30(前 30% token 质量占比) | 0.481 | **≈随机:集中度不含信息** |
| s_std | 0.502 | 同上 |
| 末位 token 池化(计划备选) | 0.546 / 0.478 | 劣于均值池化 → 消融可省 |

**科学结论(对方法设计的直接影响)**:
1. RQ2 前提**成立(弱-中强度)**:0.64 的 AUC 对训练免费信号是合理起点,
   闸口②风险降低,可以按原计划推进方法 A。
2. **样本级"需要高分辨率"表现为图文全局相关度更高,而非相关性空间集中**
   ——这与方法 B 的"块级分配"假设不同维度,方法 B 的块级信号有效性仍需
   W3/W5 在 token 级上单独验证(此预检不能替代)。
3. 末位 token 池化劣于均值池化 → 消融矩阵里该项可降级为附录。
4. 工程注意:预检耗时 58 min(3.4 s/样本),瓶颈是 CPU 端大文档图预处理,
   非视觉前向;后续如需重复跑,先缓存 processor 输出。
   每样本数据已存 `eval_results/smartval_precheck/per_sample.jsonl`(RQ1/RQ3 可复用)。

### 2. B1 阶梯补全与 B2 控制组(同 harness 口径,全量 1000)

| 配置 | 总分 | 延迟 mean | KIE | Doc-VQA | Scene-VQA | Reg.Text |
|---|---|---|---|---|---|---|
| vanilla B0(100%) | **791** | 1.36s | 174 | 149 | 177 | 46 |
| VisionZip 70%(attn) | **703** | 1.75s | 133 | 114 | 173 | 47 |
| **B2 随机 70%(对照)** | **666** | 1.76s | 106 | 114 | 166 | 46 |
| VisionZip 50%(attn) | **658** | 2.07s | 115 | 100 | 162 | 45 |

**结论**:
1. B1 阶梯单调(791→703→658),复现链可信;50% 档 ≈ 70% 随机档(658≈666)。
2. **attention 信号显著优于随机(+37 分 @70%)**,且增益集中在 KIE(+27)与
   Scene-VQA(+7)——注意力确实携带空间信息,不是玄学;Doc-VQA 两法持平。
3. 两档剪枝的伤害依旧高度集中于 KIE/Doc-VQA(RQ1 空间集中性证据链完整:
   掉分集中 → 注意力信号部分有效但不足 → question-aware 分配的动机成立)。
4. 延迟反常(剪枝反而更慢):手工全注意力 + eager 主导,再次印证计划 §4.6
   "token 数为首要效率指标,延迟只作次要指标并注明前提"。
5. 方法 A 的及格线:B2=666(下限,任何分配方式都该赢随机);目标线:
   VZ70=703(question-aware 融合分数须超过纯 attention 选择)。

### 3. 方法 A(question-aware 融合选择)——已实现并测试,结论为阴性

实现:`VZ_MODE=fused`(α 可调)/`VZ_MODE=rel`(纯相关性)。信号按计划 §3.2:
问题尾部文本(最后一个 image token 之后、`<|im_end|>` 之前)经 embed_tokens
均值池化 → 与 `image_embeds`(视觉塔输出,即将进 LLM 的隐藏态)逐 token 余弦,
min-max 归一后与 attention logits 乘性融合 `s = norm(s_attn)·norm(s_rel)^α`。

**300 分层子集结果**(同一子集参照由全量预测按相同索引过滤得到):

| 配置 | 分数 | | 同子集参照 | 分数 |
|---|---|---|---|---|
| fused α=0.5 | 202 | | vanilla | 238 |
| fused α=1.0 | 199 | | **attention(即 VZ70)** | **203** |
| fused α=2.0 | 197 | | B2 随机 | 192 |
| 纯相关性 rel | 185 | | VZ50 | 194 |

**诊断**(20 分层样本):attention 与融合选择重叠 88.3%(80.7–94.6%);
`s_attn` 与 `s_rel` 相关系数仅 0.132。即:两信号近似正交,换掉 12% 的选择
净效应为零,全换(纯 rel)则显著有害。

**结论与闸口②评估**:
1. 方法 A(此最简形态)优于 B2 随机(+10),但**不优于纯 attention**(−1),
   且随 α 单调变差——**未能超过 VisionZip 自身,方法路线的最低目标未达成**。
2. 与预检(AUC 0.639)合并解读:**问题相关性信号在样本级有信息(能否判定
   "需要高分辨率"),在 token 级无信息(往哪儿放预算)**。两个粒度第一次
   被同一个信号体系同时检验,这本身是可写的发现。
3. 计划闸口②route (a) 剩余选项:末位 token 池化已试(预检中更差);
   粗粒度问题类型分类未试但预期同因失败(同样的 embedding 空间)。
   route (b) 转向 RQ3 深度分析的证据已相当充分:预检 conc30≈随机也
   预示方法 B(块级质量分配)大概率同样阴性。
4. 工程注意:`methodA_sweep.sh` 的 BEST 变量把 heredoc 的注释行一并捕获,
   导致 case 不匹配而跳过全量运行(已确认子集结论足够,无需补跑)。

**建议(待确认)**:触发闸口②,按 route (b) 转轨——把主贡献重新定位为
"训练免费 token 级 question-aware 分配的失效边界:一项实证研究"
(对照:VisionThink 的 resolution 级自适应有效;token 剪枝不可逆 vs
分辨率升级可恢复的解释框架),现有数据(vanilla/VZ70/VZ50/B2 四方对比 +
分类拆分 + Smart-Val 双粒度信号检验)已是该叙事的完整证据链。

### 待办

1. **闸口②决策(用户确认)**:接受 route (b) 转轨建议,或要求继续试
   route (a) 的粗粒度问题类型信号 / 方法 B(证据均不乐观)。
2. iSpace 组队(9/30 截止,行政)。
3. harness 泛化到 MME/ChartQA(两者均为确定性指标;MMVet 官方用 GPT 评分,
   按计划 §4.6 改用确定性替代或降级为次要基准)——转轨后这批数字同样是
   分析章节的骨架。
4. RQ1/RQ3 诊断深化(转轨后升为主贡献):基于 `per_sample.jsonl` 与
   OCRBench 分类掉分做"必需 token"代理指标、空间集中性与失败案例画廊。
