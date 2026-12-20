# LegalRAG Lab：中文法律时态图谱 RAG 与企业多模态/私域知识工作台

> 面向真实法律咨询与企业法务/律所办案场景的生产级可观测 RAG & Deep Research 平台：融合 **单一异构法律知识图谱（`LegalKnowledgeGraph`，统一承载法条节点 + 案例节点 + 6 类有向边，裁剪 50.5% 闲置本体边）**、**企业多模态与私域知识库（双通道版面/表格/视觉入库 + Pre-Retrieval RBAC 权限硬隔离 + 确定性删除与版本谱系）**、**LawThinker 风格 `Explore → DeepVerifier → Hop-2 Re-Explore → Verified Memorize` 原子核验闭环**、**Qwen3.5 开源分层路由（`qwen3.5-35b-a3b` + `qwen3.5-27b`）**、**法律计算器 / 合同风控审阅 / DOCX 文书交付**，以及 **无偏双盲黄金评测 + 官方 LawBench / LexEval 复现体系**。

> 法律声明：本项目仅用于检索、图谱与评测技术研发演示，不构成正式法律意见。面向公众上线前应补充鉴权、限流、审计日志脱敏与执业律师人工复核机制。

---

## 核心架构（单一异构图谱 LegalKnowledgeGraph × Enterprise Multimodal/RBAC KB × LawThinker Harness）

```mermaid
flowchart TB
    U["用户咨询 / 多轮追问 / 多模态证据入库"] --> PII["深度 PII 隐私脱敏网关<br/>(姓名/公司/身份证/手机/住址 · 本地还原)"]
    PII --> QU["Query Understanding (qwen3.5-35b-a3b MoE)<br/>意图路由 · 案件记忆融合 · topic_shift 追踪<br/>保真锚点 standalone_query (w=1.0) + 法言扩写 (w=0.40)"]
    QU --> Guard["防漂移门禁<br/>法律关系越界词拦截 + 保守余弦护栏 (0.35)"]

    Guard --> Ret{"公域双域四路召回 (30,177 法条 + 31,795 案例)"}
    Guard --> EKB["企业多模态 & 私域知识库 (Pre-Retrieval RBAC)<br/>角色密级 + tenant_id + 时效窗口检索前硬过滤<br/>Layout 表格块 (DOCX/MD/CSV) + Vision 视觉缩略图/Qwen-VL"]

    Ret --> LawES["法条 ES / LocalBM25"]
    Ret --> LawVec["法条 Qwen3.7 FAISS"]
    Ret --> CaseES["案例 ES / LocalBM25"]
    Ret --> CaseVec["案例 Qwen3.7 FAISS (723 案)"]

    LawES & LawVec & CaseES & CaseVec --> RRF["自适应加权 RRF + 司法解释单法限额 (Top-5 ≤ 2)<br/>口语 0.20:1.0 / 显式法条名 0.85:1.0"]
    RRF --> KG["单一异构法律知识图谱 LegalKnowledgeGraph (server/legal_graph.py)<br/>两类节点：29,854 法条槽位 (8字段瘦身) + 723 指导性/公报案例<br/>重排前：类案→核心法条反补 + 208 旧法→民法典映射 + 案由闸门裁判要点<br/>重排后：跨期预警(SUPERSEDES) + 母法回挂(INTERPRETS) + 引用与罚则补全<br/>已裁剪 69,266 条闲置本体边 (-50.5%) · 与 ExactStatuteIndex 共用主键字典"]

    KG & EKB --> Harness["LawThinker Harness (qwen3.5-27b DeepVerifier · 0ms 速查直通)<br/>共享 ExactStatuteIndex + 刑法子条号硬校验 + 15 工具自动挂载<br/>三维核验 → 缺证 Hop-2 补检 → SQLite 双区核验记忆<br/>公私域权威优先级：公域法定底线 > 企业内部红线 + 多模态凭证"]

    Harness --> Ans["Prompt 瘦身 (省 35~45% Token) + SSE 流式生成 (qwen3.5-27b)<br/>IRAC 要件矩阵 · 跨期预警卡 · 多模态表格/缩略图证据卡 · RBAC 拦截审计"]
```

---

## 核心功能模块（P0 → P3 全链路落地）

| 阶段 | 核心能力 | 实现亮点 |
| :--- | :--- | :--- |
| **P0 · 体验与内核** | **SSE 流式轨迹 + 三档模式预设 + 可插拔重排 + 确定性计算器** | 聊天栏提供 **极速直答 / LawThinker 深度核验 / 权威联网核验** 三档预设（底层细项收纳在折叠抽屉）；支持 `direct_rrf` / `dashscope_rerank (gte-rerank-v2)` / `local_cross_encoder` / `llm_rerank`；内置 4 个确定性法律计算器（劳动经济补偿/赔偿 N/N+1/2N、诉讼/仲裁时效、民间借贷 LPR 利息、诉讼费），输出完整公式与法源版本。 |
| **P1 · 办案工作台** | **双区记忆 + IRAC 矩阵 + 15 专职法律工具箱 + 证据/合同/DOCX 交付** | 右侧工作台与左侧对话共享 SQLite 记忆，同步可视化 **📚 知识存储（已核验法条）+ 🗂️ 上下文存储（案情事实）**；内置可折叠 **IRAC 要件证据对照表**；集成对标 LawThinker 的 **15 个专职法律工具箱**（结构化卡片展示 + 意图 0ms 自动挂载）；支持 PDF/DOCX/图片抽取事实确认入案、合同红黄绿风险 Diff 体检与一键导出标黄缺项的 `.docx` 交付物。 |
| **P2 · 架构护城河** | **单一异构法律知识图谱 + LawThinker 原子核验闭环 + 深度脱敏 + 性能工程** | 彻底废除原先分散的 `law_graph` / `case_graph` 两套图谱，在 `server/legal_graph.py` 合并为**唯一异构图谱 `LegalKnowledgeGraph`**（法条节点 + 案例节点 + 6 类有向边）；依据 LazyGraphRAG / GraphRAG-Bench 原则裁剪 `69,266` 条未消费本体边（`-50.5%`）、`rule_nodes` 仅保留 8 个核心字段（省 ~80% RAM）、与 `ExactStatuteIndex` 共用 3 万法条主键表并修复 `temporal_status="active"` 缺陷、移除零引用旧版 `server/retrieval.py`；上层接入 **LawThinker Harness**（三维 DeepVerifier + Hop-2 补检 + 刑法子条号硬校验 + `0ms` 速查直通）。 |
| **P3 · 企业多模态与私域** | **双通道多模态知识库 + Pre-Retrieval RBAC 硬隔离 + 确定性生命周期** | 参考 Docling/MinerU、ColQwen2、RAG-Anything 与 Lightfoot (2026) 落地 `server/enterprise_kb.py` 与前端「02 企业知识库」专区：**Layout 通道**无损拆分 DOCX `<w:tbl>` / Markdown 表格 / CSV / PDF 为独立 `table`/`text`/`scan_page` 块，**Vision 通道**保留图像缩略图与 Qwen-VL 视觉语义标注；按角色密级（`partner / senior_lawyer / legal_counsel / extern_client`）+ `tenant_id` + 生效日期窗口在**检索前硬过滤候选池**并写入审计日志；支持同名版本递增（`v1→v2` 软替代）与零 LLM 确定性硬删除，并在问答生成中遵循“国家法定底线优先、企业更严红线显式标注差异”。 |

### 企业多模态 & 私域知识库 + 2026 架构优化（`GET /api/kb/overview` · `POST /api/kb/search` · `POST /api/kb/documents/ingest`）

1. **双通道多模态入库（Layout + Vision）**：
   - **Layout 结构通道**（参考 Docling / MinerU）：DOCX 原生解析段落与 `<w:tbl>` XML 表格，Markdown / CSV 自动分离表格为独立 `table` 块（同步保存 Markdown 原表 + 行列键值扁平化文本），防止传统滑窗切碎行列；PDF 按页切分并识别扫描页（`scan_page`）。
   - **Vision 视觉通道**（参考 ColQwen2 / Qwen-VL）：图片与扫描件校验魔数后保存受控视觉缩略图与定位标注（前端内联渲染视觉凭证卡），支持按需调用 `Qwen-VL` 提取印章/表格/文本并具备离线兜底。
2. **Pre-Retrieval RBAC 私域硬隔离与确定性生命周期**：
   - 支持 **4 级身份**（`partner` 绝密 / `senior_lawyer` 机密 / `legal_counsel` 内部 / `extern_client` 公开）+ `tenant_id` 租户隔离 + 生效日期窗口过滤；权限过滤发生在检索打分之前，所有检索、入库、删除与越权拦截均写入 `kb_audit_logs`。
   - 同域同名重传自动版本递增（`v1 → v2` 软替代旧版）；支持 Lightfoot 范式**零 LLM 确定性软归档 / 级联硬删除**；入库自动执行 `ConsultationMask` PII 风险扫描。
   - **公私域权威优先级**：融合进对话与单次问答时，强制区分“国家公域法定底线”与“企业内部红线/SOP/多模态凭证”，禁止内部规则覆盖法定强制底线。
3. **2026 图谱合并与索引减冗优化**：
   - 将原 `law_graph.py` + `case_graph.py` 彻底合并为**单一异构图谱 `server/legal_graph.py` (`LegalKnowledgeGraph`)**（法条节点 + 案例节点 + 6 类有向边）；
   - 裁剪 `69,266` 条从未在运行时查询的 Ontology 本体边（`-50.5%`）；
   - `rule_nodes` 仅保留 8 个时态/规范核心字段（内存占用约 `-80%`）；
   - `ExactStatuteIndex` 直接共享 `LegalKnowledgeGraph.by_key`（消除 3 万法条双份正则扫描与重复字典）并修复 `temporal_status="active"` 判定缺陷；
   - 移除零引用旧版 BGE 模块 `server/retrieval.py`。

### 15 个专职法律工具清单（`GET /api/tools` · `POST /api/tools/run`）

| 分组 | 工具 ID 与核心能力 |
| :--- | :--- |
| **探索 Explore (7)** | `law_retrieval`（双路混合+RRF法条检索）、`law_recommendation`（SAT-Graph 关联+同法 `±2` 邻条+语义近邻）、`case_retrieval`（723 指导性/公报类案）、`charge_expansion`（刑法同章+跨章易混罪名扩展，**主链路 0ms 自动挂载**）、`procedure_retrieval`（民事/刑事/劳动仲裁全阶段流程，**主链路 0ms 自动挂载**）、`template_retrieval`（起诉状/答辩状/劳动仲裁/律师函/证据清单模板）、`plan_generation`（联动 `case_memory` 的起草收集计划，**主链路 0ms 自动挂载**） |
| **核验 Verify (6)** | `law_check`（29,854 条精确原文与施行日核查）、`fact_law_relevance_check`（四要件适用核验）、`crime_law_consistency_check`（刑法罪名-条号硬校验，支持 `133之一/287之二`）、`law_query_rewrite`（法言改写+越界漂移门禁）、`procedure_check`（庭审/仲裁必经阶段缺失审查）、`document_format_check`（文书必备栏目/占位符/主体要素质检） |
| **记忆 Memorize (2)** | `memory_store`（写入当前会话 SQLite 案件记忆「知识存储」/「上下文存储」）、`memory_fetch`（读取当前案件已核验法条与已确认事实） |

---

## 真实无偏评测结果（全部实机可复现）

为彻底消除“同源模型裁判偏倚”与“检索器幸存者偏倚”，本项目构建了 **100% 检索器盲审 × 跨厂商双模型（`qwen3.8-max` + 官方 `deepseek-chat`）全票通过的 100 单轮 + 100 多轮无偏黄金集**（[`data/evaluation/golden_unbiased_100x100/`](data/evaluation/golden_unbiased_100x100)），审题阶段完全不加载 FAISS/ES。

### 1. 端到端生成对比：裸问 Qwen3.8 vs. LegalRAG + SAT 时态图谱（DeepSeek 独立盲审，0 报错）

在 **30 道测试题（10 道跨期/2025 新法专项 + 10 道无偏单轮 + 10 道无偏多轮）** 上，用更轻便宜的 **`qwen3.8-flash` + LegalRAG** 对比裸问 `qwen3.8-flash` 与裸问旗舰 **`qwen3.8-max`**（报告：[`e2e_rag_vs_norag_report.json`](data/evaluation/e2e_rag_vs_norag_30/e2e_rag_vs_norag_report.json)）：

| 测试集 | 端到端系统 | 精确原标条号命中率 | DeepSeek 盲审引用正确率 | **法条编造/幻觉率** | **跨期与时效准确率** | **盲审综合分** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **全量 30 题** | 裸问 `qwen3.8-flash` (No-RAG) | 73.3% | 80.0% | 16.7% | 93.3% | 84.43 |
| | 裸问 `qwen3.8-max` (旗舰 No-RAG) | 73.3% | 86.7% | 10.0% | 93.3% | 84.87 |
| | **LegalRAG (`qwen3.8-flash` + SAT 时态图谱)** | **80.0%** | **90.0%** | **6.7%** (-60% vs flash) | **96.7%** | **87.23** |
| **跨期 & 2025 新法 10 题** | 裸问 `qwen3.8-flash` | 70.0% | 90.0% | 10.0% | 90.0% | 86.80 |
| | 裸问 `qwen3.8-max` (旗舰) | 50.0% | 80.0% | 10.0% | 80.0% | 76.50 |
| | **LegalRAG (`qwen3.8-flash` + SAT 时态图谱)** | **80.0%** | **100.0%** | **0.0%** | **100.0%** | **89.60** (+13.10 vs max) |
| **单轮无偏 10 题** | 裸问 `qwen3.8-flash` / `qwen3.8-max` | 90% / 90% | 90% / 90% | 10.0% / 10.0% | 100% / 100% | 88.80 / 89.60 |
| | **LegalRAG (`qwen3.8-flash` + gte-rerank-v2)** | **90.0%** | **100.0%** | **0.0%** | **100.0%** | **91.70** |

### 2. 无偏 100+100 黄金集：原问保真锚定（Anchor 1.0 + Aux 0.4）防漂移消融

报告：[`unbiased_100x100_report.json`](data/evaluation/golden_unbiased_100x100/unbiased_100x100_report.json)

| 黄金测试集 | 检索策略 | Hit@1 | **Hit@5** | **Recall@5** | **MRR@10** | **NDCG@10** | 负向漂移率 @1 / @5 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **多轮无偏 100（LexRAG）** | A. 不改写（原问+历史） | 42.0% | 76.0% | 74.5% | 0.5543 | 0.6213 | — |
| | B. 旧版纯改写（无锚点） | 43.0% | 84.0% | 83.0% | 0.6003 | 0.6729 | 38.1% / 7.9% |
| | **C. 原问锚点(1.0) + 辅助改写(0.40)** | **48.0%** (+6.0%) | **86.0%** (+10.0%) | **84.5%** (+10.0%) | **0.6295** | **0.6922** | **28.6% / 5.3%** |
| **单轮无偏 100（STARD）** | A. 不改写（纯原问） | 63.0% | 97.0% | 81.5% | 0.7704 | 0.7531 | — |
| | B. 旧版纯改写（无锚点） | 70.0% | 93.0% (-4.0%) | 80.6% | 0.8019 | 0.7632 | 4.8% / 4.1% |
| | **C. 原问锚点(1.0) + 辅助改写(0.40)** | **70.0%** (+7.0%) | **95.0%** | **82.3%** | **0.8054** | **0.7702** | **3.2% / 2.1%** |

*(实验发现：在已有 `Anchor(1.0)+Aux(0.40)` 软降权后，过高余弦硬截断阈值 `0.55` 会误杀合法的“口语→法言法语”翻译；线上采用保守余弦护栏 `0.35` + 零误杀法律关系越界词校验。)*

### 3. 专业重排消融（DashScope `gte-rerank-v2`，Top-20 → Top-10）

报告：[`rerank_and_topic_shift_report.json`](data/evaluation/golden_unbiased_100x100/rerank_and_topic_shift_report.json)

| 场景（无偏 100 题） | 方案 | **Hit@1** | **Hit@5** | **Recall@5** | **MRR@10** | **NDCG@10** | 重排 P50 / P95 延迟 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **单轮无偏 100** | Anchor(1.0)+Aux(0.4) Direct RRF | 65.0% | 93.0% | 78.9% | 0.7800 | 0.7604 | 0.00s |
| | **+ `gte-rerank-v2` (Top-20 → Top-10)** | **75.0%** (**+10.0%**) | **97.0%** (+4.0%) | **85.1%** (+6.2%) | **0.8396** | **0.8022** | 1.71s / 3.37s |
| **多轮无偏 100** | **Anchor(1.0)+`rewrite_query`/Aux(0.4) Direct RRF** | **55.0%** (+13.0%) | **84.0%** (+12.0%) | **83.5%** | **0.6652** | **0.7213** | 0.00s |
| | 仅单锚点句 `gte-rerank-v2` | 44.0% | 79.0% | 78.0% | 0.5889 | 0.6585 | 1.45s / 2.52s |

> **工程定案**：单轮深度查询推荐开启 `gte-rerank-v2` 冲击 Top-1（**+10.0% Hit@1**），多轮对话保持 `Anchor(1.0)+Aux(0.40)` 直接 RRF（保留多查询共识，又快 1.5s 又高 11% Hit@1）。

### 4. SAT-Graph 时态专项（10 题）与 723 类案反泄露评测（50 题）

- **跨期时态专项 10 题**（[`golden_temporal_10.jsonl`](data/evaluation/golden_unbiased_100x100/golden_temporal_10.jsonl)）：
  - 案发时间抽取准确率 **100%（10/10）** · 跨期风险识别率 **100%（10/10）** · 《时间效力规定》自动挂载率 **100%（7/7）** · 检索 `Hit@5` 由 **60.0% → 80.0%（+20.0%）**。
- **723 份指导性/公报案例反泄露召回 50 题**（DeepSeek 跨厂商口语化改写，禁原案号/原词，[`case_precedent_50_report.json`](data/evaluation/case_precedent_50/case_precedent_50_report.json)）：
  - `Qwen3.7 Case FAISS (31,795 块)`：**`Hit@1 = 82.0%` · `Hit@3/5 = 92.0%` · `MRR@10 = 0.8667`**；
  - `ES case_bm25_latest + Dense Hybrid RRF`：**`Hit@1 = 78.0%` · `Hit@3/5 = 92.0%` · `MRR@10 = 0.8467`**。

### 5. 官方静态基准复现：对标 `RUC-NLPIR/LawThinker-agent (arXiv:2602.12056)` Table 2

严格采用原论文 Appendix C 指定的 **官方 `LawBench`（`1-1`/`1-2`/`3-1`/`3-2`/`3-6`，共 100 题）+ 官方 `LexEval`（`1_1`/`1_2`/`3_1`/`3_2`/`3_4`，共 100 题）** 及两库原版官方计分器（0 空答，0 主观裁判；报告：[`qwen3.5-27b`](data/evaluation/official_lawbench_lexeval_qwen3_5_27b/repro_report.json) · [`qwen3.8-flash`](data/evaluation/official_lawbench_lexeval_repro/repro_report.json)）：

| 来源 / 底座模型 | 方法 | LawBench (%) | LexEval (%) | 双基准均值 (%) | 相对 Direct 净增益 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 原论文 Table 2 (`Qwen3-32B`) | Direct Reasoning | 52.00 | 67.10 | 59.55 | — |
| 原论文 Table 2 (`Qwen3-32B`) | Plan-and-Execute（最强 Baseline） | 57.00 | 68.10 | 62.55 | +3.00 |
| **原论文 Table 2 (`Qwen3-32B`)** | **LawThinker** | **62.00** | **71.10** | **66.55** | **+7.00**（LawBench +10.00） |
| **本仓库复现 (`qwen3.5-27b`)** | Direct Reasoning | 63.86 | 80.00 | 71.93 | — |
| **本仓库复现 (`qwen3.5-27b`)** | Workflow RAG（单轮 Hybrid + `gte-rerank-v2`） | 67.39 | 79.00 (-1.00) | 73.19 | +1.26 |
| **本仓库复现 (`qwen3.5-27b`)** | **SAT-Graph + LawThinker Harness** | **76.01** | **81.00** | **78.50** | **+6.57**（LawBench **+12.15** / LexEval `3_4` **+15.0**） |
| **本仓库复现 (`qwen3.8-flash`)** | Direct / Workflow RAG | 68.39 / 68.03 | 87.00 / 88.00 | 77.69 / 78.02 | — / +0.33 |
| **本仓库复现 (`qwen3.8-flash`)** | **SAT-Graph + LawThinker Harness** | **80.82** | **88.00** | **84.41** | **+6.72**（LawBench **+12.43**） |

> 跨两个不同底座模型均稳定复现了论文核心规律：单轮不做核验的 Workflow RAG 在部分推理子任务上会因噪声法条倒挂，而接入 `DeepVerifier + Hop-2 Re-Explore` 后双基准净增益稳定在 **`+6.57% ~ +6.72%`**（与论文 `+7.00%` 高度一致）；开源 **`qwen3.5-27b` + Harness (`78.50%`)** 直接反超裸跑新一代 **`qwen3.8-flash` (`77.69%`)**。

### 6. 全链路 6 节点分步诊断评测（`qwen3.5-35b-a3b` · 30 题无偏集 · DeepSeek 盲审）

为精准定位延迟与错误根因，对全链路 6 个节点独立打点评测（报告：[`node_by_node_report.json`](data/evaluation/node_eval_qwen35_35b_a3b/node_by_node_report.json)）：

| 链路节点 | 实测核心指标 | 耗时 (P50 / P95) | 耗时占比 | 工程诊断与选型结论 |
| :--- | :--- | :---: | :---: | :--- |
| **N1 · Query 拆解改写** (`35b-a3b`) | JSON `100%` · 意图 `100%` · `Hit@1` `56.7% → 63.3%` (+6.6%) · `Hit@5` **0 负漂移** | `5.33s` / `9.88s` | 26.7% | `35b-a3b` 极适合做改写节点；精简 Schema 可进一步降延迟 |
| **N2 · Hybrid 混合召回** (ES+FAISS) | BM25 `73.3%` · Dense `86.7%` · 融合 `Hit@5 = 83.3%`（单轮 `100%` / 多轮 `70%`） | `0.63s` / `1.30s` | 2.8% | 全部 2 例检索漏召回在多轮，可下调多轮 BM25 权重 |
| **N3 · 专业重排** (`gte-rerank-v2`) | 全量 `Hit@5` `83.3% → 90.0%` · 跨期 `80% → 100%` · **多轮 `Hit@1` `-30%`** | `0.88s` / `10.34s` | 8.1% | 单轮/跨期开启、多轮禁用走 Direct RRF；需 `2.5s` 超时熔断 |
| **N4 · SAT-Graph 时态图谱** | 跨期风险检出 `70%`（7/10 含旧年份题）· `Hit@5` 维持 `86.7%` | **`1.0ms`** | **0.0%** | 零延迟开销；跨期《时间效力规定》可置顶至 Top-3 |
| **N5 · DeepVerifier 核验** (`35b-a3b`) | 均值删噪 `4.27` 条 · Hop-2 救回 **`100%` (1/1)** · 多轮 `70% → 80%` | `3.23s` / `7.44s` | 14.9% | **`35b-a3b` 做核验性价比极高**；已增加简单法条 0ms 速查直通 |
| **N6 · 受约束生成回答** (`35b-a3b`) | 盲审引用 **`93.3%`** · **幻觉率 `3.3%`** · 跨期 **`100%`** · 均分 `82.70` | `12.27s` / `18.40s` | **47.6%** | 4/6 未达优题在生成说理深度，**验证了主回答继续由 `qwen3.5-27b` 担当的分层路由优势** |

---

## 快速启动与回归测试

### 1. 安装依赖与配置环境变量

```powershell
git clone https://github.com/Xqqqskye/legal-rag-experiment-platform.git
cd legal-rag-experiment-platform
pip install -r requirements.txt
Copy-Item .env.example .env
```

在 `.env` 中配置 `DASHSCOPE_API_KEY`（用于 Qwen 模型与 `qwen3.7-text-embedding` / `gte-rerank-v2`）；如需跑跨厂商盲审评测，可额外配置 `DEEPSEEK_API_KEY`。请勿将 `.env` 与本地 SQLite 会话库提交到 Git。

### 2. 启动 Elasticsearch 与服务

```powershell
# 启动公开样例索引（或使用 scripts/index_bm25.py 导入完整法条/案例语料）
docker compose -f docker-compose.es.yml up -d
python scripts/index_sample.py

# 启动 Web 工作台（默认 http://127.0.0.1:8008）
python -m server.main
```

健康检查：<http://127.0.0.1:8008/api/healthz> · 企业知识库概览：<http://127.0.0.1:8008/api/kb/overview> · 15 工具目录：<http://127.0.0.1:8008/api/tools> · OpenAPI 文档：<http://127.0.0.1:8008/docs>

### 3. 离线图谱构建与自动化回归测试

```powershell
# 重建三层 LegalGraphRAG + SAT-Graph 时态图谱（输出 rule_nodes.jsonl / temporal_graph.json / hierar_edges.jsonl）
python scripts/build_hierar_legal_graph.py

# 构建 723 案例裁判规则图谱
python scripts/build_case_graph.py

# 增量更新法条（软废止归档 + 零重编码复用已有 FAISS 向量）
python scripts/update_statutes_incremental.py --dry-run

# 全量单元测试（57 项 Python + 3 项 Node）
python -m unittest discover -s tests -v
node --test tests/test_api_client.cjs
```

---

## 仓库结构速览

| 目录 / 文件 | 职责 |
| :--- | :--- |
| `server/main.py` | FastAPI 服务、SSE 流式编排、公私域融合检索、多轮案件记忆与工作台接口（含 `/api/kb/*`） |
| `server/legal_graph.py` | **唯一异构法律知识图谱（`LegalKnowledgeGraph`）**：统一承载 29,854 法条槽位 + 723 案例节点及 6 类有向边（跨期预警、`INTERPRETS`、引用、罚则反查、208 旧法映射与对比类案） |
| `server/enterprise_kb.py` | 企业多模态与私域知识库引擎（Pre-Retrieval RBAC 硬隔离、DOCX/Markdown/CSV/图像双通道入库、版本演化、确定性删除与审计日志） |
| `server/qwen37_retrieval.py` | Qwen3.7 向量与 ES BM25 并发召回、自适应加权 RRF、司法解释限额与越界/余弦防漂移 |
| `server/law_thinker_harness.py` | LawThinker 风格 `Explore → DeepVerifier → Hop-2 Re-Explore → Verified Memorize` 核验闭环、共享 `ExactStatuteIndex` 与刑法罪名硬校验 |
| `server/legal_tools.py` | 对标 LawThinker 论文的全部 15 个专职法律工具注册与执行引擎（探索 7 + 核验 6 + 记忆 2，提供 `/api/tools` 与 `/api/tools/run`） |
| `server/reranker.py` | 多后端重排器（`direct_rrf` / `dashscope_rerank (gte-rerank-v2)` / `local_cross_encoder`） |
| `server/calculators.py` / `documents.py` / `artifacts.py` / `privacy.py` | 4 大确定性法律计算器、PDF/DOCX/图片解析与合同风控审阅、DOCX 交付物生成、深度 PII 脱敏网关 |
| `web/index.html` / `kb-hub.js` / `styles.css` / `api-client.js` | 多轮对话与办案工作台、企业多模态/私域知识库中心（RBAC 实时切换 + 表格/缩略图透视 + 架构优化诊断）、三档模式预设与 A/B 实验台 |
| `scripts/` | 图谱构建、增量法规更新、无偏双盲黄金集构建、官方 LawBench/LexEval 复现与 6 节点分步诊断脚本 |
| `data/evaluation/` | 100+100 无偏双盲黄金集、30 题端到端盲审、50 题类案评测、官方 LawBench/LexEval 复现及 6 节点诊断报告 |
| `tests/` | 57 项 Python 回归测试 + 3 项前端 API 客户端 Node 测试 |

### 数据来源说明

完整法条与案例底座源自上游 [`lttxzmj/chinese-law-corpus`](https://github.com/lttxzmj/chinese-law-corpus)（详见 [`data/samples/dataset_manifest.json`](data/samples/dataset_manifest.json) 与 [`data/samples/SOURCES.md`](data/samples/SOURCES.md)），完整向量索引不随仓库分发。外部真实评测基准参考 GitHub 开源项目 `oneal2000/STARD` 与 `CSHaitao/LexRAG`，并经本仓库 100% 检索器盲审与跨厂商双模型复核去噪。
