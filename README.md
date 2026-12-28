# Graph-Guided Multi-Turn Legal Agent

**基于分层法律图谱驱动的多轮对话追问、要件补全与生产级 Agent 运行时平台**

真实法律咨询极少是一问一答：当事人在第一轮往往只抛出零散的口语剧情（缺金额、缺案发时间、缺主从犯/退赃/反抗等决定性事实），随后再围绕量刑、免责、共犯或新旧法衔接连续追问 3–5 轮。如果系统直接拿残缺口语做单轮向量检索，要么召回不到抽象法条，要么在信息不全时胡乱下结论，到了后几轮还会因为指代省略和话题切换丢掉前情。

本项目围绕**“图谱驱动的多轮对话追问 + 生产级 Agent 运行时”**构建端到端闭环：

1. **图谱驱动的多轮追问与要件补全（Graph-Guided Proactive Clarification）**
   - 以 `主题社区 → 真实类案（14,049 裁判事实） → 法条与罪名 → 两高司法解释与构成要件（657 条）` 四层单向约束图谱作为推理底座：用真实判例桥接“口语剧情 ↔ 抽象法条”的语义鸿沟，再顺着图谱拉出候选罪名、易混转化罪名及配套司法解释的构成要件；
   - 将图谱要件与当前会话的**结构化案件记忆**（已确认事实 `confirmed` vs 推断事实 `inferred`）比对，显式识别缺失的决定性事实槽位（`missing_facts` / `uncertainties`）与 IRAC 待核实清单，向用户发起**最小化、直击定性/量刑分水岭的精准追问（`follow_up_questions`）**，逐轮补齐要件后再收口结论与文书。
2. **多轮保真改写、防漂移护栏与总则/分则意图门控路由**
   - 追踪多轮会话中的 `topic_shift`（延续追问 / 同案切换子争点 / 新话题）与 `case_action`（补充 / 纠偏 / 切换），结合改写防漂移余弦门控保留前文关键事实；
   - 针对真实多轮刑事咨询中“分则定罪 + 总则量刑（自首/缓刑/从犯/防卫）”高频交错的特点，设计**总则/分则意图门控路由 + 分层图谱与混合检索融合**，在 21 组纯刑法 5 轮真实多轮对话（105 轮 / 420 次跨厂商 RAGAS 盲审）中达到全量最优（全量 `Hit@5 91.4%`，分则 `Hit@1 81.0% / Hit@5 94.8%`，首轮 `Hit@5 95.2%` / 正确率 `92.4%`）。
3. **案发日期锚定与检索前多版本硬过滤**
   - 多轮对话抽取到案发日期后，检索前按 `[valid_from, valid_to)` 半开区间直接截断非生效修订版并桥接跨期衔接/从旧兼从轻规则，将跨期错法泄露率从 **`81.2%` 降至 `0.0%`**。
4. **面向长程办案的独立 Agent Runtime（`server/agent_runtime/`）与企业私域 RBAC**
   - 当多轮咨询延伸至长合同审查、精确复利/赔偿核算、证据比对与修订稿交付时，由独立无业务耦合的 Agent Runtime 接管：KV-Cache 稳定前缀（实测成本 **`-56.6%`**）、选择性 Artifact Offloading、SQLite Checkpoint 崩溃续跑、HITL 人工审批 + 幂等账本（越权写入 **`0`** 次）、AST 隔离 Python 精算沙箱（精确通过率 **`50% → 100%`**）、34 工具标准 **MCP 2.0** 服务、上下文隔离的并行 Subagent 审校（陷阱检出 **`2/6 → 6/6`**），以及基于 `Pass^3` 轨迹归因的失败驱动 Skill 自进化。

> 免责声明：本项目为 AI Agent 与法律知识图谱工程研发项目，不构成正式法律意见。

---

## 核心闭环与系统架构

### 图谱驱动的多轮追问与要件收敛闭环

```mermaid
flowchart LR
    Q["Turn t 口语输入 / 追问<br/>（常缺金额、时间、关键情节或带省略指代）"] --> MEM["多轮案件记忆与状态追踪<br/>confirmed/inferred 事实槽位<br/>topic_shift · case_action · 防漂移改写"]
    MEM --> GATE{"意图门控 + 日期硬过滤<br/>[valid_from, valid_to)"}
    GATE -->|具体罪名 / 行为定性| HG["四层约束分层图谱<br/>主题社区 → 真实类案(14k) → 法条罪名 → 司法解释与要件(657)"]
    GATE -->|总则量刑 / 程序 / 跨法域| MIX["全法域混合召回 + 统一时态单图谱<br/>29,854 法条槽位 · 723 指导案例 · 私域 RBAC 库"]
    HG --> GAP["要件缺口比对 & 证据核验<br/>比对图谱法定要件 vs 已知事实<br/>分离 IRAC 已确认事实 / 待核实事实"]
    MIX --> GAP
    GAP -->|缺决定性事实| ASK["生成精准追问 follow_up_questions<br/>直击定性/转化罪名/量刑分水岭"]
    ASK -.->|下一轮补齐事实| Q
    GAP -->|要件齐备 / 需深加工| RT["独立 Agent Runtime (server/agent_runtime/)<br/>Python 精算沙箱 · 文件探索 · 并行 Subagent<br/>HITL Diff 审批 · 原生 OOXML .docx 交付"]
```

### 工程分层一览

- **多轮对话与知识检索层（`server/`）**：`pipeline.py`（多轮意图/话题漂移/追问与结构化输出）、`chat_store.py`（会话与案件记忆持久化）、`acl_legalgraphrag.py`（四层刑事分层图谱与 73,349 条类型边检索）、`temporal_version_store.py`（72 个零重叠历史版本与日期硬过滤）、`legal_graph.py` / `graph_explorer.py`（统一单图谱与交互式图谱探查）、`case_analysis.py`（IRAC 要素矩阵与类案裁判立场对比）、`enterprise_kb.py`（表格/扫描件版面保真与 4 级密级 × 租户 Pre-Retrieval RBAC 硬隔离）。
- **独立 Agent Runtime 层（`server/agent_runtime/`）**：`engine.py`（SQLite 持久化状态机 / Checkpoint 崩溃续跑 / HITL 挂起审批 / Time-Travel Replay）、`context_manager.py`（KV-Cache 稳定前缀 / 选择性 Artifact Offloading / Pinned 槽位压缩）、`tool_registry.py`（34 工具动态渐进路由 / 幂等账本）、`mcp_server.py`（标准 MCP JSON-RPC 2.0 `stdio` & HTTP）、`sandbox.py`（AST 隔离 Python 沙箱）、`doc_workspace.py`（目录/Grep/精确行读/跨条款 Diff/原生 OOXML Track Changes `.docx`）、`multi_agent.py`（上下文隔离并行 Subagent 编排）、`trace_eval.py`（Span 瀑布图 / `Pass@k` & `Pass^k` / 失败驱动 Skill 自进化）。

---

## 核心实测数据（全部真实模型实跑、脚本可复现）

### 一、真实多轮涉刑对话四臂检索 & 跨厂商 RAGAS 实测（`LexRAG-Criminal-21`：21 组纯刑法 5 轮 = 105 轮，420 次端到端评测）

为贴近真实多轮咨询，选取 `LexRAG` 中连续 5 轮全部属于《刑法》的 21 组真实多轮对话（共 105 轮，其中刑法分则定罪 58 轮、刑法总则量刑/免责 47 轮），固定 `deepseek-chat` 严格基于检索结果作答、`qwen-plus` 跨厂商盲审、`text-embedding-v3` 计算官方 RAGAS 指标（完整结果见 [`eval_report.json`](data/benchmarks/lexrag_criminal_21/eval_report.json) 与 [`ragas_report.json`](data/benchmarks/lexrag_criminal_21/ragas_report.json)）：

| 评测臂 | 全量 105 轮 `Hit@5` | **刑法分则 58 轮** `Hit@1` / `Hit@5` | **分则 58 轮 RAGAS**<br>(`CP` / `CR` / `Faith` / `AR` → 综合) | **首轮口语 21 轮**<br>`Hit@5` / RAGAS / Correctness | **全量 105 轮 RAGAS** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 · 朴素单轮向量 RAG**（不看多轮历史） | 64.8% | 51.7% / 62.1% | 56.2 / 60.1 / 76.3 / 37.5 → **57.5%** | 85.7% / 73.8% / 82.9% | 59.9% |
| **Arm 2 · 多轮保真改写 + 扁平混合 RAG** | 89.5% | 74.1% / 91.4% | 81.5 / 89.4 / 85.2 / 57.7 → **78.5%** | 85.7% / 76.6% / 90.0% | 78.3% |
| **Arm 3 · 纯分层刑事图谱**（仅含分则 102–452） | 51.4% | 74.1% / 93.1% | 81.8 / 92.0 / 89.3 / 55.9 → **79.7%** | 81.0% / 69.5% / 77.1% | 55.2% |
| **Arm 4 · 意图门控路由 + 分层图谱融合（Ours）** | **91.4%** | **81.0% / 94.8%** | **85.2 / 92.8 / 89.8 / 58.9 → 81.7%** | **95.2% / 81.5% / 92.4%** | **79.1%** |

**核心结论**：
1. **多轮历史保真决定下限**：不看历史的单轮 RAG 在多轮追问下 `Hit@5` 跌至 `64.8%`，加入多轮保真改写后跃升至 `89.5%`（`+24.7%`）；
2. **分层图谱显著提升口语定罪精度与忠实度**：在刑法分则 58 轮上，分层图谱将 `Hit@1` 相对强多轮混合基线再推高 **`+6.9%`（`74.1% → 81.0%`）**、RAGAS 忠实度推高 **`+4.6%`（`85.2% → 89.8%`）**，首轮口语 `Hit@5` 达 **`95.2%`（`+9.5%`）**；
3. **意图门控补齐真实多轮的总则盲区**：实测暴露出纯分则图谱无法覆盖真实咨询中 `44.8%` 的刑法总则追问（自首、缓刑、主从犯、正当防卫），加入总则/分则意图门控路由后，总则 `Hit@5` 从 `0.0%` 拉升至 `87.2%`，同时保住分则 `94.8%` 并拿下全量最高分。

---

### 二、多版本日期硬过滤 & 分层图谱结构消融

1. **检索前日期硬过滤（72 个零重叠 `[valid_from, valid_to)` 历史版本 · `FiscalQA-CN` 32 题，报告见 [`eval_report.json`](data/benchmarks/fiscalqa_cn/eval_report.json)）**：
   - 静态现行库：目标历史版本 `Recall@5 = 18.8%`、**错期版本泄露率 `81.2%`**、全要点精确通过率 `31.2%`；
   - **日期硬过滤 + 跨期衔接桥接**：目标版本 `Recall@5 = 100.0%`、**错期泄露率 `0.0%`**、全要点精确通过率提升至 **`81.2%`（`+50.0%`）**。
2. **分层图谱四臂消融（CAIL 四大分则 48 案 / 79 被告人，报告见 [`repro_summary.json`](data/acl2026_repro/repro_run/repro_summary.json)）**：
   - 相对扁平向量 Naive RAG，分层图谱（去逐条 LLM 硬删 Auditor）将罪名 ACC 从 `54.4% → 60.8%`、法条 ACC 从 `54.4% → 63.3%`、法条上下文召回从 `69.8% → 86.5%`，并将脱离检索上下文的越权引法幻觉压至 **`0.0%`（0/79）**；
   - 消融验证逐条 LLM 硬删式 Auditor 会多消耗约 75% 调用、误删 `16.7%` 正确法条并把 4 案剪空诱发 `5.1%` 幻觉，故工程版默认裁剪并替换为零延迟确定性护栏。
3. **公开基准交叉核验**：STARD + LexRAG 跨厂商盲审幻觉率 `5.0%`（跨期 30 题 `3.3%`）；LawBench + LexEval 200 题接入核验链路后均分提升 `+6.57% ~ +6.72%`。

---

### 三、长程办案 Agent Runtime 六大工程支柱实测（`deepseek-chat`，完整报告见 [`benchmark_report.md`](data/benchmarks/agent_harness_eval/benchmark_report.md)）

#### 1. Context Engineering（KV-Cache 稳定前缀 + 选择性 Offloading + 压缩）
| 配置（多步长程与 37KB 修订史检索任务） | 实测 KV-Cache 命中率 | 峰值 Prompt Tokens | Artifact 指针化省字符 | **总费用 (RMB)** |
| :--- | :---: | :---: | :---: | :---: |
| Baseline（每轮动态修改 System Prompt + 无 Offloading） | **0.0%** | 12,107.7 | 0 | ¥0.2290 |
| **Engineered（稳定前缀 + 选择性 Offloading + Pinned 压缩）** | **62.1%** *(全套均 80.5%)* | **6,978.3 (-42.4%)** | **36,891 chars** | **¥0.0995 (-56.6%)** |

> **踩坑复盘**：初版将轻量的目录导航 `doc_list_outline` 也做了 Offloading，导致 Agent 反复 `read_artifact` 触发 `loop_timeout`；改为“导航索引永不 Offload、仅指针化大型批量检索输出”后，兼顾零精度损失与成本腰斩。

#### 2. Durable 状态机 + HITL 写入治理 + 文件探索/Python 沙箱 + 工具路由 + 上下文隔离
| 工程能力维度 | 对照基线 | **Agent Runtime 实测结果** |
| :--- | :--- | :--- |
| **HITL 审批 + 崩溃续跑 + 幂等** | 未设防直写：`2` 次越权写入 | **0 次越权**；Step 1 模拟崩溃无损续跑 `True`；幂等去重 `True`；真实 OOXML `.docx`（`<w:del>/<w:ins>/comments.xml`） |
| **文件式主动探索 + AST Python 沙箱** | 600 字切片 Top-4 RAG + 心算：精确率 **50.0%** | 目录/Grep/行读 + Python 沙箱：精确率 **100.0% (+50.0%)**，原子要点均分 **100.0%** |
| **34 工具动态路由 + 标准 MCP 2.0** | 全量 34 工具注入：`7,015.5` tok/步 | 渐进路由（11 工具）：**`4,404.8` tok/步 (-37.2%)**；标准 MCP 2.0 (`2025-03-26`) 双传输 |
| **2 万字合同 6 陷阱上下文隔离审校** | 单体共享上下文：`33,007` tok，检出 **2/6** | 4 隔离并行 Subagent：峰值 **`8,039` tok (-75.6%)**，检出 **6/6 (100%)**，总费用 **-24.3%** |

#### 3. Trajectory 评测（`Pass@3 / Pass^3`）+ 失败驱动 Skill 自进化 + `LegalAgentBench-12`
| 阶段（6 个无提示真实复合任务 × 3 轮 = 18 轨迹） | `Pass@1` | `Pass@3` | **`Pass^3`（连续 3 次稳过）** | Tool F1 | 冗余步数比 | 旧任务回归率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 进化前（Zero-Skill Baseline） | 61.1% | 83.3% | **33.3%** | 0.506 | 34.6% | — |
| **进化后（从失败轨迹蒸馏 Procedural Skills）** | **77.8% (+16.7%)** | 83.3% | **66.7% (翻倍)** | **0.523** | **28.9% (-5.7%)** | **0.0%** |

- 全套 **`LegalAgentBench-12`** 实测通过率：**`12/12 (100.0%)`**，平均 KV-Cache 命中率 **`80.5%`**。

---

## 四大交互工作台（Live Demo：`http://127.0.0.1:8008`）

| 工作台视图 | 核心能力 | 核心模块 |
| :--- | :--- | :--- |
| **01 · 办案对话** | 多轮案件记忆与事实确认、图谱要件补全与主动追问、日期硬过滤、私域 RBAC 融合、SSE 流式交付与右侧案件面板（IRAC 矩阵/计算/证据/合同/文书） | `server/main.py` · `server/pipeline.py` · `web/app.js` |
| **02 · 企业知识库** | DOCX/MD/CSV 表格与扫描件多模态入库、4 级密级 × 租户 Pre-Retrieval RBAC 硬隔离、版本演化 `v1→v2` 与审计日志 | `server/enterprise_kb.py` · `web/kb-hub.js` |
| **03 · 图谱可视化** | 支持切换**四层刑事图谱**与**全法域统一单图谱**；内置全景星座 / 四泳道分层架构双视图、密度滑块、小地图、双击增量展开与实时案情路径追踪 | `server/graph_explorer.py` · `web/graph-explorer.js` |
| **04 · 评测实验室** | **Agent Harness 6 支柱看板 & 交互实机台**（HITL 审批弹窗、模拟崩溃续跑、Span 瀑布图、`.docx` 导出、MCP 探针）、A/B 对照、批量评测与工具调试 | `server/agent_runtime/*` · `web/agent-harness.js` |

---

## 快速启动与复现

### 1. 安装与配置

```bash
git clone https://github.com/Xqqqskye/legal-rag-experiment-platform.git
cd legal-rag-experiment-platform
pip install -r requirements.txt
cp .env.example .env
```

在 `.env` 中配置 `DASHSCOPE_API_KEY`（Qwen / Embedding / Rerank）与 `DEEPSEEK_API_KEY`（Agent Runtime / 跨厂商盲审）。

### 2. 启动工作台与标准 MCP Server

```bash
# 启动 Web 工作台与全套 API（默认 http://127.0.0.1:8008，含 POST /api/mcp）
python -m server.main

# 或以标准 MCP stdio 模式启动（可直接接入 Claude Desktop / Cursor 等客户端）
python -m server.agent_runtime.mcp_server
```

### 3. 运行离线回归测试与基准脚本

```bash
# 全量离线自动化测试（74 项 Python + 3 项前端 Node 测试）
python -m unittest discover -s tests -v
node --test tests/test_api_client.cjs

# 复现 LexRAG 纯刑法 21 组（105 轮）四臂多轮检索与跨厂商 RAGAS 评测
python scripts/eval_lexrag_criminal_21.py
python scripts/eval_lexrag_21_ragas.py

# 复现六大支柱 Agent Harness 评测
python scripts/run_agent_harness_benchmarks.py --provider deepseek --workers 4

# 复现多版本日期硬过滤评测
python scripts/run_fiscalqa_conditions.py
```

---

## 仓库目录结构

| 路径 | 职责 |
| :--- | :--- |
| `server/` | 多轮对话与图谱检索核心：`main.py`、`pipeline.py`、`chat_store.py`、`acl_legalgraphrag.py`、`graph_explorer.py`、`legal_graph.py`、`temporal_version_store.py`、`case_analysis.py`、`enterprise_kb.py`、`qwen37_retrieval.py`、`legal_tools.py`、`calculators.py`、`documents.py` |
| `server/agent_runtime/` | 独立 Agent Runtime：`engine.py`、`context_manager.py`、`tool_registry.py`、`mcp_server.py`、`sandbox.py`、`doc_workspace.py`、`multi_agent.py`、`trace_eval.py` |
| `web/` | 4 标签前端工作台（`index.html` / `app.js` / `kb-hub.js` / `graph-explorer.js` / `agent-harness.js` / `styles.css`） |
| `scripts/` | 索引构建与多轮检索 / Agent Runtime / 时态过滤实测脚本 |
| `data/benchmarks/` | `lexrag_criminal_21/`、`agent_harness_eval/`、`fiscalqa_cn/` 实测报告与数据 |
| `tests/` | 74 项 Python 单元测试 + 3 项前端 API 测试 |

---

## 参考与致谢（References & Acknowledgments）

本项目在分层图谱建模、时态法规过滤、核验机制与多轮评测协议方面参考了以下开源工作与公开语料：
- 分层法律图谱思想与刑事实验语料参考：*LegalGraphRAG* (`XMUDeepLIT/LegalGraphRAG`, ACL 2026)
- 时态多版本评测协议参考：*FiscalQA Pro* (`arXiv:2608.09393`) 与 *Asking For An Old Friend* (ICAIL 2026)
- 专职工具与探索-核验思路参考：*LawThinker* (`RUC-NLPIR/LawThinker-agent`, `arXiv:2602.12056`)
- RAG 评测指标体系参考：*RAGAS* (Es et al., EACL 2024)
- 上游中文法规与公开基准致谢：`chinese-law-corpus`、`CSHaitao/LexRAG`、`oneal2000/STARD`、`CAIL`
