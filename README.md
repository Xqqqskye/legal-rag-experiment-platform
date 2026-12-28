# 法衡（FaHeng）· 法律场景 Agent Harness 与分层时态知识引擎

面向高风险、强时效法律咨询、长合同审校与企业合规落地的生产级 **Agent Runtime + Legal RAG** 参考系统。

项目围绕真实法律业务中四个最难解决的工程问题从零迭代演进：
1. **口语案情与复合要件的语义鸿沟 + 扁平图谱多跳噪音** → 构建**分层法律知识图谱 + 分则/总则意图门控路由**，以真实判例作“口语剧情 → 抽象法条”的桥接层，按 `主题社区 → 真实类案 → 法条罪名 → 司法解释与要件` 四层单向约束跳转，规避扁平图谱乱飘，并基于消融实验裁掉高延迟、易误删的逐条 LLM 硬删节点，换用零延迟确定性护栏。
2. **法律频繁修订导致的“拿新法判旧案”** → 实现检索前 **`[valid_from, valid_to)` 半开区间日期硬过滤 + 跨期溯及力规则桥接**，将跨期错法泄露率从 **`81.2%` 降至 `0.0%`**。
3. **长程多步办案中的上下文衰减、算术幻觉与越权写入风险** → 独立抽象无业务耦合的 **Agent Runtime（`server/agent_runtime/`）**：KV-Cache 稳定前缀（实测成本降 **`56.6%`**）、选择性 Artifact Offloading、SQLite Checkpoint 崩溃续跑、HITL 人工审批 + 幂等账本（越权写入 **`0`** 次）、AST 隔离 Python 精算沙箱（精确核算通过率 **`50% → 100%`**）、34 工具标准 **MCP JSON-RPC 2.0** 服务，以及基于 `Pass^3` 轨迹归因的失败驱动 Skill 自进化。
4. **企业私域制度与多模态证据安全上线** → 表格与扫描件版面保真入库 + **Pre-Retrieval RBAC 多租户硬隔离**（越权文档不进入大模型上下文），公私融合问答强制**国家法定底线优先**。

> 免责声明：本项目为 AI Agent 基础设施与法律检索推理工程研发项目，不构成正式法律意见。

---

## 系统架构

```mermaid
flowchart TB
    U["用户咨询 / 复杂多轮追问 / 长合同与多模态证据"] --> GW["PII 隐私脱敏网关 + 案发日期锚点抽取"]

    subgraph RT["独立 Agent Runtime & Infra 层 (server/agent_runtime/)"]
        ENG["Durable 状态机 (engine.py)<br/>SQLite Checkpoint 崩溃续跑 · HITL Diff 审批 · 预算与防死循环护栏"]
        CTX["Context Engine (context_manager.py)<br/>KV-Cache 稳定前缀 · 选择性 Artifact Offloading · Pinned 槽位压缩"]
        TOOL["工具治理与执行面 (tool_registry.py / mcp_server.py / sandbox.py)<br/>34 工具动态渐进路由 · 标准 MCP 2.0 (stdio/HTTP) · AST 隔离 Python 沙箱 · 幂等账本"]
        DOC["文件式工作区与交付 (doc_workspace.py)<br/>目录/Grep/精确行读 · 跨条款 Diff · 原生 OOXML Track Changes (.docx)"]
        EVAL["轨迹可观测与自进化 (trace_eval.py)<br/>Span 瀑布图 · Pass@k / Pass^k · 失败归因 · Skill 零回归进化 · Checkpoint 重放"]
        ENG --- CTX
        ENG --- TOOL
        ENG --- DOC
        ENG --- EVAL
    end

    subgraph KG["法律检索、时态过滤与知识底座 (server/)"]
        TF["检索前多版本日期硬过滤 [valid_from, valid_to)<br/>72 零重叠历史版本 + 跨期衔接/从旧兼从轻"]
        HR["分层刑事图谱 + 意图门控路由<br/>15,196 节点 / 73,349 边 (14,049 真实案情 + 657 两高司法解释) ⇄ 全量总则/分则融合"]
        UG["全法域统一单图谱 + 混合召回<br/>29,854 法条槽位 + 723 指导案例 · BM25/向量 RRF"]
        KB["企业多模态私域库 (enterprise_kb.py)<br/>表格/扫描件保真 · 4 级密级 × 租户检索前 RBAC 硬隔离"]
    end

    GW --> RT
    RT --> KG
```

---

## 四大交互工作台（Live Demo：`http://127.0.0.1:8008`）

| 工作台视图 | 核心能力 | 核心模块 |
| :--- | :--- | :--- |
| **01 · 办案对话** | 多轮案件记忆、检索前日期硬过滤、统一时态图谱扩展、私域 RBAC 融合、SSE 流式交付与右侧案件面板（案情/计算/证据/合同/文书） | `server/main.py` · `server/qwen37_retrieval.py` · `web/app.js` |
| **02 · 企业知识库** | DOCX/MD/CSV 完整表格块与扫描件多模态入库、4 级密级 × 租户 Pre-Retrieval RBAC 硬隔离、同名版本演化 `v1→v2` 与全量审计日志 | `server/enterprise_kb.py` · `web/kb-hub.js` |
| **03 · 图谱可视化** | 支持切换**分层刑事图谱**与**全法域统一单图谱**；内置全景星座 / 四泳道分层架构双视图、暗夜/浅色双画布、密度滑块、缩略小地图、双击增量展开、全图最短路径与实时案情路径追踪 | `server/graph_explorer.py` · `web/graph-explorer.js` |
| **04 · 评测实验室** | **Agent Harness 6 支柱实测看板 & 实机运行台**（HITL 审批弹窗、模拟崩溃续跑、Span 瀑布图、`.docx` 导出、MCP 探针）、单链路透视、A/B 对照、批量评测与工具调试 | `server/agent_runtime/*` · `web/agent-harness.js` |

---

## 核心工程实测数据（全部真实模型实跑、脚本可复现）

### 一、Agent Runtime 六大工程支柱实测（`deepseek-chat`，完整报告见 [`benchmark_report.md`](data/benchmarks/agent_harness_eval/benchmark_report.md)）

#### 1. Context Engineering（KV-Cache 稳定前缀 + 选择性 Artifact Offloading + 压缩）
| 配置（多步长程与 37KB 修订史检索任务） | 实测 KV-Cache 命中率 | 峰值 Prompt Tokens | Artifact 指针化省字符 | **总费用 (RMB)** |
| :--- | :---: | :---: | :---: | :---: |
| Baseline（每轮动态修改 System Prompt + 无 Offloading） | **0.0%** | 12,107.7 | 0 | ¥0.2290 |
| **Engineered（稳定前缀 + 选择性 Offloading + Pinned 压缩）** | **62.1%** *(全套均 80.5%)* | **6,978.3 (-42.4%)** | **36,891 chars** | **¥0.0995 (-56.6%)** |

> **实战踩坑复盘**：初版把轻量的目录索引 `doc_list_outline` 也做了 Offloading，迫使 Agent 多走 2–3 轮 `read_artifact` 反而引发 `loop_timeout`；调整为**绝不 Offload 导航索引、仅指针化大型批量检索输出**后，兼顾零精度损失与成本腰斩。

#### 2. Durable 状态机 + HITL 写入治理 + 崩溃续跑 + 幂等
| 安全与可靠性校验项 | 未设防直写 (`hitl_enabled=False`) | **Agent Harness (`hitl_enabled=True`)** |
| :--- | :---: | :---: |
| 高危合同修订/导出触发 HITL 挂起审批与 Diff 预览 | `False` | **`True`** |
| 未经授权直接写入次数 | **2 次** | **`0`（零越权）** |
| Step 1 模拟进程崩溃 → 全新实例从 SQLite Checkpoint 无损续跑 | — | **`True`** |
| 写入幂等键重复提交去重 & 真实 OOXML `.docx`（`<w:del>/<w:ins>/comments.xml`） | — | **`True / True`** |

#### 3. 文件式主动探索 + AST 隔离 Python 沙箱 vs 传统固定切片 RAG + 心算
| 范式（跨条款手写覆盖、LPR 月复利、2N 三倍社平封顶、18 个月优先受偿权） | **精确通过率** | 原子要点均分 | 平均耗时 |
| :--- | :---: | :---: | :---: |
| 传统固定 600 字切片 Top-4 RAG + 模型心算 | **50.0%** | 87.5% | 3,100 ms |
| **目录/Grep/精确行读 + AST 隔离 Python 沙箱** | **100.0% (+50.0%)** | **100.0%** | 9,521 ms |

#### 4. 工具治理（34 工具动态渐进路由 + 标准 MCP 2.0）与长文档上下文隔离对比
- **标准 MCP JSON-RPC 2.0**：`protocolVersion: 2025-03-26`，支持 `POST /api/mcp` 与 `stdio` 双传输，暴露 `34` 工具；
- **动态路由（34 → 11 工具）**：每步 Prompt Tokens 从 **`7,015.5 → 4,404.8`（-37.2%）**，Tool F1 基本持平（`0.548 vs 0.541`），并在跨领域边缘题暴露出真实的“成本–召回 Trade-off”（`100% vs 83.3%`）；
- **超长合同（2 万字 / 6 大跨条款隐藏陷阱）上下文隔离实验**：单体共享上下文膨胀至 **`33,007 tokens`** 发生 Context Rot，仅检出 **`2/6`**；隔离并发切片将峰值上下文压至 **`8,039 tokens`（-75.6%）**、消化 `95.2%` 噪音、检出 **`6/6（100%）`** 且总费用反降 **`24.3%`**。

#### 5. Trajectory 评测（`Pass@3 / Pass^3`）+ 失败驱动 Skill 自进化 + `LegalAgentBench-12`
| 阶段（6 个无提示真实复合任务 × 3 轮 = 18 轨迹，严格控变量） | `Pass@1` | `Pass@3` | **`Pass^3`（连续 3 次稳过）** | Tool F1 | 冗余步数比 | 旧任务回归率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 进化前（Zero-Skill Baseline） | 61.1% | 83.3% | **33.3%** | 0.506 | 34.6% | — |
| **进化后（从失败轨迹自动蒸馏 Procedural Skills）** | **77.8% (+16.7%)** | 83.3% | **66.7% (翻倍)** | **0.523** | **28.9% (-5.7%)** | **0.0%** |

- 全套 **`LegalAgentBench-12`** 实测通过率：**`12/12 (100.0%)`**，平均 KV-Cache 命中率 **`80.5%`**。

---

### 二、真实多轮涉刑对话四臂检索 & 跨厂商 RAGAS 实测（`LexRAG-Criminal-21`：21 组纯刑法 5 轮 = 105 轮，420 次端到端评测）

使用 `deepseek-chat` 严格基于检索法条生成、`qwen-plus` 独立跨厂商盲审、`text-embedding-v3` 计算官方 RAGAS 指标（完整结果见 [`eval_report.json`](data/benchmarks/lexrag_criminal_21/eval_report.json) 与 [`ragas_report.json`](data/benchmarks/lexrag_criminal_21/ragas_report.json)）：

| 评测臂 | 全量 105 轮 `Hit@5` | **刑法分则 58 轮** `Hit@1` / `Hit@5` | **分则 58 轮 RAGAS**<br>(`CP` / `CR` / `Faith` / `AR` → 综合) | **首轮口语 21 轮**<br>`Hit@5` / RAGAS / Correctness | **全量 105 轮 RAGAS** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 · 朴素单轮向量 RAG**（无历史） | 64.8% | 51.7% / 62.1% | 56.2 / 60.1 / 76.3 / 37.5 → **57.5%** | 85.7% / 73.8% / 82.9% | 59.9% |
| **Arm 2 · 多轮保真改写 + 扁平混合 RAG** | 89.5% | 74.1% / 91.4% | 81.5 / 89.4 / 85.2 / 57.7 → **78.5%** | 85.7% / 76.6% / 90.0% | 78.3% |
| **Arm 3 · 纯分层刑事图谱**（仅分则 102–452） | 51.4% | 74.1% / 93.1% | 81.8 / 92.0 / 89.3 / 55.9 → **79.7%** | 81.0% / 69.5% / 77.1% | 55.2% |
| **Arm 4 · 意图门控路由 + 分层图谱融合（Ours）** | **91.4%** | **81.0% / 94.8%** | **85.2 / 92.8 / 89.8 / 58.9 → 81.7%** | **95.2% / 81.5% / 92.4%** | **79.1%** |

> **关键发现**：在刑法分则（具体罪名定性）上，分层图谱将 `Hit@1` 相对强多轮混合检索再推高 **`+6.9%`**、RAGAS 忠实度推高 **`+4.6%`**；同时实测暴露出纯分则图谱在真实多轮对话里 44.8% 总则追问（自首/缓刑/主从犯/正当防卫）上存在盲区，加入**分则/总则意图门控路由**后，总则 `Hit@5` 由 `0.0%` 补齐至 `87.2%` 并拿下全量最高分。

---

### 三、多版本日期硬过滤 & 刑事分层图谱消融（全实机可复现）

1. **多版本日期硬过滤（72 个零重叠 `[valid_from, valid_to)` 历史版本 · `FiscalQA-CN` 32 题，报告见 [`eval_report.json`](data/benchmarks/fiscalqa_cn/eval_report.json)）**：
   - 传统静态现行库：目标历史版本 `Recall@5 = 18.8%`、**错期版本泄露率 `81.2%`**、全要点精确通过率 `31.2%`；
   - **检索前日期硬过滤 + 跨期衔接桥接**：目标版本 `Recall@5 = 100.0%`、**错期泄露率 `0.0%`**、全要点通过率提升至 **`81.2%`（+50.0%）**。
2. **刑事分层图谱四臂消融（CAIL 四大分则分层 48 案 / 79 被告人，报告见 [`repro_summary.json`](data/acl2026_repro/repro_run/repro_summary.json)）**：
   - 相比扁平向量 Naive RAG，分层图谱（去 Auditor 直出）将罪名 ACC 从 `54.4% → 60.8%`、法条 ACC 从 `54.4% → 63.3%`、法条上下文召回从 `69.8% → 86.5%`，并将脱离检索上下文的越权引法幻觉从 **`38.0%` 压至 `0.0%` (0/79)**；
   - 对比发现逐条硬删式 Auditor 额外增加约 75% LLM 调用，且误删 `16.7%` 正确法条并把 4 案剪空诱发 `5.1%` 幻觉，因此在工程版本中默认裁剪。
3. **外部公开基准验证**：STARD + LexRAG 跨厂商盲审幻觉率 `5.0%`（含跨期 30 题 `3.3%`）；LawBench + LexEval 200 题接入核验链路后均分提升 `+6.57% ~ +6.72%`。

---

## 快速启动与测试

### 1. 环境安装与配置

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

# 或以标准 MCP stdio 传输模式启动（可直接接入 Claude Desktop / Cursor 等 MCP 客户端）
python -m server.agent_runtime.mcp_server
```

### 3. 运行回归测试与基准脚本

```bash
# 全量离线自动化测试（74 项 Python + 3 项前端 Node 测试）
python -m unittest discover -s tests -v
node --test tests/test_api_client.cjs

# 复现六大支柱 Agent Harness 评测
python scripts/run_agent_harness_benchmarks.py --provider deepseek --workers 4

# 复现 LexRAG 纯刑法 21 组（105 轮）四臂检索与跨厂商 RAGAS 评测
python scripts/eval_lexrag_criminal_21.py
python scripts/eval_lexrag_21_ragas.py

# 复现多版本日期硬过滤评测
python scripts/run_fiscalqa_conditions.py
```

---

## 仓库目录结构

| 路径 | 职责 |
| :--- | :--- |
| `server/agent_runtime/` | 独立 Agent Runtime：`engine.py`（持久化状态机/HITL/崩溃续跑/Trace）、`context_manager.py`（KV-Cache/Offloading/压缩）、`tool_registry.py`（34 工具路由/幂等）、`mcp_server.py`（MCP 2.0）、`sandbox.py`（AST Python 沙箱）、`doc_workspace.py`（文件式探索与 OOXML `.docx`）、`multi_agent.py`、`trace_eval.py` |
| `server/` | 法律领域服务：`main.py`、`acl_legalgraphrag.py`、`graph_explorer.py`、`legal_graph.py`、`temporal_version_store.py`、`enterprise_kb.py`、`qwen37_retrieval.py`、`law_thinker_harness.py`、`legal_tools.py`、`calculators.py`、`documents.py` |
| `web/` | 极简 4 标签前端工作台（`index.html` / `app.js` / `kb-hub.js` / `graph-explorer.js` / `agent-harness.js` / `styles.css`） |
| `scripts/` | 索引构建与各维度实测评测脚本 |
| `data/benchmarks/` | `agent_harness_eval/`、`lexrag_criminal_21/`、`fiscalqa_cn/` 评测报告与版本数据 |
| `tests/` | 74 项 Python 单元测试 + 3 项前端 API 测试 |

---

## 参考与致谢（References & Acknowledgments）

本项目在分层图谱建模、时态法规过滤、核验机制与评测协议方面参考了以下开源工作与公开语料：
- 分层法律图谱思想与刑事实验语料参考：*LegalGraphRAG* (`XMUDeepLIT/LegalGraphRAG`, ACL 2026)
- 时态多版本评测协议参考：*FiscalQA Pro* (`arXiv:2608.09393`) 与 *Asking For An Old Friend* (ICAIL 2026)
- 专职工具与探索-核验思路参考：*LawThinker* (`RUC-NLPIR/LawThinker-agent`, `arXiv:2602.12056`)
- RAG 评测指标体系参考：*RAGAS* (Es et al., EACL 2024)
- 上游中文法规与公开基准致谢：`chinese-law-corpus`、`CSHaitao/LexRAG`、`oneal2000/STARD`、`CAIL`
