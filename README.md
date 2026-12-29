# Graph-Guided Multi-Turn Legal Agent

**基于四层法律知识图谱驱动的多轮主动追问、要件缺口收敛与生产级 Agent 运行时平台**

真实法律咨询极少是一问一答：当事人在第一轮往往只抛出零散、避重就轻的口语剧情（缺金额、缺主体性质、缺暴力抗拒/资金去向/自首退赔等决定性事实），随后又围绕量刑、共犯、免责或新旧法衔接连续追问 3–5 轮。如果直接做传统单轮 RAG，要么在事实残缺时把易混罪名判错（实测首轮直判罪名准确率仅 **`60.0%`**），要么在后几轮追问中因省略指代和总则/分则切换丢失前情（单轮向量 `Hit@5` 跌至 **`59.5%`**）。

本项目打通了从**“图谱驱动主动反问（Agent → User）”**、**“多轮连续追问双通道检索（User → Agent）”**到**“长程办案独立 Agent Runtime”**的完整工程闭环：

1. **四层图谱驱动的主动追问与要件收敛（`server/graph_clarifier.py`）**
   - 以 `主题社区（61） → 真实裁判类案（14,047） → 刑法法条与易混转化罪名 → 法定构成要件清单（judge_dep）+ 两高司法解释数额/情节标准（657 条）` 四层单向约束图谱为底座；
   - 首轮用真实类案跨越“口语叙事 ↔ 抽象法条”语义鸿沟并展开 1-hop 易混/转化候选罪名簇（如 *盗窃 264 vs 转化型抢劫 269*、*非吸 176 vs 集资诈骗 192*、*职务侵占 271 vs 贪污 382*、*走私共犯 153/156 vs 掩隐 312*），自动剔除 `unlikely` 边缘干扰罪名并跨轮锁定候选假设（Pinned Hypotheses）；
   - 按**“定性分水岭 → 两高司法解释硬指标 → 刑法总则必查量刑槽位（自首/主从犯/退赔谅解）”**计算缺失要件信息增益，生成精准口语反问并在前端实时渲染「竞争罪名与待核实要件卡片」。在 30 案真实判决双层事实评测集上，将**隐藏关键事实挖出率从自由反问的 `68.2%` 提升至 `86.2%`（`+18.0%`）**，**最终罪名准确率从不追问的 `60.0%` / 自由反问的 `80.0%` 提升至 `90.0%`**。
2. **多轮保真改写 + 总则/分则双通道意图门控路由（`server/criminal_hierar_graph.py` · `server/pipeline.py`）**
   - 追踪多轮 `topic_shift` 与 `case_action` 并结合余弦防漂移门控保留前情；针对真实多轮刑事咨询中“分则定罪（第 102–452 条）”与“总则量刑/阻却（第 1–101 条：自首/缓刑/累犯/主从犯/正当防卫）”高频交错的特点，设计双通道门控路由，在 `LexRAG-Criminal-21`（105 轮 / 420 次跨厂商 RAGAS 盲审）中实现**全量、首轮、追问轮（Turn 2–5）与分则定罪全维度第一**（全量 `Hit@1 66.7% / Hit@5 91.4% / RAGAS 79.5% / 忠实度 93.4%`）。
3. **案发日期锚定与检索前多版本硬过滤（`server/temporal_version_store.py`）**
   - 检索前按 `[valid_from, valid_to)` 半开区间裁切 72 个零重叠历史版本并桥接跨期溯及力规则，将错期版本泄露率从 **`81.2%` 降至 `0.0%`**。
4. **无业务耦合的独立 Agent Runtime（`server/agent_runtime/`）与企业多模态 RBAC（`server/enterprise_kb.py`）**
   - KV-Cache 稳定前缀（实测降本 **`56.6%`**）、选择性 Artifact Offloading、SQLite Checkpoint 崩溃续跑、HITL Diff 审批 + 幂等账本（越权写入 **`0`** 次）、AST 隔离 Python 精算沙箱（精确核算 **`50% → 100%`**）、34 工具标准 **MCP 2.0** 服务、4 隔离并行 Subagent 长合同审校（陷阱检出 **`2/6 → 6/6`**）、`Pass^3` 失败驱动 Skill 自进化，以及 4 级密级 × 租户 Pre-Retrieval RBAC 硬隔离。

> 免责声明：本项目为 AI Agent 运行时与法律知识图谱工程研发项目，不构成正式法律意见。

---

## 架构设计：单主控状态化 Agent + 显式「暂缓定论 / 图谱追问决策模块」

系统**不把“解析、追问、检索、审核”拆成冗余的高延迟串行多角色流水线**，而是采用**单主控状态化 Legal Agent + 显式图谱拒答/追问决策模块（Graph-Guided Abstention & Clarification Module）**：
- 在同一主控 Agent 内，**“暂缓定论并发起追问（`abstain_and_clarify`）”** 与 **“深度核验并交付结论/工具执行（`commit_and_execute`）”** 是由图谱要件完备度驱动的两个显式决策分支；
- 仅当输入为几万字超长合同等单上下文会发生注意力稀释（Context Rot）的重负载审校任务时，主控 Agent 才在 Runtime 层按需并发拉起上下文隔离的切片 Subagent。

```mermaid
flowchart LR
    Q["Turn t 当事人口语陈述 / 连续追问"] --> AGENT

    subgraph AGENT["单主控状态化 Legal Agent（统一维护结构化案件记忆 CaseMemory）"]
        MEM["多轮案件记忆与状态追踪<br/>confirmed/inferred 事实槽位 · pinned_article_ids · 防漂移改写"]
        GATE{"总则/分则双通道门控<br/>+ 日期硬过滤 [valid_from, valid_to)"}
        HG["四层刑事要件图谱 (15,196 节点 / 73,349 边)<br/>主题社区(61) → 真实类案(14k) → 竞争罪名 → 要件清单 + 两高解释(657)"]
        MIX["全法域混合召回 + 统一时态单图谱<br/>刑法总则 1-101 · 29,854 法条槽位 · 企业多模态 RBAC 库"]
        DEC{"显式拒答/追问决策模块<br/>(graph_clarifier.py)<br/>Abstain-or-Commit Gate"}
        MEM --> GATE
        GATE -->|分则定罪 / 易混辨析| HG --> DEC
        GATE -->|总则量刑 / 跨法域| MIX --> DEC
    end

    DEC -->|"abstain_and_clarify<br/>（关键定性要件未决 · 跳过重型核验与沙箱）"| ASK["条件式边界提示 + 1~2 项高信息增益追问<br/>直击易混罪名分水岭 & 司法解释数额档位"]
    ASK -.->|下一轮补齐事实| Q
    DEC -->|"commit_and_execute<br/>（核心要件已收敛 / 明确执行请求）"| RT["深度证据核验 & 独立 Agent Runtime<br/>Python 精算沙箱 · 文件探索 · HITL 审批 · OOXML .docx<br/>（仅超长合同按需并发拉起隔离切片 Subagent）"]
```

---

## 核心工程实测数据（全部真实模型实跑、脚本可复现）

### 一、图谱 × 主动追问 `2×2` 正交消融评测（Agent → User，`ProactiveClarifyBench-30`：30 案 × 4 臂 = 120 条轨迹）

采用双层事实协议构建 30 个真实刑事判决咨询案（5 案 `DLawBench-CN` 刑事子集 + 25 案 `CAIL` 十大易混/转化罪名真实法院判决；首轮仅给当事人避重就轻的口语 `opening`，4–5 项决定性事实隐藏在 `qwen-plus` 当事人模拟器中，**严格执行“只答所问”门控与原判例节点 Leave-One-Out 屏蔽**，固定 `deepseek-chat` 为被测律师、`qwen-plus` 跨厂商盲审，追问预算均为 `2 轮 × 每轮最多 2 问`；完整报告见 [`eval_report.md`](data/benchmarks/proactive_clarify_30/eval_report.md) 与 [`eval_report.json`](data/benchmarks/proactive_clarify_30/eval_report.json)）：

| 评测臂（`图谱 × 主动追问` 2×2 正交消融） | **隐藏关键事实挖出率** | **单问有效命中率** | **最终罪名精确率** | 核心法条命中率 | 全法条召回率 | **跨厂商盲审意见分** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1a · 扁平 RAG 单轮直判**（无图谱 · 不追问） | 0.0% | 0.0% | **60.0%** | 70.0% | 57.8% | 60.2 |
| **Arm 1b · 纯四层图谱单轮直判**（有图谱 · 不追问） | 0.0% | 0.0% | **63.3% (+3.3%)** | 76.7% | 67.2% | 60.3 |
| **Arm 2 · 扁平 RAG + 大模型自由追问**（无图谱 · 有追问） | 68.2% | 71.4% | **80.0% (+20.0%)** | 83.3% | 69.7% | 67.8 |
| **Arm 3 · 四层图谱 + 要件缺口驱动追问（Ours）** | **86.2% (+18.0%)** | **88.3% (+16.9%)** | **90.0% (+26.7% vs 纯图谱)** | **90.0%** | **78.1%** | **71.5 (+11.2 vs 纯图谱)** |

> **核心消融发现（为什么纯图谱不够、必须图谱+追问协同）**：
> - **纯图谱不追问（Arm 1b）** 虽然把法条召回率从 `57.8%` 拉高到 `67.2%`（成功把易混候选罪名法条都召回进上下文），但因当事人首轮隐瞒了决定性事实（如是否当场动武抗拒、国企公务还是民企职务、资金经营亏损还是赌博挥霍），模型只能在候选罪名间盲猜，定罪准确率仅微升 `+3.3%`（`60.0% → 63.3%`）；
> - **一旦将图谱召回的竞争罪名与构成要件转化为追问导航仪（Arm 3）**，配合 `unlikely` 边缘罪名剪枝、分则/总则双阶段槽位约束与跨轮候选假设锁定（Pinned Hypotheses），隐藏关键事实挖出率达 **`86.2%`**，定罪准确率相对纯图谱暴涨 **`+26.7%`（`63.3% → 90.0%`）**，呈现显著的 `1 + 1 > 2` 协同增益（单加图谱 `+3.3%`，单加自由追问 `+20.0%`，二者耦合 **`+30.0%`**）。

---

### 二、真实多轮连续追问四臂检索 & 跨厂商 RAGAS 实测（User → Agent，`LexRAG-Criminal-21`：105 轮 / 420 次评测）

在 `LexRAG` 连续 5 轮纯《刑法》真实多轮对话集（21 组 = 105 轮，含刑法分则定罪 58 轮、刑法总则量刑/阻却追问 47 轮）上，固定 `deepseek-chat` 基于检索法条生成、`qwen-plus` 跨厂商盲审、`text-embedding-v3` 计算官方 RAGAS 指标（完整结果见 [`eval_report.json`](data/benchmarks/lexrag_criminal_21/eval_report.json) 与 [`ragas_report.json`](data/benchmarks/lexrag_criminal_21/ragas_report.json)）：

| 评测臂 | **全量 105 轮**<br>`Hit@1` / `Hit@5` / RAGAS / 忠实度 | **首轮口语（21 轮）**<br>`Hit@1` / `Hit@5` / RAGAS / 正确率 | **追问轮 Turn 2–5（84 轮）**<br>`Hit@1` / `Hit@5` / RAGAS / 忠实度 | **刑法分则（58 轮）**<br>`Hit@1` / `Hit@5` / RAGAS / 忠实度 |
| :--- | :---: | :---: | :---: | :---: |
| **Arm 1 · 朴素单轮向量 RAG**（无历史） | 47.6% / 64.8% / 59.9% / 82.8% | 71.4% / 85.7% / 73.8% / 82.9% | 41.7% / 59.5% / 56.4% / 81.3% | 51.7% / 62.1% / 57.5% / 76.3% |
| **Arm 2 · 多轮保真改写 + 扁平混合 RAG** | 63.8% / 89.5% / 78.3% / 90.0% | 71.4% / 85.7% / 76.6% / 90.0% | 61.9% / 90.5% / 78.8% / 90.1% | 74.1% / 91.4% / 78.5% / 85.2% |
| **Arm 3 · 纯四层刑事图谱**（仅含分则） | 40.9% / 51.4% / 55.2% / 92.9% | 57.1% / 81.0% / 69.5% / 77.1% | 36.9% / 44.0% / 51.7% / 93.5% | 74.1% / 93.1% / 79.7% / 89.3% |
| **Arm 4 · 双通道意图门控 + 图谱融合（Ours）** | **66.7% / 91.4% / 79.5% / 93.4%** | **76.2% / 95.2% / 79.8% / 91.4%** | **64.3% / 90.5% / 79.4% / 93.9%** | **81.0% / 94.8% / 81.0% / 90.6%** |

- **双通道门控价值**：消除了分则图谱在总则追问轮（自首、缓刑、累犯、主从犯、正当防卫）对 Top-1 排位的挤占，使总则 `Hit@5` 从纯图谱的 `0.0%` 恢复至 `87.2%`（忠实度 `96.9%`），同时将分则定罪 `Hit@1` 相对强多轮扁平混合基线推高 **`+6.9%`（`74.1% → 81.0%`）**、忠实度推高 **`+5.4%`**。

---

### 三、多版本日期硬过滤 & 四层图谱结构消融

1. **检索前日期硬过滤（72 个零重叠 `[valid_from, valid_to)` 历史版本 · `FiscalQA-CN` 32 题，报告见 [`eval_report.json`](data/benchmarks/fiscalqa_cn/eval_report.json)）**：
   - 静态现行库：目标历史版本 `Recall@5 = 18.8%`、**错期版本泄露率 `81.2%`**、全要点精确通过率 `31.2%`；
   - **日期硬过滤 + 跨期衔接桥接**：目标版本 `Recall@5 = 100.0%`、**错期泄露率 `0.0%`**、全要点精确通过率提升至 **`81.2%`（`+50.0%`）**。
2. **四层刑事图谱结构消融（CAIL 四大分则 48 案 / 79 被告人，报告见 [`repro_summary.json`](data/criminal_graph_bench/repro_run/repro_summary.json)）**：
   - 相对扁平向量 Naive RAG，四层图谱直出链路将罪名 ACC 从 `54.4% → 60.8%`、法条 ACC 从 `54.4% → 63.3%`、法条召回从 `69.8% → 86.5%`，并将脱离检索上下文的越权引法幻觉从 **`38.0%` 压至 `0.0%`（0/79）**；同时消融验证逐条 LLM 硬删式 Auditor 会误删 `16.7%` 正确法条并额外增加约 75% 调用，故生产链路默认裁剪。

---

### 四、长程办案独立 Agent Runtime 六大工程支柱实测（`deepseek-chat`，报告见 [`benchmark_report.md`](data/benchmarks/agent_harness_eval/benchmark_report.md)）

| 工程能力维度 | 对照基线 | **Agent Runtime (`server/agent_runtime/`) 实测结果** |
| :--- | :--- | :--- |
| **1. Context Engineering** | 动态改前缀 + 无 Offloading：缓存命中 **`0.0%`**，费用 `¥0.2290` | 稳定前缀 + 选择性 Offloading（省 `36,891` chars）：命中 **`62.1%`**（全套均 `80.5%`），费用 **`¥0.0995 (-56.6%)`** |
| **2. Durable 状态机 & HITL** | 未设防直写：`2` 次越权写入 | **0 次越权**；Step 1 模拟崩溃 SQLite 无损续跑 `True`；幂等账本 `True`；原生 OOXML `.docx` 修订批注导出 |
| **3. 文件探索 + Python 沙箱** | 600 字切片 Top-4 RAG + 心算：精确通过率 **`50.0%`** | 目录/Grep/行读 + AST 隔离 Python 沙箱：精确通过率 **`100.0% (+50.0%)`** |
| **4. 34 工具路由 + MCP 2.0** | 全量 34 工具注入：`7,015.5` tok/步 | 动态渐进路由（11 工具）：**`4,404.8` tok/步 (-37.2%)**；标准 MCP JSON-RPC 2.0 (`2025-03-26`) 双传输 |
| **5. 2 万字合同上下文隔离** | 单体共享上下文：峰值 `33,007` tok，仅检出 **`2/6`** 陷阱 | 4 隔离并行 Subagent：峰值 **`8,039` tok (-75.6%)**，检出 **`6/6 (100%)`**，总费用 **`-24.3%`** |
| **6. Trajectory 评测 & 自进化** | Zero-Skill 基线：`Pass@1 61.1%`，**`Pass^3 33.3%`** | 失败轨迹自动蒸馏 Skill：`Pass@1` **`77.8% (+16.7%)`**，**`Pass^3 66.7% (翻倍)`**，`0.0%` 回归；`LegalAgentBench-12` **`12/12 (100%)`** |

---

## 四大交互工作台（Live Demo：`http://127.0.0.1:8008`）

| 工作台视图 | 核心能力 | 核心模块 |
| :--- | :--- | :--- |
| **01 · 办案对话** | **四层图谱竞争罪名诊断与主动追问卡片**、多轮案件记忆与事实确认、日期硬过滤、私域 RBAC 融合、SSE 流式交付与右侧案件面板（案情/计算/证据/合同/文书） | `server/main.py` · `server/graph_clarifier.py` · `web/app.js` |
| **02 · 企业知识库** | DOCX/MD/CSV 表格与扫描件多模态入库、4 级密级 × 租户 Pre-Retrieval RBAC 硬隔离、版本演化 `v1→v2` 与审计日志 | `server/enterprise_kb.py` · `web/kb-hub.js` |
| **03 · 图谱可视化** | 支持切换**四层刑事要件图谱**与**全法域统一单图谱**；内置全景星座 / 四泳道分层架构双视图、密度滑块、小地图、双击增量展开与实时口语案情路径追踪 | `server/graph_explorer.py` · `web/graph-explorer.js` |
| **04 · 评测实验室** | **Agent Runtime 6 支柱看板 & 交互实机台**（HITL 审批弹窗、模拟崩溃续跑、Span 瀑布图、`.docx` 导出、MCP 探针）、A/B 对照、批量评测与工具调试 | `server/agent_runtime/*` · `web/agent-harness.js` |

---

## 快速启动与复现

```bash
git clone https://github.com/Xqqqskye/legal-rag-experiment-platform.git
cd legal-rag-experiment-platform
pip install -r requirements.txt
cp .env.example .env   # 配置 DASHSCOPE_API_KEY 与 DEEPSEEK_API_KEY

# 启动 Web 工作台与全套 API（默认 http://127.0.0.1:8008，含 POST /api/mcp 与 POST /api/criminal-graph/clarify）
python -m server.main

# 或以标准 MCP stdio 传输模式启动
python -m server.agent_runtime.mcp_server
```

### 运行离线回归测试与四大评测脚本

```bash
# 全量离线自动化测试（78 项 Python + 3 项前端 Node 测试）
python -m unittest discover -s tests -v
node --test tests/test_api_client.cjs

# 1. 复现 30 案模拟当事人主动反问三臂评测（ProactiveClarifyBench-30）
python scripts/eval_proactive_clarification_30.py

# 2. 复现 LexRAG 纯刑法 21 组（105 轮）多轮追问四臂检索与跨厂商 RAGAS 评测
python scripts/eval_lexrag_criminal_21.py
python scripts/eval_lexrag_21_ragas.py

# 3. 复现六大支柱 Agent Runtime 评测与多版本日期硬过滤评测
python scripts/run_agent_harness_benchmarks.py --provider deepseek --workers 4
python scripts/run_fiscalqa_conditions.py
```

---

## 仓库目录结构

| 路径 | 职责 |
| :--- | :--- |
| `server/` | 图谱追问与多轮检索核心：`graph_clarifier.py`（四层图谱竞争罪名与要件缺口追问）、`criminal_hierar_graph.py`（四层刑事要件图谱引擎）、`main.py`、`pipeline.py`、`chat_store.py`、`graph_explorer.py`、`legal_graph.py`、`temporal_version_store.py`、`case_analysis.py`、`enterprise_kb.py`、`qwen37_retrieval.py`、`calculators.py`、`documents.py` |
| `server/agent_runtime/` | 独立 Agent Runtime：`engine.py`、`context_manager.py`、`tool_registry.py`、`mcp_server.py`、`sandbox.py`、`doc_workspace.py`、`multi_agent.py`、`trace_eval.py` |
| `web/` | 4 标签前端工作台（`index.html` / `app.js` / `kb-hub.js` / `graph-explorer.js` / `agent-harness.js` / `styles.css`） |
| `scripts/` | 主动追问评测、多轮检索/RAGAS 评测、Agent Runtime 评测与时态过滤评测脚本 |
| `data/` | `criminal_graph_bench/`（451 条刑法要件清单与 657 条两高司法解释）、`benchmarks/`（`proactive_clarify_30/`、`lexrag_criminal_21/`、`agent_harness_eval/`、`fiscalqa_cn/`） |
| `tests/` | 78 项 Python 单元测试 + 3 项前端 API 测试 |

---

## 公开语料与评测基准致谢

本项目的离线与端到端评测使用了以下公开中文法律语料与开源评估指标：
- 中文法律法规与公开评测集：`chinese-law-corpus`、`CAIL`、`CSHaitao/LexRAG`、`DLawBench`、`oneal2000/STARD`、`LawBench`、`LexEval`
- 检索生成质量评估指标：`RAGAS`（Context Precision / Context Recall / Faithfulness / Answer Relevancy）
