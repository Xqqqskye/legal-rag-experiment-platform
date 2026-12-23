# 法衡 LegalRAG：ACL 2026 法律分层图谱复刻 × 时态日期硬过滤 × 企业多模态私域工作台

> 面向真实法律咨询、刑事审判推理研究与企业法务/律所办案的生产级可观测 Legal RAG 平台：
> - **ACL 2026《LegalGraphRAG》实机复刻与轻量化工作台**（[`server/acl_legalgraphrag.py`](server/acl_legalgraphrag.py) + [`web/acl-repro.js`](web/acl-repro.js)）：完整还原三层 `HierarGraph`（15,196 节点 / 73,349 边 / 61 Louvain 社区），默认采用**去 Auditor 直出链路**（`Ontology 四维提纯 → Researcher [R_com ∪ R_sem ∪ R_chg] → Adjudicator`），免除逐项核验耗时与过度剪空，官方 CAIL 48 案 / 79 被告人实测脱离上下文引用幻觉 **`0.0%` (0/79)**、无依据猜对率 **`0.0%` (0/79)**，并内置 48 案逐案三臂回放。
> - **ICAIL 2026 / ICML AI4Law 2026 检索前多版本日期硬过滤**（[`server/temporal_version_store.py`](server/temporal_version_store.py)）：将高频修订中国法典按半开区间 `[valid_from, valid_to)` 展开为 **72 个零重叠不可变版本**（含个税法 5 代、公司法 3 代与法释〔2024〕15 号三段式溯及力、民法典 vs 旧九法、刑修八/九/十一/十二、2026 新治安管理处罚法），在 BM25 / FAISS 检索前按案发日期物理阻断未来法与过期法，实测将错期泄露率由 **`81.2%` 降至 `0.0%`**。
> - **交互式星座知识图谱工作台**（[`server/graph_explorer.py`](server/graph_explorer.py) + [`web/graph-explorer.js`](web/graph-explorer.js)）：支持在 **ACL 2026 三层 `HierarGraph`** 与 **本平台唯一统一异构图谱 `LegalKnowledgeGraph`** 间自由切换；提供 **全景星座（61 主题社区 × 18 刑法枢纽四大分则星团）/ 力导向星图 / 同心放射 / 分层架构** 四视图、暗夜星图与浅色瓷白双画布、实时缩略小地图、双击增量展开邻居、全图 15,196 节点跨层最短路径高亮与口语案情三路召回路径实时追踪。
> - **单一异构法律知识图谱 + LawThinker DeepVerifier + 企业多模态/RBAC 私域库**：裁剪 50.5% 闲置本体边（69,266 条），集成 15 个专职法律工具、双通道表格/视觉入库、Pre-Retrieval RBAC 硬隔离，以及重构后的 Editorial Ivory & Deep Ink 极简 5 标签前端工作台。

> 法律声明：本项目仅用于法律检索、图谱推理与学术复现研发演示，不构成正式法律意见。

---

## 五大工作台视图（Live Demo：`http://127.0.0.1:8008`）

| 导航标签 | 核心功能 | 对应前后端模块 |
| :--- | :--- | :--- |
| **01 · 办案对话** | 多轮案件记忆、检索前日期硬过滤 `[valid_from, valid_to)`、统一单图谱扩展、企业私域/多模态 RBAC 融合、SSE 流式回答、右侧 5 槽案件面板（案情/计算/证据/合同/文书） | `server/main.py` · `server/legal_graph.py` · `server/temporal_version_store.py` · `web/app.js` |
| **02 · ACL 2026 复刻** | **ACL 2026《LegalGraphRAG》去 Auditor 轻量化实机复刻**：实时刑事推理（四维提纯 → Researcher 三路开关 → Adjudicator 直出判决 + 证据忠实度徽章）、刑法修正案日期硬过滤联动、官方 CAIL 三臂实测看板与 48 案逐案回放（一键跳转图谱定位法条） | `server/acl_legalgraphrag.py` · `data/acl2026_repro/` · `web/acl-repro.js` |
| **03 · 企业知识库** | 双通道多模态入库（DOCX/MD/CSV 完整表格块 + 图片缩略图/VLM 标注）、4 级密级 × 租户 Pre-Retrieval RBAC 硬隔离、同名版本演化 `v1→v2`、零 LLM 确定性删除与审计日志 | `server/enterprise_kb.py` · `web/kb-hub.js` |
| **04 · 图谱可视化** | 交互式星座知识图谱工作台：支持切换 **ACL 2026 `HierarGraph` (15,196 节点 / 73,349 边)** 与 **本平台统一单图谱 (29,854 法条 + 723 案例)**，内置 **全景星座 / 力导向星图 / 同心放射 / 分层架构** 四视图、暗夜/浅色双主题画布、密度滑块、缩略小地图、双击增量展开、跨层最短路径高亮与实时案情检索追踪 | `server/graph_explorer.py` · `web/graph-explorer.js` |
| **05 · 评测实验室** | 单链路 9 步全透视（含日期硬过滤追踪）、同题 A/B 对照、批量评测集管理、提示词实验室与 LawThinker 15 工具单步调试器 | `server/legal_tools.py` · `server/experiment_store.py` · `web/app.js` |

---

## 核心架构

```mermaid
flowchart TB
    U["用户咨询 / 刑事案情 / 多模态证据入库"] --> PII["深度 PII 隐私脱敏网关 + 案发日期锚点抽取"]

    subgraph ACL["ACL 2026 LegalGraphRAG 去 Auditor 轻量刑事推理 (server/acl_legalgraphrag.py)"]
        O["Step 0 · 四维法学本体提纯<br/>(被告人 / 犯罪行为 / 被害人财物 / 主观悔罪)"]
        R["Step 1 · Researcher 三路分层检索<br/>R_com (61社区) ∪ R_sem (14,047案) ∪ R_chg (601罪名) → 直出刑法证据"]
        J["Step 2 · Adjudicator 刑事判决 + 证据忠实度审计 (0% 脱离上下文幻觉)"]
        O --> R --> J
    end

    subgraph PROD["全领域法律时态 RAG 主链路 (server/main.py)"]
        TF["检索前日期硬过滤 [valid_from, valid_to)<br/>72 多版本历史全文 (0重叠) + 3万静态库未来法物理拦截"]
        Ret["双域四路并发召回 (ES/BM25 + Qwen3.7 FAISS) + 企业私域 RBAC 硬隔离"]
        KG["单一异构图谱 LegalKnowledgeGraph (server/legal_graph.py)<br/>29,854 法条槽位 (8字段瘦身) + 723 最高法案例 · 6 类活跃边 (-50.5% 死边)"]
        H["LawThinker DeepVerifier + 15 专职工具 + SSE 流式交付"]
        TF --> Ret --> KG --> H
    end

    PII --> ACL
    PII --> PROD
```

---

## 核心实测评测结果（全部实机可复现）

### 1. ACL 2026《LegalGraphRAG》官方 CAIL 数据集四臂复现与忠实度幻觉审计

基于官方仓库 [`XMUDeepLIT/LegalGraphRAG`](https://github.com/XMUDeepLIT/LegalGraphRAG) 全量 14,049 案例构建的 **15,196 节点 / 73,349 边 / 61 社区 `HierarGraph`**，在官方 CAIL 四大刑法分则分层抽样 **48 案 / 79 被告人** 上用 `deepseek-chat` 实测并用官方 `evaluation/evaluate_results.py` 计分（数据见 [`data/acl2026_repro/repro_run/`](data/acl2026_repro/repro_run/)）：

| 评测臂 | 罪名 ACC | 罪名 F1 | **法条 ACC** | 法条 F1 | **刑期 MAE (月)** | 编造不存在条号 | **脱离上下文引用幻觉** | **论文 Fig 6 无据猜对** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1 · Direct LLM（无 RAG 裸问）** | 53.2% | 61.9% | 35.4% | 55.6% | 31.75 | 0.0% | 97.5% (77/79) | 53.2% (42/79) |
| **Arm 2 · Naive RAG（扁平向量检索）** | 54.4% | 62.9% | 54.4% | 69.2% | 25.85 | 0.0% | **38.0% (30/79)** | 2.5% (2/79) |
| **Arm 3 · LegalGraphRAG（w/o Auditor）** | **60.8%** | 69.1% | 63.3% | 72.6% | 23.15 | 0.0% | **0.0% (0/79)** | **0.0% (0/79)** |
| **Arm 4 · LegalGraphRAG Full（原论文）** | **60.8%** | **69.1%** | **67.1%** (+12.7%) | **72.9%** | **21.23** (-4.62) | 0.0% | **5.1% (4/79)** *(注)* | **2.5% (2/79)** *(论文 `2.4%`)* |

> **关键实证结论**：
> - 分层图谱将法条准确率相对 Naive RAG 拉高 **`+12.7%`**、刑期 MAE 降 **`4.62` 个月**，并把脱离检索上下文的越权引法幻觉从 **`38.0%` 压至 `0.0%–5.1%`**；
> - Arm 3（**Demo 默认采用的无 Auditor 直出链路**）将脱离检索上下文的越权引法幻觉压至 **`0.0%` (0/79)**、无据猜对率 **`0.0%` (0/79)**，同时相比原版逐项硬删 Auditor 省去 ~75% 额外 LLM 核验开销且彻底规避将正确法条剪空的问题；原论文 Full 复现值 **`2.5%`** 亦与论文 Fig 6 报告值 **`2.4%`** 高度吻合（完整四臂原始输出保留在 `data/acl2026_repro/repro_run/` 供学术对照）。

---

### 2. ICAIL 2026 / ICML AI4Law 2026 检索前日期硬过滤四臂对照（`FiscalQA-CN`）

严格复刻 *FiscalQA Pro*（ICML AI4Law 2026, `arXiv:2608.09393`）与 *Asking For An Old Friend*（ICAIL 2026）评测协议，在 72 个零重叠 `[valid_from, valid_to)` 多版本历史条文 + 32 道跨期中国法基准题（[`data/benchmarks/fiscalqa_cn/`](data/benchmarks/fiscalqa_cn/)）上采用 **Atomic Information Nuggets（确定性原子信息点）+ Wrong-Era Traps（错期陷阱）** 实测（[`eval_report.json`](data/benchmarks/fiscalqa_cn/eval_report.json)）：

| 评测条件 | 检索目标版本 Recall@5 (32题) | **检索错期版本泄露率** | `qwen3.5-27b` 原子要点均分 (16题) | **全要点精确通过率** | **新近偏倚陷阱触发率** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A · Vanilla 裸问** | — | — | 61.5% | 25.0% | 12.5% |
| **B · Static Active-Only RAG（传统静态库）** | 18.8% (历史题 `0.0%`) | **81.2%** | 68.8% | 31.2% | **25.0%** (比裸问翻倍!) |
| **C-prod · 检索前日期硬过滤 `[valid_from, valid_to)`** | **100.0%** | **0.0%** | **84.4%** (+15.6%) | **62.5%** | **0.0%** |
| **D-graph · 日期硬过滤 + 跨期衔接规则桥接** | **100.0%** (含衔接 `100%`) | **0.0%** | **92.7%** (+23.9%) | **81.2%** (+50.0%) | **0.0%** |

> 覆盖 6 大高频修订中国法系：个税法 5 代起征点与税率、公司法 3 代注册资本与 **法释〔2024〕15 号第 88 条不溯及三段式演变**、民法典 vs 旧九部单行法、刑法修正案八/九/十一/十二 + 第 12 条从旧兼从轻、延迟退休与 2025 劳动争议解释（二）、以及 **2026-01-01 新修订《治安管理处罚法》正当防卫与未成年人拘留**。

---

### 3. 全领域公开基准（STARD / LexRAG / LawBench / LexEval）

- **官方 STARD + LexRAG 盲审（跨厂商 DeepSeek 盲审，[`node_by_node_report.json`](data/evaluation/node_eval_qwen35_35b_a3b/node_by_node_report.json)）**：STARD 单轮幻觉率 **`0.0%` (0/10)**，LexRAG 多轮幻觉率 **`10.0%` (1/10)**，合并 **`5.0%` (1/20)**，含跨期 10 题合计 **`3.3%` (1/30)**，引用合规率 `93.3%`。
- **官方 LawBench (100 题) + LexEval (100 题) 复现（对标 `LawThinker-agent arXiv:2602.12056`）**：`qwen3.5-27b` 接入 `SAT-Graph + LawThinker Harness` 后双基准均值从 `71.93% → 78.50%` (**`+6.57%`**，其中 LawBench **`+12.15%`**)；`qwen3.8-flash` 从 `77.69% → 84.41%` (**`+6.72%`**)。
- **无偏 100+100 黄金集防漂移与重排消融**：原问保真锚定 `Anchor(1.0) + Aux(0.40)` 使多轮 `Hit@5` `+10.0%`（`76% → 86%`）；单轮叠加 `gte-rerank-v2` 使 `Hit@1` `+10.0%`（`65% → 75%`）。

---

## 快速启动与回归测试

### 1. 安装依赖与配置环境变量

```bash
git clone https://github.com/Xqqqskye/legal-rag-experiment-platform.git
cd legal-rag-experiment-platform
pip install -r requirements.txt
cp .env.example .env
```

在 `.env` 中配置 `DASHSCOPE_API_KEY`（用于 Qwen / Embedding / Rerank），以及可选的 `DEEPSEEK_API_KEY`（用于 ACL 2026 `deepseek-chat` 复刻与跨厂商盲审）。请勿提交 `.env`、本地 SQLite 数据库或大型 `.pkl` 索引。

### 2. 启动 Web 工作台

```bash
# 如需启用 Elasticsearch BM25（不启动则自动无缝降级为内置 LocalBM25）
docker compose -f docker-compose.es.yml up -d
python scripts/index_sample.py

# 启动完整工作台（默认 http://127.0.0.1:8008）
python -m server.main
```

主要接口一览：
- 健康检查：`GET /api/healthz` · OpenAPI 文档：`/docs`
- **ACL 2026 复刻接口**：`GET /api/acl/overview` · `GET /api/acl/cases` · `POST /api/acl/analyze` · `POST /api/acl/compare-auditor`
- **多版本日期硬过滤接口**：`GET /api/temporal/overview` · `GET /api/temporal/timeline` · `POST /api/temporal/slice-search`
- **交互图谱工作台接口**：`GET /api/graph/overview` · `GET /api/graph/subgraph`（含 `mode=panorama`）· `POST /api/graph/expand` · `GET /api/graph/path` · `POST /api/graph/trace-query`
- **企业多模态私域库接口**：`GET /api/kb/overview` · `POST /api/kb/search` · `POST /api/kb/documents/ingest`

### 3. 复现脚本与全量自动化测试

```bash
# 1) 重新生成并校验 72 版本零重叠历史全文库与 32 题 FiscalQA-CN 基准
python scripts/build_fiscalqa_cn_corpus.py

# 2) 运行 FiscalQA-CN 日期硬过滤对照评测（加 --live-llm 跑端到端四臂 LLM 对照）
python scripts/run_fiscalqa_conditions.py

# 3) 运行全量单元测试（68 项 Python + 3 项 Node）
python -m unittest discover -s tests -v
node --test tests/test_api_client.cjs
```

---

## 仓库结构速览

| 目录 / 文件 | 职责 |
| :--- | :--- |
| `server/acl_legalgraphrag.py` | **ACL 2026《LegalGraphRAG》去 Auditor 轻量化刑事推理引擎**（支持原版 `.pkl` 1024 维向量图谱 + 无 `.pkl` 便携词法兜底、三路分层检索、证据忠实度审计与刑法修正案日期硬过滤联动） |
| `server/temporal_version_store.py` | **ICAIL / FiscalQA Pro 2026 多版本日期硬过滤引擎**（`[valid_from, valid_to)` 半开区间检索前硬裁切、三优先级案发日期抽取、跨期衔接规则自动挂载） |
| `server/graph_explorer.py` | 交互式双图谱浏览器后端（同时服务 ACL 2026 `HierarGraph` 与本平台 `LegalKnowledgeGraph`） |
| `server/legal_graph.py` | 唯一异构法律知识图谱（`LegalKnowledgeGraph`：29,854 法条槽位 + 723 案例节点 + 6 类活跃边） |
| `server/enterprise_kb.py` | 企业多模态与私域知识库引擎（Layout 表格 + Vision 缩略图、Pre-Retrieval RBAC 硬隔离、版本演化与审计） |
| `server/qwen37_retrieval.py` | Qwen3.7 向量与 BM25 并发召回（支持检索前 `as_of_date` 日期硬过滤）、自适应加权 RRF 与防漂移 |
| `server/law_thinker_harness.py` / `legal_tools.py` | DeepVerifier 原子核验闭环、共享 `ExactStatuteIndex` 与 15 个专职法律工具 |
| `web/index.html` / `app.js` / `acl-repro.js` / `graph-explorer.js` / `kb-hub.js` / `styles.css` | Editorial Ivory & Deep Ink 5 标签前端工作台（对话 / ACL 2026 复刻 / 企业知识库 / 图谱可视化 / 评测实验室） |
| `data/acl2026_repro/` | ACL 2026 官方 451 条刑法 `judge_dep` 资产、4 大分则分类与官方 CAIL 48 案四臂复现结果（~1.0 MB） |
| `data/benchmarks/fiscalqa_cn/` | 72 条零重叠中国法历史多版本库、32 题原子信息点评测集与四臂实测报告 |
| `tests/` | 68 项 Python 单元测试 + 3 项前端 API Node 测试 |

### 参考论文与数据致谢
- **LegalGraphRAG** (ACL 2026 Main Long, `DOI: 10.18653/v1/2026.acl-long.1738`): <https://github.com/XMUDeepLIT/LegalGraphRAG>
- **FiscalQA Pro** (ICML AI4Law 2026, `arXiv:2608.09393`) & **Asking For An Old Friend** (ICAIL 2026)
- **LawThinker** (`arXiv:2602.12056`): <https://github.com/RUC-NLPIR/LawThinker-agent>
- 上游中文法规与案例底座：[`lttxzmj/chinese-law-corpus`](https://github.com/lttxzmj/chinese-law-corpus) · 外部公开基准：`oneal2000/STARD`、`CSHaitao/LexRAG`
