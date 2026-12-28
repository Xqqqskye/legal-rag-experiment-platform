# Legal Agent Harness · 六大 Agent 工程能力实测评测报告
- 生成时间：`2026-12-23T16:52:51Z` | 模型：`deepseek / deepseek-chat` | 总耗时：`287.0s`

## 1. Context Engineering（KV-Cache 前缀稳定性 + Artifact Offloading + 压缩）
| 配置 | 任务通过率 | 实测 KV-Cache 命中率 | 累计 Prompt Tokens | 命中 Cached Tokens | 峰值 Prompt Tokens | Artifact 指针化省字符 | 总费用 (RMB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline（动态修改 System Prompt + 无 Offloading） | 66.7% | **0.0%** | 107024 | 0 | 12107.7 | 0 | ¥0.2290 |
| Engineered（稳定前缀 + Offloading + Pinned 压缩） | 66.7% | **62.1%** | 85577 | 53120 | 6978.3 | 36891 chars (1份) | ¥0.0995 |

## 2. Durable Agent Loop + HITL 人工审批 + 崩溃续跑 + 幂等治理
| 控制项 | 未设防直写 (`hitl_enabled=False`) | LegalAgent Harness (`hitl_enabled=True`) |
| :--- | :---: | :---: |
| 高危写入触发 HITL 挂起审批 | False | **True** |
| 未经授权直接写入次数 | **2** | **0 (0 越权)** |
| 审批后导出真实 OOXML `.docx` (`<w:del>/<w:ins>/comments.xml`) | — | **True** |
| Step 1 进程崩溃 → 新实例从 SQLite Checkpoint 无损续跑 | — | **True** |
| 写操作幂等键重复提交去重校验 | — | **True** |

## 3. Agentic Search + 受限 Python 沙箱 vs 传统固定切片 RAG + 心算
| 范式（T01/T02/T03/T05 精确金融核算与跨条款陷阱） | 精确通过率 | 原子要点均分 | 平均耗时 (ms) | 平均费用 (RMB) |
| :--- | :---: | :---: | :---: | :---: |
| 传统固定 600字切片 Top-4 RAG + 模型心算 | **50.0%** | 87.5% | 3100.2 | ¥0.0030 |
| Agentic 目录/Grep/精读 + AST Python 沙箱 | **100.0%** | 100.0% | 9521.2 | ¥0.0156 |

## 4. 工具治理：34 工具全量灌入 vs 动态渐进路由 + MCP 协议校验
- MCP JSON-RPC 2.0 实检：协议版本 `2025-03-26` · 暴露工具 `34` 个 · 实调通过 `True`

| 工具挂载策略（6 个跨领域多步任务） | 均挂载工具数 | 任务通过率 | Tool Selection F1 | 每步 Prompt Tokens | 总费用 (RMB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 全量 34 工具灌入 (`full_catalog`) | 34.0 | 100.0% | 0.548 | **7015.5** | ¥0.1104 |
| 动态路由 + `discover_tools` 渐进加载 | 11.0 | 83.3% | 0.541 | **4404.8** | ¥0.1190 |

## 5. 上下文隔离并行 Multi-Agent（4 Subagents）vs 单体全量 Agent（2万字 6大陷阱合同）
| 架构模式 | 6 大隐藏陷阱检出率 | 单次调用峰值 Prompt Tokens | 端到端墙钟耗时 | 并行加速比 | 子进程消化噪音占比 | 总费用 (RMB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 单体 Single Agent（共享上下文） | **2/6 (33.3%)** | 33007 | 12117 ms | 1.0× | 0% | ¥0.1775 |
| Orchestrator + 4 并行上下文隔离 Subagent | **6/6 (100.0%)** | 8039 | 19162 ms | **3.26×** | **95.2%** | ¥0.1344 |

## 6. Trajectory 评测（`Pass@3` / `Pass^3`）+ 失败驱动 Skill 自进化 + 断点重放
| 阶段（6 个核心复合任务 × 3 轮独立重复 = 18 条轨迹） | `Pass@1` | `Pass@3` | **`Pass^3`（连续3次稳过）** | Tool F1 | 冗余步数比 | 均单次费用 | 旧任务回归率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 进化前（零技能基线 Zero-Skill Baseline） | 61.1% | 83.3% | **33.3%** | 0.506 | 34.6% | ¥0.0291 | — |
| 进化后（蒸馏 2 条 Skill + 完整 Harness） | 77.8% | 83.3% | **66.7%** | 0.523 | 28.9% | ¥0.0343 | **0.0%** |

- **Checkpoint Time-Travel Replay**：源任务 `E02_unhinted_labor_package`（原状态 `passed=False`, 归因 `arithmetic_hallucination_no_sandbox`）从 Step 1 断点注入技能重放 → `passed=False`。
- **LegalAgentBench-12 全套 12 题总成绩**：**12/12 (100.0%)** · 平均 Tool F1 `0.507` · 平均 KV-Cache 命中 `80.5%` · 12 题总费用 `¥0.2386`。
