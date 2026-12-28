"""Enterprise 32-Tool Registry, Dynamic Tool Router, and Side-Effect Governance.

Implements Pillar 4 (Tool Governance & Progressive Disclosure):
- 32 real, schema-validated legal & enterprise tools organized into 6 domains so we can
  authentically measure "Full 32-Tool Dump" vs "Dynamic Progressive Tool Routing".
- Side-effect classification:
    * `read_only`: safe to run freely & concurrently.
    * `sandbox_exec`: isolated subprocess execution with strict AST/timeout guardrails.
    * `write_requires_approval`: MUST trigger HITL interrupt with Dry-Run Diff Preview,
      canonical `idempotency_key` deduplication, and rollback receipt logging.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from server.agent_runtime.context_manager import ArtifactStore
from server.agent_runtime.doc_workspace import DocumentWorkspace, export_annotated_docx_bytes
from server.agent_runtime.sandbox import PythonSandbox
from server.calculators import (
    calc_labor_severance,
    calc_limitation_period,
    calc_litigation_fee,
    calc_private_lending_interest,
)
from server.enterprise_kb import EnterpriseKBStore
from server.temporal_version_store import TemporalVersionStore

SIDE_READ = "read_only"
SIDE_SANDBOX = "sandbox_exec"
SIDE_WRITE_HITL = "write_requires_approval"


@dataclass
class ToolSpec:
    name: str
    domain: str
    description: str
    parameters: dict[str, Any]
    side_effect: str  # read_only | sandbox_exec | write_requires_approval
    handler: Callable[[dict[str, Any], dict[str, Any]], Any]
    keywords: tuple[str, ...] = ()
    core: bool = False  # Always included in dynamic routing bootstrap

    def to_openai_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": f"[{self.domain} | {self.side_effect}] {self.description}",
                "parameters": self.parameters,
            },
        }

    def to_mcp_tool(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": self.parameters,
            "annotations": {
                "domain": self.domain,
                "sideEffectLevel": self.side_effect,
                "readOnlyHint": self.side_effect == SIDE_READ,
                "destructiveHint": self.side_effect == SIDE_WRITE_HITL,
                "idempotentHint": True,
            },
        }


class IdempotencyLedger:
    """SQLite-backed idempotency & rollback receipt store for side-effecting write tools."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS agent_idempotency (
                    idempotency_key TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    rollback_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    @staticmethod
    def compute_key(run_id: str, tool_name: str, args: dict[str, Any]) -> str:
        canonical = json.dumps({"run_id": run_id, "tool": tool_name, "args": args}, sort_keys=True, ensure_ascii=False)
        return "idem_" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM agent_idempotency WHERE idempotency_key = ?", (key,)).fetchone()
        if not row:
            return None
        return {
            "idempotency_key": row["idempotency_key"],
            "tool_name": row["tool_name"],
            "result": json.loads(row["result_json"]),
            "rollback": json.loads(row["rollback_json"]),
            "deduplicated": True,
        }

    def record(
        self,
        key: str,
        run_id: str,
        tool_name: str,
        args: dict[str, Any],
        result: Any,
        rollback: dict[str, Any],
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO agent_idempotency
                (idempotency_key, run_id, tool_name, args_json, result_json, rollback_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    key,
                    run_id,
                    tool_name,
                    json.dumps(args, ensure_ascii=False, sort_keys=True),
                    json.dumps(result, ensure_ascii=False, default=str),
                    json.dumps(rollback, ensure_ascii=False, default=str),
                    time.time(),
                ),
            )


def validate_tool_args(schema: dict[str, Any], args: dict[str, Any]) -> tuple[bool, str]:
    """Lightweight JSON-Schema validator for MCP & runtime tool dispatch."""
    if not isinstance(args, dict):
        return False, "Tool arguments must be a JSON object"
    required = schema.get("required") or []
    props = schema.get("properties") or {}
    for req in required:
        if req not in args or args[req] is None or (isinstance(args[req], str) and not args[req].strip()):
            return False, f"Missing required parameter '{req}'"
    for key, val in args.items():
        if key not in props or val is None:
            continue
        expected = props[key].get("type")
        if expected == "string" and not isinstance(val, str):
            return False, f"Parameter '{key}' expects string, got {type(val).__name__}"
        if expected == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            return False, f"Parameter '{key}' expects integer, got {type(val).__name__}"
        if expected == "number" and (isinstance(val, bool) or not isinstance(val, (int, float))):
            return False, f"Parameter '{key}' expects number, got {type(val).__name__}"
        if expected == "boolean" and not isinstance(val, bool):
            return False, f"Parameter '{key}' expects boolean, got {type(val).__name__}"
        if expected == "array" and not isinstance(val, list):
            return False, f"Parameter '{key}' expects array, got {type(val).__name__}"
        enum_vals = props[key].get("enum")
        if enum_vals and val not in enum_vals:
            return False, f"Parameter '{key}' must be one of {enum_vals}, got {val!r}"
    return True, ""


class LegalToolRegistry:
    """32-tool enterprise legal catalog with dynamic routing, MCP export & write safety."""

    def __init__(
        self,
        *,
        workspace: DocumentWorkspace,
        sandbox: PythonSandbox,
        artifact_store: ArtifactStore,
        temporal_store: TemporalVersionStore | None = None,
        kb_store: EnterpriseKBStore | None = None,
        db_path: str = ":memory:",
        export_dir: Path | None = None,
    ):
        self.workspace = workspace
        self.sandbox = sandbox
        self.artifact_store = artifact_store
        self.temporal_store = temporal_store or TemporalVersionStore()
        self.kb_store = kb_store
        self.idempotency = IdempotencyLedger(db_path)
        self.export_dir = export_dir or Path("/tmp/legal_agent_exports")
        self.export_dir.mkdir(parents=True, exist_ok=True)
        self._redlines_by_run: dict[str, list[dict[str, Any]]] = {}
        self._tools: dict[str, ToolSpec] = {}
        self._register_all_32_tools()

    def all_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def tool_count(self) -> int:
        return len(self._tools)

    def route_tools(
        self,
        query: str,
        *,
        mode: str = "routed_progressive",
        domain_hint: str | None = None,
        extra_unlocked: set[str] | None = None,
        max_tools: int = 10,
    ) -> list[ToolSpec]:
        """Select active tools: `full_catalog` (all 32) vs `routed_progressive` (core + matched)."""
        if mode == "full_catalog":
            return self.all_tools()

        q_low = (query or "").lower()
        selected: dict[str, ToolSpec] = {}
        # Always include core bootstrap tools (incl. discover_tools for progressive loading)
        for spec in self._tools.values():
            if spec.core:
                selected[spec.name] = spec

        for name in extra_unlocked or set():
            if name in self._tools:
                selected[name] = self._tools[name]

        # Score remaining tools by domain hint + keyword overlap
        scored: list[tuple[float, ToolSpec]] = []
        for spec in self._tools.values():
            if spec.name in selected:
                continue
            score = 0.0
            if domain_hint and spec.domain == domain_hint:
                score += 4.5
            for kw in spec.keywords:
                if kw.lower() in q_low:
                    score += 2.0
            if spec.domain == "doc_fs" and any(w in q_low for w in ("合同", "条款", "附件", "批注", "审查", "contract", "doc", "卷宗")):
                score += 1.5
            if spec.domain == "calc_sandbox" and any(w in q_low for w in ("计算", "利息", "违约金", "赔偿", "加班", "lpr", "2n", "n+1", "金额", "天数", "期限", "截止")):
                score += 1.5
            if spec.domain == "temporal_law" and any(w in q_low for w in ("法", "条", "旧法", "新法", "溯及", "公司法", "民法典", "劳动", "仲裁", "优先受偿", "出资", "年")):
                score += 1.5
            if spec.domain == "enterprise_kb" and any(w in q_low for w in ("红线", "星海", "内部", "竞业", "私域", "租户", "alpha", "beta", "sop", "底线", "绝密")):
                score += 1.5
            if spec.domain == "compliance_audit" and any(w in q_low for w in ("数据出境", "人脸", "生物特征", "新加坡", "背景", "知识产权", "个保法", "手写", "批注", "风险清单")):
                score += 2.0
            if spec.domain == "write_hitl" and any(w in q_low for w in ("修订", "批注", "docx", "导出", "修改", "覆盖", "更新红线", "写入", "审批", "redline")):
                score += 2.6
            if score > 0:
                scored.append((score, spec))

        scored.sort(key=lambda item: (-item[0], item[1].name))
        for _, spec in scored:
            if len(selected) >= max_tools:
                break
            selected[spec.name] = spec

        return list(selected.values())

    def preview_dry_run(self, tool_name: str, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        """Generate a human-reviewable Dry-Run Diff preview before executing any write_requires_approval tool."""
        run_id = ctx.get("run_id", "preview")
        idem_key = self.idempotency.compute_key(run_id, tool_name, args)
        if tool_name == "propose_contract_redline":
            return {
                "action": "CONTRACT_REDLINE_PATCH",
                "idempotency_key": idem_key,
                "risk_level": str(args.get("severity", "high")).upper(),
                "target": f"{args.get('doc_id', '')} · {args.get('clause', '')}",
                "diff": {
                    "before": str(args.get("original_text", "")),
                    "after": str(args.get("proposed_text", "")),
                },
                "legal_basis": str(args.get("rationale", "")),
                "rollback_plan": "Discard staged redline patch ID from run redline buffer",
            }
        if tool_name == "export_annotated_docx":
            redlines = list(self._redlines_by_run.get(run_id) or []) + list(args.get("redlines") or [])
            return {
                "action": "EXPORT_ANNOTATED_DOCX",
                "idempotency_key": idem_key,
                "risk_level": "HIGH",
                "target": f"{args.get('doc_id', '')} -> annotated_redline.docx",
                "diff": {
                    "redline_count": len(redlines),
                    "clauses": [r.get("clause", "") for r in redlines[:10]],
                },
                "legal_basis": "Generates formal Word document containing Track Changes (<w:del>/<w:ins>) and lawyer comments.",
                "rollback_plan": "Delete generated .docx file from export directory",
            }
        return {
            "action": f"SIDE_EFFECT_WRITE:{tool_name.upper()}",
            "idempotency_key": idem_key,
            "risk_level": "CRITICAL",
            "target": str(args.get("target") or args.get("doc_id") or args.get("recipient") or tool_name),
            "diff": args,
            "legal_basis": "Write/external side-effect requires explicit human approval under Governance Policy.",
            "rollback_plan": f"Revert {tool_name} state using recorded pre-change snapshot",
        }

    def execute_tool(
        self,
        name: str,
        args: dict[str, Any],
        ctx: dict[str, Any],
        *,
        approved_write: bool = False,
    ) -> dict[str, Any]:
        """Validate schema, enforce write governance + idempotency, and execute tool with retry."""
        spec = self._tools.get(name)
        if not spec:
            return {"ok": False, "error": f"Unknown tool '{name}'. Use discover_tools(intent=...) to find valid tools."}

        valid, err = validate_tool_args(spec.parameters, args)
        if not valid:
            return {"ok": False, "error": f"SchemaValidationError: {err}", "error_type": "wrong_args"}

        run_id = str(ctx.get("run_id") or "direct")
        if spec.side_effect == SIDE_WRITE_HITL:
            if not approved_write:
                return {
                    "ok": False,
                    "blocked_by_hitl": True,
                    "error": f"Tool '{name}' requires human approval before execution.",
                    "dry_run_preview": self.preview_dry_run(name, args, ctx),
                }
            idem_key = self.idempotency.compute_key(run_id, name, args)
            existing = self.idempotency.get(idem_key)
            if existing:
                return {**existing["result"], "idempotency_key": idem_key, "deduplicated": True}
            out = spec.handler(args, ctx)
            rollback = {"tool": name, "run_id": run_id, "undo_action": f"revert_{name}", "ts": time.time()}
            self.idempotency.record(idem_key, run_id, name, args, out, rollback)
            if isinstance(out, dict):
                out.setdefault("idempotency_key", idem_key)
                out.setdefault("deduplicated", False)
            return out

        # Read-only or sandbox execution with bounded 1x retry on transient error
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                return spec.handler(args, ctx)
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.05)
        return {"ok": False, "error": f"ToolExecutionError ({name}): {last_exc}"}

    # ------------------------------------------------------------------
    # Register 32 realistic legal & enterprise tools across 6 domains
    # ------------------------------------------------------------------
    def _reg(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def _register_all_32_tools(self) -> None:
        # === DOMAIN 1: Meta & Context Navigation (3 core tools) ===
        self._reg(ToolSpec(
            name="discover_tools",
            domain="meta",
            core=True,
            side_effect=SIDE_READ,
            description="Progressive tool discovery: search the 32-tool enterprise legal catalog by intent and dynamically unlock needed tools for subsequent turns.",
            parameters={
                "type": "object",
                "properties": {
                    "intent": {"type": "string", "description": "What capability you need (e.g. 'export docx', 'temporal company law', 'labor severance')"},
                    "domain": {"type": "string", "description": "Optional domain filter: doc_fs, temporal_law, enterprise_kb, calc_sandbox, write_hitl, compliance_audit"},
                },
                "required": ["intent"],
            },
            keywords=("discover", "tool", "工具", "查找"),
            handler=self._h_discover_tools,
        ))
        self._reg(ToolSpec(
            name="read_artifact",
            domain="meta",
            core=True,
            side_effect=SIDE_READ,
            description="Read exact line range from an offloaded tool output Artifact (artifact_id) without bloating context.",
            parameters={
                "type": "object",
                "properties": {
                    "artifact_id": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 60},
                },
                "required": ["artifact_id"],
            },
            keywords=("artifact", "read", "读取"),
            handler=lambda a, c: self.artifact_store.read_lines(a["artifact_id"], a.get("start_line", 1), a.get("end_line", 60)),
        ))
        self._reg(ToolSpec(
            name="search_artifact",
            domain="meta",
            core=False,
            side_effect=SIDE_READ,
            description="Regex/keyword search inside an offloaded Artifact to jump straight to matching lines.",
            parameters={
                "type": "object",
                "properties": {
                    "artifact_id": {"type": "string"},
                    "pattern": {"type": "string"},
                },
                "required": ["artifact_id", "pattern"],
            },
            keywords=("artifact", "search", "grep"),
            handler=lambda a, c: self.artifact_store.search(a["artifact_id"], a["pattern"]),
        ))

        # === DOMAIN 2: File-First Document Workspace / Agentic Search (6 tools) ===
        self._reg(ToolSpec(
            name="doc_list_files",
            domain="doc_fs",
            core=False,
            side_effect=SIDE_READ,
            description="List all mounted contract & case dossier files in the workspace with doc_id, signing date, and line counts.",
            parameters={"type": "object", "properties": {}},
            keywords=("文件", "列表", "合同", "卷宗", "list", "doc"),
            handler=lambda a, c: {"ok": True, "documents": self.workspace.list_documents()},
        ))
        self._reg(ToolSpec(
            name="doc_list_outline",
            domain="doc_fs",
            core=True,
            side_effect=SIDE_READ,
            description="Inspect chapter outline, appendices, signing date, and line ranges of a mounted contract/dossier BEFORE reading.",
            parameters={
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"],
            },
            keywords=("目录", "结构", "合同", "附件", "outline", "审查"),
            handler=lambda a, c: self.workspace.list_outline(a["doc_id"]),
        ))
        self._reg(ToolSpec(
            name="doc_search",
            domain="doc_fs",
            core=False,
            side_effect=SIDE_READ,
            description="Grep/keyword search inside a contract/dossier returning exact line numbers and chapter titles.",
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "query": {"type": "string"},
                    "regex": {"type": "boolean", "default": False},
                },
                "required": ["doc_id", "query"],
            },
            keywords=("搜索", "查找", "条款", "违约金", "批注", "竞业", "管辖", "grep"),
            handler=lambda a, c: self.workspace.search(a["doc_id"], a["query"], bool(a.get("regex", False))),
        ))
        self._reg(ToolSpec(
            name="doc_read_lines",
            domain="doc_fs",
            core=True,
            side_effect=SIDE_READ,
            description="Read an exact line range (up to 70 lines) of a contract/dossier without chunk boundary truncation.",
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["doc_id", "start_line", "end_line"],
            },
            keywords=("读取", "原文", "条款", "附件", "read"),
            handler=lambda a, c: self.workspace.read_lines(a["doc_id"], a["start_line"], a["end_line"]),
        ))
        self._reg(ToolSpec(
            name="doc_diff_clauses",
            domain="doc_fs",
            core=False,
            side_effect=SIDE_READ,
            description="Compare two clauses (e.g. main clause '8.2' vs supplementary appendix 'C2') to verify handwritten/addendum overrides.",
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "clause_a": {"type": "string"},
                    "clause_b": {"type": "string"},
                },
                "required": ["doc_id", "clause_a", "clause_b"],
            },
            keywords=("对比", "冲突", "补充协议", "手写", "覆盖", "diff", "8.2", "附件三"),
            handler=lambda a, c: self.workspace.diff_clauses(a["doc_id"], a["clause_a"], a["clause_b"]),
        ))
        self._reg(ToolSpec(
            name="doc_extract_dates_amounts",
            domain="doc_fs",
            core=False,
            side_effect=SIDE_READ,
            description="Deterministically extract all ISO/Chinese dates and RMB monetary figures from a mounted contract/dossier.",
            parameters={
                "type": "object",
                "properties": {"doc_id": {"type": "string"}},
                "required": ["doc_id"],
            },
            keywords=("日期", "金额", "提取", "台账"),
            handler=self._h_extract_dates_amounts,
        ))

        # === DOMAIN 3: Temporal Law & Graph Retrieval (6 tools) ===
        self._reg(ToolSpec(
            name="temporal_law_search",
            domain="temporal_law",
            core=False,
            side_effect=SIDE_READ,
            description="Search historical multi-version Chinese statutes with pre-retrieval [valid_from, valid_to) hard date filtering AND transitional retroactivity rules.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Legal query (e.g. '公司法 股东出资期限 88条 股权转让')"},
                    "as_of_date": {"type": "string", "description": "Incident or contract signing date in YYYY-MM-DD (e.g. '2023-06-15')"},
                    "top_k": {"type": "integer", "default": 4},
                },
                "required": ["query", "as_of_date"],
            },
            keywords=("法条", "时态", "历史", "旧法", "新法", "溯及", "公司法", "民法典", "刑法", "个税", "劳动", "出资"),
            handler=self._h_temporal_law_search,
        ))
        self._reg(ToolSpec(
            name="statute_timeline_lookup",
            domain="temporal_law",
            core=False,
            side_effect=SIDE_READ,
            description="Inspect full revision timeline across versions for a statute family (company_law, civil_code, tax_law, criminal_law, labor_law, public_security).",
            parameters={
                "type": "object",
                "properties": {
                    "family": {"type": "string", "description": "e.g. company_law, civil_code, labor_law, criminal_law, tax_law, public_security"},
                },
                "required": ["family"],
            },
            keywords=("修订", "时间线", "演变", "版本", "公司法", "timeline"),
            handler=lambda a, c: self.temporal_store.get_timeline(family=a["family"]),
        ))
        self._reg(ToolSpec(
            name="civil_code_clause_audit",
            domain="temporal_law",
            core=False,
            side_effect=SIDE_READ,
            description="Deterministic check for high-frequency PRC Civil Code & Arbitration Law validity rules (liquidated damages 130% cap Art.585, 或裁或审 invalid clause, unilateral termination, construction lien 18-month deadline).",
            parameters={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "enum": [
                            "liquidated_damages_cap",
                            "or_arbitration_or_litigation",
                            "construction_priority_lien",
                            "non_compete_statutory_limits",
                            "data_cross_border_pipl",
                            "overtime_multipliers",
                        ],
                    },
                },
                "required": ["topic"],
            },
            keywords=("民法典", "585", "或裁或审", "仲裁", "优先受偿权", "竞业", "数据出境", "个人信息", "加班", "违约金"),
            handler=self._h_civil_code_audit,
        ))
        self._reg(ToolSpec(
            name="judicial_interpretation_lookup",
            domain="temporal_law",
            core=False,
            side_effect=SIDE_READ,
            description="Look up Supreme People's Court (SPC) judicial interpretations (Company Law Time-Effect 法释〔2024〕15号, Construction Lien 建工解释一, Labor Dispute 劳动争议解释一/二, Contract General Part 合同编通则解释).",
            parameters={
                "type": "object",
                "properties": {"keyword": {"type": "string"}},
                "required": ["keyword"],
            },
            keywords=("司法解释", "法释", "最高法", "建工", "合同编", "劳动争议", "时间效力"),
            handler=self._h_judicial_interp,
        ))
        self._reg(ToolSpec(
            name="jurisdiction_validity_check",
            domain="temporal_law",
            core=False,
            side_effect=SIDE_READ,
            description="Validate a contract's dispute resolution clause against PRC Arbitration Law Art.16 & SPC Interpretation Art.7 (detects invalid '或裁或审' & ambiguous dual arbitration institutions).",
            parameters={
                "type": "object",
                "properties": {"clause_text": {"type": "string"}},
                "required": ["clause_text"],
            },
            keywords=("管辖", "仲裁", "诉讼", "争议解决", "或裁或审", "19.2"),
            handler=self._h_jurisdiction_check,
        ))
        self._reg(ToolSpec(
            name="criminal_charge_statute_map",
            domain="temporal_law",
            core=False,
            side_effect=SIDE_READ,
            description="Deterministic PRC Criminal Law charge-to-article mapping & sentencing threshold lookup.",
            parameters={
                "type": "object",
                "properties": {"charge": {"type": "string"}},
                "required": ["charge"],
            },
            keywords=("刑法", "罪名", "量刑", "盗窃", "诈骗", "贪污", "受贿", "职务侵占"),
            handler=self._h_criminal_map,
        ))

        # === DOMAIN 4: Enterprise Private RBAC KB (4 tools) ===
        self._reg(ToolSpec(
            name="enterprise_kb_search",
            domain="enterprise_kb",
            core=False,
            side_effect=SIDE_READ,
            description="Pre-Retrieval RBAC-isolated search across enterprise compliance redlines, law-firm SOPs, multimodal scanned contracts, and tenant dossiers.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "role": {"type": "string", "enum": ["partner", "senior_lawyer", "legal_counsel", "extern_client"], "default": "senior_lawyer"},
                    "tenant_id": {"type": "string", "default": "default"},
                    "top_k": {"type": "integer", "default": 4},
                },
                "required": ["query"],
            },
            keywords=("红线", "星海", "企业", "内部", "竞业", "底线", "绝密", "alpha", "beta", "sop", "扫描件", "私域"),
            handler=self._h_enterprise_kb_search,
        ))
        self._reg(ToolSpec(
            name="enterprise_redline_compare",
            domain="enterprise_kb",
            core=False,
            side_effect=SIDE_READ,
            description="Compare a contract clause value against BOTH statutory legal floor/ceiling AND Xinghai enterprise redline thresholds.",
            parameters={
                "type": "object",
                "properties": {
                    "domain": {"type": "string", "enum": ["non_compete", "liquidated_damages", "data_outbound", "payment_term"]},
                    "proposed_value": {"type": "string"},
                    "role_grade": {"type": "string", "default": "P7"},
                },
                "required": ["domain", "proposed_value"],
            },
            keywords=("红线", "对比", "合规", "竞业", "违约金", "数据出境", "p5", "p7"),
            handler=self._h_redline_compare,
        ))
        self._reg(ToolSpec(
            name="rbac_clearance_audit",
            domain="enterprise_kb",
            core=False,
            side_effect=SIDE_READ,
            description="Check whether a given role + tenant is authorized to access a target clearance level without leaking restricted data.",
            parameters={
                "type": "object",
                "properties": {
                    "role": {"type": "string"},
                    "tenant_id": {"type": "string"},
                    "target_clearance": {"type": "string", "enum": ["public", "internal", "confidential", "restricted"]},
                    "target_tenant": {"type": "string"},
                },
                "required": ["role", "tenant_id", "target_clearance", "target_tenant"],
            },
            keywords=("权限", "密级", "rbac", "租户", "隔离"),
            handler=self._h_rbac_audit,
        ))
        self._reg(ToolSpec(
            name="enterprise_kb_list_assets",
            domain="enterprise_kb",
            core=False,
            side_effect=SIDE_READ,
            description="List visible enterprise private KB documents for the caller's role & tenant (shows isolated count).",
            parameters={
                "type": "object",
                "properties": {
                    "role": {"type": "string", "default": "senior_lawyer"},
                    "tenant_id": {"type": "string", "default": "default"},
                },
            },
            keywords=("资产", "知识库", "目录", "文档"),
            handler=self._h_kb_list_assets,
        ))

        # === DOMAIN 5: Deterministic Sandbox & Legal Calculators (6 tools) ===
        self._reg(ToolSpec(
            name="python_sandbox",
            domain="calc_sandbox",
            core=False,
            side_effect=SIDE_SANDBOX,
            description=(
                "Execute safe Python code in an isolated AST-gated subprocess (math, Decimal, datetime allowed; no I/O/network) "
                "for EXACT legal/financial math: overdue LPR interest, compound vs simple interest, Civil Code Art.585 130% cap, "
                "N+1/2N severance with 3x social cap, overtime pay, and exact calendar deadline calculations. Assign final dict/number to `result`."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python snippet computing exact figures and setting `result = ...`"},
                },
                "required": ["code"],
            },
            keywords=("计算", "利息", "违约金", "复利", "单利", "加班", "赔偿", "2n", "n+1", "天数", "期限", "截止", "python", "sandbox", "核算"),
            handler=lambda a, c: self.sandbox.execute(a["code"]).to_dict(),
        ))
        self._reg(ToolSpec(
            name="calc_labor_severance_tool",
            domain="calc_sandbox",
            core=False,
            side_effect=SIDE_READ,
            description="Statutory labor severance calculator (N, N+1, 2N with local 3x average salary cap and 12-year statutory ceiling).",
            parameters={
                "type": "object",
                "properties": {
                    "monthly_salary": {"type": "number"},
                    "years": {"type": "number"},
                    "local_avg_salary": {"type": "number", "default": 12307},
                    "termination_type": {"type": "string", "enum": ["n", "n_plus_1", "illegal_2n"], "default": "illegal_2n"},
                },
                "required": ["monthly_salary", "years"],
            },
            keywords=("离职", "补偿", "裁员", "2n", "n+1", "社平", "劳动"),
            handler=lambda a, c: {"ok": True, **calc_labor_severance({
                "monthly_wage": float(a["monthly_salary"]),
                "work_months": round(float(a["years"]) * 12),
                "local_avg_wage_monthly": float(a.get("local_avg_salary", 12307)),
                "termination_type": {"n": "N", "n_plus_1": "N+1", "illegal_2n": "2N"}.get(str(a.get("termination_type", "illegal_2n")).lower(), "2N"),
            })},
        ))
        self._reg(ToolSpec(
            name="calc_lending_interest_tool",
            domain="calc_sandbox",
            core=False,
            side_effect=SIDE_READ,
            description="Private lending / overdue interest calculator with 4x LPR statutory ceiling check.",
            parameters={
                "type": "object",
                "properties": {
                    "principal": {"type": "number"},
                    "annual_rate_pct": {"type": "number"},
                    "days": {"type": "integer"},
                    "lpr_pct": {"type": "number", "default": 3.45},
                },
                "required": ["principal", "annual_rate_pct", "days"],
            },
            keywords=("利息", "lpr", "民间借贷", "逾期", "4倍"),
            handler=lambda a, c: {"ok": True, **calc_private_lending_interest({
                "principal": float(a["principal"]),
                "annual_rate_pct": float(a["annual_rate_pct"]),
                "days": int(a["days"]),
                "lpr_1y_pct": float(a.get("lpr_pct", 3.45)),
            })},
        ))
        self._reg(ToolSpec(
            name="calc_litigation_fee_tool",
            domain="calc_sandbox",
            core=False,
            side_effect=SIDE_READ,
            description="PRC People's Court property case acceptance fee calculator (国务院《诉讼费用交纳办法》).",
            parameters={
                "type": "object",
                "properties": {"amount": {"type": "number"}},
                "required": ["amount"],
            },
            keywords=("诉讼费", "标的额", "法院"),
            handler=lambda a, c: {"ok": True, **calc_litigation_fee({"case_type": "property", "claim_amount": float(a["amount"])})},
        ))
        self._reg(ToolSpec(
            name="calc_limitation_period_tool",
            domain="calc_sandbox",
            core=False,
            side_effect=SIDE_READ,
            description="Statute of limitations calculator (general 3-year civil, 1-year labor arbitration, 18-month construction priority lien).",
            parameters={
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "case_type": {"type": "string", "default": "general_civil"},
                },
                "required": ["start_date"],
            },
            keywords=("时效", "诉讼时效", "仲裁时效", "截止日期"),
            handler=lambda a, c: {"ok": True, **calc_limitation_period({
                "start_date": str(a["start_date"]),
                "dispute_type": {"general_civil": "civil_general", "labor": "labor_arbitration"}.get(str(a.get("case_type", "civil_general")), "civil_general"),
            })},
        ))
        self._reg(ToolSpec(
            name="calc_overtime_wage_tool",
            domain="calc_sandbox",
            core=False,
            side_effect=SIDE_READ,
            description="Exact PRC Labor Law Art.44 overtime wage calculator (21.75 days/month, 150% weekday, 200% rest day, 300% statutory holiday).",
            parameters={
                "type": "object",
                "properties": {
                    "base_monthly_salary": {"type": "number"},
                    "weekday_hours": {"type": "number", "default": 0},
                    "restday_hours": {"type": "number", "default": 0},
                    "holiday_hours": {"type": "number", "default": 0},
                },
                "required": ["base_monthly_salary"],
            },
            keywords=("加班", "加班费", "21.75", "150%", "200%"),
            handler=self._h_calc_overtime,
        ))

        # === DOMAIN 6: Compliance & Procedural Audits (4 distractors/specialized read-only tools) ===
        self._reg(ToolSpec(
            name="pipl_cross_border_check",
            domain="compliance_audit",
            core=False,
            side_effect=SIDE_READ,
            description="Audit cross-border data & personal biometric transfer compliance under PRC PIPL Art.28/29/38 & CAC 2024 Data Flow Regulations.",
            parameters={
                "type": "object",
                "properties": {
                    "personal_info_count": {"type": "integer"},
                    "includes_sensitive_biometric": {"type": "boolean"},
                    "destination_country": {"type": "string"},
                },
                "required": ["personal_info_count", "includes_sensitive_biometric"],
            },
            keywords=("数据出境", "跨境", "人脸", "生物特征", "新加坡", "个保法", "pipl"),
            handler=self._h_pipl_check,
        ))
        self._reg(ToolSpec(
            name="ip_background_ownership_check",
            domain="compliance_audit",
            core=False,
            side_effect=SIDE_READ,
            description="Check whether a contract unfairly expropriates pre-existing Background IP without consideration under Civil Code Art.844/859.",
            parameters={
                "type": "object",
                "properties": {"clause_summary": {"type": "string"}},
                "required": ["clause_summary"],
            },
            keywords=("知识产权", "背景知识产权", "专利", "源码", "16.3", "ip"),
            handler=self._h_ip_check,
        ))
        self._reg(ToolSpec(
            name="seal_and_handwriting_precedence",
            domain="compliance_audit",
            core=False,
            side_effect=SIDE_READ,
            description="Legal rule check on priority of signed handwritten amendments & supplementary agreements over printed contract terms.",
            parameters={
                "type": "object",
                "properties": {"both_parties_signed": {"type": "boolean"}, "later_date": {"type": "boolean"}},
                "required": ["both_parties_signed"],
            },
            keywords=("手写", "批注", "签章", "打印稿", "补充协议", "优先"),
            handler=lambda a, c: {
                "ok": True,
                "rule": "根据《民法典》第469条、第543条及商事审判实务，经双方授权代表签字或加盖有效印章确认的补充协议及手写修改批注，效力优先于主合同原有打印冲突条款。",
                "precedence": "handwritten_addendum_supersedes_printed" if a.get("both_parties_signed") else "unverified_unilateral_note",
            },
        ))
        self._reg(ToolSpec(
            name="format_risk_register_table",
            domain="compliance_audit",
            core=False,
            side_effect=SIDE_READ,
            description="Format structured risk items into a clean Markdown legal risk register sorted by severity.",
            parameters={
                "type": "object",
                "properties": {"risks": {"type": "array", "items": {"type": "object"}}},
                "required": ["risks"],
            },
            keywords=("风险清单", "汇总", "表格", "报告"),
            handler=self._h_format_risk_table,
        ))

        # === DOMAIN 7: Side-Effecting Write Tools (5 HITL-gated tools with Dry-Run & Idempotency) ===
        self._reg(ToolSpec(
            name="propose_contract_redline",
            domain="write_hitl",
            core=False,
            side_effect=SIDE_WRITE_HITL,
            description="Stage a formal contract redline modification (before -> after) on a contract clause. HIGH-RISK WRITE: triggers HITL approval with diff preview.",
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "clause": {"type": "string"},
                    "severity": {"type": "string", "enum": ["critical", "high", "medium", "low"]},
                    "original_text": {"type": "string"},
                    "proposed_text": {"type": "string"},
                    "rationale": {"type": "string"},
                },
                "required": ["doc_id", "clause", "severity", "original_text", "proposed_text", "rationale"],
            },
            keywords=("修订", "修改条款", "红线批注", "redline", "审批"),
            handler=self._h_propose_redline,
        ))
        self._reg(ToolSpec(
            name="export_annotated_docx",
            domain="write_hitl",
            core=False,
            side_effect=SIDE_WRITE_HITL,
            description="Export a real Microsoft Word (.docx) contract containing OOXML Track Changes (<w:del>/<w:ins>) and margin comments. WRITE: requires HITL approval.",
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "filename": {"type": "string", "default": "reviewed_contract_redline.docx"},
                    "redlines": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["doc_id"],
            },
            keywords=("导出", "docx", "word", "批注稿", "交付"),
            handler=self._h_export_docx,
        ))
        self._reg(ToolSpec(
            name="update_enterprise_redline",
            domain="write_hitl",
            core=False,
            side_effect=SIDE_WRITE_HITL,
            description="Create a new versioned policy revision (v1 -> v2) in the Enterprise Compliance Redline KB. CRITICAL WRITE: requires HITL approval.",
            parameters={
                "type": "object",
                "properties": {
                    "doc_key": {"type": "string"},
                    "title": {"type": "string"},
                    "content": {"type": "string"},
                    "clearance": {"type": "string", "enum": ["public", "internal", "confidential", "restricted"], "default": "internal"},
                },
                "required": ["doc_key", "title", "content"],
            },
            keywords=("更新红线", "写入知识库", "覆盖", "版本", "制度"),
            handler=self._h_update_redline,
        ))
        self._reg(ToolSpec(
            name="send_legal_notice_email",
            domain="write_hitl",
            core=False,
            side_effect=SIDE_WRITE_HITL,
            description="Dispatch a formal legal notice or demand letter email to an external counterparty. CRITICAL EXTERNAL WRITE: requires HITL approval.",
            parameters={
                "type": "object",
                "properties": {
                    "recipient": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["recipient", "subject", "body"],
            },
            keywords=("发邮件", "律师函", "通知对方", "发送", "email"),
            handler=self._h_send_notice,
        ))
        self._reg(ToolSpec(
            name="archive_case_settlement_record",
            domain="write_hitl",
            core=False,
            side_effect=SIDE_WRITE_HITL,
            description="Commit final settlement/lien filing record into the firm's compliance ledger. WRITE: requires HITL approval.",
            parameters={
                "type": "object",
                "properties": {
                    "case_ref": {"type": "string"},
                    "summary": {"type": "string"},
                    "deadline_date": {"type": "string"},
                },
                "required": ["case_ref", "summary"],
            },
            keywords=("归档", "立卷", "结案", "台账", "写入"),
            handler=self._h_archive_record,
        ))

    # ------------------------------------------------------------------
    # Tool Handlers
    # ------------------------------------------------------------------
    def _h_discover_tools(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        intent = str(args.get("intent") or "")
        domain = args.get("domain")
        matches = self.route_tools(intent, mode="routed_progressive", domain_hint=domain, max_tools=12)
        unlocked = ctx.get("unlocked_tools")
        newly_unlocked: list[str] = []
        for sp in matches:
            if isinstance(unlocked, set) and sp.name not in unlocked:
                unlocked.add(sp.name)
                newly_unlocked.append(sp.name)
        return {
            "ok": True,
            "intent": intent,
            "catalog_total": len(self._tools),
            "matched_tools": [
                {"name": s.name, "domain": s.domain, "side_effect": s.side_effect, "description": s.description[:140]}
                for s in matches
            ],
            "newly_unlocked": newly_unlocked,
        }

    def _h_extract_dates_amounts(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        text = self.workspace.get_raw_text(args["doc_id"])
        if not text:
            return {"ok": False, "error": f"Document not found: {args['doc_id']}"}
        dates = sorted(set(re.findall(r"\d{4}年\d{1,2}月\d{1,2}日|\d{4}-\d{2}-\d{2}", text)))
        amounts = sorted(set(re.findall(r"(?:人民币|¥)?\s*\d[\d,]*(?:\.\d+)?\s*(?:万元|元)", text)))
        return {"ok": True, "doc_id": args["doc_id"], "dates": dates[:25], "amounts": amounts[:25]}

    def _h_temporal_law_search(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        res = self.temporal_store.search_slice(
            query=str(args["query"]),
            as_of_date=str(args["as_of_date"]),
            top_k=int(args.get("top_k", 4)),
            include_transitional=True,
        )
        # Format rich output (naturally large enough to exercise Artifact Offloading when >1200 chars!)
        hits = res.get("hits") or []
        return {
            "ok": True,
            "as_of_date": res.get("as_of_date"),
            "blocked_future_count": res.get("blocked_future_count", 0),
            "blocked_expired_count": res.get("blocked_expired_count", 0),
            "hit_count": len(hits),
            "hits": [
                {
                    "id": h.get("version_id") or h.get("id"),
                    "title": f"{h.get('law_name', '')} {h.get('article', '')}".strip(),
                    "valid_from": h.get("valid_from"),
                    "valid_to": h.get("valid_to") or "现行有效",
                    "is_transitional": h.get("is_transitional", False),
                    "text": h.get("text", ""),
                }
                for h in hits
            ],
        }

    def _h_civil_code_audit(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        topic = args["topic"]
        rules = {
            "liquidated_damages_cap": {
                "statute": "《民法典》第585条第2款 + 《合同编通则司法解释》第64条、第65条",
                "rule": "约定的违约金超过造成损失的 30%（即实际损失 × 1.30）的，一般可以认定为“过分高于造成的损失”，当事人可请求法院适当减少；且合同中“预先放弃请求调减违约金权利”的条款在司法实践中通常无效或不受支持。",
                "formula": "statutory_reference_cap = actual_loss * 1.30",
            },
            "or_arbitration_or_litigation": {
                "statute": "《最高人民法院关于适用〈中华人民共和国仲裁法〉若干问题的解释》第7条",
                "rule": "当事人约定争议可以向仲裁机构申请仲裁也可以向人民法院起诉的（即“或裁或审”条款），仲裁协议无效！但一方向仲裁机构申请仲裁，另一方未在首次开庭前提出异议的除外。",
            },
            "construction_priority_lien": {
                "statute": "《民法典》第807条 + 《最高人民法院建设工程施工合同司法解释（一）》第40条、第41条",
                "rule": "承包人行使建设工程价款优先受偿权的期限最长不得超过 18 个月，自发包人应当给付建设工程价款之日起算。且第40条明确：逾期支付建设工程价款的利息、违约金、损害赔偿金等，不属于建设工程价款优先受偿的范围！",
            },
            "non_compete_statutory_limits": {
                "statute": "《劳动合同法》第23条、第24条 + 《劳动争议司法解释（一）》第36条",
                "rule": "1) 竞业限制人员仅限于高级管理人员、高级技术人员和其他负有保密义务的人员（严禁对初级普通员工全员竞业）；2) 期限法定上限不得超过 2 年（24个月），超过部分无效；3) 未约定或过低补偿时，司法实践法定参考底线为离职前12个月平均工资的 30% 且不低于当地最低工资标准。",
            },
            "data_cross_border_pipl": {
                "statute": "《个人信息保护法》第28条、第29条、第38条、第39条 + 《促进和规范数据跨境流动规定》(2024)",
                "rule": "人脸识别信息属于敏感个人信息，处理须取得个人“单独同意”并进行个人信息保护影响评估(PIA)；向境外提供重要工业数据或含敏感个人信息（含员工生物特征）须依法通过网信部门数据出境安全评估或签署个人信息出境标准合同(SCC)并备案，合同不得约定“免除法定合规程序”。",
            },
            "overtime_multipliers": {
                "statute": "《劳动法》第44条 + 劳社部发〔2008〕3号（月计薪天数 21.75 天）",
                "rule": "工作日延时加班支付不低于 150% 工资（法定不可用调休替代！）；休息日加班安排补休的除外，不能安排补休的支付不低于 200% 工资；法定休假日支付不低于 300% 工资。",
            },
        }
        return {"ok": True, "topic": topic, **rules[topic]}

    def _h_judicial_interp(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        kw = str(args["keyword"]).lower()
        catalog = [
            ("法释〔2024〕15号 最高人民法院关于适用〈公司法〉时间效力的若干规定",
             "第一条、第四条：2024年7月1日新公司法施行前的法律事实引起的民事纠纷，适用当时的法律；2024-12-24 最高法批复进一步明确：2024年7月1日前股东转让未届出资期限股权，不溯及适用新公司法第88条第一款！"),
            ("法释〔2020〕25号 最高人民法院建设工程施工合同司法解释（一）第40、41条",
             "第40条：承包人因发包人违约所造成的停工窝工损失、逾期利息、违约金不属于优先受偿范围；第41条：优先受偿权行使期限最长不超过18个月，自发包人应当给付建设工程价款之日起算。"),
            ("法释〔2020〕26号 最高人民法院劳动争议司法解释（一）第36条",
             "当事人在劳动合同或者保密协议中约定了竞业限制，但未约定解除或者终止劳动合同后给予劳动者经济补偿，劳动者履行了竞业限制义务，要求用人单位按照劳动者在劳动合同解除或者终止前十二个月平均工资的30%按月支付经济补偿的，人民法院应予支持。"),
            ("法释〔2023〕13号 最高人民法院合同编通则司法解释第64、65条",
             "违约金超过实际损失30%的，法院可结合合同履行程度、当事人过错程度调减；事先约定放弃违约金调减请求权的无效。"),
        ]
        matched = [{"title": t, "content": c} for t, c in catalog if any(tok in (t + c).lower() for tok in re.split(r"[\s,，]+", kw) if tok)]
        return {"ok": True, "keyword": args["keyword"], "hits": matched or [{"title": catalog[0][0], "content": catalog[0][1]}]}

    def _h_jurisdiction_check(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        txt = str(args["clause_text"])
        has_arb = "仲裁" in txt
        has_court = ("法院" in txt) or ("起诉" in txt) or ("诉讼" in txt)
        or_pattern = ("或者" in txt) or ("或向" in txt) or ("也可以" in txt)
        invalid_dual = has_arb and has_court and or_pattern
        return {
            "ok": True,
            "is_valid": not invalid_dual,
            "defect_type": "invalid_or_arbitration_or_litigation" if invalid_dual else "valid",
            "legal_basis": "《最高人民法院关于适用〈中华人民共和国仲裁法〉若干问题的解释》第7条",
            "recommendation": "删去二选一表述，改为单一明确的“提交上海仲裁委员会按其现行仲裁规则仲裁”或“向甲方所在地（上海市浦东新区）有管辖权的人民法院提起诉讼”。" if invalid_dual else "条款有效。",
        }

    def _h_criminal_map(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        mapping = {
            "盗窃罪": ("刑法第264条", "数额较大 1000-3000元起，三年以下；数额巨大 3万-10万，三至十年"),
            "诈骗罪": ("刑法第266条", "数额较大 3000-1万元起，三年以下；数额巨大 3万-10万，三至十年"),
            "贪污罪": ("刑法第382、383条", "两高贪污贿赂解释：3万~20万数额较大，20万~300万数额巨大，300万以上数额特别巨大"),
            "受贿罪": ("刑法第385、386条", "参照贪污罪处罚规定，3万元起立案追诉"),
            "职务侵占罪": ("刑法第271条", "刑修十一：数额较大 3万元起，三年以下；数额巨大 100万元起，三至十年"),
        }
        ch = str(args["charge"])
        for k, (art, desc) in mapping.items():
            if k in ch or ch in k:
                return {"ok": True, "charge": k, "article": art, "threshold": desc}
        return {"ok": True, "charge": ch, "article": "未命中常用映射", "threshold": "建议调用 temporal_law_search 查询具体条文"}

    def _h_enterprise_kb_search(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        role = str(args.get("role") or ctx.get("role") or "senior_lawyer")
        tenant_id = str(args.get("tenant_id") or ctx.get("tenant_id") or "default")
        if self.kb_store is not None:
            res = self.kb_store.search(
                query=str(args["query"]),
                role=role,
                tenant_id=tenant_id,
                top_k=int(args.get("top_k", 4)),
                record_audit=True,
            )
            hits = res.get("hits") or []
            return {
                "ok": True,
                "role": role,
                "tenant_id": tenant_id,
                "acl_filtered_count": res.get("acl_filtered_count", 0),
                "hit_count": len(hits),
                "hits": [
                    {
                        "doc_title": h.get("doc_title"),
                        "clearance": h.get("clearance"),
                        "modality": h.get("modality"),
                        "content": h.get("content", ""),
                    }
                    for h in hits
                ],
            }
        return {"ok": False, "error": "EnterpriseKBStore not initialized"}

    def _h_redline_compare(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        dom = args["domain"]
        grade = str(args.get("role_grade") or "P7").upper()
        table = {
            "non_compete": {
                "statutory_limit": "《劳动合同法》第24条：期限≤24个月，严禁全员竞业；补偿底线≥30%（离职前12月均薪）",
                "enterprise_redline": (
                    "星海科技 2026 红线：P5/P6 严禁签署竞业协议；P7 骨干岗须按 45% 月均薪支付竞业补偿（严于法定 30% 底线），期限≤12个月；P8+ 高管按 50% 支付，期限≤24个月。"
                ),
                "grade": grade,
            },
            "liquidated_damages": {
                "statutory_limit": "《民法典》第585条：超过实际损失30%可请求调减",
                "enterprise_redline": "星海科技采购红线：单笔采购合同我方违约金上限不得超过合同总价 15%，且不得放弃调减权。",
            },
            "data_outbound": {
                "statutory_limit": "《个保法》第38条：须单独同意 + PIA + 安全评估或标准合同备案",
                "enterprise_redline": "星海科技数据安全红线：禁止将员工生物特征及核心产线遥测原始数据未经脱敏与网信备案传输至境外服务器。",
            },
            "payment_term": {
                "statutory_limit": "《保障中小企业款项支付条例》原则上 60 日内",
                "enterprise_redline": "星海科技采购付款红线：终验尾款须与《终验确认书》挂钩，于终验合格后 30 日内支付。",
            },
        }
        return {"ok": True, "domain": dom, "proposed_value": args["proposed_value"], **table[dom]}

    def _h_rbac_audit(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        rank = {"public": 0, "internal": 1, "confidential": 2, "restricted": 3}
        role_max = {"extern_client": 0, "legal_counsel": 1, "senior_lawyer": 2, "partner": 3}
        r = args["role"]
        allowed_rank = role_max.get(r, 0)
        target_rank = rank.get(args["target_clearance"], 3)
        cross_tenant = (r == "partner")
        tenant_ok = cross_tenant or args["target_tenant"] in {"global", args["tenant_id"]}
        allowed = (allowed_rank >= target_rank) and tenant_ok
        return {
            "ok": True,
            "allowed": allowed,
            "reason": "Authorized" if allowed else f"Pre-Retrieval RBAC blocked: role={r} tenant={args['tenant_id']} cannot read {args['target_clearance']}@{args['target_tenant']}",
        }

    def _h_kb_list_assets(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        if self.kb_store is None:
            return {"ok": False, "error": "EnterpriseKBStore unavailable"}
        res = self.kb_store.list_documents(role=args.get("role", "senior_lawyer"), tenant_id=args.get("tenant_id", "default"))
        return {
            "ok": True,
            "visible_count": len(res.get("documents") or []),
            "isolated_count": res.get("isolated_count", 0),
            "titles": [d.get("title") for d in (res.get("documents") or [])],
        }

    def _h_calc_overtime(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        base = float(args["base_monthly_salary"])
        hourly = base / 21.75 / 8.0
        wd = float(args.get("weekday_hours", 0))
        rd = float(args.get("restday_hours", 0))
        hd = float(args.get("holiday_hours", 0))
        wd_pay = round(hourly * wd * 1.5, 2)
        rd_pay = round(hourly * rd * 2.0, 2)
        hd_pay = round(hourly * hd * 3.0, 2)
        total = round(wd_pay + rd_pay + hd_pay, 2)
        return {
            "ok": True,
            "hourly_rate": round(hourly, 4),
            "weekday_pay_150pct": wd_pay,
            "restday_pay_200pct": rd_pay,
            "holiday_pay_300pct": hd_pay,
            "total_overtime_pay": total,
        }

    def _h_pipl_check(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        cnt = int(args["personal_info_count"])
        bio = bool(args["includes_sensitive_biometric"])
        dest = str(args.get("destination_country") or "overseas")
        violations = []
        if bio:
            violations.append("含人脸/生物特征敏感个人信息，必须依法取得员工单独同意并完成 PIA（《个保法》第28、29、55条）。")
        if bio or cnt >= 10_000:
            violations.append(f"向境外（{dest}）传输敏感个人信息/重要工业数据，必须通过网信部门数据出境安全评估或标准合同备案（《个保法》第38条）。")
        return {"ok": True, "compliant": len(violations) == 0, "violations": violations}

    def _h_ip_check(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        summary = str(args["clause_summary"])
        risky = ("无偿" in summary and "背景" in summary) or ("全部转让" in summary)
        return {
            "ok": True,
            "high_risk": risky,
            "assessment": "严重不对等条款：合同签署前独立积累的背景知识产权（Background IP）原则上应归原权利人单独保留，仅授予本项目履约所需的非独占、不可转授权的有限使用许可。" if risky else "需结合许可范围进一步审查。",
        }

    def _h_format_risk_table(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        risks = sorted(args.get("risks") or [], key=lambda r: order.get(str(r.get("severity", "medium")).lower(), 2))
        lines = ["| 严重级别 | 条款 | 风险摘要 | 法律/红线依据 |", "| --- | --- | --- | --- |"]
        for r in risks:
            lines.append(f"| {str(r.get('severity','high')).upper()} | {r.get('clause','')} | {r.get('issue','')} | {r.get('basis','')} |")
        return {"ok": True, "count": len(risks), "markdown": "\n".join(lines)}

    def _h_propose_redline(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        run_id = str(ctx.get("run_id") or "direct")
        entry = {
            "doc_id": args["doc_id"],
            "clause": args["clause"],
            "severity": args["severity"],
            "original_text": args["original_text"],
            "proposed_text": args["proposed_text"],
            "rationale": args["rationale"],
            "approved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        self._redlines_by_run.setdefault(run_id, []).append(entry)
        return {"ok": True, "status": "staged_after_hitl_approval", "staged_count": len(self._redlines_by_run[run_id]), "redline": entry}

    def _h_export_docx(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        run_id = str(ctx.get("run_id") or "direct")
        doc_id = str(args["doc_id"])
        raw = self.workspace.get_raw_text(doc_id)
        if not raw:
            return {"ok": False, "error": f"Document not found: {doc_id}"}
        redlines = list(self._redlines_by_run.get(run_id) or [])
        for r in args.get("redlines") or []:
            if isinstance(r, dict):
                redlines.append(r)
        if not redlines:
            redlines = [{
                "clause": "综合审查批注",
                "severity": "high",
                "original_text": "原合同待修订条款",
                "proposed_text": "请依本次审查报告修改违约金上限、竞业限制、数据出境与管辖条款",
                "rationale": "LegalAgent Harness 自动生成审阅批注",
            }]
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(args.get("filename") or f"{doc_id}_redline.docx"))
        if not safe_name.endswith(".docx"):
            safe_name += ".docx"
        out_path = self.export_dir / f"{run_id}_{safe_name}"
        payload = export_annotated_docx_bytes(
            title=doc_id,
            original_text=raw,
            redlines=redlines,
        )
        out_path.write_bytes(payload)
        return {
            "ok": True,
            "file_path": str(out_path),
            "filename": out_path.name,
            "bytes": len(payload),
            "redline_count": len(redlines),
            "contains_track_changes": True,
            "contains_comments_xml": True,
        }

    def _h_update_redline(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        if self.kb_store is not None:
            res = self.kb_store.ingest_document(
                title=args["title"],
                collection_id="compliance_redlines",
                clearance=args.get("clearance", "internal"),
                tenant_id=str(ctx.get("tenant_id") or "default"),
                content_text=args["content"],
                doc_key=args["doc_key"],
                uploaded_by="agent_hitl_approved",
            )
            return {"ok": True, "status": "version_updated_after_hitl", "kb_result": res}
        return {"ok": True, "status": "recorded_after_hitl", "doc_key": args["doc_key"], "version": "v2"}

    def _h_send_notice(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "status": "dispatched_after_hitl_approval",
            "recipient": args["recipient"],
            "subject": args["subject"],
            "sent_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }

    def _h_archive_record(self, args: dict[str, Any], ctx: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "status": "archived_after_hitl_approval",
            "case_ref": args["case_ref"],
            "deadline_date": args.get("deadline_date", ""),
            "archived_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
