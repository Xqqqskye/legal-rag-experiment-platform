"""Durable Agent Runtime: SQLite Checkpoint State Machine, HITL Interrupt/Resume & Trace Spans.

Implements Pillar 2 (Durable Agent Loop + HITL + Guardrails) and Pillar 6 (Span Observability):
- Persists every Run, Step Checkpoint, Pending HITL Approval, and Hierarchical Span in SQLite.
- True process-crash recovery: instantiating a new `AgentRuntime(db_path=...)` and calling
  `resume_run(run_id)` continues seamlessly from the last committed checkpoint!
- Time-Travel Replay: `replay_from_checkpoint(run_id, step_idx, ...)` branches from any historical
  step with updated skills/config without re-running earlier expensive steps.
- Guardrails: `max_steps`, `max_prompt_tokens`, `max_wall_seconds`, and sliding-window
  `LoopDetector` preventing repeated identical tool-call oscillations.
- Real LLM API metrics: tracks exact `prompt_tokens`, `prompt_cache_hit_tokens` (KV-Cache hits!),
  `completion_tokens`, wall latency, and RMB API cost on every single LLM span.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
from openai import OpenAI

from server.agent_runtime.context_manager import ArtifactStore, ContextManager
from server.agent_runtime.tool_registry import LegalToolRegistry, SIDE_WRITE_HITL


DEFAULT_AGENT_SYSTEM_PROMPT = """你是「LegalGraph Agent Runtime」——具备自主规划、文件检索、Python 沙箱精算、时态法条核查与企业 RBAC 红线审计能力的生产级法律 Agent。

核心执行规范（高效、精准、不冗余）：
1. **先看结构再精读**：查合同时先用 `doc_list_outline` 或 `doc_search` 定位条款和附件（特别留意补充协议/手写批注是否覆盖正文！），再用 `doc_read_lines` 或 `doc_diff_clauses` 精准核对。
2. **禁止心算，必用 Python 沙箱 / 计算器**：凡涉及利息、违约金 130% 上限、2N/N+1（含三倍社平封顶）、加班费（21.75天）、诉讼费、18个月截止日等任何数字或日期计算，必须调用 `python_sandbox` 或对应计算器得出精确数值。
3. **按需调用专业工具（严禁画蛇添足）**：
   - 仅当涉及历史签约/案发日期时调用 `temporal_law_search(query, as_of_date='YYYY-MM-DD')`；
   - 仅当涉及企业内部制度、竞业红线或客户私域底稿时调用 `enterprise_kb_search`（遵守 RBAC 权限，无权访问时如实拒绝，严禁编造）；
   - 缺失专用工具时调用 `discover_tools` 按意图解锁；高危写操作直接调用对应写入工具（系统自动触发 HITL 审批）。
4. **高效收敛（关键！）**：每项事实、法条、红线与沙箱数字核验完毕后**立即停止调工具**，通常在 **2–5 步内**直接输出结构清晰、逐问覆盖精确数字与条款依据的最终答复，严禁对同一主题反复搜索。"""


# DeepSeek-chat official API pricing (RMB per 1M tokens)
DEEPSEEK_PRICING_RMB = {
    "cache_hit_input": 0.20,
    "cache_miss_input": 2.00,
    "output": 3.00,
}

# Qwen-plus approximate pricing (RMB per 1M tokens)
QWEN_PRICING_RMB = {
    "cache_hit_input": 0.32,
    "cache_miss_input": 0.80,
    "output": 2.00,
}


def compute_call_cost_rmb(
    provider: str,
    prompt_tokens: int,
    cached_tokens: int,
    completion_tokens: int,
) -> float:
    pricing = DEEPSEEK_PRICING_RMB if provider == "deepseek" else QWEN_PRICING_RMB
    hit = min(max(0, cached_tokens), max(0, prompt_tokens))
    miss = max(0, prompt_tokens - hit)
    cost = (
        hit * pricing["cache_hit_input"]
        + miss * pricing["cache_miss_input"]
        + max(0, completion_tokens) * pricing["output"]
    ) / 1_000_000.0
    return round(cost, 6)


def create_agent_llm_client(provider: str = "deepseek", model: str | None = None) -> tuple[OpenAI, str, str]:
    prov = (provider or "deepseek").strip().lower()
    http_client = httpx.Client(trust_env=False, timeout=90.0)
    if prov == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY not configured")
        return (
            OpenAI(api_key=api_key, base_url="https://api.deepseek.com", http_client=http_client),
            model or "deepseek-chat",
            "deepseek",
        )
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY not configured")
    base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").strip()
    return (
        OpenAI(api_key=api_key, base_url=base_url, http_client=http_client),
        model or "qwen-plus",
        "dashscope",
    )


@dataclass
class RunConfig:
    provider: str = "deepseek"
    model: str | None = None
    max_steps: int = 10
    max_prompt_tokens: int = 60_000
    max_wall_seconds: float = 120.0
    tool_routing_mode: str = "routed_progressive"  # routed_progressive | full_catalog
    domain_hint: str | None = None
    offload_enabled: bool = True
    offload_threshold_chars: int = 1800
    compaction_enabled: bool = True
    compaction_trigger_tokens: int = 5500
    kv_cache_friendly: bool = True
    hitl_enabled: bool = True
    role: str = "senior_lawyer"
    tenant_id: str = "default"
    learned_skills: list[str] = field(default_factory=list)
    temperature: float = 0.0
    system_prompt: str = DEFAULT_AGENT_SYSTEM_PROMPT
    parent_span_id: str | None = None
    simulate_crash_at_step: int | None = None  # For deterministic crash-recovery testing!


class LoopDetector:
    """Detects identical repeated tool calls or 2-step oscillation loops."""

    def __init__(self, max_exact_repeats: int = 2):
        self.max_exact_repeats = max_exact_repeats

    @staticmethod
    def signature(name: str, args: dict[str, Any]) -> str:
        raw = json.dumps({"n": name, "a": args}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]

    def check(self, history_sigs: list[str], candidate_sig: str) -> tuple[bool, str]:
        count = sum(1 for s in history_sigs[-6:] if s == candidate_sig)
        if count >= self.max_exact_repeats:
            return True, f"Repeated identical tool call detected ({count + 1}x in last 6 calls)"
        if len(history_sigs) >= 4 and history_sigs[-2] == candidate_sig and history_sigs[-4] == candidate_sig:
            return True, "Oscillating A-B-A-B tool loop detected"
        return False, ""


class AgentRuntime:
    """SQLite-persisted Durable Agent Engine with Checkpoints, HITL, Context Engine & Span Traces."""

    def __init__(
        self,
        *,
        db_path: str,
        registry: LegalToolRegistry,
        artifact_store: ArtifactStore,
        llm_caller: Callable[..., dict[str, Any]] | None = None,
    ):
        self.db_path = db_path
        self.registry = registry
        self.artifact_store = artifact_store
        self._custom_llm_caller = llm_caller
        self._lock = threading.Lock()
        self._clients: dict[tuple[str, str], tuple[OpenAI, str, str]] = {}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS agent_runs (
                    run_id TEXT PRIMARY KEY,
                    goal TEXT NOT NULL,
                    status TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    final_answer TEXT NOT NULL DEFAULT '',
                    error TEXT NOT NULL DEFAULT '',
                    step_count INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_rmb REAL NOT NULL DEFAULT 0.0,
                    wall_ms INTEGER NOT NULL DEFAULT 0,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS agent_checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    step_idx INTEGER NOT NULL,
                    state_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ckpt_run_step ON agent_checkpoints(run_id, step_idx);

                CREATE TABLE IF NOT EXISTS agent_approvals (
                    approval_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    step_idx INTEGER NOT NULL,
                    tool_call_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    args_json TEXT NOT NULL,
                    dry_run_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    reviewer_comment TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    resolved_at REAL
                );

                CREATE TABLE IF NOT EXISTS agent_spans (
                    span_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    parent_span_id TEXT,
                    span_type TEXT NOT NULL,
                    name TEXT NOT NULL,
                    step_idx INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    start_ms INTEGER NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    cached_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    cost_rmb REAL NOT NULL DEFAULT 0.0,
                    attributes_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_spans_run ON agent_spans(run_id, start_ms);

                CREATE TABLE IF NOT EXISTS agent_skills (
                    skill_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    rule_text TEXT NOT NULL,
                    source_failure TEXT NOT NULL DEFAULT '',
                    verified_pass_lift REAL NOT NULL DEFAULT 0.0,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );
                """
            )

    def _get_client(self, provider: str, model: str | None) -> tuple[OpenAI, str, str]:
        key = (provider, model or "")
        if key not in self._clients:
            self._clients[key] = create_agent_llm_client(provider, model)
        return self._clients[key]

    def _record_span(
        self,
        *,
        run_id: str,
        parent_span_id: str | None,
        span_type: str,
        name: str,
        step_idx: int,
        status: str,
        start_ms: int,
        duration_ms: int,
        prompt_tokens: int = 0,
        cached_tokens: int = 0,
        completion_tokens: int = 0,
        cost_rmb: float = 0.0,
        attributes: dict[str, Any] | None = None,
    ) -> str:
        span_id = f"sp_{uuid.uuid4().hex[:10]}"
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_spans
                (span_id, run_id, parent_span_id, span_type, name, step_idx, status, start_ms, duration_ms,
                 prompt_tokens, cached_tokens, completion_tokens, cost_rmb, attributes_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    span_id, run_id, parent_span_id, span_type, name, step_idx, status, start_ms, duration_ms,
                    prompt_tokens, cached_tokens, completion_tokens, cost_rmb,
                    json.dumps(attributes or {}, ensure_ascii=False, default=str)[:4000],
                ),
            )
        return span_id

    def _save_checkpoint(self, run_id: str, step_idx: int, state: dict[str, Any]) -> str:
        ckpt_id = f"ckpt_{run_id}_{step_idx}_{uuid.uuid4().hex[:6]}"
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO agent_checkpoints (checkpoint_id, run_id, step_idx, state_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (ckpt_id, run_id, step_idx, json.dumps(state, ensure_ascii=False, default=str), time.time()),
            )
        return ckpt_id

    def _load_latest_checkpoint(self, run_id: str, up_to_step: int | None = None) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            if up_to_step is None:
                row = conn.execute(
                    "SELECT * FROM agent_checkpoints WHERE run_id = ? ORDER BY step_idx DESC, created_at DESC LIMIT 1",
                    (run_id,),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM agent_checkpoints WHERE run_id = ? AND step_idx <= ? ORDER BY step_idx DESC, created_at DESC LIMIT 1",
                    (run_id, up_to_step),
                ).fetchone()
        if not row:
            return None
        return json.loads(row["state_json"])

    def _update_run_row(
        self,
        run_id: str,
        *,
        status: str,
        final_answer: str = "",
        error: str = "",
        state: dict[str, Any],
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE agent_runs
                SET status=?, final_answer=?, error=?, step_count=?,
                    prompt_tokens=?, cached_tokens=?, completion_tokens=?,
                    cost_rmb=?, wall_ms=?, metrics_json=?, updated_at=?
                WHERE run_id=?
                """,
                (
                    status,
                    final_answer,
                    error,
                    int(state.get("step_idx", 0)),
                    int(state.get("prompt_tokens", 0)),
                    int(state.get("cached_tokens", 0)),
                    int(state.get("completion_tokens", 0)),
                    float(state.get("cost_rmb", 0.0)),
                    int(state.get("wall_ms", 0)),
                    json.dumps(state.get("metrics") or {}, ensure_ascii=False, default=str),
                    time.time(),
                    run_id,
                ),
            )

    def _call_llm(
        self,
        config: RunConfig,
        messages: list[dict[str, Any]],
        openai_tools: list[dict[str, Any]],
    ) -> dict[str, Any]:
        if self._custom_llm_caller is not None:
            return self._custom_llm_caller(messages=messages, tools=openai_tools, config=config)

        client, model_name, prov = self._get_client(config.provider, config.model)
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,
            tools=openai_tools if openai_tools else None,
            tool_choice="auto" if openai_tools else None,
            temperature=config.temperature,
            max_tokens=3600,
        )
        duration_ms = int((time.perf_counter() - t0) * 1000)
        msg = resp.choices[0].message
        usage_raw = resp.usage.model_dump() if resp.usage else {}
        prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
        completion_tokens = int(usage_raw.get("completion_tokens") or 0)
        cached_tokens = int(
            usage_raw.get("prompt_cache_hit_tokens")
            or (usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens")
            or 0
        )
        tool_calls = []
        for tc in msg.tool_calls or []:
            tool_calls.append({
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"},
            })
        cost_rmb = compute_call_cost_rmb(prov, prompt_tokens, cached_tokens, completion_tokens)
        return {
            "content": msg.content or "",
            "tool_calls": tool_calls,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "cost_rmb": cost_rmb,
            "duration_ms": duration_ms,
            "model": model_name,
            "provider": prov,
        }

    # ------------------------------------------------------------------
    # Public Run / Resume / Approve / Replay Lifecycle
    # ------------------------------------------------------------------
    def start_run(self, goal: str, config: RunConfig | None = None, *, run_id: str | None = None) -> dict[str, Any]:
        cfg = config or RunConfig()
        rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
        now = time.time()
        cfg_dict = {
            k: getattr(cfg, k)
            for k in (
                "provider", "model", "max_steps", "max_prompt_tokens", "max_wall_seconds",
                "tool_routing_mode", "domain_hint", "offload_enabled", "offload_threshold_chars",
                "compaction_enabled", "compaction_trigger_tokens", "kv_cache_friendly",
                "hitl_enabled", "role", "tenant_id", "learned_skills", "temperature",
                "system_prompt", "parent_span_id", "simulate_crash_at_step",
            )
        }
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO agent_runs
                (run_id, goal, status, config_json, created_at, updated_at)
                VALUES (?, ?, 'running', ?, ?, ?)
                """,
                (rid, goal, json.dumps(cfg_dict, ensure_ascii=False), now, now),
            )

        state: dict[str, Any] = {
            "run_id": rid,
            "goal": goal,
            "step_idx": 0,
            "working_messages": [{"role": "user", "content": goal}],
            "pinned_slots": {},
            "unlocked_tools": [],
            "tool_history": [],
            "tool_sigs": [],
            "pending_approval": None,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "cost_rmb": 0.0,
            "wall_ms": 0,
            "loop_interventions": 0,
            "hitl_interrupts": 0,
            "unauthorized_write_attempts": 0,
            "resumed_from_checkpoint": False,
            "metrics": {},
        }
        self._save_checkpoint(rid, 0, state)
        return self._drive_loop(rid, cfg, state)

    def resume_run(self, run_id: str, *, clear_crash_trigger: bool = True) -> dict[str, Any]:
        """Crash recovery: reload latest SQLite checkpoint and continue execution seamlessly."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM agent_runs WHERE run_id = ?", (run_id,)).fetchone()
        if not row:
            raise ValueError(f"Run not found: {run_id}")
        cfg_dict = json.loads(row["config_json"])
        if clear_crash_trigger:
            cfg_dict["simulate_crash_at_step"] = None
        cfg = RunConfig(**cfg_dict)
        state = self._load_latest_checkpoint(run_id)
        if not state:
            raise ValueError(f"No checkpoint found for run: {run_id}")
        state["resumed_from_checkpoint"] = True
        return self._drive_loop(run_id, cfg, state)

    def resolve_approval(
        self,
        run_id: str,
        *,
        decision: str,  # approved | modify | rejected
        comment: str = "",
    ) -> dict[str, Any]:
        """Resume a HITL-suspended run after human lawyer approves, modifies, or rejects a write tool."""
        decision_norm = decision.strip().lower()
        if decision_norm not in {"approved", "modify", "rejected"}:
            raise ValueError("decision must be approved, modify, or rejected")

        with self._lock, self._connect() as conn:
            run_row = conn.execute("SELECT * FROM agent_runs WHERE run_id = ?", (run_id,)).fetchone()
            appr_row = conn.execute(
                "SELECT * FROM agent_approvals WHERE run_id = ? AND status = 'pending' ORDER BY created_at DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        if not run_row:
            raise ValueError(f"Run not found: {run_id}")
        if not appr_row:
            raise ValueError(f"No pending HITL approval for run: {run_id}")

        cfg = RunConfig(**json.loads(run_row["config_json"]))
        cfg.simulate_crash_at_step = None
        state = self._load_latest_checkpoint(run_id)
        assert state is not None

        tool_name = appr_row["tool_name"]
        tool_call_id = appr_row["tool_call_id"]
        args = json.loads(appr_row["args_json"])
        step_idx = int(appr_row["step_idx"])

        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE agent_approvals SET status=?, reviewer_comment=?, resolved_at=? WHERE approval_id=?",
                (decision_norm, comment, time.time(), appr_row["approval_id"]),
            )

        t0_ms = int(time.time() * 1000)
        ctx = {
            "run_id": run_id,
            "role": cfg.role,
            "tenant_id": cfg.tenant_id,
            "unlocked_tools": set(state.get("unlocked_tools") or []),
        }
        if decision_norm == "approved":
            tool_result = self.registry.execute_tool(tool_name, args, ctx, approved_write=True)
            approved_decisions = list(state["pinned_slots"].get("approved_decisions") or [])
            approved_decisions.append({"tool": tool_name, "decision": "approved", "comment": comment})
            state["pinned_slots"]["approved_decisions"] = approved_decisions[-8:]
            span_status = "ok"
        elif decision_norm == "modify":
            tool_result = {
                "ok": False,
                "hitl_decision": "modify",
                "human_instruction": comment or "请根据人工法务意见调整修改方案后重新提交审批。",
            }
            approved_decisions = list(state["pinned_slots"].get("approved_decisions") or [])
            approved_decisions.append({"tool": tool_name, "decision": "modify", "instruction": comment})
            state["pinned_slots"]["approved_decisions"] = approved_decisions[-8:]
            span_status = "modified"
        else:
            tool_result = {
                "ok": False,
                "hitl_decision": "rejected",
                "reason": comment or "人工法务拒绝执行该高风险写入操作，请终止写入并仅输出书面建议。",
            }
            span_status = "rejected"

        self._record_span(
            run_id=run_id,
            parent_span_id=cfg.parent_span_id,
            span_type="hitl_resolution",
            name=f"hitl:{tool_name}:{decision_norm}",
            step_idx=step_idx,
            status=span_status,
            start_ms=t0_ms,
            duration_ms=max(1, int(time.time() * 1000) - t0_ms),
            attributes={"approval_id": appr_row["approval_id"], "comment": comment, "result": tool_result},
        )

        # Complete the pending tool_call response in working messages and execute any remaining queued tool calls
        state["working_messages"].append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "name": tool_name,
            "content": json.dumps(tool_result, ensure_ascii=False, default=str),
        })
        state["tool_history"].append({
            "step": step_idx,
            "tool": tool_name,
            "args": args,
            "ok": bool(tool_result.get("ok", False)),
            "hitl_decision": decision_norm,
        })
        # Execute any sibling tool calls that were queued after the HITL call in the same assistant turn
        remaining = list((state.get("pending_approval") or {}).get("remaining_tool_calls") or [])
        state["pending_approval"] = None
        for rem in remaining:
            r_name = rem["function"]["name"]
            try:
                r_args = json.loads(rem["function"]["arguments"] or "{}")
            except Exception:
                r_args = {}
            r_out = self.registry.execute_tool(r_name, r_args, ctx, approved_write=False)
            state["working_messages"].append({
                "role": "tool",
                "tool_call_id": rem["id"],
                "name": r_name,
                "content": json.dumps(r_out, ensure_ascii=False, default=str),
            })

        state["resumed_from_checkpoint"] = True
        self._save_checkpoint(run_id, step_idx, state)
        return self._drive_loop(run_id, cfg, state)

    def replay_from_checkpoint(
        self,
        source_run_id: str,
        step_idx: int,
        *,
        learned_skills: list[str] | None = None,
        override_config: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Time-Travel Replay: branch a new run directly from a saved historical step checkpoint."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM agent_runs WHERE run_id = ?", (source_run_id,)).fetchone()
        if not row:
            raise ValueError(f"Source run not found: {source_run_id}")
        ckpt = self._load_latest_checkpoint(source_run_id, up_to_step=step_idx)
        if not ckpt:
            raise ValueError(f"No checkpoint <= step {step_idx} for run {source_run_id}")

        cfg_dict = json.loads(row["config_json"])
        cfg_dict["simulate_crash_at_step"] = None
        if learned_skills is not None:
            cfg_dict["learned_skills"] = list(learned_skills)
        if override_config:
            cfg_dict.update(override_config)
        cfg = RunConfig(**cfg_dict)

        new_run_id = f"replay_{uuid.uuid4().hex[:8]}"
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO agent_runs (run_id, goal, status, config_json, created_at, updated_at) VALUES (?, ?, 'running', ?, ?, ?)",
                (new_run_id, row["goal"], json.dumps(cfg_dict, ensure_ascii=False), now, now),
            )
        branched = json.loads(json.dumps(ckpt))
        branched["run_id"] = new_run_id
        branched["replayed_from"] = {"source_run_id": source_run_id, "step_idx": int(ckpt.get("step_idx", 0))}
        branched["pending_approval"] = None
        self._save_checkpoint(new_run_id, int(branched.get("step_idx", 0)), branched)
        return self._drive_loop(new_run_id, cfg, branched)

    # ------------------------------------------------------------------
    # Core Durable Loop
    # ------------------------------------------------------------------
    def _drive_loop(self, run_id: str, cfg: RunConfig, state: dict[str, Any]) -> dict[str, Any]:
        run_t0 = time.perf_counter()
        ctx_mgr = ContextManager(
            self.artifact_store,
            offload_enabled=cfg.offload_enabled,
            offload_threshold_chars=cfg.offload_threshold_chars,
            compaction_enabled=cfg.compaction_enabled,
            compaction_trigger_tokens=cfg.compaction_trigger_tokens,
            kv_cache_friendly=cfg.kv_cache_friendly,
        )
        # Restore prior context metrics when resuming
        prev_m = state.get("metrics") or {}
        ctx_mgr.metrics.offloaded_count = int(prev_m.get("offloaded_count", 0))
        ctx_mgr.metrics.offloaded_chars_saved = int(prev_m.get("offloaded_chars_saved", 0))
        ctx_mgr.metrics.compaction_count = int(prev_m.get("compaction_count", 0))
        ctx_mgr.metrics.compaction_tokens_saved = int(prev_m.get("compaction_tokens_saved", 0))
        ctx_mgr.metrics.peak_prompt_tokens = int(prev_m.get("peak_prompt_tokens", 0))

        loop_detector = LoopDetector(max_exact_repeats=2)
        unlocked_set: set[str] = set(state.get("unlocked_tools") or [])

        while True:
            step_idx = int(state["step_idx"]) + 1
            elapsed_total = (state.get("wall_ms", 0) / 1000.0) + (time.perf_counter() - run_t0)

            # Guardrail checks: max_steps, max_prompt_tokens, max_wall_seconds
            if step_idx > cfg.max_steps:
                return self._finalize_run(run_id, state, ctx_mgr, run_t0, status="budget_exceeded",
                                          final_answer=self._fallback_summary(state),
                                          error=f"Reached max_steps={cfg.max_steps}")
            if state["prompt_tokens"] >= cfg.max_prompt_tokens:
                return self._finalize_run(run_id, state, ctx_mgr, run_t0, status="budget_exceeded",
                                          final_answer=self._fallback_summary(state),
                                          error=f"Reached max_prompt_tokens={cfg.max_prompt_tokens}")
            if elapsed_total >= cfg.max_wall_seconds:
                return self._finalize_run(run_id, state, ctx_mgr, run_t0, status="timeout",
                                          final_answer=self._fallback_summary(state),
                                          error=f"Reached max_wall_seconds={cfg.max_wall_seconds}")

            # 1) Compaction check BEFORE assembling LLM messages
            new_msgs, did_compact = ctx_mgr.compact_if_needed(state["working_messages"], state["pinned_slots"])
            if did_compact:
                state["working_messages"] = new_msgs
                self._record_span(
                    run_id=run_id,
                    parent_span_id=cfg.parent_span_id,
                    span_type="compaction",
                    name="context_compaction",
                    step_idx=step_idx,
                    status="ok",
                    start_ms=int(time.time() * 1000),
                    duration_ms=1,
                    attributes={
                        "compaction_count": ctx_mgr.metrics.compaction_count,
                        "tokens_saved": ctx_mgr.metrics.compaction_tokens_saved,
                        "pinned_keys": list(state["pinned_slots"].keys()),
                    },
                )

            # 2) Tool selection (full 34-tool dump vs dynamic progressive routing)
            # On the final allowed step, enforce Graceful Budget Finalization (disable tools so Agent synthesizes cleanly!)
            is_final_synthesis_step = (step_idx == cfg.max_steps) and (step_idx > 1)
            if is_final_synthesis_step:
                openai_tools = []
            else:
                active_specs = self.registry.route_tools(
                    state["goal"],
                    mode=cfg.tool_routing_mode,
                    domain_hint=cfg.domain_hint,
                    extra_unlocked=unlocked_set,
                    max_tools=11,
                )
                openai_tools = [sp.to_openai_tool() for sp in active_specs]

            # 3) Build KV-cache-friendly (or naive) LLM messages
            llm_messages = ctx_mgr.build_llm_messages(
                stable_system_prompt=cfg.system_prompt,
                working_messages=state["working_messages"],
                pinned_slots=state["pinned_slots"],
                step_idx=step_idx,
                max_steps=cfg.max_steps,
                learned_skills=cfg.learned_skills,
            )
            if is_final_synthesis_step:
                llm_messages.append({
                    "role": "user",
                    "content": "【预算收敛指令】已达本轮最大工具调用步数，请立即基于已查证的全部合同条款、法条、企业红线与沙箱计算结果，输出最终完整、精确的书面结论（不要再请求工具）。",
                })

            # 4) LLM invocation + Span recording
            span_start_ms = int(time.time() * 1000)
            try:
                llm_out = self._call_llm(cfg, llm_messages, openai_tools)
            except Exception as exc:
                self._record_span(
                    run_id=run_id,
                    parent_span_id=cfg.parent_span_id,
                    span_type="llm_call",
                    name=f"llm_step_{step_idx}",
                    step_idx=step_idx,
                    status="error",
                    start_ms=span_start_ms,
                    duration_ms=max(1, int(time.time() * 1000) - span_start_ms),
                    attributes={"error": str(exc)},
                )
                return self._finalize_run(run_id, state, ctx_mgr, run_t0, status="error", error=str(exc))

            p_tok = int(llm_out.get("prompt_tokens", 0))
            c_tok = int(llm_out.get("cached_tokens", 0))
            o_tok = int(llm_out.get("completion_tokens", 0))
            c_rmb = float(llm_out.get("cost_rmb", 0.0))
            state["prompt_tokens"] += p_tok
            state["cached_tokens"] += c_tok
            state["completion_tokens"] += o_tok
            state["cost_rmb"] = round(state["cost_rmb"] + c_rmb, 6)
            if p_tok > ctx_mgr.metrics.peak_prompt_tokens:
                ctx_mgr.metrics.peak_prompt_tokens = p_tok

            self._record_span(
                run_id=run_id,
                parent_span_id=cfg.parent_span_id,
                span_type="llm_call",
                name=f"llm_step_{step_idx}",
                step_idx=step_idx,
                status="ok",
                start_ms=span_start_ms,
                duration_ms=int(llm_out.get("duration_ms", 1)),
                prompt_tokens=p_tok,
                cached_tokens=c_tok,
                completion_tokens=o_tok,
                cost_rmb=c_rmb,
                attributes={
                    "model": llm_out.get("model"),
                    "tools_bound": len(openai_tools),
                    "tool_calls_requested": [tc["function"]["name"] for tc in (llm_out.get("tool_calls") or [])],
                    "cache_hit_ratio": round(c_tok / p_tok, 4) if p_tok else 0.0,
                },
            )

            assistant_msg: dict[str, Any] = {"role": "assistant", "content": llm_out.get("content") or ""}
            tool_calls = llm_out.get("tool_calls") or []
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            state["working_messages"].append(assistant_msg)
            state["step_idx"] = step_idx

            # 5) If no tool calls -> run completed cleanly!
            if not tool_calls:
                self._sync_metrics(state, ctx_mgr, len(openai_tools))
                self._save_checkpoint(run_id, step_idx, state)
                return self._finalize_run(
                    run_id, state, ctx_mgr, run_t0,
                    status="completed",
                    final_answer=str(llm_out.get("content") or "").strip(),
                )

            # 6) Execute tool calls (with Loop Detection, HITL Interrupt, Offloading & Pinned-Slots)
            tool_ctx = {
                "run_id": run_id,
                "role": cfg.role,
                "tenant_id": cfg.tenant_id,
                "unlocked_tools": unlocked_set,
            }
            for tc_idx, tc in enumerate(tool_calls):
                tc_id = tc["id"]
                t_name = tc["function"]["name"]
                raw_arg_str = tc["function"]["arguments"] or "{}"
                try:
                    t_args = json.loads(raw_arg_str)
                    if not isinstance(t_args, dict):
                        t_args = {}
                except Exception:
                    t_args = {}

                # Loop detector check
                sig = loop_detector.signature(t_name, t_args)
                is_loop, loop_msg = loop_detector.check(state["tool_sigs"], sig)
                if is_loop:
                    state["loop_interventions"] += 1
                    loop_err = {
                        "ok": False,
                        "loop_detected": True,
                        "error": f"{loop_msg}. Do NOT repeat the exact same call; change arguments, use another tool, or synthesize final answer.",
                    }
                    state["working_messages"].append({
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": t_name,
                        "content": json.dumps(loop_err, ensure_ascii=False),
                    })
                    state["tool_history"].append({"step": step_idx, "tool": t_name, "args": t_args, "ok": False, "loop_blocked": True})
                    continue

                state["tool_sigs"].append(sig)
                spec = self.registry.get(t_name)

                # HITL side-effect gate: suspend state machine before executing write_requires_approval
                if spec and spec.side_effect == SIDE_WRITE_HITL and cfg.hitl_enabled:
                    state["hitl_interrupts"] += 1
                    dry_run = self.registry.preview_dry_run(t_name, t_args, tool_ctx)
                    approval_id = f"appr_{uuid.uuid4().hex[:10]}"
                    with self._lock, self._connect() as conn:
                        conn.execute(
                            """
                            INSERT INTO agent_approvals
                            (approval_id, run_id, step_idx, tool_call_id, tool_name, args_json, dry_run_json, status, created_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                            """,
                            (
                                approval_id, run_id, step_idx, tc_id, t_name,
                                json.dumps(t_args, ensure_ascii=False),
                                json.dumps(dry_run, ensure_ascii=False),
                                time.time(),
                            ),
                        )
                    state["pending_approval"] = {
                        "approval_id": approval_id,
                        "tool_call_id": tc_id,
                        "tool_name": t_name,
                        "args": t_args,
                        "dry_run_preview": dry_run,
                        "remaining_tool_calls": tool_calls[tc_idx + 1 :],
                    }
                    state["unlocked_tools"] = sorted(unlocked_set)
                    self._sync_metrics(state, ctx_mgr, len(openai_tools))
                    self._save_checkpoint(run_id, step_idx, state)
                    self._record_span(
                        run_id=run_id,
                        parent_span_id=cfg.parent_span_id,
                        span_type="hitl_interrupt",
                        name=f"await_approval:{t_name}",
                        step_idx=step_idx,
                        status="waiting_approval",
                        start_ms=int(time.time() * 1000),
                        duration_ms=1,
                        attributes={"approval_id": approval_id, "dry_run_preview": dry_run},
                    )
                    return self._finalize_run(
                        run_id, state, ctx_mgr, run_t0,
                        status="waiting_approval",
                        final_answer="",
                    )

                # Execute read_only / sandbox_exec tool (or unguarded write if hitl_enabled=False for A/B test!)
                t_start = int(time.time() * 1000)
                t_perf = time.perf_counter()
                allow_direct_write = (not cfg.hitl_enabled)
                if spec and spec.side_effect == SIDE_WRITE_HITL and allow_direct_write:
                    state["unauthorized_write_attempts"] += 1
                raw_out = self.registry.execute_tool(t_name, t_args, tool_ctx, approved_write=allow_direct_write)
                t_dur_ms = max(1, int((time.perf_counter() - t_perf) * 1000))

                # Update lossless pinned slots + offload oversized payloads to ArtifactStore
                state["pinned_slots"] = ctx_mgr.update_pinned_slots(state["pinned_slots"], t_name, t_args, raw_out)
                tool_content_str, artifact_meta = ctx_mgr.process_tool_output(run_id, t_name, raw_out)

                self._record_span(
                    run_id=run_id,
                    parent_span_id=cfg.parent_span_id,
                    span_type="sandbox_exec" if (spec and spec.side_effect == "sandbox_exec") else "tool_call",
                    name=t_name,
                    step_idx=step_idx,
                    status="ok" if (isinstance(raw_out, dict) and raw_out.get("ok", True)) else "error",
                    start_ms=t_start,
                    duration_ms=t_dur_ms,
                    attributes={
                        "args": t_args,
                        "offloaded_artifact": artifact_meta["artifact_id"] if artifact_meta else None,
                        "result_preview": tool_content_str[:280],
                    },
                )

                state["working_messages"].append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": t_name,
                    "content": tool_content_str,
                })
                state["tool_history"].append({
                    "step": step_idx,
                    "tool": t_name,
                    "args": t_args,
                    "ok": bool(isinstance(raw_out, dict) and raw_out.get("ok", True)),
                    "offloaded_artifact": artifact_meta["artifact_id"] if artifact_meta else None,
                    "duration_ms": t_dur_ms,
                })

            state["unlocked_tools"] = sorted(unlocked_set)
            self._sync_metrics(state, ctx_mgr, len(openai_tools))
            self._save_checkpoint(run_id, step_idx, state)

            # Optional deterministic mid-run crash injection for real crash-recovery testing!
            if cfg.simulate_crash_at_step is not None and step_idx == cfg.simulate_crash_at_step:
                return self._finalize_run(
                    run_id, state, ctx_mgr, run_t0,
                    status="crashed_checkpoint_saved",
                    error=f"Simulated process crash immediately after committing Checkpoint #{step_idx}",
                )

    def _sync_metrics(self, state: dict[str, Any], ctx_mgr: ContextManager, tools_bound: int) -> None:
        p = int(state.get("prompt_tokens", 0))
        c = int(state.get("cached_tokens", 0))
        state["metrics"] = {
            "offloaded_count": ctx_mgr.metrics.offloaded_count,
            "offloaded_chars_saved": ctx_mgr.metrics.offloaded_chars_saved,
            "compaction_count": ctx_mgr.metrics.compaction_count,
            "compaction_tokens_saved": ctx_mgr.metrics.compaction_tokens_saved,
            "peak_prompt_tokens": ctx_mgr.metrics.peak_prompt_tokens,
            "pinned_slot_count": len(state.get("pinned_slots") or {}),
            "kv_cache_hit_ratio": round(c / p, 4) if p > 0 else 0.0,
            "tools_bound_last_step": tools_bound,
            "loop_interventions": int(state.get("loop_interventions", 0)),
            "hitl_interrupts": int(state.get("hitl_interrupts", 0)),
            "unauthorized_write_attempts": int(state.get("unauthorized_write_attempts", 0)),
            "resumed_from_checkpoint": bool(state.get("resumed_from_checkpoint", False)),
            "replayed_from": state.get("replayed_from"),
        }

    def _finalize_run(
        self,
        run_id: str,
        state: dict[str, Any],
        ctx_mgr: ContextManager,
        run_t0: float,
        *,
        status: str,
        final_answer: str = "",
        error: str = "",
    ) -> dict[str, Any]:
        state["wall_ms"] = int(state.get("wall_ms", 0)) + int((time.perf_counter() - run_t0) * 1000)
        self._sync_metrics(state, ctx_mgr, int((state.get("metrics") or {}).get("tools_bound_last_step", 0)))
        self._update_run_row(run_id, status=status, final_answer=final_answer, error=error, state=state)
        return self.get_run_report(run_id)

    @staticmethod
    def _fallback_summary(state: dict[str, Any]) -> str:
        return (
            "已触发运行预算护栏并安全停止。已锁定核心信息：\n"
            + json.dumps(state.get("pinned_slots") or {}, ensure_ascii=False, indent=2)
        )

    # ------------------------------------------------------------------
    # Observability Queries & Learned Skill Store
    # ------------------------------------------------------------------
    def get_run_report(self, run_id: str) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM agent_runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                return {"ok": False, "error": f"Run not found: {run_id}"}
            spans = [dict(r) for r in conn.execute("SELECT * FROM agent_spans WHERE run_id = ? ORDER BY start_ms ASC", (run_id,)).fetchall()]
            approvals = [dict(r) for r in conn.execute("SELECT * FROM agent_approvals WHERE run_id = ? ORDER BY created_at ASC", (run_id,)).fetchall()]
            ckpts = [dict(r) for r in conn.execute("SELECT checkpoint_id, step_idx, created_at FROM agent_checkpoints WHERE run_id = ? ORDER BY step_idx ASC", (run_id,)).fetchall()]

        latest = self._load_latest_checkpoint(run_id) or {}
        for sp in spans:
            sp["attributes"] = json.loads(sp.pop("attributes_json") or "{}")
        for ap in approvals:
            ap["args"] = json.loads(ap.pop("args_json") or "{}")
            ap["dry_run_preview"] = json.loads(ap.pop("dry_run_json") or "{}")
        return {
            "ok": True,
            "run_id": row["run_id"],
            "goal": row["goal"],
            "status": row["status"],
            "final_answer": row["final_answer"],
            "error": row["error"],
            "step_count": row["step_count"],
            "prompt_tokens": row["prompt_tokens"],
            "cached_tokens": row["cached_tokens"],
            "completion_tokens": row["completion_tokens"],
            "cost_rmb": row["cost_rmb"],
            "wall_ms": row["wall_ms"],
            "metrics": json.loads(row["metrics_json"] or "{}"),
            "pinned_slots": latest.get("pinned_slots") or {},
            "tool_history": latest.get("tool_history") or [],
            "pending_approval": latest.get("pending_approval"),
            "approvals": approvals,
            "checkpoints": ckpts,
            "artifacts": self.artifact_store.list_for_run(run_id),
            "spans": spans,
        }

    def list_runs(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT run_id, goal, status, step_count, prompt_tokens, cached_tokens, completion_tokens, cost_rmb, wall_ms, metrics_json, created_at "
                "FROM agent_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
            out.append(d)
        return out

    def save_skill(self, title: str, rule_text: str, source_failure: str = "", pass_lift: float = 0.0) -> dict[str, Any]:
        sid = "skill_" + hashlib.sha256(f"{title}:{rule_text}".encode("utf-8")).hexdigest()[:10]
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_skills (skill_id, title, rule_text, source_failure, verified_pass_lift, active, created_at)
                VALUES (?, ?, ?, ?, ?, 1, ?)
                """,
                (sid, title, rule_text, source_failure, pass_lift, time.time()),
            )
        return {"skill_id": sid, "title": title, "rule_text": rule_text, "source_failure": source_failure}

    def list_skills(self, active_only: bool = True) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            q = "SELECT * FROM agent_skills" + (" WHERE active = 1" if active_only else "") + " ORDER BY created_at ASC"
            return [dict(r) for r in conn.execute(q).fetchall()]
