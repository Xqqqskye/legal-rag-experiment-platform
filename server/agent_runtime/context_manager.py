"""Context Engineering Engine: Artifact Offloading, Pinned-Slot Compaction & KV-Cache Layout.

Addresses the top production failure modes of long-horizon multi-step agents:
1. Tool Output Offloading: oversized tool payloads (> threshold chars) are stored in
   SQLite/ArtifactStore and replaced in-context with a compact preview + artifact handle.
2. Three-Tier Memory + Pinned-Slot Structured Compaction:
   - Working Memory (active rolling conversation turns)
   - Episodic Memory (`pinned_slots`: dates, contract totals, parties, verified statutes,
     human approval decisions — guaranteed lossless across compaction)
   - Semantic Memory (procedural learned skills & enterprise redlines)
3. KV-Cache Friendly Prefix Layout:
   - `kv_cache_friendly=True`: System prompt + tool catalog stay byte-identical at prefix `[0..N]`;
     dynamic runtime state (pinned slots, step budget, timestamp) is injected ONLY at the tail.
   - `kv_cache_friendly=False`: Naive anti-pattern mutating system prompt every step (for real A/B).
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any


def estimate_tokens(text: str) -> int:
    """Fast bilingual token estimator (~1.3 chars/token for Chinese, ~4 chars/token ASCII)."""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return int(ascii_chars / 3.8 + non_ascii / 1.35) + 4


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    total = 0
    for msg in messages:
        total += 6
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_tokens(content)
        elif content is not None:
            total += estimate_tokens(json.dumps(content, ensure_ascii=False))
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            total += estimate_tokens(str(fn.get("name") or ""))
            total += estimate_tokens(str(fn.get("arguments") or ""))
    return total


class ArtifactStore:
    """SQLite-persisted store for offloaded tool outputs and generated deliverables."""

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
                CREATE TABLE IF NOT EXISTS agent_artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    mime_type TEXT NOT NULL DEFAULT 'text/plain',
                    content TEXT NOT NULL,
                    char_len INTEGER NOT NULL,
                    line_count INTEGER NOT NULL,
                    summary TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_agent_artifacts_run ON agent_artifacts(run_id)"
            )

    def put(
        self,
        run_id: str,
        tool_name: str,
        content: str,
        mime_type: str = "text/plain",
        summary: str = "",
    ) -> dict[str, Any]:
        raw = str(content or "")
        digest = hashlib.sha256(f"{run_id}:{tool_name}:{time.time_ns()}:{raw[:200]}".encode("utf-8")).hexdigest()[:10]
        artifact_id = f"art_{digest}"
        lines = raw.splitlines() or [""]
        clean_summary = summary.strip() or self._auto_summary(raw, tool_name)
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO agent_artifacts
                (artifact_id, run_id, tool_name, mime_type, content, char_len, line_count, summary, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (artifact_id, run_id, tool_name, mime_type, raw, len(raw), len(lines), clean_summary, now),
            )
        return {
            "artifact_id": artifact_id,
            "uri": f"artifact://{run_id}/{artifact_id}",
            "tool_name": tool_name,
            "char_len": len(raw),
            "line_count": len(lines),
            "summary": clean_summary,
        }

    @staticmethod
    def _auto_summary(raw: str, tool_name: str) -> str:
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        head = " | ".join(lines[:3])[:260]
        return f"[{tool_name}] {len(raw)} chars / {len(lines)} lines. Head: {head}"

    def read_lines(self, artifact_id: str, start_line: int = 1, end_line: int = 60) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM agent_artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
        if not row:
            return {"ok": False, "error": f"Artifact not found: {artifact_id}"}
        lines = str(row["content"]).splitlines()
        total = len(lines)
        s = max(1, int(start_line))
        e = min(total, max(s, int(end_line)))
        sliced = [f"L{idx}: {lines[idx - 1]}" for idx in range(s, e + 1)]
        return {
            "ok": True,
            "artifact_id": artifact_id,
            "tool_name": row["tool_name"],
            "start_line": s,
            "end_line": e,
            "total_lines": total,
            "text": "\n".join(sliced),
        }

    def search(self, artifact_id: str, pattern: str, max_hits: int = 12) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM agent_artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
        if not row:
            return {"ok": False, "error": f"Artifact not found: {artifact_id}"}
        lines = str(row["content"]).splitlines()
        hits: list[dict[str, Any]] = []
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pattern), re.IGNORECASE)
        for idx, line in enumerate(lines, start=1):
            if rx.search(line):
                ctx_start = max(0, idx - 2)
                ctx_end = min(len(lines), idx + 1)
                hits.append({
                    "line": idx,
                    "match": line[:240],
                    "context": "\n".join(f"L{i+1}: {lines[i][:200]}" for i in range(ctx_start, ctx_end)),
                })
                if len(hits) >= max_hits:
                    break
        return {
            "ok": True,
            "artifact_id": artifact_id,
            "pattern": pattern,
            "hit_count": len(hits),
            "hits": hits,
        }

    def list_for_run(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT artifact_id, tool_name, mime_type, char_len, line_count, summary, created_at "
                "FROM agent_artifacts WHERE run_id = ? ORDER BY created_at ASC",
                (run_id,),
            ).fetchall()
        return [dict(r) for r in rows]


@dataclass
class ContextMetrics:
    offloaded_count: int = 0
    offloaded_chars_saved: int = 0
    compaction_count: int = 0
    compaction_tokens_saved: int = 0
    peak_prompt_tokens: int = 0
    pinned_slot_count: int = 0


_NEVER_OFFLOAD_TOOLS = frozenset({
    "discover_tools",
    "read_artifact",
    "search_artifact",
    "doc_list_files",
    "doc_list_outline",
    "doc_search",
    "doc_read_lines",
    "doc_diff_clauses",
    "python_sandbox",
    "civil_code_clause_audit",
    "jurisdiction_validity_check",
    "pipl_cross_border_check",
    "ip_background_ownership_check",
    "rbac_clearance_audit",
    "enterprise_redline_compare",
    "seal_and_handwriting_precedence",
    "calc_labor_severance_tool",
    "calc_lending_interest_tool",
    "calc_litigation_fee_tool",
    "calc_limitation_period_tool",
    "calc_overtime_wage_tool",
    "criminal_charge_statute_map",
    "propose_contract_redline",
    "export_annotated_docx",
})


class ContextManager:
    """Manages Context Engineering: Offloading, Pinned-Slot Compaction & KV-Cache Prefix."""

    def __init__(
        self,
        artifact_store: ArtifactStore,
        *,
        offload_enabled: bool = True,
        offload_threshold_chars: int = 1800,
        compaction_enabled: bool = True,
        compaction_trigger_tokens: int = 5500,
        keep_recent_messages: int = 6,
        kv_cache_friendly: bool = True,
    ):
        self.artifact_store = artifact_store
        self.offload_enabled = offload_enabled
        self.offload_threshold_chars = offload_threshold_chars
        self.compaction_enabled = compaction_enabled
        self.compaction_trigger_tokens = compaction_trigger_tokens
        self.keep_recent_messages = keep_recent_messages
        self.kv_cache_friendly = kv_cache_friendly
        self.metrics = ContextMetrics()

    def process_tool_output(
        self,
        run_id: str,
        tool_name: str,
        raw_result: Any,
    ) -> tuple[str, dict[str, Any] | None]:
        """Offload oversized bulk-retrieval payloads into ArtifactStore while never offloading compact index tools."""
        serialized = (
            raw_result
            if isinstance(raw_result, str)
            else json.dumps(raw_result, ensure_ascii=False, indent=2)
        )
        if (
            not self.offload_enabled
            or tool_name in _NEVER_OFFLOAD_TOOLS
            or len(serialized) <= self.offload_threshold_chars
        ):
            return serialized, None

        meta = self.artifact_store.put(run_id, tool_name, serialized, mime_type="application/json")
        # Build a compact high-signal preview preserving keys + artifact pointer while guaranteeing compression
        preview_cap = max(160, min(520, int(self.offload_threshold_chars * 0.35)))
        preview_lines = serialized.splitlines()[:14]
        preview = "\n".join(preview_lines)[:preview_cap]
        pointer_payload = json.dumps(
            {
                "offloaded_to_artifact": meta["artifact_id"],
                "original_chars": meta["char_len"],
                "total_lines": meta["line_count"],
                "hint": f"Summary shown below. Only call read_artifact('{meta['artifact_id']}', 1, 60) if key text is missing.",
                "preview": preview,
            },
            ensure_ascii=False,
        )
        saved = max(0, len(serialized) - len(pointer_payload))
        self.metrics.offloaded_count += 1
        self.metrics.offloaded_chars_saved += saved
        return pointer_payload, meta

    def update_pinned_slots(
        self,
        pinned_slots: dict[str, Any],
        tool_name: str,
        args: dict[str, Any],
        raw_result: Any,
    ) -> dict[str, Any]:
        """Deterministically extract & pin critical facts/numbers/statutes so compaction never loses them."""
        updated = dict(pinned_slots)
        if tool_name == "python_sandbox" and isinstance(raw_result, dict) and raw_result.get("ok"):
            calcs = list(updated.get("verified_calculations") or [])
            calcs.append({
                "result": raw_result.get("result_value"),
                "stdout": str(raw_result.get("stdout") or "")[:240],
            })
            updated["verified_calculations"] = calcs[-8:]
        elif tool_name in {"temporal_law_search", "law_retrieval", "law_check"} and isinstance(raw_result, dict):
            statutes = list(updated.get("verified_statutes") or [])
            for item in (raw_result.get("hits") or raw_result.get("results") or [])[:3]:
                title = item.get("title") or item.get("law_name") or item.get("article")
                if title:
                    label = f"{title} [{item.get('valid_from', '')}~{item.get('valid_to', '现行')}]"
                    if label not in statutes:
                        statutes.append(label)
            if raw_result.get("as_of_date"):
                updated["as_of_date"] = raw_result["as_of_date"]
            updated["verified_statutes"] = statutes[-12:]
        elif tool_name == "enterprise_kb_search" and isinstance(raw_result, dict):
            redlines = list(updated.get("enterprise_redlines") or [])
            for hit in (raw_result.get("hits") or [])[:3]:
                tag = f"{hit.get('doc_title', '')}: {str(hit.get('snippet') or hit.get('content') or '')[:120]}"
                if tag not in redlines:
                    redlines.append(tag)
            updated["enterprise_redlines"] = redlines[-8:]
        elif tool_name == "doc_list_outline" and isinstance(raw_result, dict) and raw_result.get("ok"):
            updated["active_doc"] = {
                "doc_id": raw_result.get("doc_id"),
                "title": raw_result.get("title"),
                "signing_date": raw_result.get("signing_date"),
                "total_lines": raw_result.get("total_lines"),
            }
        self.metrics.pinned_slot_count = len(updated)
        return updated

    def compact_if_needed(
        self,
        messages: list[dict[str, Any]],
        pinned_slots: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], bool]:
        """Compact middle tool-call history while preserving system prefix, user goal, pinned slots & tail."""
        if not self.compaction_enabled:
            return messages, False
        before_tokens = estimate_messages_tokens(messages)
        if before_tokens <= self.compaction_trigger_tokens or len(messages) <= self.keep_recent_messages + 2:
            return messages, False

        # Preserve initial user task (index 0 in working history) and recent coherent tool-call tail
        head = messages[:1]
        tail_start = max(1, len(messages) - self.keep_recent_messages)
        # Never cut in the middle of an assistant tool_calls -> tool response group
        while tail_start > 1 and messages[tail_start].get("role") == "tool":
            tail_start -= 1
        middle = messages[1:tail_start]
        tail = messages[tail_start:]
        if len(middle) < 2:
            return messages, False

        # Deterministic lossless-slot structured compaction summary
        tool_events: list[str] = []
        for m in middle:
            role = m.get("role")
            if role == "assistant" and m.get("tool_calls"):
                names = [tc.get("function", {}).get("name", "?") for tc in m["tool_calls"]]
                tool_events.append(f"Called {', '.join(names)}")
            elif role == "tool":
                tool_events.append(f"Observed {m.get('name', 'tool')}: {str(m.get('content', ''))[:140]}")
            elif role == "assistant" and m.get("content"):
                tool_events.append(f"Note: {str(m['content'])[:160]}")

        compacted_note = {
            "role": "user",
            "content": (
                "[CONTEXT_COMPACTION_CHECKPOINT]\n"
                f"Compressed {len(middle)} earlier turns to prevent Context Rot.\n"
                f"PINNED_SLOTS (Lossless Hard Constraints): {json.dumps(pinned_slots, ensure_ascii=False)}\n"
                "Earlier Trajectory Digest:\n- " + "\n- ".join(tool_events[-12:])
            ),
        }
        new_messages = head + [compacted_note] + tail
        after_tokens = estimate_messages_tokens(new_messages)
        saved = max(0, before_tokens - after_tokens)
        self.metrics.compaction_count += 1
        self.metrics.compaction_tokens_saved += saved
        return new_messages, True

    def build_llm_messages(
        self,
        stable_system_prompt: str,
        working_messages: list[dict[str, Any]],
        pinned_slots: dict[str, Any],
        step_idx: int,
        max_steps: int,
        learned_skills: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Assemble messages using KV-cache-friendly prefix vs naive dynamic system mutation."""
        skills_block = ""
        if learned_skills:
            skills_block = "\n\n【已验证程序性经验技能 (Procedural Skills)】\n" + "\n".join(
                f"{i + 1}. {s}" for i, s in enumerate(learned_skills)
            )
        full_stable_system = stable_system_prompt + skills_block

        if self.kv_cache_friendly:
            # Byte-identical system prefix across EVERY turn of the run -> maximizes server KV-Cache hits!
            assembled: list[dict[str, Any]] = [{"role": "system", "content": full_stable_system}]
            assembled.extend(working_messages)
            # Only append lightweight dynamic state at tail when pinned_slots exist & last msg isn't already tool
            if pinned_slots and assembled[-1].get("role") == "user":
                assembled[-1] = {
                    "role": "user",
                    "content": (
                        str(assembled[-1].get("content") or "")
                        + f"\n\n[Runtime State step={step_idx}/{max_steps} | pinned={json.dumps(pinned_slots, ensure_ascii=False)}]"
                    ),
                }
        else:
            # Anti-pattern baseline: mutates system prompt with step/timestamp/memory every turn -> breaks KV-Cache!
            mutated_system = (
                f"[turn={step_idx}/{max_steps} ts={time.time():.3f} run_nonce={step_idx * 997}]\n"
                + full_stable_system
                + f"\n[Current Memory Snapshot]: {json.dumps(pinned_slots, ensure_ascii=False)}"
            )
            assembled = [{"role": "system", "content": mutated_system}]
            assembled.extend(working_messages)

        est = estimate_messages_tokens(assembled)
        if est > self.metrics.peak_prompt_tokens:
            self.metrics.peak_prompt_tokens = est
        return assembled
