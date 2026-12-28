"""Production-grade Legal Agent Harness & Runtime Infrastructure.

Provides all six core Agent Engineering pillars on top of LegalRAG's domain engines:
1. Context Engineering: Artifact Offloading, Pinned-Slot Compaction, KV-Cache Prefix Layout.
2. Durable Execution & HITL: SQLite Checkpoints, Crash Recovery, Interrupt/Resume, Guardrails.
3. Agentic Search & Restricted Code Sandbox: File-first contract inspection + AST-gated Python sandbox.
4. Tool Governance & Standard MCP: 32-tool catalog, dynamic routing, idempotency, MCP JSON-RPC 2.0.
5. Context-Isolated Multi-Agent: Orchestrator + parallel domain Subagents with strict JSON handoff.
6. Trace Observability & Trajectory Eval: Hierarchical Span Waterfall, Pass@k / Pass^k, Skill Evolution.
"""

from server.agent_runtime.sandbox import PythonSandbox, SandboxResult
from server.agent_runtime.context_manager import ArtifactStore, ContextManager
from server.agent_runtime.doc_workspace import DocumentWorkspace, export_annotated_docx_bytes

__all__ = [
    "PythonSandbox",
    "SandboxResult",
    "ArtifactStore",
    "ContextManager",
    "DocumentWorkspace",
    "export_annotated_docx_bytes",
]
