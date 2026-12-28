"""Spec-Compliant Model Context Protocol (MCP) JSON-RPC 2.0 Server.

Exposes the 32-tool Legal Agent Harness catalog + Document Workspace resources over
standard MCP JSON-RPC 2.0 (`protocolVersion: 2025-03-26`):
  - `initialize`
  - `notifications/initialized`
  - `tools/list`
  - `tools/call` (with JSON-Schema validation & HITL side-effect gating)
  - `resources/list` (mounted contracts & dossiers as `legal://docs/<doc_id>`)
  - `resources/read`

Supports BOTH:
  1. HTTP JSON-RPC endpoint (`POST /api/mcp`) inside FastAPI
  2. Standard `stdio` transport (`python -m server.agent_runtime.mcp_server`) for
     Claude Desktop, Cursor, or any standard MCP client!
"""

from __future__ import annotations

import json
import sys
from typing import Any

from server.agent_runtime.tool_registry import LegalToolRegistry, SIDE_WRITE_HITL

MCP_PROTOCOL_VERSION = "2025-03-26"


class LegalMCPServer:
    """Zero-dependency MCP JSON-RPC 2.0 Server wrapping LegalToolRegistry & DocumentWorkspace."""

    def __init__(self, registry: LegalToolRegistry, server_name: str = "legal-agent-harness-mcp", version: str = "1.0.0"):
        self.registry = registry
        self.server_name = server_name
        self.version = version

    def handle_jsonrpc(self, request: dict[str, Any], *, caller_ctx: dict[str, Any] | None = None) -> dict[str, Any] | None:
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return self._error(request.get("id") if isinstance(request, dict) else None, -32600, "Invalid JSON-RPC 2.0 request")

        req_id = request.get("id")
        method = str(request.get("method") or "")
        params = request.get("params") or {}

        # Notifications have no id and require no response
        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return self._ok(req_id, {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {
                    "tools": {"listChanged": False},
                    "resources": {"subscribe": False, "listChanged": False},
                },
                "serverInfo": {"name": self.server_name, "version": self.version},
            })

        if method == "ping":
            return self._ok(req_id, {})

        if method == "tools/list":
            domain = params.get("domain")
            tools = [
                t.to_mcp_tool()
                for t in self.registry.all_tools()
                if not domain or t.domain == domain
            ]
            return self._ok(req_id, {"tools": tools, "total": len(tools)})

        if method == "tools/call":
            name = str(params.get("name") or "")
            arguments = params.get("arguments") or {}
            approved = bool(params.get("_hitl_approved", False))
            spec = self.registry.get(name)
            if not spec:
                return self._error(req_id, -32602, f"Unknown MCP tool: {name}")

            ctx = dict(caller_ctx or {})
            ctx.setdefault("run_id", f"mcp_{req_id}")
            result = self.registry.execute_tool(name, arguments, ctx, approved_write=approved)
            is_err = not bool(result.get("ok", True))
            return self._ok(req_id, {
                "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, default=str)}],
                "structuredContent": result,
                "isError": is_err,
                "hitlRequired": bool(result.get("blocked_by_hitl", False)),
                "sideEffectLevel": spec.side_effect,
            })

        if method == "resources/list":
            docs = self.registry.workspace.list_documents()
            resources = [
                {
                    "uri": f"legal://docs/{d['doc_id']}",
                    "name": d["title"],
                    "mimeType": "text/markdown",
                    "description": f"Signing date: {d['signing_date']} | {d['total_lines']} lines ({d['char_len']} chars)",
                }
                for d in docs
            ]
            return self._ok(req_id, {"resources": resources})

        if method == "resources/read":
            uri = str(params.get("uri") or "")
            if not uri.startswith("legal://docs/"):
                return self._error(req_id, -32602, f"Unsupported resource URI: {uri}")
            doc_id = uri[len("legal://docs/") :]
            raw = self.registry.workspace.get_raw_text(doc_id)
            if not raw:
                return self._error(req_id, -32004, f"Resource not found: {uri}")
            return self._ok(req_id, {
                "contents": [{"uri": uri, "mimeType": "text/markdown", "text": raw}],
            })

        return self._error(req_id, -32601, f"Method not found: {method}")

    @staticmethod
    def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _error(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def serve_stdio(self) -> None:
        """Run line-delimited JSON-RPC 2.0 loop over stdin/stdout (MCP stdio transport)."""
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                req = json.loads(raw)
            except json.JSONDecodeError as exc:
                resp = self._error(None, -32700, f"Parse error: {exc}")
            else:
                resp = self.handle_jsonrpc(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
                sys.stdout.flush()


def main() -> None:
    """Entrypoint: `python -m server.agent_runtime.mcp_server`."""
    from pathlib import Path
    from server.agent_runtime.context_manager import ArtifactStore
    from server.agent_runtime.doc_workspace import DocumentWorkspace
    from server.agent_runtime.sandbox import PythonSandbox
    from server.enterprise_kb import EnterpriseKBStore
    from server.temporal_version_store import TemporalVersionStore

    root = Path(__file__).resolve().parents[2]
    db_path = str(root / "data" / "agent_runtime.sqlite3")
    kb = EnterpriseKBStore(db_path=root / "data" / "enterprise_kb.sqlite3")
    kb.initialize()
    registry = LegalToolRegistry(
        workspace=DocumentWorkspace(),
        sandbox=PythonSandbox(),
        artifact_store=ArtifactStore(db_path),
        temporal_store=TemporalVersionStore(),
        kb_store=kb,
        db_path=db_path,
        export_dir=root / "data" / "agent_exports",
    )
    LegalMCPServer(registry).serve_stdio()


if __name__ == "__main__":
    main()
