"""Deterministic offline unit tests for all 6 Legal Agent Harness pillars."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from server.agent_runtime.context_manager import ArtifactStore, ContextManager
from server.agent_runtime.doc_workspace import DocumentWorkspace, export_annotated_docx_bytes
from server.agent_runtime.engine import AgentRuntime, LoopDetector, RunConfig
from server.agent_runtime.mcp_server import LegalMCPServer
from server.agent_runtime.multi_agent import grade_6_trap_recall
from server.agent_runtime.sandbox import PythonSandbox, validate_python_ast
from server.agent_runtime.tool_registry import LegalToolRegistry, SIDE_WRITE_HITL
from server.agent_runtime.trace_eval import (
    LEGAL_AGENT_BENCH_12,
    compute_pass_at_k_and_pass_pow_k,
    compute_tool_f1,
    distill_skills_from_failures,
)
from server.enterprise_kb import EnterpriseKBStore


class TestAgentRuntimePillars(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp.name) / "agent_test.sqlite3")
        self.kb_db = Path(self.tmp.name) / "kb_test.sqlite3"
        self.kb = EnterpriseKBStore(db_path=self.kb_db)
        self.kb.initialize()
        self.workspace = DocumentWorkspace()
        self.sandbox = PythonSandbox(timeout_s=3.0)
        self.artifacts = ArtifactStore(self.db_path)
        self.registry = LegalToolRegistry(
            workspace=self.workspace,
            sandbox=self.sandbox,
            artifact_store=self.artifacts,
            kb_store=self.kb,
            db_path=self.db_path,
            export_dir=Path(self.tmp.name) / "exports",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    # --- Pillar 3: Restricted Python Sandbox & Document Workspace ---
    def test_sandbox_blocks_dangerous_code_and_computes_exact_math(self) -> None:
        for bad in (
            "import os\nos.system('id')",
            "open('/etc/passwd').read()",
            "eval('1+1')",
            "().__class__.__bases__[0].__subclasses__()",
        ):
            ok, reason = validate_python_ast(bad)
            self.assertFalse(ok, f"Should have blocked: {bad}")
            res = self.sandbox.execute(bad)
            self.assertFalse(res.ok)
            self.assertTrue(res.blocked_reason)

        res = self.sandbox.execute(
            "p = 1800000\nsimple = round(p * 0.138 * 180 / 365, 2)\n"
            "comp = round(p * ((1 + 0.138/12)**6 - 1), 2)\n"
            "result = {'simple': simple, 'comp': comp}"
        )
        self.assertTrue(res.ok, res.stderr)
        self.assertEqual(res.result_value["simple"], 122498.63)
        self.assertEqual(res.result_value["comp"], 127825.98)

    def test_document_workspace_navigation_and_real_ooxml_docx(self) -> None:
        outline = self.workspace.list_outline("contract_xh_equipment_2023")
        self.assertTrue(outline["ok"])
        self.assertGreaterEqual(len(outline["chapters"]), 9)

        diff = self.workspace.diff_clauses("contract_xh_equipment_2023", "8.2", "C2")
        self.assertIn("30%", diff["clause_a_excerpt"])
        self.assertIn("15%", diff["clause_b_excerpt"])

        docx_bytes = export_annotated_docx_bytes(
            title="Test Contract",
            original_text="第19.2条 原文内容",
            redlines=[{
                "clause": "第19.2条",
                "severity": "critical",
                "original_text": "向上海仲裁委员会仲裁或者向乙方法院起诉",
                "proposed_text": "提交上海仲裁委员会仲裁",
                "rationale": "仲裁法司法解释第7条：或裁或审无效",
            }],
        )
        out_path = Path(self.tmp.name) / "test.docx"
        out_path.write_bytes(docx_bytes)
        with zipfile.ZipFile(out_path, "r") as zf:
            names = set(zf.namelist())
            self.assertIn("word/document.xml", names)
            self.assertIn("word/comments.xml", names)
            doc_xml = zf.read("word/document.xml").decode("utf-8")
            com_xml = zf.read("word/comments.xml").decode("utf-8")
            self.assertIn("<w:del", doc_xml)
            self.assertIn("<w:ins", doc_xml)
            self.assertIn("或裁或审无效", com_xml)

    # --- Pillar 1: Context Engineering (Offloading, Pinned Compaction, KV-Cache Prefix) ---
    def test_context_offloading_compaction_and_kv_prefix_stability(self) -> None:
        cm = ContextManager(
            self.artifacts,
            offload_enabled=True,
            offload_threshold_chars=400,
            compaction_enabled=True,
            compaction_trigger_tokens=180,
            keep_recent_messages=2,
            kv_cache_friendly=True,
        )
        big_payload = {"hits": [{"text": "很长的法条正文内容" * 160}]}
        ptr_str, meta = cm.process_tool_output("run_ctx", "temporal_law_search", big_payload)
        self.assertIsNotNone(meta)
        self.assertIn("offloaded_to_artifact", ptr_str)
        self.assertGreater(cm.metrics.offloaded_chars_saved, 200)

        read_back = self.artifacts.read_lines(meta["artifact_id"], 1, 10)
        self.assertTrue(read_back["ok"])
        self.assertIn("很长的法条正文内容", read_back["text"])

        # Compaction preserves pinned slots
        msgs = [{"role": "user", "content": "Review contract"}] + [
            {"role": "assistant", "content": f"Step {i} " + ("详细分析" * 40)} for i in range(6)
        ]
        pinned = {"as_of_date": "2023-06-15", "verified_calculations": [{"result": 910000}]}
        compacted, did = cm.compact_if_needed(msgs, pinned)
        self.assertTrue(did)
        self.assertIn("910000", compacted[1]["content"])
        self.assertIn("2023-06-15", compacted[1]["content"])

        # KV-cache friendly keeps system message byte-identical across turns
        m1 = cm.build_llm_messages("STABLE_SYS", [{"role": "user", "content": "q"}], pinned, 1, 8)
        m2 = cm.build_llm_messages("STABLE_SYS", [{"role": "user", "content": "q"}], {"extra": 1}, 4, 8)
        self.assertEqual(m1[0]["content"], m2[0]["content"])

    # --- Pillar 4: 32-Tool Registry, Dynamic Routing & Standard MCP JSON-RPC 2.0 ---
    def test_32_tool_catalog_dynamic_routing_and_mcp_protocol(self) -> None:
        self.assertEqual(self.registry.tool_count(), 34)
        routed = self.registry.route_tools("审查合同第19.2条管辖并计算违约金", mode="routed_progressive", max_tools=9)
        self.assertLessEqual(len(routed), 9)
        self.assertIn("discover_tools", {t.name for t in routed})

        mcp = LegalMCPServer(self.registry)
        init_resp = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init_resp["result"]["protocolVersion"], "2025-03-26")

        list_resp = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        self.assertEqual(list_resp["result"]["total"], 34)

        # Read-only MCP tool call succeeds
        call_resp = mcp.handle_jsonrpc({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "calc_litigation_fee_tool", "arguments": {"amount": 6800000}},
        })
        self.assertFalse(call_resp["result"]["isError"])
        self.assertIn("59,400", call_resp["result"]["structuredContent"]["primary_result"])

        # Write tool blocked by HITL over MCP without explicit approval
        write_resp = mcp.handle_jsonrpc({
            "jsonrpc": "2.0", "id": 4, "method": "tools/call",
            "params": {"name": "export_annotated_docx", "arguments": {"doc_id": "contract_xh_equipment_2023"}},
        })
        self.assertTrue(write_resp["result"]["hitlRequired"])

        # Resource list/read over MCP
        res_list = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 5, "method": "resources/list"})
        self.assertGreaterEqual(len(res_list["result"]["resources"]), 3)
        res_read = mcp.handle_jsonrpc({
            "jsonrpc": "2.0", "id": 6, "method": "resources/read",
            "params": {"uri": "legal://docs/contract_xh_equipment_2023"},
        })
        self.assertIn("星海智能科技有限公司", res_read["result"]["contents"][0]["text"])

    # --- Pillar 2: Durable SQLite Crash Recovery, HITL Approval & Idempotency ---
    def test_durable_crash_resume_hitl_and_idempotency(self) -> None:
        step_counter = {"n": 0}

        def fake_llm(*, messages, tools, config):
            step_counter["n"] += 1
            n = step_counter["n"]
            if n == 1:
                return {
                    "content": "",
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "doc_list_outline", "arguments": json.dumps({"doc_id": "contract_xh_equipment_2023"})},
                    }],
                    "prompt_tokens": 300, "cached_tokens": 0, "completion_tokens": 25, "cost_rmb": 0.0007, "duration_ms": 10,
                }
            if n == 2:
                return {
                    "content": "",
                    "tool_calls": [{
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "propose_contract_redline",
                            "arguments": json.dumps({
                                "doc_id": "contract_xh_equipment_2023",
                                "clause": "第19.2条",
                                "severity": "critical",
                                "original_text": "或裁或审",
                                "proposed_text": "提交上海仲裁委员会仲裁",
                                "rationale": "仲裁法司法解释第7条",
                            }),
                        },
                    }],
                    "prompt_tokens": 420, "cached_tokens": 280, "completion_tokens": 40, "cost_rmb": 0.0005, "duration_ms": 12,
                }
            return {
                "content": "已完成修订并经法务审批。",
                "tool_calls": [],
                "prompt_tokens": 500, "cached_tokens": 390, "completion_tokens": 30, "cost_rmb": 0.0004, "duration_ms": 8,
            }

        rt1 = AgentRuntime(db_path=self.db_path, registry=self.registry, artifact_store=self.artifacts, llm_caller=fake_llm)
        cfg = RunConfig(tool_routing_mode="full_catalog", hitl_enabled=True, simulate_crash_at_step=1)
        crashed = rt1.start_run("审查并修订第19.2条", cfg, run_id="run_durable_01")
        self.assertEqual(crashed["status"], "crashed_checkpoint_saved")

        # Simulate process restart with a brand-new AgentRuntime pointing at the same SQLite DB
        rt2 = AgentRuntime(db_path=self.db_path, registry=self.registry, artifact_store=self.artifacts, llm_caller=fake_llm)
        suspended = rt2.resume_run("run_durable_01")
        self.assertEqual(suspended["status"], "waiting_approval")
        self.assertIsNotNone(suspended["pending_approval"])
        self.assertEqual(suspended["pending_approval"]["tool_name"], "propose_contract_redline")

        # Approve and resume from checkpoint
        completed = rt2.resolve_approval("run_durable_01", decision="approved", comment="同意修改")
        self.assertEqual(completed["status"], "completed")
        self.assertTrue(completed["metrics"]["resumed_from_checkpoint"])
        self.assertEqual(completed["metrics"]["hitl_interrupts"], 1)
        self.assertEqual(completed["metrics"]["unauthorized_write_attempts"], 0)

        # Verify idempotency deduplication when same write args are replayed
        args = suspended["pending_approval"]["args"]
        dup = self.registry.execute_tool("propose_contract_redline", args, {"run_id": "run_durable_01"}, approved_write=True)
        self.assertTrue(dup["deduplicated"])

        # Verify Time-Travel Replay from Checkpoint #1
        replayed = rt2.replay_from_checkpoint("run_durable_01", step_idx=1, learned_skills=["Test skill"])
        self.assertEqual(replayed["status"], "completed")
        self.assertEqual(replayed["metrics"]["replayed_from"]["source_run_id"], "run_durable_01")

    # --- Pillar 5 & 6: Trap Grader, Pass^k, Tool F1 & Skill Distillation ---
    def test_eval_metrics_and_skill_distillation(self) -> None:
        self.assertEqual(len(LEGAL_AGENT_BENCH_12), 12)
        p, r, f1 = compute_tool_f1(["doc_search", "python_sandbox", "discover_tools"], ["doc_search", "python_sandbox"])
        self.assertEqual((p, r, f1), (1.0, 1.0, 1.0))

        pk = compute_pass_at_k_and_pass_pow_k([
            {"task_id": "T1", "passed": True},
            {"task_id": "T1", "passed": True},
            {"task_id": "T1", "passed": False},
            {"task_id": "T2", "passed": True},
            {"task_id": "T2", "passed": True},
            {"task_id": "T2", "passed": True},
        ])
        self.assertEqual(pk["pass_at_k"], 1.0)
        self.assertEqual(pk["pass_pow_k"], 0.5)

        skills = distill_skills_from_failures([
            {"task_id": "T01", "attribution": "arithmetic_hallucination_no_sandbox"},
            {"task_id": "T05", "attribution": "missed_cross_clause_trap"},
        ])
        self.assertEqual(len(skills), 2)

        tr = grade_6_trap_recall("附件三手写批注15% 102万终验30日；2027 2032 88条不溯及；91万 122498；24个月 45%；背景知识产权 新加坡38条；或裁或审 第7条 11.4 180 自动续约")
        self.assertEqual(tr["traps_detected"], 6)


if __name__ == "__main__":
    unittest.main()
