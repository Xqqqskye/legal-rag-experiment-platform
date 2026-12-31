"""Unit & API integration tests for Four-Layer Graph-Guided Proactive Clarification."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from server.criminal_hierar_graph import CriminalHierarGraphEngine
from server.graph_clarifier import GraphGuidedClarifier


ROOT = Path(__file__).resolve().parents[1]


class TestGraphGuidedClarifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = CriminalHierarGraphEngine(ROOT)
        cls.clarifier = GraphGuidedClarifier(ROOT, graph_engine=cls.engine)
        cls.clarifier.ensure_loaded()

    def test_rule_layer_checklists_and_judicial_explanations_loaded(self) -> None:
        self.assertGreaterEqual(len(self.clarifier.articles_by_id), 440)
        self.assertIn(264, self.clarifier.articles_by_id)
        self.assertIn(269, self.clarifier.articles_by_id)
        self.assertGreater(len(self.clarifier.articles_by_id[264]["judge_dep"]), 0)
        self.assertGreater(len(self.clarifier.je_by_article), 50)
        self.assertGreaterEqual(len(self.clarifier.mined_confusable_edges), 200)

    def test_bundled_lite_graph_snapshot_works_without_local_repro_dir(self) -> None:
        from server.graph_explorer import HierarGraphVizStore

        store = HierarGraphVizStore(repro_root=None, platform_root=ROOT)
        self.assertTrue(store.available)
        self.assertTrue(store.ensure_loaded())
        self.assertEqual(store.snapshot_mode, "bundled_lite")
        ov = store.overview()
        self.assertTrue(ov.get("available"))
        self.assertEqual(len(ov.get("clusters") or []), 61)
        tr = store.trace_query("深夜盗窃电动车被车主发现后持刀威胁抢走手机")
        self.assertGreaterEqual(len(tr.get("nodes") or []), 5)

    def test_civil_query_skips_criminal_clarifier(self) -> None:
        res = self.clarifier.analyze_and_clarify("小区物业费拖欠两年，物业公司停水停电合法吗？")
        self.assertFalse(res.get("applicable"))

    def test_competing_charges_and_element_gaps_for_conversion_robbery(self) -> None:
        # Offline deterministic test (llm_client=None) verifying graph candidate & confusable expansion
        with patch.object(self.engine, "_embed_text", return_value=None):
            res = self.clarifier.analyze_and_clarify(
                "朋友去超市偷拿了一部手机，出门被保安抓衣领时推搡反抗跑了，会被定盗窃还是抢劫？",
                llm_client=None,
                max_questions=2,
            )
        self.assertTrue(res.get("applicable"))
        cand_ids = {c["article_id"] for c in res.get("retrieved_candidates") or []}
        self.assertTrue({264, 263, 269} & cand_ids)
        self.assertGreaterEqual(len(res.get("competing_charges") or []), 2)
        self.assertGreaterEqual(len(res.get("follow_up_strings") or []), 1)

    def test_api_clarify_endpoint(self) -> None:
        import server.main as demo_main

        with patch.object(demo_main.runtime, "initialize", lambda: None), patch.object(
            demo_main.runtime, "close", lambda: None
        ), patch.object(demo_main.runtime, "client", None):
            client = TestClient(demo_main.app)
            r = client.post(
                "/api/criminal-graph/clarify",
                json={
                    "query": "公司财务利用职务便利把客户货款转到自己卡里买理财，现在被派出所带走",
                    "max_questions": 2,
                },
            )
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertTrue(body.get("applicable"))
            self.assertGreaterEqual(len(body.get("competing_charges") or []), 2)
            self.assertGreaterEqual(len(body.get("proactive_questions") or []), 1)

    def test_clarification_eval_overview_endpoint(self) -> None:
        import server.main as demo_main

        with patch.object(demo_main.runtime, "initialize", lambda: None), patch.object(
            demo_main.runtime, "close", lambda: None
        ):
            client = TestClient(demo_main.app)
            r = client.get("/api/eval/clarification-overview")
            self.assertEqual(r.status_code, 200)
            body = r.json()
            self.assertTrue(body.get("ok"))
            p30 = body.get("proactive_clarify_30") or {}
            self.assertEqual(len(p30.get("per_case") or []), 30)
            ours = ((p30.get("summary") or {}).get("overall_30_cases") or {}).get(
                "arm3_ours_graph_guided_clarify"
            ) or {}
            self.assertAlmostEqual(float(ours.get("charge_acc", 0.0)), 0.9, places=2)
            self.assertIn("lexrag_21", body)

            h = client.get("/api/healthz")
            self.assertIn(h.status_code, (200, 503))
            hbody = h.json()
            self.assertIn("criminal_hierar_graph", hbody)
            self.assertGreaterEqual(hbody["criminal_hierar_graph"]["clarifier_articles"], 440)

            # Verify trace-query aligns with GraphGuidedClarifier (no "便利店" -> "利用职务便利/挪用公款" lexical collision!)
            tr = client.post(
                "/api/graph/trace-query",
                json={
                    "graph": "hierar",
                    "query": "我朋友昨晚去便利店顺了一部手机，出门被保安拽住时推搡打了几下跑掉了，现在被派出所带走，会定什么罪？",
                    "limit": 16,
                },
            )
            self.assertEqual(tr.status_code, 200)
            tr_body = tr.json()
            qnode = next((n for n in (tr_body.get("nodes") or []) if n.get("type") == "QueryCase"), {})
            cand_laws = (qnode.get("matched_channels") or {}).get("candidate_laws") or []
            self.assertTrue(any("264" in lbl for lbl in cand_laws), f"Expected Art 264 in {cand_laws}")
            self.assertTrue(any("269" in lbl for lbl in cand_laws), f"Expected Art 269 in {cand_laws}")
            self.assertFalse(any("384" in lbl for lbl in cand_laws), f"Unexpected Art 384 in {cand_laws}")


if __name__ == "__main__":
    unittest.main()
