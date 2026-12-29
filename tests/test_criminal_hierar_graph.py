"""Unit & API integration tests for the Four-Layer Criminal Hierarchical Graph Engine."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from server.criminal_hierar_graph import CriminalHierarGraphEngine
from server.temporal_version_store import TemporalVersionStore


ROOT = Path(__file__).resolve().parents[1]


class TestCriminalHierarGraphIntegration(unittest.TestCase):
    def test_overview_and_official_48_cases_loaded(self) -> None:
        engine = CriminalHierarGraphEngine(ROOT, temporal_store=TemporalVersionStore())
        ov = engine.overview()
        self.assertEqual(ov["reproduction"]["cases"], 48)
        self.assertEqual(ov["reproduction"]["defendants"], 79)
        arms = ov["reproduction"]["arms"]
        for ak in ("direct_llm", "naive_rag", "legalgraphrag_wo_auditor", "legalgraphrag_full"):
            self.assertIn(ak, arms)
            self.assertIn("out_of_context_cite_pct", arms[ak])
        # Verify hard-prune auditor vs direct grounding faithfulness metrics
        self.assertEqual(arms["legalgraphrag_full"]["untraceable_correct_pct"], 2.5)
        self.assertEqual(arms["legalgraphrag_wo_auditor"]["out_of_context_cite_pct"], 0.0)

        cases_res = engine.list_official_cases()
        self.assertEqual(cases_res["count"], 48)

    def test_default_auditor_free_and_temporal_synergy_mocked_llm(self) -> None:
        engine = CriminalHierarGraphEngine(ROOT, temporal_store=TemporalVersionStore())
        seen_systems: list[str] = []

        def fake_call_json(client, model, system, user, *, max_tokens=800, call_counter=None):
            seen_systems.append(system)
            if call_counter is not None:
                call_counter[0] += 1
            if "四维法学本体特征" in system:
                return {
                    "defendant_info": ["13周岁未成年人"],
                    "criminal_acts": ["持刀故意伤害致人死亡"],
                    "victim_property_details": ["同村被害人死亡"],
                    "intent_remorse": ["故意"],
                }
            if "罪名预判" in system:
                return {"charges": ["故意伤害罪", "故意杀人罪"]}
            if "社区重排器" in system:
                return {"rank": [0, 1]}
            return {
                "charge_name": ["无罪"],
                "law_article": ["第17条", "第12条"],
                "term_of_imprisonment": {"death_penalty": False, "life_imprisonment": False, "imprisonment": 0},
                "reasoning": "2019年行为时不适用2021刑修十一，依刑法第17条及第12条从旧兼从轻不负刑事责任。",
            }

        with patch.object(engine, "_acl_llm_client", return_value=(object(), "mock-deepseek", "deepseek")), patch.object(
            engine, "_call_json", side_effect=fake_call_json
        ), patch.object(engine, "_embed_text", return_value=None):
            # Default call omits auditor_mode -> must run clean Auditor-free pipeline
            res = engine.analyze_case(
                "2019年6月，13周岁未成年人李某因口角持刀故意伤害他人致人死亡，刑修十一后能否追诉？",
                defendant_name="李某",
                enable_temporal_filter=True,
            )
        self.assertEqual(res["config"]["auditor_mode"], "none")
        self.assertEqual(res["auditor"]["mode"], "none")
        self.assertFalse(any("Auditor" in s for s in seen_systems))
        self.assertTrue(res["temporal_criminal"]["active"])
        self.assertEqual(res["temporal_criminal"]["fact_date"], "2019-06-01")
        self.assertTrue(res["faithfulness"]["grounded"])
        self.assertGreaterEqual(res["metrics"]["llm_calls"], 3)

    def test_criminal_graph_and_explorer_endpoints_via_testclient(self) -> None:
        import server.main as demo_main

        with patch.object(demo_main.runtime, "initialize", lambda: None), patch.object(
            demo_main.runtime, "close", lambda: None
        ):
            client = TestClient(demo_main.app)
            r1 = client.get("/api/criminal-graph/overview")
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["reproduction"]["cases"], 48)

            r2 = client.get("/api/criminal-graph/cases")
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(r2.json()["count"], 48)

            r3 = client.get("/api/graph/overview", params={"graph": "hierar"})
            self.assertEqual(r3.status_code, 200)
            g_ov = r3.json()
            if g_ov.get("available"):
                self.assertIn("top_laws", g_ov)
                self.assertGreater(len(g_ov["top_laws"]), 0)
                for layer in g_ov.get("schema", {}).get("layers", []):
                    self.assertNotIn("Auditor", layer.get("desc", ""))

                r_pan = client.get("/api/graph/subgraph", params={"graph": "hierar", "mode": "panorama", "limit": 16})
                self.assertEqual(r_pan.status_code, 200)
                pan = r_pan.json()
                self.assertEqual(pan.get("mode"), "panorama")
                self.assertGreaterEqual(len(pan.get("nodes") or []), 60)

                r_trace = client.post(
                    "/api/graph/trace-query",
                    json={"graph": "hierar", "query": "深夜盗窃电动车被发现后持刀威胁抢走手机", "limit": 14},
                )
                self.assertEqual(r_trace.status_code, 200)
                tr = r_trace.json()
                self.assertEqual(tr.get("mode"), "trace")
                self.assertTrue(any(n.get("type") == "QueryCase" for n in (tr.get("nodes") or [])))

                first_cluster = g_ov["clusters"][0]["id"]
                first_law = g_ov["top_laws"][0]["id"]
                r_path = client.get("/api/graph/path", params={"graph": "hierar", "source": first_cluster, "target": first_law})
                self.assertEqual(r_path.status_code, 200)
                self.assertTrue(r_path.json().get("found"))

                r_exp = client.post(
                    "/api/graph/expand",
                    json={"graph": "hierar", "node_id": first_law, "existing_ids": [first_law], "limit": 8},
                )
                self.assertEqual(r_exp.status_code, 200)
                self.assertGreater(len(r_exp.json().get("new_nodes") or []), 0)


if __name__ == "__main__":
    unittest.main()
