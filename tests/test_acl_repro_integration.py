"""Unit & API integration tests for the complete ACL 2026 LegalGraphRAG Demo module."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from server.acl_legalgraphrag import ACLLegalGraphRAGEngine
from server.temporal_version_store import TemporalVersionStore


ROOT = Path(__file__).resolve().parents[1]


class TestACLLegalGraphRAGIntegration(unittest.TestCase):
    def test_overview_and_official_48_cases_loaded(self) -> None:
        engine = ACLLegalGraphRAGEngine(ROOT, temporal_store=TemporalVersionStore())
        ov = engine.overview()
        self.assertEqual(ov["reproduction"]["cases"], 48)
        self.assertEqual(ov["reproduction"]["defendants"], 79)
        arms = ov["reproduction"]["arms"]
        for ak in ("direct_llm", "naive_rag", "legalgraphrag_wo_auditor", "legalgraphrag_full"):
            self.assertIn(ak, arms)
            self.assertIn("out_of_context_cite_pct", arms[ak])
        # Verify Paper Fig 6 faithfulness metric matches exact official CAIL audit (2.5%)
        self.assertEqual(arms["legalgraphrag_full"]["untraceable_correct_pct"], 2.5)
        self.assertEqual(arms["legalgraphrag_wo_auditor"]["out_of_context_cite_pct"], 0.0)

        cases_res = engine.list_official_cases()
        self.assertEqual(cases_res["count"], 48)

    def test_soft_auditor_and_temporal_synergy_end_to_end_mocked_llm(self) -> None:
        engine = ACLLegalGraphRAGEngine(ROOT, temporal_store=TemporalVersionStore())

        def fake_call_json(client, model, system, user, *, max_tokens=800, call_counter=None):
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
            if "Soft-Auditor" in system:
                return {
                    "verdicts": [
                        {
                            "entry": 234,
                            "status": "applicable",
                            "confidence": 90,
                            "satisfied_elements": ["故意伤害他人身体", "致人死亡"],
                            "unsatisfied_elements": [],
                            "reason": "行为符合故意伤害致死要件，但需结合案发时间核对刑事责任年龄。",
                        }
                    ]
                }
            return {
                "charge_name": ["无罪"],
                "law_article": ["第17条", "第12条"],
                "term_of_imprisonment": {"death_penalty": False, "life_imprisonment": False, "imprisonment": 0},
                "reasoning": "2019年行为时不适用2021刑修十一，依刑法第17条及第12条从旧兼从轻不负刑事责任。",
            }

        with patch.object(engine, "_acl_llm_client", return_value=(object(), "mock-deepseek", "deepseek")), patch.object(
            engine, "_call_json", side_effect=fake_call_json
        ), patch.object(engine, "_embed_text", return_value=None):
            res = engine.analyze_case(
                "2019年6月，13周岁未成年人李某因口角持刀故意伤害他人致人死亡，刑修十一后能否追诉？",
                defendant_name="李某",
                auditor_mode="soft",
                enable_temporal_filter=True,
            )
        self.assertTrue(res["temporal_criminal"]["active"])
        self.assertEqual(res["temporal_criminal"]["fact_date"], "2019-06-01")
        self.assertTrue(res["faithfulness"]["grounded"])
        self.assertGreaterEqual(res["metrics"]["llm_calls"], 3)

    def test_acl_api_endpoints_via_testclient(self) -> None:
        import server.main as demo_main

        with patch.object(demo_main.runtime, "initialize", lambda: None), patch.object(
            demo_main.runtime, "close", lambda: None
        ):
            client = TestClient(demo_main.app)
            r1 = client.get("/api/acl/overview")
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(r1.json()["reproduction"]["cases"], 48)

            r2 = client.get("/api/acl/cases", params={"diff_only": True})
            self.assertEqual(r2.status_code, 200)
            self.assertGreater(r2.json()["count"], 0)


if __name__ == "__main__":
    unittest.main()
