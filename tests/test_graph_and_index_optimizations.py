"""Regression tests for ExactStatuteIndex active-temporal priority and LegalKnowledgeGraph edge slimming."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from server.law_thinker_harness import ExactStatuteIndex
from server.legal_graph import LegalKnowledgeGraph


class GraphAndIndexOptimizationTests(unittest.TestCase):
    def test_exact_statute_index_fixes_active_temporal_status_and_shares_law_graph_dict(self) -> None:
        docs = [
            {
                "chunk_id": "old-1",
                "law_name": "公司法",
                "article_number": 47,
                "temporal_status": "superseded",
                "status": "repealed",
                "effective_date": "2018-10-26",
                "text": "旧公司法版本",
            },
            {
                "chunk_id": "new-1",
                "law_name": "公司法",
                "article_number": 47,
                "temporal_status": "active",
                "status": "effective",
                "effective_date": "2024-07-01",
                "text": "新公司法五年认缴期限",
            },
        ]
        direct_idx = ExactStatuteIndex(docs)
        hit = direct_idx.lookup("公司法", 47)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["chunk_id"], "new-1")

        lg = LegalKnowledgeGraph(docs)
        shared_idx = ExactStatuteIndex(docs, shared_by_key=lg.by_key)
        self.assertTrue(shared_idx.shared_index_reused)
        self.assertIs(shared_idx.by_key_art, lg.by_key)
        self.assertEqual(shared_idx.lookup("公司法", 47)["chunk_id"], "new-1")

    def test_legal_graph_slims_rule_nodes_and_reports_pruned_ontology_edges(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            hdir = Path(td)
            node = {
                "law_key": "民法典",
                "article_number": 1198,
                "effective_date": "2021-01-01",
                "norm_type": "责任/罚则规范",
                "domain": "侵权责任",
                "temporal_status": "active",
                "body_text": "很长的冗余正文不应保留在 rule_nodes 中",
                "ontology_features": {"subject_role": ["经营者"]},
                "feature_keys": ["domain:侵权责任"],
                "inbound_refs": [],
            }
            (hdir / "rule_nodes.jsonl").write_text(json.dumps(node, ensure_ascii=False) + "\n", encoding="utf-8")
            (hdir / "hierar_graph_stats.json").write_text(
                json.dumps(
                    {
                        "total_typed_edges": 137142,
                        "ontology_layer": {"statute_feature_edges": 66175, "case_feature_edges": 3091},
                        "rule_layer": {"resolved_citation_edges": 2851},
                        "temporal_layer": {"interprets_edges": 932, "supersedes_edges": 44},
                        "fact_layer_bridge": {"case_to_article_edges": 1319},
                    }
                ),
                encoding="utf-8",
            )
            docs = [{"chunk_id": "m-1198", "law_name": "民法典", "article_number": 1198, "text": "安全保障义务"}]
            lg = LegalKnowledgeGraph(docs, hierar_dir=hdir)
            stored = lg.rule_nodes[("民法典", 1198)]
            self.assertEqual(stored["norm_type"], "责任/罚则规范")
            self.assertNotIn("body_text", stored)
            self.assertNotIn("ontology_features", stored)

            diag = lg.diagnostics(exact_index=ExactStatuteIndex(docs, shared_by_key=lg.by_key))
            self.assertTrue(diag["single_heterogeneous_graph"])
            self.assertEqual(diag["pruned_ghost_ontology_edges"], 69266)
            self.assertTrue(diag["exact_index_shared_with_graph"])
            self.assertAlmostEqual(diag["edge_reduction_pct"], 50.5, places=1)


if __name__ == "__main__":
    unittest.main()
