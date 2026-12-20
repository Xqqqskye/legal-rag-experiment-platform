"""Regression tests for 2026 architecture optimizations and Enterprise Multimodal & Private KB."""

from __future__ import annotations

import base64
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from server import main
from server.enterprise_kb import EnterpriseKBStore
from server.law_graph import LawReferenceGraph
from server.law_thinker_harness import ExactStatuteIndex
from server.unified_graph import UnifiedLegalGraph


def _make_sample_docx_with_table() -> bytes:
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        '<w:p><w:r><w:t>一、采购审批权限表</w:t></w:r></w:p>'
        '<w:p><w:r><w:t>所有超过50万元的合同必须经法务总监书面复核。</w:t></w:r></w:p>'
        '<w:tbl>'
        '<w:tr><w:tc><w:p><w:r><w:t>金额区间</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>审批人</w:t></w:r></w:p></w:tc></w:tr>'
        '<w:tr><w:tc><w:p><w:r><w:t>50万-200万</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>法务总监+CFO</w:t></w:r></w:p></w:tc></w:tr>'
        '</w:tbl>'
        '</w:body></w:document>'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", xml.encode("utf-8"))
    return buf.getvalue()


# Minimal valid 1x1 transparent PNG
_MINI_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
)


class ArchitectureOptimizationTests(unittest.TestCase):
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
        # Direct build prioritizes temporal_status="active"
        direct_idx = ExactStatuteIndex(docs)
        hit = direct_idx.lookup("公司法", 47)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["chunk_id"], "new-1")

        # Shared dict with LawReferenceGraph reuses exact dict without rescanning
        lg = LawReferenceGraph(docs)
        shared_idx = ExactStatuteIndex(docs, shared_by_key=lg.by_key)
        self.assertTrue(shared_idx.shared_index_reused)
        self.assertIs(shared_idx.by_key_art, lg.by_key)
        self.assertEqual(shared_idx.lookup("公司法", 47)["chunk_id"], "new-1")

    def test_law_graph_slims_rule_nodes_and_reports_pruned_ontology_edges(self) -> None:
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
            lg = LawReferenceGraph(docs, hierar_dir=hdir)
            stored = lg.rule_nodes[("民法典", 1198)]
            self.assertEqual(stored["norm_type"], "责任/罚则规范")
            self.assertNotIn("body_text", stored)
            self.assertNotIn("ontology_features", stored)

            ug = UnifiedLegalGraph(law_graph=lg, exact_index=ExactStatuteIndex(docs, shared_by_key=lg.by_key))
            diag = ug.diagnostics()
            self.assertEqual(diag["pruned_ghost_ontology_edges"], 69266)
            self.assertTrue(diag["exact_index_shared_with_law_graph"])
            self.assertAlmostEqual(diag["edge_reduction_pct"], 50.5, places=1)


class EnterpriseMultimodalAndPrivateKBTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.db_path = Path(self._td.name) / "kb_test.sqlite3"
        self.kb = EnterpriseKBStore(db_path=self.db_path)
        self.kb.initialize(seed_demo=True)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_pre_retrieval_rbac_strictly_isolates_restricted_dossier(self) -> None:
        # Partner can retrieve Alpha restricted dossier
        partner_res = self.kb.search("Alpha 项目股权对赌回购内部底线", role="partner", tenant_id="default")
        self.assertTrue(any("Alpha" in h["title"] for h in partner_res["hits"]))
        self.assertEqual(partner_res["acl_filtered_count"], 0)

        # Legal counsel & external client get 0 hits from restricted dossier + truthful ACL intercept count
        for low_role in ("legal_counsel", "extern_client"):
            res = self.kb.search("Alpha 项目股权对赌回购内部底线", role=low_role, tenant_id="default")
            self.assertFalse(any("Alpha" in h["title"] for h in res["hits"]))
            self.assertGreaterEqual(res["acl_filtered_count"], 1)
            self.assertIn("restricted", res["blocked_clearances"])

        # Direct document ID read also enforces RBAC
        partner_docs = self.kb.list_documents(role="partner")["documents"]
        alpha_doc = next(d for d in partner_docs if "Alpha" in d["title"])
        with self.assertRaises(PermissionError):
            self.kb.get_document(alpha_doc["id"], role="extern_client", tenant_id="default")

    def test_multimodal_docx_table_csv_and_image_ingestion_with_versioning_and_delete(self) -> None:
        # 1. DOCX with embedded <w:tbl>
        docx_b64 = base64.b64encode(_make_sample_docx_with_table()).decode("ascii")
        doc1 = self.kb.ingest_document(
            title="采购审批权限表",
            collection_id="compliance_redlines",
            tenant_id="global",
            clearance_level="internal",
            filename="procurement_rules.docx",
            content_base64=docx_b64,
        )
        self.assertEqual(doc1["version"], 1)
        self.assertIn("table", doc1["modalities"])
        self.assertIn("text", doc1["modalities"])
        table_chunks = [c for c in doc1["chunks"] if c["modality"] == "table"]
        self.assertEqual(len(table_chunks), 1)
        self.assertIn("法务总监+CFO", table_chunks[0]["table_markdown"])

        # 2. Re-ingest same title -> version bumps to 2 and v1 becomes superseded
        doc2 = self.kb.ingest_document(
            title="采购审批权限表",
            collection_id="compliance_redlines",
            tenant_id="global",
            clearance_level="internal",
            content_text="# 新版采购审批\n\n| 金额 | 审批 |\n| --- | --- |\n| 100万以上 | CEO+法务总监 |",
        )
        self.assertEqual(doc2["version"], 2)
        old_v1 = self.kb.get_document(doc1["id"])
        self.assertEqual(old_v1["status"], "superseded")
        self.assertEqual(old_v1["superseded_by"], doc2["id"])

        # 3. PNG image multimodal ingestion preserves visual thumbnail
        img_b64 = base64.b64encode(_MINI_PNG).decode("ascii")
        img_doc = self.kb.ingest_document(
            title="合同盖章扫描页",
            collection_id="multimodal_evidence",
            tenant_id="global",
            clearance_level="confidential",
            filename="contract_stamp.png",
            content_base64=img_b64,
            visual_caption_hint="甲方公章与法定代表人签字页，日期 2026-05-01",
        )
        self.assertIn("image", img_doc["modalities"])
        self.assertTrue(img_doc["chunks"][0]["thumbnail_data_uri"].startswith("data:image/png;base64,"))

        # 4. CSV ingestion
        csv_b64 = base64.b64encode("岗位,补偿比例\nP7研发,45%\nP8总监,55%\n".encode("utf-8")).decode("ascii")
        csv_doc = self.kb.ingest_document(
            title="岗位补偿表",
            collection_id="compliance_redlines",
            tenant_id="global",
            clearance_level="internal",
            filename="rates.csv",
            content_base64=csv_b64,
        )
        self.assertEqual(csv_doc["modalities"], ["table"])

        # 5. Lightfoot deterministic hard delete purges doc and all chunks
        del_res = self.kb.delete_document(csv_doc["id"], hard=True)
        self.assertEqual(del_res["mode"], "hard_deleted")
        self.assertIsNone(self.kb.get_document(csv_doc["id"]))

    def test_enterprise_kb_http_endpoints(self) -> None:
        orig_kb = main.enterprise_kb
        main.enterprise_kb = self.kb
        try:
            client = TestClient(main.app)
            ov = client.get("/api/kb/overview?role=senior_lawyer")
            self.assertEqual(ov.status_code, 200)
            ov_data = ov.json()
            self.assertGreaterEqual(ov_data["total_active_documents"], 4)
            self.assertEqual(ov_data["acl_hidden_for_role"], 1)  # Alpha restricted doc hidden

            sr = client.post(
                "/api/kb/search",
                json={"query": "2025年9月工资条加班费和薪酬核验章", "role": "senior_lawyer", "top_k": 5},
            )
            self.assertEqual(sr.status_code, 200)
            sr_data = sr.json()
            self.assertTrue(any(h["modality"] in {"image", "table"} for h in sr_data["hits"]))
            self.assertTrue(any(h.get("thumbnail_data_uri", "").startswith("data:image/") for h in sr_data["hits"]))

            # External client cannot delete
            docs = client.get("/api/kb/documents?role=partner").json()["documents"]
            deny = client.delete(f"/api/kb/documents/{docs[0]['id']}?role=extern_client")
            self.assertEqual(deny.status_code, 403)
        finally:
            main.enterprise_kb = orig_kb


if __name__ == "__main__":
    unittest.main()
