"""Offline regressions for chat persistence, route controls and batch metrics."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from server import main
from server.chat_store import ChatStore
from server.privacy import ConsultationMask
from server.qwen37_retrieval import retrieve_evidence, retrieve_multiple_queries, rrf_candidates
from server.online_legal_search import verify_selected_articles


class ChatRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = ChatStore(Path(self.temp.name) / "chat.sqlite3")
        self.store.initialize()
        self.session = self.store.create_session("regression")
        self.patches = [
            patch.object(main, "chat_store", self.store),
            patch.object(main.runtime, "embedder", object()),
            patch.object(main.runtime, "client", object()),
            patch.object(main.runtime, "error", ""),
        ]
        for item in self.patches:
            item.start()
        self.client = TestClient(main.app)

    def tearDown(self):
        self.client.close()
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_single_character_can_be_clarified_and_blank_is_rejected(self):
        result = {"intent": "ambiguous", "analysis": {"intent": "ambiguous", "needs_context": True}, "answer": "请补充上下文"}
        url = f"/api/chat/sessions/{self.session['id']}/messages"
        with patch.object(main, "_run_query", return_value=result):
            response = self.client.post(url, json={"message": "1"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["session"]["messages"]), 2)
        self.assertEqual(self.client.post(url, json={"message": "  "}).status_code, 422)

    def test_failed_generation_does_not_commit_a_partial_turn(self):
        with patch.object(main, "_run_query", side_effect=RuntimeError("upstream unavailable")):
            response = self.client.post(f"/api/chat/sessions/{self.session['id']}/messages", json={"message": "公司欠薪"})
        self.assertEqual(response.status_code, 502)
        self.assertEqual(self.store.get_session(self.session["id"])["messages"], [])

    def test_deletion_removes_messages_and_memory(self):
        self.store.append_turn(self.session["id"], "问题", "回答", {}, {"facts": {"amount": 100}})
        self.assertEqual(self.client.delete(f"/api/chat/sessions/{self.session['id']}").status_code, 200)
        with self.store._connect() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0], 0)

    def test_case_option_reaches_pipeline(self):
        with patch.object(main, "_run_query", return_value={"analysis": {}, "answer": "回答"}) as run:
            self.client.post(f"/api/chat/sessions/{self.session['id']}/messages", json={"message": "公司欠薪", "include_cases": False})
        self.assertFalse(run.call_args.args[0].include_cases)

    def test_stream_reports_progress_and_commits_before_final_event(self):
        def run(payload, progress):
            progress("analysis", "分析")
            return {"intent": "non_legal", "answer": "你好"}

        url = f"/api/chat/sessions/{self.session['id']}/messages/stream"
        with patch.object(main, "_run_query", side_effect=run):
            response = self.client.post(url, json={"message": "你好"})
        self.assertIn("event: progress", response.text)
        self.assertIn("event: result", response.text)
        self.assertEqual(len(self.store.get_session(self.session["id"])["messages"]), 2)

    def test_confirmed_fact_wins_over_inferred_value_and_removed_fact_stays_removed(self):
        analysis = {"intent": "legal", "entities": {"月薪": "8000 元"}}
        self.store.update_memory(self.session["id"], main._merge_case_memory({}, analysis))
        url = f"/api/chat/sessions/{self.session['id']}/facts"
        payload = {"case_id": "case-1", "field": "工资", "value": "9000 元"}
        confirmed = self.client.patch(url, json=payload).json()["case_memory"]
        changed = main._merge_case_memory(confirmed, analysis)
        self.assertEqual(changed["entities"], {"月工资": "9000 元"})
        removed = self.client.patch(url, json={**payload, "value": None}).json()["case_memory"]
        self.assertEqual(main._merge_case_memory(removed, analysis)["entities"], {})


class MemoryAndRetrievalTests(unittest.TestCase):
    def test_multi_query_batches_encoding_and_keeps_second_issue(self):
        class Index:
            def search(self, vector, k):
                return [{"_id": f"law-{vector[0]}", "_source": {"corpus": "law"}}]
        encode = unittest.mock.Mock(return_value=[[1], [2]])
        model = SimpleNamespace(encode=encode, law_index=Index())
        _, dense, _, _, _ = retrieve_multiple_queries(
            None, model, ["工资", "劳动合同"], include_dense=True, include_bm25=False, include_cases=False,
        )
        encode.assert_called_once()
        self.assertEqual({row["_id"] for row in dense}, {"law-1", "law-2"})

    def test_mask_recognizes_structured_name_and_contact(self):
        mask = ConsultationMask()
        mask.data({"facts": {"劳动者姓名": "张测试"}})
        result = mask.text("张测试，手机号 13800138000，邮箱 example@test.invalid，工资 9000 元")
        for identifier in ("张测试", "13800138000", "example@test.invalid"):
            self.assertNotIn(identifier, result)
        self.assertIn("9000 元", result)

    def test_unsupported_claim_is_withheld(self):
        raw = {"conclusion": {"text": "未支持的断言", "evidence_ids": [1]}}
        structured, rendered = main._normalize_answer_result(raw, {1}, set())
        _, answer, guard = main._guard_answer(
            structured, rendered, {"claim_checks": [{"support": "unsupported"}]}, {1}, set(),
        )
        self.assertEqual(guard["status"], "qualified")
        self.assertNotIn("未支持的断言", answer)

    def test_article_comparison_handles_index_title_prefix(self):
        text = "这里是用于测试条文核验的示例文本。"
        title = "示例法"
        row = {"id": 1, "title": title, "text": "《示例法》 第一章 第一条 " + text, "article_display": "第一条"}
        source = {"title": title, "verified": True, "content_type": "text/html",
                  "url": "https://www.gov.cn/law", "final_url": "https://www.gov.cn/law", "validity_code": 3}
        with patch("server.online_legal_search.verify_official_source", return_value={
            **source, "_page_text": "第一条 " + text + "\n第二条 另一个用于测试的条款",
        }):
            result = verify_selected_articles([row], [source], [source])
        self.assertEqual(result[0]["status"], "条文节选一致")

    def test_switch_keeps_legacy_case_and_can_switch_back(self):
        legacy = {"entities": {"关系": "房东"}, "legal_issues": ["押金"]}
        newer = main._merge_case_memory(legacy, {"intent": "legal", "case_action": "new_case", "entities": {"关系": "公司"}})
        self.assertEqual(len(newer["cases"]), 2)
        restored = main._merge_case_memory(newer, {"intent": "legal", "case_action": "switch", "target_case_id": "case-1"})
        self.assertEqual(restored["entities"]["关系"], "房东")
        self.assertEqual(newer["active_case_id"], "case-2")  # input not mutated

    def test_chitchat_does_not_overwrite_case(self):
        original = main._merge_case_memory({}, {"intent": "legal", "entities": {"关系": "房东"}})
        changed = main._merge_case_memory(original, {"intent": "non_legal", "case_action": "new_case", "entities": {"关系": "朋友"}})
        self.assertEqual(changed["cases"], original["cases"])

    def test_dense_only_skips_all_lexical_work_and_disabled_cases(self):
        class Index:
            def search(self, vector, k):
                return [{"_id": "law-1", "_source": {"corpus": "law"}}]
        model = SimpleNamespace(encode=lambda *args, **kwargs: [1.0], law_index=Index())
        with patch("server.qwen37_retrieval.retrieve", side_effect=AssertionError("BM25 must not run")):
            law_bm25, law_dense, case_bm25, case_dense, _ = retrieve_evidence(None, model, "query", include_bm25=False, include_cases=False)
        self.assertTrue(law_dense)
        self.assertEqual((law_bm25, case_bm25, case_dense), ([], [], []))

    def test_case_and_law_lexical_scores_are_fused_by_rank(self):
        law = [{"_id": "law", "_source": {"chunk_id": "law"}}]
        case = [{"_id": "case", "_source": {"chunk_id": "case", "corpus": "case"}}]
        result = rrf_candidates(law, [], case_bm25=case)
        self.assertEqual(result[0]["rrf"], result[1]["rrf"])

    def test_duplicate_case_chunks_collapse_to_best_case_match(self):
        cases = [
            {"_id": "c1", "_score": 0.9, "_source": {"chunk_id": "c1", "case_id": "case-1", "parent_id": "case-1", "corpus": "case", "chunk_type": "section_summary"}},
            {"_id": "c2", "_score": 0.8, "_source": {"chunk_id": "c2", "case_id": "case-1", "parent_id": "case-1", "corpus": "case", "chunk_type": "child"}},
            {"_id": "c3", "_score": 0.7, "_source": {"chunk_id": "c3", "case_id": "case-2", "parent_id": "case-2", "corpus": "case", "chunk_type": "case_summary"}},
        ]
        laws = [
            {"_id": "l1", "_source": {"chunk_id": "l1", "corpus": "law"}},
            {"_id": "l2", "_source": {"chunk_id": "l2", "corpus": "law"}},
        ]
        fused = rrf_candidates(laws, [], cases)
        deduped = main._dedupe_case_candidates(fused)
        self.assertEqual(sum(item["corpus"] == "case" for item in deduped), 2)
        self.assertEqual(sum(item["corpus"] == "law" for item in deduped), 2)
        selected = next(item for item in deduped if item.get("parent_id") == "case-1")
        self.assertEqual(selected["chunk_type"], "section_summary")

    def test_rerank_mapping_preserves_law_or_case_type(self):
        result = main._merge_ranking(
            {"candidates": [{"title": "案例甲", "text": "裁判要点", "corpus": "case", "case_id": "case-1"}],
             "ranking": [{"id": 1, "score": 90}]},
            5,
        )
        self.assertEqual(result[0]["corpus"], "case")
        self.assertEqual(result[0]["case_id"], "case-1")

    def test_canonical_legal_labels_are_included_in_batch_citation_metric(self):
        run = {"benchmark": {"expected_intent": "legal_consultation", "citation_valid": True}, "result": {}}
        case = {"case_id": "x", "question": "问题", "category": "法律", "result": {"runs": [run]}}
        self.assertEqual(main._aggregate_pipeline([case], 0)["citation_valid_rate"], 1.0)

    def test_case_toggle_is_a_reported_ab_variable(self):
        payload = main.CompareRequest(question="你好", pipeline_a=main.ExperimentPipelineConfig(include_cases=False), pipeline_b=main.ExperimentPipelineConfig(include_cases=True))
        with patch.object(main, "_run_query", return_value={"intent": "non_legal", "timings_sec": {"total": 1}}):
            comparison = main._run_comparison(payload)
        self.assertEqual(comparison["comparison"]["changed_fields"], ["include_cases"])
        self.assertEqual(comparison["comparison"]["changed_labels"], ["案例检索"])


if __name__ == "__main__":
    unittest.main()
