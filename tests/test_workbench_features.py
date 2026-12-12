"""Offline unit and integration tests for P0, P1, and P2 workbench capabilities."""

from __future__ import annotations

import io
import unittest
import zipfile
from types import SimpleNamespace
from unittest.mock import patch

from server import main
from server.artifacts import ARTIFACT_TEMPLATES, generate_legal_docx, preview_legal_artifact
from server.calculators import CALCULATOR_CATALOG, run_calculator
from server.case_analysis import analyze_precedents
from server.documents import compute_clause_diff, parse_evidence_document, review_contract
from server.law_graph import LawReferenceGraph, extract_references, parse_article_number
from server.pipeline import _JsonTextExtractor
from server.privacy import ConsultationMask
from server.query_router import route_legal_query
from server.qwen37_retrieval import LocalBM25Index, retrieve_multiple_queries
from server.reranker import rerank_with_backend


class P0StreamingRerankAndRetrievalTests(unittest.TestCase):
    def test_json_text_extractor_streams_readable_sections_without_braces(self):
        extractor = _JsonTextExtractor()
        chunks = [
            '{"conclusion":{"text":"初步结论：用人单位违法解除',
            '应支付赔偿金。","evidence_ids":[1]},"sections":[{"title":"行动建议",',
            '"items":[{"text":"及时申请劳动仲裁。","evidence_ids":[1]}]}],',
            '"evidence_matrix":[{"element":"劳动关系","fact":"已入职","status":"已陈述"}]}',
        ]
        streamed = "".join(extractor.feed(part) for part in chunks)
        self.assertIn("初步结论：用人单位违法解除应支付赔偿金。", streamed)
        self.assertIn("行动建议", streamed)
        self.assertIn("及时申请劳动仲裁。", streamed)
        self.assertNotIn("{", streamed)
        self.assertNotIn("evidence_matrix", streamed)

    def test_rerank_modes_and_fallback(self):
        candidates = [
            {"chunk_id": "c1", "title": "食品安全法第一百四十八条", "text": "生产不符合食品安全标准的食品十倍赔偿", "corpus": "law", "rrf": 0.03, "ranks": {"bm25": 1}},
            {"chunk_id": "c2", "title": "劳动合同法第四十七条", "text": "经济补偿按劳动者在本单位工作的年限每满一年支付一个月工资", "corpus": "law", "rrf": 0.028, "ranks": {"bm25": 2, "qwen37": 1}},
        ]
        analysis = {"legal_issues": ["经济补偿", "劳动合同解除"]}
        ranking, meta = rerank_with_backend("local_cross_encoder", "劳动合同法第四十七条 经济补偿", analysis, candidates, 2)
        self.assertEqual(ranking[0]["title"], "劳动合同法第四十七条")
        self.assertEqual(meta["mode"], "local_cross_encoder")

        # DashScope rerank degrades cleanly when API key is absent/fails
        with patch.dict("os.environ", {"DASHSCOPE_API_KEY": ""}, clear=False):
            fallback_ranking, fallback_meta = rerank_with_backend("dashscope_rerank", "劳动合同法第四十七条", analysis, candidates, 2)
        self.assertTrue(fallback_meta["degraded"])
        self.assertEqual(len(fallback_ranking), 2)

    def test_retrieval_branch_degrades_gracefully_on_dense_failure(self):
        bm25 = LocalBM25Index([
            {"chunk_id": "law-47", "title": "劳动合同法第四十七条", "text": "经济补偿按劳动者在本单位工作的年限计算"},
            {"chunk_id": "law-87", "title": "劳动合同法第八十七条", "text": "用人单位违反本法规定解除劳动合同应当支付赔偿金"},
        ])

        def broken_encode(*_args, **_kwargs):
            raise TimeoutError("embedding service timed out")

        model = SimpleNamespace(local_bm25=bm25, encode=broken_encode, law_index=None, case_index=None)
        law_bm25, law_dense, _, _, timings = retrieve_multiple_queries(
            None, model, ["劳动合同 经济补偿", "违法解除 赔偿金"],
            include_dense=True, include_bm25=True, include_cases=False,
        )
        self.assertGreaterEqual(len(law_bm25), 1)
        self.assertEqual(law_dense, [])
        self.assertIn("degraded_branches", timings)
        self.assertIn("query_embedding", timings["degraded_branches"])


class P0DeterministicCalculatorTests(unittest.TestCase):
    def test_catalog_contains_four_calculators(self):
        ids = {item["id"] for item in CALCULATOR_CATALOG}
        self.assertEqual(ids, {"labor_severance", "limitation_period", "private_lending_interest", "litigation_fee"})

    def test_labor_severance_n_2n_and_triple_cap(self):
        # 2 years 7 months -> N=3.0; 2N with 10,000/mo -> 60,000
        res = run_calculator("labor_severance", {
            "monthly_wage": 10000,
            "start_date": "2023-01-01",
            "end_date": "2025-08-15",
            "termination_type": "2N",
        })
        self.assertEqual(res["primary_result"], "¥60,000.00")

        # 15 years, wage 50,000 > 3x local avg (10,000 * 3 = 30,000) -> capped at 30,000 * 12 = 360,000
        capped = run_calculator("labor_severance", {
            "monthly_wage": 50000,
            "work_months": 180,
            "termination_type": "N",
            "local_avg_wage_monthly": 10000,
        })
        self.assertEqual(capped["primary_result"], "¥360,000.00")
        self.assertTrue(capped["requires_manual_review"])

    def test_limitation_period_and_manual_review_flags(self):
        res = run_calculator("limitation_period", {
            "dispute_type": "labor_arbitration",
            "start_date": "2026-01-01",
            "as_of_date": "2026-06-01",
            "start_date_uncertain": True,
            "has_suspension": True,
        })
        self.assertIn("2027-01-01", res["primary_result"])
        self.assertTrue(res["requires_manual_review"])
        self.assertTrue(any("人工核查" in w for w in res["warnings"]))

    def test_private_lending_lpr_four_times_cap(self):
        res = run_calculator("private_lending_interest", {
            "principal": 100000,
            "annual_rate_pct": 20.0,
            "lpr_1y_pct": 3.1,
            "days": 365,
            "day_count_base": 365,
        })
        # 4 * 3.1% = 12.4% -> ¥12,400.00 protected
        self.assertIn("¥12,400.00", res["primary_result"])
        self.assertTrue(res["requires_manual_review"])

    def test_litigation_fee_property_brackets_and_half_fee(self):
        # 250,000: 50 + 90000*2.5% (2250) + 100000*2% (2000) + 50000*1.5% (750) = 5050
        full = run_calculator("litigation_fee", {"case_type": "property", "claim_amount": 250000, "half_fee": False})
        half = run_calculator("litigation_fee", {"case_type": "property", "claim_amount": 250000, "half_fee": True})
        labor = run_calculator("litigation_fee", {"case_type": "labor"})
        self.assertEqual(full["primary_result"], "¥5,050.00")
        self.assertEqual(half["primary_result"], "¥2,525.00")
        self.assertEqual(labor["primary_result"], "¥10.00")


class P1DocumentsContractsAndArtifactsTests(unittest.TestCase):
    def test_docx_generation_highlights_missing_fields_and_roundtrips_parser(self):
        self.assertEqual(len(ARTIFACT_TEMPLATES), 4)
        memory = {
            "active_case_id": "case-1",
            "cases": {
                "case-1": {
                    "facts": {"劳动者姓名": "王测试", "月工资": "12000 元", "入职时间": "2022-03-01"},
                    "fact_provenance": {"劳动者姓名": {"source": "user_confirmed"}},
                    "legal_issues": ["违法解除劳动合同"],
                    "proof_gaps": ["离职前12个月工资流水"],
                }
            },
        }
        docx_bytes, model = generate_legal_docx("labor_arbitration", case_memory=memory)
        self.assertIn("身份证号", model["missing_fields"])
        self.assertEqual(model["filled_fields"]["月工资"], "12000 元")

        with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
            xml = zf.read("word/document.xml").decode("utf-8")
        self.assertIn('<w:highlight w:val="yellow"/>', xml)
        self.assertIn("王测试", xml)
        self.assertIn("【待补：身份证号】", xml)

        # Round-trip through our DOCX parser & heuristic extractor
        parsed = parse_evidence_document(filename="申请书.docx", raw_bytes=docx_bytes, use_llm=False)
        self.assertEqual(parsed["parser"], "docx_ooxml")
        self.assertTrue(parsed["requires_user_confirmation"])
        self.assertIn("劳动争议仲裁申请书", parsed["text_preview"])
        self.assertTrue(any(f["field"] == "月工资" for f in parsed["proposed_facts"]))

        # Verify all 4 templates preview cleanly
        for tpl in ARTIFACT_TEMPLATES:
            prev = preview_legal_artifact(tpl["id"], case_memory=memory)
            self.assertTrue(prev["plain_text"])

    def test_upload_validation_rejects_bad_ext_and_header(self):
        with self.assertRaises(ValueError):
            parse_evidence_document(filename="malware.exe", raw_bytes=b"MZ123", use_llm=False)
        with self.assertRaises(ValueError):
            parse_evidence_document(filename="fake.pdf", raw_bytes=b"not-a-pdf", use_llm=False)

    def test_contract_review_flags_high_risks_and_produces_diff(self):
        sample = (
            "第一条 本合同期限二年，试用期为八个月，试用期不缴纳社保。\n"
            "第二条 乙方自愿放弃社会保险，由甲方发放补贴代替。\n"
            "第三条 甲方有权随时无条件解除合同且概不负责。"
        )
        review = review_contract(contract_text=sample, contract_type="劳动合同", use_llm=False)
        self.assertEqual(review["overall_risk"], "high")
        self.assertGreaterEqual(review["risk_counts"]["high"], 3)
        first = review["clause_reviews"][0]
        ops = {tok["op"] for tok in first["diff_tokens"]}
        self.assertIn("delete", ops)
        self.assertIn("insert", ops)
        self.assertTrue(compute_clause_diff("原条款", "新条款"))

    def test_irac_matrix_separates_stated_and_pending_with_valid_citations(self):
        rows = [
            {"element": "赡养义务主体", "fact": "用户陈述为成年子女", "status": "已陈述", "needed": "户口本/亲属关系证明", "evidence_ids": [1, 99]},
            {"element": "无劳动能力或生活困难", "fact": "", "status": "缺失", "needed": "医疗诊断及收入证明", "evidence_ids": [1]},
        ]
        normalized = main._evidence_matrix(rows, {1}, set())
        self.assertEqual(len(normalized), 2)
        self.assertEqual(normalized[0]["status"], "已陈述")
        self.assertEqual(normalized[0]["evidence_ids"], [1])  # invalid id 99 filtered out
        self.assertEqual(normalized[1]["status"], "缺失")


class P2GraphPrivacyAndPrecedentsTests(unittest.TestCase):
    def test_law_graph_expands_intra_cross_and_previous_articles_with_hop_bound(self):
        self.assertEqual(parse_article_number("第四十七条"), 47)
        self.assertEqual(parse_article_number("第一千一百六十五条"), 1165)
        docs = [
            {"chunk_id": "lc-46", "law_name": "中华人民共和国劳动合同法", "title": "中华人民共和国劳动合同法 第四十六条", "article_number": 46, "text": "有下列情形之一的，用人单位应当向劳动者支付经济补偿。"},
            {"chunk_id": "lc-47", "law_name": "中华人民共和国劳动合同法", "title": "中华人民共和国劳动合同法 第四十七条", "article_number": 47, "text": "经济补偿按劳动者在本单位工作的年限计算。"},
            {"chunk_id": "lc-87", "law_name": "中华人民共和国劳动合同法", "title": "中华人民共和国劳动合同法 第八十七条", "article_number": 87, "text": "用人单位违反本法规定解除或者终止劳动合同的，应当依照本法第四十七条规定的经济补偿标准的二倍向劳动者支付赔偿金。"},
            {"chunk_id": "cc-585", "law_name": "中华人民共和国民法典", "title": "中华人民共和国民法典 第五百八十五条", "article_number": 585, "text": "参照《中华人民共和国劳动合同法》第四十六条及前条规定处理。"},
        ]
        graph = LawReferenceGraph(docs)
        refs = extract_references(docs[2])
        self.assertTrue(any(r["target_article"] == 47 and r["relation_type"] == "同法引用" for r in refs))

        added, edges = graph.expand([docs[2]], max_hops=1, max_added=3)
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0]["chunk_id"], "lc-47")
        self.assertEqual(edges[0]["relation_type"], "同法引用")

        # Cross-law expansion from Civil Code 585 -> Labor Contract Law 46
        added_cross, edges_cross = graph.expand([docs[3]], max_hops=1, max_added=3)
        self.assertTrue(any(item["chunk_id"] == "lc-46" for item in added_cross))
        self.assertTrue(any(edge["relation_type"] == "跨法引用" for edge in edges_cross))

    def test_deep_pii_mask_and_local_restoration_roundtrip(self):
        mask = ConsultationMask()
        raw = (
            "原告王建国与北京星辰示例科技有限公司发生劳动争议，房东李明也知情。"
            "王建国手机号 13800138000，身份证号 110101199001011234，住址：北京市朝阳区建国路88号1栋101室。"
            "原告应当依法举证。"
        )
        masked = mask.text(raw)
        for secret in ("王建国", "北京星辰示例科技有限公司", "李明", "13800138000", "110101199001011234", "北京市朝阳区建国路88号1栋101室"):
            self.assertNotIn(secret, masked)
        # Stopword protection: legal verb after role must NOT be masked as a name
        self.assertIn("原告应当", masked)
        # Consistent placeholder reuse for repeated name "王建国"
        first_token = mask.identifiers[("姓名", "王建国")]
        self.assertEqual(masked.count(first_token), 2)
        # Authorized local restoration recovers exact original string
        self.assertEqual(mask.restore(masked), raw)

    def test_precedent_analysis_extracts_stance_diff_and_jump_ids(self):
        cases = [
            {
                "id": 3,
                "corpus": "case",
                "case_id": "guide-180",
                "case_type": "指导性案例",
                "title": "指导案例180号：某劳动争议案",
                "text": "法院认为，用人单位单方解除劳动合同缺乏事实依据，应当支持劳动者关于违法解除赔偿金的请求。但劳动者主张未提供加班审批记录的加班费，缺乏依据，不予支持。",
            }
        ]
        result = analyze_precedents(
            question="公司违法辞退并拖欠加班费",
            analysis={"legal_issues": ["违法解除赔偿金", "加班费"], "entities": {"月工资": "12000元"}},
            case_contexts=cases,
            use_llm=False,
        )
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["sample_scope"]["case_count"], 1)
        self.assertEqual(result["case_comparisons"][0]["evidence_id"], 3)
        self.assertEqual(result["case_comparisons"][0]["court_stance"], "部分支持")
        self.assertGreaterEqual(len(result["supported_points"]), 1)
        self.assertGreaterEqual(len(result["unsupported_points"]), 1)

    def test_query_router_selects_fast_dispute_and_precedent_profiles(self):
        fast = route_legal_query(
            "试用期最长几个月？",
            {
                "legal_issues": ["试用期期限", "合同期限对应上限", "违法约定赔偿"],
                "entities": {"主体": "未提及", "法律关系": "劳动合同", "事项": "试用期"},
                "urgency": "普通",
            },
            auto_route=True, requested_include_cases=True, requested_multi_query=True, requested_law_graph_hops=1,
        )
        self.assertEqual(fast["profile"], "simple_statute")
        self.assertEqual(fast["max_queries"], 1)
        self.assertFalse(fast["include_cases"])
        self.assertEqual(fast["law_graph_hops"], 0)

        dispute = route_legal_query(
            "公司违法把我辞退了，我该怎么维权？",
            {"legal_issues": ["违法解除", "赔偿金"], "entities": {"主体": "公司"}, "urgency": "普通"},
            auto_route=True, requested_include_cases=True, requested_multi_query=True, requested_law_graph_hops=1,
        )
        self.assertEqual(dispute["profile"], "dispute_advice")
        self.assertEqual(dispute["max_queries"], 2)
        self.assertTrue(dispute["include_cases"])

        precedent = route_legal_query(
            "没签书面劳动合同，类似案例法院会怎么判？",
            {"legal_issues": ["未签书面劳动合同"], "entities": {}, "urgency": "普通"},
            auto_route=True, requested_include_cases=False, requested_multi_query=True, requested_law_graph_hops=1,
        )
        self.assertEqual(precedent["profile"], "precedent_or_complex")
        self.assertEqual(precedent["max_queries"], 4)
        self.assertTrue(precedent["include_cases"])

    def test_guard_allows_grounded_answer_with_procedural_tip_but_blocks_uncited_conclusion(self):
        raw_ok = {
            "conclusion": {"text": "用人单位违法解除应支付赔偿金。", "evidence_ids": [1]},
            "sections": [
                {"title": "法律依据", "items": [{"text": "按经济补偿二倍支付。", "evidence_ids": [1]}]},
                {"title": "证据建议", "items": [{"text": "注意保存工资流水和辞退通知截图。", "evidence_ids": []}]},
            ],
        }
        struct_ok, text_ok = main._normalize_answer_result(raw_ok, {1}, set())
        _, out_ok, guard_ok = main._guard_answer(struct_ok, text_ok, {"status": "disabled"}, {1}, set())
        self.assertEqual(guard_ok["status"], "passed")
        self.assertEqual(guard_ok["uncited_items_count"], 1)
        self.assertIn("违法解除", out_ok)

        raw_bad = {
            "conclusion": {"text": "未引用的核心结论。", "evidence_ids": []},
            "sections": [{"title": "依据", "items": [{"text": "某条规定。", "evidence_ids": [1]}]}],
        }
        struct_bad, text_bad = main._normalize_answer_result(raw_bad, {1}, set())
        _, _, guard_bad = main._guard_answer(struct_bad, text_bad, {"status": "disabled"}, {1}, set())
        self.assertEqual(guard_bad["status"], "qualified")
        self.assertTrue(guard_bad["conclusion_uncited"])

    def test_adaptive_weighted_rrf_favors_dense_colloquial_and_boosts_explicit_statutes(self):
        from server.qwen37_retrieval import resolve_rrf_weights, rrf_candidates

        w_lex_c, w_den_c = resolve_rrf_weights("公司没签合同辞退怎么赔")
        w_lex_e, w_den_e = resolve_rrf_weights("《劳动合同法》第四十七条怎么规定")
        self.assertLess(w_lex_c, 0.35)
        self.assertEqual(w_den_c, 1.0)
        self.assertGreaterEqual(w_lex_e, 0.8)

        bm25 = [{"_id": "b1", "_source": {"chunk_id": "b1", "title": "噪声词面", "text": "x"}}]
        dense = [{"_id": "d1", "_source": {"chunk_id": "d1", "title": "语义精准", "text": "y"}}]
        fused = rrf_candidates(bm25, dense, [], 60, query="公司没签合同辞退怎么赔")
        self.assertEqual(fused[0]["chunk_id"], "d1")

    def test_incremental_statute_diff_enriches_and_soft_deprecates_without_hard_delete(self):
        from scripts.update_statutes_incremental import apply_incremental_diff

        existing = [
            {
                "chunk_id": "law-1",
                "law_name": "中华人民共和国劳动合同法",
                "law_group": "法律",
                "article_number": 19,
                "text": "《中华人民共和国劳动合同法》 第十九条 旧正文",
                "body_text": "旧正文",
                "status": "effective",
            },
            {
                "chunk_id": "proc-1",
                "law_name": "中华人民共和国民事诉讼法",
                "law_group": "法律",
                "article_number": 64,
                "text": "《中华人民共和国民事诉讼法》 第六十四条 举证责任",
                "body_text": "举证责任",
                "status": "effective",
            },
        ]
        incoming = [
            {
                "chunk_id": "law-1-v2",
                "law_name": "中华人民共和国劳动合同法",
                "law_group": "法律",
                "article_number": 19,
                "text": "《中华人民共和国劳动合同法》 第十九条 新修订正文",
                "body_text": "新修订正文",
                "effective_date": "2026-01-01",
                "status": "effective",
            },
            {
                "chunk_id": "interp-1",
                "law_name": "最高人民法院关于适用《中华人民共和国民法典》有关担保制度的解释",
                "law_group": "司法解释",
                "article_number": 1,
                "text": "司法解释第一条",
                "body_text": "司法解释第一条",
                "status": "effective",
            },
        ]
        active, archive, stats = apply_incremental_diff(existing, incoming, verified_date="2026-12-09")
        self.assertEqual(stats["updated"], 1)
        self.assertEqual(stats["added"], 1)
        # Old version is soft-deprecated in archive, NEVER physically deleted
        self.assertEqual(len(archive), 4)
        self.assertEqual(len(active), 3)
        old_rec = next(r for r in archive if r["chunk_id"] == "law-1")
        self.assertEqual(old_rec["status"], "amended")
        self.assertEqual(old_rec["superseded_by"], "law-1-v2")
        proc_rec = next(r for r in active if r["chunk_id"] == "proc-1")
        self.assertTrue(proc_rec["is_procedural"])
        interp_rec = next(r for r in active if r["chunk_id"] == "interp-1")
        self.assertEqual(interp_rec["hierarchy_rank"], 4)

    def test_case_ruling_graph_paths_and_anti_noise_redlines(self):
        from server.case_graph import CaseRulingGraph

        law_docs = [
            {"chunk_id": "law-mfd-961", "law_name": "中华人民共和国民法典", "article_number": 961, "title": "民法典第961条", "text": "中介合同定义"},
            {"chunk_id": "law-msf-64", "law_name": "中华人民共和国民事诉讼法", "article_number": 64, "title": "民事诉讼法第64条", "text": "举证责任"},
        ]
        law_graph = LawReferenceGraph(law_docs)
        case_graph = CaseRulingGraph(
            [
                {
                    "case_id": "g-1",
                    "title": "中原物业诉陶德华居间合同纠纷案",
                    "case_type": "guiding",
                    "domain": "民事",
                    "stance": "驳回/不予支持",
                    "tags": ["民事", "居间合同", "二手房买卖", "跳单"],
                    "ruling_rules": [{"rule_id": "r1", "text": "通过其他正当途径获知同一房源的，不构成跳单违约。", "chunk_id": "g-1#gist"}],
                    "issues": [{"issue_name": "居间合同·二手房买卖", "stance": "驳回/不予支持", "key_facts_for": [], "key_facts_against": []}],
                    "core_provisions": [
                        {"law_key": "民法典", "article_number": 961, "source_section": "legacy_to_civil_code", "mapped_from_legacy": "合同法第424条"},
                        {"law_key": "民事诉讼法", "article_number": 64, "source_section": "text_citation", "mapped_from_legacy": ""},
                    ],
                    "bound_chunks": {"summary": "g-1#summary"},
                },
                {
                    "case_id": "g-2",
                    "title": "某房产中介诉购房人跳单违约案",
                    "case_type": "gazette",
                    "domain": "民事",
                    "stance": "支持/成立",
                    "tags": ["民事", "居间合同", "跳单"],
                    "ruling_rules": [{"rule_id": "r2", "text": "恶意利用独家房源绕开中介成交的，应当承担违约责任。", "chunk_id": "g-2#gist"}],
                    "issues": [{"issue_name": "居间合同·跳单", "stance": "支持/成立", "key_facts_for": [], "key_facts_against": []}],
                    "core_provisions": [{"law_key": "民法典", "article_number": 961, "source_section": "relatedLaws", "mapped_from_legacy": ""}],
                    "bound_chunks": {"summary": "g-2#summary"},
                },
            ]
        )

        # Path 1: Case -> Core Provision (blocks procedural law 64, recovers mapped Civil Code 961)
        added_p1, edges_p1 = case_graph.expand_candidates(
            [{"chunk_id": "g-1#summary", "case_id": "g-1", "corpus": "case", "rrf": 0.02}],
            question="二手房中介告我跳单违约",
            law_graph=law_graph,
            include_cases=True,
        )
        self.assertEqual(len(added_p1), 1)
        self.assertEqual(added_p1[0]["chunk_id"], "law-mfd-961")
        self.assertIn("新旧法映射", edges_p1[0]["relation_type"])

        # Path 2: Provision + CauseTag gate -> RulingRule (blocked when tags don't overlap)
        added_blocked, _ = case_graph.expand_candidates(
            [{"chunk_id": "law-mfd-961", "law_name": "中华人民共和国民法典", "article_number": 961, "corpus": "law", "rrf": 0.02}],
            question="离婚抚养权归谁",
            law_graph=law_graph,
            include_cases=True,
        )
        self.assertEqual(added_blocked, [])

        added_matched, edges_p2 = case_graph.expand_candidates(
            [{"chunk_id": "law-mfd-961", "law_name": "中华人民共和国民法典", "article_number": 961, "corpus": "law", "rrf": 0.02}],
            question="二手房居间合同跳单怎么判",
            law_graph=law_graph,
            include_cases=True,
        )
        self.assertGreaterEqual(len(added_matched), 1)
        self.assertEqual(edges_p2[0]["direction"], "law_to_ruling_rule")

        # Path 3: Contrastive stance precedent discovery
        contrastive = case_graph.find_contrastive_cases([{"case_id": "g-1"}])
        self.assertEqual(len(contrastive), 1)
        self.assertEqual(contrastive[0]["case_id"], "g-2")

    def test_hierar_graph_rule_ontology_and_reverse_liability_expansion(self):
        from scripts.build_hierar_legal_graph import (
            classify_norm_type,
            extract_domain,
            extract_ontology_features,
            extract_rule_logic,
        )

        body_obl = "用人单位应当按照劳动合同约定和国家规定，向劳动者及时足额支付劳动报酬。"
        body_liab = "用人单位违反本法第三十条规定未及时足额支付劳动报酬的，由劳动行政部门责令限期支付，逾期不支付的，责令用人单位按应付金额百分之五十以上百分之一百以下的标准向劳动者加付赔偿金。"
        self.assertEqual(classify_norm_type(body_obl, False), "义务性规范")
        self.assertEqual(classify_norm_type(body_liab, False), "责任/罚则规范")
        self.assertEqual(extract_domain("中华人民共和国劳动合同法", ["第三章"], body_obl), "劳动与社保")
        ont = extract_ontology_features("中华人民共和国劳动合同法", [], body_liab)
        self.assertIn("用人单位", ont["subject_role"])
        self.assertIn("劳动补偿与二倍赔偿", ont["liability_remedy"])
        cond, cons = extract_rule_logic(body_liab)
        self.assertTrue(bool(cond) and bool(cons))

        docs = [
            {"chunk_id": "l-30", "law_name": "中华人民共和国劳动合同法", "article_number": 30, "title": "劳动合同法第30条", "text": body_obl},
            {"chunk_id": "l-85", "law_name": "中华人民共和国劳动合同法", "article_number": 85, "title": "劳动合同法第85条", "text": body_liab},
        ]
        g = LawReferenceGraph(docs)
        g.rule_nodes[("劳动合同法", 30)] = {"norm_type": "义务性规范"}
        g.rule_nodes[("劳动合同法", 85)] = {"norm_type": "责任/罚则规范"}
        g.inbound_by_key[("劳动合同法", 30)] = [("劳动合同法", 85, "同法引用")]

        added, edges = g.expand(
            [{"id": 1, "chunk_id": "l-30", "law_name": "中华人民共和国劳动合同法", "article_number": 30, "title": "劳动合同法第30条", "text": body_obl, "corpus": "law"}],
            max_hops=1,
            max_added=2,
            question="公司拖欠工资怎么赔偿？",
        )
        self.assertEqual(len(added), 1)
        self.assertEqual(added[0]["chunk_id"], "l-85")
        self.assertIn("罚则反向补全", edges[0]["relation_type"])

    def test_rewrite_drift_overreach_and_cosine_gate(self):
        from types import SimpleNamespace
        from server.qwen37_retrieval import filter_overreach_queries, retrieve_multiple_queries

        # Overreach guard blocks hallucinated marriage/DV on plain boyfriend assault
        kept, blocked = filter_overreach_queries(
            "我男朋友把我打了，我该如何索赔？",
            [
                "一般人身侵权 故意伤害 医疗费赔偿",
                "婚姻关系 家庭暴力 反家庭暴力法 人身安全保护令",
                "夫妻共同财产 离婚赔偿标准",
            ],
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(blocked), 2)
        self.assertIn("一般人身侵权", kept[0])

        # Explicitly mentioning marriage/cohabitation allows DV query through
        kept_ok, blocked_ok = filter_overreach_queries(
            "我和老公结婚三年，他多次家暴殴打我怎么办",
            ["家庭暴力 反家庭暴力法 人身安全保护令"],
        )
        self.assertEqual(len(kept_ok), 1)
        self.assertEqual(blocked_ok, [])

        # Cosine drift gate drops orthogonal/low-similarity expansion (<0.55) and weights anchor > expansion
        class FakeIndex:
            def search(self, vector, k):
                if vector[0] > 0.9:
                    return [{"_id": "anchor-law", "_source": {"chunk_id": "anchor-law", "corpus": "law"}}]
                if vector[1] > 0.9:
                    return [{"_id": "drifted-law", "_source": {"chunk_id": "drifted-law", "corpus": "law"}}]
                return [{"_id": "aligned-law", "_source": {"chunk_id": "aligned-law", "corpus": "law"}}]

        # vec0=[1,0] anchor; vec1=[0.8,0.6] cos=0.8 (kept, weight 0.45); vec2=[0,1] cos=0.0 (dropped!)
        model = SimpleNamespace(
            encode=lambda qs, normalize_embeddings=True: [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]],
            law_index=FakeIndex(),
        )
        _, dense, _, _, timings = retrieve_multiple_queries(
            None,
            model,
            ["原问", "贴题扩写", "跑偏扩写"],
            include_dense=True,
            include_bm25=False,
            include_cases=False,
            query_weights=[1.0, 0.45, 0.45],
            drift_threshold=0.55,
        )
        ids = [row["_id"] for row in dense]
        self.assertEqual(ids[0], "anchor-law")
        self.assertIn("aligned-law", ids)
        self.assertNotIn("drifted-law", ids)
        self.assertEqual(len(timings.get("drift_filtered") or []), 1)

    def test_sat_temporal_graph_interprets_supersedes_and_diversity_cap(self):
        import json
        import tempfile
        from pathlib import Path
        from server.law_graph import LawReferenceGraph, extract_fact_date
        from server.qwen37_retrieval import apply_hierarchy_diversity_cap

        # 1. Fact date extraction extracts real event dates and ignores statute enactment dates
        self.assertEqual(extract_fact_date("我在2019年签订的借款担保合同，没约定保证方式"), "2019-06-30")
        self.assertEqual(extract_fact_date("2022年5月设立的有限责任公司，注册资本未实缴"), "2022-05-01")
        self.assertIsNone(extract_fact_date("依据2023年修订的公司法，注册资本几年缴足？"))

        # 2. Judicial interpretation diversity cap protects Basic Law from being crowded out of Top-5
        ji_name = "最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（二）"
        cands = [
            {"chunk_id": "ji-1", "corpus": "law", "law_name": ji_name, "hierarchy_rank": 4, "rrf": 0.05},
            {"chunk_id": "ji-2", "corpus": "law", "law_name": ji_name, "hierarchy_rank": 4, "rrf": 0.049},
            {"chunk_id": "ji-3", "corpus": "law", "law_name": ji_name, "hierarchy_rank": 4, "rrf": 0.048},
            {"chunk_id": "ji-4", "corpus": "law", "law_name": ji_name, "hierarchy_rank": 4, "rrf": 0.047},
            {"chunk_id": "ji-5", "corpus": "law", "law_name": ji_name, "hierarchy_rank": 4, "rrf": 0.046},
            {"chunk_id": "cc-1087", "corpus": "law", "law_name": "中华人民共和国民法典", "hierarchy_rank": 2, "rrf": 0.045},
            {"chunk_id": "cc-1062", "corpus": "law", "law_name": "中华人民共和国民法典", "hierarchy_rank": 2, "rrf": 0.044},
            {"chunk_id": "cc-1092", "corpus": "law", "law_name": "中华人民共和国民法典", "hierarchy_rank": 2, "rrf": 0.043},
        ]
        capped = apply_hierarchy_diversity_cap(cands, query="离婚分割财产法院考虑什么因素", max_per_ji=2, top_window=5)
        top5_ids = [c["chunk_id"] for c in capped[:5]]
        self.assertIn("cc-1087", top5_ids)
        self.assertEqual(capped[2]["chunk_id"], "cc-1087")
        self.assertEqual(sum(1 for c in capped[:5] if c["law_name"] == ji_name), 2)
        self.assertEqual(len(capped), 8)  # deferred, never deleted

        # 3. SAT-Graph INTERPRETS parent-pull + SUPERSEDES cross-period transitional rule expansion
        docs = [
            {"chunk_id": "ji-8", "law_name": ji_name, "title": f"{ji_name} 第八条", "article_number": 8, "effective_date": "2025-02-01", "text": "父母为子女出资购房离婚分割规则。"},
            {"chunk_id": "cc-1087", "law_name": "中华人民共和国民法典", "title": "中华人民共和国民法典 第一千零八十七条", "article_number": 1087, "effective_date": "2021-01-01", "text": "离婚时，夫妻的共同财产由双方协议处理。"},
            {"chunk_id": "cc-686", "law_name": "中华人民共和国民法典", "title": "中华人民共和国民法典 第六百八十六条", "article_number": 686, "effective_date": "2021-01-01", "text": "当事人在保证合同中对保证方式没有约定或者约定不明确的，按照一般保证承担保证责任。"},
            {"chunk_id": "te-2", "law_name": "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定", "title": "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定 第二条", "article_number": 2, "effective_date": "2021-01-01", "text": "民法典施行前的法律事实引起的民事纠纷案件，当时的法律、司法解释有规定，适用当时的法律、司法解释的规定。"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            hdir = Path(tmp)
            (hdir / "rule_nodes.jsonl").write_text(
                "\n".join([
                    json.dumps({"law_key": "民法典", "article_number": 686, "valid_from": "2021-01-01", "norm_type": "一般条款规范", "inbound_refs": []}, ensure_ascii=False),
                    json.dumps({"law_key": "民法典", "article_number": 1087, "valid_from": "2021-01-01", "norm_type": "一般条款规范", "inbound_refs": []}, ensure_ascii=False),
                ]),
                encoding="utf-8",
            )
            (hdir / "temporal_graph.json").write_text(
                json.dumps(
                    {
                        "interprets_map": {
                            "最高人民法院关于适用《民法典》婚姻家庭编的解释（二）:8": [
                                {"parent_law": "民法典", "parent_article": 1087, "source": "topic_alignment"}
                            ]
                        },
                        "supersedes_by_modern": {
                            "民法典:686": [
                                {
                                    "modern_law": "民法典",
                                    "modern_article": 686,
                                    "legacy_law": "担保法",
                                    "legacy_article": 19,
                                    "effective_date": "2021-01-01",
                                    "change_summary": "未约定保证方式由连带改为一般保证",
                                    "transitional_law": "最高人民法院关于适用《民法典》时间效力的若干规定",
                                    "transitional_article": 2,
                                }
                            ]
                        },
                        "supersedes_by_legacy": {},
                        "transitional_rules_by_law": {
                            "民法典": {
                                "effective_date": "2021-01-01",
                                "transitional_law": "最高人民法院关于适用《民法典》时间效力的若干规定",
                                "default_articles": [1, 2],
                            }
                        },
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            graph = LawReferenceGraph(docs, hierar_dir=hdir)
            self.assertTrue(graph.temporal_loaded)

            # INTERPRETS parent-pull: seed JI-8 -> pulls Civil Code 1087
            added_i, edges_i = graph.expand([docs[0]], max_hops=1, max_added=3, question="离婚财产分割")
            self.assertTrue(any(x["chunk_id"] == "cc-1087" for x in added_i))
            self.assertTrue(any("INTERPRETS" in e["relation_type"] for e in edges_i))

            # Cross-period SUPERSEDES alert + transitional rule expansion for 2019 guarantee contract
            q_2019 = "我2019年给朋友签了保证合同没写保证方式，算连带还是一般保证？"
            tcheck = graph.check_temporal_applicability([docs[2]], question=q_2019)
            self.assertTrue(tcheck["has_cross_period_risk"])
            self.assertEqual(tcheck["fact_date"], "2019-06-30")
            self.assertEqual(tcheck["alerts"][0]["superseded_legacy"][0]["legacy_law"], "担保法")
            added_t, edges_t = graph.expand([docs[2]], max_hops=1, max_added=3, question=q_2019)
            self.assertTrue(any(x["chunk_id"] == "te-2" for x in added_t))
            self.assertTrue(any("SUPERSEDES" in e["relation_type"] for e in edges_t))

    def test_law_thinker_harness_explore_verify_reexplore_and_memorize(self):
        import json
        from types import SimpleNamespace
        from server.law_thinker_harness import LawThinkerHarness, VerifiedMemoryStore

        # Hop 1 returns off-topic statute; DeepVerifier rejects it and triggers Hop 2 rewrite -> gold statute!
        def fake_explore(q: str):
            if "第763条" in q or "保理" in q and "虚构" in q:
                return [{"law_name": "中华人民共和国民法典", "article_number": 763, "article_display": "第七百六十三条", "effective_date": "2021-01-01", "text": "应收账款债权人与债务人虚构应收账款作为转让标的，与保理人订立保理合同的，应收账款债务人不得以应收账款不存在为由对抗保理人，但是保理人明知虚构的除外。"}]
            return [{"law_name": "中华人民共和国民法典", "article_number": 148, "article_display": "第一百四十八条", "effective_date": "2021-01-01", "text": "一方以欺诈手段，使对方在违背真实意思的情况下实施的民事法律行为，受欺诈方有权请求人民法院或者仲裁机构予以撤销。"}]

        calls = {"n": 0}
        def fake_create(**kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                # Hop 1 DeepVerifier: rejects Art 148 and requests Hop 2 re-explore
                content = json.dumps({
                    "verified_ids": [], "rejected_ids": [1], "knowledge_accuracy_ok": True,
                    "fact_law_relevance_score": 35, "procedural_notes": ["需核实保理人是否明知虚构并保留交易凭证"],
                    "needs_re_explore": True, "rewrite_query_for_retry": "民法典第763条 保理合同 虚构应收账款",
                    "verified_facts_to_memorize": ["保理合同基础交易涉嫌虚构"], "verdict_summary": "初检条文泛化，触发二轮补检"
                }, ensure_ascii=False)
            elif calls["n"] == 2:
                # Hop 2 DeepVerifier: approves Art 763
                content = json.dumps({
                    "verified_ids": [1], "rejected_ids": [], "knowledge_accuracy_ok": True,
                    "fact_law_relevance_score": 96, "procedural_notes": ["保理人明知虚构的举证责任在主张免责方"],
                    "needs_re_explore": False, "rewrite_query_for_retry": "",
                    "verified_facts_to_memorize": [], "verdict_summary": "已核验民法典第763条直接适用"
                }, ensure_ascii=False)
            else:
                content = "结论：原则上不得对抗保理人，但保理人明知虚构的除外（依据《民法典》第763条）。"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        mem = VerifiedMemoryStore()
        harness = LawThinkerHarness(
            explore_fn=fake_explore, law_graph=None, client=fake_client,
            verifier_model="mock", answer_model="mock", max_hops=2,
        )
        res = harness.run_turn("基础交易虚假时债务人能否对抗保理人？", memory=mem)
        self.assertTrue(res["re_explored"])
        self.assertEqual(len(res["trace"]), 2)
        self.assertEqual(res["memory_stored"]["knowledge_added"], 1)
        # Only verified Art 763 entered long-term memory; rejected Art 148 was strictly blocked!
        self.assertIn("《中华人民共和国民法典》第七百六十三条", res["memory_snapshot"]["knowledge_labels"])
        self.assertNotIn("《中华人民共和国民法典》第一百四十八条", res["memory_snapshot"]["knowledge_labels"])
        self.assertIn("第763条", res["answer"])

    def test_exact_statute_index_neighbor_window_and_crime_guard(self):
        from server.law_thinker_harness import CrimeLawGuard, ExactStatuteIndex

        meta = [
            {"chunk_id": "m1", "law_name": "中华人民共和国民法典", "normalized_law_key": "民法典", "article_number": "1084", "article_display": "第一千零八十四条", "temporal_status": "current", "text": "父母与子女间的关系，不因父母离婚而消除。"},
            {"chunk_id": "m2", "law_name": "中华人民共和国民法典", "normalized_law_key": "民法典", "article_number": "1085", "article_display": "第一千零八十五条", "temporal_status": "current", "text": "离婚后，子女由一方直接抚养的，另一方应当负担部分或者全部抚养费。前款规定的协议或者判决，不妨碍子女在必要时向父母任何一方提出超过协议或者判决原定数额的合理要求。"},
            {"chunk_id": "x1", "law_name": "中华人民共和国刑法", "normalized_law_key": "刑法", "article_number": "264", "article_display": "第二百六十四条", "temporal_status": "current", "text": "【盗窃罪】盗窃公私财物，数额较大的，处三年以下有期徒刑、拘役或者管制。"},
        ]
        idx = ExactStatuteIndex(meta)
        hits = idx.lookup_from_text("中华人民共和国民法第一千零八十四条的规定是什么？")
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["article_number"], "1084")

        adj = idx.adjacent_articles("民法典", 1085, window=1)
        self.assertEqual([a["article_number"] for a in adj], ["1084"])

        guard = CrimeLawGuard(idx)
        checks, docs = guard.detect_and_verify("被告人秘密窃取他人手机涉嫌盗窃罪，适用刑法哪一条？")
        self.assertEqual(checks[0]["charge"], "盗窃罪")
        self.assertEqual(checks[0]["expected_article"], "刑法第264条")
        self.assertEqual(docs[0]["article_number"], "264")

    def test_verify_and_refine_ranking_and_qwen35_options(self):
        import json as _json
        from types import SimpleNamespace
        from server.law_thinker_harness import CrimeLawGuard, ExactStatuteIndex, LawThinkerHarness
        from server.main import DASHSCOPE_MODEL_OPTIONS

        self.assertIn("qwen3.5-35b-a3b", DASHSCOPE_MODEL_OPTIONS["analysis"])
        self.assertIn("qwen3.5-27b", DASHSCOPE_MODEL_OPTIONS["answer"])
        self.assertIn("qwen3.5-27b", DASHSCOPE_MODEL_OPTIONS["verifier"])

        meta = [
            {"chunk_id": "x1", "law_name": "中华人民共和国刑法", "normalized_law_key": "刑法", "article_number": "264", "article_display": "第二百六十四条", "temporal_status": "current", "text": "【盗窃罪】盗窃公私财物，数额较大的，处三年以下有期徒刑。"},
        ]
        idx = ExactStatuteIndex(meta)
        guard = CrimeLawGuard(idx)

        def fake_create(**kwargs):
            content = _json.dumps({
                "verified_ids": [1],
                "rejected_ids": [2],
                "knowledge_accuracy_ok": True,
                "fact_law_relevance_score": 95,
                "procedural_notes": ["盗窃罪数额标准需结合当地司法解释核定"],
                "needs_re_explore": False,
                "rewrite_query_for_retry": "",
                "verified_facts_to_memorize": ["涉嫌盗窃罪"],
                "verdict_summary": "罪名硬核验命中刑法第264条，剔除无关法条",
            }, ensure_ascii=False)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
        harness = LawThinkerHarness(
            explore_fn=lambda q: [],
            law_graph=None,
            client=fake_client,
            verifier_model="qwen3.5-27b",
            answer_model="qwen3.5-27b",
            exact_index=idx,
            crime_guard=guard,
        )
        noisy_initial = [
            {"id": 1, "corpus": "law", "law_name": "中华人民共和国商标法", "article_display": "第一条", "text": "无关法条"},
        ]
        refined, trace = harness.verify_and_refine_ranking("涉嫌盗窃罪怎么判刑？", noisy_initial)
        self.assertTrue(trace["enabled"])
        self.assertEqual(trace["verified_law_count"], 1)
        self.assertEqual(trace["rejected_law_count"], 1)
        self.assertEqual(refined[0]["article_number"], "264")
        self.assertEqual(trace["crime_guard_checks"][0]["expected_article"], "刑法第264条")
        self.assertIn("crime_law_consistency_check", trace["tools_invoked"])

    def test_all_15_lawthinker_legal_tools_catalog_and_execution(self):
        from fastapi.testclient import TestClient
        from server.law_thinker_harness import CrimeLawGuard, ExactStatuteIndex
        from server.legal_tools import LEGAL_TOOL_CATALOG, LegalToolExecutor
        from server.main import app

        self.assertEqual(len(LEGAL_TOOL_CATALOG), 15)
        cats = [t["category"] for t in LEGAL_TOOL_CATALOG]
        self.assertEqual(cats.count("explore"), 7)
        self.assertEqual(cats.count("verify"), 6)
        self.assertEqual(cats.count("memorize"), 2)

        meta = [
            {"chunk_id": "x264", "law_name": "中华人民共和国刑法", "normalized_law_key": "刑法", "article_number": "264", "article_display": "第二百六十四条", "temporal_status": "current", "text": "【盗窃罪】盗窃公私财物，数额较大的，处三年以下有期徒刑。"},
            {"chunk_id": "m1084", "law_name": "中华人民共和国民法典", "normalized_law_key": "民法典", "article_number": "1084", "article_display": "第一千零八十四条", "temporal_status": "current", "text": "父母与子女间的关系，不因父母离婚而消除。"},
        ]
        idx = ExactStatuteIndex(meta)
        ex = LegalToolExecutor(exact_index=idx, crime_guard=CrimeLawGuard(idx))

        # 4. charge_expansion
        r_ch = ex.execute("charge_expansion", {"charges": "盗窃罪"})
        self.assertTrue(r_ch["ok"])
        self.assertEqual(r_ch["result"]["expanded"][0]["input_article"], "刑法第264条")
        self.assertTrue(len(r_ch["result"]["expanded"][0]["cross_chapter_confusable"]) >= 2)

        # 5 & 12. procedure_retrieval & procedure_check
        r_pr = ex.execute("procedure_retrieval", {"court_type": "劳动仲裁", "stage": 0})
        self.assertTrue(r_pr["ok"])
        self.assertEqual(len(r_pr["result"]["stages"]), 4)
        r_pc = ex.execute("procedure_check", {"court_type": "民事法庭", "transcript": "法官核实身份并告知申请回避，随后组织原告陈述与举证质证。"})
        self.assertTrue(r_pc["ok"])
        self.assertFalse(r_pc["result"]["compliant"])
        self.assertTrue(len(r_pc["result"]["missing_stages"]) >= 2)

        # 6, 7 & 13. template_retrieval, plan_generation, document_format_check
        r_tpl = ex.execute("template_retrieval", {"template_type": "起诉状"})
        self.assertTrue(r_tpl["ok"])
        self.assertIn("民事起诉状", r_tpl["result"]["template"])
        r_plan = ex.execute("plan_generation", {"document_type": "起诉状"}, case_memory={"entities": {"原告姓名": "张三"}})
        self.assertTrue(r_plan["ok"])
        self.assertEqual(r_plan["result"]["known_facts_count"], 1)
        valid_pleading = (
            "民事起诉状\n原告：张三，男，1990年1月1日生，汉族，住北京市。\n"
            "被告：李四，男，1988年2月2日生，汉族，住北京市。\n"
            "诉讼请求：判令被告返还借款10万元。\n"
            "事实和理由：2023年借款未还。\n"
            "证据和证据来源，证人姓名和住所：借条原件。\n此致\n北京市朝阳区人民法院"
        )
        r_fmt_ok = ex.execute("document_format_check", {"document_type": "起诉状", "document": valid_pleading})
        self.assertTrue(r_fmt_ok["ok"])
        self.assertTrue(r_fmt_ok["result"]["passed"])

        # 8 & 10. law_check & crime_law_consistency_check
        r_lc = ex.execute("law_check", {"law_name": "民法典第1084条"})
        self.assertTrue(r_lc["ok"] and r_lc["result"]["found"])
        r_cc_bad = ex.execute("crime_law_consistency_check", {"crime": "盗窃罪", "law": "第266条"})
        self.assertTrue(r_cc_bad["ok"])
        self.assertFalse(r_cc_bad["result"]["consistent"])
        self.assertEqual(r_cc_bad["result"]["expected_article"], "刑法第264条")

        # 14 & 15. memory_store & memory_fetch
        r_ms = ex.execute("memory_store", {"memory_type": "知识存储", "content": "《民法典》第一千零八十四条"})
        self.assertTrue(r_ms["ok"])
        r_mf = ex.execute("memory_fetch", {"memory_type": "全部"}, case_memory={"active_case_id": "c1", "cases": {"c1": {"verified_statutes": ["《民法典》第1084条"], "facts": {"入职": "2023-05"}}}})
        self.assertTrue(r_mf["ok"])
        self.assertEqual(len(r_mf["result"]["knowledge_memory"]), 1)

        # FastAPI /api/tools endpoint check
        client = TestClient(app)
        resp = client.get("/api/tools")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["total"], 15)

    def test_staff_optimizations_fast_path_subarticle_auto_tools_and_slim_prompt(self):
        from types import SimpleNamespace
        from server.law_thinker_harness import CrimeLawGuard, ExactStatuteIndex, LawThinkerHarness
        from server.legal_tools import LegalToolExecutor
        from server.pipeline import _slim_selected_evidence

        # 1. Sub-article disambiguation (133之一 vs 133, 287之二 vs 287)
        meta = [
            {"chunk_id": "m1084", "law_name": "中华人民共和国民法典", "normalized_law_key": "民法典", "article_number": "1084", "article_display": "第一千零八十四条", "temporal_status": "current", "text": "父母与子女间的关系，不因父母离婚而消除。"},
            {"chunk_id": "x133", "law_name": "中华人民共和国刑法", "normalized_law_key": "刑法", "article_number": "133", "article_display": "第一百三十三条", "temporal_status": "current", "text": "【交通肇事罪】违反交通运输管理法规，因而发生重大事故..."},
        ]
        idx = ExactStatuteIndex(meta)
        guard = CrimeLawGuard(idx)
        ex = LegalToolExecutor(exact_index=idx, crime_guard=guard)

        bad_dui = ex.execute("crime_law_consistency_check", {"crime": "危险驾驶罪", "law": "第133条"})
        self.assertFalse(bad_dui["result"]["consistent"])
        self.assertEqual(bad_dui["result"]["expected_article"], "刑法第一百三十三条之一")
        good_dui = ex.execute("crime_law_consistency_check", {"crime": "危险驾驶罪", "law": "第一百三十三条之一"})
        self.assertTrue(good_dui["result"]["consistent"])

        # 2. Zero-latency Fast-Path skip on simple_statute (0 LLM calls!)
        llm_calls = {"count": 0}
        def fail_if_called(**kwargs):
            llm_calls["count"] += 1
            raise AssertionError("DeepVerifier LLM should be skipped on deterministic simple_statute fast-path!")

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fail_if_called)))
        harness = LawThinkerHarness(
            explore_fn=lambda q: [],
            law_graph=None,
            client=fake_client,
            verifier_model="qwen3.5-27b",
            answer_model="qwen3.5-27b",
            exact_index=idx,
            crime_guard=guard,
        )
        refined, trace = harness.verify_and_refine_ranking(
            "民法典第1084条的内容是什么？",
            [],
            route_profile="simple_statute",
        )
        self.assertEqual(llm_calls["count"], 0)
        self.assertTrue(trace["fast_path_verified"])
        self.assertEqual(refined[0]["article_number"], "1084")

        # 3. Auto-route contextual domain tools
        invoked, outputs = ex.auto_route_contextual_tools(
            "盗窃罪和诈骗罪怎么区分？另外劳动仲裁流程怎么走，起诉状怎么准备？",
            case_memory={"entities": {"原告姓名": "王五"}},
        )
        self.assertIn("charge_expansion", invoked)
        self.assertIn("procedure_retrieval", invoked)
        self.assertIn("plan_generation", invoked)
        self.assertIn("charge_expansion", outputs)

        # 4. Prompt payload slimming strips bloat keys and duplicate body_text
        bloated = [{
            "id": 1, "corpus": "law", "title": "民法典", "law_name": "中华人民共和国民法典",
            "article_display": "第一千零八十四条", "text": "正文A", "body_text": "重复正文A",
            "source_sha256": "deadbeef" * 8, "outbound_refs": [1, 2, 3], "ontology_features": {"a": 1},
        }]
        slim = _slim_selected_evidence(bloated)
        self.assertNotIn("source_sha256", slim[0])
        self.assertNotIn("body_text", slim[0])
        self.assertNotIn("outbound_refs", slim[0])
        self.assertEqual(slim[0]["text"], "正文A")


if __name__ == "__main__":
    unittest.main()
