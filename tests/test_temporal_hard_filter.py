"""Unit & integration tests for Pre-Retrieval Multi-Version Date Hard-Filtering
(ICAIL 2026 Asking For An Old Friend + ICML AI4Law 2026 FiscalQA Pro route).
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from server.qwen37_retrieval import LocalBM25Index
from server.temporal_version_store import (
    DEFAULT_VERSIONED_CORPUS_PATH,
    TemporalVersionStore,
    extract_temporal_anchor,
    is_in_force_on,
)


ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = ROOT / "data" / "benchmarks" / "fiscalqa_cn" / "questions_nuggets.jsonl"


class TestTemporalHardFilter(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = TemporalVersionStore(DEFAULT_VERSIONED_CORPUS_PATH)
        with QUESTIONS_PATH.open(encoding="utf-8") as handle:
            cls.questions = [json.loads(line) for line in handle if line.strip()]

    def test_corpus_half_open_interval_non_overlap_invariant(self) -> None:
        self.assertTrue(self.store.loaded)
        self.assertGreaterEqual(len(self.store.records), 60)
        for fam, recs in self.store.by_family.items():
            ordered = sorted(recs, key=lambda r: r["valid_from"])
            for prev, curr in zip(ordered, ordered[1:]):
                prev_end = prev["valid_to"] or "9999-12-31"
                self.assertLessEqual(
                    prev_end,
                    curr["valid_from"],
                    f"Overlapping interval in family={fam}: {prev['version_uri']} vs {curr['version_uri']}",
                )

    def test_is_in_force_on_half_open_boundaries(self) -> None:
        # [2011-09-01, 2018-10-01): inclusive start, exclusive end
        self.assertEqual(is_in_force_on("2011-09-01", "2018-10-01", "2011-08-31"), (False, "future"))
        self.assertEqual(is_in_force_on("2011-09-01", "2018-10-01", "2011-09-01"), (True, "in_force"))
        self.assertEqual(is_in_force_on("2011-09-01", "2018-10-01", "2018-09-30"), (True, "in_force"))
        self.assertEqual(is_in_force_on("2011-09-01", "2018-10-01", "2018-10-01"), (False, "expired"))
        self.assertEqual(is_in_force_on("2024-07-01", None, "2026-05-01"), (True, "in_force"))

    def test_extract_temporal_anchor_all_32_benchmark_questions(self) -> None:
        for q in self.questions:
            got = extract_temporal_anchor(q["question"])["fact_date"]
            self.assertEqual(
                got,
                q["gold_anchor_date"],
                f"Anchor date mismatch on {q['question_id']}: got={got}, expected={q['gold_anchor_date']}",
            )

    def test_extract_temporal_anchor_explicit_and_case_memory_priority(self) -> None:
        explicit = extract_temporal_anchor("合同违约怎么赔", explicit_date="2018-05-10")
        self.assertEqual(explicit["fact_date"], "2018-05-10")
        self.assertEqual(explicit["source"], "explicit")

        mem = {
            "active_case_id": "case-1",
            "cases": {"case-1": {"facts": {"签约时间": {"value": "2019年4月1日"}}}},
        }
        from_mem = extract_temporal_anchor("没约定保证方式怎么认定？", case_memory=mem)
        self.assertEqual(from_mem["fact_date"], "2019-04-01")
        self.assertTrue(from_mem["source"].startswith("case_memory:"))

    def test_pre_retrieval_hard_filter_zero_wrong_version_leakage(self) -> None:
        for q in self.questions:
            gold = set(q["gold_version_uris"])
            gold_trans = set(q.get("transitional_version_uris") or [])
            gold_fams = {self.store.by_uri[u]["legacy_family"] for u in gold}

            res = self.store.search_slice(q["question"], q["gold_anchor_date"], top_k=5, include_transitional=True)
            primary_uris = {h["_source"]["version_uri"] for h in res["hits"]}
            all_uris = primary_uris | {h["_source"]["version_uri"] for h in res["transitional_hits"]}

            # 100% Gold version recall + transitional rule recall
            self.assertTrue(gold.issubset(primary_uris), f"{q['question_id']} missed gold {gold - primary_uris}")
            self.assertTrue(
                (gold | gold_trans).issubset(all_uris),
                f"{q['question_id']} missed transitional {(gold | gold_trans) - all_uris}",
            )
            # 0% Wrong-Version Leakage
            for h in res["hits"]:
                src = h["_source"]
                if src.get("legacy_family") in gold_fams:
                    self.assertIn(
                        src["version_uri"],
                        gold,
                        f"Wrong-version leakage on {q['question_id']}: {src['version_uri']}",
                    )

    def test_company_law_art88_three_period_reply_2024_15(self) -> None:
        q = "我在2023年3月转让了未届出资期限的股权，新公司法生效后债权人能按第88条第1款要求我承担补充责任吗？"
        res = self.store.search_slice(q, "2023-03-01", top_k=5, include_transitional=True)
        primary_uris = [h["_source"]["version_uri"] for h in res["hits"]]
        trans_uris = [h["_source"]["version_uri"] for h in res["transitional_hits"]]
        self.assertIn("COMP_transfer_v2014-03-01", primary_uris)
        self.assertNotIn("COMP_art88_v2024-07-01", primary_uris)
        # Must attach the superseding Dec 2024 FaShi [2024] 15 reply, NOT the overruled July 2024 art4
        self.assertIn("COMP_trans_2024_15_reply", trans_uris)
        self.assertNotIn("COMP_trans_2024_spc_art4_v1", trans_uris)

    def test_local_bm25_pre_retrieval_date_hard_filter(self) -> None:
        docs = [
            {
                "chunk_id": "new-2026",
                "title": "中华人民共和国治安管理处罚法 第十九条",
                "text": "为了免受正在进行的不法侵害而采取的制止行为正当防卫不受处罚",
                "effective_date": "2026-01-01",
                "expiry_date": "",
                "corpus": "law",
            },
            {
                "chunk_id": "old-2013",
                "title": "中华人民共和国治安管理处罚法（2012修正）第二十一条",
                "text": "已满十四周岁不满十六周岁违反治安管理不执行行政拘留正当防卫条款缺失",
                "effective_date": "2013-01-01",
                "expiry_date": "2026-01-01",
                "corpus": "law",
            },
        ]
        bm25 = LocalBM25Index(docs, corpus="law")
        stats_2024: dict[str, int] = {}
        hits_2024 = bm25.search("治安管理处罚法 正当防卫 行政拘留", 5, as_of_date="2024-08-01", temporal_stats=stats_2024)
        self.assertEqual([h["_id"] for h in hits_2024], ["old-2013"])
        self.assertEqual(stats_2024.get("bm25_excluded_future"), 1)

        stats_2026: dict[str, int] = {}
        hits_2026 = bm25.search("治安管理处罚法 正当防卫 行政拘留", 5, as_of_date="2026-03-01", temporal_stats=stats_2026)
        self.assertEqual([h["_id"] for h in hits_2026], ["new-2026"])
        self.assertEqual(stats_2026.get("bm25_excluded_expired"), 1)

    def test_temporal_api_endpoints(self) -> None:
        import server.main as demo_main

        with patch.object(demo_main.runtime, "initialize", lambda: None), patch.object(
            demo_main.runtime, "close", lambda: None
        ):
            client = TestClient(demo_main.app)
            ov = client.get("/api/temporal/overview")
            self.assertEqual(ov.status_code, 200)
            ov_data = ov.json()
            self.assertTrue(ov_data["loaded"])
            self.assertGreaterEqual(ov_data["total_versions"], 60)

            tl = client.get("/api/temporal/timeline", params={"family": "iit_threshold_deduction"})
            self.assertEqual(tl.status_code, 200)
            self.assertEqual(tl.json()["count"], 5)

            sl = client.post(
                "/api/temporal/slice-search",
                json={
                    "query": "2017年5月月薪6000元个人所得税起征点是多少？",
                    "top_k": 3,
                    "include_transitional": True,
                },
            )
            self.assertEqual(sl.status_code, 200)
            sl_data = sl.json()
            self.assertEqual(sl_data["anchor"]["fact_date"], "2017-05-01")
            self.assertEqual(sl_data["hits"][0]["_source"]["version_uri"], "IIT_art6_v2011-09-01")
            self.assertTrue(len(sl_data["blocked_wrong_era"]) >= 1)


if __name__ == "__main__":
    unittest.main()
