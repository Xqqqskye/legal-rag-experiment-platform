"""Evaluate the 100-question retrieval benchmark against live Elasticsearch BM25 + Qwen3.7 Dense."""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from elasticsearch import Elasticsearch

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(WORKSPACE / ".env", override=False)
sys.path.insert(0, str(ROOT))

from server.qwen37_retrieval import Qwen37APIEmbedder, retrieve_evidence, rrf_candidates


def main() -> None:
    dataset_path = ROOT / "data" / "evaluation" / "legal_rag_100_20261026" / "dataset.jsonl"
    out_path = ROOT / "data" / "evaluation" / "legal_rag_100_20261026" / "summary_es_option_a.json"
    cases = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    if not es.ping():
        raise RuntimeError("Elasticsearch is not reachable on 127.0.0.1:9200")
    embedder = Qwen37APIEmbedder()
    rrf_k = int(os.getenv("RRF_K", "60"))

    # Warm up connection & embedding HTTP keep-alive once
    retrieve_evidence(es, embedder, "劳动合同经济补偿", include_dense=True, include_bm25=True, include_cases=True)

    rows = []
    times = []
    bm25_law_times = []
    bm25_case_times = []
    embed_times = []
    degraded_count = 0

    for idx, case in enumerate(cases, 1):
        started = time.perf_counter()
        lb, ld, cb, cd, breakdown = retrieve_evidence(
            es, embedder, case["question"], include_dense=True, include_bm25=True, include_cases=True
        )
        fused = rrf_candidates(lb, ld, cd, rrf_k, case_bm25=cb)
        seen_cases, top20 = set(), []
        for item in fused:
            if item.get("corpus") == "case":
                key = str(item.get("parent_id") or item.get("case_id") or item.get("title"))
                if key in seen_cases:
                    continue
                seen_cases.add(key)
            top20.append(item)
            if len(top20) == 20:
                break
        elapsed = time.perf_counter() - started
        times.append(elapsed)
        if "law_bm25" in breakdown:
            bm25_law_times.append(float(breakdown["law_bm25"]))
        if "case_bm25" in breakdown:
            bm25_case_times.append(float(breakdown["case_bm25"]))
        if "query_embedding" in breakdown:
            embed_times.append(float(breakdown["query_embedding"]))
        if breakdown.get("degraded_branches"):
            degraded_count += 1

        target = set(case.get("expected_law_ids") or case.get("expected_case_ids") or [])
        gold_rank = None
        for rank, hit in enumerate(top20, 1):
            parent = str(hit.get("parent_id") or hit.get("case_id") or "")
            if parent in target:
                gold_rank = rank
                break
        rows.append(
            {
                "id": case["id"],
                "source_type": case["source_type"],
                "target_rank": gold_rank,
                "hit_at_1": gold_rank is not None and gold_rank <= 1,
                "hit_at_5": gold_rank is not None and gold_rank <= 5,
                "hit_at_10": gold_rank is not None and gold_rank <= 10,
                "mrr_at_10": round(1.0 / gold_rank, 6) if gold_rank and gold_rank <= 10 else 0.0,
                "latency_sec": round(elapsed, 4),
            }
        )

    groups = {}
    for kind in ("law", "case"):
        g = [r for r in rows if r["source_type"] == kind]
        groups[kind] = {
            "count": len(g),
            "hit_rate_at_1": round(sum(r["hit_at_1"] for r in g) / len(g), 4),
            "hit_rate_at_5": round(sum(r["hit_at_5"] for r in g) / len(g), 4),
            "hit_rate_at_10": round(sum(r["hit_at_10"] for r in g) / len(g), 4),
            "mrr_at_10": round(statistics.fmean(r["mrr_at_10"] for r in g), 4),
            "not_found_top20": sum(r["target_rank"] is None for r in g),
        }

    ordered_times = sorted(times)
    summary = {
        "status": "completed",
        "benchmark": "legal_rag_source_grounded_100",
        "run_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "total_queries": len(rows),
        "retrieval": {
            "lexical": "elasticsearch (law_bm25_latest + case_bm25_latest)",
            "dense": embedder.model,
            "fusion": "RRF",
            "reranker": "disabled (direct RRF)",
            "law_rows": embedder.law_index.index.ntotal,
            "case_rows": embedder.case_index.index.ntotal,
            "degraded_queries": degraded_count,
        },
        "metrics": groups,
        "latency_sec": {
            "mean": round(statistics.fmean(times), 4),
            "median": round(statistics.median(times), 4),
            "p95": round(ordered_times[math.ceil(0.95 * len(ordered_times)) - 1], 4),
            "law_bm25_mean": round(statistics.fmean(bm25_law_times), 4) if bm25_law_times else None,
            "case_bm25_mean": round(statistics.fmean(bm25_case_times), 4) if bm25_case_times else None,
            "query_embedding_mean": round(statistics.fmean(embed_times), 4) if embed_times else None,
        },
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
