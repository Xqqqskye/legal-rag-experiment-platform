"""Run retrieval & rerank ablation benchmarks on GitHub STARD (200) and LexRAG (200 turns).

Measures multi-label statute-level metrics against the local 517-law corpus:
- Hit@1, Hit@5, Hit@10
- Recall@5, Recall@10 (fraction of all ground-truth articles recovered)
- MRR@10
- NDCG@10
- Mean & P95 latency
"""

from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from elasticsearch import Elasticsearch

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(WORKSPACE / ".env", override=False)
sys.path.insert(0, str(ROOT))

from scripts.prepare_external_benchmarks import norm_law
from server.legal_graph import LegalKnowledgeGraph, parse_article_number
from server.qwen37_retrieval import Qwen37APIEmbedder, retrieve_evidence, rrf_candidates
from server.reranker import rerank_with_backend


def doc_article_key(doc: dict[str, Any]) -> tuple[str, int] | None:
    lk = norm_law(doc.get("law_name") or doc.get("title") or "")
    an = parse_article_number(doc.get("article_number") or doc.get("article_display") or doc.get("title") or "")
    if lk and an:
        return (lk, an)
    return None


def dedup_articles(docs: list[dict[str, Any]], limit: int = 20) -> list[dict[str, Any]]:
    seen: set[tuple[str, int]] = set()
    out: list[dict[str, Any]] = []
    for doc in docs:
        key = doc_article_key(doc)
        if key is not None:
            if key in seen:
                continue
            seen.add(key)
        out.append(doc)
        if len(out) >= limit:
            break
    return out


def score_ranking(ranked_docs: list[dict[str, Any]], expected_pairs: list[list[Any]]) -> dict[str, float]:
    gold = {(str(pair[0]), int(pair[1])) for pair in expected_pairs}
    if not gold:
        return {"hit1": 0.0, "hit5": 0.0, "hit10": 0.0, "recall5": 0.0, "recall10": 0.0, "mrr10": 0.0, "ndcg10": 0.0}

    deduped = dedup_articles(ranked_docs, limit=10)
    keys = [doc_article_key(d) for d in deduped]

    first_rank = None
    for idx, k in enumerate(keys, 1):
        if k in gold:
            first_rank = idx
            break

    hits_5 = {k for k in keys[:5] if k in gold}
    hits_10 = {k for k in keys[:10] if k in gold}

    # Binary relevance NDCG@10
    dcg = 0.0
    for idx, k in enumerate(keys[:10], 1):
        if k in gold:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(gold), 10)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    ndcg10 = dcg / idcg if idcg > 0 else 0.0

    return {
        "hit1": 1.0 if (first_rank is not None and first_rank <= 1) else 0.0,
        "hit5": 1.0 if (first_rank is not None and first_rank <= 5) else 0.0,
        "hit10": 1.0 if (first_rank is not None and first_rank <= 10) else 0.0,
        "recall5": len(hits_5) / len(gold),
        "recall10": len(hits_10) / len(gold),
        "mrr10": (1.0 / first_rank) if (first_rank is not None and first_rank <= 10) else 0.0,
        "ndcg10": ndcg10,
    }


def aggregate_metrics(rows: list[dict[str, float]], latencies: list[float] | None = None) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    out: dict[str, Any] = {"count": len(rows)}
    for k in ("hit1", "hit5", "hit10", "recall5", "recall10", "mrr10", "ndcg10"):
        out[k] = round(statistics.fmean(r[k] for r in rows), 4)
    if latencies:
        ordered = sorted(latencies)
        out["latency_mean_sec"] = round(statistics.fmean(ordered), 4)
        out["latency_p95_sec"] = round(ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)], 4)
    return out


def run_stard_ablation(
    es: Elasticsearch,
    embedder: Qwen37APIEmbedder,
    law_graph: LegalKnowledgeGraph,
    rrf_k: int,
    *,
    run_rerank: bool = True,
) -> dict[str, Any]:
    path = ROOT / "data" / "evaluation" / "stard_real_200" / "benchmark_200.jsonl"
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    methods = ["bm25_only", "dense_only", "hybrid_rrf", "hybrid_rrf_plus_graph"]
    if run_rerank:
        methods.append("hybrid_rrf_plus_gte_rerank")

    scores: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    scores_multi: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    scores_single: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    latencies: dict[str, list[float]] = {m: [] for m in methods}
    rerank_degraded = 0
    graph_added_total = 0

    def process_one(case: dict[str, Any]) -> dict[str, Any]:
        q = case["question"]
        expected = case["expected_articles"]
        t0 = time.perf_counter()
        lb, ld, _, _, breakdown = retrieve_evidence(
            es, embedder, q, include_dense=True, include_bm25=True, include_cases=False
        )
        hybrid_elapsed = time.perf_counter() - t0
        fused = rrf_candidates(lb, ld, [], rrf_k)

        # Law graph expansion on top-5 seeds (max_added=3)
        t_g = time.perf_counter()
        added, _ = law_graph.expand(dedup_articles(fused, 5), max_hops=1, max_added=3)
        graph_elapsed = hybrid_elapsed + (time.perf_counter() - t_g)
        fused_with_graph = dedup_articles(fused, 5) + added + fused[5:]

        bm25_ranked = rrf_candidates(lb, [], [], rrf_k)
        dense_ranked = rrf_candidates([], ld, [], rrf_k)
        res = {
            "is_multi": len(expected) >= 2,
            "graph_added": len(added),
            "bm25_only": (score_ranking(bm25_ranked, expected), float(breakdown.get("law_bm25", 0.0))),
            "dense_only": (score_ranking(dense_ranked, expected), float(breakdown.get("query_embedding", 0.0))),
            "hybrid_rrf": (score_ranking(fused, expected), hybrid_elapsed),
            "hybrid_rrf_plus_graph": (score_ranking(fused_with_graph, expected), graph_elapsed),
        }

        if run_rerank:
            t_r = time.perf_counter()
            reranked, meta = rerank_with_backend(
                "dashscope_rerank", q, {}, dedup_articles(fused, 20), 10
            )
            rerank_elapsed = hybrid_elapsed + (time.perf_counter() - t_r)
            res["hybrid_rrf_plus_gte_rerank"] = (score_ranking(reranked, expected), rerank_elapsed)
            res["rerank_degraded"] = bool(meta.get("degraded"))
        return res

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(process_one, cases))

    for r in results:
        graph_added_total += r["graph_added"]
        if r.get("rerank_degraded"):
            rerank_degraded += 1
        for m in methods:
            sc, lat = r[m]
            scores[m].append(sc)
            latencies[m].append(lat)
            if r["is_multi"]:
                scores_multi[m].append(sc)
            else:
                scores_single[m].append(sc)

    summary = {
        "benchmark": "STARD_200_real_12348_queries",
        "run_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "total_queries": len(cases),
        "single_article_queries": len(scores_single["hybrid_rrf"]),
        "multi_article_queries": len(scores_multi["hybrid_rrf"]),
        "graph_avg_added_per_query": round(graph_added_total / max(1, len(cases)), 3),
        "rerank_degraded_count": rerank_degraded,
        "overall": {m: aggregate_metrics(scores[m], latencies[m]) for m in methods},
        "single_article_subset": {m: aggregate_metrics(scores_single[m]) for m in methods},
        "multi_article_subset": {m: aggregate_metrics(scores_multi[m]) for m in methods},
    }
    out_path = ROOT / "data" / "evaluation" / "stard_real_200" / "ablation_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_lexrag_ablation(
    es: Elasticsearch,
    embedder: Qwen37APIEmbedder,
    rrf_k: int,
    *,
    run_rerank: bool = True,
) -> dict[str, Any]:
    path = ROOT / "data" / "evaluation" / "lexrag_multiturn_200" / "benchmark_200_turns.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    methods = ["hybrid_no_history", "hybrid_with_history"]
    if run_rerank:
        methods.append("hybrid_with_history_plus_gte_rerank")

    scores_all: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    scores_t1: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    scores_t2_5: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    latencies: dict[str, list[float]] = {m: [] for m in methods}
    rerank_degraded = 0

    def process_turn(row: dict[str, Any]) -> dict[str, Any]:
        q_raw = row["question"]
        q_hist = row["question_with_history"]
        expected = row["expected_articles"]
        turn = int(row["turn"])

        # 1. No-history retrieval
        t0 = time.perf_counter()
        lb0, ld0, _, _, _ = retrieve_evidence(
            es, embedder, q_raw, include_dense=True, include_bm25=True, include_cases=False
        )
        lat0 = time.perf_counter() - t0
        fused0 = rrf_candidates(lb0, ld0, [], rrf_k)

        # 2. With-history retrieval (identical to no-history on Turn 1)
        if turn == 1 or q_hist == q_raw:
            fused1 = fused0
            lat1 = lat0
        else:
            t1 = time.perf_counter()
            lb1, ld1, _, _, _ = retrieve_evidence(
                es, embedder, q_hist, include_dense=True, include_bm25=True, include_cases=False
            )
            lat1 = time.perf_counter() - t1
            fused1 = rrf_candidates(lb1, ld1, [], rrf_k)

        out: dict[str, Any] = {
            "turn": turn,
            "hybrid_no_history": (score_ranking(fused0, expected), lat0),
            "hybrid_with_history": (score_ranking(fused1, expected), lat1),
        }
        if run_rerank:
            t_r = time.perf_counter()
            reranked, meta = rerank_with_backend(
                "dashscope_rerank", q_hist, {}, dedup_articles(fused1, 20), 10
            )
            lat_r = lat1 + (time.perf_counter() - t_r)
            out["hybrid_with_history_plus_gte_rerank"] = (score_ranking(reranked, expected), lat_r)
            out["rerank_degraded"] = bool(meta.get("degraded"))
        return out

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(process_turn, rows))

    for r in results:
        if r.get("rerank_degraded"):
            rerank_degraded += 1
        is_t1 = r["turn"] == 1
        for m in methods:
            sc, lat = r[m]
            scores_all[m].append(sc)
            latencies[m].append(lat)
            if is_t1:
                scores_t1[m].append(sc)
            else:
                scores_t2_5[m].append(sc)

    summary = {
        "benchmark": "LexRAG_200_multiturn_40x5",
        "run_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "total_turns": len(rows),
        "turn_1_count": len(scores_t1["hybrid_no_history"]),
        "turns_2_to_5_count": len(scores_t2_5["hybrid_no_history"]),
        "rerank_degraded_count": rerank_degraded,
        "overall": {m: aggregate_metrics(scores_all[m], latencies[m]) for m in methods},
        "turn_1_standalone": {m: aggregate_metrics(scores_t1[m]) for m in methods},
        "turns_2_to_5_followup": {m: aggregate_metrics(scores_t2_5[m]) for m in methods},
    }
    out_path = ROOT / "data" / "evaluation" / "lexrag_multiturn_200" / "ablation_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    if not es.ping():
        raise RuntimeError("Elasticsearch is not reachable on 127.0.0.1:9200")
    embedder = Qwen37APIEmbedder()
    law_graph = LegalKnowledgeGraph(embedder.law_index.metadata)
    rrf_k = int(os.getenv("RRF_K", "60"))

    # Warm up HTTP & ES once
    retrieve_evidence(es, embedder, "劳动合同试用期规定", include_dense=True, include_bm25=True, include_cases=False)

    print("Running STARD 200 ablation...")
    t0 = time.perf_counter()
    stard = run_stard_ablation(es, embedder, law_graph, rrf_k, run_rerank=True)
    print(f"STARD done in {time.perf_counter() - t0:.1f}s")
    print("STARD_SUMMARY:", json.dumps(stard, ensure_ascii=False))

    print("Running LexRAG 200-turn ablation...")
    t1 = time.perf_counter()
    lexrag = run_lexrag_ablation(es, embedder, rrf_k, run_rerank=True)
    print(f"LexRAG done in {time.perf_counter() - t1:.1f}s")
    print("LEXRAG_SUMMARY:", json.dumps(lexrag, ensure_ascii=False))


if __name__ == "__main__":
    main()
