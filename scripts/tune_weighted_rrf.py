"""Grid-sweep weighted/adaptive RRF weights + gte-rerank-v2 on STARD 200 and LexRAG 200."""

from __future__ import annotations

import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from elasticsearch import Elasticsearch

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(WORKSPACE / ".env", override=False)
sys.path.insert(0, str(ROOT))

from scripts.eval_external_benchmarks import aggregate_metrics, dedup_articles, score_ranking
from server.qwen37_retrieval import Qwen37APIEmbedder, retrieve_evidence
from server.reranker import rerank_with_backend

EXPLICIT_STATUTE_RE = re.compile(r"(?:《[^《》]{2,30}》|第[零〇一二两三四五六七八九十百千0-9]+条)")


def weighted_rrf(
    bm25_hits: list[dict[str, Any]],
    dense_hits: list[dict[str, Any]],
    w_bm25: float,
    w_dense: float,
    k: int = 60,
) -> list[dict[str, Any]]:
    combined: dict[str, dict[str, Any]] = {}
    for name, hits, w in (("law_bm25", bm25_hits, w_bm25), ("law_dense", dense_hits, w_dense)):
        if w <= 0:
            continue
        for rank, hit in enumerate(hits, 1):
            src = hit.get("_source", hit)
            cid = str(src.get("chunk_id") or hit.get("_id") or f"{name}-{rank}")
            item = combined.setdefault(
                cid,
                {**src, "chunk_id": cid, "corpus": "law", "ranks": {}, "rrf": 0.0},
            )
            item["ranks"][name] = rank
            item["rrf"] += w / (k + rank)
    return sorted(combined.values(), key=lambda x: x["rrf"], reverse=True)


def run_grid(es: Elasticsearch, emb: Qwen37APIEmbedder, name: str, items: list[tuple[str, list[Any]]]) -> dict[str, Any]:
    def fetch(pair: tuple[str, list[Any]]):
        q, exp = pair
        lb, ld, _, _, _ = retrieve_evidence(es, emb, q, include_dense=True, include_bm25=True, include_cases=False)
        return (q, exp, lb, ld)

    with ThreadPoolExecutor(max_workers=4) as pool:
        cached = list(pool.map(fetch, items))

    configs = [
        ("equal_1.0_1.0", 1.0, 1.0, False),
        ("weighted_0.5_1.0", 0.5, 1.0, False),
        ("weighted_0.35_1.0", 0.35, 1.0, False),
        ("weighted_0.25_1.0", 0.25, 1.0, False),
        ("weighted_0.15_1.0", 0.15, 1.0, False),
        ("dense_only_0.0_1.0", 0.0, 1.0, False),
        ("adaptive_0.25_0.8", 0.25, 1.0, True),
        ("adaptive_0.30_0.85", 0.30, 1.0, True),
    ]
    out: dict[str, Any] = {}
    print(f"\n=== {name} ({len(items)} queries) ===")
    for label, wb, wd, adaptive in configs:
        rows = []
        for q, exp, lb, ld in cached:
            eff_wb = ((0.85 if wb == 0.30 else 0.80) if EXPLICIT_STATUTE_RE.search(q) else wb) if adaptive else wb
            fused = weighted_rrf(lb, ld, eff_wb, wd)
            rows.append(score_ranking(fused, exp))
        agg = aggregate_metrics(rows)
        out[label] = agg
        print(
            f"{label:24s} -> Hit@1={agg['hit1']:.4f} Hit@5={agg['hit5']:.4f} Hit@10={agg['hit10']:.4f} "
            f"Rec@5={agg['recall5']:.4f} Rec@10={agg['recall10']:.4f} MRR@10={agg['mrr10']:.4f} NDCG@10={agg['ndcg10']:.4f}"
        )

    # Evaluate adaptive_0.30_0.85 + gte-rerank-v2 (top 20 -> top 10)
    def rerank_one(entry):
        q, exp, lb, ld = entry
        eff_wb = 0.85 if EXPLICIT_STATUTE_RE.search(q) else 0.30
        fused = weighted_rrf(lb, ld, eff_wb, 1.0)
        rr, meta = rerank_with_backend("dashscope_rerank", q, {}, dedup_articles(fused, 20), 10)
        return score_ranking(rr, exp), bool(meta.get("degraded"))

    with ThreadPoolExecutor(max_workers=4) as pool:
        rr_res = list(pool.map(rerank_one, cached))
    agg_rr = aggregate_metrics([r[0] for r in rr_res])
    deg = sum(r[1] for r in rr_res)
    out["adaptive_0.30_0.85_plus_gte_rerank"] = {**agg_rr, "degraded": deg}
    print(
        f"{'adaptive+gte-rerank-v2':24s} -> Hit@1={agg_rr['hit1']:.4f} Hit@5={agg_rr['hit5']:.4f} Hit@10={agg_rr['hit10']:.4f} "
        f"Rec@5={agg_rr['recall5']:.4f} Rec@10={agg_rr['recall10']:.4f} MRR@10={agg_rr['mrr10']:.4f} NDCG@10={agg_rr['ndcg10']:.4f} degraded={deg}"
    )
    return out


def main() -> None:
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    emb = Qwen37APIEmbedder()
    retrieve_evidence(es, emb, "劳动合同试用期", include_dense=True, include_bm25=True, include_cases=False)

    stard_rows = [
        json.loads(l)
        for l in (ROOT / "data/evaluation/stard_real_200/benchmark_200.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    stard_items = [(r["question"], r["expected_articles"]) for r in stard_rows]
    stard_res = run_grid(es, emb, "STARD_200", stard_items)

    lex_rows = [
        json.loads(l)
        for l in (ROOT / "data/evaluation/lexrag_multiturn_200/benchmark_200_turns.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    lex_items = [(r["question_with_history"], r["expected_articles"]) for r in lex_rows]
    lex_res = run_grid(es, emb, "LexRAG_200_with_history", lex_items)

    out_path = ROOT / "data/evaluation/weighted_rrf_grid_summary.json"
    out_path.write_text(
        json.dumps({"stard_200": stard_res, "lexrag_200_with_history": lex_res}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
