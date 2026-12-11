"""Evaluate Multi-Turn Topic-Shift Coreference + DashScope gte-rerank-v2 on the Unbiased 100+100 Golden Set.

Measures:
1. Multi-Turn `topic_shift` minimal coreference impact on Hit@1 / NegDrift@1 (comparing old vs new analysis prompt)
2. DashScope `gte-rerank-v2` (Top-20 -> Top-10) impact on Hit@1, Hit@5, Recall@5, MRR@10, NDCG@10
3. Exact P50 / P95 rerank API latency
4. Pure `gte-rerank-v2` vs `gte-rerank-v2 + Judicial-Interpretation Diversity Cap (max_per_ji=2)`
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from elasticsearch import Elasticsearch

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(WORKSPACE / ".env", override=False)
sys.path.insert(0, str(ROOT))

from scripts.eval_anchor_and_drift_golden100 import merge_weighted_branch
from scripts.eval_external_benchmarks import aggregate_metrics, dedup_articles, score_ranking
from server.pipeline import DEFAULT_PROMPTS, analyze_query, llm_client
from server.qwen37_retrieval import (
    Qwen37APIEmbedder,
    apply_hierarchy_diversity_cap,
    filter_overreach_queries,
    retrieve,
    rrf_candidates,
)
from server.reranker import _dashscope_gte_rerank


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", "", str(s or ""))


def _drift_vs_base(base_sc: list[dict[str, float]], test_sc: list[dict[str, float]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ("hit1", "hit5"):
        base_hit = sum(1 for b in base_sc if b[k] > 0)
        base_miss = len(base_sc) - base_hit
        neg_drift = sum(1 for b, t in zip(base_sc, test_sc) if b[k] > 0 and t[k] == 0)
        pos_rescue = sum(1 for b, t in zip(base_sc, test_sc) if b[k] == 0 and t[k] > 0)
        out[k] = {
            "base_hits": base_hit,
            "negative_drift_count": neg_drift,
            "negative_drift_rate": round(neg_drift / max(1, base_hit), 4),
            "positive_rescue_count": pos_rescue,
            "net_gain": pos_rescue - neg_drift,
        }
    return out


def eval_suite(
    name: str,
    rows: list[dict[str, Any]],
    *,
    is_multiturn: bool,
    es: Elasticsearch,
    emb: Qwen37APIEmbedder,
    client: Any,
    analysis_model: str,
    rrf_k: int,
    old_rw_cache: dict[str, dict[str, Any]],
    new_rw_cache: dict[str, dict[str, Any]],
    new_rw_cache_path: Path,
) -> dict[str, Any]:
    # For multi-turn, run fresh topic_shift-aware analysis prompt; for single-turn reuse or run fresh
    todo = [r for r in rows if str(r["id"]) not in new_rw_cache]
    if todo:
        if not is_multiturn:
            # Single-turn doesn't need topic_shift; reuse old cache where present
            still_todo = []
            for r in todo:
                rid = str(r["id"])
                if rid in old_rw_cache:
                    new_rw_cache[rid] = old_rw_cache[rid]
                else:
                    still_todo.append(r)
            todo = still_todo

        if todo:
            def _analyze_one(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
                q = row["question_with_history"] if is_multiturn else row["question"]
                try:
                    ana = analyze_query(client, analysis_model, q, DEFAULT_PROMPTS["analysis"])
                    ana.pop("_usage", None)
                except Exception as exc:
                    ana = {"standalone_query": q, "retrieval_query": q, "retrieval_queries": [], "error": str(exc)[:80]}
                return str(row["id"]), ana

            with ThreadPoolExecutor(max_workers=8) as pool:
                fresh = list(pool.map(_analyze_one, todo))
            with new_rw_cache_path.open("a", encoding="utf-8") as f:
                for rid, ana in fresh:
                    new_rw_cache[rid] = ana
                    f.write(json.dumps({"id": rid, "analysis": ana}, ensure_ascii=False) + "\n")

    # Collect all distinct query strings across raw, old-anchor, and new-topic_shift-anchor
    all_qs: list[str] = []
    seen_q: set[str] = set()

    def _reg(q: str) -> str:
        s = str(q or "").strip()
        if s and s not in seen_q:
            seen_q.add(s)
            all_qs.append(s)
        return s

    def _build_qpack(row: dict[str, Any], ana: dict[str, Any]) -> tuple[str, list[str], list[float]]:
        raw_q = row["question_with_history"] if is_multiturn else row["question"]
        standalone = str(ana.get("standalone_query") or "").strip()
        anchor_q = standalone if (is_multiturn and standalone) else raw_q
        primary_rw = str(ana.get("rewrite_query") or ana.get("retrieval_query") or "").strip() or anchor_q
        raw_subs = [str(x).strip() for x in (ana.get("retrieval_queries") or []) if str(x).strip()]
        aux: list[str] = []
        seen_a: set[str] = {_norm_key(anchor_q)}
        for c in [primary_rw, *raw_subs]:
            k = _norm_key(c)
            if k and k not in seen_a:
                seen_a.add(k)
                aux.append(c)
            if len(aux) >= 3:
                break
        kept_aux, _ = filter_overreach_queries(anchor_q, aux, context_text=raw_q)
        qs = [anchor_q, *kept_aux]
        ws = [1.0] + [0.40] * len(kept_aux)
        for q_str in qs:
            _reg(q_str)
        return anchor_q, qs, ws

    row_packs: list[dict[str, Any]] = []
    topic_shift_counts: dict[str, int] = {}
    for row in rows:
        raw_q = row["question_with_history"] if is_multiturn else row["question"]
        _reg(raw_q)
        rid = str(row["id"])
        old_ana = old_rw_cache.get(rid) or new_rw_cache[rid]
        new_ana = new_rw_cache[rid]
        ts = str(new_ana.get("topic_shift") or "unspecified")
        topic_shift_counts[ts] = topic_shift_counts.get(ts, 0) + 1
        old_anchor, old_qs, old_ws = _build_qpack(row, old_ana)
        new_anchor, new_qs, new_ws = _build_qpack(row, new_ana)
        row_packs.append(
            {
                "row": row,
                "raw_q": raw_q,
                "old_anchor": old_anchor,
                "old_qs": old_qs,
                "old_ws": old_ws,
                "new_anchor": new_anchor,
                "new_qs": new_qs,
                "new_ws": new_ws,
            }
        )

    # Batch dense encode + parallel ES BM25 (Top-20 so gte-rerank-v2 has rich 20-doc candidate pool!)
    top_k_dense = 20
    dense_map: dict[str, list[dict[str, Any]]] = {}
    bm25_map: dict[str, list[dict[str, Any]]] = {}

    for i in range(0, len(all_qs), 40):
        chunk = all_qs[i : i + 40]
        vecs = emb.encode(chunk, normalize_embeddings=True)
        for q_str, v in zip(chunk, vecs):
            dense_map[q_str] = emb.law_index.search(v, top_k_dense)

    def _bm25_one(q_str: str) -> tuple[str, list[dict[str, Any]]]:
        return q_str, retrieve(es, emb, q_str, include_dense=False)[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        for q_str, hits in pool.map(_bm25_one, all_qs):
            bm25_map[q_str] = hits

    sc_raw: list[dict[str, float]] = []
    sc_old_anchor: list[dict[str, float]] = []
    sc_new_anchor: list[dict[str, float]] = []
    rerank_inputs: list[tuple[dict[str, Any], str, list[dict[str, Any]]]] = []

    for pack in row_packs:
        row = pack["row"]
        raw_q = pack["raw_q"]
        # 1. No-rewrite
        fused_raw = dedup_articles(
            rrf_candidates(bm25_map[raw_q], dense_map[raw_q], [], rrf_k, query=raw_q, max_per_ji=2), 10
        )
        sc_raw.append(score_ranking(fused_raw, row["expected_articles"]))

        # 2. Old Anchor(1.0) + Aux(0.4)
        lb_old = merge_weighted_branch([(i, bm25_map[q]) for i, q in enumerate(pack["old_qs"])], pack["old_ws"], rrf_k)
        ld_old = merge_weighted_branch([(i, dense_map[q]) for i, q in enumerate(pack["old_qs"])], pack["old_ws"], rrf_k)
        fused_old = dedup_articles(rrf_candidates(lb_old, ld_old, [], rrf_k, query=pack["old_anchor"], max_per_ji=2), 10)
        sc_old_anchor.append(score_ranking(fused_old, row["expected_articles"]))

        # 3. New Topic-Shift Anchor(1.0) + Aux(0.4)
        lb_new = merge_weighted_branch([(i, bm25_map[q]) for i, q in enumerate(pack["new_qs"])], pack["new_ws"], rrf_k)
        ld_new = merge_weighted_branch([(i, dense_map[q]) for i, q in enumerate(pack["new_qs"])], pack["new_ws"], rrf_k)
        # Keep Top-20 unique articles for gte-rerank-v2!
        fused_new_20 = dedup_articles(
            rrf_candidates(lb_new, ld_new, [], rrf_k, query=pack["new_anchor"], max_per_ji=2), 20
        )
        sc_new_anchor.append(score_ranking(fused_new_20[:10], row["expected_articles"]))
        rerank_inputs.append((row, pack["new_anchor"], fused_new_20))

    # 4. Run DashScope gte-rerank-v2 (Top-20 -> Top-10) in 6-way parallel and measure exact latencies!
    latencies: list[float] = []
    rerank_errors = 0

    def _rerank_one(item: tuple[dict[str, Any], str, list[dict[str, Any]]]) -> tuple[dict[str, float], dict[str, float], float, bool]:
        row, q, cands20 = item
        t_s = time.perf_counter()
        try:
            rr = _dashscope_gte_rerank(q, cands20, top_n=min(10, len(cands20)), model_name="gte-rerank-v2", timeout_seconds=15.0)
            elapsed = time.perf_counter() - t_s
            ordered = []
            for r in rr:
                idx = int(r.get("index", -1))
                if 0 <= idx < len(cands20):
                    ordered.append({**cands20[idx], "rerank_score": float(r.get("relevance_score") or 0.0)})
            if not ordered:
                ordered = cands20[:10]
            sc_pure = score_ranking(ordered[:10], row["expected_articles"])
            capped = apply_hierarchy_diversity_cap(ordered, query=q, max_per_ji=2, top_window=5)
            sc_capped = score_ranking(capped[:10], row["expected_articles"])
            return sc_pure, sc_capped, elapsed, False
        except Exception:
            elapsed = time.perf_counter() - t_s
            fallback = score_ranking(cands20[:10], row["expected_articles"])
            return fallback, fallback, elapsed, True

    sc_rerank_pure: list[dict[str, float]] = []
    sc_rerank_cap: list[dict[str, float]] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for sp, sc, lat, err in pool.map(_rerank_one, rerank_inputs):
            sc_rerank_pure.append(sp)
            sc_rerank_cap.append(sc)
            latencies.append(lat)
            if err:
                rerank_errors += 1

    lat_arr = np.asarray(latencies, dtype=np.float64)
    return {
        "group": name,
        "count": len(rows),
        "topic_shift_distribution": topic_shift_counts if is_multiturn else None,
        "rerank_model": "gte-rerank-v2",
        "rerank_errors": rerank_errors,
        "rerank_latency_sec": {
            "p50": round(float(np.percentile(lat_arr, 50)), 3),
            "p95": round(float(np.percentile(lat_arr, 95)), 3),
            "mean": round(float(np.mean(lat_arr)), 3),
        },
        "arm_1_no_rewrite": aggregate_metrics(sc_raw),
        "arm_2_old_anchor_rrf": {
            "metrics": aggregate_metrics(sc_old_anchor),
            "drift_vs_no_rewrite": _drift_vs_base(sc_raw, sc_old_anchor),
        },
        "arm_3_topic_shift_anchor_rrf": {
            "metrics": aggregate_metrics(sc_new_anchor),
            "drift_vs_no_rewrite": _drift_vs_base(sc_raw, sc_new_anchor),
        },
        "arm_4_gte_rerank_v2_pure": {
            "metrics": aggregate_metrics(sc_rerank_pure),
            "drift_vs_no_rewrite": _drift_vs_base(sc_raw, sc_rerank_pure),
        },
        "arm_5_gte_rerank_v2_plus_ji_cap": {
            "metrics": aggregate_metrics(sc_rerank_cap),
            "drift_vs_no_rewrite": _drift_vs_base(sc_raw, sc_rerank_cap),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    if not es.ping():
        raise RuntimeError("Elasticsearch not reachable on 127.0.0.1:9200")
    emb = Qwen37APIEmbedder()
    client, default_model, provider = llm_client()
    analysis_model = os.getenv("DASHSCOPE_ANALYSIS_MODEL", default_model) if provider == "dashscope" else default_model
    rrf_k = int(os.getenv("RRF_K", "60"))

    gdir = ROOT / "data" / "evaluation" / "golden_unbiased_100x100"
    single_100 = [json.loads(l) for l in (gdir / "golden_single_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    multi_100 = [json.loads(l) for l in (gdir / "golden_multiturn_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    old_cache: dict[str, dict[str, Any]] = {}
    old_p = gdir / "rewrite_cache_unbiased_200.jsonl"
    if old_p.exists():
        for l in old_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                obj = json.loads(l)
                if obj.get("id") and obj.get("analysis"):
                    old_cache[str(obj["id"])] = obj["analysis"]

    new_p = gdir / "rewrite_cache_topic_shift_200.jsonl"
    new_cache: dict[str, dict[str, Any]] = {}
    if new_p.exists():
        for l in new_p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                obj = json.loads(l)
                if obj.get("id") and obj.get("analysis"):
                    new_cache[str(obj["id"])] = obj["analysis"]

    print("Running Unbiased 100 Single + 100 Multi-Turn: Topic-Shift + gte-rerank-v2 Ablation...", flush=True)
    res_single = eval_suite(
        "UNBIASED_SINGLE_100", single_100, is_multiturn=False,
        es=es, emb=emb, client=client, analysis_model=analysis_model, rrf_k=rrf_k,
        old_rw_cache=old_cache, new_rw_cache=new_cache, new_rw_cache_path=new_p,
    )
    res_multi = eval_suite(
        "UNBIASED_MULTITURN_100", multi_100, is_multiturn=True,
        es=es, emb=emb, client=client, analysis_model=analysis_model, rrf_k=rrf_k,
        old_rw_cache=old_cache, new_rw_cache=new_cache, new_rw_cache_path=new_p,
    )

    report = {
        "benchmark": "unbiased_100x100_topic_shift_and_gte_rerank_v2",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "single_100": res_single,
        "multiturn_100": res_multi,
    }
    out_path = gdir / "rerank_and_topic_shift_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for label, grp in (("SINGLE_100", res_single), ("MULTITURN_100", res_multi)):
        print(f"\n=== {label} (gte-rerank-v2 P50={grp['rerank_latency_sec']['p50']}s, P95={grp['rerank_latency_sec']['p95']}s, errs={grp['rerank_errors']}) ===", flush=True)
        for title, obj in (
            ("1. No-Rewrite (Direct RRF)", {"metrics": grp["arm_1_no_rewrite"]}),
            ("2. Old Anchor(1.0)+Aux(0.4) RRF", grp["arm_2_old_anchor_rrf"]),
            ("3. TopicShift Anchor(1.0)+Aux(0.4) RRF", grp["arm_3_topic_shift_anchor_rrf"]),
            ("4. + gte-rerank-v2 (Pure Top-20->10)", grp["arm_4_gte_rerank_v2_pure"]),
            ("5. + gte-rerank-v2 + JI Cap(<=2)", grp["arm_5_gte_rerank_v2_plus_ji_cap"]),
        ):
            m = obj["metrics"]
            d = obj.get("drift_vs_no_rewrite") or {}
            d1 = d.get("hit1") or {}
            d5 = d.get("hit5") or {}
            dstr = f" | NegDrift@1={d1.get('negative_drift_rate',0)*100:.1f}%({d1.get('negative_drift_count',0)}) NegDrift@5={d5.get('negative_drift_rate',0)*100:.1f}%({d5.get('negative_drift_count',0)})" if d else ""
            print(
                f"{title:<40} Hit@1={m['hit1']*100:5.1f}% Hit@5={m['hit5']*100:5.1f}% "
                f"Rec@5={m['recall5']*100:5.1f}% MRR={m['mrr10']:.4f} NDCG={m['ndcg10']:.4f}{dstr}",
                flush=True,
            )
    print(f"\nSaved report to {out_path} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
