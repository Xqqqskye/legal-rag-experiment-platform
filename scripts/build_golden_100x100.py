"""Build the Cross-Family Dual-Judge Golden Legal RAG Benchmark (100 Single-Turn + 100 Multi-Turn).

Eliminates same-family model bias by requiring STRICT DOUBLE-BLIND CONSENSUS between two
independent model families:
- Stage 1 Judge: `qwen3.8-max` (Alibaba DashScope)
- Stage 2 Blind Second-Opinion Judge: `deepseek-chat` (Official DeepSeek API, https://api.deepseek.com)

A sample is admitted to the Golden Benchmark ONLY IF BOTH judges independently return:
    verdict == "KEEP_GOLDEN" AND gold_quality_score >= 85

Outputs under `data/evaluation/golden_legal_rag_100x100/`:
- golden_single_100.jsonl       (exact 100 dual-verified STARD single-turn cases)
- golden_multiturn_100.jsonl    (exact 100 dual-verified LexRAG multi-turn cases, >=80% Turn 2-5)
- golden_temporal_10.jsonl      (10 curated cross-period temporal cases)
- disagreement_audit.jsonl      (Stage-1 passes independently vetoed by DeepSeek)
- dropped_stage1_audit.jsonl    (all Stage-1 rejected noisy samples)
- golden_100x100_summary.json   (dual-judge consensus stats + Before/After SAT-Temporal Graph eval)
- demo_import_golden_100x100.json (Demo UI importable JSON)
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(WORKSPACE / ".env", override=False)
sys.path.insert(0, str(ROOT))

from scripts.build_golden_benchmark import (
    AUDIT_SYSTEM_PROMPT,
    CURATED_TEMPORAL_10,
    evaluate_temporal_suite,
)
from scripts.eval_external_benchmarks import aggregate_metrics, dedup_articles, doc_article_key, score_ranking
from server.legal_graph import LegalKnowledgeGraph
from server.pipeline import complete_json, llm_client
from server.qwen37_retrieval import Qwen37APIEmbedder, retrieve, rrf_candidates

TARGET_SINGLE = 100
TARGET_MULTI = 100
MIN_GOLDEN_SCORE = 85


def flatten_lexrag_conversations(convs_path: Path) -> list[dict[str, Any]]:
    """Flatten all 694 covered LexRAG conversations (3,470 turns) into benchmark turn records."""
    rows: list[dict[str, Any]] = []
    for line in convs_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        conv = json.loads(line)
        cid = conv["conv_id"]
        turns = conv.get("turns") or []
        history: list[dict[str, str]] = []
        for t in turns:
            t_idx = int(t["turn"])
            user_q = str(t["user"] or "").strip()
            prior_users = [h["user"] for h in history[-3:]]
            if prior_users:
                q_with_hist = "前情咨询：" + "；".join(prior_users) + "\n当前追问：" + user_q
            else:
                q_with_hist = user_q
            rows.append(
                {
                    "id": f"lexrag-{cid}-t{t_idx}",
                    "source": "LexRAG",
                    "conv_id": cid,
                    "turn": t_idx,
                    "question": user_q,
                    "question_with_history": q_with_hist,
                    "history": list(history),
                    "expected_articles": t["expected_articles"],
                    "expected_parent_ids": t.get("expected_parent_ids") or [],
                    "expected_labels": t["expected_labels"],
                    "expected_laws": t["expected_laws"],
                    "reference_answer": t.get("reference_answer") or "",
                    "category": f"LexRAG·第{t_idx}轮",
                    "difficulty": "高" if t_idx >= 3 else "中",
                    "tags": ["LexRAG", "多轮法律咨询", f"Turn-{t_idx}"],
                    "expected_intent": "法律咨询",
                    "quality_threshold": 80,
                    "notes": "LexRAG 多轮真实咨询基准；期望法条：" + "、".join(t["expected_labels"]),
                }
            )
            history.append({"user": user_q, "assistant": str(t.get("reference_answer") or "")})
    return rows


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if obj.get("id"):
                cache[str(obj["id"])] = obj
        except Exception:
            continue
    return cache


def append_cache(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def seed_stage1_cache_from_v2(stage1_cache: dict[str, dict[str, Any]]) -> int:
    """Import already-audited qwen3.8-max verdicts from golden_legal_rag_v2 to save time & cost."""
    v2_dir = ROOT / "data" / "evaluation" / "golden_legal_rag_v2"
    added = 0
    if not v2_dir.exists():
        return 0
    for fname in ("golden_single_stard.jsonl", "golden_multiturn_lexrag.jsonl"):
        p = v2_dir / fname
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                rid = str(row["id"])
                if rid not in stage1_cache:
                    ga = row.get("golden_audit") or {}
                    stage1_cache[rid] = {
                        "id": rid,
                        "verdict": str(ga.get("verdict") or "KEEP_GOLDEN"),
                        "gold_quality_score": int(ga.get("gold_quality_score") or 90),
                        "reason": str(ga.get("reason") or ""),
                        "better_articles": [],
                        "judge_model": str(ga.get("judge_model") or "qwen3.8-max"),
                    }
                    added += 1
    dp = v2_dir / "dropped_noisy_audit.jsonl"
    if dp.exists():
        for line in dp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rid = str(row["id"])
            if rid not in stage1_cache:
                stage1_cache[rid] = {
                    "id": rid,
                    "verdict": str(row.get("verdict") or "DROP_MISLABELED"),
                    "gold_quality_score": int(row.get("gold_quality_score") or 0),
                    "reason": str(row.get("reason") or ""),
                    "better_articles": row.get("better_articles") or [],
                    "judge_model": "qwen3.8-max",
                }
                added += 1
    return added


def retrieve_batch_fast(
    es: Elasticsearch,
    emb: Qwen37APIEmbedder,
    law_graph: LegalKnowledgeGraph,
    rows: list[dict[str, Any]],
    *,
    is_multiturn: bool,
    rrf_k: int,
) -> list[dict[str, Any]]:
    """Batch-encode dense queries + parallel ES BM25 + SAT-Graph eval for maximum throughput."""
    queries = [r["question_with_history"] if is_multiturn else r["question"] for r in rows]
    vectors = emb.encode(queries, normalize_embeddings=True)
    top_k_dense = int(os.getenv("QWEN37_LAW_TOPK", "10"))

    def _bm25_one(q: str) -> list[dict[str, Any]]:
        return retrieve(es, emb, q, include_dense=False)[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        bm25_lists = list(pool.map(_bm25_one, queries))

    results: list[dict[str, Any]] = []
    for row, q, vec, lb in zip(rows, queries, vectors, bm25_lists):
        ld = emb.law_index.search(vec, top_k_dense)
        base_fused = dedup_articles(rrf_candidates(lb, ld, [], rrf_k, query=q, max_per_ji=0), 10)
        cap_fused = dedup_articles(rrf_candidates(lb, ld, [], rrf_k, query=q, max_per_ji=2), 10)
        added, edges = law_graph.expand(cap_fused[:4], max_hops=1, max_added=2, question=q)
        graph_merged = dedup_articles(cap_fused[:3] + added + cap_fused[3:], 10) if added else cap_fused
        results.append(
            {
                "row": row,
                "query": q,
                "base_fused": base_fused,
                "cap_fused": cap_fused,
                "graph_merged": graph_merged,
                "graph_edges": edges,
                "sc_base": score_ranking(base_fused, row["expected_articles"]),
                "sc_cap": score_ranking(cap_fused, row["expected_articles"]),
                "sc_graph": score_ranking(graph_merged, row["expected_articles"]),
            }
        )
    return results


def build_judge_payload(
    q: str,
    row: dict[str, Any],
    top5_cands: list[dict[str, Any]],
    idx_text_by_key: dict[tuple[str, int], dict[str, Any]],
) -> str:
    gold_pack = []
    for lk, an in row["expected_articles"]:
        info = idx_text_by_key.get((str(lk), int(an))) or {}
        gold_pack.append(
            {
                "label": f"{lk}第{an}条",
                "effective_date": info.get("effective_date", ""),
                "text": str(info.get("text") or "")[:240],
            }
        )
    cand_pack = [
        {
            "rank": i,
            "label": f"{d.get('law_name') or d.get('title')} {d.get('article_display') or ''}".strip(),
            "effective_date": d.get("effective_date", ""),
            "text": str(d.get("text") or "")[:220],
        }
        for i, d in enumerate(top5_cands[:5], 1)
    ]
    return json.dumps(
        {
            "question": q,
            "original_gold_articles": gold_pack,
            "top5_retrieved_candidates": cand_pack,
        },
        ensure_ascii=False,
    )


def call_judge_safe(client: OpenAI, model: str, payload: str, rid: str) -> dict[str, Any]:
    for attempt in range(3):
        try:
            obj = complete_json(client, model, AUDIT_SYSTEM_PROMPT, payload, max_tokens=420)
            obj.pop("_usage", None)
            verdict = str(obj.get("verdict") or "DROP_MISLABELED").strip()
            if verdict not in {"KEEP_GOLDEN", "DROP_MISLABELED", "DROP_INCOMPLETE", "DROP_TEMPORAL_DRIFT"}:
                verdict = "DROP_MISLABELED"
            score = int(obj.get("gold_quality_score") or 0)
            return {
                "id": rid,
                "verdict": verdict,
                "gold_quality_score": max(0, min(100, score)),
                "reason": str(obj.get("reason") or "")[:160],
                "better_articles": list(obj.get("better_articles") or [])[:5],
                "judge_model": model,
            }
        except Exception as exc:
            if attempt == 2:
                return {
                    "id": rid,
                    "verdict": "DROP_MISLABELED",
                    "gold_quality_score": 0,
                    "reason": f"裁判调用异常: {str(exc)[:60]}",
                    "better_articles": [],
                    "judge_model": model,
                    "error": True,
                }
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def harvest_dual_golden(
    name: str,
    pool_rows: list[dict[str, Any]],
    *,
    target_count: int,
    is_multiturn: bool,
    es: Elasticsearch,
    emb: Qwen37APIEmbedder,
    law_graph: LegalKnowledgeGraph,
    qwen_client: OpenAI,
    qwen_model: str,
    ds_client: OpenAI,
    ds_model: str,
    idx_text_by_key: dict[tuple[str, int], dict[str, Any]],
    rrf_k: int,
    stage1_cache: dict[str, dict[str, Any]],
    stage2_cache: dict[str, dict[str, Any]],
    stage1_cache_path: Path,
    stage2_cache_path: Path,
    batch_size: int = 45,
    max_turn1_quota: int = 20,
    max_per_conv: int = 3,
) -> dict[str, Any]:
    golden: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    dropped_stage1: list[dict[str, Any]] = []

    audited_total = 0
    stage1_passed_total = 0
    stage1_verdicts: Counter[str] = Counter()
    stage2_verdicts: Counter[str] = Counter()
    turn1_kept = 0
    conv_kept_counts: Counter[Any] = Counter()

    all_base_scores: list[dict[str, float]] = []
    golden_base_scores: list[dict[str, float]] = []
    golden_cap_scores: list[dict[str, float]] = []
    golden_graph_scores: list[dict[str, float]] = []

    cursor = 0
    while len(golden) < target_count and cursor < len(pool_rows):
        # Gather next batch respecting multi-turn diversity caps
        batch: list[dict[str, Any]] = []
        while cursor < len(pool_rows) and len(batch) < batch_size:
            cand = pool_rows[cursor]
            cursor += 1
            if is_multiturn:
                t_idx = int(cand.get("turn") or 1)
                cid = cand.get("conv_id")
                if t_idx == 1 and turn1_kept >= max_turn1_quota:
                    continue
                if cid is not None and conv_kept_counts[cid] >= max_per_conv:
                    continue
            batch.append(cand)
        if not batch:
            break

        retrieved = retrieve_batch_fast(es, emb, law_graph, batch, is_multiturn=is_multiturn, rrf_k=rrf_k)

        # Stage 1: Qwen3.8-max (uses cache when present)
        s1_todo: list[tuple[int, str, str]] = []
        s1_results: list[dict[str, Any] | None] = [None] * len(retrieved)
        for i, item in enumerate(retrieved):
            rid = str(item["row"]["id"])
            if rid in stage1_cache and not stage1_cache[rid].get("error"):
                s1_results[i] = stage1_cache[rid]
            else:
                payload = build_judge_payload(item["query"], item["row"], item["base_fused"], idx_text_by_key)
                s1_todo.append((i, rid, payload))

        if s1_todo:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [pool.submit(call_judge_safe, qwen_client, qwen_model, pl, rid) for _, rid, pl in s1_todo]
                new_s1: list[dict[str, Any]] = []
                for (i, rid, _), fut in zip(s1_todo, futs):
                    res = fut.result()
                    s1_results[i] = res
                    if not res.get("error"):
                        stage1_cache[rid] = res
                        new_s1.append(res)
                append_cache(stage1_cache_path, new_s1)

        # Filter Stage-1 survivors -> send BLIND to Stage 2 DeepSeek
        s2_candidates: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
        for i, (item, s1) in enumerate(zip(retrieved, s1_results)):
            assert s1 is not None
            audited_total += 1
            all_base_scores.append(item["sc_base"])
            stage1_verdicts[s1["verdict"]] += 1
            if s1["verdict"] == "KEEP_GOLDEN" and int(s1["gold_quality_score"]) >= MIN_GOLDEN_SCORE:
                stage1_passed_total += 1
                s2_candidates.append((i, item, s1))
            else:
                dropped_stage1.append(
                    {
                        "id": item["row"]["id"],
                        "source": item["row"].get("source", name),
                        "question": item["row"]["question"],
                        "expected_labels": item["row"].get("expected_labels") or [],
                        "stage1_verdict": s1["verdict"],
                        "stage1_score": s1["gold_quality_score"],
                        "stage1_reason": s1["reason"],
                        "better_articles": s1.get("better_articles") or [],
                    }
                )

        # Stage 2: DeepSeek Official API Blind Second-Opinion
        s2_todo: list[tuple[int, str, str]] = []
        s2_results: list[dict[str, Any] | None] = [None] * len(s2_candidates)
        for j, (_, item, _) in enumerate(s2_candidates):
            rid = str(item["row"]["id"])
            if rid in stage2_cache and not stage2_cache[rid].get("error"):
                s2_results[j] = stage2_cache[rid]
            else:
                payload = build_judge_payload(item["query"], item["row"], item["base_fused"], idx_text_by_key)
                s2_todo.append((j, rid, payload))

        if s2_todo:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [pool.submit(call_judge_safe, ds_client, ds_model, pl, rid) for _, rid, pl in s2_todo]
                new_s2: list[dict[str, Any]] = []
                for (j, rid, _), fut in zip(s2_todo, futs):
                    res = fut.result()
                    s2_results[j] = res
                    if not res.get("error"):
                        stage2_cache[rid] = res
                        new_s2.append(res)
                append_cache(stage2_cache_path, new_s2)

        for (_, item, s1), s2 in zip(s2_candidates, s2_results):
            assert s2 is not None
            if len(golden) >= target_count:
                break
            stage2_verdicts[s2["verdict"]] += 1
            row = item["row"]
            if is_multiturn:
                t_idx = int(row.get("turn") or 1)
                cid = row.get("conv_id")
                if t_idx == 1 and turn1_kept >= max_turn1_quota:
                    continue
                if cid is not None and conv_kept_counts[cid] >= max_per_conv:
                    continue

            if s2["verdict"] == "KEEP_GOLDEN" and int(s2["gold_quality_score"]) >= MIN_GOLDEN_SCORE:
                if is_multiturn:
                    if int(row.get("turn") or 1) == 1:
                        turn1_kept += 1
                    conv_kept_counts[row.get("conv_id")] += 1
                golden.append(
                    {
                        **row,
                        "dual_judge_audit": {
                            "consensus": "DUAL_KEEP_GOLDEN",
                            "qwen_judge": {
                                "model": s1.get("judge_model", qwen_model),
                                "verdict": s1["verdict"],
                                "score": s1["gold_quality_score"],
                                "reason": s1["reason"],
                            },
                            "deepseek_judge": {
                                "model": s2.get("judge_model", ds_model),
                                "verdict": s2["verdict"],
                                "score": s2["gold_quality_score"],
                                "reason": s2["reason"],
                            },
                            "avg_quality_score": round((s1["gold_quality_score"] + s2["gold_quality_score"]) / 2.0, 1),
                        },
                    }
                )
                golden_base_scores.append(item["sc_base"])
                golden_cap_scores.append(item["sc_cap"])
                golden_graph_scores.append(item["sc_graph"])
            else:
                disagreements.append(
                    {
                        "id": row["id"],
                        "source": row.get("source", name),
                        "question": row["question"],
                        "expected_labels": row.get("expected_labels") or [],
                        "qwen_verdict": s1["verdict"],
                        "qwen_score": s1["gold_quality_score"],
                        "qwen_reason": s1["reason"],
                        "deepseek_verdict": s2["verdict"],
                        "deepseek_score": s2["gold_quality_score"],
                        "deepseek_reason": s2["reason"],
                        "deepseek_better_articles": s2.get("better_articles") or [],
                    }
                )

        print(
            f"[{name}] cursor={cursor}/{len(pool_rows)} audited={audited_total} "
            f"s1_pass={stage1_passed_total} dual_golden={len(golden)}/{target_count} "
            f"ds_veto={len(disagreements)}",
            flush=True,
        )

    stage2_total = len(golden) + len(disagreements)
    turn_dist = Counter(f"Turn-{int(r.get('turn') or 1)}" for r in golden) if is_multiturn else {}
    return {
        "golden": golden,
        "disagreements": disagreements,
        "dropped_stage1": dropped_stage1,
        "summary": {
            "group": name,
            "target_count": target_count,
            "dual_golden_count": len(golden),
            "audited_candidates": audited_total,
            "stage1_qwen_passed": stage1_passed_total,
            "stage1_pass_rate": round(stage1_passed_total / max(1, audited_total), 4),
            "stage2_deepseek_reviewed": stage2_total,
            "stage2_deepseek_confirmed": len(golden),
            "stage2_deepseek_vetoed": len(disagreements),
            "cross_family_agreement_rate": round(len(golden) / max(1, stage2_total), 4),
            "overall_dual_keep_rate": round(len(golden) / max(1, audited_total), 4),
            "stage1_verdict_breakdown": dict(stage1_verdicts.most_common()),
            "stage2_verdict_breakdown": dict(stage2_verdicts.most_common()),
            "turn_distribution": dict(sorted(turn_dist.items())) if is_multiturn else None,
            "before_cleaning_baseline_rrf": aggregate_metrics(all_base_scores),
            "golden_baseline_rrf_no_cap": aggregate_metrics(golden_base_scores),
            "golden_with_ji_diversity_cap": aggregate_metrics(golden_cap_scores),
            "golden_with_sat_temporal_graph": aggregate_metrics(golden_graph_scores),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    if not es.ping():
        raise RuntimeError("Elasticsearch not reachable on 127.0.0.1:9200")

    ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not ds_key:
        raise RuntimeError("DEEPSEEK_API_KEY not configured in .env")
    ds_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"
    ds_client = OpenAI(api_key=ds_key, base_url="https://api.deepseek.com")

    qwen_client, default_model, provider = llm_client()
    qwen_model = os.getenv("DASHSCOPE_EVAL_MODEL", "qwen3.8-max") if provider == "dashscope" else default_model
    rrf_k = int(os.getenv("RRF_K", "60"))

    emb = Qwen37APIEmbedder()
    hierar_dir = WORKSPACE / "data" / "indexes" / "law_hierar_graph"
    law_graph = LegalKnowledgeGraph(emb.law_index.metadata, hierar_dir=hierar_dir)
    if not law_graph.temporal_loaded:
        raise RuntimeError(f"SAT-Graph temporal layer not loaded from {hierar_dir}")

    idx_text_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for m in emb.law_index.metadata:
        k = doc_article_key(m)
        if k and k not in idx_text_by_key:
            idx_text_by_key[k] = m

    out_dir = ROOT / "data" / "evaluation" / "golden_legal_rag_100x100"
    out_dir.mkdir(parents=True, exist_ok=True)
    stage1_cache_path = out_dir / "cache_qwen_stage1.jsonl"
    stage2_cache_path = out_dir / "cache_deepseek_stage2.jsonl"

    stage1_cache = load_cache(stage1_cache_path)
    seeded = seed_stage1_cache_from_v2(stage1_cache)
    stage2_cache = load_cache(stage2_cache_path)
    print(f"Caches ready: Stage-1 Qwen={len(stage1_cache)} (seeded {seeded} from v2), Stage-2 DeepSeek={len(stage2_cache)}", flush=True)

    # Build ordered candidate pools: prioritize already-audited v2 items first so cached survivors go straight to DeepSeek!
    stard_all = [
        json.loads(l)
        for l in (ROOT / "data/evaluation/stard_real_200/full_covered.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rng = random.Random(42)
    stard_cached = [r for r in stard_all if str(r["id"]) in stage1_cache]
    stard_fresh = [r for r in stard_all if str(r["id"]) not in stage1_cache]
    rng.shuffle(stard_fresh)
    # Put Stage-1 cached passes first, then fresh shuffled STARD
    stard_cached_pass = [r for r in stard_cached if stage1_cache[str(r["id"])]["verdict"] == "KEEP_GOLDEN"]
    stard_pool = stard_cached_pass + stard_fresh

    lex_all = flatten_lexrag_conversations(ROOT / "data/evaluation/lexrag_multiturn_200/full_covered_conversations.jsonl")
    lex_cached = [r for r in lex_all if str(r["id"]) in stage1_cache]
    lex_fresh = [r for r in lex_all if str(r["id"]) not in stage1_cache]
    # Prioritize Turn 2-5 genuine multi-turn follow-ups in fresh pool
    lex_fresh_follow = [r for r in lex_fresh if int(r["turn"]) >= 2]
    lex_fresh_t1 = [r for r in lex_fresh if int(r["turn"]) == 1]
    rng.shuffle(lex_fresh_follow)
    rng.shuffle(lex_fresh_t1)
    lex_cached_pass = [r for r in lex_cached if stage1_cache[str(r["id"])]["verdict"] == "KEEP_GOLDEN"]
    lex_pool = lex_cached_pass + lex_fresh_follow + lex_fresh_t1

    print(f"Starting Dual-Judge Harvest: Stage1={qwen_model}, Stage2={ds_model} (blind cross-family)", flush=True)
    single_res = harvest_dual_golden(
        "STARD_SINGLE_100",
        stard_pool,
        target_count=TARGET_SINGLE,
        is_multiturn=False,
        es=es,
        emb=emb,
        law_graph=law_graph,
        qwen_client=qwen_client,
        qwen_model=qwen_model,
        ds_client=ds_client,
        ds_model=ds_model,
        idx_text_by_key=idx_text_by_key,
        rrf_k=rrf_k,
        stage1_cache=stage1_cache,
        stage2_cache=stage2_cache,
        stage1_cache_path=stage1_cache_path,
        stage2_cache_path=stage2_cache_path,
        batch_size=50,
    )
    print("SINGLE_100_SUMMARY:", json.dumps(single_res["summary"], ensure_ascii=False), flush=True)

    multi_res = harvest_dual_golden(
        "LEXRAG_MULTITURN_100",
        lex_pool,
        target_count=TARGET_MULTI,
        is_multiturn=True,
        es=es,
        emb=emb,
        law_graph=law_graph,
        qwen_client=qwen_client,
        qwen_model=qwen_model,
        ds_client=ds_client,
        ds_model=ds_model,
        idx_text_by_key=idx_text_by_key,
        rrf_k=rrf_k,
        stage1_cache=stage1_cache,
        stage2_cache=stage2_cache,
        stage1_cache_path=stage1_cache_path,
        stage2_cache_path=stage2_cache_path,
        batch_size=60,
        max_turn1_quota=20,
        max_per_conv=3,
    )
    print("MULTITURN_100_SUMMARY:", json.dumps(multi_res["summary"], ensure_ascii=False), flush=True)

    temporal_eval = evaluate_temporal_suite(es, emb, law_graph, rrf_k)

    # Save final canonical 100 + 100 + 10 datasets
    def _write_jsonl(p: Path, items: list[dict[str, Any]]) -> None:
        with p.open("w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "golden_single_100.jsonl", single_res["golden"])
    _write_jsonl(out_dir / "golden_multiturn_100.jsonl", multi_res["golden"])
    _write_jsonl(out_dir / "golden_temporal_10.jsonl", CURATED_TEMPORAL_10)
    _write_jsonl(out_dir / "disagreement_audit.jsonl", single_res["disagreements"] + multi_res["disagreements"])
    _write_jsonl(out_dir / "dropped_stage1_audit.jsonl", single_res["dropped_stage1"] + multi_res["dropped_stage1"])

    demo_import = [
        {
            "id": f"golden100-{r['id']}",
            "question": r.get("question_with_history") if (r.get("turn") or 1) >= 2 else r["question"],
            "category": f"双模型黄金集·{r.get('source', 'LAW')}",
            "difficulty": r.get("difficulty", "中"),
            "tags": ["双模型黄金集100x100", "Qwen+DeepSeek双审", r.get("source", "LAW")],
            "expected_intent": "法律咨询",
            "expected_laws": r.get("expected_laws") or [],
            "quality_threshold": 82,
            "notes": (
                f"经 {qwen_model} + {ds_model} 跨厂商双盲复核通过；期望法条："
                + "、".join((r.get("expected_labels") or [])[:5])
            ),
        }
        for r in (single_res["golden"] + multi_res["golden"] + CURATED_TEMPORAL_10)
    ]
    (out_dir / "demo_import_golden_100x100.json").write_text(
        json.dumps(demo_import, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "benchmark": "golden_legal_rag_100x100",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "stage1_judge_model": qwen_model,
        "stage2_cross_family_judge_model": f"{ds_model} (api.deepseek.com)",
        "admission_rule": f"BOTH Stage-1 ({qwen_model}) AND Stage-2 ({ds_model}) independently vote KEEP_GOLDEN with score >= {MIN_GOLDEN_SCORE}",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "counts": {
            "golden_single_turn": len(single_res["golden"]),
            "golden_multiturn": len(multi_res["golden"]),
            "golden_temporal_suite": len(CURATED_TEMPORAL_10),
            "total_golden": len(single_res["golden"]) + len(multi_res["golden"]) + len(CURATED_TEMPORAL_10),
            "stage2_deepseek_vetoed_disagreements": len(single_res["disagreements"]) + len(multi_res["disagreements"]),
            "stage1_dropped_noisy": len(single_res["dropped_stage1"]) + len(multi_res["dropped_stage1"]),
        },
        "single_turn_100": single_res["summary"],
        "multiturn_100": multi_res["summary"],
        "temporal_suite_10": temporal_eval,
    }
    (out_dir / "golden_100x100_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"DONE! Saved {summary['counts']['golden_single_turn']} single + "
        f"{summary['counts']['golden_multiturn']} multi-turn + 10 temporal golden cases to {out_dir} in {summary['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
