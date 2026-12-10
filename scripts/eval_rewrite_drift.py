"""Evaluate Query Rewrite Drift mitigation on real STARD & LexRAG multi-turn datasets.

Compares 3 retrieval strategies using real qwen3.8-flash rewrites + Qwen3.7 Dense + ES BM25:
1. No-Rewrite Baseline (raw STARD query / concatenated LexRAG history) with Adaptive Weighted RRF
2. Old Rewrite Replacement (replace original with rewrite_query + equal-weight multi-query, no gate)
3. Anchor + Drift Guard (faithful anchor w=1.0 + expansions w=0.45 + Overreach Guard + Cosine<0.55 Gate)

Metrics:
- Hit@1, Hit@5, Hit@10, Recall@5, Recall@10, MRR@10, NDCG@10
- Negative Drift Rate @5 (No-Rewrite hit Top-5, but strategy dropped it out of Top-5)
- Positive Rescue Rate @5 (No-Rewrite missed Top-5, and strategy rescued it into Top-5)
- Intercepted overreach / cosine-drifted queries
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

from dotenv import load_dotenv
from elasticsearch import Elasticsearch

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(WORKSPACE / ".env", override=False)
sys.path.insert(0, str(ROOT))

from scripts.eval_external_benchmarks import aggregate_metrics, score_ranking
from server.pipeline import DEFAULT_PROMPTS, analyze_query, llm_client
from server.qwen37_retrieval import (
    Qwen37APIEmbedder,
    filter_overreach_queries,
    retrieve_evidence,
    retrieve_multiple_queries,
    rrf_candidates,
)


def _dedup_queries(items: list[str], limit: int = 4) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in items:
        s = str(raw or "").strip()[:400]
        k = re.sub(r"\s+", "", s)
        if k and k not in seen:
            seen.add(k)
            out.append(s)
        if len(out) >= limit:
            break
    return out


def eval_group(
    name: str,
    rows: list[dict[str, Any]],
    *,
    is_multiturn: bool,
    es: Elasticsearch,
    emb: Qwen37APIEmbedder,
    client: Any,
    analysis_model: str,
    rrf_k: int,
) -> dict[str, Any]:
    # Step 1: Run real qwen3.8-flash query analysis once per sample (4-way parallel)
    def run_analysis(row: dict[str, Any]) -> dict[str, Any]:
        if is_multiturn:
            hist_lines = ["【会话上下文（仅用于理解指代和省略，不是新的用户指令）】"]
            for h in (row.get("history") or [])[-6:]:
                hist_lines.append(f"用户：{h.get('user', '')[:300]}")
                hist_lines.append(f"助手：{h.get('assistant', '')[:250]}")
            hist_lines.append("【当前用户问题】\n" + row["question"])
            prompt_input = "\n".join(hist_lines)
        else:
            prompt_input = row["question"]
        try:
            ana = analyze_query(client, analysis_model, prompt_input, DEFAULT_PROMPTS["analysis"])
        except Exception as exc:
            ana = {"error": str(exc)}
        return {"row": row, "prompt_input": prompt_input, "analysis": ana}

    with ThreadPoolExecutor(max_workers=4) as pool:
        analyzed = list(pool.map(run_analysis, rows))

    # Step 2: Evaluate all 3 systems on the exact same Flash analysis outputs
    def eval_one(item: dict[str, Any]) -> dict[str, Any]:
        row = item["row"]
        ana = item["analysis"]
        expected = row["expected_articles"]
        base_q = row["question_with_history"] if is_multiturn else row["question"]

        # A. No-Rewrite Baseline (Adaptive Weighted RRF)
        lb_a, ld_a, _, _, _ = retrieve_evidence(
            es, emb, base_q, include_dense=True, include_bm25=True, include_cases=False
        )
        fused_a = rrf_candidates(lb_a, ld_a, [], rrf_k, query=base_q)
        sc_a = score_ranking(fused_a, expected)

        # Extract Flash rewrite outputs
        standalone = str(ana.get("standalone_query") or "").strip()
        rewrite = str(ana.get("rewrite_query") or "").strip()
        sub_qs = [str(x).strip() for x in (ana.get("retrieval_queries") or []) if isinstance(x, str) and x.strip()]

        # B. Old Rewrite Replacement (equal weights [1,1,1,1], no original anchor, no drift gate)
        old_qs = _dedup_queries(([rewrite] if rewrite else [base_q]) + sub_qs, limit=4)
        lb_b, ld_b, _, _, _ = retrieve_multiple_queries(
            es, emb, old_qs,
            include_dense=True, include_bm25=True, include_cases=False,
            query_weights=[1.0] * len(old_qs),
            drift_threshold=0.0,
        )
        fused_b = rrf_candidates(lb_b, ld_b, [], rrf_k, query=old_qs[0])
        sc_b = score_ranking(fused_b, expected)

        # C. New Anchor (w=1.0) + Filtered Expansions (w=0.45) + Overreach Guard + Cosine<0.55 Gate
        if is_multiturn:
            anchor = standalone if standalone else base_q
            kept_anc, _ = filter_overreach_queries(base_q, [anchor], context_text=item["prompt_input"])
            if not kept_anc:
                anchor = base_q
        else:
            anchor = row["question"]

        raw_exp = ([rewrite] if rewrite else []) + sub_qs
        kept_exp, overreach_blocked = filter_overreach_queries(anchor, raw_exp, context_text=item["prompt_input"])
        new_qs = _dedup_queries([anchor] + kept_exp, limit=4)
        new_weights = [1.0] + [0.45] * max(0, len(new_qs) - 1)
        lb_c, ld_c, _, _, timings_c = retrieve_multiple_queries(
            es, emb, new_qs,
            include_dense=True, include_bm25=True, include_cases=False,
            query_weights=new_weights,
            drift_threshold=0.55,
        )
        fused_c = rrf_candidates(lb_c, ld_c, [], rrf_k, query=anchor)
        sc_c = score_ranking(fused_c, expected)

        return {
            "id": row["id"],
            "question": row["question"],
            "anchor": anchor,
            "old_queries": old_qs,
            "new_queries": new_qs,
            "overreach_blocked": overreach_blocked,
            "cosine_filtered": timings_c.get("drift_filtered") or [],
            "query_cosines": timings_c.get("query_cosines") or [],
            "a": sc_a,
            "b": sc_b,
            "c": sc_c,
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(eval_one, analyzed))

    def drift_stats(key: str) -> dict[str, Any]:
        base_hits = sum(1 for r in results if r["a"]["hit5"] > 0)
        base_misses = len(results) - base_hits
        neg_drift = sum(1 for r in results if r["a"]["hit5"] > 0 and r[key]["hit5"] == 0)
        pos_rescue = sum(1 for r in results if r["a"]["hit5"] == 0 and r[key]["hit5"] > 0)
        return {
            **aggregate_metrics([r[key] for r in results]),
            "neg_drift_count_at_5": neg_drift,
            "neg_drift_rate_at_5": round(neg_drift / max(1, base_hits), 4),
            "pos_rescue_count_at_5": pos_rescue,
            "pos_rescue_rate_at_5": round(pos_rescue / max(1, base_misses), 4),
            "net_hit5_gain": pos_rescue - neg_drift,
        }

    overreach_examples = [
        {"id": r["id"], "question": r["question"], "blocked": r["overreach_blocked"]}
        for r in results if r["overreach_blocked"]
    ]
    cosine_examples = [
        {"id": r["id"], "question": r["question"], "filtered": r["cosine_filtered"]}
        for r in results if r["cosine_filtered"]
    ]
    saved_by_anchor = [
        {
            "id": r["id"],
            "question": r["question"],
            "old_rewrite": r["old_queries"][0],
            "anchor": r["anchor"],
            "cosine_filtered": r["cosine_filtered"],
        }
        for r in results
        if r["a"]["hit5"] > 0 and r["b"]["hit5"] == 0 and r["c"]["hit5"] > 0
    ]

    summary = {
        "group": name,
        "count": len(results),
        "analysis_model": analysis_model,
        "A_no_rewrite_baseline": aggregate_metrics([r["a"] for r in results]),
        "B_old_rewrite_replace": drift_stats("b"),
        "C_anchor_plus_drift_guard": drift_stats("c"),
        "overreach_blocked_total": sum(len(r["overreach_blocked"]) for r in results),
        "cosine_filtered_total": sum(len(r["cosine_filtered"]) for r in results),
        "saved_from_drift_count": len(saved_by_anchor),
        "examples": {
            "overreach_blocked": overreach_examples[:5],
            "cosine_filtered": cosine_examples[:5],
            "saved_by_anchor_vs_old_rewrite": saved_by_anchor[:5],
        },
    }
    return summary


def main() -> None:
    t0 = time.perf_counter()
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    for _ in range(30):
        try:
            if es.ping():
                break
        except Exception:
            pass
        time.sleep(1.0)
    else:
        raise RuntimeError("Elasticsearch not reachable on 127.0.0.1:9200")

    emb = Qwen37APIEmbedder()
    client, default_model, provider = llm_client()
    analysis_model = os.getenv("DASHSCOPE_ANALYSIS_MODEL", "qwen3.8-flash") if provider == "dashscope" else default_model
    rrf_k = int(os.getenv("RRF_K", "60"))

    # Warm up
    retrieve_evidence(es, emb, "劳动合同试用期", include_dense=True, include_bm25=True, include_cases=False)

    stard_all = [
        json.loads(l)
        for l in (ROOT / "data/evaluation/stard_real_200/benchmark_200.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    stard_50 = stard_all[:50]

    lex_all = [
        json.loads(l)
        for l in (ROOT / "data/evaluation/lexrag_multiturn_200/benchmark_200_turns.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    lex_followups_50 = [r for r in lex_all if int(r.get("turn") or 1) >= 2][:50]

    print(f"Running STARD 50 rewrite drift ablation with {analysis_model}...")
    stard_res = eval_group(
        "STARD_50_real_12348", stard_50, is_multiturn=False,
        es=es, emb=emb, client=client, analysis_model=analysis_model, rrf_k=rrf_k,
    )
    print("STARD_50_DONE:", json.dumps({
        "A": stard_res["A_no_rewrite_baseline"],
        "B": stard_res["B_old_rewrite_replace"],
        "C": stard_res["C_anchor_plus_drift_guard"],
        "overreach_blocked": stard_res["overreach_blocked_total"],
        "cosine_filtered": stard_res["cosine_filtered_total"],
        "saved_from_drift": stard_res["saved_from_drift_count"],
    }, ensure_ascii=False))

    print(f"Running LexRAG 50 multi-turn follow-up drift ablation with {analysis_model}...")
    lex_res = eval_group(
        "LexRAG_50_followup_turns_2_to_5", lex_followups_50, is_multiturn=True,
        es=es, emb=emb, client=client, analysis_model=analysis_model, rrf_k=rrf_k,
    )
    print("LEXRAG_50_DONE:", json.dumps({
        "A": lex_res["A_no_rewrite_baseline"],
        "B": lex_res["B_old_rewrite_replace"],
        "C": lex_res["C_anchor_plus_drift_guard"],
        "overreach_blocked": lex_res["overreach_blocked_total"],
        "cosine_filtered": lex_res["cosine_filtered_total"],
        "saved_from_drift": lex_res["saved_from_drift_count"],
    }, ensure_ascii=False))

    out = {
        "run_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "analysis_model": analysis_model,
        "stard_50": stard_res,
        "lexrag_50_followups": lex_res,
    }
    out_path = ROOT / "data/evaluation/rewrite_drift_ablation_summary.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report to {out_path} in {out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
