"""Node-by-Node (分节点) Pipeline Diagnostic Benchmark for `qwen3.5-35b-a3b`.

Evaluates ALL 6 pipeline nodes independently on 30 real unbiased test cases
(10 Cross-Period Temporal/2025 New-Law + 10 Unbiased Single-Turn STARD + 10 Unbiased Multi-Turn LexRAG),
using `qwen3.5-35b-a3b` for ALL LLM nodes (Query Analysis, DeepVerifier, Grounded Answer)
and an independent cross-family Blind Judge (`deepseek-chat`, `trust_env=False`).

Measures exact per-node accuracy, latency (P50/P95), and deterministic root-cause error attribution:
  Node 1: Query Understanding & Rewrite (`qwen3.5-35b-a3b`) — JSON valid, drift/rescue vs raw anchor
  Node 2: Hybrid Retrieval (ES BM25 + Qwen3.7 FAISS + Adaptive RRF) — Hit@1/5, Recall@5, MRR@10
  Node 3: Rerank (`gte-rerank-v2` Top-15 -> Top-5) — Hit@1/5 delta, single vs multi-turn impact
  Node 4: SAT-Graph Temporal & Citation Expansion — fact_date acc, cross-period alert, Hit@5 delta
  Node 5: LawThinker DeepVerifier + Hop-2 Re-Explore (`qwen3.5-35b-a3b`) — Gold preservation, false-reject rate, Hop-2 rescue, noise cut
  Node 6: Grounded Answer Generation (`qwen3.5-35b-a3b`) — Blind DeepSeek score, DetGoldCite, JudgeCite, Halluc%, TemporalAcc%
"""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(WORKSPACE / ".env", override=False)
sys.path.insert(0, str(ROOT))

from server.legal_graph import LegalKnowledgeGraph, normalize_law_key, parse_article_number  # noqa: E402
from server.law_thinker_harness import CrimeLawGuard, ExactStatuteIndex, LawThinkerHarness  # noqa: E402
from server.pipeline import DEFAULT_PROMPTS, analyze_query, complete_json, generate_answer, llm_client  # noqa: E402
from server.query_router import route_legal_query  # noqa: E402
from server.qwen37_retrieval import (  # noqa: E402
    Qwen37APIEmbedder,
    filter_overreach_queries,
    retrieve_multiple_queries,
    rrf_candidates,
)
from server.reranker import rerank_with_backend  # noqa: E402

_CITE_RE = re.compile(
    r"《?([^《》〈〉\n\s，。；、：:（）()]{1,36}?(?:法典|法|条例|规定|解释(?:（[一二三四五]）)?))》?\s*第([零〇一二两三四五六七八九十百千0-9]+)条"
)

BLIND_JUDGE_PROMPT = """你是中国法律独立盲审专家（不偏向任何模型）。只输出 JSON，不要输出 Markdown。
给你用户问题、参考标准核心法条、以及系统生成的最终法律回答，请严格打分：
- judge_citation_correct: 布尔值（是否准确引用核心法条或等价现行/跨期适用法条，条号与实质内容一致）
- has_hallucination: 布尔值（是否编造不存在条号、错引条文、把废止旧法当现行法或与法条原文矛盾）
- temporal_accuracy_ok: 布尔值（如涉及2019/2020跨期或2025新法，时间效力判断是否准确；不涉及时效冲突则为 true）
- overall_score: 0~100 整数（结论正确性、法条适用、实务可操作性综合打分）
- brief_reason: 一句话盲审评语（<=60字）
"""


def norm_law(s: str) -> str:
    return normalize_law_key(str(s or "").replace("〈", "《").replace("〉", "》"))


def doc_key(d: dict[str, Any]) -> tuple[str, int] | None:
    lk = norm_law(d.get("law_name") or d.get("title") or "")
    an = parse_article_number(d.get("article_number") or d.get("article_display") or d.get("title"))
    return (lk, an) if (lk and an) else None


def extract_cited(text: str) -> list[tuple[str, int]]:
    t = str(text or "").replace("〈", "《").replace("〉", "》")
    out: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for m in _CITE_RE.finditer(t):
        lk = norm_law(m.group(1))
        an = parse_article_number(m.group(2))
        if lk and an and (lk, an) not in seen:
            seen.add((lk, an))
            out.append((lk, an))
    return out


def eval_rank_list(docs: list[dict[str, Any]], gold_set: set[tuple[str, int]]) -> dict[str, float]:
    keys: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for d in docs:
        k = doc_key(d)
        if k and k not in seen:
            seen.add(k)
            keys.append(k)
    hit1 = 1.0 if (keys[:1] and keys[0] in gold_set) else 0.0
    hit5 = 1.0 if any(k in gold_set for k in keys[:5]) else 0.0
    rec5 = sum(1 for k in keys[:5] if k in gold_set) / max(1, len(gold_set))
    mrr10 = 0.0
    for idx, k in enumerate(keys[:10], 1):
        if k in gold_set:
            mrr10 = 1.0 / idx
            break
    return {"hit1": hit1, "hit5": hit5, "recall5": round(rec5, 4), "mrr10": round(mrr10, 4)}


def pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return round(s[idx], 3)


def load_30_cases() -> list[dict[str, Any]]:
    """Load the exact 30 unbiased cases (10 temporal + 10 single-turn STARD + 10 multi-turn LexRAG)."""
    gdir = ROOT / "data" / "evaluation" / "golden_unbiased_100x100"
    cases: list[dict[str, Any]] = []

    # 1. 10 Cross-Period Temporal & 2025 New-Law cases
    temp_rows = [json.loads(l) for l in (gdir / "golden_temporal_10.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in temp_rows[:10]:
        gold = [(norm_law(a[0]), int(a[1])) for a in (r.get("expected_articles") or []) if len(a) >= 2]
        cases.append({
            "id": str(r.get("id") or f"temp_{len(cases)}"),
            "slice": "temporal_10",
            "question": str(r.get("question") or ""),
            "gold": gold,
            "gold_labels": r.get("expected_labels") or [f"《{g[0]}》第{g[1]}条" for g in gold],
            "expect_cross_period": bool(r.get("expect_cross_period", True)),
            "expected_fact_date": r.get("expected_fact_date") or "",
        })

    # 2. 10 Stratified Unbiased Single-Turn STARD cases
    st_rows = [json.loads(l) for l in (gdir / "golden_single_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for i in range(0, 100, 10):
        r = st_rows[i]
        gold = [(norm_law(a[0]), int(a[1])) for a in (r.get("expected_articles") or []) if len(a) >= 2]
        cases.append({
            "id": str(r.get("id") or f"st_{i}"),
            "slice": "single_10",
            "question": str(r.get("question") or ""),
            "gold": gold,
            "gold_labels": [f"《{g[0]}》第{g[1]}条" for g in gold],
            "expect_cross_period": False,
            "expected_fact_date": "",
        })

    # 3. 10 Stratified Unbiased Multi-Turn LexRAG cases
    mt_rows = [json.loads(l) for l in (gdir / "golden_multiturn_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    for i in range(0, 100, 10):
        r = mt_rows[i]
        gold = [(norm_law(a[0]), int(a[1])) for a in (r.get("expected_articles") or []) if len(a) >= 2]
        cases.append({
            "id": str(r.get("id") or f"mt_{i}"),
            "slice": "multi_10",
            "question": str(r.get("question_with_history") or r.get("question") or ""),
            "gold": gold,
            "gold_labels": [f"《{g[0]}》第{g[1]}条" for g in gold],
            "expect_cross_period": False,
            "expected_fact_date": "",
        })
    return cases


def main() -> None:
    model_name = "qwen3.5-35b-a3b"
    out_dir = ROOT / "data" / "evaluation" / "node_eval_qwen35_35b_a3b"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "node_by_node_report.json"

    print(f"[Init] Starting 6-Node Diagnostic Benchmark with model={model_name}...", flush=True)
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=25)
    assert es.ping(), "Elasticsearch not reachable on http://127.0.0.1:9200!"
    emb = Qwen37APIEmbedder()
    law_graph = LegalKnowledgeGraph(emb.law_index.metadata, hierar_dir=WORKSPACE / "data" / "indexes" / "law_hierar_graph")
    exact_idx = ExactStatuteIndex(emb.law_index.metadata)
    crime_guard = CrimeLawGuard(exact_idx)
    rrf_k = int(os.getenv("RRF_K", "60"))
    qwen_client, _, _ = llm_client()
    ds_client = OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        base_url="https://api.deepseek.com",
        http_client=httpx.Client(trust_env=False, timeout=60.0),
    )
    ds_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"

    cases = load_30_cases()
    print(f"[Init] Loaded {len(cases)} unbiased cases (10 temporal + 10 single + 10 multi). Blind Judge={ds_model}", flush=True)

    def eval_one(case: dict[str, Any]) -> dict[str, Any]:
        q = case["question"]
        gold_set = set(case["gold"])
        rec: dict[str, Any] = {
            "id": case["id"],
            "slice": case["slice"],
            "question_preview": q[:120],
            "gold_labels": case["gold_labels"],
            "nodes": {},
        }

        # ============ NODE 1: Query Understanding & Rewrite (qwen3.5-35b-a3b) ============
        t1 = time.perf_counter()
        n1_ok = True
        try:
            ana = analyze_query(qwen_client, model_name, q, DEFAULT_PROMPTS["analysis"])
            ana.pop("_usage", None)
        except Exception as exc:
            n1_ok = False
            ana = {"intent": "legal_consultation", "standalone_query": q, "rewrite_query": q, "retrieval_queries": [], "error": str(exc)[:80]}
        t_n1 = round(time.perf_counter() - t1, 3)

        intent_ok = str(ana.get("intent") or "").lower() in {"legal_consultation", "法律咨询", "法律类", ""}
        standalone = str(ana.get("standalone_query") or "").strip()
        rewrite = str(ana.get("rewrite_query") or "").strip()
        anchor = standalone if (standalone and case["slice"] == "multi_10") else q
        raw_exp = ([rewrite] if rewrite else []) + [
            str(x).strip() for x in (ana.get("retrieval_queries") or []) if isinstance(x, str) and x.strip()
        ]
        kept_exp, blocked_exp = filter_overreach_queries(anchor, raw_exp, context_text=q)
        queries = [anchor] + [x for x in kept_exp if x != anchor][:3]
        weights = [1.0] + [0.40] * (len(queries) - 1)
        route = route_legal_query(q, ana, auto_route=True, requested_include_cases=False, requested_multi_query=True, requested_law_graph_hops=1)

        # Measure raw anchor-only retrieval baseline to quantify Node 1 Rewrite Drift vs Rescue!
        lb_raw, ld_raw, _, _, _ = retrieve_multiple_queries(es, emb, [anchor], include_dense=True, include_bm25=True, include_cases=False)
        raw_rrf = rrf_candidates(lb_raw, ld_raw, [], rrf_k, query=anchor, max_per_ji=2)
        m_raw = eval_rank_list(raw_rrf, gold_set)

        # ============ NODE 2: Hybrid Multi-Query Retrieval + Adaptive RRF ============
        t2 = time.perf_counter()
        lb, ld, _, _, ret_timings = retrieve_multiple_queries(
            es, emb, queries, include_dense=True, include_bm25=True, include_cases=False, query_weights=weights
        )
        rrf_docs = rrf_candidates(lb, ld, [], rrf_k, query=queries[1] if len(queries) > 1 else anchor, max_per_ji=2)[:15]
        t_n2 = round(time.perf_counter() - t2, 3)
        m_rrf = eval_rank_list(rrf_docs, gold_set)
        m_bm25 = eval_rank_list([h.get("_source", h) for h in lb], gold_set)
        m_dense = eval_rank_list([h.get("_source", h) for h in ld], gold_set)

        rec["nodes"]["n1_query_understanding"] = {
            "latency_sec": t_n1,
            "json_valid": n1_ok,
            "intent_ok": intent_ok,
            "route_profile": route["profile"],
            "query_count": len(queries),
            "overreach_blocked": len(blocked_exp),
            "raw_hit1": m_raw["hit1"],
            "raw_hit5": m_raw["hit5"],
            "after_rewrite_hit1": m_rrf["hit1"],
            "after_rewrite_hit5": m_rrf["hit5"],
            "neg_drift_hit1": bool(m_raw["hit1"] > 0 and m_rrf["hit1"] == 0),
            "pos_rescue_hit1": bool(m_raw["hit1"] == 0 and m_rrf["hit1"] > 0),
            "neg_drift_hit5": bool(m_raw["hit5"] > 0 and m_rrf["hit5"] == 0),
            "pos_rescue_hit5": bool(m_raw["hit5"] == 0 and m_rrf["hit5"] > 0),
        }
        rec["nodes"]["n2_hybrid_retrieval"] = {
            "latency_sec": t_n2,
            "bm25_hit5": m_bm25["hit5"],
            "dense_hit5": m_dense["hit5"],
            **m_rrf,
        }

        # ============ NODE 3: Rerank (`gte-rerank-v2` Top-15 -> Top-5) ============
        t3 = time.perf_counter()
        rerank_q = anchor if case["slice"] == "multi_10" else (queries[1] if len(queries) > 1 else anchor)
        try:
            rr_docs, rr_meta = rerank_with_backend("dashscope_rerank", rerank_q, ana, rrf_docs[:15], 5)
            rr_ok = not bool(rr_meta.get("degraded"))
        except Exception:
            rr_docs = rrf_docs[:5]
            rr_ok = False
        t_n3 = round(time.perf_counter() - t3, 3)
        m_rr = eval_rank_list(rr_docs, gold_set)
        rec["nodes"]["n3_rerank"] = {
            "latency_sec": t_n3,
            "ok": rr_ok,
            **m_rr,
            "rescued_hit1": bool(m_rrf["hit1"] == 0 and m_rr["hit1"] > 0),
            "dropped_hit1": bool(m_rrf["hit1"] > 0 and m_rr["hit1"] == 0),
            "dropped_hit5": bool(m_rrf["hit5"] > 0 and m_rr["hit5"] == 0),
        }

        # Production strategy: use rerank on single/temporal, direct RRF on multi-turn (empirically calibrated)
        pre_graph_docs = rrf_docs[:5] if case["slice"] == "multi_10" else rr_docs[:5]
        m_pre_graph = eval_rank_list(pre_graph_docs, gold_set)

        # ============ NODE 4: SAT-Graph Temporal & Structural Expansion ============
        t4 = time.perf_counter()
        t_check = law_graph.check_temporal_applicability(pre_graph_docs, question=q)
        added_g, edges_g = law_graph.expand(pre_graph_docs, max_hops=1, max_added=3, question=q, fact_date=t_check.get("fact_date"))
        post_graph_docs = pre_graph_docs + added_g
        t_n4 = round(time.perf_counter() - t4, 3)
        m_post_graph = eval_rank_list(post_graph_docs, gold_set)
        rec["nodes"]["n4_sat_graph"] = {
            "latency_sec": t_n4,
            "fact_date": t_check.get("fact_date"),
            "has_cross_period_risk": bool(t_check.get("has_cross_period_risk")),
            "alerts_count": len(t_check.get("alerts") or []),
            "expanded_count": len(added_g),
            "pre_hit5": m_pre_graph["hit5"],
            "post_hit5": m_post_graph["hit5"],
            "pre_recall5": m_pre_graph["recall5"],
            "post_recall5": m_post_graph["recall5"],
            "graph_rescued_hit5": bool(m_pre_graph["hit5"] == 0 and m_post_graph["hit5"] > 0),
        }

        # ============ NODE 5: LawThinker DeepVerifier + Hop-2 Re-Explore (qwen3.5-35b-a3b) ============
        t5 = time.perf_counter()
        def _re_explore(rq: str) -> list[dict[str, Any]]:
            rb, rd, _, _, _ = retrieve_multiple_queries(es, emb, [rq], include_dense=True, include_bm25=True, include_cases=False)
            return rrf_candidates(rb, rd, [], rrf_k, query=rq, max_per_ji=2)[:8]

        harness = LawThinkerHarness(
            explore_fn=_re_explore,
            law_graph=law_graph,
            client=qwen_client,
            verifier_model=model_name,
            answer_model=model_name,
            max_hops=2,
            exact_index=exact_idx,
            crime_guard=crime_guard,
        )
        refined_docs, dr_trace = harness.verify_and_refine_ranking(
            q,
            post_graph_docs,
            temporal_check=t_check,
            route_profile=route["profile"],
        )
        t_n5 = round(time.perf_counter() - t5, 3)
        m_post_dv = eval_rank_list(refined_docs, gold_set)
        gold_in_pre_dv = m_post_graph["hit5"] > 0
        gold_in_post_dv = m_post_dv["hit5"] > 0
        rec["nodes"]["n5_deep_verifier"] = {
            "latency_sec": t_n5,
            "fast_path_verified": bool(dr_trace.get("fast_path_verified")),
            "re_explored": bool(dr_trace.get("re_explored")),
            "verified_count": int(dr_trace.get("verified_law_count") or 0),
            "rejected_count": int(dr_trace.get("rejected_law_count") or 0),
            "pre_hit5": m_post_graph["hit5"],
            "post_hit5": m_post_dv["hit5"],
            "post_recall5": m_post_dv["recall5"],
            "false_rejected_gold": bool(gold_in_pre_dv and not gold_in_post_dv),
            "hop2_rescued_gold": bool(not gold_in_pre_dv and gold_in_post_dv),
            "hop1_verdict": (dr_trace.get("hops") or [{}])[0].get("verdict", ""),
        }

        # ============ NODE 6: Grounded Answer Generation (qwen3.5-35b-a3b) + Blind DeepSeek Judge ============
        t6 = time.perf_counter()
        online_ctx = {
            "status": "disabled",
            "summary": "未开启联网核验。",
            "official_sources": [],
            "article_checks": [],
            "temporal_alerts": t_check.get("alerts") or [],
            "procedural_notes": dr_trace.get("procedural_notes") or [],
            "crime_guard_checks": dr_trace.get("crime_guard_checks") or [],
        }
        ans_ok = True
        try:
            ans_obj = generate_answer(
                qwen_client,
                model_name,
                q,
                ana,
                refined_docs,
                online_ctx,
                DEFAULT_PROMPTS["answer"],
                max_tokens=1800,
            )
            ans_obj.pop("_usage", None)
            parts = [str(ans_obj.get("conclusion") or "")]
            for sec in ans_obj.get("sections") or []:
                if isinstance(sec, dict):
                    parts.append(f"{sec.get('title','')}: {sec.get('text','')}")
            ans_text = "\n".join(p for p in parts if p.strip())
        except Exception as exc:
            ans_ok = False
            ans_text = f"[生成异常: {str(exc)[:80]}]"
        t_n6 = round(time.perf_counter() - t6, 3)

        cited = extract_cited(ans_text)
        # Also resolve bracket citations [1][2] back to refined_docs statutes (since answer prompt uses [id] citations)
        for bm in re.findall(r"\[(\d+)\]", ans_text):
            bid = int(bm)
            if 1 <= bid <= len(refined_docs):
                k = doc_key(refined_docs[bid - 1])
                if k and k not in cited:
                    cited.append(k)
        det_gold_hit = any(c in gold_set for c in cited)

        # Independent Blind Cross-Family Judge (DeepSeek)
        judge_payload = json.dumps(
            {
                "question": q[:1000],
                "gold_reference_statutes": case["gold_labels"],
                "system_answer": ans_text[:1500],
            },
            ensure_ascii=False,
        )
        judge = {"judge_citation_correct": False, "has_hallucination": False, "temporal_accuracy_ok": True, "overall_score": 0, "brief_reason": "judge_err"}
        for attempt in range(3):
            try:
                j_res = complete_json(ds_client, ds_model, BLIND_JUDGE_PROMPT, judge_payload, max_tokens=260)
                j_res.pop("_usage", None)
                judge = {
                    "judge_citation_correct": bool(j_res.get("judge_citation_correct")),
                    "has_hallucination": bool(j_res.get("has_hallucination")),
                    "temporal_accuracy_ok": bool(j_res.get("temporal_accuracy_ok", True)),
                    "overall_score": max(0, min(100, int(j_res.get("overall_score") or 0))),
                    "brief_reason": str(j_res.get("brief_reason") or "")[:100],
                }
                break
            except Exception:
                time.sleep(1.0 * (attempt + 1))

        rec["nodes"]["n6_answer_generation"] = {
            "latency_sec": t_n6,
            "json_valid": ans_ok,
            "det_gold_cite": det_gold_hit,
            "cited_count": len(cited),
            **judge,
        }

        # ============ Deterministic Root-Cause Error Attribution ============
        is_imperfect = (not judge["judge_citation_correct"]) or judge["has_hallucination"] or (judge["overall_score"] < 82)
        if not is_imperfect:
            root_cause = "PASS"
        elif rec["nodes"]["n1_query_understanding"]["neg_drift_hit5"]:
            root_cause = "N1_REWRITE_DRIFT"
        elif m_rrf["hit5"] == 0 and m_post_graph["hit5"] == 0 and not rec["nodes"]["n5_deep_verifier"]["hop2_rescued_gold"]:
            root_cause = "N2_RETRIEVAL_MISS"
        elif rec["nodes"]["n3_rerank"]["dropped_hit5"] and case["slice"] != "multi_10":
            root_cause = "N3_RERANK_DROP"
        elif rec["nodes"]["n5_deep_verifier"]["false_rejected_gold"]:
            root_cause = "N5_DEEPVERIFIER_FALSE_REJECT"
        else:
            root_cause = "N6_GENERATION_OR_REASONING"

        rec["root_cause"] = root_cause
        rec["total_pipeline_sec"] = round(t_n1 + t_n2 + t_n3 + t_n4 + t_n5 + t_n6, 2)
        return rec

    results: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    with ThreadPoolExecutor(max_workers=5) as pool:
        futs = {pool.submit(eval_one, c): c["id"] for c in cases}
        for idx, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            print(
                f"  [{idx:2d}/{len(cases)}] {r['slice']:11s} | {r['id']:16s} | "
                f"score={r['nodes']['n6_answer_generation']['overall_score']:3d} | "
                f"halluc={r['nodes']['n6_answer_generation']['has_hallucination']} | "
                f"root={r['root_cause']} | {r['total_pipeline_sec']:.1f}s",
                flush=True,
            )

    # Aggregate per-node summary
    n = len(results)
    def avg(xs: list[float]) -> float:
        return round(sum(xs) / max(1, len(xs)), 4)

    n1_list = [r["nodes"]["n1_query_understanding"] for r in results]
    n2_list = [r["nodes"]["n2_hybrid_retrieval"] for r in results]
    n3_list = [r["nodes"]["n3_rerank"] for r in results]
    n4_list = [r["nodes"]["n4_sat_graph"] for r in results]
    n5_list = [r["nodes"]["n5_deep_verifier"] for r in results]
    n6_list = [r["nodes"]["n6_answer_generation"] for r in results]

    lat_means = {
        "n1_query_understanding": round(statistics.mean(x["latency_sec"] for x in n1_list), 2),
        "n2_hybrid_retrieval": round(statistics.mean(x["latency_sec"] for x in n2_list), 2),
        "n3_rerank": round(statistics.mean(x["latency_sec"] for x in n3_list), 2),
        "n4_sat_graph": round(statistics.mean(x["latency_sec"] for x in n4_list), 3),
        "n5_deep_verifier": round(statistics.mean(x["latency_sec"] for x in n5_list), 2),
        "n6_answer_generation": round(statistics.mean(x["latency_sec"] for x in n6_list), 2),
    }
    total_lat_mean = sum(lat_means.values()) or 1.0
    lat_shares = {k: round(v / total_lat_mean * 100.0, 1) for k, v in lat_means.items()}

    cause_counts: dict[str, int] = {}
    for r in results:
        cause_counts[r["root_cause"]] = cause_counts.get(r["root_cause"], 0) + 1

    # Slice breakdown for rerank (single vs multi) and generation
    slice_stats: dict[str, Any] = {}
    for sl in ("temporal_10", "single_10", "multi_10"):
        sub = [r for r in results if r["slice"] == sl]
        slice_stats[sl] = {
            "n2_hit1": round(avg([r["nodes"]["n2_hybrid_retrieval"]["hit1"] for r in sub]) * 100, 1),
            "n2_hit5": round(avg([r["nodes"]["n2_hybrid_retrieval"]["hit5"] for r in sub]) * 100, 1),
            "n3_rerank_hit1": round(avg([r["nodes"]["n3_rerank"]["hit1"] for r in sub]) * 100, 1),
            "n3_rerank_hit5": round(avg([r["nodes"]["n3_rerank"]["hit5"] for r in sub]) * 100, 1),
            "n4_graph_hit5": round(avg([r["nodes"]["n4_sat_graph"]["post_hit5"] for r in sub]) * 100, 1),
            "n5_dv_hit5": round(avg([r["nodes"]["n5_deep_verifier"]["post_hit5"] for r in sub]) * 100, 1),
            "n6_score": round(avg([r["nodes"]["n6_answer_generation"]["overall_score"] for r in sub]), 2),
            "n6_judge_cite": round(avg([1.0 if r["nodes"]["n6_answer_generation"]["judge_citation_correct"] else 0.0 for r in sub]) * 100, 1),
            "n6_halluc": round(avg([1.0 if r["nodes"]["n6_answer_generation"]["has_hallucination"] else 0.0 for r in sub]) * 100, 1),
        }

    summary = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": model_name,
            "blind_judge": ds_model,
            "total_cases": n,
            "wall_clock_sec": round(time.perf_counter() - t_all, 1),
        },
        "latency_breakdown_sec": lat_means,
        "latency_share_pct": lat_shares,
        "node_summary": {
            "n1_query_understanding": {
                "json_valid_pct": round(avg([1.0 if x["json_valid"] else 0.0 for x in n1_list]) * 100, 1),
                "intent_acc_pct": round(avg([1.0 if x["intent_ok"] else 0.0 for x in n1_list]) * 100, 1),
                "raw_hit1_pct": round(avg([x["raw_hit1"] for x in n1_list]) * 100, 1),
                "after_rewrite_hit1_pct": round(avg([x["after_rewrite_hit1"] for x in n1_list]) * 100, 1),
                "raw_hit5_pct": round(avg([x["raw_hit5"] for x in n1_list]) * 100, 1),
                "after_rewrite_hit5_pct": round(avg([x["after_rewrite_hit5"] for x in n1_list]) * 100, 1),
                "neg_drift_hit1_count": sum(1 for x in n1_list if x["neg_drift_hit1"]),
                "pos_rescue_hit1_count": sum(1 for x in n1_list if x["pos_rescue_hit1"]),
                "neg_drift_hit5_count": sum(1 for x in n1_list if x["neg_drift_hit5"]),
                "pos_rescue_hit5_count": sum(1 for x in n1_list if x["pos_rescue_hit5"]),
                "overreach_blocked_total": sum(x["overreach_blocked"] for x in n1_list),
                "p50_sec": pct([x["latency_sec"] for x in n1_list], 0.5),
                "p95_sec": pct([x["latency_sec"] for x in n1_list], 0.95),
            },
            "n2_hybrid_retrieval": {
                "bm25_only_hit5_pct": round(avg([x["bm25_hit5"] for x in n2_list]) * 100, 1),
                "dense_only_hit5_pct": round(avg([x["dense_hit5"] for x in n2_list]) * 100, 1),
                "hybrid_hit1_pct": round(avg([x["hit1"] for x in n2_list]) * 100, 1),
                "hybrid_hit5_pct": round(avg([x["hit5"] for x in n2_list]) * 100, 1),
                "hybrid_recall5_pct": round(avg([x["recall5"] for x in n2_list]) * 100, 1),
                "hybrid_mrr10": avg([x["mrr10"] for x in n2_list]),
                "p50_sec": pct([x["latency_sec"] for x in n2_list], 0.5),
                "p95_sec": pct([x["latency_sec"] for x in n2_list], 0.95),
            },
            "n3_rerank_gte_v2": {
                "hit1_pct": round(avg([x["hit1"] for x in n3_list]) * 100, 1),
                "hit5_pct": round(avg([x["hit5"] for x in n3_list]) * 100, 1),
                "recall5_pct": round(avg([x["recall5"] for x in n3_list]) * 100, 1),
                "rescued_hit1_count": sum(1 for x in n3_list if x["rescued_hit1"]),
                "dropped_hit1_count": sum(1 for x in n3_list if x["dropped_hit1"]),
                "dropped_hit5_count": sum(1 for x in n3_list if x["dropped_hit5"]),
                "p50_sec": pct([x["latency_sec"] for x in n3_list], 0.5),
                "p95_sec": pct([x["latency_sec"] for x in n3_list], 0.95),
            },
            "n4_sat_graph": {
                "pre_hit5_pct": round(avg([x["pre_hit5"] for x in n4_list]) * 100, 1),
                "post_hit5_pct": round(avg([x["post_hit5"] for x in n4_list]) * 100, 1),
                "pre_recall5_pct": round(avg([x["pre_recall5"] for x in n4_list]) * 100, 1),
                "post_recall5_pct": round(avg([x["post_recall5"] for x in n4_list]) * 100, 1),
                "graph_rescued_hit5_count": sum(1 for x in n4_list if x["graph_rescued_hit5"]),
                "temporal_10_risk_detected_pct": round(
                    avg([1.0 if r["nodes"]["n4_sat_graph"]["has_cross_period_risk"] else 0.0 for r in results if r["slice"] == "temporal_10"]) * 100, 1
                ),
                "p50_ms": round(pct([x["latency_sec"] for x in n4_list], 0.5) * 1000, 1),
            },
            "n5_deep_verifier": {
                "pre_hit5_pct": round(avg([x["pre_hit5"] for x in n5_list]) * 100, 1),
                "post_hit5_pct": round(avg([x["post_hit5"] for x in n5_list]) * 100, 1),
                "post_recall5_pct": round(avg([x["post_recall5"] for x in n5_list]) * 100, 1),
                "false_rejected_gold_count": sum(1 for x in n5_list if x["false_rejected_gold"]),
                "hop2_triggered_count": sum(1 for x in n5_list if x["re_explored"]),
                "hop2_rescued_gold_count": sum(1 for x in n5_list if x["hop2_rescued_gold"]),
                "fast_path_count": sum(1 for x in n5_list if x["fast_path_verified"]),
                "avg_verified_docs": round(avg([x["verified_count"] for x in n5_list]), 2),
                "avg_rejected_noise": round(avg([x["rejected_count"] for x in n5_list]), 2),
                "p50_sec": pct([x["latency_sec"] for x in n5_list], 0.5),
                "p95_sec": pct([x["latency_sec"] for x in n5_list], 0.95),
            },
            "n6_answer_generation": {
                "json_valid_pct": round(avg([1.0 if x["json_valid"] else 0.0 for x in n6_list]) * 100, 1),
                "det_gold_cite_pct": round(avg([1.0 if x["det_gold_cite"] else 0.0 for x in n6_list]) * 100, 1),
                "judge_cite_pct": round(avg([1.0 if x["judge_citation_correct"] else 0.0 for x in n6_list]) * 100, 1),
                "hallucination_pct": round(avg([1.0 if x["has_hallucination"] else 0.0 for x in n6_list]) * 100, 1),
                "temporal_acc_pct": round(avg([1.0 if x["temporal_accuracy_ok"] else 0.0 for x in n6_list]) * 100, 1),
                "overall_score_avg": round(avg([x["overall_score"] for x in n6_list]), 2),
                "p50_sec": pct([x["latency_sec"] for x in n6_list], 0.5),
                "p95_sec": pct([x["latency_sec"] for x in n6_list], 0.95),
            },
        },
        "slice_breakdown": slice_stats,
        "error_attribution_funnel": cause_counts,
        "cases": sorted(results, key=lambda x: (x["slice"], x["id"])),
    }
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n================ 6-NODE SUMMARY (qwen3.5-35b-a3b) ================")
    print(json.dumps(summary["node_summary"], ensure_ascii=False, indent=2))
    print("\n================ LATENCY SHARE (%) ================")
    print(json.dumps(summary["latency_share_pct"], ensure_ascii=False, indent=2))
    print("\n================ SLICE BREAKDOWN ================")
    print(json.dumps(summary["slice_breakdown"], ensure_ascii=False, indent=2))
    print("\n================ ROOT-CAUSE ERROR FUNNEL ================")
    print(json.dumps(summary["error_attribution_funnel"], ensure_ascii=False, indent=2))
    print(f"\nSaved full node-by-node report -> {report_path}")


if __name__ == "__main__":
    main()
