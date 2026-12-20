"""Build a 100% RETRIEVER-BLIND Cross-Family Dual-Judge Golden Benchmark (100 Single + 100 Multi-Turn).

Eliminates BOTH:
1. Same-family model bias (requires independent consensus of `qwen3.8-max` AND official `deepseek-chat`)
2. Retriever-conditioned survivorship bias (NEITHER judge ever sees any retriever output; FAISS/ES are
   not even called until AFTER the 100+100 Golden Set is completely frozen!)

After freezing `golden_single_100.jsonl` and `golden_multiturn_100.jsonl` under
`data/evaluation/golden_unbiased_100x100/`, runs:
- Unbiased Selection Diagnostics (comparing keep rates & auditing true mislabeled drops)
- Full 4-Arm Anchor (1.0) + Low-Weight Rewrite (0.4/0.5/0.6) + Drift Gate Ablation
- SAT-Temporal Graph v2 & Judicial-Interpretation Diversity Cap verification
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(WORKSPACE / ".env", override=False)
sys.path.insert(0, str(ROOT))

from scripts.build_golden_100x100 import append_cache, flatten_lexrag_conversations, load_cache
from scripts.build_golden_benchmark import CURATED_TEMPORAL_10, evaluate_temporal_suite
from scripts.eval_anchor_and_drift_golden100 import evaluate_group as run_4arm_ablation
from scripts.eval_external_benchmarks import aggregate_metrics, dedup_articles, doc_article_key, score_ranking
from server.legal_graph import LegalKnowledgeGraph
from server.pipeline import complete_json, llm_client
from server.qwen37_retrieval import Qwen37APIEmbedder, retrieve, rrf_candidates

TARGET_SINGLE = 100
TARGET_MULTI = 100
MIN_GOLDEN_SCORE = 85

# STRICTLY RETRIEVER-BLIND: judge NEVER sees retriever candidates!
RETRIEVER_BLIND_PROMPT = """你是中国法学评测集的高级质检专家。只输出 JSON，不要输出 Markdown。
给你一道真实法律咨询问题（多轮题含前情咨询）和评测集标注的「原标法条原文」。
请你**仅依据中国现行法律与法学专业知识**，独立审查该题的标注是否合格，归入以下 4 类之一：
1. "KEEP_GOLDEN"：题干清晰、有明确法律诉求，且「原标法条」准确、直接回应核心法律规则（不张冠李戴、非泛泛总则硬凑、未漏掉决定结论的唯一核心实体法条）。注：若问题合法存在辅助性司法解释，只要原标基本法本身准确直接，仍应判定为 KEEP_GOLDEN，勿吹毛求疵。
2. "DROP_MISLABELED"：「原标法条」明显标歪、风马牛不相及、适用法律错误、或硬凑无关总则/万金油条文（例如问融资租赁解除标担保物权、问银行卡解冻标鉴定人条款、问不动产拒交标动产留置权、问平台解绑银行卡标商品质量退货）。
3. "DROP_INCOMPLETE"：「原标法条」仅涉定义或边缘条款，明显漏标了中国现行法中真正决定该问题结论的唯一核心实体条文（例如问债权能否转让给第三人却只标从权利随转第547条而漏标第545条；问虚假保理保证合同效力却漏标保理第763条与保证从属性第682条）。
4. "DROP_AMBIGUOUS"：题干残缺、只陈述事实无明确法律问题，或高度依赖地方性条例而无全国统一核心法条。

输出字段固定为：
- verdict: "KEEP_GOLDEN" | "DROP_MISLABELED" | "DROP_INCOMPLETE" | "DROP_AMBIGUOUS"
- gold_quality_score: 0~100 整数（仅 >=85 且 verdict=="KEEP_GOLDEN" 才收录）
- reason: 简明法学质检理由（<=80字）
"""


def build_blind_payload(
    q: str,
    row: dict[str, Any],
    idx_text_by_key: dict[tuple[str, int], dict[str, Any]],
) -> str:
    """Strictly retriever-blind payload: ONLY question + ground-truth statute text."""
    gold_pack = []
    for lk, an in row["expected_articles"]:
        info = idx_text_by_key.get((str(lk), int(an))) or {}
        gold_pack.append(
            {
                "label": f"{lk}第{an}条",
                "effective_date": info.get("effective_date", ""),
                "text": str(info.get("text") or "")[:360],
            }
        )
    return json.dumps(
        {
            "question": q,
            "original_gold_articles": gold_pack,
        },
        ensure_ascii=False,
    )


def call_blind_judge(client: OpenAI, model: str, payload: str, rid: str) -> dict[str, Any]:
    for attempt in range(3):
        try:
            obj = complete_json(client, model, RETRIEVER_BLIND_PROMPT, payload, max_tokens=360)
            obj.pop("_usage", None)
            verdict = str(obj.get("verdict") or "DROP_MISLABELED").strip()
            if verdict not in {"KEEP_GOLDEN", "DROP_MISLABELED", "DROP_INCOMPLETE", "DROP_AMBIGUOUS"}:
                verdict = "DROP_MISLABELED"
            score = int(obj.get("gold_quality_score") or 0)
            return {
                "id": rid,
                "verdict": verdict,
                "gold_quality_score": max(0, min(100, score)),
                "reason": str(obj.get("reason") or "")[:160],
                "judge_model": model,
            }
        except Exception as exc:
            if attempt == 2:
                return {
                    "id": rid,
                    "verdict": "DROP_MISLABELED",
                    "gold_quality_score": 0,
                    "reason": f"盲审异常: {str(exc)[:60]}",
                    "judge_model": model,
                    "error": True,
                }
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def harvest_retriever_blind(
    name: str,
    pool_rows: list[dict[str, Any]],
    *,
    target_count: int,
    is_multiturn: bool,
    qwen_client: OpenAI,
    qwen_model: str,
    ds_client: OpenAI,
    ds_model: str,
    idx_text_by_key: dict[tuple[str, int], dict[str, Any]],
    s1_cache: dict[str, dict[str, Any]],
    s2_cache: dict[str, dict[str, Any]],
    s1_cache_path: Path,
    s2_cache_path: Path,
    batch_size: int = 45,
    max_turn1_quota: int = 15,
    max_per_conv: int = 2,
) -> dict[str, Any]:
    golden: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    dropped_s1: list[dict[str, Any]] = []
    audited_rows: list[tuple[dict[str, Any], bool]] = []

    audited_total = 0
    s1_passed_total = 0
    s1_verdicts: Counter[str] = Counter()
    s2_verdicts: Counter[str] = Counter()
    turn1_kept = 0
    conv_kept_counts: Counter[Any] = Counter()

    cursor = 0
    while len(golden) < target_count and cursor < len(pool_rows):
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

        payloads = [
            build_blind_payload(
                r["question_with_history"] if is_multiturn else r["question"],
                r,
                idx_text_by_key,
            )
            for r in batch
        ]

        # Stage 1: Qwen3.8-max (100% retriever-blind)
        s1_todo: list[tuple[int, str, str]] = []
        s1_res: list[dict[str, Any] | None] = [None] * len(batch)
        for i, (r, pl) in enumerate(zip(batch, payloads)):
            rid = str(r["id"])
            if rid in s1_cache and not s1_cache[rid].get("error"):
                s1_res[i] = s1_cache[rid]
            else:
                s1_todo.append((i, rid, pl))

        if s1_todo:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [pool.submit(call_blind_judge, qwen_client, qwen_model, pl, rid) for _, rid, pl in s1_todo]
                new_s1 = []
                for (i, rid, _), fut in zip(s1_todo, futs):
                    res = fut.result()
                    s1_res[i] = res
                    if not res.get("error"):
                        s1_cache[rid] = res
                        new_s1.append(res)
                append_cache(s1_cache_path, new_s1)

        s2_cands: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
        for r, pl, s1 in zip(batch, payloads, s1_res):
            assert s1 is not None
            audited_total += 1
            s1_verdicts[s1["verdict"]] += 1
            if s1["verdict"] == "KEEP_GOLDEN" and int(s1["gold_quality_score"]) >= MIN_GOLDEN_SCORE:
                s1_passed_total += 1
                s2_cands.append((r, pl, s1))
            else:
                audited_rows.append((r, False))
                dropped_s1.append(
                    {
                        "id": r["id"],
                        "source": r.get("source", name),
                        "question": r["question"],
                        "expected_labels": r.get("expected_labels") or [],
                        "stage1_verdict": s1["verdict"],
                        "stage1_score": s1["gold_quality_score"],
                        "stage1_reason": s1["reason"],
                    }
                )

        # Stage 2: DeepSeek Official API (100% blind to BOTH retriever AND Qwen!)
        s2_todo: list[tuple[int, str, str]] = []
        s2_res: list[dict[str, Any] | None] = [None] * len(s2_cands)
        for j, (r, pl, _) in enumerate(s2_cands):
            rid = str(r["id"])
            if rid in s2_cache and not s2_cache[rid].get("error"):
                s2_res[j] = s2_cache[rid]
            else:
                s2_todo.append((j, rid, pl))

        if s2_todo:
            with ThreadPoolExecutor(max_workers=8) as pool:
                futs = [pool.submit(call_blind_judge, ds_client, ds_model, pl, rid) for _, rid, pl in s2_todo]
                new_s2 = []
                for (j, rid, _), fut in zip(s2_todo, futs):
                    res = fut.result()
                    s2_res[j] = res
                    if not res.get("error"):
                        s2_cache[rid] = res
                        new_s2.append(res)
                append_cache(s2_cache_path, new_s2)

        for (r, _, s1), s2 in zip(s2_cands, s2_res):
            assert s2 is not None
            if len(golden) >= target_count:
                break
            s2_verdicts[s2["verdict"]] += 1
            if is_multiturn:
                t_idx = int(r.get("turn") or 1)
                cid = r.get("conv_id")
                if t_idx == 1 and turn1_kept >= max_turn1_quota:
                    continue
                if cid is not None and conv_kept_counts[cid] >= max_per_conv:
                    continue

            if s2["verdict"] == "KEEP_GOLDEN" and int(s2["gold_quality_score"]) >= MIN_GOLDEN_SCORE:
                if is_multiturn:
                    if int(r.get("turn") or 1) == 1:
                        turn1_kept += 1
                    conv_kept_counts[r.get("conv_id")] += 1
                audited_rows.append((r, True))
                golden.append(
                    {
                        **r,
                        "blind_dual_audit": {
                            "mode": "100%_retriever_blind_cross_family",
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
            else:
                audited_rows.append((r, False))
                disagreements.append(
                    {
                        "id": r["id"],
                        "source": r.get("source", name),
                        "question": r["question"],
                        "expected_labels": r.get("expected_labels") or [],
                        "qwen_verdict": s1["verdict"],
                        "qwen_score": s1["gold_quality_score"],
                        "qwen_reason": s1["reason"],
                        "deepseek_verdict": s2["verdict"],
                        "deepseek_score": s2["gold_quality_score"],
                        "deepseek_reason": s2["reason"],
                    }
                )

        print(
            f"[BLIND {name}] cursor={cursor}/{len(pool_rows)} audited={audited_total} "
            f"s1_pass={s1_passed_total} dual_golden={len(golden)}/{target_count} ds_veto={len(disagreements)}",
            flush=True,
        )

    s2_total = len(golden) + len(disagreements)
    turn_dist = Counter(f"Turn-{int(r.get('turn') or 1)}" for r in golden) if is_multiturn else None
    return {
        "golden": golden,
        "disagreements": disagreements,
        "dropped_stage1": dropped_s1,
        "audited_rows": audited_rows,
        "audit_stats": {
            "group": name,
            "mode": "100%_retriever_blind",
            "dual_golden_count": len(golden),
            "audited_candidates": audited_total,
            "stage1_qwen_passed": s1_passed_total,
            "stage1_pass_rate": round(s1_passed_total / max(1, audited_total), 4),
            "stage2_deepseek_reviewed": s2_total,
            "stage2_deepseek_confirmed": len(golden),
            "stage2_deepseek_vetoed": len(disagreements),
            "cross_family_agreement_rate": round(len(golden) / max(1, s2_total), 4),
            "overall_dual_keep_rate": round(len(golden) / max(1, audited_total), 4),
            "stage1_verdict_breakdown": dict(s1_verdicts.most_common()),
            "stage2_verdict_breakdown": dict(s2_verdicts.most_common()),
            "turn_distribution": dict(sorted(turn_dist.items())) if turn_dist else None,
        },
    }


def check_selection_bias_post_freeze(
    es: Elasticsearch,
    emb: Qwen37APIEmbedder,
    audited_rows: list[tuple[dict[str, Any], bool]],
    *,
    is_multiturn: bool,
    rrf_k: int,
) -> dict[str, Any]:
    """Post-freeze diagnostic: measure Hit@5 keep rate ratio (purely observational)."""
    rows = [r for r, _ in audited_rows]
    kept_flags = [k for _, k in audited_rows]
    queries = [r["question_with_history"] if is_multiturn else r["question"] for r in rows]
    vectors = []
    for i in range(0, len(queries), 40):
        vectors.extend(emb.encode(queries[i : i + 40], normalize_embeddings=True))
    top_k = int(os.getenv("QWEN37_LAW_TOPK", "10"))

    with ThreadPoolExecutor(max_workers=8) as pool:
        bm25_lists = list(pool.map(lambda q: retrieve(es, emb, q, include_dense=False)[0], queries))

    hit_total = miss_total = hit_kept = miss_kept = 0
    all_sc = []
    kept_sc = []
    for r, q, vec, lb, is_kept in zip(rows, queries, vectors, bm25_lists, kept_flags):
        ld = emb.law_index.search(vec, top_k)
        fused = dedup_articles(rrf_candidates(lb, ld, [], rrf_k, query=q, max_per_ji=2), 10)
        sc = score_ranking(fused, r["expected_articles"])
        all_sc.append(sc)
        if is_kept:
            kept_sc.append(sc)
        if sc["hit5"] > 0:
            hit_total += 1
            if is_kept:
                hit_kept += 1
        else:
            miss_total += 1
            if is_kept:
                miss_kept += 1

    hit_rate = hit_kept / max(1, hit_total)
    miss_rate = miss_kept / max(1, miss_total)
    return {
        "audited_pool_size": len(rows),
        "raw_pool_baseline": aggregate_metrics(all_sc),
        "blind_golden_baseline": aggregate_metrics(kept_sc),
        "kept_when_retriever_hit5": f"{hit_kept}/{hit_total} ({hit_rate*100:.1f}%)",
        "kept_when_retriever_miss5": f"{miss_kept}/{miss_total} ({miss_rate*100:.1f}%)",
        "bias_ratio": round(hit_rate / max(0.001, miss_rate), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not ds_key:
        raise RuntimeError("DEEPSEEK_API_KEY not configured in .env")
    ds_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"
    ds_client = OpenAI(api_key=ds_key, base_url="https://api.deepseek.com")

    qwen_client, default_model, provider = llm_client()
    qwen_model = os.getenv("DASHSCOPE_EVAL_MODEL", "qwen3.8-max") if provider == "dashscope" else default_model
    analysis_model = os.getenv("DASHSCOPE_ANALYSIS_MODEL", default_model) if provider == "dashscope" else default_model
    rrf_k = int(os.getenv("RRF_K", "60"))

    # Load ONLY statute text metadata (NO retriever calls during auditing!)
    meta_path = WORKSPACE / "data" / "indexes" / "law_qwen37_api_latest" / "meta.jsonl"
    idx_text_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = json.loads(line)
        k = doc_article_key(m)
        if k and k not in idx_text_by_key:
            idx_text_by_key[k] = m

    out_dir = ROOT / "data" / "evaluation" / "golden_unbiased_100x100"
    out_dir.mkdir(parents=True, exist_ok=True)
    s1_cache_path = out_dir / "cache_blind_qwen_s1.jsonl"
    s2_cache_path = out_dir / "cache_blind_deepseek_s2.jsonl"
    s1_cache = load_cache(s1_cache_path)
    s2_cache = load_cache(s2_cache_path)

    # Fresh deterministic shuffle (seed=2026) — ZERO overlap bias from prior runs!
    rng = random.Random(2026)
    stard_pool = [
        json.loads(l)
        for l in (ROOT / "data/evaluation/stard_real_200/full_covered.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    rng.shuffle(stard_pool)

    lex_all = flatten_lexrag_conversations(ROOT / "data/evaluation/lexrag_multiturn_200/full_covered_conversations.jsonl")
    lex_follow = [r for r in lex_all if int(r["turn"]) >= 2]
    lex_t1 = [r for r in lex_all if int(r["turn"]) == 1]
    rng.shuffle(lex_follow)
    rng.shuffle(lex_t1)
    # 85%+ genuine multi-turn follow-ups mixed with 15% Turn-1
    lex_pool = lex_follow + lex_t1

    print(f"=== PHASE 1: 100% RETRIEVER-BLIND DUAL-JUDGE HARVEST (Qwen={qwen_model} + DeepSeek={ds_model}) ===", flush=True)
    single_res = harvest_retriever_blind(
        "UNBIASED_SINGLE_100", stard_pool, target_count=TARGET_SINGLE, is_multiturn=False,
        qwen_client=qwen_client, qwen_model=qwen_model, ds_client=ds_client, ds_model=ds_model,
        idx_text_by_key=idx_text_by_key, s1_cache=s1_cache, s2_cache=s2_cache,
        s1_cache_path=s1_cache_path, s2_cache_path=s2_cache_path, batch_size=50,
    )
    multi_res = harvest_retriever_blind(
        "UNBIASED_MULTITURN_100", lex_pool, target_count=TARGET_MULTI, is_multiturn=True,
        qwen_client=qwen_client, qwen_model=qwen_model, ds_client=ds_client, ds_model=ds_model,
        idx_text_by_key=idx_text_by_key, s1_cache=s1_cache, s2_cache=s2_cache,
        s1_cache_path=s1_cache_path, s2_cache_path=s2_cache_path, batch_size=55,
        max_turn1_quota=15, max_per_conv=2,
    )

    # FREEZE the 100 + 100 Unbiased Golden Set to disk BEFORE loading FAISS/ES!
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
            "id": f"unbiased100-{r['id']}",
            "question": r.get("question_with_history") if (r.get("turn") or 1) >= 2 else r["question"],
            "category": f"无偏双盲黄金集·{r.get('source', 'LAW')}",
            "difficulty": r.get("difficulty", "中"),
            "tags": ["无偏黄金集100x100", "检索器盲审", "Qwen+DeepSeek双审", r.get("source", "LAW")],
            "expected_intent": "法律咨询",
            "expected_laws": r.get("expected_laws") or [],
            "quality_threshold": 82,
            "notes": f"100% 检索器盲审 + {qwen_model}/{ds_model} 跨厂商双盲复核；期望法条：" + "、".join((r.get("expected_labels") or [])[:5]),
        }
        for r in (single_res["golden"] + multi_res["golden"] + CURATED_TEMPORAL_10)
    ]
    (out_dir / "demo_import_unbiased_100x100.json").write_text(
        json.dumps(demo_import, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"FROZEN Unbiased 100+100 Golden Set in {round(time.perf_counter()-t0, 1)}s! Now starting Phase 2 Evaluation...", flush=True)

    # PHASE 2: NOW load ES + FAISS and run observational bias check + 4-Arm Anchor & Drift Gate Ablation!
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    if not es.ping():
        raise RuntimeError("Elasticsearch not reachable on 127.0.0.1:9200")
    emb = Qwen37APIEmbedder()
    law_graph = LegalKnowledgeGraph(emb.law_index.metadata, hierar_dir=WORKSPACE / "data" / "indexes" / "law_hierar_graph")

    bias_single = check_selection_bias_post_freeze(es, emb, single_res["audited_rows"], is_multiturn=False, rrf_k=rrf_k)
    bias_multi = check_selection_bias_post_freeze(es, emb, multi_res["audited_rows"], is_multiturn=True, rrf_k=rrf_k)
    print("BIAS_CHECK_SINGLE:", json.dumps(bias_single, ensure_ascii=False), flush=True)
    print("BIAS_CHECK_MULTI :", json.dumps(bias_multi, ensure_ascii=False), flush=True)

    # Seed rewrite cache from any previously analyzed IDs
    rw_cache_path = out_dir / "rewrite_cache_unbiased_200.jsonl"
    rw_cache: dict[str, dict[str, Any]] = {}
    for p in (ROOT / "data/evaluation/golden_legal_rag_100x100/rewrite_cache_200.jsonl", rw_cache_path):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("id") and obj.get("analysis"):
                    rw_cache[str(obj["id"])] = obj["analysis"]

    ablation_single = run_4arm_ablation(
        "UNBIASED_SINGLE_100", single_res["golden"], is_multiturn=False,
        es=es, emb=emb, client=qwen_client, analysis_model=analysis_model,
        rrf_k=rrf_k, rewrite_cache=rw_cache, rewrite_cache_path=rw_cache_path,
    )
    ablation_multi = run_4arm_ablation(
        "UNBIASED_MULTITURN_100", multi_res["golden"], is_multiturn=True,
        es=es, emb=emb, client=qwen_client, analysis_model=analysis_model,
        rrf_k=rrf_k, rewrite_cache=rw_cache, rewrite_cache_path=rw_cache_path,
    )
    temporal_eval = evaluate_temporal_suite(es, emb, law_graph, rrf_k)

    report = {
        "benchmark": "golden_unbiased_100x100 (100% Retriever-Blind Dual-Judge)",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "stage1_judge": qwen_model,
        "stage2_cross_family_judge": f"{ds_model} (api.deepseek.com)",
        "analysis_rewrite_model": analysis_model,
        "single_100_audit": single_res["audit_stats"],
        "multiturn_100_audit": multi_res["audit_stats"],
        "post_freeze_bias_check": {
            "single_100": bias_single,
            "multiturn_100": bias_multi,
        },
        "ablation_single_100": ablation_single,
        "ablation_multiturn_100": ablation_multi,
        "temporal_suite_10": temporal_eval,
    }
    out_summary = out_dir / "unbiased_100x100_report.json"
    out_summary.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print crisp final summary tables
    for label, grp in (("UNBIASED_SINGLE_100", ablation_single), ("UNBIASED_MULTITURN_100", ablation_multi)):
        print(f"\n=== {label} (100% RETRIEVER-BLIND GOLDEN) ===", flush=True)
        rows_to_print = [
            ("A. No-Rewrite", grp["arm_A_no_rewrite"]),
            ("B. Legacy Rewrite Only", grp["arm_B_legacy_rewrite_only"]),
            ("C1. Anchor(1.0)+Aux(0.4) [No Gate]", grp["arm_C_anchor_only_no_gate"]["aux_0.4"]),
            ("C2. Anchor(1.0)+Aux(0.5) [No Gate]", grp["arm_C_anchor_only_no_gate"]["aux_0.5"]),
            ("C3. Anchor(1.0)+Aux(0.6) [No Gate]", grp["arm_C_anchor_only_no_gate"]["aux_0.6"]),
            ("D1. Anchor(1.0)+Aux(0.4)+Gate(0.45)", grp["arm_D_anchor_plus_drift_gate"]["aux_0.4_cos_0.45"]),
            ("D2. Anchor(1.0)+Aux(0.5)+Gate(0.45)", grp["arm_D_anchor_plus_drift_gate"]["aux_0.5_cos_0.45"]),
            ("D3. Anchor(1.0)+Aux(0.5)+Gate(0.55)", grp["arm_D_anchor_plus_drift_gate"]["aux_0.5_cos_0.55"]),
            ("D4. Anchor(1.0)+Aux(0.6)+Gate(0.55)", grp["arm_D_anchor_plus_drift_gate"]["aux_0.6_cos_0.55"]),
        ]
        for title, obj in rows_to_print:
            m = obj["metrics"]
            d = obj.get("drift_vs_no_rewrite") or {}
            d1 = d.get("hit1") or {}
            d5 = d.get("hit5") or {}
            g = obj.get("gate_stats") or {}
            gate_str = f" | gate_drop(over={g.get('overreach_blocked_count',0)},cos={g.get('cosine_dropped_count',0)})" if g else ""
            drift_str = (
                f" | NegDrift@1={d1.get('negative_drift_rate',0)*100:.1f}%({d1.get('negative_drift_count',0)}),Net@1={d1.get('net_gain',0):+d}"
                f" | NegDrift@5={d5.get('negative_drift_rate',0)*100:.1f}%({d5.get('negative_drift_count',0)}),Net@5={d5.get('net_gain',0):+d}"
                if d
                else ""
            )
            print(
                f"{title:<36} Hit@1={m['hit1']*100:5.1f}% Hit@5={m['hit5']*100:5.1f}% "
                f"Rec@5={m['recall5']*100:5.1f}% MRR={m['mrr10']:.4f} NDCG={m['ndcg10']:.4f}{drift_str}{gate_str}",
                flush=True,
            )
    print(f"\nALL DONE in {report['elapsed_sec']}s -> {out_summary}", flush=True)


if __name__ == "__main__":
    main()
