"""Clean 4-Arm Ablation on the 100 Single-Turn + 100 Multi-Turn Dual-Verified Golden Set.

Tests the exact progression requested by the user:
- Arm A: No-Rewrite Baseline (raw question / history-concatenated question)
- Arm B: Legacy Rewrite Only (equal-weight rewrite + sub-queries, no anchor, no drift gate)
- Arm C: Anchor (1.0) + Low-Weight Rewrite/Subs (0.40 / 0.50 / 0.60), Drift Gate OFF
- Arm D: Anchor (1.0) + Low-Weight Rewrite/Subs (0.40 / 0.50 / 0.60) + Drift Gate ON
         (semantic cosine drift gate + legal relation overreach filter)

Measures Hit@1, Hit@5, Hit@10, Recall@5, Recall@10, MRR@10, NDCG@10, plus
Negative Drift Rate @1/@5, Positive Rescue Rate @1/@5, and Net Gain!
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

from scripts.eval_external_benchmarks import aggregate_metrics, dedup_articles, score_ranking
from server.pipeline import DEFAULT_PROMPTS, analyze_query, llm_client
from server.qwen37_retrieval import (
    Qwen37APIEmbedder,
    filter_overreach_queries,
    retrieve,
    rrf_candidates,
)


def merge_weighted_branch(
    indexed_hits: list[tuple[int, list[dict[str, Any]]]],
    weights: list[float],
    rrf_k: int,
) -> list[dict[str, Any]]:
    combined: dict[str, tuple[dict[str, Any], float]] = {}
    for q_idx, hits in indexed_hits:
        w = weights[q_idx] if 0 <= q_idx < len(weights) else 0.0
        if w <= 0:
            continue
        seen: set[str] = set()
        for rank, hit in enumerate(hits, start=1):
            key = (hit.get("_source") or {}).get("chunk_id") or hit.get("_id")
            if not key or key in seen:
                continue
            seen.add(key)
            entry, score = combined.get(key, (hit, 0.0))
            combined[key] = (entry, score + w / (rrf_k + rank))
    return [dict(hit, _score=score) for hit, score in sorted(combined.values(), key=lambda x: -x[1])]


def _norm_key(s: str) -> str:
    return re.sub(r"\s+", "", str(s or ""))


def evaluate_group(
    name: str,
    rows: list[dict[str, Any]],
    *,
    is_multiturn: bool,
    es: Elasticsearch,
    emb: Qwen37APIEmbedder,
    client: Any,
    analysis_model: str,
    rrf_k: int,
    rewrite_cache: dict[str, dict[str, Any]],
    rewrite_cache_path: Path,
) -> dict[str, Any]:
    # 1. Run / load qwen3.8-flash query analysis & rewrite
    todo = [r for r in rows if str(r["id"]) not in rewrite_cache]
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
            new_entries = list(pool.map(_analyze_one, todo))
        with rewrite_cache_path.open("a", encoding="utf-8") as f:
            for rid, ana in new_entries:
                rewrite_cache[rid] = ana
                f.write(json.dumps({"id": rid, "analysis": ana}, ensure_ascii=False) + "\n")

    # 2. Collect all unique query strings across all 100 rows for batch dense encoding + ES BM25
    per_row_queries: list[dict[str, Any]] = []
    all_unique_qs: list[str] = []
    seen_q: set[str] = set()

    def _reg(q: str) -> str:
        s = str(q or "").strip()
        if s and s not in seen_q:
            seen_q.add(s)
            all_unique_qs.append(s)
        return s

    for row in rows:
        raw_q = row["question_with_history"] if is_multiturn else row["question"]
        ana = rewrite_cache[str(row["id"])]
        standalone = str(ana.get("standalone_query") or "").strip()
        # For single-turn: raw question IS the faithful anchor.
        # For multi-turn: coreference-resolved standalone_query (fallback to raw_q) IS the faithful anchor!
        anchor_q = standalone if (is_multiturn and standalone) else raw_q
        primary_rw = str(ana.get("retrieval_query") or "").strip() or anchor_q
        raw_subs = [str(x).strip() for x in (ana.get("retrieval_queries") or []) if str(x).strip()]

        # Legacy rewrite list (primary_rw + deduplicated subs, max 4)
        legacy_qs: list[str] = []
        seen_leg: set[str] = set()
        for c in [primary_rw, *raw_subs]:
            k = _norm_key(c)
            if k and k not in seen_leg:
                seen_leg.add(k)
                legacy_qs.append(c)
            if len(legacy_qs) >= 4:
                break

        # Auxiliary expansion list excluding exact duplicate of anchor
        aux_raw: list[str] = []
        seen_aux: set[str] = {_norm_key(anchor_q)}
        for c in [primary_rw, *raw_subs]:
            k = _norm_key(c)
            if k and k not in seen_aux:
                seen_aux.add(k)
                aux_raw.append(c)
            if len(aux_raw) >= 3:
                break

        # Overreach-filtered auxiliary list
        aux_overreach_kept, overreach_blocked = filter_overreach_queries(
            anchor_q, aux_raw, context_text=raw_q
        )

        _reg(raw_q)
        _reg(anchor_q)
        for c in legacy_qs:
            _reg(c)
        for c in aux_raw:
            _reg(c)

        per_row_queries.append(
            {
                "row": row,
                "raw_q": raw_q,
                "anchor_q": anchor_q,
                "legacy_qs": legacy_qs,
                "aux_raw": aux_raw,
                "aux_overreach_kept": aux_overreach_kept,
                "overreach_blocked": overreach_blocked,
            }
        )

    # Batch encode all unique queries & fetch dense + BM25 once!
    vec_map: dict[str, np.ndarray] = {}
    dense_map: dict[str, list[dict[str, Any]]] = {}
    bm25_map: dict[str, list[dict[str, Any]]] = {}
    top_k_dense = int(os.getenv("QWEN37_LAW_TOPK", "10"))

    for i in range(0, len(all_unique_qs), 40):
        chunk_qs = all_unique_qs[i : i + 40]
        vecs = emb.encode(chunk_qs, normalize_embeddings=True)
        for q_str, v in zip(chunk_qs, vecs):
            vec_map[q_str] = np.asarray(v, dtype=np.float32).reshape(-1)
            dense_map[q_str] = emb.law_index.search(v, top_k_dense)

    def _bm25_one(q_str: str) -> tuple[str, list[dict[str, Any]]]:
        return q_str, retrieve(es, emb, q_str, include_dense=False)[0]

    with ThreadPoolExecutor(max_workers=8) as pool:
        for q_str, hits in pool.map(_bm25_one, all_unique_qs):
            bm25_map[q_str] = hits

    def _cos(a: str, b: str) -> float:
        va, vb = vec_map[a], vec_map[b]
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        return float(np.dot(va, vb) / (na * nb)) if na > 0 and nb > 0 else 0.0

    def _eval_arm(
        arm_name: str,
        *,
        mode: str,
        aux_weight: float = 0.5,
        use_drift_gate: bool = False,
        cos_threshold: float = 0.55,
    ) -> tuple[dict[str, Any], list[dict[str, float]]]:
        scores: list[dict[str, float]] = []
        cos_dropped_examples: list[dict[str, Any]] = []
        overreach_examples: list[dict[str, Any]] = []
        cos_dropped_cnt = 0
        overreach_cnt = 0

        for item in per_row_queries:
            row = item["row"]
            raw_q = item["raw_q"]
            anchor_q = item["anchor_q"]
            if mode == "no_rewrite":
                qs = [raw_q]
                ws = [1.0]
                fusion_q = raw_q
            elif mode == "legacy_rewrite":
                qs = item["legacy_qs"]
                ws = [1.0] * len(qs)
                fusion_q = qs[0]
            else:
                if use_drift_gate:
                    aux_list = list(item["aux_overreach_kept"])
                    if item["overreach_blocked"]:
                        overreach_cnt += len(item["overreach_blocked"])
                        for b in item["overreach_blocked"]:
                            if len(overreach_examples) < 8:
                                overreach_examples.append({"id": row["id"], "anchor": anchor_q[:55], **b})
                    gated_aux: list[str] = []
                    for sq in aux_list:
                        sim = _cos(anchor_q, sq)
                        if sim < cos_threshold:
                            cos_dropped_cnt += 1
                            if len(cos_dropped_examples) < 10:
                                cos_dropped_examples.append(
                                    {"id": row["id"], "anchor": anchor_q[:55], "dropped": sq[:65], "cosine": round(sim, 4)}
                                )
                        else:
                            gated_aux.append(sq)
                    qs = [anchor_q, *gated_aux]
                else:
                    qs = [anchor_q, *item["aux_raw"]]
                ws = [1.0] + [aux_weight] * (len(qs) - 1)
                fusion_q = anchor_q

            lb = merge_weighted_branch([(idx, bm25_map[q]) for idx, q in enumerate(qs)], ws, rrf_k)
            ld = merge_weighted_branch([(idx, dense_map[q]) for idx, q in enumerate(qs)], ws, rrf_k)
            fused = dedup_articles(rrf_candidates(lb, ld, [], rrf_k, query=fusion_q, max_per_ji=2), 10)
            scores.append(score_ranking(fused, row["expected_articles"]))

        agg = aggregate_metrics(scores)
        info: dict[str, Any] = {"arm": arm_name, "metrics": agg}
        if use_drift_gate:
            info["gate_stats"] = {
                "cos_threshold": cos_threshold,
                "overreach_blocked_count": overreach_cnt,
                "cosine_dropped_count": cos_dropped_cnt,
                "overreach_examples": overreach_examples,
                "cosine_dropped_examples": cos_dropped_examples,
            }
        return info, scores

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
                "positive_rescue_rate": round(pos_rescue / max(1, base_miss), 4),
                "net_gain": pos_rescue - neg_drift,
            }
        return out

    arm_a, sc_a = _eval_arm("A_no_rewrite", mode="no_rewrite")
    arm_b, sc_b = _eval_arm("B_legacy_rewrite_only", mode="legacy_rewrite")
    arm_b["drift_vs_no_rewrite"] = _drift_vs_base(sc_a, sc_b)

    # Pure Anchor (1.0) + Low-Weight Rewrite (0.4 / 0.5 / 0.6), NO drift gate
    arm_c_variants: dict[str, Any] = {}
    for w in (0.4, 0.5, 0.6):
        res, sc = _eval_arm(f"C_anchor1.0_aux{w}_no_gate", mode="anchor", aux_weight=w, use_drift_gate=False)
        res["drift_vs_no_rewrite"] = _drift_vs_base(sc_a, sc)
        arm_c_variants[f"aux_{w}"] = res

    # Anchor (1.0) + Low-Weight Rewrite (0.4 / 0.5 / 0.6) + Drift Gate (cos 0.45 & 0.55)
    arm_d_variants: dict[str, Any] = {}
    for w in (0.4, 0.5, 0.6):
        for th in (0.45, 0.55):
            res, sc = _eval_arm(
                f"D_anchor1.0_aux{w}_gate{th}",
                mode="anchor",
                aux_weight=w,
                use_drift_gate=True,
                cos_threshold=th,
            )
            res["drift_vs_no_rewrite"] = _drift_vs_base(sc_a, sc)
            arm_d_variants[f"aux_{w}_cos_{th}"] = res

    return {
        "group": name,
        "count": len(rows),
        "unique_queries_encoded": len(all_unique_qs),
        "arm_A_no_rewrite": arm_a,
        "arm_B_legacy_rewrite_only": arm_b,
        "arm_C_anchor_only_no_gate": arm_c_variants,
        "arm_D_anchor_plus_drift_gate": arm_d_variants,
    }


def main() -> None:
    t0 = time.perf_counter()
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    if not es.ping():
        raise RuntimeError("Elasticsearch not reachable on 127.0.0.1:9200")
    emb = Qwen37APIEmbedder()
    client, default_model, provider = llm_client()
    analysis_model = (
        os.getenv("DASHSCOPE_ANALYSIS_MODEL", default_model) if provider == "dashscope" else default_model
    )
    rrf_k = int(os.getenv("RRF_K", "60"))

    gdir = ROOT / "data" / "evaluation" / "golden_legal_rag_100x100"
    single_100 = [json.loads(l) for l in (gdir / "golden_single_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    multi_100 = [json.loads(l) for l in (gdir / "golden_multiturn_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    cache_path = gdir / "rewrite_cache_200.jsonl"
    rewrite_cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("id") and obj.get("analysis"):
                rewrite_cache[str(obj["id"])] = obj["analysis"]

    print(f"Running 4-Arm Anchor + Drift Gate Ablation on 100 Single + 100 Multi-Turn (model={analysis_model})...", flush=True)
    res_single = evaluate_group(
        "GOLDEN_SINGLE_100", single_100, is_multiturn=False,
        es=es, emb=emb, client=client, analysis_model=analysis_model,
        rrf_k=rrf_k, rewrite_cache=rewrite_cache, rewrite_cache_path=cache_path,
    )
    res_multi = evaluate_group(
        "GOLDEN_MULTITURN_100", multi_100, is_multiturn=True,
        es=es, emb=emb, client=client, analysis_model=analysis_model,
        rrf_k=rrf_k, rewrite_cache=rewrite_cache, rewrite_cache_path=cache_path,
    )

    report = {
        "benchmark": "golden_legal_rag_100x100_anchor_drift_ablation",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "analysis_model": analysis_model,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "single_100": res_single,
        "multiturn_100": res_multi,
    }
    out_path = gdir / "anchor_drift_ablation_100x100.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print crisp summary table
    for label, grp in (("SINGLE_100", res_single), ("MULTITURN_100", res_multi)):
        print(f"\n=== {label} ===", flush=True)
        rows_to_print = [
            ("A. No-Rewrite", grp["arm_A_no_rewrite"]),
            ("B. Legacy Rewrite Only", grp["arm_B_legacy_rewrite_only"]),
            ("C1. Anchor(1.0)+Aux(0.4) [No Gate]", grp["arm_C_anchor_only_no_gate"]["aux_0.4"]),
            ("C2. Anchor(1.0)+Aux(0.5) [No Gate]", grp["arm_C_anchor_only_no_gate"]["aux_0.5"]),
            ("C3. Anchor(1.0)+Aux(0.6) [No Gate]", grp["arm_C_anchor_only_no_gate"]["aux_0.6"]),
            ("D1. Anchor(1.0)+Aux(0.4)+Gate(0.45)", grp["arm_D_anchor_plus_drift_gate"]["aux_0.4_cos_0.45"]),
            ("D2. Anchor(1.0)+Aux(0.5)+Gate(0.45)", grp["arm_D_anchor_plus_drift_gate"]["aux_0.5_cos_0.45"]),
            ("D3. Anchor(1.0)+Aux(0.5)+Gate(0.55)", grp["arm_D_anchor_plus_drift_gate"]["aux_0.5_cos_0.55"]),
            ("D4. Anchor(1.0)+Aux(0.6)+Gate(0.45)", grp["arm_D_anchor_plus_drift_gate"]["aux_0.6_cos_0.45"]),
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
    print(f"\nSaved full ablation report to {out_path} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
