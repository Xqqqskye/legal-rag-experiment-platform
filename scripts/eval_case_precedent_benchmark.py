"""Build & Run a 50-Case Anti-Leakage Guiding/Gazette Precedent Retrieval Benchmark.

Addresses the case-side evaluation gap over our 723-case / 31,795-chunk Supreme People's Court corpus:
1. Samples 50 diverse Guiding & Gazette cases across civil, labor, IP, commercial, criminal, and admin domains.
2. Uses cross-family `deepseek-chat` to paraphrase each case's dispute pattern into a fresh colloquial
   user consultation (strictly forbidding case numbers, original party names, or verbatim copy of ruling rules).
3. Evaluates 3 retrieval arms at Case-ID level (Hit@1, Hit@3, Hit@5, Hit@10, MRR@10):
   - Arm 1: Dense-Only (`qwen3.7-text-embedding` Case FAISS)
   - Arm 2: Hybrid (`ES case_bm25_latest` + Dense RRF)
   - Arm 3: Hybrid + 723-Case Ruling-Rule Graph (`CaseRulingGraph.expand`)
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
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

from server.legal_graph import LegalKnowledgeGraph
from server.pipeline import complete_json
from server.qwen37_retrieval import Qwen37APIEmbedder, retrieve_evidence, rrf_candidates

PARAPHRASE_PROMPT = """你是法律检索评测集构造专家。只输出 JSON，不要输出 Markdown。
给你一份中国最高人民法院指导性案例/公报案例的案由与裁判要点，请你虚构一个**全新的、口语化的真实当事人咨询场景**来测试类案检索：
严格要求（防原文泄露）：
1. 绝对不能出现原案例编号（如“指导案例第X号”）、原当事人姓名/公司名/地名；
2. 不要照抄裁判要点里的书面术语原文，而是改写成普通当事人或律师在实务中描述的新案情（60~120字），但核心法律争点与构成要件必须与该类案一致；
3. 输出字段：query（虚构新案情咨询问题）、domain（案件领域）。
"""


def dedup_case_ids(items: list[dict[str, Any]], top_k: int = 10) -> list[str]:
    seen: list[str] = []
    seen_set: set[str] = set()
    for it in items:
        cid = str(it.get("case_id") or "").strip()
        if cid and cid not in seen_set:
            seen_set.add(cid)
            seen.append(cid)
        if len(seen) >= top_k:
            break
    return seen


def score_case_ranking(ranked_cids: list[str], gold_cid: str) -> dict[str, float]:
    rank = ranked_cids.index(gold_cid) + 1 if gold_cid in ranked_cids else 0
    return {
        "hit1": 1.0 if rank == 1 else 0.0,
        "hit3": 1.0 if 1 <= rank <= 3 else 0.0,
        "hit5": 1.0 if 1 <= rank <= 5 else 0.0,
        "hit10": 1.0 if 1 <= rank <= 10 else 0.0,
        "mrr10": round(1.0 / rank, 4) if 1 <= rank <= 10 else 0.0,
    }


def agg_case_metrics(rows: list[dict[str, float]]) -> dict[str, float]:
    n = max(1, len(rows))
    return {
        "count": len(rows),
        "hit1": round(sum(r["hit1"] for r in rows) / n, 4),
        "hit3": round(sum(r["hit3"] for r in rows) / n, 4),
        "hit5": round(sum(r["hit5"] for r in rows) / n, 4),
        "hit10": round(sum(r["hit10"] for r in rows) / n, 4),
        "mrr10": round(sum(r["mrr10"] for r in rows) / n, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    if not es.ping():
        raise RuntimeError("Elasticsearch not reachable on 127.0.0.1:9200")
    emb = Qwen37APIEmbedder()
    cg_path = WORKSPACE / "data" / "indexes" / "cases_qwen37_api_latest" / "case_graph.json"
    case_graph = LegalKnowledgeGraph(case_graph_path=cg_path)
    if not case_graph.cases_loaded:
        raise RuntimeError(f"LegalKnowledgeGraph case layer not loaded from {cg_path}")
    rrf_k = int(os.getenv("RRF_K", "60"))

    ds_client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(), base_url="https://api.deepseek.com")
    ds_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"

    out_dir = ROOT / "data" / "evaluation" / "case_precedent_50"
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_path = out_dir / "case_precedent_50.jsonl"

    if bench_path.exists():
        bench_rows = [json.loads(l) for l in bench_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        cg_raw = json.loads(cg_path.read_text(encoding="utf-8"))
        # Pick 50 rich cases with ruling_rules and core_provisions across domains
        eligible = [
            c for c in (cg_raw.get("cases") or [])
            if c.get("case_id") and c.get("ruling_rules") and c.get("core_provisions")
        ]
        rng = random.Random(2026)
        rng.shuffle(eligible)
        selected = eligible[:50]

        def _gen_one(c: dict[str, Any]) -> dict[str, Any]:
            rules = " ".join(str(r.get("text") or "") for r in (c.get("ruling_rules") or [])[:2])[:450]
            tags = "、".join(str(t) for t in (c.get("tags") or [])[:6])
            payload = json.dumps({"case_type": c.get("case_type"), "tags": tags, "ruling_rules": rules}, ensure_ascii=False)
            for attempt in range(3):
                try:
                    obj = complete_json(ds_client, ds_model, PARAPHRASE_PROMPT, payload, max_tokens=260)
                    q = str(obj.get("query") or "").strip()
                    if q:
                        return {
                            "id": f"case50-{c['case_id']}",
                            "gold_case_id": str(c["case_id"]),
                            "gold_title": str(c.get("title") or ""),
                            "case_type": str(c.get("case_type") or ""),
                            "domain": str(obj.get("domain") or c.get("domain") or "民事"),
                            "tags": list(c.get("tags") or [])[:6],
                            "query": q,
                            "paraphrase_model": ds_model,
                        }
                except Exception:
                    time.sleep(1.5)
            return {
                "id": f"case50-{c['case_id']}",
                "gold_case_id": str(c["case_id"]),
                "gold_title": str(c.get("title") or ""),
                "case_type": str(c.get("case_type") or ""),
                "domain": str(c.get("domain") or "民事"),
                "tags": list(c.get("tags") or [])[:6],
                "query": f"关于{tags}的法律纠纷，法院一般怎么认定责任？",
                "paraphrase_model": "fallback",
            }

        print(f"Generating 50 anti-leakage precedent queries with {ds_model}...", flush=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            bench_rows = list(pool.map(_gen_one, selected))
        with bench_path.open("w", encoding="utf-8") as f:
            for r in bench_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Evaluate 3 retrieval arms over the 31,795-chunk / 723-case corpus
    sc_dense: list[dict[str, float]] = []
    sc_hybrid: list[dict[str, float]] = []
    sc_graph: list[dict[str, float]] = []
    graph_triggered = 0

    for row in bench_rows:
        q = row["query"]
        gold_cid = row["gold_case_id"]
        lb, ld, cb, cd, _ = retrieve_evidence(es, emb, q, include_dense=True, include_bm25=True, include_cases=True)

        # Arm 1: Dense-Only Case FAISS
        dense_cands = rrf_candidates([], [], cd, rrf_k, case_bm25=[], query=q)
        sc_dense.append(score_case_ranking(dedup_case_ids(dense_cands, 10), gold_cid))

        # Arm 2: Hybrid ES case_bm25_latest + Case Dense RRF
        hybrid_cands = rrf_candidates([], [], cd, rrf_k, case_bm25=cb, query=q)
        sc_hybrid.append(score_case_ranking(dedup_case_ids(hybrid_cands, 10), gold_cid))

        # Arm 3: Hybrid + 723-Case Ruling-Rule Graph (bridge via Top-8 retrieved statutes + case tags!)
        law_cands = rrf_candidates(lb, ld, [], rrf_k, query=q, max_per_ji=2)[:8]
        cg_added, cg_edges = case_graph.expand_pre_rerank(
            law_cands + hybrid_cands[:12],
            question=q,
            include_cases=True,
            max_laws_from_cases=0,
            max_rules_from_laws=4,
        )
        if cg_edges:
            graph_triggered += 1
        # Combine hybrid case candidates + graph-discovered ruling rules (prioritizing graph-boosted cases cleanly)
        graph_cands = hybrid_cands[:5] + [x for x in cg_added if x.get("corpus") == "case"] + hybrid_cands[5:]
        sc_graph.append(score_case_ranking(dedup_case_ids(graph_cands, 10), gold_cid))

    report = {
        "benchmark": "case_precedent_50 (723 SPC Guiding & Gazette Cases / 31,795 Chunks)",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "paraphrase_model": ds_model,
        "graph_triggered_queries": graph_triggered,
        "arm_1_dense_only": agg_case_metrics(sc_dense),
        "arm_2_hybrid_es_plus_dense": agg_case_metrics(sc_hybrid),
        "arm_3_hybrid_plus_case_ruling_graph": agg_case_metrics(sc_graph),
    }
    out_report = out_dir / "case_precedent_50_report.json"
    out_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 50-CASE PRECEDENT RETRIEVAL BENCHMARK (723 CASES / 31,795 CHUNKS) ===", flush=True)
    for title, m in (
        ("1. Dense-Only (Qwen3.7 Case FAISS)", report["arm_1_dense_only"]),
        ("2. Hybrid (ES case_bm25 + Dense RRF)", report["arm_2_hybrid_es_plus_dense"]),
        ("3. Hybrid + 723-Case Ruling-Rule Graph", report["arm_3_hybrid_plus_case_ruling_graph"]),
    ):
        print(
            f"{title:<40} Hit@1={m['hit1']*100:5.1f}% Hit@3={m['hit3']*100:5.1f}% "
            f"Hit@5={m['hit5']*100:5.1f}% Hit@10={m['hit10']*100:5.1f}% MRR@10={m['mrr10']:.4f}",
            flush=True,
        )
    print(f"Graph triggered on {graph_triggered}/50 queries. Saved -> {out_report} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
