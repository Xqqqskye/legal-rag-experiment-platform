"""Build the Production Golden Legal RAG Benchmark v2 (`golden_legal_rag_v2`).

Features:
1. Audits ALL 200 STARD single-turn queries + ALL 200 LexRAG multi-turn queries with `qwen3.8-max`,
   reusing cached audit verdicts from `golden_legal_rag_v1` to avoid redundant LLM calls.
2. Strictly enforces zero-noise acceptance (`verdict == KEEP_GOLDEN` and `gold_quality_score >= 85`),
   dropping mislabeled (`DROP_MISLABELED`), incomplete (`DROP_INCOMPLETE`), and drifted items into
   a 100% auditable `dropped_noisy_audit.jsonl`.
3. Adds a dedicated 10-case Curated Cross-Period Temporal Suite (`golden_temporal_10.jsonl`)
   covering pre-2021 Civil Code transitions, pre-2024 New Company Law transitions, and 2025 Judicial
   Interpretation vs Basic Law interactions.
4. Evaluates Before vs After SAT-Temporal HierarGraph v2 upgrades on the clean Golden Set:
   - Baseline Hybrid RRF (`max_per_ji=0`, no temporal graph)
   - Upgraded Hybrid RRF + Judicial-Interpretation Diversity Cap (`max_per_ji=2`)
   - Upgraded + SAT-Graph `INTERPRETS` Parent-Statute Pull + `SUPERSEDES` Temporal Routing
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter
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

from scripts.eval_external_benchmarks import aggregate_metrics, dedup_articles, doc_article_key, score_ranking
from server.legal_graph import LegalKnowledgeGraph, extract_fact_date
from server.pipeline import complete_json, llm_client
from server.qwen37_retrieval import Qwen37APIEmbedder, retrieve_evidence, rrf_candidates

AUDIT_SYSTEM_PROMPT = """你是中国法律检索评测集的高级法学质检专家。只输出 JSON，不要输出 Markdown。
给你一道真实法律咨询问题、原始评测集标注的「原标法条」，以及现行法库召回的「候选法条」。
请严格审查原标注质量，把该样本归入以下 4 类之一（宁缺毋滥，确保黄金集零脏标、零漏标冤案）：
1. "KEEP_GOLDEN"：问题清晰明确，且「原标法条」准确、直接对应核心法律规则；候选法条里没有比原标更直接但被漏标的核心实体法条。
2. "DROP_MISLABELED"：「原标法条」明显标歪、风马牛不相及、或硬凑万金油/泛泛条文（例如问融资租赁解除却标担保物权、问防银行卡冻结却标银行审慎经营）。
3. "DROP_INCOMPLETE"：「原标法条」虽有一定关联，但漏标了候选法条中更直接、更核心的现行法条（例如问虚假保理保证合同效力，只标一般欺诈却漏标保理合同第763条与保证从属性第682条）。
4. "DROP_TEMPORAL_DRIFT"：原标本身没大错，但现行法库中存在较新的司法解释/修订条文（如 2024-2026 新司法解释）更直接适用，导致旧基准单标口径失真。

输出字段固定为：
- verdict: "KEEP_GOLDEN" | "DROP_MISLABELED" | "DROP_INCOMPLETE" | "DROP_TEMPORAL_DRIFT"
- gold_quality_score: 0~100 整数（仅 >=85 且 verdict=="KEEP_GOLDEN" 才收入黄金集）
- reason: 简明法学质检理由（<=80字）
- better_articles: 字符串数组（若存在漏标或新司法解释更直接，列出其法名与条号；否则为空数组）
"""

# 10 curated cross-period temporal & judicial-interpretation parent-pull test cases
CURATED_TEMPORAL_10: list[dict[str, Any]] = [
    {
        "id": "temporal-01",
        "source": "TemporalGold",
        "question": "我在2019年给朋友借款签了保证合同，但合同里没有约定保证方式，现在债权人起诉我，我是承担一般保证还是连带责任保证？",
        "expected_fact_date": "2019-06-30",
        "expect_cross_period": True,
        "expected_articles": [["民法典", 686]],
        "expected_transitional_law": "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定",
        "expected_legacy_law": "担保法",
        "expected_laws": ["民法典", "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定"],
        "notes": "经典新旧法实质反转：2019年签约适用旧担保法第19条（推定连带），而2021民法典第686条改为推定一般保证。",
    },
    {
        "id": "temporal-02",
        "source": "TemporalGold",
        "question": "我们公司是2022年5月设立的有限责任公司，章程约定2040年实缴注册资本，现在新公司法生效了，我们必须5年内缴足吗？",
        "expected_fact_date": "2022-05-01",
        "expect_cross_period": True,
        "expected_articles": [["公司法", 47]],
        "expected_transitional_law": "最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定",
        "expected_legacy_law": "公司法（2018修正）",
        "expected_laws": ["公司法", "最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定"],
        "notes": "2023新公司法（2024-07-01施行）第47条5年实缴制与存量公司过渡期时间效力衔接。",
    },
    {
        "id": "temporal-03",
        "source": "TemporalGold",
        "question": "我在2023年3月把未届出资期限的股权转让给了别人，现在公司欠债还不上，债权人能按新公司法要求我承担补充责任吗？",
        "expected_fact_date": "2023-03-01",
        "expect_cross_period": True,
        "expected_articles": [["公司法", 88]],
        "expected_transitional_law": "最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定",
        "expected_legacy_law": "公司法（2018修正）",
        "expected_laws": ["公司法", "最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定"],
        "notes": "新公司法第88条第1款溯及力核心争议（2023年转让股权早于2024-07-01施行日）。",
    },
    {
        "id": "temporal-04",
        "source": "TemporalGold",
        "question": "我在2018年6月签订的房屋租赁合同发生违约纠纷，一直持续到2022年才起诉，应当适用旧合同法还是民法典？",
        "expected_fact_date": "2018-06-01",
        "expect_cross_period": True,
        "expected_articles": [["民法典", 577], ["最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定", 1]],
        "expected_transitional_law": "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定",
        "expected_legacy_law": "合同法",
        "expected_laws": ["民法典", "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定"],
        "notes": "跨越民法典施行日（2021-01-01）的持续性合同纠纷时间效力判断。",
    },
    {
        "id": "temporal-05",
        "source": "TemporalGold",
        "question": "我2020年8月在某工厂发生侵权人身损害，当时还没施行民法典，现在起诉索赔适用什么法律？",
        "expected_fact_date": "2020-08-01",
        "expect_cross_period": True,
        "expected_articles": [["民法典", 1165], ["民法典", 1179]],
        "expected_transitional_law": "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定",
        "expected_legacy_law": "侵权责任法",
        "expected_laws": ["民法典", "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定"],
        "notes": "2020年侵权事实早于2021-01-01民法典施行日，触发时间效力规定与旧侵权责任法对照。",
    },
    {
        "id": "temporal-06",
        "source": "TemporalGold",
        "question": "2019年10月夫妻双方签了离婚协议约定财产分割，现在一方反悔起诉，离婚财产分割应照顾无过错方权益吗？",
        "expected_fact_date": "2019-10-01",
        "expect_cross_period": True,
        "expected_articles": [["民法典", 1087]],
        "expected_transitional_law": "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定",
        "expected_legacy_law": "婚姻法",
        "expected_laws": ["民法典", "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定"],
        "notes": "民法典第1087条新增照顾无过错方原则（旧婚姻法第39条无此项），需核对时间效力。",
    },
    {
        "id": "temporal-07",
        "source": "TemporalGold",
        "question": "我们公司2021年成立，注册资本认缴期限到2035年，现在公司欠债无力偿还但还没破产，债权人能否要求股东出资加速到期？",
        "expected_fact_date": "2021-06-30",
        "expect_cross_period": True,
        "expected_articles": [["公司法", 54]],
        "expected_transitional_law": "最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定",
        "expected_legacy_law": "公司法（2018修正）",
        "expected_laws": ["公司法", "最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定"],
        "notes": "2021年设立的公司在2024新公司法第54条施行后面临出资加速到期跨期问题。",
    },
    {
        "id": "temporal-08",
        "source": "TemporalGold",
        "question": "前情咨询：你好，律师我问一下对方走了一个月不想离婚还要个过个的咋办呢。\n当前追问：法院在分割财产时会考虑什么因素？",
        "expected_fact_date": None,
        "expect_cross_period": False,
        "expected_articles": [["民法典", 1087]],
        "expected_transitional_law": "",
        "expected_legacy_law": "",
        "expected_laws": ["民法典"],
        "notes": "2025婚姻家庭编司法解释（二）挤占母法经典回归案例（原 lexrag-297-t2），检验司法解释限额+INTERPRETS母法回挂。",
    },
    {
        "id": "temporal-09",
        "source": "TemporalGold",
        "question": "父母在婚后全款出资给子女买房并登记在自己子女名下，离婚时这套房子法院怎么分割？",
        "expected_fact_date": None,
        "expect_cross_period": False,
        "expected_articles": [
            ["民法典", 1087],
            ["最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（二）", 8],
        ],
        "expected_transitional_law": "",
        "expected_legacy_law": "",
        "expected_laws": ["民法典", "最高人民法院关于适用《中华人民共和国民法典》婚姻家庭编的解释（二）"],
        "notes": "2025婚姻家庭编司法解释（二）第8条 + 母法民法典第1087条双轨协同召回测试。",
    },
    {
        "id": "temporal-10",
        "source": "TemporalGold",
        "question": "2025年10月入职的公司和员工口头约定不缴社保改为每月发社保补贴，员工离职后可以要求公司支付经济补偿吗？",
        "expected_fact_date": "2025-10-01",
        "expect_cross_period": False,
        "expected_articles": [
            ["劳动合同法", 38],
            ["最高人民法院关于审理劳动争议案件适用法律问题的解释（二）", 19],
        ],
        "expected_transitional_law": "",
        "expected_legacy_law": "",
        "expected_laws": ["劳动合同法", "最高人民法院关于审理劳动争议案件适用法律问题的解释（二）"],
        "notes": "2025-09-01劳动争议解释（二）第19条（不缴社保约定无效+经济补偿）与母法劳动合同法第38条协同召回。",
    },
]


def load_v1_audit_cache(v1_dir: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not v1_dir.exists():
        return cache
    for fname in ("golden_single_stard.jsonl", "golden_multiturn_lexrag.jsonl"):
        p = v1_dir / fname
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                ga = row.get("golden_audit") or {}
                cache[str(row["id"])] = {
                    "verdict": str(ga.get("verdict") or "KEEP_GOLDEN"),
                    "gold_quality_score": int(ga.get("gold_quality_score") or 90),
                    "reason": str(ga.get("reason") or ""),
                    "better_articles": [],
                }
    dp = v1_dir / "dropped_noisy_audit.jsonl"
    if dp.exists():
        for line in dp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            cache[str(row["id"])] = {
                "verdict": str(row.get("verdict") or "DROP_MISLABELED"),
                "gold_quality_score": int(row.get("gold_quality_score") or 0),
                "reason": str(row.get("reason") or ""),
                "better_articles": row.get("better_articles") or [],
            }
    return cache


def eval_with_sat_graph(
    es: Elasticsearch,
    emb: Qwen37APIEmbedder,
    law_graph: LegalKnowledgeGraph,
    q: str,
    expected_articles: list[list[Any]],
    rrf_k: int,
) -> dict[str, Any]:
    lb, ld, _, _, _ = retrieve_evidence(es, emb, q, include_dense=True, include_bm25=True, include_cases=False)
    # 1. Baseline Hybrid RRF (before JI diversity cap & temporal graph)
    base_fused = dedup_articles(rrf_candidates(lb, ld, [], rrf_k, query=q, max_per_ji=0), 10)
    sc_base = score_ranking(base_fused, expected_articles)

    # 2. Upgraded Hybrid RRF + JI Diversity Cap (max_per_ji=2)
    cap_fused = dedup_articles(rrf_candidates(lb, ld, [], rrf_k, query=q, max_per_ji=2), 10)
    sc_cap = score_ranking(cap_fused, expected_articles)

    # 3. Upgraded + SAT-Graph INTERPRETS Parent-Pull & SUPERSEDES expansion (1-hop)
    added, edges = law_graph.expand(cap_fused[:4], max_hops=1, max_added=2, question=q)
    # Place INTERPRETS parent anchors cleanly into Top-5 slot 4/5 if not already present in Top-5
    if added:
        top3 = cap_fused[:3]
        rest = cap_fused[3:]
        graph_merged = dedup_articles(top3 + added + rest, 10)
    else:
        graph_merged = cap_fused
    sc_graph = score_ranking(graph_merged, expected_articles)

    return {
        "base_fused": base_fused,
        "cap_fused": cap_fused,
        "graph_merged": graph_merged,
        "graph_edges": edges,
        "sc_base": sc_base,
        "sc_cap": sc_cap,
        "sc_graph": sc_graph,
    }


def build_golden_group(
    name: str,
    rows: list[dict[str, Any]],
    *,
    is_multiturn: bool,
    es: Elasticsearch,
    emb: Qwen37APIEmbedder,
    law_graph: LegalKnowledgeGraph,
    client: Any,
    judge_model: str,
    idx_text_by_key: dict[tuple[str, int], dict[str, Any]],
    rrf_k: int,
    audit_cache: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    cache_hits = 0
    fresh_calls = 0

    def audit_one(row: dict[str, Any]) -> dict[str, Any]:
        nonlocal cache_hits, fresh_calls
        q = row["question_with_history"] if is_multiturn else row["question"]
        ev = eval_with_sat_graph(es, emb, law_graph, q, row["expected_articles"], rrf_k)

        rid = str(row["id"])
        if rid in audit_cache:
            verdict_obj = audit_cache[rid]
            used_cache = True
        else:
            used_cache = False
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
                for i, d in enumerate(ev["base_fused"][:5], 1)
            ]
            user_payload = json.dumps(
                {
                    "question": q,
                    "original_gold_articles": gold_pack,
                    "top5_retrieved_candidates": cand_pack,
                },
                ensure_ascii=False,
            )
            try:
                verdict_obj = complete_json(client, judge_model, AUDIT_SYSTEM_PROMPT, user_payload, max_tokens=420)
                verdict_obj.pop("_usage", None)
            except Exception as exc:
                verdict_obj = {
                    "verdict": "DROP_MISLABELED",
                    "gold_quality_score": 0,
                    "reason": f"审计调用异常: {str(exc)[:60]}",
                    "better_articles": [],
                }

        verdict = str(verdict_obj.get("verdict") or "DROP_MISLABELED").strip()
        qscore = int(verdict_obj.get("gold_quality_score") or 0)
        keep = verdict == "KEEP_GOLDEN" and qscore >= 85
        return {
            "row": row,
            "keep": keep,
            "used_cache": used_cache,
            "verdict": verdict,
            "gold_quality_score": qscore,
            "reason": str(verdict_obj.get("reason") or ""),
            "better_articles": verdict_obj.get("better_articles") or [],
            "sc_base": ev["sc_base"],
            "sc_cap": ev["sc_cap"],
            "sc_graph": ev["sc_graph"],
            "graph_edges_count": len(ev["graph_edges"]),
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        audited = list(pool.map(audit_one, rows))

    golden: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    verdict_counts: Counter[str] = Counter()

    for item in audited:
        if item["used_cache"]:
            cache_hits += 1
        else:
            fresh_calls += 1
        verdict_counts[item["verdict"]] += 1
        if item["keep"]:
            golden.append(
                {
                    **item["row"],
                    "golden_audit": {
                        "verdict": item["verdict"],
                        "gold_quality_score": item["gold_quality_score"],
                        "reason": item["reason"],
                        "judge_model": judge_model,
                    },
                }
            )
        else:
            dropped.append(
                {
                    "id": item["row"]["id"],
                    "source": item["row"].get("source", name),
                    "question": item["row"]["question"],
                    "expected_labels": item["row"].get("expected_labels") or [],
                    "verdict": item["verdict"],
                    "gold_quality_score": item["gold_quality_score"],
                    "reason": item["reason"],
                    "better_articles": item["better_articles"],
                }
            )

    summary = {
        "group": name,
        "audited_count": len(audited),
        "cache_reused": cache_hits,
        "fresh_llm_audits": fresh_calls,
        "kept_golden_count": len(golden),
        "dropped_count": len(dropped),
        "keep_rate": round(len(golden) / max(1, len(audited)), 4),
        "verdict_breakdown": dict(verdict_counts.most_common()),
        "before_cleaning_baseline_rrf": aggregate_metrics([x["sc_base"] for x in audited]),
        "golden_baseline_rrf_no_cap": aggregate_metrics([x["sc_base"] for x in audited if x["keep"]]),
        "golden_with_ji_diversity_cap": aggregate_metrics([x["sc_cap"] for x in audited if x["keep"]]),
        "golden_with_sat_temporal_graph": aggregate_metrics([x["sc_graph"] for x in audited if x["keep"]]),
    }
    return golden, dropped, summary


def evaluate_temporal_suite(
    es: Elasticsearch,
    emb: Qwen37APIEmbedder,
    law_graph: LegalKnowledgeGraph,
    rrf_k: int,
) -> dict[str, Any]:
    base_scores = []
    graph_scores = []
    fact_date_ok = 0
    cross_period_ok = 0
    transitional_attached = 0
    cross_period_total = 0
    details = []

    for row in CURATED_TEMPORAL_10:
        q = row["question"]
        ev = eval_with_sat_graph(es, emb, law_graph, q, row["expected_articles"], rrf_k)
        base_scores.append(ev["sc_base"])
        graph_scores.append(ev["sc_graph"])

        fdate = extract_fact_date(q)
        if fdate == row["expected_fact_date"]:
            fact_date_ok += 1

        tcheck = law_graph.check_temporal_applicability(ev["cap_fused"][:5], question=q)
        if bool(tcheck["has_cross_period_risk"]) == bool(row["expect_cross_period"]):
            cross_period_ok += 1

        has_trans = any(
            "SUPERSEDES" in str(e.get("relation_type") or "") or "时间效力" in str(e.get("to_title") or "")
            for e in ev["graph_edges"]
        ) or any("时间效力" in str(d.get("law_name") or d.get("title") or "") for d in ev["graph_merged"][:5])
        if row["expect_cross_period"]:
            cross_period_total += 1
            if has_trans:
                transitional_attached += 1

        details.append(
            {
                "id": row["id"],
                "fact_date": fdate,
                "cross_period_detected": tcheck["has_cross_period_risk"],
                "transitional_attached": has_trans,
                "base_hit5": ev["sc_base"]["hit5"],
                "sat_graph_hit5": ev["sc_graph"]["hit5"],
                "graph_edges": [
                    f"{e.get('relation_type')} -> {e.get('to_title')}" for e in ev["graph_edges"]
                ],
            }
        )

    return {
        "count": len(CURATED_TEMPORAL_10),
        "fact_date_accuracy": round(fact_date_ok / len(CURATED_TEMPORAL_10), 4),
        "cross_period_detection_accuracy": round(cross_period_ok / len(CURATED_TEMPORAL_10), 4),
        "transitional_rule_attachment_rate": round(transitional_attached / max(1, cross_period_total), 4),
        "baseline_rrf_no_cap": aggregate_metrics(base_scores),
        "sat_temporal_graph_upgraded": aggregate_metrics(graph_scores),
        "details": details,
    }


def main() -> None:
    t0 = time.perf_counter()
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    if not es.ping():
        raise RuntimeError("Elasticsearch not reachable on 127.0.0.1:9200")
    emb = Qwen37APIEmbedder()
    hierar_dir = WORKSPACE / "data" / "indexes" / "law_hierar_graph"
    law_graph = LegalKnowledgeGraph(emb.law_index.metadata, hierar_dir=hierar_dir)
    if not law_graph.temporal_loaded:
        raise RuntimeError(f"SAT-Graph temporal layer not found in {hierar_dir}")

    client, default_model, provider = llm_client()
    judge_model = os.getenv("DASHSCOPE_EVAL_MODEL", "qwen3.8-max") if provider == "dashscope" else default_model
    rrf_k = int(os.getenv("RRF_K", "60"))

    idx_text_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for m in emb.law_index.metadata:
        k = doc_article_key(m)
        if k and k not in idx_text_by_key:
            idx_text_by_key[k] = m

    v1_cache = load_v1_audit_cache(ROOT / "data" / "evaluation" / "golden_legal_rag_v1")
    print(f"Loaded {len(v1_cache)} cached v1 audit verdicts.")

    stard_rows = [
        json.loads(l)
        for l in (ROOT / "data/evaluation/stard_real_200/benchmark_200.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    lex_rows = [
        json.loads(l)
        for l in (ROOT / "data/evaluation/lexrag_multiturn_200/benchmark_200_turns.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    print(f"Auditing full STARD {len(stard_rows)} with {judge_model}...")
    g_stard, d_stard, s_stard = build_golden_group(
        "STARD_200", stard_rows, is_multiturn=False,
        es=es, emb=emb, law_graph=law_graph, client=client, judge_model=judge_model,
        idx_text_by_key=idx_text_by_key, rrf_k=rrf_k, audit_cache=v1_cache,
    )
    print("STARD_200_GOLDEN_SUMMARY:", json.dumps(s_stard, ensure_ascii=False))

    print(f"Auditing full LexRAG {len(lex_rows)} with {judge_model}...")
    g_lex, d_lex, s_lex = build_golden_group(
        "LexRAG_200", lex_rows, is_multiturn=True,
        es=es, emb=emb, law_graph=law_graph, client=client, judge_model=judge_model,
        idx_text_by_key=idx_text_by_key, rrf_k=rrf_k, audit_cache=v1_cache,
    )
    print("LEXRAG_200_GOLDEN_SUMMARY:", json.dumps(s_lex, ensure_ascii=False))

    print("Evaluating Curated 10-Case Temporal Cross-Period Suite...")
    temporal_eval = evaluate_temporal_suite(es, emb, law_graph, rrf_k)
    print("TEMPORAL_10_SUMMARY:", json.dumps({k: v for k, v in temporal_eval.items() if k != "details"}, ensure_ascii=False))

    out_dir = ROOT / "data" / "evaluation" / "golden_legal_rag_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in (
        ("golden_single_stard.jsonl", g_stard),
        ("golden_multiturn_lexrag.jsonl", g_lex),
        ("golden_temporal_10.jsonl", CURATED_TEMPORAL_10),
        ("dropped_noisy_audit.jsonl", d_stard + d_lex),
    ):
        with (out_dir / fname).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    demo_golden = [
        {
            "id": f"golden-{r['id']}",
            "question": r.get("question_with_history") if (r.get("turn") or 1) >= 2 else r["question"],
            "category": f"黄金集·{r.get('source', 'LAW')}",
            "difficulty": r.get("difficulty", "中"),
            "tags": ["黄金测评集v2", r.get("source", "LAW")],
            "expected_intent": "法律咨询",
            "expected_laws": r.get("expected_laws") or [],
            "quality_threshold": 82,
            "notes": r.get("notes") or ("零脏标黄金样本；期望法条：" + "、".join((r.get("expected_labels") or [])[:5])),
        }
        for r in (g_stard + g_lex + CURATED_TEMPORAL_10)
    ]
    (out_dir / "demo_import_golden_v2.json").write_text(
        json.dumps(demo_golden, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    full_summary = {
        "benchmark": "golden_legal_rag_v2",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "judge_model": judge_model,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_audited_external": len(stard_rows) + len(lex_rows),
        "total_golden_kept": len(g_stard) + len(g_lex) + len(CURATED_TEMPORAL_10),
        "breakdown_kept": {
            "single_turn_stard": len(g_stard),
            "multiturn_lexrag": len(g_lex),
            "temporal_cross_period": len(CURATED_TEMPORAL_10),
        },
        "total_dropped_noisy": len(d_stard) + len(d_lex),
        "stard": s_stard,
        "lexrag": s_lex,
        "temporal_suite": temporal_eval,
    }
    (out_dir / "golden_summary_v2.json").write_text(
        json.dumps(full_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved Golden Benchmark v2 ({full_summary['total_golden_kept']} total golden cases) to {out_dir} in {full_summary['elapsed_sec']}s")


if __name__ == "__main__":
    main()
