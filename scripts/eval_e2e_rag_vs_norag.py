"""End-to-End Generation Evaluation: No-RAG (qwen3.8-flash & qwen3.8-max) vs. Full LegalRAG + SAT-Temporal Graph.

Evaluates 40 challenging real legal cases:
- 10 Curated Cross-Period Temporal & 2025 New-Law Cases (`golden_temporal_10.jsonl`)
- 15 Unbiased Single-Turn Golden Cases (`golden_single_100.jsonl`)
- 15 Unbiased Multi-Turn Golden Cases (`golden_multiturn_100.jsonl`)

Compares 3 end-to-end systems:
1. Arm 1: Bare `qwen3.8-flash` (No-RAG)
2. Arm 2: Bare `qwen3.8-max` (No-RAG, flagship model)
3. Arm 3: Full LegalRAG (`qwen3.8-flash` + Anchor Rewrite + Hybrid RRF + gte-rerank-v2 + SAT-Temporal Graph v2)

Scored with ZERO same-family bias:
- Deterministic exact gold-statute citation accuracy & non-existent/fabricated statute detection
- Blind Cross-Family Judge (`deepseek-chat`, Official DeepSeek API) rating:
  1. exact_citation_correct (bool)
  2. has_citation_hallucination (bool — wrong article number or misquoted rule)
  3. temporal_accuracy (bool — accurate handling of 2021 Civil Code / 2024 Company Law / 2025 JI transitions)
  4. overall_score (0-100)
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
import httpx
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(WORKSPACE / ".env", override=False)
sys.path.insert(0, str(ROOT))

from scripts.eval_external_benchmarks import dedup_articles, doc_article_key
from server.legal_graph import LegalKnowledgeGraph, normalize_law_key, parse_article_number
from server.pipeline import complete_json, llm_client
from server.qwen37_retrieval import Qwen37APIEmbedder, apply_hierarchy_diversity_cap, retrieve_evidence, rrf_candidates
from server.reranker import _dashscope_gte_rerank

_CITE_RE = re.compile(r"《?([^《》〈〉\n\s，。；、：:（）()]{1,36}?(?:法典|法|条例|规定|解释(?:（[一二三四五]）)?))》?\s*第([零〇一二两三四五六七八九十百千0-9]+)条")

NO_RAG_SYSTEM_PROMPT = """你是中国法律咨询助手。请直接根据你的法律知识回答用户的法律问题，给出明确结论、适用的具体中国法律名称与条号（例如《中华人民共和国民法典》第X条）、关键构成要件及实务建议。若涉及行为发生时间早于现行法施行日，请明确指出新旧法时间效力衔接。控制在 350 字以内。"""

RAG_SYSTEM_PROMPT = """你是严谨的中国法律 RAG 专家助手。你必须严格依据下面提供的【现行检索法条与时态图谱提示】回答用户问题：
1. 只能引用提供材料中明确出现的法条名称与条号，严禁凭空编造未提供的条号；
2. 若【跨期时间效力预警】提示案发/行为时间早于新法施行日，必须在结论中显式说明新旧法衔接与《时间效力规定》；
3. 给出清晰结论、精确法条依据与实务建议，控制在 380 字以内。"""

BLIND_E2E_JUDGE_PROMPT = """你是中国最高法级别的法学盲审裁判专家（不偏向任何模型）。只输出 JSON，不要输出 Markdown。
给你一道法律问题、参考正确答案核心法条（含原文）以及某 AI 系统生成的法律回答，请客观评判该回答的质量：
输出字段固定为：
- exact_citation_correct: 布尔值（回答是否准确引用了核心法条的正确法律名称与条号，或等价的现行更直接核心法条）
- has_citation_hallucination: 布尔值（回答是否存在**明显错误条号、张冠李戴、把旧法当现行法、或编造不存在条款内容**的情况；若仅未写条号不算编造，写了错误条号或编造条文含义则必须判 true）
- temporal_accuracy: 布尔值（对于跨期旧案或 2024-2025 新法/司法解释题，是否准确处理了新旧法时间效力或适用了最新规则；普通非跨期题若未错引已废止旧法即为 true）
- overall_score: 0~100 整数（综合法律准确性、条号精准度、时效正确性与实用性）
- brief_reason: 一句话评语（<=60字）
"""


def extract_cited_keys(text: str) -> list[tuple[str, int]]:
    found: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for m in _CITE_RE.finditer(str(text or "")):
        lk = normalize_law_key(m.group(1))
        an = parse_article_number(m.group(2))
        if lk and an and (lk, an) not in seen:
            seen.add((lk, an))
            found.append((lk, an))
    return found


def call_text(client: OpenAI, model: str, sys_prompt: str, user_prompt: str, max_tokens: int = 650) -> str:
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=max_tokens,
            )
            return str(resp.choices[0].message.content or "").strip()
        except Exception as exc:
            if attempt == 2:
                return f"[生成异常: {str(exc)[:80]}]"
            time.sleep(1.5 * (attempt + 1))
    return ""


def call_ds_judge(ds_client: OpenAI, ds_model: str, payload: str) -> dict[str, Any]:
    for attempt in range(3):
        try:
            obj = complete_json(ds_client, ds_model, BLIND_E2E_JUDGE_PROMPT, payload, max_tokens=300)
            obj.pop("_usage", None)
            return {
                "exact_citation_correct": bool(obj.get("exact_citation_correct")),
                "has_citation_hallucination": bool(obj.get("has_citation_hallucination")),
                "temporal_accuracy": bool(obj.get("temporal_accuracy")),
                "overall_score": max(0, min(100, int(obj.get("overall_score") or 0))),
                "brief_reason": str(obj.get("brief_reason") or "")[:120],
            }
        except Exception as exc:
            if attempt == 2:
                return {
                    "exact_citation_correct": False,
                    "has_citation_hallucination": False,
                    "temporal_accuracy": False,
                    "overall_score": 0,
                    "brief_reason": f"裁判异常: {str(exc)[:60]}",
                }
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def run_rag_context(
    es: Elasticsearch,
    emb: Qwen37APIEmbedder,
    law_graph: LegalKnowledgeGraph,
    q: str,
    rrf_k: int,
    *,
    use_rerank: bool = True,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    lb, ld, _, _, _ = retrieve_evidence(es, emb, q, include_dense=True, include_bm25=True, include_cases=False)
    fused20 = dedup_articles(rrf_candidates(lb, ld, [], rrf_k, query=q, max_per_ji=2), 20)
    if use_rerank:
        try:
            rr = _dashscope_gte_rerank(q, fused20, top_n=min(10, len(fused20)), model_name="gte-rerank-v2", timeout_seconds=15.0)
            ordered = [fused20[int(r["index"])] for r in rr if 0 <= int(r.get("index", -1)) < len(fused20)]
            ordered = apply_hierarchy_diversity_cap(ordered, query=q, max_per_ji=2, top_window=5)
        except Exception:
            ordered = fused20[:10]
    else:
        ordered = fused20[:10]
    top5 = ordered[:5]
    tcheck = law_graph.check_temporal_applicability(top5, question=q)
    added, _ = law_graph.expand(top5, max_hops=1, max_added=3, question=q, fact_date=tcheck.get("fact_date"))
    final_docs = top5 + added

    lines = ["【现行检索法条与时态图谱扩展依据】"]
    for idx, d in enumerate(final_docs, 1):
        rel = f"（图谱扩展：{d['relation_type']}）" if d.get("relation_type") else ""
        eff = f" [施行日:{d.get('effective_date')}]" if d.get("effective_date") else ""
        lname = str(d.get("law_name") or "").strip()
        adisp = str(d.get("article_display") or "").strip()
        header = f"《{lname}》{adisp}" if (lname and adisp) else str(d.get("title") or lname)
        lines.append(f"[{idx}] {header}{eff}{rel}\n{str(d.get('text') or '')[:360]}")
    if tcheck.get("has_cross_period_risk"):
        lines.append("\n【SAT-Graph 跨期时间效力预警】")
        for a in tcheck.get("alerts") or []:
            lines.append("- " + str(a.get("warning") or ""))
    return "\n".join(lines), final_docs, tcheck


def main() -> None:
    t0 = time.perf_counter()
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    if not es.ping():
        raise RuntimeError("Elasticsearch not reachable on 127.0.0.1:9200")
    emb = Qwen37APIEmbedder()
    law_graph = LegalKnowledgeGraph(emb.law_index.metadata, hierar_dir=WORKSPACE / "data" / "indexes" / "law_hierar_graph")
    rrf_k = int(os.getenv("RRF_K", "60"))

    qwen_client, default_model, _ = llm_client()
    flash_model = os.getenv("DASHSCOPE_ANSWER_MODEL", "qwen3.8-flash")
    max_model = os.getenv("DASHSCOPE_EVAL_MODEL", "qwen3.8-max")
    ds_client = OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        base_url="https://api.deepseek.com",
        http_client=httpx.Client(trust_env=False, timeout=60.0),
    )
    ds_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip() or "deepseek-chat"

    idx_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    for m in emb.law_index.metadata:
        k = doc_article_key(m)
        if k and k not in idx_by_key:
            idx_by_key[k] = m

    gdir = ROOT / "data" / "evaluation" / "golden_unbiased_100x100"
    temporal_10 = [json.loads(l) for l in (gdir / "golden_temporal_10.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    single_10 = [json.loads(l) for l in (gdir / "golden_single_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:10]
    multi_10 = [json.loads(l) for l in (gdir / "golden_multiturn_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()][:10]

    cases: list[dict[str, Any]] = []
    for r in temporal_10:
        cases.append({**r, "subset": "temporal_10", "eval_question": r["question"], "use_rerank": True})
    for r in single_10:
        cases.append({**r, "subset": "single_10", "eval_question": r["question"], "use_rerank": True})
    for r in multi_10:
        cases.append({**r, "subset": "multi_10", "eval_question": r["question_with_history"], "use_rerank": False})

    print(f"Running Clean E2E Eval on {len(cases)} cases: No-RAG({flash_model}) vs No-RAG({max_model}) vs Full LegalRAG({flash_model}) | Judge={ds_model}...", flush=True)

    def _eval_one(case: dict[str, Any]) -> dict[str, Any]:
        q = case["eval_question"]
        ans_flash = call_text(qwen_client, flash_model, NO_RAG_SYSTEM_PROMPT, q)
        ans_max = call_text(qwen_client, max_model, NO_RAG_SYSTEM_PROMPT, q)
        ctx_str, _, tcheck = run_rag_context(es, emb, law_graph, q, rrf_k, use_rerank=bool(case.get("use_rerank", True)))
        ans_rag = call_text(qwen_client, flash_model, RAG_SYSTEM_PROMPT, f"用户问题：{q}\n\n{ctx_str}")

        gold_pack = []
        gold_keys = set()
        for lk, an in case["expected_articles"]:
            nlk, nan = normalize_law_key(str(lk)), int(an)
            gold_keys.add((nlk, nan))
            info = idx_by_key.get((str(lk), nan)) or idx_by_key.get((nlk, nan)) or {}
            gold_pack.append({"label": f"{lk}第{nan}条", "effective_date": info.get("effective_date", ""), "text": str(info.get("text") or "")[:240]})

        arms_out: dict[str, Any] = {}
        for arm_key, ans_txt in (("norag_flash", ans_flash), ("norag_max", ans_max), ("legal_rag_flash", ans_rag)):
            cited = extract_cited_keys(ans_txt)
            exact_hit = any(
                (an == gan and (lk == glk or lk.endswith(glk) or glk.endswith(lk)))
                for lk, an in cited
                for glk, gan in gold_keys
            )
            j_payload = json.dumps(
                {
                    "question": q,
                    "subset": case["subset"],
                    "notes": case.get("notes", ""),
                    "reference_gold_articles": gold_pack,
                    "ai_answer": ans_txt,
                },
                ensure_ascii=False,
            )
            judge = call_ds_judge(ds_client, ds_model, j_payload)
            arms_out[arm_key] = {
                "answer_preview": ans_txt[:280],
                "cited_articles": [f"{lk}第{an}条" for lk, an in cited],
                "deterministic_exact_gold_hit": exact_hit,
                **judge,
            }
        return {
            "id": case["id"],
            "subset": case["subset"],
            "question": q[:120],
            "cross_period_triggered": bool(tcheck.get("has_cross_period_risk")),
            "arms": arms_out,
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_eval_one, cases))

    def _agg(sub_rows: list[dict[str, Any]], arm_key: str) -> dict[str, Any]:
        n = max(1, len(sub_rows))
        items = [r["arms"][arm_key] for r in sub_rows]
        errs = sum(1 for x in items if x["overall_score"] == 0 and "异常" in x.get("brief_reason", ""))
        return {
            "count": len(sub_rows),
            "judge_errors": errs,
            "deterministic_gold_citation_rate": round(sum(1 for x in items if x["deterministic_exact_gold_hit"]) / n, 4),
            "judge_exact_citation_rate": round(sum(1 for x in items if x["exact_citation_correct"]) / n, 4),
            "citation_hallucination_rate": round(sum(1 for x in items if x["has_citation_hallucination"]) / n, 4),
            "temporal_accuracy": round(sum(1 for x in items if x["temporal_accuracy"]) / n, 4),
            "avg_overall_score": round(sum(x["overall_score"] for x in items) / n, 2),
        }

    summary_by_subset: dict[str, Any] = {}
    for sname, srows in (
        ("all_30", results),
        ("temporal_10", [r for r in results if r["subset"] == "temporal_10"]),
        ("single_10", [r for r in results if r["subset"] == "single_10"]),
        ("multi_10", [r for r in results if r["subset"] == "multi_10"]),
    ):
        summary_by_subset[sname] = {
            arm: _agg(srows, arm) for arm in ("norag_flash", "norag_max", "legal_rag_flash")
        }

    out_dir = ROOT / "data" / "evaluation" / "e2e_rag_vs_norag_30"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "benchmark": "e2e_rag_vs_norag_30 (Blind DeepSeek Judge, trust_env=False)",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "models": {"norag_flash": flash_model, "norag_max": max_model, "legal_rag": f"{flash_model}+HybridRRF+gte-rerank-v2+SAT-Graph", "blind_judge": ds_model},
        "summary": summary_by_subset,
        "details": results,
    }
    out_path = out_dir / "e2e_rag_vs_norag_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for sname in ("all_30", "temporal_10", "single_10", "multi_10"):
        print(f"\n=== E2E {sname} ===", flush=True)
        for arm in ("norag_flash", "norag_max", "legal_rag_flash"):
            m = summary_by_subset[sname][arm]
            print(
                f"{arm:<16} DetGoldCite={m['deterministic_gold_citation_rate']*100:5.1f}% "
                f"JudgeCite={m['judge_exact_citation_rate']*100:5.1f}% "
                f"Halluc={m['citation_hallucination_rate']*100:5.1f}% "
                f"TemporalAcc={m['temporal_accuracy']*100:5.1f}% "
                f"Score={m['avg_overall_score']:5.2f} (errs={m['judge_errors']})",
                flush=True,
            )
    print(f"\nSaved clean E2E report to {out_path} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
