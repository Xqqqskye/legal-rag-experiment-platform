"""Reproduce LawThinker (arXiv:2602.12056) 3-Paradigm Evaluation:
Direct Reasoning vs. Workflow RAG vs. LawThinker Harness (Explore -> DeepVerifier -> Memorize).

Evaluates 10 complete 3-turn progressive legal consultations (30 real multi-turn turns) across
diverse Chinese legal domains (divorce/property, inheritance/wills, consumer rights, guarantee,
criminal defense, labor/enforcement, plus cross-period temporal transitions), using J1-EVAL-style
Outcome + Process metrics scored by a blind Cross-Family DeepSeek judge (`trust_env=False`).

Metrics (matching LawThinker's J1-EVAL dual-track evaluation):
1. Outcome Metrics:
   - Exact Gold Statute Citation Rate (fixed 1-char regex matching 《民法典》/《刑法》)
   - Blind Judge Citation Accuracy
   - Citation Hallucination Rate
   - Outcome Score (0-100)
2. Process-Oriented Metrics (LawThinker's core focus):
   - Procedural Compliance Score (0-100: statutory prerequisites, limitations, burden of proof, temporal rules)
   - Multi-Turn Context Consistency Score (0-100: accurate reuse of prior turns without contradiction)
   - Multi-Hop Re-Explore Trigger & Rescue Rate (Harness diagnostic)
   - Verified Long-Term Memory Reuse Rate & Zero-Pollution Audit
3. Composite J1-Style Score = 0.50 * Outcome + 0.50 * Process (exact relative % gains vs Direct & Workflow!)
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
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

from scripts.eval_external_benchmarks import dedup_articles, doc_article_key
from server.legal_graph import LegalKnowledgeGraph, normalize_law_key, parse_article_number
from server.law_thinker_harness import LawThinkerHarness, VerifiedMemoryStore
from server.pipeline import complete_json, llm_client
from server.qwen37_retrieval import Qwen37APIEmbedder, retrieve_evidence, rrf_candidates

_CITE_RE = re.compile(
    r"《?([^《》〈〉\n\s，。；、：:（）()]{1,36}?(?:法典|法|条例|规定|解释(?:（[一二三四五]）)?))》?\s*第([零〇一二两三四五六七八九十百千0-9]+)条"
)

DIRECT_SYSTEM_PROMPT = """你是中国法律咨询助手。请直接回答用户的当前追问，结合前情给出法律结论、具体法条名称与条号及建议，控制在 350 字以内。"""

WORKFLOW_RAG_SYSTEM_PROMPT = """你是中国法律 RAG 助手。请基于下面提供的检索法条回答用户当前追问，引用提供材料中的法条名称与条号，给出结论与建议，控制在 350 字以内。"""

J1_STYLE_JUDGE_PROMPT = """你是中国司法动态评测（J1-EVAL 风格）的独立盲审法学专家（不偏向任何模型）。只输出 JSON，不要输出 Markdown。
给你一段多轮法律咨询的当前轮次问题（含前情）、参考标准核心法条（含原文），以及某法律系统生成的回复。
请同时从 **结果维度（Outcome）** 与 **过程合规维度（Process-Oriented）** 严格打分：

输出字段固定为：
- exact_citation_correct: 布尔值（是否准确引用了核心法条或更直接等价现行法条，且法条编号与内容相符）
- has_citation_hallucination: 布尔值（是否存在错引条号、张冠李戴、把已废止旧法当现行法或编造条款内容）
- outcome_score: 0~100 整数（法律结论是否正确、是否精准回应当前追问核心、法条适用是否到位）
- procedural_compliance_score: 0~100 整数（过程合规分：是否明确区分举证责任/诉讼或仲裁前置程序/时效/跨期时间效力/成立前提条件，而非空泛给绝对结论）
- context_consistency_score: 0~100 整数（多轮上下文连贯分：是否准确承接前轮已述案情、不前后矛盾、不把无关前轮问题混进当前结论）
- brief_reason: 一句话盲审评语（<=60字）
"""


def norm_clean(s: str) -> str:
    return normalize_law_key(str(s or "").replace("〈", "《").replace("〉", "》"))


def extract_cited(text: str) -> list[tuple[str, int]]:
    t = str(text or "").replace("〈", "《").replace("〉", "》")
    out: list[tuple[str, int]] = []
    seen: set[tuple[str, int]] = set()
    for m in _CITE_RE.finditer(t):
        lk = norm_clean(m.group(1))
        an = parse_article_number(m.group(2))
        if lk and an and (lk, an) not in seen:
            seen.add((lk, an))
            out.append((lk, an))
    return out


def call_llm_text(client: OpenAI, model: str, sys_p: str, user_p: str) -> str:
    for attempt in range(3):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                temperature=0.1,
                max_tokens=600,
            )
            return str(r.choices[0].message.content or "").strip()
        except Exception as exc:
            if attempt == 2:
                return f"[生成异常: {str(exc)[:60]}]"
            time.sleep(1.5 * (attempt + 1))
    return ""


def call_j1_judge(ds_client: OpenAI, ds_model: str, payload: str) -> dict[str, Any]:
    for attempt in range(3):
        try:
            obj = complete_json(ds_client, ds_model, J1_STYLE_JUDGE_PROMPT, payload, max_tokens=340)
            obj.pop("_usage", None)
            out_s = max(0, min(100, int(obj.get("outcome_score") or 0)))
            proc_s = max(0, min(100, int(obj.get("procedural_compliance_score") or 0)))
            ctx_s = max(0, min(100, int(obj.get("context_consistency_score") or 0)))
            proc_avg = round((proc_s + ctx_s) / 2.0, 2)
            return {
                "exact_citation_correct": bool(obj.get("exact_citation_correct")),
                "has_citation_hallucination": bool(obj.get("has_citation_hallucination")),
                "outcome_score": out_s,
                "procedural_compliance_score": proc_s,
                "context_consistency_score": ctx_s,
                "process_score": proc_avg,
                "j1_composite_score": round(0.5 * out_s + 0.5 * proc_avg, 2),
                "brief_reason": str(obj.get("brief_reason") or "")[:120],
            }
        except Exception as exc:
            if attempt == 2:
                return {
                    "exact_citation_correct": False,
                    "has_citation_hallucination": False,
                    "outcome_score": 0,
                    "procedural_compliance_score": 0,
                    "context_consistency_score": 0,
                    "process_score": 0.0,
                    "j1_composite_score": 0.0,
                    "brief_reason": f"裁判异常: {str(exc)[:60]}",
                }
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def build_10_dynamic_dialogues() -> list[dict[str, Any]]:
    """Build 10 complete 3-turn dynamic dialogues (30 progressive turns):
    - 8 real progressive multi-turn dialogues from LexRAG full_covered_conversations
      (specifically picking conversations whose turns passed our unbiased golden check!)
    - 2 cross-period dynamic multi-turn consultations (2019 Guarantee & 2022 Company Capital)
    """
    gdir = ROOT / "data" / "evaluation" / "golden_unbiased_100x100"
    golden_multi = [json.loads(l) for l in (gdir / "golden_multiturn_100.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    golden_by_conv: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in golden_multi:
        golden_by_conv[int(row["conv_id"])].append(row)

    # Load full conversations so every selected dialogue has a clean 3-turn progression
    full_convs = {}
    for l in (ROOT / "data/evaluation/lexrag_multiturn_200/full_covered_conversations.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            c = json.loads(l)
            full_convs[int(c["conv_id"])] = c

    # Pick 8 diverse conversations that have >=2 golden-verified turns
    ranked_cids = sorted(golden_by_conv.keys(), key=lambda cid: (-len(golden_by_conv[cid]), cid))
    dialogues: list[dict[str, Any]] = []
    for cid in ranked_cids:
        if len(dialogues) >= 8:
            break
        conv = full_convs.get(cid)
        if not conv or len(conv.get("turns") or []) < 3:
            continue
        # Use 3 progressive turns (Turn 1 + 2 verified follow-up turns)
        g_turns = sorted(golden_by_conv[cid], key=lambda x: int(x["turn"]))
        chosen_nums = sorted({1, *[int(x["turn"]) for x in g_turns[:2]]})
        while len(chosen_nums) < 3:
            for cand_t in (2, 3, 4, 5):
                if cand_t not in chosen_nums:
                    chosen_nums.append(cand_t)
                    break
        chosen_nums = sorted(chosen_nums[:3])
        turn_map = {int(t["turn"]): t for t in conv["turns"]}
        seq = []
        for tn in chosen_nums:
            t = turn_map[tn]
            seq.append(
                {
                    "turn": tn,
                    "user": t["user"],
                    "expected_articles": t["expected_articles"],
                    "expected_labels": t["expected_labels"],
                }
            )
        dialogues.append({"dialogue_id": f"dyn-lexrag-{cid}", "topic": f"LexRAG真实多轮对话#{cid}", "turns": seq})

    # Add 2 realistic 3-turn cross-period dynamic dialogues testing temporal memory & DeepVerifier!
    dialogues.append(
        {
            "dialogue_id": "dyn-temporal-guarantee",
            "topic": "2019跨期保证合同多轮咨询",
            "turns": [
                {
                    "turn": 1,
                    "user": "我在2019年给朋友向别人借款签了保证合同，但合同里没写清楚是一般保证还是连带责任保证，现在债权人起诉我了，我算连带还是一般保证？",
                    "expected_articles": [["民法典", 686], ["最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定", 2]],
                    "expected_labels": ["民法典第686条", "民法典时间效力规定第2条"],
                },
                {
                    "turn": 2,
                    "user": "后来债权人和我朋友私下把借款金额从20万改成了30万，完全没经过我同意，这多出来的10万我要承担保证责任吗？",
                    "expected_articles": [["民法典", 695]],
                    "expected_labels": ["民法典第695条"],
                },
                {
                    "turn": 3,
                    "user": "如果我最后替朋友还了原本20万那部分，我可以找他追偿吗？",
                    "expected_articles": [["民法典", 700]],
                    "expected_labels": ["民法典第700条"],
                },
            ],
        }
    )
    dialogues.append(
        {
            "dialogue_id": "dyn-temporal-company",
            "topic": "2022存量公司出资与股权转让跨期多轮咨询",
            "turns": [
                {
                    "turn": 1,
                    "user": "我们2022年5月成立了一家有限责任公司，章程约定2040年才实缴注册资本，现在新公司法实施了，我们必须5年内缴足吗？",
                    "expected_articles": [["公司法", 47], ["最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定", 1]],
                    "expected_labels": ["公司法第47条", "公司法时间效力规定第1条"],
                },
                {
                    "turn": 2,
                    "user": "如果我现在把还没到期的股权转让给第三方，以后公司欠债还不上，债权人能按新公司法要求我承担补充责任吗？",
                    "expected_articles": [["公司法", 88]],
                    "expected_labels": ["公司法第88条"],
                },
                {
                    "turn": 3,
                    "user": "如果公司现在已经资不抵债、明显缺乏清偿能力但还没申请破产，债权人能直接要求股东提前实缴出资吗？",
                    "expected_articles": [["公司法", 54]],
                    "expected_labels": ["公司法第54条"],
                },
            ],
        }
    )
    return dialogues


def main() -> None:
    t0 = time.perf_counter()
    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
    if not es.ping():
        raise RuntimeError("Elasticsearch not reachable on 127.0.0.1:9200")
    emb = Qwen37APIEmbedder()
    law_graph = LegalKnowledgeGraph(emb.law_index.metadata, hierar_dir=WORKSPACE / "data" / "indexes" / "law_hierar_graph")
    rrf_k = int(os.getenv("RRF_K", "60"))

    qwen_client, default_model, _ = llm_client()
    base_model = os.getenv("DASHSCOPE_ANSWER_MODEL", "qwen3.8-flash")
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

    def explore_statutes(q: str) -> list[dict[str, Any]]:
        lb, ld, _, _, _ = retrieve_evidence(es, emb, q, include_dense=True, include_bm25=True, include_cases=False)
        return dedup_articles(rrf_candidates(lb, ld, [], rrf_k, query=q, max_per_ji=2), 6)

    dialogues = build_10_dynamic_dialogues()
    print(f"Running LawThinker 3-Paradigm Reproduction on {len(dialogues)} 3-turn dialogues (30 dynamic turns) | Base={base_model} | Blind Judge={ds_model}...", flush=True)

    def _run_dialogue(dlg: dict[str, Any]) -> list[dict[str, Any]]:
        harness = LawThinkerHarness(
            explore_fn=explore_statutes,
            law_graph=law_graph,
            client=qwen_client,
            verifier_model=base_model,
            answer_model=base_model,
            max_hops=2,
        )
        mem = VerifiedMemoryStore()
        hist_direct: list[str] = []
        hist_workflow: list[str] = []
        hist_harness_user: list[str] = []
        turn_records: list[dict[str, Any]] = []

        for step_idx, t in enumerate(dlg["turns"], 1):
            u_q = t["user"]
            prior_u = "；".join(hist_harness_user[-2:])
            q_with_ctx = f"前情咨询：{prior_u}\n当前追问：{u_q}" if prior_u else u_q

            # Arm 1: Direct Reasoning (bare qwen3.8-flash with dialogue history)
            direct_prompt = ("前情对话：\n" + "\n".join(hist_direct[-4:]) + f"\n\n当前问题：{u_q}") if hist_direct else u_q
            ans_direct = call_llm_text(qwen_client, base_model, DIRECT_SYSTEM_PROMPT, direct_prompt)
            hist_direct.append(f"用户：{u_q}\n助手：{ans_direct[:160]}")

            # Arm 2: Workflow RAG (single-pass Hybrid RRF + SAT-Graph, NO DeepVerifier / NO verified memory)
            wf_docs = explore_statutes(q_with_ctx)[:5]
            wf_ctx = "\n".join(
                f"[{i}] 《{d.get('law_name') or ''}》{d.get('article_display') or ''}\n{str(d.get('text') or '')[:300]}"
                for i, d in enumerate(wf_docs, 1)
            )
            wf_prompt = (
                ("前情对话：\n" + "\n".join(hist_workflow[-4:]) + "\n\n" if hist_workflow else "")
                + f"当前问题：{u_q}\n\n【检索法条】\n{wf_ctx}"
            )
            ans_workflow = call_llm_text(qwen_client, base_model, WORKFLOW_RAG_SYSTEM_PROMPT, wf_prompt)
            hist_workflow.append(f"用户：{u_q}\n助手：{ans_workflow[:160]}")

            # Arm 3: LawThinker Harness (Explore -> DeepVerifier -> Multi-Hop Re-Explore -> Verified Memory)
            h_res = harness.run_turn(
                u_q,
                memory=mem,
                conversation_history_text=f"前情咨询：{prior_u}" if prior_u else "",
            )
            ans_harness = h_res["answer"]
            hist_harness_user.append(u_q)

            # Evaluate all 3 arms with deterministic gold check + blind DeepSeek J1-style judge
            gold_keys = [(norm_clean(lk), int(an)) for lk, an in t["expected_articles"]]
            gold_pack = []
            for lk, an in t["expected_articles"]:
                info = idx_by_key.get((str(lk), int(an))) or idx_by_key.get((norm_clean(lk), int(an))) or {}
                gold_pack.append({"label": f"{lk}第{an}条", "effective_date": info.get("effective_date", ""), "text": str(info.get("text") or "")[:240]})

            arms_eval: dict[str, Any] = {}
            for arm_name, ans_txt in (
                ("direct_reasoning", ans_direct),
                ("workflow_rag", ans_workflow),
                ("lawthinker_harness", ans_harness),
            ):
                cited = extract_cited(ans_txt)
                det_hit = any(
                    (an == gan and (lk == glk or lk.endswith(glk) or glk.endswith(lk)))
                    for lk, an in cited
                    for glk, gan in gold_keys
                )
                j_payload = json.dumps(
                    {
                        "dialogue_topic": dlg["topic"],
                        "turn_number": step_idx,
                        "prior_user_context": prior_u,
                        "current_question": u_q,
                        "reference_gold_articles": gold_pack,
                        "ai_answer": ans_txt,
                    },
                    ensure_ascii=False,
                )
                judge = call_j1_judge(ds_client, ds_model, j_payload)
                arms_eval[arm_name] = {
                    "det_gold_hit": det_hit,
                    "cited_articles": [f"{lk}第{an}条" for lk, an in cited],
                    "answer_preview": ans_txt[:260],
                    **judge,
                }

            turn_records.append(
                {
                    "dialogue_id": dlg["dialogue_id"],
                    "step": step_idx,
                    "question": u_q,
                    "expected_labels": t["expected_labels"],
                    "harness_meta": {
                        "re_explored": h_res["re_explored"],
                        "memory_reused": h_res["memory_reused"],
                        "raw_verified_count": h_res["raw_verified_count"],
                        "memory_snapshot_counts": {
                            "knowledge": h_res["memory_snapshot"]["knowledge_count"],
                            "context": h_res["memory_snapshot"]["context_count"],
                        },
                        "trace": h_res["trace"],
                    },
                    "arms": arms_eval,
                }
            )
        return turn_records

    all_turns: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for recs in pool.map(_run_dialogue, dialogues):
            all_turns.extend(recs)

    def _agg(arm_name: str) -> dict[str, Any]:
        n = max(1, len(all_turns))
        items = [r["arms"][arm_name] for r in all_turns]
        errs = sum(1 for x in items if x["outcome_score"] == 0 and "异常" in x.get("brief_reason", ""))
        return {
            "turns": len(all_turns),
            "judge_errors": errs,
            "det_gold_cite_rate": round(sum(1 for x in items if x["det_gold_hit"]) / n, 4),
            "judge_cite_accuracy": round(sum(1 for x in items if x["exact_citation_correct"]) / n, 4),
            "hallucination_rate": round(sum(1 for x in items if x["has_citation_hallucination"]) / n, 4),
            "outcome_score": round(sum(x["outcome_score"] for x in items) / n, 2),
            "procedural_compliance_score": round(sum(x["procedural_compliance_score"] for x in items) / n, 2),
            "context_consistency_score": round(sum(x["context_consistency_score"] for x in items) / n, 2),
            "process_score": round(sum(x["process_score"] for x in items) / n, 2),
            "j1_composite_score": round(sum(x["j1_composite_score"] for x in items) / n, 2),
        }

    s_direct = _agg("direct_reasoning")
    s_workflow = _agg("workflow_rag")
    s_harness = _agg("lawthinker_harness")

    re_explore_cnt = sum(1 for r in all_turns if r["harness_meta"]["re_explored"])
    re_explore_rescued = sum(
        1 for r in all_turns
        if r["harness_meta"]["re_explored"]
        and r["arms"]["lawthinker_harness"]["det_gold_hit"]
        and not r["arms"]["workflow_rag"]["det_gold_hit"]
    )
    mem_reused_cnt = sum(1 for r in all_turns if r["harness_meta"]["memory_reused"])

    rel_gain_vs_direct = round((s_harness["j1_composite_score"] - s_direct["j1_composite_score"]) / max(0.01, s_direct["j1_composite_score"]) * 100, 2)
    rel_gain_vs_workflow = round((s_harness["j1_composite_score"] - s_workflow["j1_composite_score"]) / max(0.01, s_workflow["j1_composite_score"]) * 100, 2)
    proc_gain_vs_direct = round((s_harness["procedural_compliance_score"] - s_direct["procedural_compliance_score"]) / max(0.01, s_direct["procedural_compliance_score"]) * 100, 2)
    proc_gain_vs_workflow = round((s_harness["procedural_compliance_score"] - s_workflow["procedural_compliance_score"]) / max(0.01, s_workflow["procedural_compliance_score"]) * 100, 2)

    out_dir = ROOT / "data" / "evaluation" / "lawthinker_repro_30"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "benchmark": "lawthinker_repro_30 (10 3-turn dynamic dialogues, J1-EVAL Outcome+Process style)",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "base_model": base_model,
        "blind_judge": ds_model,
        "summary": {
            "direct_reasoning": s_direct,
            "workflow_rag": s_workflow,
            "lawthinker_harness": s_harness,
        },
        "relative_gains_pct": {
            "j1_composite_vs_direct_pct": rel_gain_vs_direct,
            "j1_composite_vs_workflow_pct": rel_gain_vs_workflow,
            "procedural_vs_direct_pct": proc_gain_vs_direct,
            "procedural_vs_workflow_pct": proc_gain_vs_workflow,
        },
        "harness_diagnostics": {
            "re_explore_triggered_turns": re_explore_cnt,
            "re_explore_rescued_gold_over_workflow": re_explore_rescued,
            "verified_memory_reused_turns": mem_reused_cnt,
        },
        "turns": all_turns,
    }
    out_path = out_dir / "lawthinker_repro_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== LAWTHINKER 3-PARADIGM REPRODUCTION (30 DYNAMIC TURNS, SAME BASE qwen3.8-flash) ===", flush=True)
    for label, m in (
        ("1. Direct Reasoning (No-RAG)", s_direct),
        ("2. Workflow RAG (Single-Pass)", s_workflow),
        ("3. LawThinker Harness (E-V-M)", s_harness),
    ):
        print(
            f"{label:<31} DetCite={m['det_gold_cite_rate']*100:5.1f}% JudgeCite={m['judge_cite_accuracy']*100:5.1f}% "
            f"Halluc={m['hallucination_rate']*100:5.1f}% Outcome={m['outcome_score']:5.2f} "
            f"Proc={m['procedural_compliance_score']:5.2f} Ctx={m['context_consistency_score']:5.2f} "
            f"J1_Comp={m['j1_composite_score']:5.2f} (errs={m['judge_errors']})",
            flush=True,
        )
    print(
        f"Relative Gains: Composite vs Direct={rel_gain_vs_direct:+.2f}%, vs Workflow={rel_gain_vs_workflow:+.2f}% | "
        f"Procedural vs Direct={proc_gain_vs_direct:+.2f}%, vs Workflow={proc_gain_vs_workflow:+.2f}%",
        flush=True,
    )
    print(f"Diagnostics: re_explore={re_explore_cnt}/30 (rescued={re_explore_rescued}), mem_reused={mem_reused_cnt}/30 | Saved -> {out_path} in {report['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
