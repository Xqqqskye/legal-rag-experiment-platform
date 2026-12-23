#!/usr/bin/env python3
"""FiscalQA-CN 4-Condition Temporal RAG Evaluation Runner.

Reproduces the core experimental methodology of:
  - FiscalQA Pro (ICML AI4Law 2026, arXiv:2608.09393)
  - Asking For An Old Friend (ICAIL 2026)

Evaluates:
  - Retrieval stage (deterministic, 0 API cost):
      * Condition B (Static Active-Only RAG)
      * Condition C-prod (Pre-Retrieval Date Hard-Filter [valid_from, valid_to))
      * Condition D-graph (Date Hard-Filter + Active Transitional Rule Bridge)
  - Optional End-to-End LLM stage (`--live-llm`):
      * Condition A (Vanilla Closed-Book LLM)
      * Condition B (Static Active-Only RAG)
      * Condition C-prod (Date-Conditioned Versioned RAG)
      * Condition D-graph (Date-Conditioned + Transitional Bridge)
    Graded deterministically via Atomic Information Nuggets & Wrong-Era Traps.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.temporal_version_store import TemporalVersionStore, extract_temporal_anchor


QUESTIONS_PATH = ROOT / "data" / "benchmarks" / "fiscalqa_cn" / "questions_nuggets.jsonl"
DEFAULT_OUT_PATH = ROOT / "data" / "benchmarks" / "fiscalqa_cn" / "eval_report.json"

_NUM_UNIT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(万元|万|千元|千|元|%|年|个月|月|日|天|周岁|倍)?")
_CN_NUM_MAP = {
    "五百万": 5000000.0,
    "五十万": 500000.0,
    "六万": 60000.0,
    "三万": 30000.0,
    "五千": 5000.0,
    "三千五百": 3500.0,
    "三千五": 3500.0,
    "二千": 2000.0,
    "两千": 2000.0,
    "一千六百": 1600.0,
    "一千六": 1600.0,
}


def grade_answer_nuggets(answer_text: str, item: dict[str, Any]) -> dict[str, Any]:
    """Deterministically grade an answer using Atomic Information Nuggets and Wrong-Era Traps."""
    text = str(answer_text or "")
    nuggets = item.get("nuggets") or []
    passed = 0
    nugget_details: list[dict[str, Any]] = []

    for nug in nuggets:
        ntype = nug.get("type")
        ok = False
        if ntype in {"article_id", "value_rule"}:
            ok = bool(re.search(str(nug.get("pattern") or ""), text, flags=re.IGNORECASE | re.DOTALL))
        elif ntype == "value_numeric":
            expected = float(nug.get("expected") or 0.0)
            tol = float(nug.get("tolerance") or 0.02)
            extracted_vals: list[float] = []
            for m in _NUM_UNIT_RE.finditer(text):
                val = float(m.group(1))
                unit = m.group(2) or ""
                if unit in {"万元", "万"}:
                    val *= 10000.0
                elif unit in {"千元", "千"}:
                    val *= 1000.0
                extracted_vals.append(val)
            for cn_str, cn_val in _CN_NUM_MAP.items():
                if cn_str in text:
                    extracted_vals.append(cn_val)
            ok = any(
                abs(v - expected) <= max(1.0, abs(expected) * tol)
                for v in extracted_vals
            )
        if ok:
            passed += 1
        nugget_details.append({"type": ntype, "passed": ok})

    traps_triggered: list[str] = []
    for trap in item.get("wrong_era_traps") or []:
        if re.search(str(trap.get("pattern") or ""), text, flags=re.IGNORECASE | re.DOTALL):
            traps_triggered.append(str(trap.get("name") or "trap"))

    nugget_score = round(passed / max(1, len(nuggets)), 4) if nuggets else 1.0
    return {
        "nugget_score": nugget_score,
        "nuggets_passed": passed,
        "nuggets_total": len(nuggets),
        "all_nuggets_passed": passed == len(nuggets),
        "wrong_era_trap_triggered": bool(traps_triggered),
        "traps_triggered": traps_triggered,
        "details": nugget_details,
    }


def evaluate_retrieval(store: TemporalVersionStore, questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Run deterministic retrieval & wrong-version leakage benchmark across Conditions B, C-prod, D-graph."""
    summary: dict[str, dict[str, Any]] = {
        "B_static_active": {"gold_recall_hits": 0, "full_recall_hits": 0, "wrong_version_leakage": 0, "by_split": defaultdict(lambda: {"n": 0, "gold": 0, "full": 0, "leak": 0})},
        "C_date_hard_filter": {"gold_recall_hits": 0, "full_recall_hits": 0, "wrong_version_leakage": 0, "by_split": defaultdict(lambda: {"n": 0, "gold": 0, "full": 0, "leak": 0})},
        "D_hard_filter_plus_transitional": {"gold_recall_hits": 0, "full_recall_hits": 0, "wrong_version_leakage": 0, "by_split": defaultdict(lambda: {"n": 0, "gold": 0, "full": 0, "leak": 0})},
    }
    anchor_exact = 0
    per_question: list[dict[str, Any]] = []

    for q in questions:
        qid = q["question_id"]
        split = q["split"]
        anchor = extract_temporal_anchor(q["question"])
        got_date = anchor.get("fact_date")
        if got_date == q["gold_anchor_date"]:
            anchor_exact += 1

        gold = set(q["gold_version_uris"])
        gold_trans = set(q.get("transitional_version_uris") or [])
        gold_all = gold | gold_trans
        gold_fams = {store.by_uri[u]["legacy_family"] for u in gold if u in store.by_uri}

        runs = {
            "B_static_active": store.search_slice(q["question"], None, top_k=5, include_transitional=False, static_active_only=True),
            "C_date_hard_filter": store.search_slice(q["question"], got_date, top_k=5, include_transitional=False),
            "D_hard_filter_plus_transitional": store.search_slice(q["question"], got_date, top_k=5, include_transitional=True),
        }
        q_row: dict[str, Any] = {
            "question_id": qid,
            "split": split,
            "gold_anchor_date": q["gold_anchor_date"],
            "extracted_anchor_date": got_date,
        }
        for cond, res in runs.items():
            primary_uris = {h["_source"]["version_uri"] for h in res["hits"]}
            trans_uris = {h["_source"]["version_uri"] for h in res["transitional_hits"]}
            all_uris = primary_uris | trans_uris
            gold_ok = gold.issubset(primary_uris)
            full_ok = gold_all.issubset(all_uris)
            leak = any(
                h["_source"].get("legacy_family") in gold_fams and h["_source"]["version_uri"] not in gold
                for h in res["hits"]
            )
            st = summary[cond]
            st["gold_recall_hits"] += int(gold_ok)
            st["full_recall_hits"] += int(full_ok)
            st["wrong_version_leakage"] += int(leak)
            sp = st["by_split"][split]
            sp["n"] += 1
            sp["gold"] += int(gold_ok)
            sp["full"] += int(full_ok)
            sp["leak"] += int(leak)
            q_row[cond] = {
                "gold_ok": gold_ok,
                "full_ok": full_ok,
                "wrong_version_leakage": leak,
                "returned_uris": [h["_source"]["version_uri"] for h in res["hits"][:3]],
                "transitional_uris": [h["_source"]["version_uri"] for h in res["transitional_hits"][:2]],
                "blocked_wrong_era": len(res.get("blocked_wrong_era") or []),
            }
        per_question.append(q_row)

    total = max(1, len(questions))
    formatted_summary: dict[str, Any] = {
        "total_questions": len(questions),
        "anchor_date_exact_match": f"{anchor_exact}/{len(questions)}",
        "anchor_date_accuracy_pct": round(anchor_exact / total * 100, 1),
        "conditions": {},
    }
    for cond, st in summary.items():
        formatted_summary["conditions"][cond] = {
            "gold_version_recall_at_5_pct": round(st["gold_recall_hits"] / total * 100, 1),
            "full_gold_plus_transitional_recall_pct": round(st["full_recall_hits"] / total * 100, 1),
            "wrong_version_leakage_rate_pct": round(st["wrong_version_leakage"] / total * 100, 1),
            "by_split": {
                sp_name: {
                    "n": sp["n"],
                    "gold_recall_pct": round(sp["gold"] / max(1, sp["n"]) * 100, 1),
                    "full_recall_pct": round(sp["full"] / max(1, sp["n"]) * 100, 1),
                    "wrong_version_leakage_pct": round(sp["leak"] / max(1, sp["n"]) * 100, 1),
                }
                for sp_name, sp in st["by_split"].items()
            },
        }
    return {"summary": formatted_summary, "per_question": per_question}


def evaluate_live_llm(
    store: TemporalVersionStore,
    questions: list[dict[str, Any]],
    *,
    limit: int = 12,
    workers: int = 4,
) -> dict[str, Any]:
    """Optional live 4-arm LLM comparison (A Vanilla vs B Static vs C-prod vs D-graph)."""
    from dotenv import load_dotenv
    from server.pipeline import llm_client

    load_dotenv(ROOT.parents[1] / ".env", override=False)
    load_dotenv(ROOT / ".env", override=False)
    client, model, provider = llm_client()

    # Stratified sample across splits when limit < len(questions)
    selected: list[dict[str, Any]] = []
    if limit >= len(questions):
        selected = list(questions)
    else:
        by_sp: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for q in questions:
            by_sp[q["split"]].append(q)
        while len(selected) < limit:
            added_any = False
            for sp in ("pre_amendment_single", "cross_period_transition", "multi_provision_temporal", "post_amendment_current"):
                if by_sp[sp] and len(selected) < limit:
                    selected.append(by_sp[sp].pop(0))
                    added_any = True
            if not added_any:
                break

    def _call_llm(system_msg: str, user_msg: str) -> str:
        req: dict[str, Any] = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 500,
            "messages": [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
        }
        if model.lower().startswith(("qwen", "farui", "deepseek", "glm")):
            req["extra_body"] = {"enable_thinking": False}
        resp = client.chat.completions.create(**req)
        return str(resp.choices[0].message.content or "").strip()

    def _fmt_ctx(res: dict[str, Any], include_trans: bool) -> str:
        lines: list[str] = []
        for idx, h in enumerate(res["hits"][:3], start=1):
            s = h["_source"]
            lines.append(
                f"[法条{idx}] {s['title']}（生效窗口：{s['valid_from']} ~ {s['valid_to'] or '现行有效'}）\n{s['text']}"
            )
        if include_trans:
            for idx, h in enumerate(res["transitional_hits"][:2], start=1):
                s = h["_source"]
                lines.append(
                    f"[跨期衔接规则{idx}] {s['title']}（生效窗口：{s['valid_from']} ~ {s['valid_to'] or '现行有效'}）\n{s['text']}"
                )
        return "\n\n".join(lines) or "（无检索材料）"

    def _eval_one(q: dict[str, Any]) -> dict[str, Any]:
        anc = extract_temporal_anchor(q["question"])
        got_date = anc.get("fact_date")
        rb = store.search_slice(q["question"], None, top_k=4, include_transitional=False, static_active_only=True)
        rc = store.search_slice(q["question"], got_date, top_k=4, include_transitional=False)
        rd = store.search_slice(q["question"], got_date, top_k=4, include_transitional=True)

        sys_vanilla = "你是中国法律专家。请简明准确回答以下法律问题，写明适用法规名称、条号、具体金额/比例/期限与法律结论。"
        sys_rag = (
            "你是受证据约束的中国法律问答助手。必须严格依据给定检索材料作答，严禁使用材料之外的新法标准覆盖材料中的历史法条；"
            "请简明写明适用法规名称、条号、具体金额/比例/期限、生效时间区间及跨期衔接结论。"
        )
        ans_a = _call_llm(sys_vanilla, q["question"])
        ans_b = _call_llm(sys_rag, f"问题：{q['question']}\n\n检索材料：\n{_fmt_ctx(rb, False)}")
        ans_c = _call_llm(sys_rag, f"问题：{q['question']}\n（已锁定案发日期：{got_date}）\n\n检索材料：\n{_fmt_ctx(rc, False)}")
        ans_d = _call_llm(sys_rag, f"问题：{q['question']}\n（已锁定案发日期：{got_date}）\n\n检索材料：\n{_fmt_ctx(rd, True)}")

        return {
            "question_id": q["question_id"],
            "split": q["split"],
            "A_vanilla": grade_answer_nuggets(ans_a, q),
            "B_static_rag": grade_answer_nuggets(ans_b, q),
            "C_date_hard_filter": grade_answer_nuggets(ans_c, q),
            "D_hard_filter_plus_transitional": grade_answer_nuggets(ans_d, q),
        }

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        rows = list(pool.map(_eval_one, selected))
    elapsed = round(time.perf_counter() - started, 2)

    arms = ("A_vanilla", "B_static_rag", "C_date_hard_filter", "D_hard_filter_plus_transitional")
    agg: dict[str, Any] = {}
    for arm in arms:
        n = max(1, len(rows))
        agg[arm] = {
            "avg_nugget_score_pct": round(sum(r[arm]["nugget_score"] for r in rows) / n * 100, 1),
            "exact_all_nuggets_pct": round(sum(int(r[arm]["all_nuggets_passed"]) for r in rows) / n * 100, 1),
            "wrong_era_trap_rate_pct": round(sum(int(r[arm]["wrong_era_trap_triggered"]) for r in rows) / n * 100, 1),
        }
    return {
        "provider": provider,
        "model": model,
        "evaluated_questions": len(rows),
        "elapsed_sec": elapsed,
        "arms": agg,
        "per_question": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-llm", action="store_true", help="Also run 4-arm live LLM Atomic Nugget benchmark")
    parser.add_argument("--limit", type=int, default=16, help="Max questions for --live-llm")
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers for --live-llm")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()

    store = TemporalVersionStore()
    questions = [json.loads(line) for line in QUESTIONS_PATH.open(encoding="utf-8") if line.strip()]
    report: dict[str, Any] = {
        "corpus_overview": {
            "total_versions": len(store.records),
            "historical_versions": sum(1 for r in store.records if not r.get("is_active")),
            "active_versions": sum(1 for r in store.records if r.get("is_active")),
            "transitional_rules": sum(1 for r in store.records if r.get("is_transitional_rule")),
        },
        "retrieval_evaluation": evaluate_retrieval(store, questions),
    }
    if args.live_llm:
        report["live_llm_evaluation"] = evaluate_live_llm(store, questions, limit=args.limit, workers=args.workers)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Print crisp summary
    out_summary = {
        "corpus": report["corpus_overview"],
        "retrieval": report["retrieval_evaluation"]["summary"],
    }
    if "live_llm_evaluation" in report:
        out_summary["live_llm"] = {
            k: v for k, v in report["live_llm_evaluation"].items() if k != "per_question"
        }
    print(json.dumps(out_summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
