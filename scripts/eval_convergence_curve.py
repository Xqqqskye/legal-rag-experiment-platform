"""Dynamic 0-5 Turn Convergence Curve & Autonomous Stopping Benchmark on ProactiveClarifyBench-30.

Measures how many clarification turns are needed for convergence (up to 5 rounds, autonomous early stop):
  - Turn-by-turn Cumulative Hidden Fact Discovery Curve (Turn 0 -> 1 -> 2 -> 3 -> 4 -> 5)
  - Turn-by-turn Charge Accuracy Curve (Turn 0 -> 1 -> 2 -> 3 -> 4 -> 5)
  - Average Turns to Converge & Autonomous Stop Rate
  - Premature Stop Rate (stopped autonomously while missing key facts <75% or predicting wrong charge)
  - Over-Asking Turns (extra turns asked after 100% of hidden facts were already disclosed)

Compares:
  - Arm A (`free_llm_dynamic`): Vanilla LLM free clarification + autonomous stop (no 4-layer graph)
  - Arm B (`graph_guided_dynamic`): Four-Layer Graph-Guided Clarification + autonomous stop (Ours)
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT.parents[1] / ".env", override=False)
load_dotenv(ROOT / ".env", override=False)

from scripts.eval_proactive_clarification_30 import (
    VERDICT_GEN_SYS,
    _charge_matches,
    _ds_client,
    _flat_hybrid_top5,
    _load_451_corpus,
    _qw_client,
    _simulate_client_turn,
)
from server.criminal_hierar_graph import CriminalHierarGraphEngine
from server.graph_clarifier import GraphGuidedClarifier


FREE_DYNAMIC_ASK_SYS = """你是专业中国刑事律师。当事人的案情陈述可能不完整。
请根据目前对话历史判断：如果你认为信息还不够完整，将 `"converged"` 设为 `false` 并向当事人提出 1 至 2 个需要补充了解的追问问题；如果你认为现有信息已经足够作出法律判断、无需再追问，将 `"converged"` 设为 `true` 并将 `"questions"` 设为 `[]`。
只输出严格 JSON：{"converged": false, "questions": ["问题1", "问题2"]}"""


def _predict_charge_checkpoint(
    ds,
    qw,
    clarifier: GraphGuidedClarifier,
    ids_451,
    texts_451,
    mat_451,
    bm25_451,
    history: list[dict[str, str]],
    *,
    use_graph: bool,
    excl_ids: set[str],
    pinned_ids: list[int],
    gold_charge: str,
    gold_articles: list[int],
) -> dict[str, Any]:
    client_narrative = " ".join(m["content"] for m in history if m["role"] == "user")
    flat_top5 = _flat_hybrid_top5(client_narrative, qw, ids_451, mat_451, bm25_451)
    if use_graph:
        gb = clarifier.retrieve_competing_candidates(client_narrative, top_k=4, exclude_case_ids=excl_ids)
        graph_ids = [c["article_id"] for c in gb["candidates"]]
        fused: list[int] = []
        for aid in [*pinned_ids[:3], *graph_ids[:3], *flat_top5]:
            if aid not in fused:
                fused.append(aid)
        top_ids = fused[:6]
    else:
        top_ids = flat_top5

    ctx_lines = []
    for aid in top_ids:
        base_t = texts_451.get(aid, f"刑法第{aid}条")
        jes = (clarifier.je_by_article.get(aid) or [])[:1]
        je_str = f"\n  └ 关联司法解释（《{jes[0]['title']}》{jes[0]['article']}）：{jes[0]['content']}" if jes and use_graph else ""
        ctx_lines.append(base_t + je_str)

    transcript = "\n".join(f"{'当事人' if m['role'] == 'user' else '律师'}：{m['content']}" for m in history)
    v_prompt = f"【完整多轮咨询记录】\n{transcript}\n\n【检索到的刑法条文与解释】\n" + "\n".join(ctx_lines)
    verdict = {"primary_charge": "", "cited_articles": []}
    for attempt in range(2):
        try:
            resp = ds.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "system", "content": VERDICT_GEN_SYS}, {"role": "user", "content": v_prompt}],
                temperature=0.0,
                max_tokens=650,
                response_format={"type": "json_object"},
            )
            verdict = json.loads(resp.choices[0].message.content or "{}")
            break
        except Exception:
            if attempt == 0:
                time.sleep(0.5)
    pred = str(verdict.get("primary_charge") or "").strip()
    cited: set[int] = set()
    for x in (verdict.get("cited_articles") or []):
        m = re.search(r"\d+", str(x))
        if m:
            cited.add(int(m.group(0)))
    special_gold = [int(a) for a in gold_articles if int(a) >= 102] or [int(a) for a in gold_articles]
    return {
        "pred_charge": pred,
        "charge_acc": 1.0 if _charge_matches(pred, gold_charge) else 0.0,
        "core_statute_hit": 1.0 if (set(special_gold) & cited) else 0.0,
    }


def _run_dynamic_arm(
    case: dict[str, Any],
    *,
    arm_type: str,
    turn0_checkpoint: dict[str, Any],
    ds,
    qw,
    clarifier: GraphGuidedClarifier,
    ids_451,
    texts_451,
    mat_451,
    bm25_451,
    max_rounds: int = 5,
) -> dict[str, Any]:
    opening = case["opening"]
    hidden_facts = case["hidden_facts"]
    total_hidden = max(1, len(hidden_facts))
    excl_ids = {str(case["source_cail_id"])} if case.get("source_cail_id") else set()
    use_graph = arm_type == "graph_guided_dynamic"

    history: list[dict[str, str]] = [{"role": "user", "content": opening}]
    disclosed: set[str] = set()
    pinned_ids: list[int] = []
    case_mem: dict[str, Any] = {}

    turn_metrics: dict[str, dict[str, Any]] = {
        "0": {
            "fact_discovery_rate": 0.0,
            "charge_acc": float(turn0_checkpoint["charge_acc"]),
            "core_statute_hit": float(turn0_checkpoint["core_statute_hit"]),
            "pred_charge": str(turn0_checkpoint["pred_charge"]),
            "stopped_here": False,
        }
    }

    rounds_used = 0
    questions_asked = 0
    autonomous_stopped = False
    over_asking_turns = 0
    first_100_turn: int | None = None
    last_ckpt = dict(turn0_checkpoint)

    for rnd in range(1, max_rounds + 1):
        already_100 = len(disclosed) >= total_hidden
        qs: list[str] = []
        converged = False

        if use_graph:
            gc = clarifier.analyze_and_clarify(
                history[-1]["content"],
                history_messages=history[:-1],
                case_memory=case_mem,
                llm_client=ds,
                llm_model="deepseek-chat",
                max_questions=2,
                force_criminal=True,
                exclude_case_ids=excl_ids,
            )
            if gc.get("applicable"):
                case_mem["graph_clarification"] = gc
                for pid in gc.get("pinned_article_ids") or []:
                    if pid not in pinned_ids:
                        pinned_ids.append(pid)
                qs = list(gc.get("follow_up_strings") or [])[:2]
                converged = (gc.get("convergence_status") == "converged") or (not qs)
            else:
                converged = True
        else:
            transcript = "\n".join(f"{'当事人' if m['role'] == 'user' else '律师'}：{m['content']}" for m in history)
            try:
                resp = ds.chat.completions.create(
                    model="deepseek-chat",
                    messages=[{"role": "system", "content": FREE_DYNAMIC_ASK_SYS}, {"role": "user", "content": transcript}],
                    temperature=0.0,
                    max_tokens=300,
                    response_format={"type": "json_object"},
                )
                parsed = json.loads(resp.choices[0].message.content or "{}")
                qs = [str(x).strip() for x in (parsed.get("questions") or []) if str(x).strip()][:2]
                converged = bool(parsed.get("converged")) or (not qs)
            except Exception:
                converged = True

        if converged:
            autonomous_stopped = True
            # Carry forward final state for remaining turns so curve is aligned across all 30 cases
            for rem in range(rnd, max_rounds + 1):
                turn_metrics[str(rem)] = {
                    "fact_discovery_rate": round(len(disclosed) / total_hidden, 4),
                    "charge_acc": float(last_ckpt["charge_acc"]),
                    "core_statute_hit": float(last_ckpt["core_statute_hit"]),
                    "pred_charge": str(last_ckpt["pred_charge"]),
                    "stopped_here": rem == rnd,
                }
            break

        if already_100:
            over_asking_turns += 1

        rounds_used += 1
        questions_asked += len(qs)
        history.append({"role": "assistant", "content": " ".join(qs)})
        reply, newly_disc = _simulate_client_turn(qw, qs, hidden_facts, disclosed)
        disclosed.update(newly_disc)
        history.append({"role": "user", "content": reply})

        if first_100_turn is None and len(disclosed) >= total_hidden:
            first_100_turn = rnd

        last_ckpt = _predict_charge_checkpoint(
            ds,
            qw,
            clarifier,
            ids_451,
            texts_451,
            mat_451,
            bm25_451,
            history,
            use_graph=use_graph,
            excl_ids=excl_ids,
            pinned_ids=pinned_ids,
            gold_charge=case["gold_charge"],
            gold_articles=case["gold_articles"],
        )
        turn_metrics[str(rnd)] = {
            "fact_discovery_rate": round(len(disclosed) / total_hidden, 4),
            "charge_acc": float(last_ckpt["charge_acc"]),
            "core_statute_hit": float(last_ckpt["core_statute_hit"]),
            "pred_charge": str(last_ckpt["pred_charge"]),
            "stopped_here": False,
        }

    final_disc = round(len(disclosed) / total_hidden, 4)
    final_acc = float(last_ckpt["charge_acc"])
    premature_stop = bool(autonomous_stopped and (final_disc < 0.75 or final_acc < 1.0))

    return {
        "case_id": case["case_id"],
        "gold_charge": case["gold_charge"],
        "rounds_used": rounds_used,
        "questions_asked": questions_asked,
        "autonomous_stopped": autonomous_stopped,
        "premature_stop": premature_stop,
        "over_asking_turns": over_asking_turns,
        "first_100_turn": first_100_turn,
        "final_fact_discovery": final_disc,
        "final_charge_acc": final_acc,
        "final_core_statute_hit": float(last_ckpt["core_statute_hit"]),
        "turn_metrics": turn_metrics,
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = ROOT / "data" / "benchmarks" / "proactive_clarify_30"
    cases = json.loads((out_dir / "cases_30.json").read_text(encoding="utf-8"))
    base_rep = json.loads((out_dir / "eval_report.json").read_text(encoding="utf-8"))
    base_by_id = {c["case_id"]: c["arms"] for c in base_rep["per_case"]}

    ds = _ds_client()
    qw = _qw_client()
    ids_451, texts_451, _, mat_451, bm25_451 = _load_451_corpus(qw, out_dir)
    engine = CriminalHierarGraphEngine(ROOT)
    engine.ensure_graph_loaded()
    clarifier = GraphGuidedClarifier(ROOT, graph_engine=engine)
    clarifier.ensure_loaded()
    print(f"Loaded graph ({engine.backend_mode}) + {len(clarifier.mined_confusable_edges)} mined confusable articles", flush=True)

    max_rounds = 5
    results_by_arm: dict[str, list[dict[str, Any]]] = {
        "free_llm_dynamic": [],
        "graph_guided_dynamic": [],
    }

    def _run_case_pair(case: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        b_arms = base_by_id[case["case_id"]]
        t0_flat = {
            "charge_acc": b_arms["arm1_oneshot_no_clarify"]["charge_acc"],
            "core_statute_hit": b_arms["arm1_oneshot_no_clarify"]["core_statute_hit"],
            "pred_charge": b_arms["arm1_oneshot_no_clarify"]["pred_charge"],
        }
        t0_graph = {
            "charge_acc": b_arms["arm1b_pure_graph_no_clarify"]["charge_acc"],
            "core_statute_hit": b_arms["arm1b_pure_graph_no_clarify"]["core_statute_hit"],
            "pred_charge": b_arms["arm1b_pure_graph_no_clarify"]["pred_charge"],
        }
        r_free = _run_dynamic_arm(
            case,
            arm_type="free_llm_dynamic",
            turn0_checkpoint=t0_flat,
            ds=ds,
            qw=qw,
            clarifier=clarifier,
            ids_451=ids_451,
            texts_451=texts_451,
            mat_451=mat_451,
            bm25_451=bm25_451,
            max_rounds=max_rounds,
        )
        r_graph = _run_dynamic_arm(
            case,
            arm_type="graph_guided_dynamic",
            turn0_checkpoint=t0_graph,
            ds=ds,
            qw=qw,
            clarifier=clarifier,
            ids_451=ids_451,
            texts_451=texts_451,
            mat_451=mat_451,
            bm25_451=bm25_451,
            max_rounds=max_rounds,
        )
        return r_free, r_graph

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = {pool.submit(_run_case_pair, c): c["case_id"] for c in cases}
        done = 0
        for fut in as_completed(futs):
            done += 1
            rf, rg = fut.result()
            results_by_arm["free_llm_dynamic"].append(rf)
            results_by_arm["graph_guided_dynamic"].append(rg)
            print(
                f"[{done:02d}/30] {rf['case_id']} | Free: r={rf['rounds_used']} stop={rf['autonomous_stopped']} disc={rf['final_fact_discovery']:.0%} acc={rf['final_charge_acc']:.0f} "
                f"| Graph: r={rg['rounds_used']} stop={rg['autonomous_stopped']} disc={rg['final_fact_discovery']:.0%} acc={rg['final_charge_acc']:.0f}",
                flush=True,
            )

    summary: dict[str, Any] = {}
    for arm_key, rows in results_by_arm.items():
        rows.sort(key=lambda x: x["case_id"])
        n = len(rows)
        curve = []
        for t in range(0, max_rounds + 1):
            ts = str(t)
            curve.append({
                "turn": t,
                "fact_discovery_rate": round(sum(r["turn_metrics"][ts]["fact_discovery_rate"] for r in rows) / n, 4),
                "charge_acc": round(sum(r["turn_metrics"][ts]["charge_acc"] for r in rows) / n, 4),
                "core_statute_hit": round(sum(r["turn_metrics"][ts]["core_statute_hit"] for r in rows) / n, 4),
                "cum_stopped_rate": round(sum(1 for r in rows if r["rounds_used"] <= t and (r["autonomous_stopped"] or t == max_rounds)) / n, 4),
            })
        rounds_dist = {str(k): sum(1 for r in rows if r["rounds_used"] == k) for k in range(1, max_rounds + 1)}
        summary[arm_key] = {
            "avg_turns_to_converge": round(sum(r["rounds_used"] for r in rows) / n, 2),
            "avg_questions_asked": round(sum(r["questions_asked"] for r in rows) / n, 2),
            "autonomous_stop_rate": round(sum(1 for r in rows if r["autonomous_stopped"]) / n, 4),
            "premature_stop_rate": round(sum(1 for r in rows if r["premature_stop"]) / n, 4),
            "over_asking_turns_avg": round(sum(r["over_asking_turns"] for r in rows) / n, 2),
            "cases_100pct_discovered": sum(1 for r in rows if r["final_fact_discovery"] >= 0.999),
            "final_fact_discovery": round(sum(r["final_fact_discovery"] for r in rows) / n, 4),
            "final_charge_acc": round(sum(r["final_charge_acc"] for r in rows) / n, 4),
            "final_core_statute_hit": round(sum(r["final_core_statute_hit"] for r in rows) / n, 4),
            "rounds_distribution": rounds_dist,
            "turn_curve": curve,
        }

    report = {
        "benchmark": "ProactiveClarifyBench-30 Dynamic Convergence Curve (Turn 0-5)",
        "max_rounds": max_rounds,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "models": {"lawyer": "deepseek-chat", "client_simulator": "qwen-plus"},
        "summary": summary,
        "per_case": results_by_arm,
    }
    out_file = out_dir / "convergence_curve.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone in {report['elapsed_sec']}s! Saved to {out_file}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
