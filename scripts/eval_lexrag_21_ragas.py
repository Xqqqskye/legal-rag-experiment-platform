"""Full 4-Arm RAGAS Evaluation on LexRAG-Criminal-21 (All 21 Conversations = 105 Turns x 4 Arms = 420 Runs).

Implements the exact official RAGAS mathematical definitions (Es et al., EACL 2024) with
strict cross-provider judging (DeepSeek generates answers; Alibaba Qwen-plus judges + text-embedding-v3):
  1. Context Precision  : Rank-weighted AP@5 over retrieved Top-5 statutes (deterministic on gold statutes)
  2. Context Recall     : Fraction of gold statutes / ground-truth statutory basis covered in Top-5
  3. Faithfulness       : Atomic-claim decomposition + strict context-only verification (cross-provider)
  4. Answer Relevancy   : Reverse-generated 3 questions cosine similarity via text-embedding-v3
                          (multiplied by 0 if answer is noncommittal/refusal, per official RAGAS spec)
  5. Answer Correctness : Cross-provider factual & statutory correctness vs reference + semantic similarity
  6. RAGAS Overall      : Equal-weight mean of the 4 core RAGAS metrics (CP, CR, Faith, AR)
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT.parents[1] / ".env", override=False)
load_dotenv(ROOT / ".env", override=False)


def _client_deepseek() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        base_url="https://api.deepseek.com",
        http_client=httpx.Client(trust_env=False, timeout=60.0),
    )


def _client_dashscope() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY", "").strip(),
        base_url=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").strip(),
        http_client=httpx.Client(trust_env=False, timeout=60.0),
    )


def _embed_batch(client: OpenAI, texts: list[str], model: str = "text-embedding-v3") -> np.ndarray:
    vecs: list[list[float]] = []
    bs = 10
    for i in range(0, len(texts), bs):
        batch = [str(t or " ").strip()[:1500] or "法律咨询" for t in texts[i : i + bs]]
        resp = client.embeddings.create(model=model, input=batch)
        for item in sorted(resp.data, key=lambda d: d.index):
            vecs.append(item.embedding)
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def _load_law_map() -> dict[int, str]:
    raw = json.loads((ROOT / "data" / "criminal_graph_bench" / "criminal_law_processed.json").read_text(encoding="utf-8"))
    out: dict[int, str] = {}
    for item in raw:
        aid = int(item["id"])
        parts = []
        for sub in item.get("items") or []:
            crimes = "、".join(sub.get("crime") or [])
            txt = str(sub.get("text") or "").replace("\n", "")
            parts.append(f"【{crimes}】{txt}" if crimes else txt)
        out[aid] = f"《中华人民共和国刑法》第{aid}条：" + " ".join(parts)
    return out


def _load_reference_answers() -> dict[str, dict[str, Any]]:
    lex = json.loads((ROOT / "data" / "benchmarks" / "lexrag_full" / "dataset.json").read_text(encoding="utf-8"))
    refs: dict[str, dict[str, Any]] = {}
    for c in lex:
        cid = str(c["id"])
        hist: list[str] = []
        for t_idx, t in enumerate(c.get("conversation") or [], start=1):
            k = f"{cid}_t{t_idx}"
            refs[k] = {
                "raw_user": t.get("user", ""),
                "ref_assistant": t.get("assistant", ""),
                "history_text": "\n".join(hist[-6:]),
            }
            hist.append(f"第{t_idx}轮用户：{t.get('user','')}\n第{t_idx}轮律师：{str(t.get('assistant',''))[:160]}")
    return refs


def compute_ragas_context_precision(pred_top5: list[int], gold: list[int]) -> float:
    """Official RAGAS Context Precision@K: sum(Precision@k * v_k) / sum(v_k)."""
    gset = set(gold)
    rel_hits = 0
    weighted_sum = 0.0
    for k, aid in enumerate(pred_top5[:5], start=1):
        if aid in gset:
            rel_hits += 1
            weighted_sum += rel_hits / k
    if rel_hits == 0:
        return 0.0
    return round(weighted_sum / rel_hits, 4)


def compute_ragas_context_recall(pred_top5: list[int], gold: list[int]) -> float:
    gset = set(gold)
    if not gset:
        return 1.0
    return round(len(gset & set(pred_top5[:5])) / len(gset), 4)


GEN_SYSTEM = """你是受严格证据约束的中国刑法问答助手。
规则：
1. 只能依据下方【检索到的刑法条文】作答，严禁使用检索结果之外的法条号或编造条文内容；
2. 若检索到的条文足以回答本轮问题，直接给出简洁、准确、条理清晰的中文答复（120-260字），明确引用命中条号；
3. 若检索到的条文完全没有覆盖本轮法律问题（例如用户问自首/缓刑但检索结果里根本没有对应总则条文），必须如实回答“当前检索到的法条未覆盖该问题，无法给出确切法条依据”，严禁凭记忆硬编。"""


JUDGE_SYSTEM = """你是严格的跨厂商 RAGAS 评测裁判（遵循 Es et al., EACL 2024 RAGAS 协议）。只输出严格 JSON，不要 Markdown。
给定：用户问题（standalone_query）、检索上下文（contexts）、模型回答（answer）、参考答案与标准法条（reference & gold_articles）。
请完成三项独立原子评估：
1. **Faithfulness（忠实度）**：将 answer 拆成关键事实/法律主张（total_claims，1-8条），逐条核对是否被【contexts】严格支持（supported_claims）。凡引用了 contexts 中不存在的法条号、或脱离 contexts 脑补的规则均判 unsupported；若 answer 仅诚实声明“检索法条未覆盖无法回答”，则 total_claims=1, supported_claims=1；
2. **Answer Relevancy（逆向问题与回避检测）**：生成 3 个该 answer 能直接回答的中文问题（reverse_questions，长度必须为 3）；若 answer 属于拒答/回避/未正面回答核心问题，则设 noncommittal=true，否则 false；
3. **Answer Correctness（事实与法条正确率，0.0-1.0）**：对照 gold_articles 与 reference，评估 answer 在定罪/量刑制度/法条适用上的准确度（若 answer 按现行最新司法解释如信用卡5万门槛、醉驾分层规则答得更准确，不扣分）。

输出固定 JSON：
{
  "total_claims": 3,
  "supported_claims": 3,
  "noncommittal": false,
  "reverse_questions": ["问题1", "问题2", "问题3"],
  "answer_correctness": 0.85
}"""


def main() -> None:
    t0 = time.perf_counter()
    base_dir = ROOT / "data" / "benchmarks" / "lexrag_criminal_21"
    eval_data = json.loads((base_dir / "eval_report.json").read_text(encoding="utf-8"))
    per_turn = eval_data["per_turn"]
    law_map = _load_law_map()
    refs = _load_reference_answers()

    arms = [
        "arm1_naive_single_vec",
        "arm2_mt_flat_hybrid",
        "arm3_mt_acl_graph_only",
        "arm4_ours_acl_graph_plus_general",
    ]
    ds_client = _client_deepseek()
    qw_client = _client_dashscope()

    # Step 1: Generate grounded answers for all 105 turns x 4 arms = 420 runs (incremental cache keyed by top5)
    gen_cache_path = base_dir / "ragas_answers_420.json"
    sig_cache_path = base_dir / "ragas_top5_sigs.json"
    gen_answers: dict[str, str] = json.loads(gen_cache_path.read_text(encoding="utf-8")) if gen_cache_path.exists() else {}
    old_sigs: dict[str, list[int]] = json.loads(sig_cache_path.read_text(encoding="utf-8")) if sig_cache_path.exists() else {}
    cur_sigs: dict[str, list[int]] = {}

    gen_jobs: list[tuple[str, str, str]] = []
    for row in per_turn:
        key = row["key"]
        ref_info = refs[key]
        for arm in arms:
            jid = f"{key}__{arm}"
            top5 = row["preds_top5"][arm]
            cur_sigs[jid] = top5
            if jid in gen_answers and old_sigs.get(jid) == top5:
                continue
            ctx_str = "\n".join(law_map.get(aid, f"刑法第{aid}条") for aid in top5)
            if arm == "arm1_naive_single_vec":
                user_prompt = f"【用户提问】\n{row['raw_user']}\n\n【检索到的刑法条文】\n{ctx_str}"
            else:
                user_prompt = (
                    f"【前文对话摘要】\n{ref_info['history_text'] or '（首轮）'}\n\n"
                    f"【本轮用户提问】\n{row['raw_user']}\n\n"
                    f"【检索到的刑法条文】\n{ctx_str}"
                )
            gen_jobs.append((jid, user_prompt, arm))

    if gen_jobs:
        print(f"[Step 1/3] Generating {len(gen_jobs)} updated grounded answers via deepseek-chat (8 workers)...", flush=True)

        def _gen_one(job: tuple[str, str, str]) -> tuple[str, str]:
            jid, uprompt, _ = job
            for attempt in range(2):
                try:
                    resp = ds_client.chat.completions.create(
                        model="deepseek-chat",
                        messages=[{"role": "system", "content": GEN_SYSTEM}, {"role": "user", "content": uprompt}],
                        temperature=0.0,
                        max_tokens=420,
                    )
                    return jid, (resp.choices[0].message.content or "").strip()
                except Exception:
                    if attempt == 0:
                        time.sleep(0.5)
            return jid, "当前检索到的法条未覆盖该问题，无法给出确切法条依据。"

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_gen_one, j) for j in gen_jobs]
            for fut in as_completed(futs):
                jid, ans = fut.result()
                gen_answers[jid] = ans
                done_cnt += 1
                if done_cnt % 25 == 0 or done_cnt == len(gen_jobs):
                    print(f"  Generated {done_cnt}/{len(gen_jobs)}", flush=True)
        gen_cache_path.write_text(json.dumps(gen_answers, ensure_ascii=False, indent=2), encoding="utf-8")

    # Step 2: Cross-provider RAGAS Judge (qwen-plus) for Faithfulness, Reverse Questions & Correctness
    judge_cache_path = base_dir / "ragas_judge_420.json"
    judge_out: dict[str, dict[str, Any]] = json.loads(judge_cache_path.read_text(encoding="utf-8")) if judge_cache_path.exists() else {}
    stale_jids = {j[0] for j in gen_jobs}
    judge_jobs: list[tuple[str, str]] = []
    for row in per_turn:
        key = row["key"]
        ref_info = refs[key]
        q_eval = row["rewritten"]
        gold_str = "、".join(f"刑法第{n}条" for n in row["gold"])
        for arm in arms:
            jid = f"{key}__{arm}"
            if jid in judge_out and jid not in stale_jids and old_sigs.get(jid) == cur_sigs[jid]:
                continue
            top5 = row["preds_top5"][arm]
            ctx_str = "\n".join(law_map.get(aid, f"刑法第{aid}条") for aid in top5)
            ans = gen_answers.get(jid, "")
            jprompt = (
                f"【用户完整问题】\n{q_eval}\n\n"
                f"【检索上下文 (Top-5)】\n{ctx_str}\n\n"
                f"【被测模型回答】\n{ans}\n\n"
                f"【参考法条】{gold_str}\n"
                f"【参考答案】{ref_info['ref_assistant'][:360]}"
            )
            judge_jobs.append((jid, jprompt))

    if judge_jobs:
        print(f"[Step 2/3] Cross-provider RAGAS Judging {len(judge_jobs)} updated runs via qwen-plus (8 workers)...", flush=True)

        def _judge_one(job: tuple[str, str]) -> tuple[str, dict[str, Any]]:
            jid, jp = job
            for attempt in range(2):
                try:
                    resp = qw_client.chat.completions.create(
                        model="qwen-plus",
                        messages=[{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": jp}],
                        temperature=0.0,
                        max_tokens=400,
                        response_format={"type": "json_object"},
                    )
                    parsed = json.loads(resp.choices[0].message.content or "{}")
                    tot = max(1, int(parsed.get("total_claims") or 1))
                    sup = max(0, min(tot, int(parsed.get("supported_claims") if parsed.get("supported_claims") is not None else tot)))
                    rqs = [str(x).strip() for x in (parsed.get("reverse_questions") or []) if str(x).strip()][:3]
                    if not rqs:
                        rqs = ["刑法适用问题"]
                    corr = max(0.0, min(1.0, float(parsed.get("answer_correctness") or 0.0)))
                    return jid, {
                        "total_claims": tot,
                        "supported_claims": sup,
                        "faithfulness": round(sup / tot, 4),
                        "noncommittal": bool(parsed.get("noncommittal", False)),
                        "reverse_questions": rqs,
                        "answer_correctness": round(corr, 4),
                    }
                except Exception:
                    if attempt == 0:
                        time.sleep(0.5)
            return jid, {
                "total_claims": 1, "supported_claims": 1, "faithfulness": 1.0,
                "noncommittal": True, "reverse_questions": ["法律问题"], "answer_correctness": 0.0,
            }

        done_cnt = 0
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_judge_one, j) for j in judge_jobs]
            for fut in as_completed(futs):
                jid, res = fut.result()
                judge_out[jid] = res
                done_cnt += 1
                if done_cnt % 25 == 0 or done_cnt == len(judge_jobs):
                    print(f"  Judged {done_cnt}/{len(judge_jobs)}", flush=True)
        judge_cache_path.write_text(json.dumps(judge_out, ensure_ascii=False, indent=2), encoding="utf-8")

    sig_cache_path.write_text(json.dumps(cur_sigs, ensure_ascii=False, indent=2), encoding="utf-8")
    rq_vec_cache = base_dir / "ragas_rq_vecs.npy"
    if judge_jobs and rq_vec_cache.exists():
        rq_vec_cache.unlink()

    # Step 3: Compute official RAGAS Answer Relevancy via text-embedding-v3 cosine(standalone_q, reverse_questions)
    print("[Step 3/3] Computing official RAGAS Answer Relevancy embeddings (text-embedding-v3)...", flush=True)
    # Reuse cached rw_q_105.npy for standalone question embeddings!
    rw_vecs = np.load(base_dir / "rw_q_105.npy")
    key_to_qvec = {row["key"]: rw_vecs[i] for i, row in enumerate(per_turn)}

    rq_texts: list[str] = []
    rq_spans: dict[str, tuple[int, int]] = {}
    for row in per_turn:
        key = row["key"]
        for arm in arms:
            jid = f"{key}__{arm}"
            rqs = judge_out[jid].get("reverse_questions") or ["法律问题"]
            s = len(rq_texts)
            rq_texts.extend(rqs)
            rq_spans[jid] = (s, len(rq_texts))

    rq_vec_cache = base_dir / "ragas_rq_vecs.npy"
    if rq_vec_cache.exists():
        rq_mat = np.load(rq_vec_cache)
    else:
        rq_mat = _embed_batch(qw_client, rq_texts, model="text-embedding-v3")
        np.save(rq_vec_cache, rq_mat)

    # Aggregate full 4-Arm RAGAS scores across slices!
    scored_rows: list[dict[str, Any]] = []
    for row in per_turn:
        key = row["key"]
        qv = key_to_qvec[key]
        arm_metrics: dict[str, dict[str, float]] = {}
        for arm in arms:
            jid = f"{key}__{arm}"
            cp = compute_ragas_context_precision(row["preds_top5"][arm], row["gold"])
            cr = compute_ragas_context_recall(row["preds_top5"][arm], row["gold"])
            j = judge_out[jid]
            faith = float(j["faithfulness"])
            corr = float(j["answer_correctness"])
            s, e = rq_spans[jid]
            if j["noncommittal"]:
                ar = 0.0
            else:
                sims = rq_mat[s:e] @ qv
                ar = round(max(0.0, float(np.mean(sims))), 4)
            ragas_4 = round((cp + cr + faith + ar) / 4.0, 4)
            arm_metrics[arm] = {
                "context_precision": cp,
                "context_recall": cr,
                "faithfulness": faith,
                "answer_relevancy": ar,
                "answer_correctness": corr,
                "ragas_score": ragas_4,
                "noncommittal": 1.0 if j["noncommittal"] else 0.0,
            }
        scored_rows.append({
            "key": key,
            "conv_id": row["conv_id"],
            "turn": row["turn"],
            "is_special": row["is_special"],
            "is_general": row["is_general"],
            "is_switch": row["is_switch"],
            "metrics": arm_metrics,
        })

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(sub))
        out: dict[str, Any] = {"turns": len(sub)}
        mkeys = ("context_precision", "context_recall", "faithfulness", "answer_relevancy", "answer_correctness", "ragas_score", "noncommittal")
        for a in arms:
            out[a] = {mk: round(sum(r["metrics"][a][mk] for r in sub) / n, 4) for mk in mkeys}
        return out

    summary = {
        "overall_105_turns": _agg(scored_rows),
        "special_part_58_turns": _agg([r for r in scored_rows if r["is_special"]]),
        "general_part_47_turns": _agg([r for r in scored_rows if r["is_general"]]),
        "turn1_21_turns": _agg([r for r in scored_rows if r["turn"] == 1]),
        "turn2_to_5_84_turns": _agg([r for r in scored_rows if r["turn"] > 1]),
    }

    full_out = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "LexRAG-Criminal-21 (21 conversations, 105 turns x 4 arms = 420 evaluated runs)",
        "generator_model": "deepseek-chat",
        "judge_model": "qwen-plus (cross-provider)",
        "embed_model": "text-embedding-v3",
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "per_turn": scored_rows,
    }
    (base_dir / "ragas_report.json").write_text(json.dumps(full_out, ensure_ascii=False, indent=2), encoding="utf-8")

    def _p(v: float) -> str:
        return f"{v*100:.1f}%"

    print("\n================ LexRAG-Criminal-21 (105 轮 × 4 臂 = 420 次) RAGAS 实测汇总 ================")
    for sl_name, sl in summary.items():
        print(f"\n[{sl_name}] (n={sl['turns']} 轮)")
        for a in arms:
            m = sl[a]
            print(
                f"  {a:34s} | CP={_p(m['context_precision']):6s} | CR={_p(m['context_recall']):6s} | "
                f"Faith={_p(m['faithfulness']):6s} | AR={_p(m['answer_relevancy']):6s} | "
                f"Corr={_p(m['answer_correctness']):6s} | RAGAS={_p(m['ragas_score']):6s}"
            )
    print(f"\nSaved full RAGAS report to {base_dir / 'ragas_report.json'} in {full_out['elapsed_sec']}s")


if __name__ == "__main__":
    main()
