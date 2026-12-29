"""Reproducible 4-Arm Benchmark on LexRAG Pure-Criminal 21 Multi-Turn Conversations (105 Turns).

Evaluates 100% real multi-turn Chinese criminal consultation dialogues (all 21 five-turn
conversations in CSHaitao/LexRAG where every turn cites PRC Criminal Law, totaling 105 turns):

  Arm 1 · Naive Single-Turn Vector RAG (current utterance only, flat 451 criminal articles)
  Arm 2 · Multi-Turn Faithful Rewrite + Flat Hybrid RAG (BM25 + Vector RRF, NO Graph)
  Arm 3 · Multi-Turn Rewrite + Pure Criminal HierarGraph (R_com U R_sem U R_chg, Special Part)
  Arm 4 · Ours Full: Multi-Turn Rewrite + ACL HierarGraph + General/Special Hybrid Fusion (RRF)

Also performs a deterministic + live LLM 2026 Legal-Practice & New/Old Law Drift Audit on
cases with known judicial interpretation or amendment updates (e.g., id=949 credit card 50k
threshold vs legacy 10k, id=818 drunk driving Art.133-1, Amendment XI/XII articles).
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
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

from server.criminal_hierar_graph import CriminalHierarGraphEngine, _parse_entry_int, _tokenize_zh
from server.legal_graph import parse_article_number
from server.temporal_version_store import TemporalVersionStore


def _embed_batch(texts: list[str], model: str = "text-embedding-v3") -> np.ndarray:
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").strip()
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY required for embedding benchmark")
    client = OpenAI(api_key=api_key, base_url=base_url, http_client=httpx.Client(trust_env=False, timeout=60.0))
    vecs: list[list[float]] = []
    batch_size = 10
    for i in range(0, len(texts), batch_size):
        chunk = [str(t or " ").strip()[:1800] or "法律咨询" for t in texts[i : i + batch_size]]
        resp = client.embeddings.create(model=model, input=chunk)
        for item in sorted(resp.data, key=lambda d: d.index):
            vecs.append(item.embedding)
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def _deepseek_client() -> OpenAI:
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError("DEEPSEEK_API_KEY required")
    return OpenAI(api_key=key, base_url="https://api.deepseek.com", http_client=httpx.Client(trust_env=False, timeout=60.0))


class SimpleBM25:
    def __init__(self, docs: list[tuple[int, str]]):
        self.ids = [d[0] for d in docs]
        self.toks = [_tokenize_zh(d[1]) for d in docs]
        self.N = max(1, len(self.toks))
        self.avgdl = sum(len(t) for t in self.toks) / self.N
        self.df: Counter[str] = Counter()
        self.tfs: list[Counter[str]] = []
        for tk in self.toks:
            c = Counter(tk)
            self.tfs.append(c)
            for w in c:
                self.df[w] += 1

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        q_toks = _tokenize_zh(query)
        scores: list[tuple[int, float]] = []
        k1, b = 1.5, 0.75
        for idx, tf in enumerate(self.tfs):
            dl = len(self.toks[idx]) or 1
            s = 0.0
            for w in q_toks:
                f = tf.get(w, 0)
                if not f:
                    continue
                idf = math.log((self.N - self.df[w] + 0.5) / (self.df[w] + 0.5) + 1.0)
                s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / self.avgdl))
            if s > 0:
                scores.append((self.ids[idx], s))
        scores.sort(key=lambda x: -x[1])
        return scores[:top_k]


def load_pure_criminal_21() -> list[dict[str, Any]]:
    lex = json.loads((ROOT / "data" / "benchmarks" / "lexrag_full" / "dataset.json").read_text(encoding="utf-8"))
    out = []
    for conv in lex:
        turns = conv.get("conversation") or []
        if len(turns) != 5:
            continue
        ok = True
        for t in turns:
            arts = t.get("article") or []
            if isinstance(arts, str):
                arts = [arts]
            if not any(("刑法" in str(a) and "刑事诉讼法" not in str(a)) for a in arts):
                ok = False
                break
        if ok:
            out.append(conv)
    return out


def extract_gold_nums(turn: dict[str, Any]) -> list[int]:
    arts = turn.get("article") or []
    if isinstance(arts, str):
        arts = [arts]
    nums: list[int] = []
    for a in arts:
        s = str(a)
        if "刑法" in s and "刑事诉讼法" not in s:
            n = parse_article_number(s)
            if n and n not in nums:
                nums.append(n)
    return nums


def build_451_criminal_corpus(cache_dir: Path) -> tuple[list[int], list[str], np.ndarray, SimpleBM25]:
    raw = json.loads((ROOT / "data" / "criminal_graph_bench" / "criminal_law_processed.json").read_text(encoding="utf-8"))
    ids: list[int] = []
    texts: list[str] = []
    for item in raw:
        aid = int(item["id"])
        parts = []
        for sub in item.get("items") or []:
            crimes = "、".join(sub.get("crime") or [])
            txt = str(sub.get("text") or "").replace("\n", "")
            parts.append(f"【{crimes}】{txt}" if crimes else txt)
        full_text = f"《中华人民共和国刑法》第{aid}条 " + " ".join(parts)
        ids.append(aid)
        texts.append(full_text)

    vec_cache = cache_dir / "criminal_451_emb_v3.npy"
    if vec_cache.exists():
        mat = np.load(vec_cache)
    else:
        print("Embedding 451 PRC Criminal Law articles (cached locally)...", flush=True)
        mat = _embed_batch(texts)
        np.save(vec_cache, mat)
    bm25 = SimpleBM25(list(zip(ids, texts)))
    return ids, texts, mat, bm25


def rewrite_multiturn_queries(convs: list[dict[str, Any]], cache_path: Path) -> dict[str, dict[str, str]]:
    """Faithfully resolve multi-turn references & extract criminal-law query terms without overreach drift."""
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    client = _deepseek_client()
    sys_prompt = (
        "你是中国刑法多轮咨询的保真查询改写器。只输出 JSON：{\"standalone_query\":\"...\",\"legal_focus\":\"...\",\"likely_charges\":[\"...\"]}。\n"
        "要求：\n"
        "1. 结合前文对话，把当前用户提问中的省略主语、代词（如“他”“这种情况”“这样判多久”）补全为独立可读的完整刑法问题；\n"
        "2. 严禁虚构用户未提及的事实；\n"
        "3. legal_focus 明确指出本轮具体在问什么刑法焦点（例如：具体罪名构成、自首第67条、缓刑第72条、主从犯第26/27条、累犯第65条、正当防卫第20条、易混罪名辨析等）；\n"
        "4. likely_charges 给出最多 2 个最可能涉及的中国刑法具体罪名（如“盗窃罪”、“诈骗罪”、“信用卡诈骗罪”，仅在问罪名时填，纯问总则量刑制度可留空数组）。"
    )

    tasks: list[tuple[str, str, list[dict[str, str]]]] = []
    for conv in convs:
        cid = str(conv["id"])
        hist: list[dict[str, str]] = []
        for t_idx, turn in enumerate(conv["conversation"], start=1):
            key = f"{cid}_t{t_idx}"
            tasks.append((key, turn["user"], list(hist)))
            hist.append({"user": turn["user"], "assistant": turn["assistant"][:220]})

    def _run_one(item: tuple[str, str, list[dict[str, str]]]) -> tuple[str, dict[str, Any]]:
        key, user_q, hist = item
        hist_str = "\n".join(f"第{i+1}轮 用户：{h['user']}\n律师摘要：{h['assistant']}" for i, h in enumerate(hist))
        prompt = f"【前文对话历史】\n{hist_str or '（首轮无历史）'}\n\n【本轮用户最新提问】\n{user_q}"
        try:
            resp = client.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(resp.choices[0].message.content or "{}")
            return key, {
                "raw_user": user_q,
                "standalone_query": str(parsed.get("standalone_query") or user_q),
                "legal_focus": str(parsed.get("legal_focus") or ""),
                "likely_charges": [str(c) for c in (parsed.get("likely_charges") or []) if str(c).strip()][:2],
            }
        except Exception:
            return key, {"raw_user": user_q, "standalone_query": user_q, "legal_focus": "", "likely_charges": []}

    print(f"Rewriting {len(tasks)} multi-turn queries with deepseek-chat (4 workers)...", flush=True)
    results: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for fut in as_completed([pool.submit(_run_one, it) for it in tasks]):
            k, val = fut.result()
            results[k] = val
    cache_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def acl_hierargraph_retrieve(
    eng: CriminalHierarGraphEngine,
    query_vec: np.ndarray,
    query_text: str,
    likely_charges: list[str],
    top_k: int = 10,
) -> list[tuple[int, float]]:
    """Real Criminal HierarGraph 3-route retrieval (R_com U R_sem U R_chg) returning ranked criminal article IDs."""
    # Precompute normalized query vector
    qv = query_vec / (np.linalg.norm(query_vec) or 1.0)
    law_scores: dict[int, float] = defaultdict(float)

    def _add_case_laws(cid: str, weight: float) -> None:
        for lid, _ in eng.out_edges.get(cid, {}).get("RELATES_TO_LAW") or []:
            info = eng.nodes_data.get(lid) or {}
            entry = _parse_entry_int(str((info.get("data") or {}).get("entry") or lid))
            if entry:
                law_scores[entry] += weight

    # Route 1: R_com (Top-3 Communities -> Top-6 member Cases -> RELATES_TO_LAW)
    c_mat = eng.vec_mats.get("Cluster")
    c_ids = eng.vec_ids.get("Cluster") or []
    if c_mat is not None and len(c_ids):
        c_sims = c_mat @ qv
        top_c = np.argsort(-c_sims)[:3]
        case_id_to_idx = {nid: idx for idx, nid in enumerate(eng.vec_ids.get("Cases") or [])}
        case_mat = eng.vec_mats.get("Cases")
        for ci in top_c:
            cl_id = c_ids[int(ci)]
            cl_sim = max(0.0, float(c_sims[int(ci)]))
            members = eng.cluster_members.get(cl_id) or []
            if case_mat is not None and members:
                m_idxs = [case_id_to_idx[m] for m in members if m in case_id_to_idx]
                if m_idxs:
                    sub_sims = case_mat[m_idxs] @ qv
                    top_m = np.argsort(-sub_sims)[:6]
                    for rank_pos, ti in enumerate(top_m):
                        cid = eng.vec_ids["Cases"][m_idxs[int(ti)]]
                        _add_case_laws(cid, (0.55 * max(0.0, float(sub_sims[int(ti)])) + 0.15 * cl_sim) / (1.0 + 0.2 * rank_pos))

    # Route 2: R_sem (Direct Top-12 Semantic Similar Real Cases -> RELATES_TO_LAW)
    case_mat = eng.vec_mats.get("Cases")
    case_ids = eng.vec_ids.get("Cases") or []
    if case_mat is not None and len(case_ids):
        sims = case_mat @ qv
        top_cases = np.argsort(-sims)[:12]
        for rank_pos, idx in enumerate(top_cases):
            cid = case_ids[int(idx)]
            sim = max(0.0, float(sims[int(idx)]))
            _add_case_laws(cid, (1.15 * sim) / (1.0 + 0.18 * rank_pos))

    # Route 3: R_chg (Charge Anchor -> RELATED_CRIME in_edges -> Law) + Direct Laws Vector
    crime_ids = eng.vec_ids.get("Crimes") or []
    for ch in likely_charges:
        ch_clean = ch.replace("罪", "").strip()
        if not ch_clean:
            continue
        for cr_id in crime_ids:
            cname = str((eng.nodes_data.get(cr_id, {}).get("data") or {}).get("name") or "")
            if ch_clean in cname or cname.replace("罪", "") == ch_clean:
                for lid, _ in eng.in_edges.get(cr_id, {}).get("RELATED_CRIME") or []:
                    entry = _parse_entry_int(str((eng.nodes_data.get(lid, {}).get("data") or {}).get("entry") or lid))
                    if entry:
                        law_scores[entry] += 1.8

    # Also blend direct Laws-node cosine similarity inside HierarGraph
    law_mat = eng.vec_mats.get("Laws")
    law_ids = eng.vec_ids.get("Laws") or []
    if law_mat is not None and len(law_ids):
        lsims = law_mat @ qv
        for rank_pos, idx in enumerate(np.argsort(-lsims)[:8]):
            lid = law_ids[int(idx)]
            entry = _parse_entry_int(str((eng.nodes_data.get(lid, {}).get("data") or {}).get("entry") or lid))
            if entry:
                law_scores[entry] += (0.85 * max(0.0, float(lsims[int(idx)]))) / (1.0 + 0.2 * rank_pos)

    ranked = sorted(law_scores.items(), key=lambda x: -x[1])
    return ranked[:top_k]


def rrf_fuse(rankings: list[tuple[list[int], float]], k: int = 30) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for rank_list, weight in rankings:
        for pos, item in enumerate(rank_list, start=1):
            scores[item] += weight / (k + pos)
    return [item for item, _ in sorted(scores.items(), key=lambda x: -x[1])]


def score_ranking(pred: list[int], gold: list[int]) -> dict[str, float]:
    gset = set(gold)
    if not gset:
        return {"hit1": 0.0, "hit3": 0.0, "hit5": 0.0, "recall5": 0.0, "mrr": 0.0}
    top1 = pred[:1]
    top3 = pred[:3]
    top5 = pred[:5]
    mrr = 0.0
    for idx, aid in enumerate(pred[:10], start=1):
        if aid in gset:
            mrr = 1.0 / idx
            break
    return {
        "hit1": 1.0 if any(x in gset for x in top1) else 0.0,
        "hit3": 1.0 if any(x in gset for x in top3) else 0.0,
        "hit5": 1.0 if any(x in gset for x in top5) else 0.0,
        "recall5": len(gset & set(top5)) / len(gset),
        "mrr": mrr,
    }


def run_2026_practice_drift_audit(convs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Audit known 2026 legal-practice / judicial-interpretation drift cases inside the 21 conversations."""
    target_ids = {949, 818, 263, 517, 457}
    by_id = {c["id"]: c for c in convs if c["id"] in target_ids}
    client = _deepseek_client()
    audits = []
    for cid in sorted(by_id):
        c = by_id[cid]
        t1 = c["conversation"][0]
        user_q = t1["user"]
        ds_ans = t1["assistant"]
        ds_arts = t1.get("article") or []
        prompt = (
            f"用户问题：{user_q}\n"
            f"历史数据集标注法条：{ds_arts}\n"
            f"历史数据集原回答：{ds_ans}\n\n"
            "请以 2026 年现行有效中国《刑法》及最新两高司法解释为准，输出 JSON：\n"
            "{\"has_practice_or_statute_drift\": true/false, \"drift_type\": \"judicial_threshold_update|subarticle_precision|amendment_update|none\", "
            "\"dataset_issue\": \"一句话指出旧数据集回答/标注与2026现行实务的出入（无出入填无）\", "
            "\"correct_2026_position\": \"按2026现行有效法律与司法解释的准确口径（含精确条号与门槛）\"}"
        )
        resp = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {"role": "system", "content": "你是中国刑法实务审校专家，精通2026现行刑法（含刑修十一、十二）及两高最新司法解释。只输出JSON。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=700,
            response_format={"type": "json_object"},
        )
        raw_json = resp.choices[0].message.content or "{}"
        try:
            info = json.loads(raw_json)
        except Exception:
            info = {"has_practice_or_statute_drift": None, "drift_type": "parse_fallback", "dataset_issue": raw_json[:200], "correct_2026_position": ""}
        audits.append({
            "conv_id": cid,
            "user_turn1": user_q,
            "dataset_articles": ds_arts,
            **info,
        })
    return audits


def main() -> None:
    t0 = time.perf_counter()
    out_dir = ROOT / "data" / "benchmarks" / "lexrag_criminal_21"
    out_dir.mkdir(parents=True, exist_ok=True)

    convs = load_pure_criminal_21()
    assert len(convs) == 21, f"Expected 21 pure criminal conversations, got {len(convs)}"
    print(f"Loaded {len(convs)} pure-criminal 5-turn conversations ({len(convs)*5} turns).", flush=True)

    # 1. Load 451 criminal articles + ACL HierarGraph 1024-dim vector engine
    law_ids_451, law_texts_451, law_mat_451, bm25_451 = build_451_criminal_corpus(out_dir)
    eng = CriminalHierarGraphEngine(ROOT, temporal_store=TemporalVersionStore())
    eng.ensure_graph_loaded()
    print(f"ACL HierarGraph loaded: mode={eng.backend_mode}, stats={eng.graph_stats}", flush=True)

    # 2. Multi-turn faithful query rewrite (cached)
    rewrites = rewrite_multiturn_queries(convs, out_dir / "rewrites_105.json")

    # 3. Embed all 105 raw queries & 105 rewritten queries (cached)
    raw_keys = []
    raw_texts = []
    rw_texts = []
    for c in convs:
        for t_idx, turn in enumerate(c["conversation"], start=1):
            k = f"{c['id']}_t{t_idx}"
            raw_keys.append(k)
            raw_texts.append(turn["user"])
            rw_info = rewrites[k]
            rw_texts.append(f"{rw_info['standalone_query']} {rw_info['legal_focus']}".strip())

    raw_vec_cache = out_dir / "raw_q_105.npy"
    rw_vec_cache = out_dir / "rw_q_105.npy"
    if raw_vec_cache.exists() and rw_vec_cache.exists():
        raw_vecs = np.load(raw_vec_cache)
        rw_vecs = np.load(rw_vec_cache)
    else:
        print("Embedding 105 raw + 105 rewritten queries via text-embedding-v3...", flush=True)
        raw_vecs = _embed_batch(raw_texts)
        rw_vecs = _embed_batch(rw_texts)
        np.save(raw_vec_cache, raw_vecs)
        np.save(rw_vec_cache, rw_vecs)

    # 4. Run all 4 Arms across all 105 turns!
    arms = ["arm1_naive_single_vec", "arm2_mt_flat_hybrid", "arm3_mt_acl_graph_only", "arm4_ours_acl_graph_plus_general"]
    per_turn_rows: list[dict[str, Any]] = []

    idx_cursor = 0
    for c in convs:
        prev_gold: set[int] = set()
        for t_idx, turn in enumerate(c["conversation"], start=1):
            key = raw_keys[idx_cursor]
            q_raw = raw_texts[idx_cursor]
            q_rw = rw_texts[idx_cursor]
            v_raw = raw_vecs[idx_cursor]
            v_rw = rw_vecs[idx_cursor]
            rw_info = rewrites[key]
            idx_cursor += 1

            gold = extract_gold_nums(turn)
            is_special = any(n >= 102 for n in gold)
            is_general = all(n <= 101 for n in gold)
            is_switch = (t_idx > 1) and (set(gold) != prev_gold)
            prev_gold = set(gold)

            # Arm 1: Naive Single-Turn Vector RAG (raw utterance -> 451 articles)
            sims1 = law_mat_451 @ v_raw
            pred1 = [law_ids_451[int(i)] for i in np.argsort(-sims1)[:10]]

            # Arm 2: Multi-Turn Faithful Rewrite + Flat Hybrid (BM25 + Vector RRF, NO Graph)
            sims2 = law_mat_451 @ v_rw
            vec2 = [law_ids_451[int(i)] for i in np.argsort(-sims2)[:20]]
            bm2 = [aid for aid, _ in bm25_451.search(q_rw, top_k=20)]
            pred2 = rrf_fuse([(vec2, 1.0), (bm2, 0.75)], k=30)[:10]

            # Arm 3: Multi-Turn Rewrite + Pure ACL HierarGraph (R_com U R_sem U R_chg)
            acl_ranked = acl_hierargraph_retrieve(eng, v_rw, q_rw, rw_info.get("likely_charges") or [], top_k=15)
            pred3 = [aid for aid, _ in acl_ranked][:10]

            # Arm 4: Ours Full — Dual-Channel General/Special Intent-Gated Routing + HierarGraph Fusion
            #  - Turn 1 & Special-Part crime-characterization turns: HierarGraph leads + 451 Hybrid fusion.
            #  - Follow-up General-Part doctrine turns (t_idx > 1, e.g. 自首/坦白/缓刑/累犯/主从犯/正当防卫/单位犯罪):
            #    HierarGraph indexes Special Part (Arts 102-452) only, so giving it positive RRF weight on General-Part
            #    follow-ups crowds out General-Part targets from Rank #1. Route primary ranking cleanly to 451 Hybrid!
            gen_cues = (
                "自首", "坦白", "立功", "缓刑", "累犯", "假释", "减刑", "主犯", "从犯", "胁从犯", "教唆",
                "共同犯罪", "正当防卫", "紧急避险", "防卫过当", "未遂", "中止", "预备", "没收财产",
                "追缴", "减轻处罚", "从轻处罚", "免除处罚", "单位犯罪", "追诉时效", "前科", "征信",
                "故意犯罪", "过失犯罪", "刑事责任年龄", "数罪并罚", "既遂",
            )
            charge_ask_re = re.compile(r"(涉及[哪那]些罪|构成什么罪|定什么罪|算什么罪|会被怎样处罚|判几年|判多久|进去几年)")
            current_focus_text = f"{q_raw} {rw_info.get('legal_focus') or ''}"
            is_general_followup = (
                any(kw in current_focus_text for kw in gen_cues)
                and not bool(charge_ask_re.search(q_raw))
            )
            if is_general_followup:
                pred4 = rrf_fuse([(vec2, 1.0), (bm2, 0.75)], k=30)[:10]
            else:
                pred4 = rrf_fuse([(pred3, 1.25), (vec2, 0.90), (bm2, 0.65)], k=28)[:10]

            preds = {
                "arm1_naive_single_vec": pred1,
                "arm2_mt_flat_hybrid": pred2,
                "arm3_mt_acl_graph_only": pred3,
                "arm4_ours_acl_graph_plus_general": pred4,
            }
            scores = {a: score_ranking(preds[a], gold) for a in arms}
            per_turn_rows.append({
                "key": key,
                "conv_id": c["id"],
                "turn": t_idx,
                "raw_user": q_raw,
                "rewritten": q_rw,
                "likely_charges": rw_info.get("likely_charges") or [],
                "gold": gold,
                "is_special": is_special,
                "is_general": is_general,
                "is_switch": is_switch,
                "preds_top5": {a: preds[a][:5] for a in arms},
                "scores": scores,
            })

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(subset))
        res: dict[str, Any] = {"turns": len(subset)}
        for a in arms:
            res[a] = {
                m: round(sum(r["scores"][a][m] for r in subset) / n, 4)
                for m in ("hit1", "hit3", "hit5", "recall5", "mrr")
            }
        return res

    summary = {
        "overall_105_turns": _agg(per_turn_rows),
        "turn1_21_turns": _agg([r for r in per_turn_rows if r["turn"] == 1]),
        "turn2_to_5_84_turns": _agg([r for r in per_turn_rows if r["turn"] > 1]),
        "special_part_turns": _agg([r for r in per_turn_rows if r["is_special"]]),
        "general_part_turns": _agg([r for r in per_turn_rows if r["is_general"]]),
        "cross_turn_switch_turns": _agg([r for r in per_turn_rows if r["is_switch"]]),
    }

    # 5. Run 2026 Legal-Practice & New/Old Law Drift Audit on representative cases (cached if already audited)
    existing_rep_p = out_dir / "eval_report.json"
    cached_audits = []
    if existing_rep_p.exists():
        try:
            cached_audits = json.loads(existing_rep_p.read_text(encoding="utf-8")).get("legal_practice_drift_audit") or []
        except Exception:
            cached_audits = []
    if len(cached_audits) >= 5:
        drift_audits = cached_audits
    else:
        print("Auditing 2026 legal-practice & statute drift on key cases...", flush=True)
        drift_audits = run_2026_practice_drift_audit(convs)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "CSHaitao/LexRAG Pure-Criminal 5-Turn Subset (21 conversations, 105 turns)",
        "acl_graph_mode": eng.backend_mode,
        "acl_graph_stats": eng.graph_stats,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "legal_practice_drift_audit": drift_audits,
        "per_turn": per_turn_rows,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print clean summary table
    def _p(v: float) -> str:
        return f"{v*100:.1f}%"

    print("\n================ LexRAG-Criminal-21 (105 轮) 四臂实测汇总 ================")
    for slice_name, sl in summary.items():
        print(f"\n[{slice_name}] (n={sl['turns']} 轮)")
        for a in arms:
            m = sl[a]
            print(f"  {a:34s} | Hit@1={_p(m['hit1']):6s} | Hit@3={_p(m['hit3']):6s} | Hit@5={_p(m['hit5']):6s} | Rec@5={_p(m['recall5']):6s} | MRR={m['mrr']:.3f}")

    print("\n=== 2026 现行实务/新旧法出入抽检 ===")
    for d in drift_audits:
        print(f"  id={d['conv_id']} | drift={d.get('has_practice_or_statute_drift')} ({d.get('drift_type')}) | {d.get('dataset_issue')} -> {str(d.get('correct_2026_position',''))[:90]}")

    print(f"\nSaved full report to {out_dir / 'eval_report.json'} in {report['elapsed_sec']}s")


if __name__ == "__main__":
    main()
