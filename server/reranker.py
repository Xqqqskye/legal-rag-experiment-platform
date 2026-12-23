"""Pluggable reranking backends for legal RAG candidates.

Supports four modes so interactive chat, single-query debugging, and A/B
experiments can directly compare latency and precision:
- ``direct_rrf``: zero-latency RRF rank ordering.
- ``dashscope_rerank``: DashScope gte-rerank API (with safe fallback).
- ``local_cross_encoder``: local cross-encoder (or deterministic lexical/dense
  cross-feature scorer when no local model weights are cached).
- ``llm_rerank``: LLM applicability reranking (delegated to server.pipeline).
"""

from __future__ import annotations

import math
import os
import re
import time
from typing import Any

import httpx

ALLOWED_RERANK_MODES = (
    "direct_rrf",
    "dashscope_rerank",
    "local_cross_encoder",
    "llm_rerank",
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]{2}|[\u4e00-\u9fff]")
_ARTICLE_REF_RE = re.compile(r"第[零一二三四五六七八九十百千0-9]+条")
_LOCAL_CE_CACHE: dict[str, Any] = {}


def _httpx_trust_env() -> bool:
    return os.getenv("LLM_TRUST_ENV", os.getenv("DASHSCOPE_TRUST_ENV", "false")).strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _tokenize_zh(text: str) -> set[str]:
    lowered = str(text or "").lower()
    tokens: set[str] = set()
    # Include both single CJK chars and CJK bigrams for stronger Chinese phrase matching.
    for chunk in re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]+", lowered):
        if chunk.isascii():
            tokens.add(chunk)
        else:
            if len(chunk) == 1:
                tokens.add(chunk)
            else:
                for i in range(len(chunk) - 1):
                    tokens.add(chunk[i : i + 2])
                for ch in chunk:
                    tokens.add(ch)
    return tokens


def _cross_feature_score(query: str, analysis: dict[str, Any], candidate: dict[str, Any]) -> tuple[float, str]:
    """Deterministic cross-feature scorer used as fast local reranker/fallback."""
    title = str(candidate.get("title") or "")
    text = str(candidate.get("text") or "")
    doc_text = f"{title} {text}"
    query_parts = [query]
    for issue in analysis.get("legal_issues") or []:
        if isinstance(issue, str) and issue.strip():
            query_parts.append(issue.strip())
    full_query = " ".join(query_parts)

    q_tokens = _tokenize_zh(full_query)
    t_tokens = _tokenize_zh(title)
    d_tokens = _tokenize_zh(doc_text[:1500])

    if not q_tokens:
        overlap = 0.0
        title_overlap = 0.0
    else:
        overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
        title_overlap = len(q_tokens & t_tokens) / max(1, min(len(q_tokens), 12))

    # Bonus for exact article number match or multi-branch consensus.
    q_articles = set(_ARTICLE_REF_RE.findall(full_query))
    d_articles = set(_ARTICLE_REF_RE.findall(doc_text))
    article_bonus = 0.18 if (q_articles and (q_articles & d_articles)) else 0.0

    ranks = candidate.get("ranks") or candidate.get("retrieval_ranks") or {}
    branch_bonus = min(0.16, 0.05 * max(0, len(ranks) - 1))
    rrf_val = float(candidate.get("rrf") or 0.0)
    rrf_norm = min(1.0, rrf_val * 28.0)

    raw = 0.42 * overlap + 0.22 * title_overlap + 0.24 * rrf_norm + article_bonus + branch_bonus
    score = round(max(1.0, min(99.0, 100.0 * (1.0 - math.exp(-2.1 * raw)))), 2)
    reasons = []
    if article_bonus > 0:
        reasons.append("精确命中目标条号")
    if title_overlap >= 0.25:
        reasons.append("标题与争点高重合")
    if len(ranks) >= 2:
        reasons.append(f"多路召回共识({len(ranks)}路)")
    if not reasons:
        reasons.append("词法与语义综合交叉打分")
    return score, "；".join(reasons)


def _try_sentence_transformer_ce(model_name: str, query: str, candidates: list[dict[str, Any]]) -> list[float] | None:
    if not model_name:
        return None
    try:
        model = _LOCAL_CE_CACHE.get(model_name)
        if model is None:
            from sentence_transformers import CrossEncoder  # type: ignore

            # Never block on silent internet downloads during interactive requests unless explicitly allowed.
            local_only = os.getenv("LOCAL_RERANK_ALLOW_DOWNLOAD", "false").strip().lower() not in {"1", "true", "yes"}
            model = CrossEncoder(model_name, local_files_only=local_only)
            _LOCAL_CE_CACHE[model_name] = model
        pairs = [(query, f"{item.get('title', '')}\n{str(item.get('text', ''))[:1000]}") for item in candidates]
        scores = model.predict(pairs)
        return [float(s) for s in scores]
    except Exception:
        return None


def _dashscope_gte_rerank(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    top_n: int,
    model_name: str | None = None,
    timeout_seconds: float | None = None,
) -> list[dict[str, Any]]:
    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DASHSCOPE_API_KEY 未配置，无法调用 DashScope Rerank API")
    model = (model_name or os.getenv("DASHSCOPE_RERANK_API_MODEL", "gte-rerank-v2")).strip() or "gte-rerank-v2"
    timeout = timeout_seconds or float(os.getenv("RERANK_TIMEOUT_SECONDS", "10"))
    endpoint = os.getenv(
        "DASHSCOPE_RERANK_ENDPOINT",
        "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
    ).strip()
    documents = [f"{item.get('title', '')}\n{str(item.get('text', ''))[:1000]}" for item in candidates]
    payload = {
        "model": model,
        "input": {"query": query, "documents": documents},
        "parameters": {"return_documents": False, "top_n": min(len(documents), max(1, top_n))},
    }
    with httpx.Client(timeout=timeout, trust_env=_httpx_trust_env()) as client:
        response = client.post(
            endpoint,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
        )
    response.raise_for_status()
    body = response.json()
    if body.get("code"):
        raise RuntimeError(f"{body.get('code')}: {body.get('message') or 'DashScope rerank failed'}")
    results = ((body.get("output") or {}).get("results") or [])
    if not results:
        raise RuntimeError("DashScope rerank returned empty results")
    return results


def _build_ranking_entry(
    candidate_id: int,
    item: dict[str, Any],
    *,
    score: float,
    applicability: str,
    reason: str,
) -> dict[str, Any]:
    return {
        "id": candidate_id,
        "title": item.get("title", ""),
        "text": item.get("text", ""),
        "corpus": item.get("corpus", "law"),
        "case_id": item.get("case_id", ""),
        "parent_id": item.get("parent_id", ""),
        "chunk_type": item.get("chunk_type", ""),
        "section": item.get("section", ""),
        "summary_type": item.get("summary_type", ""),
        "law_name": item.get("law_name", ""),
        "article_display": item.get("article_display", ""),
        "expanded_from": item.get("expanded_from", ""),
        "relation_type": item.get("relation_type", ""),
        "effective_date": item.get("effective_date", ""),
        "version_uri": item.get("version_uri", ""),
        "valid_from": item.get("valid_from") or item.get("effective_date") or "",
        "valid_to": item.get("valid_to"),
        "temporal_window": item.get("temporal_window", ""),
        "temporal_slice_status": item.get("temporal_slice_status", ""),
        "is_transitional_rule": bool(item.get("is_transitional_rule")),
        "amendment_note": item.get("amendment_note", ""),
        "retrieval_ranks": item.get("ranks") or item.get("retrieval_ranks") or {},
        "score": round(float(score), 2),
        "applicability": applicability,
        "reason": reason,
        "supports": [],
        "limitations": [],
    }


def rerank_with_backend(
    mode: str,
    query: str,
    analysis: dict[str, Any],
    candidates: list[dict[str, Any]],
    final_top_k: int,
    *,
    rerank_model: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run non-LLM rerankers (direct_rrf, dashscope_rerank, local_cross_encoder).

    Returns ``(ranking, meta)`` where ``meta`` includes backend, model,
    elapsed_sec, and whether fallback occurred.
    """
    started = time.perf_counter()
    pool = candidates[:20]
    if not pool:
        return [], {"mode": mode, "backend": mode, "degraded": False, "elapsed_sec": 0.0}

    if mode == "dashscope_rerank":
        try:
            api_model = (rerank_model if rerank_model and "rerank" in rerank_model.lower() else None) or os.getenv(
                "DASHSCOPE_RERANK_API_MODEL", "gte-rerank-v2"
            )
            results = _dashscope_gte_rerank(query, pool, top_n=final_top_k, model_name=api_model)
            ranking: list[dict[str, Any]] = []
            seen: set[int] = set()
            for row in results:
                idx = int(row.get("index", -1))
                if not (0 <= idx < len(pool)) or idx in seen:
                    continue
                seen.add(idx)
                rel = float(row.get("relevance_score") or 0.0)
                score = round(max(1.0, min(100.0, rel * 100.0 if rel <= 1.0 else rel)), 2)
                ranking.append(
                    _build_ranking_entry(
                        idx + 1,
                        pool[idx],
                        score=score,
                        applicability=f"专业重排({api_model})",
                        reason=f"DashScope {api_model} 相关性得分 {rel:.4f}",
                    )
                )
            if ranking:
                return ranking[:final_top_k], {
                    "mode": mode,
                    "backend": f"dashscope:{api_model}",
                    "model": api_model,
                    "degraded": False,
                    "elapsed_sec": round(time.perf_counter() - started, 3),
                }
        except Exception as exc:
            # Degrade cleanly to local cross-feature scorer instead of failing the request.
            scored = []
            for index, item in enumerate(pool, start=1):
                sc, reason = _cross_feature_score(query, analysis, item)
                scored.append((sc, index, item, reason))
            scored.sort(key=lambda row: row[0], reverse=True)
            ranking = [
                _build_ranking_entry(
                    index,
                    item,
                    score=sc,
                    applicability="专业重排降级(本地交叉特征)",
                    reason=f"远程 Rerank 降级：{reason}",
                )
                for sc, index, item, reason in scored[:final_top_k]
            ]
            return ranking, {
                "mode": mode,
                "backend": "local_cross_feature_fallback",
                "degraded": True,
                "error": str(exc)[:240],
                "elapsed_sec": round(time.perf_counter() - started, 3),
            }

    if mode == "local_cross_encoder":
        local_model = os.getenv("LOCAL_RERANK_MODEL", "").strip()
        ce_scores = _try_sentence_transformer_ce(local_model, query, pool) if local_model else None
        if ce_scores is not None:
            scored = []
            for index, (item, raw_score) in enumerate(zip(pool, ce_scores), start=1):
                prob = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, raw_score))))
                scored.append((prob * 100.0, index, item, f"Cross-Encoder({local_model}) logit={raw_score:.3f}"))
            scored.sort(key=lambda row: row[0], reverse=True)
            ranking = [
                _build_ranking_entry(
                    index,
                    item,
                    score=sc,
                    applicability="本地 Cross-Encoder 重排",
                    reason=reason,
                )
                for sc, index, item, reason in scored[:final_top_k]
            ]
            return ranking, {
                "mode": mode,
                "backend": f"cross_encoder:{local_model}",
                "model": local_model,
                "degraded": False,
                "elapsed_sec": round(time.perf_counter() - started, 3),
            }

        scored = []
        for index, item in enumerate(pool, start=1):
            sc, reason = _cross_feature_score(query, analysis, item)
            scored.append((sc, index, item, reason))
        scored.sort(key=lambda row: row[0], reverse=True)
        ranking = [
            _build_ranking_entry(
                index,
                item,
                score=sc,
                applicability="轻量交叉特征重排",
                reason=reason,
            )
            for sc, index, item, reason in scored[:final_top_k]
        ]
        return ranking, {
            "mode": mode,
            "backend": "local_cross_feature",
            "degraded": False,
            "elapsed_sec": round(time.perf_counter() - started, 3),
        }

    # Default: direct_rrf
    ranking = [
        _build_ranking_entry(
            index,
            item,
            score=round(float(item.get("rrf") or 0.0) * 1000, 2),
            applicability="RRF 直接排序",
            reason="已跳过精排，按多路 RRF 融合顺序选取",
        )
        for index, item in enumerate(pool[:final_top_k], start=1)
    ]
    return ranking, {
        "mode": "direct_rrf",
        "backend": "direct_rrf",
        "degraded": False,
        "elapsed_sec": round(time.perf_counter() - started, 3),
    }
