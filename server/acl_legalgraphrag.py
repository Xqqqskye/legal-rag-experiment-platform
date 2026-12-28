"""Complete Live ACL 2026 LegalGraphRAG Replication Engine for the Demo Platform.

Faithfully implements the full 3-Agent pipeline of:
  *LegalGraphRAG: Hierarchical Legal Graph Retrieval-Augmented Generation*
  (ACL 2026 Main Long, DOI: 10.18653/v1/2026.acl-long.1738, XMUDeepLIT/LegalGraphRAG)

Architecture:
  - 3-Layer HierarGraph (15,196 nodes / 73,349 edges / 61 Louvain communities):
      * Fact Layer:     Cases (14,047) -RELATES_TO_LAW-> Laws (487) -RELATED_CRIME-> Crimes (601)
      * Ontology Layer: Cases -SIMILAR_TO (kNN=3)-> Cases; Cases -BELONGS_TO-> Cluster (61)
      * Rule Layer:     Atomic `judge_dep` diagnostic checklists + `related_laws` on Laws nodes
  - 3-Agent Closed Loop:
      1. Ontology Feature Extraction (4 legal dimensions)
      2. Researcher: R(q) = R_com(q) ∪ R_sem(q) ∪ R_chg(q)
      3. Auditor:    supports 3 live modes:
           - `full`: original ACL 2026 parallel per-clause `judge_dep` checklist pruning
           - `soft`: upgraded 1-call batch soft-auditor with Top-1 anti-overpruning guard
           - `none`: w/o Auditor ablation
      4. Adjudicator: structured charge + article + imprisonment term + reasoning +
                      deterministic faithfulness check (+ optional Criminal-Law date hard-filter).

Runtime storage fallback:
  - Locally loads the full built `deepseek_hierargraph.pkl` with exact 1024-dim cosine search
    via DashScope `text-embedding-v3`.
  - When `.pkl` is absent (e.g., fresh GitHub clone), gracefully falls back to lexical BM25
    over `hierargraph_viz.json` or bundled `data/acl2026_repro/criminal_law_processed.json`
    so the Demo remains fully interactive out of the box.
"""

from __future__ import annotations

import ast
import heapq
import json
import math
import os
import pickle
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import requests
from openai import OpenAI

from server.temporal_version_store import TemporalVersionStore


_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")
_ENTRY_NUM_RE = re.compile(r"(\d{1,4})")

_CRIMINAL_TEMPORAL_FAMILIES = {
    "criminal_age_responsibility",
    "criminal_drunk_driving",
    "criminal_high_altitude_throwing",
    "criminal_bribery_threshold",
    "criminal_private_enterprise_corruption",
    "criminal_retroactivity_principle",
}

# Authentic ACL 2026 Chinese prompts (aligned with XMUDeepLIT/LegalGraphRAG core/prompt)
_ACL_FEATURES_SYSTEM = (
    "你是中国刑事法律案情特征提取专家。请严格从给定案情中针对指定被告人抽取四维法学本体特征，只输出 JSON 对象，"
    "字段固定为：defendant_info（被告人身份/前科/年龄等字符串数组）、criminal_acts（具体犯罪行为与手段数组）、"
    "victim_property_details（被害人/场所/财物/伤情/数额特征数组）、intent_remorse（主观故意/过失/自首/退赔/谅解等数组）。"
    "每项用简短中文法学短语，禁止虚构案情中未提及的事实。"
)

_ACL_CHARGE_ANCHOR_SYSTEM = (
    "你是中国刑法罪名预判助手。根据案情事实，预判该被告人最可能触犯的 1 至 4 个中国《刑法》分则具体罪名。"
    "只输出 JSON 对象：{\"charges\": [\"罪名1\", \"罪名2\"]}，每个罪名以“罪”结尾。"
)

_ACL_CLUSTER_RERANK_SYSTEM = (
    "你是刑事法律案例社区重排器。根据待判案件的四维特征描述，对候选社区主题摘要按相关性从高到低排序。"
    "只输出 JSON：{\"rank\": [最相关code, 次相关code, ...]}，code 必须来自输入。"
)

_ACL_CHECKLIST_ITEM_SYSTEM = (
    "你是中国刑法构成要件审查器（Auditor）。请根据给定刑法条文内容、关联司法解释与案件事实，"
    "判断该条文中的指定构成要件要素在本案中是否满足。只输出 JSON：{\"satisfied\": true/false, \"reason\": \"一句话依据\"}。"
)

_ACL_ARTICLE_VERDICT_SYSTEM = (
    "你是中国刑法法条适用性终审审查器（Auditor）。结合案件事实、刑法条文正文以及已完成核验的"
    "【已满足要素】与【未满足要素】，综合判断该刑法条文是否适用于本案被告人。"
    "只输出 JSON：{\"applicable\": true/false, \"reason\": \"简明法律依据\"}。"
)

_ACL_SOFT_AUDITOR_SYSTEM = (
    "你是升级版轻量刑事法条批审器（Soft-Auditor）。你将一次性审查全部候选刑法条文及其构成要件清单，"
    "避免原版逐条硬删除导致的过度裁剪剪空，同时剔除明显不相关的近似罪干扰法条。"
    "只输出 JSON：{\"verdicts\": [{\"entry\": 264, \"status\": \"applicable\"|\"borderline\"|\"inapplicable\", "
    "\"confidence\": 0-100, \"satisfied_elements\": [...], \"unsatisfied_elements\": [...], \"reason\": \"一句话理由\"}]}。"
    "规则：至少保留 1 条最匹配的法条为 applicable 或 borderline，宁可标为 borderline 也不要全剪空。"
)

_ACL_ADJUDICATOR_SYSTEM = (
    "你是中国刑事审判预测判决器（Adjudicator，ACL 2026 LegalGraphRAG）。"
    "请严格依据提供的【已核验刑法条文】与【参考相似判例】（如有），对被告人作出结构化刑事判决预测。"
    "禁止脱离给定条文编造不存在的刑法条号；若给定条文为空才可谨慎依据刑法常识补充并在 reasoning 中注明。"
    "只输出 JSON：{\"charge_name\": [\"具体罪名\"], \"law_article\": [\"第XXX条\"], "
    "\"term_of_imprisonment\": {\"death_penalty\": false, \"life_penalty\": false, \"imprisonment\": 12}, "
    "\"reasoning\": \"结合构成要件与量刑情节的简明裁判说理（150字内）\"}。"
    "其中 imprisonment 为有期徒刑/拘役预估月数（整数，免刑或无罪填0）。"
)


def _tokenize_zh(text: str) -> list[str]:
    out: list[str] = []
    for seg in _TOKEN_RE.findall(str(text or "").lower()):
        if seg.isascii() or len(seg) == 1:
            out.append(seg)
        else:
            for i in range(len(seg) - 1):
                out.append(seg[i : i + 2])
            out.extend(seg)
    return out


def _parse_entry_int(raw: Any) -> int | None:
    if isinstance(raw, int):
        return raw if raw > 0 else None
    m = _ENTRY_NUM_RE.search(str(raw or ""))
    return int(m.group(1)) if m else None


def _norm_charge(raw: Any) -> str:
    s = str(raw or "").strip().strip("[]'\" ")
    if not s:
        return ""
    return s if (s == "无罪" or s.endswith("罪")) else (s + "罪")


def _parse_list_field(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                val = ast.literal_eval(s)
                if isinstance(val, list):
                    return [str(x).strip() for x in val if str(x).strip()]
            except Exception:
                pass
        return [s]
    return []


def _parse_json_obj(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(text or "").strip(), flags=re.IGNORECASE)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            return {}
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}


def _ontology_query_text(features: dict[str, Any]) -> str:
    return (
        "被告信息：" + ", ".join(_parse_list_field(features.get("defendant_info"))) + "。"
        + "犯罪行为：" + ", ".join(_parse_list_field(features.get("criminal_acts"))) + "。"
        + "犯罪对象特征：" + ", ".join(_parse_list_field(features.get("victim_property_details"))) + "。"
        + "犯罪意图及悔罪表现：" + ", ".join(_parse_list_field(features.get("intent_remorse"))) + "。"
    )


def _find_repro_root(platform_root: Path) -> Path | None:
    for cand in (
        platform_root.parents[2] / "repro_LegalGraphRAG",
        platform_root.parents[1] / "repro_LegalGraphRAG",
        platform_root / "repro_LegalGraphRAG",
    ):
        if (cand / "outputs" / "main_experiment" / "deepseek_hierargraph.pkl").exists() or (
            cand / "outputs" / "main_experiment" / "hierargraph_viz.json"
        ).exists():
            return cand
    return None


class _MemoryBM25:
    """Tiny lexical retriever for portable fallback when vector .pkl is absent."""

    def __init__(self, rows: list[tuple[str, str]]) -> None:
        self.ids = [r[0] for r in rows]
        self.postings: dict[str, dict[int, int]] = {}
        self.lens: list[int] = []
        for i, (_, txt) in enumerate(rows):
            cnt: dict[str, int] = {}
            for tok in _tokenize_zh(txt):
                cnt[tok] = cnt.get(tok, 0) + 1
            self.lens.append(sum(cnt.values()))
            for tok, tf in cnt.items():
                self.postings.setdefault(tok, {})[i] = tf
        self.avg_len = sum(self.lens) / max(1, len(self.lens))

    def search(self, query: str, top_k: int = 5, *, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        q_toks = set(_tokenize_zh(query))
        if not q_toks or not self.ids:
            return []
        total = len(self.ids)
        scores: dict[int, float] = {}
        for tok in q_toks:
            post = self.postings.get(tok)
            if not post:
                continue
            idf = math.log(1.0 + (total - len(post) + 0.5) / (len(post) + 0.5))
            for idx, tf in post.items():
                if allowed_ids is not None and self.ids[idx] not in allowed_ids:
                    continue
                ln = 1.2 * (1.0 - 0.75 + 0.75 * self.lens[idx] / max(1.0, self.avg_len))
                scores[idx] = scores.get(idx, 0.0) + idf * (tf * 2.2 / (tf + ln))
        top = heapq.nlargest(max(1, top_k), ((sc, idx) for idx, sc in scores.items()))
        return [(self.ids[idx], round(float(sc), 4)) for sc, idx in top]


class ACLLegalGraphRAGEngine:
    """Live ACL 2026 LegalGraphRAG 3-Agent engine integrated into the Demo platform."""

    def __init__(
        self,
        platform_root: Path,
        *,
        temporal_store: TemporalVersionStore | None = None,
    ) -> None:
        self.platform_root = Path(platform_root)
        self.bundled_dir = self.platform_root / "data" / "acl2026_repro"
        self.repro_root = _find_repro_root(self.platform_root)
        self.temporal_store = temporal_store

        self._lock = threading.Lock()
        self._graph_loaded = False
        self._overview_loaded = False

        # Graph memory structures (loaded lazily from .pkl or fallback JSON)
        self.backend_mode: str = "uninitialized"  # "hierargraph_pkl_vector" | "hierargraph_json_bm25" | "criminal_law_fallback"
        self.nodes_data: dict[str, dict[str, Any]] = {}
        self.out_edges: dict[str, dict[str, list[tuple[str, dict[str, Any]]]]] = defaultdict(lambda: defaultdict(list))
        self.in_edges: dict[str, dict[str, list[tuple[str, dict[str, Any]]]]] = defaultdict(lambda: defaultdict(list))
        self.cluster_members: dict[str, list[str]] = defaultdict(list)

        # Normalized embedding matrices per node type (when .pkl loaded)
        self.vec_ids: dict[str, list[str]] = {}
        self.vec_mats: dict[str, np.ndarray] = {}
        self.vec_dim: int = 1024

        # BM25 fallbacks
        self.bm25_clusters: _MemoryBM25 | None = None
        self.bm25_cases: _MemoryBM25 | None = None
        self.bm25_crimes: _MemoryBM25 | None = None
        self.bm25_laws: _MemoryBM25 | None = None

        # Pre-computed official benchmark summary & paired 4-arm replay
        self.repro_summary: dict[str, Any] = {}
        self.arm_faithfulness: dict[str, dict[str, Any]] = {}
        self.official_cases: list[dict[str, Any]] = []
        self.official_cases_by_id: dict[str, dict[str, Any]] = {}
        self.valid_law_entries: set[int] = set()
        self.graph_stats: dict[str, Any] = {}

        # Embedding HTTP session (DashScope text-embedding-v3 matching built pkl)
        self._emb_session = requests.Session()
        self._emb_session.trust_env = os.getenv("LLM_TRUST_ENV", "false").strip().lower() in {"1", "true", "yes"}

    # ------------------------------------------------------------------
    # LLM & Embedding Helpers
    # ------------------------------------------------------------------
    def _acl_llm_client(self) -> tuple[OpenAI, str, str]:
        """Prefer DeepSeek (exact paper reproduction model) when configured, else platform DashScope/OpenAI."""
        trust_env = os.getenv("LLM_TRUST_ENV", os.getenv("DASHSCOPE_TRUST_ENV", "false")).strip().lower() in {
            "1",
            "true",
            "yes",
        }
        http_client = httpx.Client(trust_env=trust_env, timeout=60.0)
        ds_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        prefer_ds = os.getenv("ACL_PREFER_DEEPSEEK", "true").strip().lower() not in {"0", "false", "no"}
        if ds_key and prefer_ds:
            base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
            model = os.getenv("ACL_DEEPSEEK_MODEL", "deepseek-chat")
            return OpenAI(api_key=ds_key, base_url=base_url, http_client=http_client, timeout=60.0), model, "deepseek"

        dash_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        if dash_key:
            base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
            model = os.getenv("ACL_DASHSCOPE_MODEL", os.getenv("DASHSCOPE_ANSWER_MODEL", "qwen3.5-27b"))
            return OpenAI(api_key=dash_key, base_url=base_url, http_client=http_client, timeout=60.0), model, "dashscope"

        oa_key = os.getenv("OPENAI_API_KEY", "").strip()
        if oa_key:
            model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
            return OpenAI(api_key=oa_key, http_client=http_client, timeout=60.0), model, "openai"

        raise RuntimeError("未检测到 DEEPSEEK_API_KEY / DASHSCOPE_API_KEY / OPENAI_API_KEY，无法执行实时推理。")

    def _call_json(
        self,
        client: OpenAI,
        model: str,
        system: str,
        user: str,
        *,
        max_tokens: int = 800,
        call_counter: list[int] | None = None,
    ) -> dict[str, Any]:
        if call_counter is not None:
            call_counter[0] += 1
        req: dict[str, Any] = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if model.lower().startswith(("qwen", "farui", "glm")):
            req["extra_body"] = {"enable_thinking": False}
        resp = client.chat.completions.create(**req)
        content = resp.choices[0].message.content or "{}"
        return _parse_json_obj(content)

    def _embed_text(self, text: str) -> np.ndarray | None:
        api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        if not api_key:
            return None
        base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
        emb_model = os.getenv("ACL_EMBEDDING_MODEL", "text-embedding-v3")
        try:
            resp = self._emb_session.post(
                f"{base_url}/embeddings",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": emb_model, "input": [text[:2000]], "dimensions": self.vec_dim},
                timeout=(5, 20),
            )
            resp.raise_for_status()
            rows = resp.json().get("data") or []
            if not rows:
                return None
            vec = np.asarray(rows[0]["embedding"], dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            return (vec / norm) if norm > 0 else vec
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Data & Graph Loading (Lazy, Thread-Safe)
    # ------------------------------------------------------------------
    def _resolve_repro_run_dir(self) -> Path | None:
        for cand in (
            (self.repro_root / "outputs" / "repro_run") if self.repro_root else None,
            self.bundled_dir / "repro_run",
        ):
            if cand is not None and (cand / "repro_summary.json").exists():
                return cand
        return None

    def _resolve_criminal_law_path(self) -> Path | None:
        for cand in (
            (self.repro_root / "datas" / "main_experiment" / "criminal_law_processed.json") if self.repro_root else None,
            self.bundled_dir / "criminal_law_processed.json",
        ):
            if cand is not None and cand.exists():
                return cand
        return None

    def ensure_overview_loaded(self) -> None:
        if self._overview_loaded:
            return
        with self._lock:
            if self._overview_loaded:
                return
            self._load_official_repro_artifacts()
            self._overview_loaded = True

    def _load_official_repro_artifacts(self) -> None:
        law_path = self._resolve_criminal_law_path()
        if law_path:
            try:
                raw_laws = json.loads(law_path.read_text(encoding="utf-8"))
                for item in raw_laws:
                    e = _parse_entry_int(item.get("id"))
                    if e is not None:
                        self.valid_law_entries.add(e)
            except Exception:
                pass

        run_dir = self._resolve_repro_run_dir()
        if not run_dir:
            return
        sum_path = run_dir / "repro_summary.json"
        if sum_path.exists():
            self.repro_summary = json.loads(sum_path.read_text(encoding="utf-8"))

        arm_files = {
            "direct_llm": run_dir / "arm1_direct_results.json",
            "naive_rag": run_dir / "arm2_naive_rag_results.json",
            "legalgraphrag_wo_auditor": run_dir / "arm3_wo_auditor_results.json",
            "legalgraphrag_full": run_dir / "arm4_full_results.json",
        }
        loaded_arms: dict[str, list[dict[str, Any]]] = {}
        for arm_key, fpath in arm_files.items():
            if not fpath.exists():
                continue
            rows = json.loads(fpath.read_text(encoding="utf-8"))
            loaded_arms[arm_key] = rows
            self.arm_faithfulness[arm_key] = self._compute_arm_faithfulness(rows)

        # Build paired 4-arm case list for UI browsing & one-click replay
        ref_rows = loaded_arms.get("legalgraphrag_full") or loaded_arms.get("legalgraphrag_wo_auditor") or []
        by_id_arms: dict[str, dict[str, dict[str, Any]]] = {
            ak: {str(r.get("id")): r for r in rows} for ak, rows in loaded_arms.items()
        }
        cases_out: list[dict[str, Any]] = []
        for row in ref_rows:
            cid = str(row.get("id"))
            gold_charges = [_norm_charge(x) for x in (row.get("true_charge") or []) if _norm_charge(x)]
            gold_laws = sorted(
                {e for x in (row.get("law_article") or []) if (e := _parse_entry_int(x)) is not None}
            )
            term_raw = row.get("term_of_imprisonment") or {}
            def_names = [str(d.get("name") or "被告人") for d in (row.get("judge_res") or [])]

            arm_views: dict[str, Any] = {}
            for ak in ("direct_llm", "naive_rag", "legalgraphrag_wo_auditor", "legalgraphrag_full"):
                ar = by_id_arms.get(ak, {}).get(cid)
                if not ar:
                    continue
                arm_defs = []
                for d in ar.get("judge_res") or []:
                    jr = d.get("judge_result") or {}
                    p_chgs = [_norm_charge(x) for x in _parse_list_field(jr.get("charge_name"))]
                    p_laws = sorted(
                        {e for x in _parse_list_field(jr.get("law_article")) if (e := _parse_entry_int(x)) is not None}
                    )
                    ret_laws = sorted(
                        {e for x in (d.get("retrieved_law_entries") or []) if (e := _parse_entry_int(x)) is not None}
                    )
                    ver_laws = (
                        sorted({e for x in (d.get("verified_law_entries") or []) if (e := _parse_entry_int(x)) is not None})
                        if "verified_law_entries" in d
                        else ret_laws
                    )
                    t_obj = jr.get("term_of_imprisonment") or {}
                    arm_defs.append(
                        {
                            "name": str(d.get("name") or "被告人"),
                            "pred_charges": p_chgs,
                            "pred_laws": p_laws,
                            "retrieved_laws": ret_laws,
                            "verified_laws": ver_laws,
                            "pruned_laws": sorted(set(ret_laws) - set(ver_laws)),
                            "imprisonment": t_obj.get("imprisonment", 0),
                            "charge_exact": set(p_chgs) == set(gold_charges),
                            "law_exact": set(p_laws) == set(gold_laws),
                        }
                    )
                arm_views[ak] = arm_defs

            # Highlight cases where Full vs w/o Auditor or Naive RAG differ
            f_defs = arm_views.get("legalgraphrag_full") or []
            w_defs = arm_views.get("legalgraphrag_wo_auditor") or []
            has_auditor_diff = any(
                (fd["pred_charges"] != wd["pred_charges"] or fd["pred_laws"] != wd["pred_laws"])
                for fd, wd in zip(f_defs, w_defs)
            )
            entry_obj = {
                "case_id": cid,
                "defendants": def_names,
                "fact": str(row.get("fact") or ""),
                "fact_preview": str(row.get("fact") or "").replace("\r", "").replace("\n", " ")[:180],
                "gold_charges": gold_charges,
                "gold_laws": gold_laws,
                "gold_term_months": term_raw.get("imprisonment", 0),
                "has_auditor_diff": has_auditor_diff,
                "arms": arm_views,
            }
            cases_out.append(entry_obj)
            self.official_cases_by_id[cid] = entry_obj

        # Sort auditor-diff cases first for easy demo exploration
        cases_out.sort(key=lambda c: (not c["has_auditor_diff"], int(c["case_id"]) if c["case_id"].isdigit() else 99999))
        self.official_cases = cases_out

    def _compute_arm_faithfulness(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        total_defs = 0
        out_of_ctx_defs = 0
        untraceable_correct = 0
        fabricated_defs = 0
        for case in rows:
            gold_c = {_norm_charge(x) for x in (case.get("true_charge") or []) if _norm_charge(x)}
            gold_l = {e for x in (case.get("law_article") or []) if (e := _parse_entry_int(x)) is not None}
            for d in case.get("judge_res") or []:
                total_defs += 1
                jr = d.get("judge_result") or {}
                pred_c = {_norm_charge(x) for x in _parse_list_field(jr.get("charge_name")) if _norm_charge(x)}
                pred_l = {e for x in _parse_list_field(jr.get("law_article")) if (e := _parse_entry_int(x)) is not None}
                ctx_ret = {e for x in (d.get("retrieved_law_entries") or []) if (e := _parse_entry_int(x)) is not None}
                ctx_adj = (
                    {e for x in (d.get("verified_law_entries") or []) if (e := _parse_entry_int(x)) is not None}
                    if "verified_law_entries" in d
                    else ctx_ret
                )
                if gold_c and pred_c == gold_c and not (gold_l & ctx_adj):
                    untraceable_correct += 1
                if pred_l:
                    if pred_l - ctx_adj:
                        out_of_ctx_defs += 1
                    if any(e not in self.valid_law_entries and not (1 <= e <= 452) for e in pred_l):
                        fabricated_defs += 1
        n = max(1, total_defs)
        return {
            "defendants": total_defs,
            "fabricated_article_pct": round(fabricated_defs / n * 100, 1),
            "out_of_context_cite_pct": round(out_of_ctx_defs / n * 100, 1),
            "out_of_context_cite_count": out_of_ctx_defs,
            "untraceable_correct_pct": round(untraceable_correct / n * 100, 1),
            "untraceable_correct_count": untraceable_correct,
        }

    def ensure_graph_loaded(self) -> bool:
        self.ensure_overview_loaded()
        if self._graph_loaded:
            return bool(self.nodes_data)
        with self._lock:
            if self._graph_loaded:
                return bool(self.nodes_data)
            self._load_graph_backend()
            self._graph_loaded = True
            return bool(self.nodes_data)

    def _load_graph_backend(self) -> None:
        pkl_path = (
            self.repro_root / "outputs" / "main_experiment" / "deepseek_hierargraph.pkl"
            if self.repro_root
            else None
        )
        viz_path = (
            self.repro_root / "outputs" / "main_experiment" / "hierargraph_viz.json"
            if self.repro_root
            else None
        )

        # Mode 1: Full exact built HierarGraph .pkl with 1024-dim vectors (Local Live Mode)
        if pkl_path is not None and pkl_path.exists():
            try:
                with pkl_path.open("rb") as f:
                    state = pickle.load(f)
                self.nodes_data = state.get("nodes_data") or {}
                nx_graph = state.get("graph")
                rel_counts: Counter[str] = Counter()
                if nx_graph is not None:
                    for u, v, data in nx_graph.edges(data=True):
                        d_obj = data or {}
                        rel = str(d_obj.get("relation_type") or d_obj.get("relation") or "LINK")
                        rel_counts[rel] += 1
                        self.out_edges[u][rel].append((v, dict(d_obj)))
                        self.in_edges[v][rel].append((u, dict(d_obj)))
                        if rel == "BELONGS_TO":
                            self.cluster_members[v].append(u)

                # Build normalized vector matrices per node type for O(1) BLAS cosine search
                emb_dict = state.get("embeddings") or {}
                for ntype, mapping in emb_dict.items():
                    if not mapping:
                        continue
                    ids_list = []
                    vecs_list = []
                    for nid, vec in mapping.items():
                        if vec is not None and nid in self.nodes_data:
                            arr = np.asarray(vec, dtype=np.float32)
                            if arr.ndim == 1 and arr.size > 0:
                                ids_list.append(nid)
                                vecs_list.append(arr)
                    if vecs_list:
                        mat = np.vstack(vecs_list)
                        norms = np.linalg.norm(mat, axis=1, keepdims=True)
                        norms = np.where(norms == 0, 1.0, norms)
                        self.vec_ids[ntype] = ids_list
                        self.vec_mats[ntype] = mat / norms
                        self.vec_dim = int(mat.shape[1])

                type_counts = Counter(info.get("type") for info in self.nodes_data.values())
                self.graph_stats = {
                    "total_nodes": len(self.nodes_data),
                    "total_edges": sum(rel_counts.values()),
                    "node_types": dict(type_counts),
                    "edge_types": dict(rel_counts),
                }
                self._build_bm25_fallbacks()
                self.backend_mode = "hierargraph_pkl_vector"
                return
            except Exception:
                self.nodes_data.clear()
                self.out_edges.clear()
                self.in_edges.clear()
                self.cluster_members.clear()

        # Mode 2: Pure JSON HierarGraph visualization index + BM25 fallback
        if viz_path is not None and viz_path.exists():
            payload = json.loads(viz_path.read_text(encoding="utf-8"))
            raw_nodes = payload.get("nodes") or {}
            for nid, n in raw_nodes.items():
                ntype = n.get("type", "Unknown")
                self.nodes_data[nid] = {"type": ntype, "data": dict(n)}
            rel_counts = Counter()
            for e in payload.get("edges") or []:
                u, v, rel = e["source"], e["target"], e["relation"]
                rel_counts[rel] += 1
                self.out_edges[u][rel].append((v, e))
                self.in_edges[v][rel].append((u, e))
                if rel == "BELONGS_TO":
                    self.cluster_members[v].append(u)
            self.graph_stats = payload.get("stats") or {
                "total_nodes": len(self.nodes_data),
                "total_edges": sum(rel_counts.values()),
            }
            self._build_bm25_fallbacks()
            self.backend_mode = "hierargraph_json_bm25"
            return

        # Mode 3: Portable bundled Criminal Law fallback (for fresh GitHub clones without .pkl)
        law_path = self._resolve_criminal_law_path()
        if law_path and law_path.exists():
            raw_laws = json.loads(law_path.read_text(encoding="utf-8"))
            crime_seen: dict[str, str] = {}
            rel_counts = Counter()
            for law_obj in raw_laws:
                entry = _parse_entry_int(law_obj.get("id"))
                if not entry or entry <= 101:
                    continue
                for sub_idx, item in enumerate(law_obj.get("items") or []):
                    lid = f"law-{entry}-{sub_idx}"
                    crimes_list = _parse_list_field(item.get("crime"))
                    self.nodes_data[lid] = {
                        "type": "Laws",
                        "data": {
                            "entry": entry,
                            "description": str(item.get("text") or ""),
                            "crimes": crimes_list,
                            "judge_dep": _parse_list_field(item.get("judge_dep")),
                            "related_laws": _parse_list_field(item.get("related_laws")),
                        },
                    }
                    for cname in crimes_list:
                        cid = crime_seen.get(cname)
                        if cid is None:
                            cid = f"crime-{len(crime_seen)+1}"
                            crime_seen[cname] = cid
                            self.nodes_data[cid] = {"type": "Crimes", "data": {"description": cname}}
                        self.out_edges[lid]["RELATED_CRIME"].append((cid, {"relation": "RELATED_CRIME"}))
                        self.in_edges[cid]["RELATED_CRIME"].append((lid, {"relation": "RELATED_CRIME"}))
                        rel_counts["RELATED_CRIME"] += 1
            type_counts = Counter(info.get("type") for info in self.nodes_data.values())
            self.graph_stats = {
                "total_nodes": len(self.nodes_data),
                "total_edges": sum(rel_counts.values()),
                "node_types": dict(type_counts),
                "edge_types": dict(rel_counts),
            }
            self._build_bm25_fallbacks()
            self.backend_mode = "criminal_law_fallback"

    def _build_bm25_fallbacks(self) -> None:
        cl_rows, ca_rows, cr_rows, lw_rows = [], [], [], []
        for nid, info in self.nodes_data.items():
            nt = info.get("type")
            d = info.get("data") or {}
            if nt == "Cluster":
                cl_rows.append((nid, str(d.get("summary") or d.get("description") or "")))
            elif nt == "Cases":
                ca_rows.append((nid, f"{d.get('description') or ''} {' '.join(_parse_list_field(d.get('crime')))}"))
            elif nt == "Crimes":
                cr_rows.append((nid, str(d.get("description") or "")))
            elif nt == "Laws":
                lw_rows.append((nid, f"第{d.get('entry')}条 {' '.join(_parse_list_field(d.get('crimes')))} {d.get('description') or ''}"))
        self.bm25_clusters = _MemoryBM25(cl_rows) if cl_rows else None
        self.bm25_cases = _MemoryBM25(ca_rows) if ca_rows else None
        self.bm25_crimes = _MemoryBM25(cr_rows) if cr_rows else None
        self.bm25_laws = _MemoryBM25(lw_rows) if lw_rows else None

    # ------------------------------------------------------------------
    # Vector / Lexical Search Primitives on HierarGraph
    # ------------------------------------------------------------------
    def _search_nodes(
        self,
        ntype: str,
        query_text: str,
        query_vec: np.ndarray | None,
        top_k: int,
        *,
        allowed_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        if query_vec is not None and ntype in self.vec_mats:
            mat = self.vec_mats[ntype]
            ids = self.vec_ids[ntype]
            sims = mat @ query_vec
            if allowed_ids is not None:
                cands = [(float(sims[i]), ids[i]) for i in range(len(ids)) if ids[i] in allowed_ids]
                cands.sort(reverse=True)
                return [(nid, round(sc, 4)) for sc, nid in cands[:top_k]]
            k = min(max(1, top_k), len(ids))
            idx = np.argpartition(-sims, k - 1)[:k]
            idx = idx[np.argsort(-sims[idx])]
            return [(ids[int(i)], round(float(sims[int(i)]), 4)) for i in idx]

        bm = {
            "Cluster": self.bm25_clusters,
            "Cases": self.bm25_cases,
            "Crimes": self.bm25_crimes,
            "Laws": self.bm25_laws,
        }.get(ntype)
        if bm is None:
            return []
        return bm.search(query_text, top_k=top_k, allowed_ids=allowed_ids)

    def _law_payload(self, law_id: str) -> dict[str, Any] | None:
        info = self.nodes_data.get(law_id)
        if not info or info.get("type") != "Laws":
            return None
        d = info.get("data") or {}
        return {
            "id": law_id,
            "entry": _parse_entry_int(d.get("entry")),
            "description": str(d.get("description") or "").strip(),
            "crimes": _parse_list_field(d.get("crimes")),
            "judge_dep": _parse_list_field(d.get("judge_dep")),
            "related_laws": _parse_list_field(d.get("related_laws")),
        }

    # ------------------------------------------------------------------
    # Public Read APIs
    # ------------------------------------------------------------------
    def overview(self) -> dict[str, Any]:
        self.ensure_overview_loaded()
        pkl_exists = bool(
            self.repro_root and (self.repro_root / "outputs" / "main_experiment" / "deepseek_hierargraph.pkl").exists()
        )
        viz_exists = bool(
            self.repro_root and (self.repro_root / "outputs" / "main_experiment" / "hierargraph_viz.json").exists()
        )

        # Static graph summary even before lazy .pkl load
        stats = self.graph_stats or {
            "total_nodes": 15196,
            "total_edges": 73349,
            "node_types": {"Cases": 14047, "Laws": 487, "Crimes": 601, "Cluster": 61},
            "edge_types": {
                "BELONGS_TO": 14047,
                "SIMILAR_TO": 42141,
                "RELATES_TO_LAW": 16621,
                "RELATED_CRIME": 540,
            },
        }
        arms_summary: dict[str, Any] = {}
        raw_arms = self.repro_summary.get("arms") or {}
        for ak in ("direct_llm", "naive_rag", "legalgraphrag_wo_auditor", "legalgraphrag_full"):
            item = raw_arms.get(ak) or {}
            metrics = item.get("metrics") or {}
            faith = self.arm_faithfulness.get(ak) or {}
            arms_summary[ak] = {
                "charge_accuracy": round(float(metrics.get("charge_accuracy") or 0.0) * 100, 1),
                "charge_micro_f1": round(float(metrics.get("charge_micro_f1") or 0.0) * 100, 1),
                "law_article_accuracy": round(float(metrics.get("law_article_accuracy") or 0.0) * 100, 1),
                "law_article_micro_f1": round(float(metrics.get("law_article_micro_f1") or 0.0) * 100, 1),
                "term_mae_months": round(float(metrics.get("term_mae") or 0.0), 2),
                "term_em": round(float(metrics.get("term_em") or 0.0) * 100, 1),
                "by_part": metrics.get("by_part") or {},
                "elapsed_sec": item.get("elapsed_sec"),
                "llm_calls": item.get("llm_calls"),
                **faith,
            }

        return {
            "paper": {
                "title": "LegalGraphRAG: Hierarchical Legal Graph Retrieval-Augmented Generation",
                "venue": "ACL 2026 Main Long (DOI: 10.18653/v1/2026.acl-long.1738)",
                "official_repo": "https://github.com/XMUDeepLIT/LegalGraphRAG",
                "paper_fig6_untraceable_pct": 2.4,
            },
            "runtime": {
                "pkl_available": pkl_exists,
                "viz_available": viz_exists,
                "graph_loaded": self._graph_loaded,
                "backend_mode": self.backend_mode if self._graph_loaded else ("hierargraph_pkl_vector" if pkl_exists else "criminal_law_fallback"),
                "official_cases_count": len(self.official_cases),
            },
            "graph_stats": stats,
            "reproduction": {
                "dataset": "Official CAIL Stratified Test Set (4 Criminal-Law Parts)",
                "cases": 48,
                "defendants": 79,
                "model": self.repro_summary.get("model") or "deepseek-chat",
                "arms": arms_summary,
            },
        }

    def list_official_cases(self, *, part: str = "", diff_only: bool = False) -> dict[str, Any]:
        self.ensure_overview_loaded()
        out = self.official_cases
        if diff_only:
            out = [c for c in out if c.get("has_auditor_diff")]
        if part:
            out = [c for c in out if any(part in ch for ch in (c.get("gold_charges") or [])) or part in c.get("fact", "")]
        return {"count": len(out), "cases": out}

    # ------------------------------------------------------------------
    # LIVE ACL 2026 3-Agent Pipeline
    # ------------------------------------------------------------------
    def analyze_case(
        self,
        fact: str,
        *,
        defendant_name: str = "被告人",
        auditor_mode: str = "none",  # default: direct Researcher -> Adjudicator (no Auditor)
        use_community: bool = True,
        use_semantic: bool = True,
        use_charge_anchor: bool = True,
        enable_temporal_filter: bool = True,
        fact_date: str | None = None,
        case_id: str | None = None,
    ) -> dict[str, Any]:
        """Run the live ACL 2026 LegalGraphRAG pipeline end-to-end with complete stage traces."""
        started = time.perf_counter()
        self.ensure_graph_loaded()
        client, model_name, provider = self._acl_llm_client()
        llm_calls = [0]
        timings: dict[str, float] = {}

        clean_fact = str(fact or "").strip()[:2000]
        clean_name = str(defendant_name or "被告人").strip() or "被告人"
        safe_auditor = auditor_mode if auditor_mode in {"full", "soft", "none"} else "full"

        # ---- Stage 0: Four-Dimension Ontology Feature Alignment ----
        t0 = time.perf_counter()
        features_raw = self._call_json(
            client,
            model_name,
            _ACL_FEATURES_SYSTEM,
            f"被告人姓名：{clean_name}\n案件事实：{clean_fact}",
            max_tokens=450,
            call_counter=llm_calls,
        )
        features = {
            "defendant_info": _parse_list_field(features_raw.get("defendant_info")),
            "criminal_acts": _parse_list_field(features_raw.get("criminal_acts")),
            "victim_property_details": _parse_list_field(features_raw.get("victim_property_details")),
            "intent_remorse": _parse_list_field(features_raw.get("intent_remorse")),
        }
        onto_text = _ontology_query_text(features)
        timings["ontology_alignment"] = round(time.perf_counter() - t0, 3)

        # ---- Optional Criminal-Law Temporal Date Hard-Filter (ICAIL/FiscalQA Pro synergy) ----
        temporal_criminal: dict[str, Any] = {"active": False, "fact_date": None, "hits": [], "transitional": [], "blocked": []}
        if enable_temporal_filter and self.temporal_store is not None and self.temporal_store.loaded:
            anc = self.temporal_store.extract_temporal_anchor(clean_fact, explicit_date=fact_date)
            fdate = anc.get("fact_date")
            if fdate:
                sl = self.temporal_store.search_slice(clean_fact, fdate, top_k=4, include_transitional=True, min_score=3.5)
                crim_hits = [
                    h["_source"]
                    for h in (sl.get("hits") or [])
                    if h["_source"].get("legacy_family") in _CRIMINAL_TEMPORAL_FAMILIES
                ]
                crim_trans = [
                    h["_source"]
                    for h in (sl.get("transitional_hits") or [])
                    if h["_source"].get("legacy_family") in _CRIMINAL_TEMPORAL_FAMILIES
                ]
                crim_blocked = [
                    b
                    for b in (sl.get("blocked_wrong_era") or [])
                    if b.get("law_code") == "刑法"
                ]
                if crim_hits or crim_blocked:
                    temporal_criminal = {
                        "active": True,
                        "fact_date": fdate,
                        "anchor_source": anc.get("source"),
                        "hits": crim_hits[:2],
                        "transitional": crim_trans[:2],
                        "blocked": crim_blocked[:4],
                    }

        # ---- Stage 1: Researcher (R_com ∪ R_sem ∪ R_chg) ----
        t1 = time.perf_counter()
        query_vec = self._embed_text(onto_text) if self.backend_mode == "hierargraph_pkl_vector" else None

        clusters_hit: list[dict[str, Any]] = []
        cases_by_id: dict[str, dict[str, Any]] = {}
        laws_by_id: dict[str, dict[str, Any]] = {}
        law_sources: dict[str, set[str]] = defaultdict(set)
        predicted_anchor_charges: list[str] = []

        def _register_case(cid: str, score: float, route_tag: str) -> None:
            info = self.nodes_data.get(cid)
            if not info:
                return
            d = info.get("data") or {}
            rec = cases_by_id.setdefault(
                cid,
                {
                    "id": cid,
                    "caseId": str(d.get("caseId") or cid),
                    "description": str(d.get("description") or ""),
                    "crime": _parse_list_field(d.get("crime")),
                    "law": [_parse_entry_int(x) for x in _parse_list_field(d.get("law")) if _parse_entry_int(x)],
                    "score": score,
                    "routes": [],
                },
            )
            rec["score"] = max(rec["score"], score)
            if route_tag not in rec["routes"]:
                rec["routes"].append(route_tag)
            for lid, _ in self.out_edges.get(cid, {}).get("RELATES_TO_LAW") or []:
                lp = self._law_payload(lid)
                if lp:
                    laws_by_id.setdefault(lid, lp)
                    law_sources[lid].add(route_tag)

        # Operator 1: R_com (Coarse-to-Fine Community Expansion)
        if use_community and "Cluster" in {info.get("type") for info in self.nodes_data.values()}:
            top_cl = self._search_nodes("Cluster", onto_text, query_vec, top_k=4)
            if top_cl:
                cand_cl_objs = []
                for idx, (cl_id, sc) in enumerate(top_cl):
                    cd = (self.nodes_data.get(cl_id) or {}).get("data") or {}
                    cand_cl_objs.append(
                        {
                            "code": idx,
                            "id": cl_id,
                            "communityId": cd.get("communityId", idx),
                            "summary": str(cd.get("summary") or cd.get("description") or "")[:360],
                            "member_count": len(self.cluster_members.get(cl_id) or []),
                            "similarity": sc,
                        }
                    )
                # Rerank clusters with LLM (exact paper step)
                rr = self._call_json(
                    client,
                    model_name,
                    _ACL_CLUSTER_RERANK_SYSTEM,
                    "待判案件特征：\n"
                    + onto_text
                    + "\n\n候选社区：\n"
                    + "\n".join(f"code={c['code']}：{c['summary']}" for c in cand_cl_objs),
                    max_tokens=160,
                    call_counter=llm_calls,
                )
                ranked_codes = [c for c in (rr.get("rank") or []) if isinstance(c, int) and 0 <= c < len(cand_cl_objs)]
                if not ranked_codes:
                    ranked_codes = [0, 1] if len(cand_cl_objs) > 1 else [0]
                chosen_clusters = [cand_cl_objs[c] for c in ranked_codes[:2]]
                clusters_hit = chosen_clusters
                member_pool: set[str] = set()
                for cl in chosen_clusters:
                    member_pool.update(self.cluster_members.get(cl["id"]) or [])
                if member_pool:
                    in_cl_cases = self._search_nodes("Cases", onto_text, query_vec, top_k=4, allowed_ids=member_pool)
                    for cid, sc in in_cl_cases:
                        _register_case(cid, sc, "community_expansion")

        # Operator 2: R_sem (Direct Semantic Case Match)
        if use_semantic and self.bm25_cases is not None:
            sem_cases = self._search_nodes("Cases", onto_text, query_vec, top_k=4)
            for cid, sc in sem_cases:
                _register_case(cid, sc, "semantic_match")

        # Operator 3: R_chg (Charge-Anchored Article Retrieval)
        if use_charge_anchor:
            chg_res = self._call_json(
                client,
                model_name,
                _ACL_CHARGE_ANCHOR_SYSTEM,
                f"被告人：{clean_name}\n案件事实：{clean_fact[:1024]}",
                max_tokens=160,
                call_counter=llm_calls,
            )
            predicted_anchor_charges = [
                _norm_charge(c) for c in _parse_list_field(chg_res.get("charges"))[:4] if _norm_charge(c)
            ]
            for chg in predicted_anchor_charges:
                c_vec = self._embed_text(chg) if self.backend_mode == "hierargraph_pkl_vector" else None
                matched_crimes = self._search_nodes("Crimes", chg, c_vec, top_k=1)
                for cr_id, _ in matched_crimes:
                    for lid, _ in self.in_edges.get(cr_id, {}).get("RELATED_CRIME") or []:
                        lp = self._law_payload(lid)
                        if lp:
                            laws_by_id.setdefault(lid, lp)
                            law_sources[lid].add("charge_anchored")

        # Portable fallback if graph has only Laws nodes (fresh clone without cases)
        if not laws_by_id and self.bm25_laws is not None:
            for lid, _ in self.bm25_laws.search(f"{clean_fact} {' '.join(predicted_anchor_charges)}", top_k=5):
                lp = self._law_payload(lid)
                if lp:
                    laws_by_id[lid] = lp
                    law_sources[lid].add("lexical_law_fallback")

        # Deduplicate candidate laws by entry while preserving rich judge_dep checklists (cap at 8 for speed)
        candidate_laws: list[dict[str, Any]] = []
        seen_entries: set[int] = set()
        # Sort by number of supporting routes descending so multi-operator consensus ranks first
        ordered_lids = sorted(laws_by_id.keys(), key=lambda lid: (-len(law_sources[lid]), laws_by_id[lid].get("entry") or 9999))
        for lid in ordered_lids:
            lp = laws_by_id[lid]
            ent = lp.get("entry")
            if ent in seen_entries:
                continue
            if ent is not None:
                seen_entries.add(ent)
            candidate_laws.append(
                {
                    **lp,
                    "routes": sorted(law_sources[lid]),
                }
            )
            if len(candidate_laws) >= 8:
                break

        retrieved_cases = sorted(cases_by_id.values(), key=lambda x: -float(x.get("score") or 0.0))[:6]
        timings["researcher"] = round(time.perf_counter() - t1, 3)

        # ---- Stage 2: Auditor (full | soft | none) ----
        t2 = time.perf_counter()
        case_desc_str = f"被告人：{clean_name}，案件事实：{clean_fact[:1200]}"
        audit_records: list[dict[str, Any]] = []
        verified_laws: list[dict[str, Any]] = []
        pruned_laws: list[dict[str, Any]] = []

        if safe_auditor == "none":
            verified_laws = list(candidate_laws)
            for lw in candidate_laws:
                audit_records.append(
                    {
                        "id": lw["id"],
                        "entry": lw["entry"],
                        "crimes": lw["crimes"],
                        "status": "bypassed",
                        "applicable": True,
                        "checklist": [{"element": el, "satisfied": None, "reason": "已关闭 Auditor"} for el in lw["judge_dep"]],
                        "reason": "w/o Auditor 消融模式：跳过规则清单核验，直接送入判决器。",
                    }
                )

        elif safe_auditor == "soft":
            # Upgraded 1-call Soft-Auditor with guaranteed Top-1 floor
            if candidate_laws:
                batch_input = json.dumps(
                    {
                        "case": case_desc_str,
                        "candidate_laws": [
                            {
                                "entry": lw["entry"],
                                "crimes": lw["crimes"],
                                "text": lw["description"][:420],
                                "judge_dep": lw["judge_dep"][:8],
                                "routes": lw["routes"],
                            }
                            for lw in candidate_laws
                        ],
                    },
                    ensure_ascii=False,
                )
                soft_res = self._call_json(
                    client,
                    model_name,
                    _ACL_SOFT_AUDITOR_SYSTEM,
                    batch_input,
                    max_tokens=1400,
                    call_counter=llm_calls,
                )
                verdicts_by_entry = {
                    _parse_entry_int(v.get("entry")): v
                    for v in (soft_res.get("verdicts") or [])
                    if isinstance(v, dict) and _parse_entry_int(v.get("entry")) is not None
                }
                scored_cands: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
                for lw in candidate_laws:
                    v = verdicts_by_entry.get(lw["entry"]) or {}
                    st = str(v.get("status") or "borderline").lower()
                    conf = int(v.get("confidence") or (85 if st == "applicable" else 55 if st == "borderline" else 20))
                    sat = _parse_list_field(v.get("satisfied_elements"))
                    unsat = _parse_list_field(v.get("unsatisfied_elements"))
                    checklist = (
                        [{"element": x, "satisfied": True, "reason": "批审判定满足"} for x in sat]
                        + [{"element": x, "satisfied": False, "reason": "批审判定不满足"} for x in unsat]
                    )
                    if not checklist:
                        checklist = [{"element": el, "satisfied": st == "applicable", "reason": ""} for el in lw["judge_dep"][:6]]
                    rec = {
                        "id": lw["id"],
                        "entry": lw["entry"],
                        "crimes": lw["crimes"],
                        "status": st,
                        "confidence": conf,
                        "applicable": st in {"applicable", "borderline"},
                        "checklist": checklist,
                        "reason": str(v.get("reason") or ("适用构成要件" if st == "applicable" else "存疑保留" if st == "borderline" else "构成要件不符")),
                    }
                    scored_cands.append((conf, lw, rec))

                scored_cands.sort(key=lambda x: -x[0])
                for conf, lw, rec in scored_cands:
                    audit_records.append(rec)
                    if rec["applicable"]:
                        verified_laws.append(lw)
                    else:
                        pruned_laws.append(lw)
                # Guaranteed anti-overpruning Top-1 floor
                if not verified_laws and scored_cands:
                    top_lw = scored_cands[0][1]
                    top_rec = scored_cands[0][2]
                    top_rec["applicable"] = True
                    top_rec["status"] = "floor_retained"
                    top_rec["reason"] = "防全空保底保留最高置信候选法条（" + top_rec["reason"] + "）"
                    verified_laws.append(top_lw)
                    pruned_laws = [x for x in pruned_laws if x["id"] != top_lw["id"]]

        else:
            # Original ACL 2026 Full Auditor: parallel per-clause atomic `judge_dep` verification
            def _audit_one_law(lw: dict[str, Any]) -> tuple[bool, dict[str, Any], dict[str, Any]]:
                deps = lw.get("judge_dep") or []
                rel_laws = lw.get("related_laws") or []
                law_txt = lw["description"].replace("\n", "")
                checklist_out: list[dict[str, Any]] = []

                def _check_el(el: str) -> dict[str, Any]:
                    r = self._call_json(
                        client,
                        model_name,
                        _ACL_CHECKLIST_ITEM_SYSTEM,
                        f"刑法条文：第{lw['entry']}条 {law_txt}\n关联司法解释：{rel_laws}\n"
                        f"待核验构成要件：{el}\n案件事实：{case_desc_str}",
                        max_tokens=160,
                        call_counter=llm_calls,
                    )
                    return {
                        "element": el,
                        "satisfied": bool(r.get("satisfied")),
                        "reason": str(r.get("reason") or ""),
                    }

                if len(deps) > 1:
                    with ThreadPoolExecutor(max_workers=min(5, len(deps))) as el_pool:
                        checklist_out = list(el_pool.map(_check_el, deps[:6]))
                elif deps:
                    checklist_out = [_check_el(deps[0])]

                sat_list = [x["element"] for x in checklist_out if x["satisfied"]]
                unsat_list = [x["element"] for x in checklist_out if not x["satisfied"]]
                verdict = self._call_json(
                    client,
                    model_name,
                    _ACL_ARTICLE_VERDICT_SYSTEM,
                    f"案件事实：{case_desc_str}\n刑法条文：第{lw['entry']}条 {law_txt}\n"
                    f"已满足构成要件：{sat_list}\n未满足构成要件：{unsat_list}",
                    max_tokens=260,
                    call_counter=llm_calls,
                )
                ok = bool(verdict.get("applicable"))
                rec = {
                    "id": lw["id"],
                    "entry": lw["entry"],
                    "crimes": lw["crimes"],
                    "status": "verified" if ok else "pruned",
                    "applicable": ok,
                    "checklist": checklist_out,
                    "reason": str(verdict.get("reason") or ("构成要件核验通过" if ok else "核心构成要件不满足，已剪除")),
                }
                return ok, lw, rec

            if len(candidate_laws) > 1:
                with ThreadPoolExecutor(max_workers=min(4, len(candidate_laws))) as law_pool:
                    checked_all = list(law_pool.map(_audit_one_law, candidate_laws))
            else:
                checked_all = [_audit_one_law(lw) for lw in candidate_laws]

            for ok, lw, rec in checked_all:
                audit_records.append(rec)
                if ok:
                    verified_laws.append(lw)
                else:
                    pruned_laws.append(lw)

        timings["auditor"] = round(time.perf_counter() - t2, 3)

        # ---- Stage 3: Adjudicator ----
        t3 = time.perf_counter()
        law_ctx_text = "\n---\n".join(
            f"刑法第{lw['entry']}条（罪名：{', '.join(lw['crimes'])}）：{lw['description']}"
            for lw in verified_laws
        ) or "（Auditor 审核后未保留适用法条）"
        if temporal_criminal.get("active"):
            temp_lines = [
                f"【历史有效刑法版本 {h['valid_from']}~{h['valid_to'] or '现行'}】{h['title']}：{h['text']}"
                for h in temporal_criminal["hits"]
            ] + [
                f"【刑事溯及力规则】{t['title']}：{t['text']}"
                for t in temporal_criminal["transitional"]
            ]
            law_ctx_text = "\n---\n".join(temp_lines) + "\n===\n" + law_ctx_text

        case_ref_text = "\n".join(
            f"[相似案例 #{i+1}] 罪名：{', '.join(c['crime'])}；特征：{c['description'][:160]}"
            for i, c in enumerate(retrieved_cases[:3])
        )
        adj_res = self._call_json(
            client,
            model_name,
            _ACL_ADJUDICATOR_SYSTEM,
            f"【已核验刑法条文】\n{law_ctx_text}\n\n【参考相似判例】\n{case_ref_text}\n\n【待判案件】\n{case_desc_str}",
            max_tokens=700,
            call_counter=llm_calls,
        )
        pred_charges = [_norm_charge(c) for c in _parse_list_field(adj_res.get("charge_name")) if _norm_charge(c)] or ["无罪"]
        pred_law_ints = sorted(
            {e for x in _parse_list_field(adj_res.get("law_article")) if (e := _parse_entry_int(x)) is not None}
        )
        term_raw = adj_res.get("term_of_imprisonment") if isinstance(adj_res.get("term_of_imprisonment"), dict) else {}
        imprisonment = int(term_raw.get("imprisonment") or 0) if str(term_raw.get("imprisonment") or "0").isdigit() else 0
        reasoning = str(adj_res.get("reasoning") or "").strip()
        timings["adjudicator"] = round(time.perf_counter() - t3, 3)
        timings["total"] = round(time.perf_counter() - started, 3)

        # ---- Stage 4: Deterministic Faithfulness Audit ----
        ctx_entries = {int(lw["entry"]) for lw in verified_laws if lw.get("entry") is not None}
        if temporal_criminal.get("active"):
            for h in temporal_criminal["hits"] + temporal_criminal["transitional"]:
                e = _parse_entry_int(h.get("article_number"))
                if e:
                    ctx_entries.add(e)
        out_of_ctx_entries = sorted(set(pred_law_ints) - ctx_entries)
        fabricated_entries = sorted(
            e for e in pred_law_ints if e not in self.valid_law_entries and not (1 <= e <= 452)
        )

        # Optional Ground Truth comparison if user ran an official CAIL case
        gt_compare = None
        if case_id and str(case_id) in self.official_cases_by_id:
            oc = self.official_cases_by_id[str(case_id)]
            gt_compare = {
                "case_id": str(case_id),
                "gold_charges": oc["gold_charges"],
                "gold_laws": oc["gold_laws"],
                "gold_term_months": oc["gold_term_months"],
                "charge_exact_match": set(pred_charges) == set(oc["gold_charges"]),
                "law_exact_match": set(pred_law_ints) == set(oc["gold_laws"]),
                "term_abs_err_months": abs(imprisonment - int(oc.get("gold_term_months") or 0)),
            }

        return {
            "config": {
                "auditor_mode": safe_auditor,
                "use_community": use_community,
                "use_semantic": use_semantic,
                "use_charge_anchor": use_charge_anchor,
                "enable_temporal_filter": enable_temporal_filter,
                "backend_mode": self.backend_mode,
                "provider": provider,
                "model": model_name,
            },
            "defendant": clean_name,
            "ontology_features": features,
            "ontology_query_text": onto_text,
            "temporal_criminal": temporal_criminal,
            "researcher": {
                "clusters": clusters_hit,
                "cases": retrieved_cases,
                "predicted_anchor_charges": predicted_anchor_charges,
                "candidate_laws": candidate_laws,
            },
            "auditor": {
                "mode": safe_auditor,
                "verified_entries": sorted({int(lw["entry"]) for lw in verified_laws if lw.get("entry")}),
                "pruned_entries": sorted({int(lw["entry"]) for lw in pruned_laws if lw.get("entry")}),
                "overpruned_empty": bool(candidate_laws and not verified_laws),
                "records": audit_records,
            },
            "adjudicator": {
                "charge_name": pred_charges,
                "law_article": [f"第{e}条" for e in pred_law_ints],
                "law_entries": pred_law_ints,
                "term_of_imprisonment": {
                    "death_penalty": bool(term_raw.get("death_penalty")),
                    "life_imprisonment": bool(term_raw.get("life_imprisonment") or term_raw.get("life_penalty")),
                    "imprisonment": imprisonment,
                },
                "reasoning": reasoning,
            },
            "faithfulness": {
                "grounded": not out_of_ctx_entries and not fabricated_entries,
                "context_law_entries": sorted(ctx_entries),
                "out_of_context_entries": out_of_ctx_entries,
                "fabricated_entries": fabricated_entries,
            },
            "ground_truth_comparison": gt_compare,
            "metrics": {
                "llm_calls": llm_calls[0],
                "timings_sec": timings,
            },
        }
