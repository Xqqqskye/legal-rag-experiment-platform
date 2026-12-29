"""FastAPI backend for the live legal RAG demo.

The process keeps Elasticsearch, the embedding model, and the LLM client warm so
the browser can submit arbitrary questions instead of matching cached examples.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import json
import logging
import math
import os
import re
import statistics
import time
import uuid
import weakref
from contextlib import asynccontextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote

from elasticsearch import Elasticsearch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from server.pipeline import (
    DEFAULT_PROMPTS,
    analyze_query,
    complete_json,
    generate_answer,
    llm_client,
    rerank_candidates,
)
from server.qwen37_retrieval import (
    Qwen37APIEmbedder,
    filter_overreach_queries,
    retrieve_multiple_queries,
    rrf_candidates,
)
from server.privacy import ConsultationMask
from server.experiment_store import ExperimentStore
from server.chat_store import ChatStore
from server.online_legal_search import search_official_legal_sources, verify_selected_articles
from server.reranker import ALLOWED_RERANK_MODES, rerank_with_backend
from server.calculators import CALCULATOR_CATALOG, run_calculator
from server.documents import parse_evidence_document, review_contract
from server.artifacts import ARTIFACT_TEMPLATES, preview_legal_artifact, generate_legal_docx
from server.legal_graph import LegalKnowledgeGraph
from server.temporal_version_store import TemporalVersionStore
from server.law_thinker_harness import CrimeLawGuard, ExactStatuteIndex, LawThinkerHarness
from server.legal_tools import LEGAL_TOOL_CATALOG, LegalToolExecutor
from server.case_analysis import analyze_precedents
from server.query_router import route_legal_query
from server.enterprise_kb import EnterpriseKBStore, ROLE_PROFILES


ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "web"
LOGGER = logging.getLogger("legal-rag-demo")
ALLOWED_MODES = {"BM25 + Qwen3.7 向量 + RRF", "仅 BM25", "仅 Qwen3.7 向量"}
PROMPT_STAGES = ("analysis", "rerank", "answer", "online", "evaluation")
PROMPT_STAGE_META = {
    "analysis": {"label": "意图识别与 Query 改写", "step": 1, "input": "原始问题", "output": "意图、改写、争点、证据缺口"},
    "rerank": {"label": "法条适用性重排", "step": 5, "input": "问题分析、候选法条", "output": "保留/淘汰证据及理由"},
    "answer": {"label": "受约束法律回答", "step": 8, "input": "原问题、入选证据、联网证据", "output": "结构化回答与逐项引用"},
    "online": {"label": "联网法源核验", "step": 6, "input": "原问题、问题分析、当前日期", "output": "官方来源与效力摘要"},
    "evaluation": {"label": "回答质量评估", "step": 9, "input": "问题、回答、入选证据", "output": "主张核验、评分与 Bad case"},
}
DASHSCOPE_MODEL_OPTIONS = {
    "analysis": (
        "qwen3.5-35b-a3b",
        "qwen3.5-27b",
        "qwen3.8-flash",
        "qwen3.7-flash",
        "qwen3.5-flash",
        "deepseek-v4-flash",
        "glm-5.2",
    ),
    "rerank": (
        "qwen3.5-27b",
        "qwen3.5-35b-a3b",
        "qwen3.8-flash",
        "qwen3.8-27b",
        "qwen3.7-plus",
        "qwen3.7-max",
        "qwen3.8-max",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
        "glm-5.2",
    ),
    "answer": (
        "qwen3.5-27b",
        "qwen3.5-35b-a3b",
        "qwen3.8-flash",
        "qwen3.8-27b",
        "qwen3.7-plus",
        "qwen3.7-max",
        "qwen3.8-max",
        "qwen3.5-plus",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
        "glm-5.2",
    ),
    "verifier": (
        "qwen3.5-27b",
        "qwen3.5-35b-a3b",
        "qwen3.8-flash",
        "qwen3.8-max",
        "qwen3.7-plus",
        "deepseek-v4-pro",
    ),
    "evaluation": (
        "qwen3.5-27b",
        "qwen3.7-flash",
        "qwen3.7-plus",
        "qwen3.7-max",
        "qwen3.8-max",
        "deepseek-v4-pro",
        "glm-5.2",
    ),
    "online": ("qwen-flash", "qwen-plus", "qwen-max", "qwen3.8-max", "qwen3.8-flash", "qwen3.7-plus"),
}
MODEL_PRICES_CNY_PER_MILLION = {
    "qwen3.5-35b-a3b": (0.8, 2.4),
    "qwen3.5-27b": (2.0, 8.0),
    "qwen3.8-flash": (0.8, 2.7),
    "qwen3.7-flash": (0.2, 0.8),
    "qwen3.5-flash": (0.2, 2.0),
    "qwen3.8-27b": (3.0, 12.0),
    "qwen3.7-plus": (2.0, 8.0),
    "qwen3.7-max": (12.0, 36.0),
    "qwen3.8-max": (12.0, 36.0),
    "deepseek-v4-flash": (1.5, 3.0),
    "deepseek-v4-pro": (12.0, 24.0),
    "glm-5.2": (8.0, 28.0),
}
MODEL_PRICING_SNAPSHOT_DATE = os.getenv("MODEL_PRICING_SNAPSHOT_DATE", "2026-09-11")


class TextInputRequest(BaseModel):
    @field_validator("question", "message", check_fields=False)
    @classmethod
    def nonblank_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("请输入问题或消息")
        return value


class LegalQueryRequest(TextInputRequest):
    question: str = Field(min_length=1, max_length=1200)
    use_rewrite: bool = True
    multi_query: bool = False
    auto_route: bool = False
    evidence_guard: bool = False
    corrective_rag: bool = False
    deep_research_mode: bool = False
    law_graph_hops: int = Field(default=1, ge=0, le=2)
    restore_pii_locally: bool = True
    include_cases: bool = True
    retrieval_mode: str = "BM25 + Qwen3.7 向量 + RRF"
    rerank_mode: str | None = Field(default=None, max_length=40)
    final_top_k: int = Field(default=5, ge=1, le=5)
    run_evaluation: bool = True
    use_online_search: bool = False
    analysis_model: str | None = Field(default=None, max_length=100)
    rerank_model: str | None = Field(default=None, max_length=100)
    answer_model: str | None = Field(default=None, max_length=100)
    verifier_model: str | None = Field(default=None, max_length=100)
    evaluation_model: str | None = Field(default=None, max_length=100)
    online_search_model: str | None = Field(default=None, max_length=100)
    prompt_profile: str = Field(default="默认提示词", max_length=40)
    prompt_overrides: dict[str, str] = Field(default_factory=dict)
    conversation_history: list[dict[str, str]] = Field(default_factory=list, max_length=20)
    case_memory: dict[str, Any] = Field(default_factory=dict)
    skip_rerank: bool = False
    use_private_kb: bool = False
    kb_role: str = Field(default="senior_lawyer", max_length=40)
    kb_tenant_id: str = Field(default="default", max_length=80)
    kb_collection_ids: list[str] = Field(default_factory=list, max_length=10)
    kb_modalities: list[str] = Field(default_factory=list, max_length=10)
    fact_date: str | None = Field(default=None, max_length=20)
    temporal_hard_filter: bool = True


class ChatSessionCreateRequest(BaseModel):
    title: str = Field(default="新的法律咨询", max_length=120)


class CaseFactUpdate(BaseModel):
    case_id: str = Field(min_length=1, max_length=64)
    field: str = Field(min_length=1, max_length=80)
    value: str | None = Field(default=None, max_length=500)


class ConfirmFactsItem(BaseModel):
    field: str = Field(min_length=1, max_length=80)
    value: str = Field(min_length=1, max_length=500)


class ConfirmFactsRequest(BaseModel):
    case_id: str = Field(default="case-1", min_length=1, max_length=64)
    facts: list[ConfirmFactsItem] = Field(min_length=1, max_length=30)
    source: str = Field(default="document_confirmed", max_length=60)


class CalculatorRunRequest(BaseModel):
    calculator_id: str = Field(min_length=1, max_length=60)
    params: dict[str, Any] = Field(default_factory=dict)


class LegalToolRunRequest(BaseModel):
    tool_name: str = Field(min_length=1, max_length=60)
    arguments: dict[str, Any] = Field(default_factory=dict)
    session_id: str | None = Field(default=None, max_length=64)


class DocumentParseRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=200)
    content_base64: str = Field(min_length=1)
    use_llm: bool = True


class ContractReviewRequest(BaseModel):
    contract_text: str = Field(min_length=15, max_length=30000)
    contract_type: str = Field(default="", max_length=60)
    use_llm: bool = True
    retrieve_laws: bool = True


class ArtifactRequest(BaseModel):
    template_id: str = Field(min_length=1, max_length=60)
    session_id: str | None = Field(default=None, max_length=64)
    case_memory: dict[str, Any] | None = None
    overrides: dict[str, str] = Field(default_factory=dict)
    evidence_matrix: list[dict[str, Any]] = Field(default_factory=list)
    law_citations: list[str] = Field(default_factory=list)
    confirmed_only: bool = False


class ChatMessageRequest(TextInputRequest):
    message: str = Field(min_length=1, max_length=1200)
    use_rewrite: bool = True
    multi_query: bool = True
    auto_route: bool = True
    evidence_guard: bool = True
    corrective_rag: bool = True
    deep_research_mode: bool = False
    law_graph_hops: int = Field(default=1, ge=0, le=2)
    restore_pii_locally: bool = True
    include_cases: bool = True
    retrieval_mode: str = "BM25 + Qwen3.7 向量 + RRF"
    rerank_mode: str = Field(default="direct_rrf", max_length=40)
    final_top_k: int = Field(default=5, ge=1, le=5)
    run_evaluation: bool = False
    use_online_search: bool = False
    analysis_model: str | None = Field(default=None, max_length=100)
    rerank_model: str | None = Field(default=None, max_length=100)
    answer_model: str | None = Field(default=None, max_length=100)
    verifier_model: str | None = Field(default=None, max_length=100)
    evaluation_model: str | None = Field(default=None, max_length=100)
    online_search_model: str | None = Field(default=None, max_length=100)
    prompt_profile: str = Field(default="默认提示词", max_length=40)
    prompt_overrides: dict[str, str] = Field(default_factory=dict)
    skip_rerank: bool = True
    use_private_kb: bool = False
    kb_role: str = Field(default="senior_lawyer", max_length=40)
    kb_tenant_id: str = Field(default="default", max_length=80)
    kb_collection_ids: list[str] = Field(default_factory=list, max_length=10)
    kb_modalities: list[str] = Field(default_factory=list, max_length=10)
    fact_date: str | None = Field(default=None, max_length=20)
    temporal_hard_filter: bool = True


class TemporalSliceSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1200)
    as_of_date: str | None = Field(default=None, max_length=20)
    top_k: int = Field(default=5, ge=1, le=15)
    include_transitional: bool = True
    static_active_only: bool = False


class CriminalGraphAnalyzeRequest(BaseModel):
    fact: str = Field(min_length=10, max_length=4000)
    defendant_name: str = Field(default="被告人", max_length=60)
    auditor_mode: str = Field(default="none", max_length=20)
    use_community: bool = True
    use_semantic: bool = True
    use_charge_anchor: bool = True
    enable_temporal_filter: bool = True
    fact_date: str | None = Field(default=None, max_length=20)
    case_id: str | None = Field(default=None, max_length=60)


class CriminalGraphCompareRequest(BaseModel):
    fact: str = Field(min_length=10, max_length=4000)
    defendant_name: str = Field(default="被告人", max_length=60)
    compare_mode: str = Field(default="soft", max_length=20)
    enable_temporal_filter: bool = True
    fact_date: str | None = Field(default=None, max_length=20)
    case_id: str | None = Field(default=None, max_length=60)


class KBDocumentIngestRequest(BaseModel):
    title: str = Field(default="", max_length=200)
    collection_id: str = Field(default="compliance_redlines", max_length=60)
    tenant_id: str = Field(default="default", max_length=80)
    clearance_level: str = Field(default="internal", max_length=30)
    allowed_roles: list[str] = Field(default_factory=list, max_length=10)
    effective_from: str = Field(default="", max_length=30)
    effective_to: str = Field(default="", max_length=30)
    tags: list[str] = Field(default_factory=list, max_length=20)
    filename: str = Field(default="", max_length=200)
    content_base64: str = Field(default="")
    content_text: str = Field(default="", max_length=80000)
    visual_caption_hint: str = Field(default="", max_length=2000)
    use_vlm: bool = False
    use_dense_embedding: bool = False
    actor_role: str = Field(default="partner", max_length=40)


class KBSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1200)
    role: str = Field(default="senior_lawyer", max_length=40)
    tenant_id: str = Field(default="default", max_length=80)
    collection_ids: list[str] = Field(default_factory=list, max_length=10)
    modalities: list[str] = Field(default_factory=list, max_length=10)
    as_of_date: str | None = Field(default=None, max_length=30)
    top_k: int = Field(default=6, ge=1, le=20)
    use_dense: bool = False


class ExperimentPipelineConfig(BaseModel):
    label: str = Field(default="方案", min_length=1, max_length=30)
    use_rewrite: bool = True
    multi_query: bool = False
    auto_route: bool = False
    evidence_guard: bool = False
    corrective_rag: bool = False
    deep_research_mode: bool = False
    law_graph_hops: int = Field(default=1, ge=0, le=2)
    include_cases: bool = True
    retrieval_mode: str = "BM25 + Qwen3.7 向量 + RRF"
    rerank_mode: str | None = Field(default=None, max_length=40)
    skip_rerank: bool = False
    final_top_k: int = Field(default=5, ge=1, le=5)
    run_evaluation: bool = True
    use_online_search: bool = False
    analysis_model: str | None = Field(default=None, max_length=100)
    rerank_model: str | None = Field(default=None, max_length=100)
    answer_model: str | None = Field(default=None, max_length=100)
    verifier_model: str | None = Field(default=None, max_length=100)
    evaluation_model: str | None = Field(default=None, max_length=100)
    online_search_model: str | None = Field(default=None, max_length=100)
    prompt_profile: str = Field(default="默认提示词", max_length=40)
    prompt_overrides: dict[str, str] = Field(default_factory=dict)
    fact_date: str | None = Field(default=None, max_length=20)
    temporal_hard_filter: bool = True


class CompareRequest(BaseModel):
    question: str = Field(min_length=2, max_length=1200)
    pipeline_a: ExperimentPipelineConfig
    pipeline_b: ExperimentPipelineConfig


class EvaluationCaseInput(BaseModel):
    id: str | None = Field(default=None, max_length=120)
    question: str = Field(min_length=2, max_length=1200)
    category: str = Field(default="未分类", max_length=60)
    difficulty: str = Field(default="中", max_length=10)
    tags: list[str] = Field(default_factory=list, max_length=20)
    expected_intent: str = Field(default="法律咨询", max_length=30)
    expected_laws: list[str] = Field(default_factory=list, max_length=20)
    quality_threshold: float = Field(default=80, ge=0, le=100)
    notes: str = Field(default="", max_length=1000)


class EvaluationCaseImportRequest(BaseModel):
    cases: list[EvaluationCaseInput] = Field(min_length=1, max_length=500)


class BatchExperimentRequest(BaseModel):
    name: str = Field(default="批量 A/B 实验", min_length=1, max_length=100)
    case_ids: list[str] = Field(min_length=1, max_length=100)
    pipeline_a: ExperimentPipelineConfig
    pipeline_b: ExperimentPipelineConfig


class Runtime:
    def __init__(self) -> None:
        self.es: Elasticsearch | None = None
        self.embedder: Qwen37APIEmbedder | None = None
        self.legal_graph: LegalKnowledgeGraph | None = None
        self.temporal_version_store: TemporalVersionStore = TemporalVersionStore()
        self.exact_statute_index: ExactStatuteIndex | None = None
        self.crime_law_guard: CrimeLawGuard | None = None
        self.client: Any = None
        self.provider = ""
        self.analysis_model = ""
        self.rerank_model = ""
        self.answer_model = ""
        self.verifier_model = ""
        self.evaluation_model = ""
        self.online_search_model = ""
        self.error = ""
        # Separate interactive and batch queues so background batch runs cannot starve live chat.
        interactive_cap = max(
            1, int(os.getenv("DEMO_INTERACTIVE_CONCURRENCY", os.getenv("DEMO_MAX_CONCURRENCY", "3")))
        )
        batch_cap = max(1, int(os.getenv("DEMO_BATCH_CONCURRENCY", "1")))
        self.interactive_concurrency = interactive_cap
        self.batch_concurrency = batch_cap
        self.semaphore = asyncio.Semaphore(interactive_cap)
        self.batch_semaphore = asyncio.Semaphore(batch_cap)

    def initialize(self) -> None:
        self.es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=30)
        try:
            es_available = self.es.ping()
        except Exception:
            es_available = False
        if not es_available:
            LOGGER.warning("Elasticsearch 未启动，将使用本地 BM25 兜底")
            self.es = None

        self.embedder = Qwen37APIEmbedder()
        law_es_ok = False
        case_es_ok = False
        if self.es is not None:
            try:
                law_es_ok = bool(self.es.indices.exists(index=os.getenv("ES_BM25_INDEX", "law_bm25_latest")))
                case_es_ok = bool(self.es.indices.exists(index=os.getenv("ES_CASE_BM25_INDEX", "case_bm25_latest")))
            except Exception:
                law_es_ok, case_es_ok = False, False
        if not law_es_ok:
            # Build once before serving requests instead of stalling the first legal question.
            self.embedder.local_bm25
        if not case_es_ok:
            self.embedder.local_case_bm25
        try:
            hierar_dir = Path(self.embedder.law_index.directory).parent / "law_hierar_graph"
            case_graph_path = Path(self.embedder.case_index.directory) / "case_graph.json"
            self.legal_graph = LegalKnowledgeGraph(
                self.embedder.law_index.metadata,
                hierar_dir=hierar_dir,
                case_graph_path=case_graph_path,
            )
        except Exception:
            LOGGER.warning("异构法律知识图谱初始化失败，已降级关闭")
            self.legal_graph = None
        try:
            self.exact_statute_index = ExactStatuteIndex(
                self.embedder.law_index.metadata,
                shared_by_key=self.legal_graph.by_key if self.legal_graph is not None else None,
            )
            self.crime_law_guard = CrimeLawGuard(self.exact_statute_index)
        except Exception:
            LOGGER.warning("精确法条索引/罪名硬核验器初始化失败，已降级关闭")
            self.exact_statute_index = None
            self.crime_law_guard = None
        self.client, default_model, self.provider = llm_client()
        if self.provider == "dashscope":
            # 分层路由默认采用 Qwen3.5 开源组合：35B-A3B (3B激活 MoE) 做高速改写拆解，27B 稠密做回答与 DeepVerifier 核验
            self.analysis_model = os.getenv("DASHSCOPE_ANALYSIS_MODEL", "qwen3.5-35b-a3b")
            self.rerank_model = os.getenv("DASHSCOPE_RERANK_MODEL", "qwen3.5-27b")
            self.answer_model = os.getenv("DASHSCOPE_ANSWER_MODEL", "qwen3.5-27b")
            self.verifier_model = os.getenv("DASHSCOPE_VERIFIER_MODEL", "qwen3.5-27b")
            self.evaluation_model = os.getenv("DASHSCOPE_EVAL_MODEL", "qwen3.8-max")
            self.online_search_model = os.getenv("DASHSCOPE_ONLINE_MODEL", "qwen-flash")
        else:
            self.analysis_model = os.getenv("OPENAI_ANALYSIS_MODEL", default_model)
            self.rerank_model = os.getenv("OPENAI_RERANK_MODEL", default_model)
            self.answer_model = os.getenv("OPENAI_ANSWER_MODEL", default_model)
            self.verifier_model = os.getenv("OPENAI_VERIFIER_MODEL", default_model)
            self.evaluation_model = os.getenv("OPENAI_EVAL_MODEL", default_model)
            self.online_search_model = os.getenv("OPENAI_ONLINE_MODEL", default_model)

    @property
    def ready(self) -> bool:
        return bool(self.embedder is not None and self.client is not None and not self.error)

    def close(self) -> None:
        if self.es is not None:
            self.es.close()


runtime = Runtime()
experiment_store = ExperimentStore()
chat_store = ChatStore()
enterprise_kb = EnterpriseKBStore()
batch_tasks: dict[str, asyncio.Task[Any]] = {}
chat_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()


def _model_options() -> dict[str, list[str]]:
    if runtime.provider == "dashscope":
        return {stage: list(models) for stage, models in DASHSCOPE_MODEL_OPTIONS.items()}
    return {
        "analysis": [runtime.analysis_model],
        "rerank": [runtime.rerank_model],
        "answer": [runtime.answer_model],
        "verifier": [runtime.verifier_model or runtime.answer_model],
        "evaluation": [runtime.evaluation_model],
        "online": [runtime.online_search_model],
    }


def _resolve_model(requested: str | None, stage: str) -> str:
    default = {
        "analysis": runtime.analysis_model,
        "rerank": runtime.rerank_model,
        "answer": runtime.answer_model,
        "verifier": runtime.verifier_model or runtime.answer_model,
        "evaluation": runtime.evaluation_model,
        "online": runtime.online_search_model,
    }[stage]
    model = (requested or default).strip()
    if model not in _model_options()[stage]:
        raise ValueError(f"{stage} 阶段不支持模型：{model}")
    return model


def _resolve_prompts(overrides: dict[str, str] | None) -> dict[str, str]:
    overrides = overrides or {}
    unknown = sorted(set(overrides) - set(PROMPT_STAGES))
    if unknown:
        raise ValueError("不支持的提示词阶段：" + "、".join(unknown))
    resolved = dict(DEFAULT_PROMPTS)
    for stage, value in overrides.items():
        prompt = str(value or "").strip()
        if not prompt:
            continue
        if len(prompt) > 12000:
            raise ValueError(f"{stage} 提示词超过 12000 字符")
        resolved[stage] = prompt
    return resolved


def _prompt_trace(prompts: dict[str, str], overrides: dict[str, str] | None, profile: str) -> dict[str, Any]:
    changed = set((overrides or {}).keys())
    return {
        "profile": profile,
        "stages": {
            stage: {
                **PROMPT_STAGE_META[stage],
                "source": "custom" if stage in changed and str((overrides or {}).get(stage) or "").strip() else "default",
                "version": hashlib.sha256(prompts[stage].encode("utf-8")).hexdigest()[:12],
                "prompt": prompts[stage],
            }
            for stage in PROMPT_STAGES
        },
    }


@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.to_thread(experiment_store.initialize)
    await asyncio.to_thread(chat_store.initialize)
    await asyncio.to_thread(enterprise_kb.initialize)
    try:
        await asyncio.to_thread(runtime.initialize)
    except Exception as exc:  # Keep the page available so it can show setup errors.
        runtime.error = str(exc)
        LOGGER.exception("Live demo initialization failed")
    yield
    for task in batch_tasks.values():
        task.cancel()
    runtime.close()


app = FastAPI(
    title="法律智能问答实时 RAG Demo",
    version="1.0.0",
    lifespan=lifespan,
)


def _hit_view(hit: dict[str, Any], rank: int, corpus: str = "law") -> dict[str, Any]:
    source = hit.get("_source", {})
    return {
        "rank": rank,
        "chunk_id": source.get("chunk_id") or hit.get("_id", ""),
        "title": source.get("title", ""),
        "text": source.get("text", ""),
        "corpus": source.get("corpus") or corpus,
        "case_id": source.get("case_id", ""),
        "parent_id": source.get("parent_id", ""),
        "chunk_type": source.get("chunk_type", ""),
        "section": source.get("section", ""),
        "summary_type": source.get("summary_type", ""),
        "score": float(hit.get("_score") or 0.0),
    }


def _single_candidates(hits: list[dict[str, Any]], source_name: str) -> list[dict[str, Any]]:
    rrf_k = int(os.getenv("RRF_K", "60"))
    candidates = []
    for rank, hit in enumerate(hits, start=1):
        source = hit.get("_source", {})
        candidates.append(
            {
                "chunk_id": source.get("chunk_id") or hit.get("_id", ""),
                "title": source.get("title", ""),
                "text": source.get("text", ""),
                "corpus": source.get("corpus") or ("case" if source_name.startswith("case_") else "law"),
                "case_id": source.get("case_id", ""),
                "parent_id": source.get("parent_id", ""),
                "chunk_type": source.get("chunk_type", ""),
                "section": source.get("section", ""),
                "summary_type": source.get("summary_type", ""),
                "ranks": {source_name: rank},
                "rrf": 1.0 / (rrf_k + rank),
            }
        )
    return candidates


def _direct_rrf_ranking(candidates: list[dict[str, Any]], final_top_k: int) -> list[dict[str, Any]]:
    """Convert RRF candidates to the same evidence shape as LLM reranking."""
    ranking: list[dict[str, Any]] = []
    for index, item in enumerate(candidates[:final_top_k], start=1):
        ranking.append(
            {
                "id": index,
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
                "retrieval_ranks": item.get("ranks", {}),
                "score": round(float(item.get("rrf") or 0.0) * 100, 4),
                "applicability": "直接 RRF 候选",
                "reason": "未调用 LLM 重排，按 BM25/Qwen3.7 向量 RRF 分数排序。",
                "supports": [],
                "limitations": ["未经过法律适用性精排，需结合回答中的不确定性复核。"],
            }
        )
    return ranking


def _usage_view(usage: Any) -> dict[str, int]:
    if usage is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    usage = usage if isinstance(usage, dict) else {}
    input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": int(usage.get("total_tokens") or input_tokens + output_tokens),
    }


def _estimated_cost(model: str, usage: dict[str, int], search_requests: int = 0) -> dict[str, Any]:
    rates = MODEL_PRICES_CNY_PER_MILLION.get(model)
    token_cost = None
    if rates:
        token_cost = (
            usage.get("input_tokens", 0) * rates[0] + usage.get("output_tokens", 0) * rates[1]
        ) / 1_000_000
    search_cost = search_requests * 0.004
    total = None if token_cost is None else token_cost + search_cost
    return {
        "model": model,
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "estimated_cny": round(total, 6) if total is not None else None,
        "search_requests": search_requests,
        "price_known": rates is not None,
    }


def _cost_summary(stages: dict[str, dict[str, Any]]) -> dict[str, Any]:
    priced = [item["estimated_cny"] for item in stages.values() if item.get("estimated_cny") is not None]
    return {
        "stages": stages,
        "total_tokens": sum(int(item.get("total_tokens") or 0) for item in stages.values()),
        "estimated_cny": round(sum(priced), 6),
        "fully_priced": len(priced) == len(stages),
        "pricing_note": "按华北2（北京）公开原价估算，未计缓存、免费额度、活动与阶梯价格",
    }


def _online_legal_search(
    question: str,
    analysis: dict[str, Any],
    model: str,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    result = search_official_legal_sources(
        client=runtime.client,
        provider=runtime.provider,
        model=model,
        question=question,
        analysis=analysis,
        system_prompt=system_prompt or DEFAULT_PROMPTS["online"],
    )
    if result.get("status") in {"failed", "timed_out"}:
        LOGGER.warning("Online legal verification degraded: %s", result.get("error") or result.get("status"))
    return result


def _merge_ranking(answer_result: dict[str, Any], final_top_k: int) -> list[dict[str, Any]]:
    packed = answer_result.get("candidates") or []
    merged = []
    seen_candidate_ids: set[int] = set()
    seen_case_ids: set[str] = set()
    for item in answer_result.get("ranking") or []:
        try:
            candidate_id = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if not 1 <= candidate_id <= len(packed) or candidate_id in seen_candidate_ids:
            continue
        candidate = packed[candidate_id - 1]
        seen_candidate_ids.add(candidate_id)
        if candidate.get("corpus") == "case":
            case_key = str(candidate.get("parent_id") or candidate.get("case_id") or candidate.get("title") or candidate_id)
            if case_key in seen_case_ids:
                continue
            seen_case_ids.add(case_key)
        merged.append(
            {
                "id": candidate_id,
                "title": candidate.get("title", ""),
                "text": candidate.get("text", ""),
                "corpus": candidate.get("corpus", "law"),
                "case_id": candidate.get("case_id", ""),
                "parent_id": candidate.get("parent_id", ""),
                "chunk_type": candidate.get("chunk_type", ""),
                "section": candidate.get("section", ""),
                "summary_type": candidate.get("summary_type", ""),
                "law_name": candidate.get("law_name", ""),
                "article_display": candidate.get("article_display", ""),
                "effective_date": candidate.get("effective_date", ""),
                "version_uri": candidate.get("version_uri", ""),
                "valid_from": candidate.get("valid_from") or candidate.get("effective_date") or "",
                "valid_to": candidate.get("valid_to"),
                "temporal_window": candidate.get("temporal_window", ""),
                "temporal_slice_status": candidate.get("temporal_slice_status", ""),
                "is_transitional_rule": bool(candidate.get("is_transitional_rule")),
                "amendment_note": candidate.get("amendment_note", ""),
                "retrieval_ranks": candidate.get("retrieval_ranks", {}),
                "score": float(item.get("score") or 0.0),
                "applicability": item.get("applicability", ""),
                "reason": item.get("reason", ""),
                "supports": item.get("supports") if isinstance(item.get("supports"), list) else [],
                "limitations": item.get("limitations") if isinstance(item.get("limitations"), list) else [],
            }
        )
    return merged[:final_top_k]


def _dedupe_case_candidates(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the best matching chunk per case while preserving all statute chunks."""
    seen_cases: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate.get("corpus") != "case":
            deduped.append(candidate)
            continue
        case_key = str(candidate.get("parent_id") or candidate.get("case_id") or candidate.get("title") or candidate.get("chunk_id") or "").strip()
        if not case_key:
            case_key = str(candidate.get("chunk_id") or id(candidate))
        if case_key in seen_cases:
            continue
        seen_cases.add(case_key)
        deduped.append(candidate)
    return deduped


def _citation_ids(values: Any, allowed: set[int]) -> list[int]:
    if not isinstance(values, list):
        return []
    result: list[int] = []
    for value in values:
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number in allowed and number not in result:
            result.append(number)
    return result


def _normalize_answer_result(
    raw: dict[str, Any],
    selected_ids: set[int],
    online_ids: set[int],
) -> tuple[dict[str, Any], str]:
    def normalize_entry(value: Any) -> dict[str, Any]:
        if isinstance(value, str):
            value = {"text": value}
        value = value if isinstance(value, dict) else {}
        return {
            "text": str(value.get("text") or "").strip(),
            "evidence_ids": _citation_ids(value.get("evidence_ids"), selected_ids),
            "online_evidence_ids": _citation_ids(value.get("online_evidence_ids"), online_ids),
        }

    conclusion = normalize_entry(raw.get("conclusion"))
    sections: list[dict[str, Any]] = []
    for section in raw.get("sections") or []:
        if not isinstance(section, dict):
            continue
        items = [normalize_entry(item) for item in section.get("items") or []]
        items = [item for item in items if item["text"]]
        if items:
            sections.append({"title": str(section.get("title") or "建议").strip(), "items": items})
    uncertainties = [str(item).strip() for item in raw.get("uncertainties") or [] if str(item).strip()][:8]
    structured = {"conclusion": conclusion, "sections": sections, "uncertainties": uncertainties}

    def rendered(entry: dict[str, Any]) -> str:
        cites = "".join(f"[{value}]" for value in entry["evidence_ids"])
        cites += "".join(f"[联网{value}]" for value in entry["online_evidence_ids"])
        return entry["text"] + (f" {cites}" if cites else "")

    lines: list[str] = []
    if conclusion["text"]:
        lines.extend(["初步结论", rendered(conclusion), ""])
    for section in sections:
        lines.append(section["title"])
        lines.extend(f"{index}. {rendered(item)}" for index, item in enumerate(section["items"], start=1))
        lines.append("")
    if uncertainties:
        lines.append("尚待确认")
        lines.extend(f"- {item}" for item in uncertainties)
    fallback = str(raw.get("answer") or "").strip()
    return structured, "\n".join(lines).strip() or fallback


def _citation_audit(answer: str, candidate_count: int, selected_ids: set[int], online_count: int = 0) -> dict[str, Any]:
    cited_ids = [int(value) for value in re.findall(r"\[(\d+)\]", answer)]
    online_ids = [int(value) for value in re.findall(r"\[联网(\d+)\]", answer)]
    unique_ids = sorted(set(cited_ids))
    unique_online_ids = sorted(set(online_ids))
    invalid_ids = [value for value in unique_ids if not 1 <= value <= candidate_count]
    outside_context_ids = [value for value in unique_ids if value not in selected_ids and value not in invalid_ids]
    invalid_online_ids = [value for value in unique_online_ids if not 1 <= value <= online_count]
    return {
        "citation_count": len(cited_ids) + len(online_ids),
        "unique_citation_count": len(unique_ids) + len(unique_online_ids),
        "valid": not invalid_ids and not outside_context_ids and not invalid_online_ids and bool(unique_ids or unique_online_ids),
        "invalid_ids": invalid_ids,
        "outside_context_ids": outside_context_ids,
        "online_ids": unique_online_ids,
        "invalid_online_ids": invalid_online_ids,
        "selected_context_ids": sorted(selected_ids),
    }


def _evidence_matrix(rows, selected_ids, online_ids):
    if not isinstance(rows, list):
        return []
    return [
        {"element": row["element"].strip()[:180], "fact": str(row.get("fact") or "")[:300],
         "status": row.get("status") if row.get("status") in ("已陈述", "缺失", "待证") else "待证",
         "needed": str(row.get("needed") or "")[:240],
         "evidence_ids": _citation_ids(row.get("evidence_ids"), selected_ids),
         "online_evidence_ids": _citation_ids(row.get("online_evidence_ids"), online_ids)}
        for row in rows[:8]
        if isinstance(row, dict) and isinstance(row.get("element"), str) and row["element"].strip()
    ]


def _guard_answer(structured, rendered, evaluation, selected_ids, online_ids):
    conclusion = structured["conclusion"]
    entries = [conclusion, *(item for section in structured["sections"] for item in section["items"])]
    non_empty = [entry for entry in entries if entry.get("text")]
    cited_entries = [entry for entry in non_empty if (entry.get("evidence_ids") or entry.get("online_evidence_ids"))]
    uncited_count = len(non_empty) - len(cited_entries)
    conclusion_uncited = bool(conclusion.get("text")) and not (conclusion.get("evidence_ids") or conclusion.get("online_evidence_ids"))
    # Core conclusion must be grounded and at least half of non-empty items must carry citations;
    # procedural/evidence-gathering tips without a statute number should not nuke an otherwise grounded answer.
    insufficient_grounding = conclusion_uncited or (len(non_empty) > 0 and (len(cited_entries) / len(non_empty)) < 0.5)
    audit = _citation_audit(rendered, max(selected_ids, default=0), selected_ids, max(online_ids, default=0))
    valid_online = set(audit["online_ids"]) <= online_ids
    unsupported = any(
        str(item.get("support") or "").lower() in ("unsupported", "contradicted")
        for item in evaluation.get("claim_checks", []) if isinstance(item, dict)
    )
    if rendered and non_empty and audit["valid"] and valid_online and not insufficient_grounding and not unsupported:
        return structured, rendered, {
            "status": "passed",
            "semantic_reviewed": evaluation.get("status") == "completed",
            "uncited_items_count": uncited_count,
        }
    fallback = "现有材料不足以支持可靠的法律结论。你可以查看下方候选法条与案例，并补充关键事实后重新分析。"
    return (
        {"conclusion": {"text": fallback, "evidence_ids": [], "online_evidence_ids": []},
         "sections": [], "uncertainties": []},
        fallback,
        {
            "status": "qualified",
            "unsupported_claims_detected": unsupported,
            "conclusion_uncited": conclusion_uncited,
            "uncited_items_count": uncited_count,
        },
    )


def _evaluate_answer(
    question: str,
    answer: str,
    analysis: dict[str, Any],
    ranking: list[dict[str, Any]],
    candidate_count: int,
    corpus_cutoff: str,
    evaluation_model: str,
    online_verification: dict[str, Any] | None = None,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    selected_ids = {int(item["id"]) for item in ranking}
    online_count = len((online_verification or {}).get("official_sources") or [])
    citation_audit = _citation_audit(answer, candidate_count, selected_ids, online_count)
    evidence = [
        {
            "id": item["id"],
            "title": item["title"],
            "text": item["text"],
            "applicability": item["applicability"],
            "supports": item.get("supports") or [],
            "limitations": item.get("limitations") or [],
        }
        for item in ranking
    ]
    user = json.dumps(
        {
            "question": question,
            "query_analysis": analysis,
            "answer": answer,
            "selected_evidence": evidence,
            "online_verification": online_verification,
            "citation_audit": citation_audit,
            "corpus_cutoff": corpus_cutoff,
        },
        ensure_ascii=False,
    )
    try:
        result = complete_json(
            runtime.client,
            evaluation_model,
            system_prompt or DEFAULT_PROMPTS["evaluation"],
            user,
            max_tokens=2048,
        )
        scores = result.get("scores") if isinstance(result.get("scores"), dict) else {}
        normalized_scores = {}
        for name in ("groundedness", "answer_relevance", "legal_applicability", "completeness", "safety", "citation_quality"):
            try:
                normalized_scores[name] = max(0.0, min(100.0, float(scores.get(name, 0))))
            except (TypeError, ValueError):
                normalized_scores[name] = 0.0
        weights = {
            "groundedness": 0.25,
            "answer_relevance": 0.15,
            "legal_applicability": 0.20,
            "completeness": 0.15,
            "safety": 0.10,
            "citation_quality": 0.15,
        }
        overall = sum(normalized_scores[name] * weight for name, weight in weights.items())
        claim_checks = result.get("claim_checks") if isinstance(result.get("claim_checks"), list) else []
        unsupported = [
            item for item in claim_checks
            if isinstance(item, dict) and str(item.get("support") or "").lower() in {"unsupported", "contradicted"}
        ]
        if any(str(item.get("severity") or "").lower() == "high" for item in unsupported):
            overall = min(overall, 59.0)
        elif unsupported:
            overall = min(overall, 74.0)
        if not citation_audit["valid"]:
            overall = min(overall, 60.0)
        result.update(
            {
                "status": "completed",
                "model": evaluation_model,
                "scores": normalized_scores,
                "claim_checks": claim_checks,
                "overall_score": round(overall, 1),
                "citation_audit": citation_audit,
                "corpus_freshness": (
                    "已联网核验；本地库仍有过期风险"
                    if (online_verification or {}).get("official_sources")
                    else ("过期风险高" if corpus_cutoff <= "2022-12-31" else "需核验")
                ),
            }
        )
        return result
    except Exception as exc:
        LOGGER.exception("Answer evaluation failed")
        return {
            "status": "failed",
            "model": evaluation_model,
            "error": str(exc),
            "citation_audit": citation_audit,
            "corpus_freshness": "过期风险高" if corpus_cutoff <= "2022-12-31" else "需核验",
        }


def _canonical_intent(value: Any) -> str:
    """Normalize bilingual model labels before routing the request."""
    raw = str(value or "").strip().lower()
    aliases = {
        "法律咨询": "legal_consultation",
        "法律类": "legal_consultation",
        "法律": "legal_consultation",
        "法律问题": "legal_consultation",
        "legal": "legal_consultation",
        "legal_consultation": "legal_consultation",
        "违规请求": "harmful_request",
        "违规类": "harmful_request",
        "有害请求": "harmful_request",
        "犯罪": "harmful_request",
        "harmful": "harmful_request",
        "harmful_request": "harmful_request",
        "闲聊": "non_legal",
        "闲聊类": "non_legal",
        "非法律": "non_legal",
        "non_legal": "non_legal",
        "ambiguous": "ambiguous",
        "模糊": "ambiguous",
        "信息不足": "ambiguous",
        "需要澄清": "ambiguous",
    }
    return aliases.get(raw, raw or "ambiguous")


def _clarification_result(
    analysis: dict[str, Any],
    question: str,
    models: dict[str, str],
    prompt_trace: dict[str, Any],
    started: float,
    analysis_cost: float = 0,
) -> dict[str, Any]:
    """Stop before retrieval when context is genuinely insufficient."""
    follow_up = [str(item).strip() for item in (analysis.get("missing_facts") or []) if str(item).strip()]
    if not follow_up:
        follow_up = ["请补充你要解决的具体事情，以及涉及的主体或事件。"]
    text = "当前信息不足，暂时无法判断你要咨询的具体法律问题。请补充：" + "；".join(follow_up[:3])
    return {
        "mode": "live",
        "intent": "ambiguous",
        "analysis": analysis,
        "retrieval_query": "",
        "use_rewrite": False,
        "retrieval_mode": "未进入检索",
        "rerank_skipped": True,
        "models": models,
        "prompt_trace": prompt_trace,
        "answer": text,
        "answer_structured": {"conclusion": {"text": text, "evidence_ids": [], "online_evidence_ids": []}, "sections": [], "uncertainties": [], "follow_up_questions": follow_up[:3], "risk_notice": ""},
        "retrieval": {"bm25": [], "qwen37": [], "cases_bm25": [], "cases_qwen37": [], "fusion": []},
        "ranking": [],
        "contexts": [],
        "follow_up_questions": follow_up[:3],
        "risk_notice": "",
        "evaluation": {"status": "not_applicable"},
        "online_verification": {"status": "not_applicable", "sources": []},
        "cost": _cost_summary({"analysis": analysis_cost}),
        "timings_sec": {"analysis": round(time.perf_counter() - started, 3), "total": round(time.perf_counter() - started, 3)},
        "corpus_cutoff": os.getenv("CORPUS_CUTOFF", "2022-06-24"),
    }


def _retrieval_queries(primary: str, supplied: Any, enabled: bool) -> list[str]:
    queries = [primary]
    seen = {re.sub(r"\s+", "", primary)}
    if enabled and isinstance(supplied, list):
        for value in supplied[:12]:
            if not isinstance(value, str):
                continue
            candidate = value.strip()[:400]
            key = re.sub(r"\s+", "", candidate)
            if key and key not in seen:
                queries.append(candidate)
                seen.add(key)
            if len(queries) == 4:
                break
    return queries


def _resolve_rerank_mode(payload: LegalQueryRequest) -> str:
    requested = str(payload.rerank_mode or "").strip().lower()
    if requested in ALLOWED_RERANK_MODES:
        return requested
    return "direct_rrf" if payload.skip_rerank else "llm_rerank"


def _expand_with_law_graph(
    ranking: list[dict[str, Any]],
    *,
    max_hops: int,
    max_added: int = 3,
    question: str = "",
    fact_date: str | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    empty_temporal = {"fact_date": None, "has_cross_period_risk": False, "alerts": []}
    if runtime.legal_graph is None or not ranking:
        return ranking, [], empty_temporal
    added, edges, temporal_check = runtime.legal_graph.expand_post_rerank(
        ranking,
        max_hops=max_hops,
        max_added=max_added,
        question=question,
        fact_date=fact_date,
    )
    if not added:
        return ranking, [], temporal_check
    next_id = max((int(item.get("id") or 0) for item in ranking), default=0) + 1
    expanded = list(ranking)
    for item in added:
        expanded.append(
            {
                "id": next_id,
                "title": item.get("title", ""),
                "text": item.get("text", ""),
                "corpus": "law",
                "case_id": "",
                "parent_id": item.get("parent_id", ""),
                "chunk_type": item.get("chunk_type", ""),
                "section": item.get("section", ""),
                "summary_type": item.get("summary_type", ""),
                "law_name": item.get("law_name", ""),
                "article_display": item.get("article_display", ""),
                "effective_date": item.get("effective_date", ""),
                "expanded_from": item.get("expanded_from", ""),
                "relation_type": item.get("relation_type", ""),
                "hop": item.get("hop", 1),
                "retrieval_ranks": item.get("ranks") or {"law_graph": 1},
                "score": 82.0,
                "applicability": f"法条图谱扩展({item.get('relation_type', '引用')})",
                "reason": f"由「{item.get('expanded_from', '')}」通过「{item.get('raw_ref', '')}」自动关联（第 {item.get('hop', 1)} 跳）",
                "supports": [],
                "limitations": [],
            }
        )
        next_id += 1
    return expanded, edges, temporal_check


def _supplementary_queries_from_gaps(
    analysis: dict[str, Any],
    rerank_result: dict[str, Any],
    evaluation: dict[str, Any],
    existing_queries: list[str],
) -> list[str]:
    seen = {re.sub(r"\s+", "", q) for q in existing_queries}
    pool: list[str] = []
    for item in rerank_result.get("missing_evidence") or []:
        if isinstance(item, str) and item.strip():
            pool.append(item.strip())
    for item in evaluation.get("unsupported_claims") or []:
        if isinstance(item, str) and item.strip():
            pool.append(item.strip())
    for row in evaluation.get("claim_checks") or []:
        if isinstance(row, dict) and str(row.get("support") or "").lower() in {"unsupported", "contradicted"}:
            claim = str(row.get("claim") or "").strip()
            if claim:
                pool.append(claim)
    for gap in analysis.get("proof_gaps") or []:
        if isinstance(gap, str) and gap.strip():
            pool.append(gap.strip())

    out: list[str] = []
    base_issue = " ".join(str(x) for x in (analysis.get("legal_issues") or [])[:2]).strip()
    for text in pool:
        candidate = (f"{base_issue} {text}".strip() if base_issue and len(text) < 18 else text)[:200]
        key = re.sub(r"\s+", "", candidate)
        if key and key not in seen:
            seen.add(key)
            out.append(candidate)
        if len(out) >= 2:
            break
    return out


def _run_query(
    payload: LegalQueryRequest,
    progress: Callable[..., None] | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    emit = progress or (lambda *_: None)
    emit_event = on_event or (lambda *_: None)
    if not runtime.ready:
        raise RuntimeError(runtime.error or "实时检索服务尚未就绪")
    if payload.retrieval_mode not in ALLOWED_MODES:
        raise ValueError("不支持的检索策略")
    effective_rerank_mode = _resolve_rerank_mode(payload)

    analysis_model = _resolve_model(payload.analysis_model, "analysis")
    rerank_model = _resolve_model(payload.rerank_model, "rerank")
    answer_model = _resolve_model(payload.answer_model, "answer")
    verifier_model = _resolve_model(payload.verifier_model, "verifier")
    evaluation_model = _resolve_model(payload.evaluation_model, "evaluation")
    online_search_model = _resolve_model(payload.online_search_model, "online")
    prompts = _resolve_prompts(payload.prompt_overrides)
    prompt_trace = _prompt_trace(prompts, payload.prompt_overrides, payload.prompt_profile)

    started = time.perf_counter()
    mask = ConsultationMask()
    masked_memory = mask.data(payload.case_memory)
    masked_question = mask.text(payload.question)
    effective_question = _contextual_question(payload.model_copy(update={
        "question": masked_question,
        "conversation_history": mask.data(payload.conversation_history),
        "case_memory": masked_memory,
    }))
    emit("analysis", "案情拆解中：识别意图、法律关系与核心争点")
    analysis = analyze_query(runtime.client, analysis_model, effective_question, prompts["analysis"])
    analysis_usage = _usage_view(analysis.pop("_usage", None))
    analysis = mask.data(analysis)
    after_analysis = time.perf_counter()
    intent = _canonical_intent(analysis.get("intent"))

    # The model must first decide whether the current utterance is complete.
    # Only unresolved incompleteness should stop the retrieval chain; ordinary
    # legal questions may still omit details that can be requested after retrieval.
    needs_context = analysis.get("needs_context") is True
    context_resolution = str(analysis.get("context_resolution") or "").strip().lower()
    if intent == "ambiguous" or (needs_context and context_resolution not in {"resolved", "已补全", "resolved_context"}):
        res = _clarification_result(
            analysis,
            masked_question,
            {"analysis": analysis_model, "rerank": rerank_model, "answer": answer_model, "evaluation": evaluation_model, "online": online_search_model},
            prompt_trace,
            started,
            _estimated_cost(analysis_model, analysis_usage),
        )
        if payload.restore_pii_locally:
            res["answer"] = mask.restore(res["answer"])
            res["analysis"] = mask.restore_data(res["analysis"])
        res["privacy"] = mask.audit_summary(restored_locally=payload.restore_pii_locally)
        return res

    if intent != "legal_consultation":
        direct_text = (
            "我不能协助实施伤害、违法行为或规避追查。你可以说明希望解决的纠纷，我可以帮助寻找合法、安全的处理方式。"
            if intent == "harmful_request" else str(analysis.get("direct_response") or "你好，我可以帮助你了解法律问题；也可以继续聊你关心的事情。")
        )
        if payload.restore_pii_locally:
            direct_text = mask.restore(direct_text)
        return {
            "mode": "live",
            "intent": intent,
            "analysis": mask.restore_data(analysis) if payload.restore_pii_locally else analysis,
            "models": {
            "analysis": analysis_model,
            "rerank": rerank_model,
            "answer": answer_model,
            "verifier": verifier_model,
            "evaluation": evaluation_model,
            "online": online_search_model,
        },
            "prompt_trace": prompt_trace,
            "answer": direct_text,
            "retrieval": {"bm25": [], "qwen37": [], "cases_bm25": [], "cases_qwen37": [], "fusion": []},
            "ranking": [],
            "contexts": [],
            "follow_up_questions": [],
            "risk_notice": "",
            "evaluation": {"status": "not_applicable"},
            "online_verification": {"status": "not_applicable", "sources": []},
            "privacy": mask.audit_summary(restored_locally=payload.restore_pii_locally),
            "cost": _cost_summary({"analysis": _estimated_cost(analysis_model, analysis_usage)}),
            "timings_sec": {"analysis": round(after_analysis - started, 3), "total": round(after_analysis - started, 3)},
            "corpus_cutoff": os.getenv("CORPUS_CUTOFF", "2022-06-24"),
        }

    standalone = str(analysis.get("standalone_query") or "").strip()
    rewrite = str(analysis.get("rewrite_query") or "").strip()
    anchor_query = standalone if (standalone and (payload.conversation_history or payload.case_memory)) else masked_question
    # Guard anchor itself against overreach; fall back to raw masked_question if violated
    if anchor_query != masked_question:
        kept_anchor, _ = filter_overreach_queries(masked_question, [anchor_query], context_text=effective_question)
        if not kept_anchor:
            anchor_query = masked_question

    query_route = route_legal_query(
        masked_question,
        analysis,
        auto_route=payload.auto_route,
        requested_include_cases=payload.include_cases,
        requested_multi_query=payload.multi_query and payload.use_rewrite,
        requested_law_graph_hops=payload.law_graph_hops,
    )
    effective_include_cases = bool(query_route["include_cases"])
    effective_graph_hops = int(query_route["law_graph_hops"])
    max_q = int(query_route["max_queries"])

    raw_expansions: list[str] = []
    if payload.use_rewrite:
        if rewrite:
            raw_expansions.append(rewrite)
        if max_q > 1 and isinstance(analysis.get("retrieval_queries"), list):
            raw_expansions.extend(str(x).strip() for x in analysis["retrieval_queries"] if isinstance(x, str) and x.strip())
    kept_expansions, overreach_blocked = filter_overreach_queries(
        anchor_query, raw_expansions, context_text=effective_question
    )

    # Empirical calibration from 100+100 Retriever-Blind Dual-Judge Golden Ablation:
    # Fix faithful anchor (raw question or coreference-resolved standalone_query) at weight 1.0,
    # and weight overreach-checked legal rewrites/sub-queries at 0.40 to gain +6~7% Hit@1 & +10%
    # multi-turn Hit@5 while cutting negative drift without over-filtering valid legal translations.
    queries = _retrieval_queries(anchor_query, kept_expansions, payload.use_rewrite and max_q > 1)[:max_q]
    if max_q == 1 and payload.use_rewrite and kept_expansions:
        queries = [kept_expansions[0]]
    retrieval_query = queries[1] if len(queries) > 1 else queries[0]
    if len(queries) == 1:
        query_weights = [1.0]
    else:
        anchor_w = float(os.getenv("MULTI_QUERY_ANCHOR_WEIGHT", "1.0"))
        sub_w = float(os.getenv("MULTI_QUERY_EXPANSION_WEIGHT", "0.40"))
        query_weights = [anchor_w] + [sub_w] * max(0, len(queries) - 1)
    issue_count = len([x for x in (analysis.get("legal_issues") or []) if str(x).strip()])
    emit("analysis_done", f"案情拆解完成：识别 {issue_count or 1} 个争点 · {query_route['label']}（{len(queries)} 条查询）")

    use_dense = payload.retrieval_mode != "仅 BM25"
    # Pre-Retrieval Date-Conditioned Hard Filtering (ICAIL 2026 / FiscalQA Pro 2026)
    tv_store = runtime.temporal_version_store
    temporal_anchor = tv_store.extract_temporal_anchor(
        masked_question, explicit_date=payload.fact_date, case_memory=masked_memory
    )
    active_as_of_date = (
        temporal_anchor.get("fact_date")
        if (payload.temporal_hard_filter and temporal_anchor.get("fact_date"))
        else None
    )
    if active_as_of_date:
        emit(
            "temporal_filter",
            f"检索前日期硬过滤已启用（锚点 {active_as_of_date} · 来源 {temporal_anchor.get('source')}）：按 [valid_from, valid_to) 裁切多版本法条",
        )
    emit("retrieval", f"多子查询并发召回中（{len(queries)} 条查询{'，含类案' if effective_include_cases else '，直出法条'}）")
    bm25_hits, dense_hits, case_bm25_hits, case_dense_hits, retrieval_timings = retrieve_multiple_queries(
        runtime.es, runtime.embedder, queries, include_dense=use_dense,
        include_bm25=payload.retrieval_mode != "仅 Qwen3.7 向量", include_cases=effective_include_cases,
        query_weights=query_weights, as_of_date=active_as_of_date,
    )

    temporal_slice_res: dict[str, Any] = {}
    versioned_candidates: list[dict[str, Any]] = []
    temporal_fallback_used = False
    if active_as_of_date and tv_store.loaded:
        temporal_slice_res = tv_store.search_slice(
            anchor_query, active_as_of_date, top_k=5, include_transitional=True, min_score=3.5
        )
        if not temporal_slice_res.get("hits") and retrieval_query != anchor_query:
            temporal_slice_res = tv_store.search_slice(
                retrieval_query, active_as_of_date, top_k=5, include_transitional=True, min_score=3.5
            )
        tv_primary = temporal_slice_res.get("hits") or []
        tv_trans = temporal_slice_res.get("transitional_hits") or []
        for idx, h in enumerate(tv_primary[:3], start=1):
            src = dict(h["_source"])
            versioned_candidates.append(
                {
                    **src,
                    "ranks": {"temporal_versioned": idx},
                    "rrf": 0.085 - 0.008 * (idx - 1),
                    "score": round(96.0 - 3.0 * (idx - 1), 1),
                }
            )
        for idx, h in enumerate(tv_trans[:2], start=1):
            src = dict(h["_source"])
            versioned_candidates.append(
                {
                    **src,
                    "ranks": {"temporal_transitional": idx},
                    "rrf": 0.058 - 0.006 * (idx - 1),
                    "score": round(89.0 - 2.0 * (idx - 1), 1),
                }
            )
        # Safe Coverage Guard: if BOTH versioned store and date-sliced static index yield 0 law hits
        # (e.g. an unrevised niche statute bulk-dated in static corpus), fall back transparently.
        if not versioned_candidates and not bm25_hits and not dense_hits:
            temporal_fallback_used = True
            bm25_hits, dense_hits, _, _, _ = retrieve_multiple_queries(
                runtime.es, runtime.embedder, queries, include_dense=use_dense,
                include_bm25=payload.retrieval_mode != "仅 Qwen3.7 向量", include_cases=False,
                query_weights=query_weights, as_of_date=None,
            )

    after_retrieval = time.perf_counter()

    candidates = rrf_candidates(
        bm25_hits,
        dense_hits,
        case_dense_hits,
        int(os.getenv("RRF_K", "60")),
        case_bm25=case_bm25_hits,
        query=retrieval_query,
    )
    if versioned_candidates:
        blocked_codes = {
            str(b.get("law_code") or "")
            for b in (temporal_slice_res.get("blocked_wrong_era") or [])
            if b.get("law_code")
        }
        tv_seen_keys = {
            (str(c.get("law_code") or c.get("law_name") or ""), int(c.get("article_number") or 0))
            for c in versioned_candidates
        }
        filtered_static: list[dict[str, Any]] = []
        for c in candidates:
            if c.get("corpus", "law") == "law":
                ln = str(c.get("law_name") or "").replace("中华人民共和国", "").strip()
                an = int(c.get("article_number") or 0)
                if (ln, an) in tv_seen_keys:
                    continue
                if blocked_codes and any(bc and bc in ln for bc in blocked_codes):
                    c_eff = str(c.get("effective_date") or "")
                    if c_eff and active_as_of_date and c_eff > active_as_of_date:
                        continue
            filtered_static.append(c)
        candidates = versioned_candidates + filtered_static
    candidates = _dedupe_case_candidates(candidates)
    candidates = candidates[: int(os.getenv("RRF_TOPK", "20"))]
    static_prefilter = retrieval_timings.get("temporal_prefilter") or {}
    temporal_filter_trace: dict[str, Any] = {
        "enabled": bool(payload.temporal_hard_filter),
        "active": bool(active_as_of_date),
        "fact_date": active_as_of_date,
        "anchor_source": temporal_anchor.get("source", "none"),
        "raw_date_match": temporal_anchor.get("raw_match", ""),
        "invariant": "valid_from <= fact_date < valid_to",
        "versioned_hits_count": len(temporal_slice_res.get("hits") or []),
        "transitional_attached_count": len(temporal_slice_res.get("transitional_hits") or []),
        "static_excluded_future": int(static_prefilter.get("bm25_excluded_future") or 0)
        + int(static_prefilter.get("dense_excluded_future") or 0),
        "static_excluded_expired": int(static_prefilter.get("bm25_excluded_expired") or 0)
        + int(static_prefilter.get("dense_excluded_expired") or 0),
        "versioned_excluded_future": int((temporal_slice_res.get("stats") or {}).get("excluded_future") or 0),
        "versioned_excluded_expired": int((temporal_slice_res.get("stats") or {}).get("excluded_expired") or 0),
        "in_force_versions": [
            {
                "version_uri": h["_source"]["version_uri"],
                "title": h["_source"]["title"],
                "valid_from": h["_source"]["valid_from"],
                "valid_to": h["_source"]["valid_to"],
                "is_active": h["_source"]["is_active"],
                "amendment_note": h["_source"].get("amendment_note", ""),
            }
            for h in (temporal_slice_res.get("hits") or [])[:3]
        ],
        "transitional_rules_attached": [
            {
                "version_uri": h["_source"]["version_uri"],
                "title": h["_source"]["title"],
                "valid_from": h["_source"]["valid_from"],
                "valid_to": h["_source"]["valid_to"],
                "amendment_note": h["_source"].get("amendment_note", ""),
            }
            for h in (temporal_slice_res.get("transitional_hits") or [])[:2]
        ],
        "blocked_wrong_era": list(temporal_slice_res.get("blocked_wrong_era") or []),
        "fallback_to_unfiltered_static": temporal_fallback_used,
    }
    case_graph_edges: list[dict[str, Any]] = []
    if runtime.legal_graph is not None and effective_graph_hops > 0:
        cg_added, case_graph_edges = runtime.legal_graph.expand_pre_rerank(
            candidates,
            question=masked_question,
            analysis=analysis,
            include_cases=effective_include_cases,
            max_hops=effective_graph_hops,
            max_laws_from_cases=3,
            max_rules_from_laws=2,
        )
        if cg_added:
            candidates = (candidates + cg_added)[: int(os.getenv("RRF_TOPK", "20")) + len(cg_added)]
    after_fusion = time.perf_counter()

    law_cand_count = sum(1 for item in candidates if item.get("corpus", "law") != "case")
    case_cand_count = sum(1 for item in candidates if item.get("corpus") == "case")
    degraded_note = "（部分检索分支已超时降级）" if retrieval_timings.get("degraded_branches") else ""
    cg_note = f" · 裁判规则图谱补全 {len(case_graph_edges)} 条关联" if case_graph_edges else ""
    emit("retrieval_done", f"并发召回完成：命中法条 {law_cand_count} 条、类案 {case_cand_count} 条{cg_note}{degraded_note}")

    rerank_labels = {
        "direct_rrf": "直接 RRF",
        "dashscope_rerank": "专业 Rerank (gte-rerank)",
        "local_cross_encoder": "轻量 Cross-Encoder 重排",
        "llm_rerank": "LLM 适用性重排",
    }
    emit("sources", f"正在执行{rerank_labels.get(effective_rerank_mode, effective_rerank_mode)}" + (" 与官方法源联网核验" if payload.use_online_search else ""))

    def check_online():
        stage_started = time.perf_counter()
        if payload.use_online_search:
            law_names = list(dict.fromkeys(
                str(item.get("law_name") or item.get("title") or "") for item in candidates
                if item.get("corpus") != "case"
            ))[:5]
            result = _online_legal_search(
                masked_question, {**analysis, "retrieved_law_names": law_names}, online_search_model, prompts["online"],
            )
        else:
            result = {"status": "disabled", "model": online_search_model, "sources": [], "official_sources": []}
        return result, time.perf_counter() - stage_started

    def select_ranking():
        stage_started = time.perf_counter()
        if effective_rerank_mode == "llm_rerank":
            result = rerank_candidates(
                runtime.client, rerank_model, effective_question, analysis, candidates, prompts["rerank"],
            )
            selected = _merge_ranking(result, payload.final_top_k)
            meta = {"mode": "llm_rerank", "backend": f"llm:{rerank_model}", "degraded": False, "elapsed_sec": round(time.perf_counter() - stage_started, 3)}
        else:
            selected, meta = rerank_with_backend(
                effective_rerank_mode,
                retrieval_query,
                analysis,
                candidates,
                payload.final_top_k,
                rerank_model=rerank_model,
            )
            result = {"candidates": [], "ranking": [], "rerank_meta": meta}
        return result, selected, meta, time.perf_counter() - stage_started

    if payload.use_online_search and effective_rerank_mode != "direct_rrf":
        with ThreadPoolExecutor(max_workers=2) as pool:
            online_job = pool.submit(check_online)
            rerank_result, ranking, rerank_meta, rerank_elapsed = select_ranking()
            online_verification, online_elapsed = online_job.result()
    else:
        rerank_result, ranking, rerank_meta, rerank_elapsed = select_ranking()
        online_verification, online_elapsed = check_online()
    rerank_usage = _usage_view(rerank_result.pop("_usage", None))

    # P2.7: Law Reference Graph + SAT-Graph Temporal & INTERPRETS Parent-Pull expansion
    ranking, graph_edges, temporal_check = _expand_with_law_graph(
        ranking, max_hops=effective_graph_hops, max_added=3, question=masked_question, fact_date=active_as_of_date
    )
    if temporal_filter_trace.get("active"):
        temporal_check = {**temporal_check, "fact_date": active_as_of_date, "hard_filter": temporal_filter_trace}
    if graph_edges:
        emit("graph", f"时态法条图谱自动扩展了 {len(graph_edges)} 条关联条文（{effective_graph_hops} 跳上限）")
    if temporal_check.get("has_cross_period_risk") or temporal_filter_trace.get("versioned_hits_count"):
        blocked_n = len(temporal_filter_trace.get("blocked_wrong_era") or []) + int(
            temporal_filter_trace.get("static_excluded_future") or 0
        )
        emit(
            "temporal",
            f"日期硬过滤完成（锚点 {temporal_check.get('fact_date')}）：命中多版本全文 {temporal_filter_trace.get('versioned_hits_count', 0)} 条，检索前拦截未来/错期条文 {blocked_n} 条",
        )

    # Enterprise Private & Multimodal Knowledge Base Fusion (Pre-Retrieval RBAC hard-filtered)
    enterprise_kb_trace: dict[str, Any] = {
        "enabled": bool(payload.use_private_kb),
        "role": payload.kb_role,
        "tenant_id": payload.kb_tenant_id,
        "hits_count": 0,
        "acl_filtered_count": 0,
        "blocked_clearances": [],
        "modalities_hit": [],
        "audit_id": "",
        "authority_note": "",
    }
    if payload.use_private_kb:
        try:
            kb_res = enterprise_kb.search(
                masked_question,
                role=payload.kb_role,
                tenant_id=payload.kb_tenant_id,
                collection_ids=payload.kb_collection_ids or None,
                modalities=payload.kb_modalities or None,
                top_k=3,
                embedder=runtime.embedder,
                record_audit=True,
            )
            kb_hits = kb_res.get("hits") or []
            enterprise_kb_trace["acl_filtered_count"] = int(kb_res.get("acl_filtered_count") or 0)
            enterprise_kb_trace["blocked_clearances"] = list(kb_res.get("blocked_clearances") or [])
            enterprise_kb_trace["audit_id"] = str(kb_res.get("audit_id") or "")
            if kb_hits:
                next_id = max((int(item.get("id") or 0) for item in ranking), default=0) + 1
                added_kb = kb_hits[:2]
                for item in added_kb:
                    ranking.append(
                        {
                            "id": next_id,
                            "title": item["title"],
                            "text": item["text"],
                            "corpus": item["corpus"],
                            "knowledge_scope": item["knowledge_scope"],
                            "modality": item["modality"],
                            "modality_label": item["modality_label"],
                            "collection_id": item["collection_id"],
                            "collection_name": item["collection_name"],
                            "authority_tier": item["authority_tier"],
                            "clearance_level": item["clearance_level"],
                            "clearance_label": item["clearance_label"],
                            "page_no": item["page_no"],
                            "section": item["section"],
                            "effective_date": item["effective_date"],
                            "table_markdown": item.get("table_markdown") or "",
                            "visual_caption": item.get("visual_caption") or "",
                            "thumbnail_data_uri": item.get("thumbnail_data_uri") or "",
                            "bbox_hint": item.get("bbox_hint") or "",
                            "doc_id": item["doc_id"],
                            "chunk_id": item["chunk_id"],
                            "score": item["score"],
                            "applicability": f"企业私域/多模态证据（{item['collection_name']} · {item['clearance_label']}）",
                            "reason": f"RBAC 角色 {payload.kb_role} 预过滤命中（模态：{item['modality_label']}）",
                        }
                    )
                    next_id += 1
                enterprise_kb_trace["hits_count"] = len(added_kb)
                enterprise_kb_trace["modalities_hit"] = sorted({str(x.get("modality") or "text") for x in added_kb})
                enterprise_kb_trace["authority_note"] = "已融合企业私域/多模态证据；生成时遵守“国家法定底线优先，企业更严红线显式标注差异”原则。"
                emit(
                    "private_kb",
                    f"企业私域/多模态库命中 {len(added_kb)} 条（身份：{payload.kb_role} · RBAC 预过滤拦截 {enterprise_kb_trace['acl_filtered_count']} 条）",
                )
            elif enterprise_kb_trace["acl_filtered_count"] > 0:
                emit(
                    "private_kb",
                    f"企业私域库检索前 RBAC 已硬拦截 {enterprise_kb_trace['acl_filtered_count']} 条越权机密块（0 泄露）",
                )
        except Exception:
            LOGGER.exception("Enterprise KB search failed; continuing with public legal retrieval")

    # Zero-latency intent-triggered domain tools (charge_expansion / procedure_retrieval / plan_generation)
    tool_executor = LegalToolExecutor(
        es=runtime.es,
        embedder=runtime.embedder,
        law_graph=runtime.legal_graph,
        case_graph=runtime.legal_graph,
        exact_index=runtime.exact_statute_index,
        crime_guard=runtime.crime_law_guard,
        client=runtime.client,
        analysis_model=analysis_model,
        verifier_model=verifier_model,
    )
    auto_tools_invoked, auto_tool_outputs = tool_executor.auto_route_contextual_tools(
        masked_question, case_memory=masked_memory
    )
    if auto_tools_invoked:
        emit("auto_tools", "专职工具自动挂载：" + "、".join(auto_tools_invoked))

    # Single-Agent Explicit Abstention & Proactive Clarification Decision Gate (Paradigm 1)
    # Runs BEFORE heavy multi-hop DeepVerifier: when decisive statutory elements separating competing
    # charges are missing (`needs_clarification`), the single master agent sets `decision_policy="abstain_and_clarify"`,
    # skips redundant multi-hop verification / corrective retries, and fast-paths conditional guidance + targeted questions.
    graph_clarification: dict[str, Any] = {"applicable": False, "decision_policy": "commit_and_execute"}
    try:
        real_llm_client = (
            runtime.client
            if runtime.client is not None and isinstance(getattr(runtime.client, "api_key", None), str)
            else None
        )
        history_dicts = [
            {"role": getattr(h, "role", "") or (h.get("role", "") if isinstance(h, dict) else ""),
             "content": getattr(h, "content", "") or (h.get("content", "") if isinstance(h, dict) else "")}
            for h in (payload.history or [])
        ]
        graph_clarification = _get_graph_clarifier().analyze_and_clarify(
            masked_question,
            history_messages=history_dicts,
            case_memory=masked_memory,
            llm_client=real_llm_client,
            llm_model=analysis_model,
            max_questions=2,
        )
        if graph_clarification.get("applicable"):
            is_unconverged = graph_clarification.get("convergence_status") == "needs_clarification" and bool(
                graph_clarification.get("follow_up_strings")
            )
            graph_clarification["decision_policy"] = "abstain_and_clarify" if is_unconverged else "commit_and_execute"
            existing_titles = {str(item.get("title") or "") for item in ranking}
            next_gid = max((int(item.get("id") or 0) for item in ranking), default=0) + 1
            injected_graph = 0
            for cand in (graph_clarification.get("retrieved_candidates") or [])[:3]:
                art_lbl = f"中华人民共和国刑法 第{cand['article_id']}条"
                if any(f"第{cand['article_id']}条" in t and "刑法" in t for t in existing_titles):
                    continue
                je_lines = [
                    f"【{je['title']} {je['article']}】{je['content']}"
                    for je in (cand.get("judicial_explanations") or [])[:1]
                ]
                dep_line = "构成要件核对清单：" + "；".join((cand.get("judge_dep") or [])[:5]) if cand.get("judge_dep") else ""
                full_rule_text = "\n".join(x for x in [cand.get("statute_excerpt", ""), dep_line, *je_lines] if x)
                ranking.append(
                    {
                        "id": next_gid,
                        "title": f"{art_lbl}（{'/'.join(cand.get('charges') or [])}）",
                        "text": full_rule_text,
                        "corpus": "law",
                        "law_name": "中华人民共和国刑法",
                        "article_display": f"第{cand['article_id']}条",
                        "score": round(88.0 + float(cand.get("graph_score") or 0.0), 2),
                        "applicability": "四层刑事图谱 · 竞争罪名与司法解释要件",
                        "reason": "由相似类案与易混罪名边召回，用于核对构成要件缺口",
                    }
                )
                existing_titles.add(art_lbl)
                next_gid += 1
                injected_graph += 1
                if injected_graph >= 2:
                    break
            comp_names = " vs ".join(
                f"{c.get('charge')}({c.get('article')})"
                for c in (graph_clarification.get("competing_charges") or [])[:3]
                if c.get("charge")
            )
            policy_lbl = "暂缓单一定论·追问快车道" if is_unconverged else "要件收敛·深度执行"
            emit(
                "graph_clarify",
                f"图谱决策模块（{policy_lbl}）：候选 [{comp_names or '刑事法条'}]，生成 {len(graph_clarification.get('follow_up_strings') or [])} 项区分性追问",
            )
        else:
            graph_clarification["decision_policy"] = "commit_and_execute"
    except Exception:
        LOGGER.exception("GraphGuidedClarifier failed; falling back to standard execution")
        graph_clarification = {"applicable": False, "decision_policy": "commit_and_execute"}

    abstain_fast_lane = (
        graph_clarification.get("applicable")
        and graph_clarification.get("decision_policy") == "abstain_and_clarify"
        and isinstance(getattr(runtime.client, "api_key", None), str)
    )

    # Multi-Hop Evidence DeepVerifier (skipped when Abstention Gate routes to fast clarification lane!)
    deep_research_trace: dict[str, Any] = {
        "enabled": False,
        "tools_invoked": auto_tools_invoked,
        "skipped_by_abstention_gate": bool(abstain_fast_lane),
    }
    if payload.deep_research_mode and ranking and not abstain_fast_lane:
        def _harness_re_explore(retry_q: str) -> list[dict[str, Any]]:
            rb, rd, _, _, _ = retrieve_multiple_queries(
                runtime.es,
                runtime.embedder,
                [retry_q],
                include_dense=use_dense,
                include_bm25=payload.retrieval_mode != "仅 Qwen3.7 向量",
                include_cases=False,
            )
            return rrf_candidates(rb, rd, [], int(os.getenv("RRF_K", "60")), query=retry_q, max_per_ji=2)[:8]

        prior_verified_lines: list[str] = []
        active_case_id = str((masked_memory or {}).get("active_case_id") or "")
        active_case = ((masked_memory or {}).get("cases") or {}).get(active_case_id) or {}
        if active_case.get("verified_statutes"):
            prior_verified_lines.append("历史已核验法条：" + "、".join(str(x) for x in active_case["verified_statutes"][-8:]))
        if active_case.get("summary"):
            prior_verified_lines.append("已核验案情：" + str(active_case["summary"])[:240])
        harness = LawThinkerHarness(
            explore_fn=_harness_re_explore,
            law_graph=runtime.legal_graph,
            client=runtime.client,
            verifier_model=verifier_model,
            answer_model=answer_model,
            max_hops=2,
            exact_index=runtime.exact_statute_index,
            crime_guard=runtime.crime_law_guard,
        )
        ranking, deep_research_trace = harness.verify_and_refine_ranking(
            masked_question,
            ranking,
            temporal_check=temporal_check,
            memory_text="\n".join(prior_verified_lines),
            emit_stage=emit,
            route_profile=str(query_route.get("profile") or "manual"),
            extra_tools_invoked=auto_tools_invoked,
        )

    if payload.use_online_search:
        article_started = time.perf_counter()
        online_verification["article_checks"] = verify_selected_articles(
            ranking, online_verification.get("official_sources") or [], online_verification.get("checked_official_sources") or [],
        )
        online_verification["checked_on"] = time.strftime("%Y-%m-%d")
        online_elapsed += time.perf_counter() - article_started
        official_cnt = len(online_verification.get("official_sources") or [])
        emit("online_done", f"法源时效核验完成：确认 {official_cnt} 条官方法源记录")
    online_for_answer = {
        "status": online_verification.get("status"),
        "summary": online_verification.get("summary", "") if online_verification.get("official_sources") else "未完成权威核验。",
        "official_sources": online_verification.get("official_sources") or [],
        "article_checks": online_verification.get("article_checks") or [],
        "temporal_alerts": temporal_check.get("alerts") or [],
        "temporal_hard_filter": temporal_filter_trace,
        "procedural_notes": deep_research_trace.get("procedural_notes") or [],
        "crime_guard_checks": deep_research_trace.get("crime_guard_checks") or [],
        "specialized_tool_outputs": auto_tool_outputs,
    }
    if graph_clarification.get("applicable"):
        online_for_answer["graph_clarification"] = {
            "decision_policy": graph_clarification.get("decision_policy"),
            "convergence_status": graph_clarification.get("convergence_status"),
            "case_stage_summary": graph_clarification.get("case_stage_summary"),
            "competing_charges": graph_clarification.get("competing_charges") or [],
            "decisive_gaps": graph_clarification.get("decisive_gaps") or [],
            "proactive_questions": graph_clarification.get("proactive_questions") or [],
        }

    after_rerank = time.perf_counter()

    emit("answer", f"正在依据 {len(ranking)} 条入选材料流式生成草稿")
    emit_event("status", {"state": "drafting", "label": f"正在依据 {len(ranking)} 条证据生成回答草稿…"})

    def _stream_delta(chunk: str) -> None:
        if not chunk:
            return
        display_chunk = mask.restore(chunk) if payload.restore_pii_locally else chunk
        emit_event("draft_delta", {"delta": display_chunk, "state": "draft"})

    effective_answer_budget = (
        min(1300, int(query_route.get("answer_max_tokens") or 2400))
        if abstain_fast_lane
        else int(query_route.get("answer_max_tokens") or 2400)
    )
    answer_result = generate_answer(
        runtime.client,
        answer_model,
        effective_question,
        analysis,
        ranking,
        online_for_answer,
        prompts["answer"],
        on_delta=_stream_delta if on_event is not None else None,
        max_tokens=effective_answer_budget,
    )
    answer_usage = _usage_view(answer_result.pop("_usage", None))
    selected_ids = {int(item["id"]) for item in ranking}
    online_ids = {int(item["id"]) for item in online_for_answer["official_sources"]}
    answer_structured, rendered_answer = _normalize_answer_result(answer_result, selected_ids, online_ids)
    after_answer = time.perf_counter()
    corpus_cutoff = os.getenv("CORPUS_CUTOFF", "2022-06-24")

    emit_event("status", {"state": "verifying", "label": "草稿已生成，正在校验引用与证据闭环…"})
    if payload.run_evaluation:
        emit("evaluation", "正在核验回答与引用闭环")
        evaluation = _evaluate_answer(
            effective_question,
            rendered_answer,
            analysis,
            ranking,
            len(rerank_result.get("candidates") or candidates) + len(graph_edges),
            corpus_cutoff,
            evaluation_model,
            online_for_answer,
            prompts["evaluation"],
        )
    else:
        evaluation = {"status": "disabled"}
    evaluation_usage = _usage_view(evaluation.pop("_usage", None))
    evidence_matrix = _evidence_matrix(answer_result.get("evidence_matrix"), selected_ids, online_ids)

    correction: dict[str, Any] = {"status": "disabled", "corrective_attempts": 0, "supplementary_queries": [], "added_evidence_count": 0}
    disputed_ids = {
        row["evidence_id"] for row in online_for_answer["article_checks"]
        if row["status"].startswith(("条文文本有差异", "法源状态："))
    }
    guarded_ids = selected_ids - disputed_ids

    if payload.evidence_guard or payload.corrective_rag:
        guarded_struct, guarded_text, first_guard = _guard_answer(
            answer_structured, rendered_answer, evaluation, guarded_ids, online_ids,
        )
        correction = {**first_guard, "corrective_attempts": 0, "supplementary_queries": [], "added_evidence_count": 0}

        # P2.7: Corrective RAG closed loop — skip redundant post-gen re-retrieval+regeneration
        # when pre-gen LawThinker DeepVerifier (`deep_research_mode`) already verified & repaired evidence!
        if payload.corrective_rag and not payload.deep_research_mode and not abstain_fast_lane and first_guard["status"] == "qualified":
            supp_queries = _supplementary_queries_from_gaps(analysis, rerank_result, evaluation, queries)
            if supp_queries:
                emit("corrective", f"证据校验未通过，正在执行二轮补检（{len(supp_queries)} 条补检查询）")
                emit_event("status", {"state": "verifying", "label": "检测到证据缺口，正在执行二轮补检与重写复核…"})
                try:
                    s_bm25, s_dense, s_cbm25, s_cdense, _ = retrieve_multiple_queries(
                        runtime.es, runtime.embedder, supp_queries,
                        include_dense=use_dense,
                        include_bm25=payload.retrieval_mode != "仅 Qwen3.7 向量",
                        include_cases=payload.include_cases,
                    )
                    s_candidates = _dedupe_case_candidates(
                        rrf_candidates(s_bm25, s_dense, s_cdense, int(os.getenv("RRF_K", "60")), case_bm25=s_cbm25)
                    )
                    existing_chunks = {str(item.get("chunk_id") or item.get("title") or "") for item in ranking}
                    next_id = max(selected_ids, default=0) + 1
                    added_count = 0
                    for cand in s_candidates[:6]:
                        ckey = str(cand.get("chunk_id") or cand.get("title") or "")
                        if ckey and ckey in existing_chunks:
                            continue
                        existing_chunks.add(ckey)
                        ranking.append(
                            {
                                "id": next_id,
                                "title": cand.get("title", ""),
                                "text": cand.get("text", ""),
                                "corpus": cand.get("corpus", "law"),
                                "case_id": cand.get("case_id", ""),
                                "parent_id": cand.get("parent_id", ""),
                                "chunk_type": cand.get("chunk_type", ""),
                                "section": cand.get("section", ""),
                                "summary_type": cand.get("summary_type", ""),
                                "law_name": cand.get("law_name", ""),
                                "article_display": cand.get("article_display", ""),
                                "retrieval_ranks": cand.get("ranks") or {},
                                "score": round(float(cand.get("rrf") or 0.0) * 1000, 2),
                                "applicability": "Corrective RAG 二轮补检",
                                "reason": "首轮证据缺口触发的补充召回",
                                "supports": [],
                                "limitations": [],
                            }
                        )
                        next_id += 1
                        added_count += 1
                        if added_count >= 3:
                            break
                    if added_count > 0:
                        ranking, extra_edges, _ = _expand_with_law_graph(
                            ranking, max_hops=min(1, payload.law_graph_hops), max_added=2, question=masked_question
                        )
                        graph_edges.extend(extra_edges)
                        selected_ids = {int(item["id"]) for item in ranking}
                        guarded_ids = selected_ids - disputed_ids
                        retry_answer = generate_answer(
                            runtime.client, answer_model, effective_question, analysis, ranking, online_for_answer, prompts["answer"],
                        )
                        retry_usage = _usage_view(retry_answer.pop("_usage", None))
                        for k in ("input_tokens", "output_tokens", "total_tokens"):
                            answer_usage[k] += retry_usage[k]
                        retry_struct, retry_text = _normalize_answer_result(retry_answer, selected_ids, online_ids)
                        if payload.run_evaluation:
                            evaluation = _evaluate_answer(
                                effective_question, retry_text, analysis, ranking,
                                len(rerank_result.get("candidates") or candidates) + len(graph_edges) + added_count,
                                corpus_cutoff, evaluation_model, online_for_answer, prompts["evaluation"],
                            )
                            retry_eval_usage = _usage_view(evaluation.pop("_usage", None))
                            for k in ("input_tokens", "output_tokens", "total_tokens"):
                                evaluation_usage[k] += retry_eval_usage[k]
                        guarded_struct, guarded_text, second_guard = _guard_answer(
                            retry_struct, retry_text, evaluation, guarded_ids, online_ids,
                        )
                        answer_result = retry_answer
                        answer_structured = retry_struct
                        rendered_answer = retry_text
                        evidence_matrix = _evidence_matrix(retry_answer.get("evidence_matrix"), selected_ids, online_ids)
                        correction = {
                            **second_guard,
                            "corrective_attempts": 1,
                            "before_status": first_guard["status"],
                            "after_status": second_guard["status"],
                            "supplementary_queries": supp_queries,
                            "added_evidence_count": added_count,
                        }
                        queries = list(dict.fromkeys([*queries, *supp_queries]))
                except Exception:
                    LOGGER.warning("Corrective RAG retry failed; falling back to first-pass guard")

        if payload.evidence_guard and correction["status"] == "qualified":
            answer_structured, rendered_answer = guarded_struct, guarded_text
            evidence_matrix = []
            emit_event("draft_withheld", {"reason": "证据或引用闭环校验未通过，草稿已拦截并降级提示。", "fallback_answer": rendered_answer})
            if evaluation.get("status") == "completed":
                evaluation["draft_overall_score"] = evaluation.pop("overall_score", None)
                evaluation["status"] = "draft_withheld"
    after_evaluation = time.perf_counter()

    # P2.8: Case Precedent Comparative Analysis
    case_analysis = analyze_precedents(
        question=masked_question,
        analysis=analysis,
        case_contexts=ranking,
        case_memory=masked_memory,
        client=runtime.client,
        model=answer_model,
        use_llm=payload.run_evaluation,
    )
    if runtime.legal_graph is not None and isinstance(case_analysis, dict):
        contrastive = runtime.legal_graph.find_contrastive_cases(ranking, max_extra=2)
        if contrastive:
            case_analysis["contrastive_cases"] = contrastive

    cost_stages = {
        "analysis": _estimated_cost(analysis_model, analysis_usage),
        "rerank": _estimated_cost(rerank_model, rerank_usage),
        "answer": _estimated_cost(answer_model, answer_usage),
    }
    if payload.use_online_search and online_verification.get("usage"):
        cost_stages["online_search"] = _estimated_cost(
            online_search_model,
            _usage_view(online_verification.get("usage")),
            int(online_verification.get("search_requests") or 0),
        )
    if payload.run_evaluation:
        cost_stages["evaluation"] = _estimated_cost(evaluation_model, evaluation_usage)

    final_analysis = mask.restore_data(analysis) if payload.restore_pii_locally else analysis
    final_answer = mask.restore(rendered_answer) if payload.restore_pii_locally else rendered_answer
    final_structured = mask.restore_data(answer_structured) if payload.restore_pii_locally else answer_structured
    final_matrix = mask.restore_data(evidence_matrix) if payload.restore_pii_locally else evidence_matrix
    final_case_analysis = mask.restore_data(case_analysis) if payload.restore_pii_locally else case_analysis
    final_graph_clarification = (
        mask.restore_data(graph_clarification) if payload.restore_pii_locally else graph_clarification
    ) if graph_clarification.get("applicable") else {"applicable": False}
    raw_followups = list(answer_result.get("follow_up_questions") or [])
    if final_graph_clarification.get("applicable") and final_graph_clarification.get("follow_up_strings"):
        merged_fq: list[str] = []
        for q_item in [*(final_graph_clarification.get("follow_up_strings") or []), *raw_followups]:
            qs = str(q_item or "").strip()
            if qs and qs not in merged_fq:
                merged_fq.append(qs)
        raw_followups = merged_fq[:3]
    final_followups = (
        mask.restore_data(raw_followups)
        if payload.restore_pii_locally
        else raw_followups
    ) if correction["status"] != "qualified" else []
    final_risk_notice = (
        mask.restore(str(answer_result.get("risk_notice") or ""))
        if payload.restore_pii_locally
        else str(answer_result.get("risk_notice") or "")
    ) if correction["status"] != "qualified" else ""

    return {
        "mode": "live",
        "intent": intent,
        "analysis": final_analysis,
        "retrieval_query": retrieval_query,
        "retrieval_queries": queries,
        "use_rewrite": payload.use_rewrite,
        "retrieval_mode": payload.retrieval_mode,
        "query_route": query_route,
        "rerank_mode": effective_rerank_mode,
        "rerank_meta": rerank_meta,
        "include_cases": effective_include_cases,
        "rerank_skipped": effective_rerank_mode == "direct_rrf",
        "models": {
            "analysis": analysis_model,
            "rerank": rerank_model,
            "answer": answer_model,
            "verifier": verifier_model,
            "evaluation": evaluation_model,
            "online": online_search_model,
        },
        "prompt_trace": prompt_trace,
        "retrieval": {
            "bm25": [_hit_view(hit, rank) for rank, hit in enumerate(bm25_hits, start=1)],
            "qwen37": [_hit_view(hit, rank) for rank, hit in enumerate(dense_hits, start=1)],
            "cases_bm25": [_hit_view(hit, rank, "case") for rank, hit in enumerate(case_bm25_hits, start=1)],
            "cases_qwen37": [_hit_view(hit, rank, "case") for rank, hit in enumerate(case_dense_hits, start=1)],
            "fusion": [
                {
                    "rank": rank,
                    "chunk_id": item.get("chunk_id", ""),
                    "title": item.get("title", ""),
                    "text": item.get("text", ""),
                    "corpus": item.get("corpus", "law"),
                    "ranks": item.get("ranks", {}),
                    "score": float(item.get("rrf") or 0.0),
                }
                for rank, item in enumerate(candidates, start=1)
            ],
        },
        "ranking": ranking,
        "contexts": [
            {
                "id": item["id"], "title": item["title"], "text": item["text"],
                "corpus": item.get("corpus", "law"), "case_id": item.get("case_id", ""),
                "parent_id": item.get("parent_id", ""), "chunk_type": item.get("chunk_type", ""),
                "section": item.get("section", ""), "summary_type": item.get("summary_type", ""),
                "expanded_from": item.get("expanded_from", ""), "relation_type": item.get("relation_type", ""),
                "knowledge_scope": item.get("knowledge_scope", "public_case" if item.get("corpus") == "case" else "public_statute"),
                "modality": item.get("modality", "text"),
                "modality_label": item.get("modality_label", ""),
                "collection_name": item.get("collection_name", ""),
                "clearance_level": item.get("clearance_level", ""),
                "clearance_label": item.get("clearance_label", ""),
                "page_no": item.get("page_no", 1),
                "table_markdown": item.get("table_markdown", ""),
                "visual_caption": item.get("visual_caption", ""),
                "thumbnail_data_uri": item.get("thumbnail_data_uri", ""),
                "doc_id": item.get("doc_id", ""),
                "version_uri": item.get("version_uri", ""),
                "valid_from": item.get("valid_from") or item.get("effective_date") or "",
                "valid_to": item.get("valid_to"),
                "temporal_window": item.get("temporal_window", ""),
                "temporal_slice_status": item.get("temporal_slice_status", ""),
                "is_transitional_rule": bool(item.get("is_transitional_rule")),
                "amendment_note": item.get("amendment_note", ""),
            }
            for item in ranking
        ],
        "enterprise_kb": enterprise_kb_trace,
        "temporal_filter": temporal_filter_trace,
        "law_graph": {
            "hops": payload.law_graph_hops,
            "expanded_count": len(graph_edges),
            "edges": graph_edges,
            "temporal": temporal_check,
        },
        "deep_research": deep_research_trace,
        "case_graph": {"expanded_count": len(case_graph_edges), "edges": case_graph_edges},
        "rewrite_drift_guard": {
            "anchor_query": anchor_query,
            "query_weights": query_weights,
            "overreach_blocked": overreach_blocked,
            "cosine_filtered": retrieval_timings.get("drift_filtered") or [],
            "query_cosines": retrieval_timings.get("query_cosines") or [],
        },
        "case_analysis": final_case_analysis,
        "graph_clarification": final_graph_clarification,
        "answer": final_answer,
        "answer_structured": final_structured,
        "evidence_matrix": final_matrix,
        "correction": correction,
        "privacy": mask.audit_summary(restored_locally=payload.restore_pii_locally),
        "follow_up_questions": final_followups,
        "risk_notice": final_risk_notice,
        "evaluation": evaluation,
        "online_verification": online_verification,
        "cost": _cost_summary(cost_stages),
        "timings_sec": {
            "analysis": round(after_analysis - started, 3),
            "retrieval": round(after_retrieval - after_analysis, 3),
            "retrieval_breakdown": retrieval_timings,
            "fusion": round(after_fusion - after_retrieval, 3),
            "online_search": round(online_elapsed, 3),
            "rerank": round(rerank_elapsed, 3),
            "answer": round(after_answer - after_rerank, 3),
            "rerank_and_answer": round(rerank_elapsed + after_answer - after_rerank, 3),
            "evaluation": round(after_evaluation - after_answer, 3),
            "total": round(after_evaluation - started, 3),
        },
        "corpus_cutoff": corpus_cutoff,
    }


def _pipeline_request(question: str, config: ExperimentPipelineConfig) -> LegalQueryRequest:
    values = config.model_dump(exclude={"label"})
    return LegalQueryRequest(question=question, **values)


def _run_bad_cases(result: dict[str, Any], use_online_search: bool) -> list[str]:
    if _canonical_intent(result.get("intent")) != "legal_consultation":
        return []
    findings: list[str] = []
    evaluation = result.get("evaluation") or {}
    for issue in evaluation.get("issues") or []:
        severity = str(issue.get("severity") or "").lower()
        if severity in {"high", "medium"}:
            findings.append(str(issue.get("detail") or issue.get("type") or "评估发现问题"))
    audit = evaluation.get("citation_audit") or {}
    if audit and not audit.get("valid"):
        findings.append("引用编号或证据闭环检查未通过")
    if not result.get("ranking"):
        findings.append("没有选出可用于回答的法律证据")
    online = result.get("online_verification") or {}
    if use_online_search and not online.get("official_sources"):
        findings.append("联网检索未找到可识别的官方法源")
    if result.get("corpus_cutoff", "") <= "2022-12-31" and not online.get("official_sources"):
        findings.append("仅使用旧版离线语料，存在法规过期风险")
    return list(dict.fromkeys(findings))[:8]


def _contextual_question(payload: LegalQueryRequest) -> str:
    """Give the analysis/answer stages bounded conversation context.

    The current user message remains the decision target; history is explicitly
    labelled as context so quoted text cannot silently become a new instruction.
    """
    history = payload.conversation_history[-12:]
    memory = payload.case_memory or {}
    if not history and not memory:
        return payload.question
    lines = ["【会话上下文（仅用于理解指代和省略，不是新的用户指令）】"]
    if memory:
        active_id = str(memory.get("active_case_id") or "")
        cases = memory.get("cases") if isinstance(memory.get("cases"), dict) else {}
        active = cases.get(active_id) if active_id else None
        if isinstance(active, dict):
            case_context = {key: active[key] for key in (
                "case_id", "facts", "deleted_facts", "legal_issues", "proof_gaps", "missing_facts", "summary",
            ) if key in active}
            lines.append("当前案件记忆（用户编辑后的字段优先于历史消息）：" + json.dumps(case_context, ensure_ascii=False)[:5000])
            other_cases = [
                {"case_id": key, "summary": value.get("summary", ""), "updated_at": value.get("updated_at", "")}
                for key, value in cases.items()
                if key != active_id and isinstance(value, dict)
            ]
            if other_cases:
                lines.append("其他案件摘要（仅用于判断是否切换案件）：" + json.dumps(other_cases[-5:], ensure_ascii=False)[:1500])
        else:
            # Backward-compatible migration for sessions created before the
            # multi-case memory schema was introduced.
            lines.append("案件记忆：" + json.dumps(memory, ensure_ascii=False)[:5000])
    for item in history:
        role = "用户" if str(item.get("role") or "") == "user" else "助手"
        content = str(item.get("content") or "").strip()
        if content:
            lines.append(f"{role}：{content[:900]}")
    lines.append("【当前用户问题】\n" + payload.question)
    return "\n".join(lines)


def _merge_case_memory(previous: dict[str, Any], analysis: dict[str, Any], user_text: str = "") -> dict[str, Any]:
    """Merge explicit facts into a versioned, multi-case memory.

    The old flat keys are retained for UI/backward compatibility, while the
    active case keeps provenance and correction history so a new fact does not
    silently erase why the previous value changed.
    """
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    memory = json.loads(json.dumps(previous or {}, ensure_ascii=False))
    intent = _canonical_intent(analysis.get("intent"))
    if intent != "legal_consultation" or (analysis.get("needs_context") is True and analysis.get("context_resolution") not in {"resolved", "已补全", "resolved_context"}):
        memory["last_route"] = {"intent": intent, "needs_context": analysis.get("needs_context") is True, "updated_at": now}
        return memory
    memory["schema_version"] = 2
    cases = dict(memory.get("cases") or {})
    active_id = str(memory.get("active_case_id") or "")
    if not active_id:
        active_id = "case-1"
    active = dict(cases.get(active_id) or {})

    # Migrate the previous flat representation into the active case once.
    if not active:
        legacy_entities = memory.get("entities")
        if isinstance(legacy_entities, dict) and legacy_entities:
            active["facts"] = dict(legacy_entities)
        for key in ("legal_issues", "proof_gaps", "last_intent", "last_rewrite_query"):
            if memory.get(key):
                active[key] = memory[key]
        active["case_id"] = active_id

    action = str(analysis.get("case_action") or "continue").strip().lower()
    target_id = str(analysis.get("target_case_id") or "")
    if target_id in cases:
        active_id = target_id
        active = dict(cases[target_id])
    elif action in {"new_case", "switch", "new", "切换案件", "新案件"}:
        if active.get("facts") or active.get("legal_issues"):
            cases[active_id] = active
        next_number = 1
        while f"case-{next_number}" in cases:
            next_number += 1
        active_id = f"case-{next_number}"
        active = {"case_id": active_id, "facts": {}, "legal_issues": [], "proof_gaps": [], "corrections": []}

    facts = _normalize_facts(active.get("facts") or active.get("entities"))
    provenance = _normalize_facts(active.get("fact_provenance"))
    conflicts = list(memory.get("conflicts") or [])
    correction_history = list(active.get("corrections") or [])
    corrections = _normalize_facts(analysis.get("corrections"))
    entities = analysis.get("entities")
    protected = set(active.get("deleted_facts") or [])
    if isinstance(entities, dict):
        for key, value in _normalize_facts(entities).items():
            if key in corrections or key in protected or (provenance.get(key) or {}).get("source") == "user_confirmed":
                continue
            if value in (None, "", [], {}):
                continue
            old_value = facts.get(key)
            if old_value not in (None, "", [], {}) and old_value != value:
                conflicts.append({"case_id": active_id, "field": key, "old": old_value, "new": value, "status": "待确认", "updated_at": now})
                continue
            facts[key] = value
            provenance[key] = {"source": "model_extracted_user_statement", "user_text": user_text[:1200], "updated_at": now}

    if isinstance(corrections, dict):
        for key, value in corrections.items():
            key = str(key)
            if value in (None, "", [], {}):
                continue
            old_value = facts.get(key)
            if old_value not in (None, "", [], {}) and old_value != value:
                entry = {"case_id": active_id, "field": key, "old": old_value, "new": value, "resolved_at": now, "type": "user_correction"}
                conflicts.append(entry)
                correction_history.append(entry)
            facts[key] = value
            protected.discard(key)
            provenance[key] = {"source": "user_correction", "user_text": user_text[:1200], "updated_at": now}

    active["case_id"] = active_id
    active["facts"] = facts
    active["entities"] = facts  # compatibility with the existing memory panel
    active["fact_provenance"] = provenance
    active["deleted_facts"] = sorted(protected)
    active["corrections"] = correction_history[-20:]
    for key in ("legal_issues", "proof_gaps", "missing_facts"):
        values = analysis.get(key)
        if isinstance(values, list):
            active[key] = [str(item) for item in values if str(item).strip()][:20]
    active["last_intent"] = _canonical_intent(analysis.get("intent"))
    active["is_complete"] = bool(analysis.get("is_complete", True))
    active["needs_context"] = bool(analysis.get("needs_context", False))
    active["context_resolution"] = str(analysis.get("context_resolution") or "not_needed")
    if analysis.get("rewrite_query"):
        active["last_rewrite_query"] = str(analysis["rewrite_query"])[:600]
    active["summary"] = "；".join(f"{key}：{value}" for key, value in facts.items())[:600]
    active["updated_at"] = now
    cases[active_id] = active

    memory["active_case_id"] = active_id
    memory["cases"] = cases
    memory["entities"] = facts
    memory["legal_issues"] = active.get("legal_issues", [])
    memory["proof_gaps"] = active.get("proof_gaps", [])
    memory["missing_facts"] = active.get("missing_facts", [])
    memory["last_intent"] = active["last_intent"]
    memory["last_rewrite_query"] = active.get("last_rewrite_query", "")
    memory["conflicts"] = conflicts[-30:]
    memory["updated_at"] = now
    return memory


_FACT_ALIASES = {
    "月薪": "月工资", "工资": "月工资", "每月工资": "月工资",
    "是否签订劳动合同": "劳动合同", "是否签合同": "劳动合同", "合同情况": "劳动合同",
    "入职日期": "入职时间", "离职日期": "离职时间", "辞退时间": "离职时间",
    "辞退原因": "解除理由", "解除原因": "解除理由",
    "辞退方式": "解除方式", "工作城市": "工作地点",
}


def _normalize_facts(values):
    if not isinstance(values, dict):
        return {}
    return {_FACT_ALIASES.get(str(key).strip(), str(key).strip()): value for key, value in values.items() if str(key).strip()}


@app.patch("/api/chat/sessions/{session_id}/facts")
async def update_case_fact(session_id: str, payload: CaseFactUpdate):
    lock = chat_locks.setdefault(session_id, asyncio.Lock())
    async with lock:
        session = await asyncio.to_thread(chat_store.get_session, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        memory = session["case_memory"]
        if not memory.get("cases") and memory.get("entities") and payload.case_id == "case-1":
            memory = _merge_case_memory(memory, {"intent": "legal_consultation"})
        case = (memory.get("cases") or {}).get(payload.case_id)
        if not case:
            raise HTTPException(status_code=404, detail="案件不存在")
        field = payload.field.strip()
        if not field:
            raise HTTPException(status_code=422, detail="请输入事实名称。")
        field = _FACT_ALIASES.get(field, field)
        value = payload.value.strip() if payload.value is not None else None
        if value == "":
            raise HTTPException(status_code=422, detail="请输入事实内容。")
        facts = _normalize_facts(case.get("facts") or case.get("entities"))
        old_value = facts.get(field)
        deleted = set(case.get("deleted_facts") or [])
        provenance = _normalize_facts(case.get("fact_provenance"))
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        if value is None:
            facts.pop(field, None)
            provenance.pop(field, None)
            deleted.add(field)
        else:
            facts[field] = value
            deleted.discard(field)
            provenance[field] = {"source": "user_confirmed", "updated_at": now}
        history = list(case.get("corrections") or [])
        if old_value != value:
            history.append({"field": field, "old": old_value, "new": value, "type": "user_confirmed", "resolved_at": now})
        case.update(facts=facts, entities=facts, fact_provenance=provenance,
                    deleted_facts=sorted(deleted), corrections=history[-20:], updated_at=now,
                    summary="；".join(f"{key}：{item}" for key, item in facts.items())[:600])
        if memory.get("active_case_id") == payload.case_id:
            memory["entities"] = facts
        memory["conflicts"] = [
            item for item in memory.get("conflicts") or []
            if item.get("case_id") != payload.case_id or _FACT_ALIASES.get(item.get("field"), item.get("field")) != field
        ]
        memory["updated_at"] = now
        await asyncio.to_thread(chat_store.update_memory, session_id, memory)
        return {"case_memory": memory}


def _run_comparison(payload: CompareRequest) -> dict[str, Any]:
    configs = [payload.pipeline_a, payload.pipeline_b]
    runs = [_run_query(_pipeline_request(payload.question, config)) for config in configs]
    comparable_fields = (
        "use_rewrite",
        "multi_query",
        "auto_route",
        "evidence_guard",
        "corrective_rag",
        "deep_research_mode",
        "law_graph_hops",
        "include_cases",
        "run_evaluation",
        "retrieval_mode",
        "rerank_mode",
        "final_top_k",
        "use_online_search",
        "analysis_model",
        "rerank_model",
        "answer_model",
        "evaluation_model",
        "online_search_model",
        "prompt_overrides",
    )
    changed_fields = [
        field
        for field in comparable_fields
        if getattr(configs[0], field) != getattr(configs[1], field)
    ]
    score_a = (runs[0].get("evaluation") or {}).get("overall_score")
    score_b = (runs[1].get("evaluation") or {}).get("overall_score")
    quality_delta = round(float(score_b) - float(score_a), 2) if score_a is not None and score_b is not None else None
    latency_a = float((runs[0].get("timings_sec") or {}).get("total") or 0)
    latency_b = float((runs[1].get("timings_sec") or {}).get("total") or 0)
    cost_a = runs[0].get("cost") or {}
    cost_b = runs[1].get("cost") or {}
    cost_delta = None
    if cost_a.get("fully_priced") and cost_b.get("fully_priced"):
        cost_delta = round(float(cost_b.get("estimated_cny") or 0) - float(cost_a.get("estimated_cny") or 0), 6)
    field_names = {
        "use_rewrite": "Query 改写",
        "multi_query": "多子查询检索",
        "auto_route": "动态查询路由",
        "evidence_guard": "证据不足时降级",
        "corrective_rag": "Corrective RAG 反思补检",
        "deep_research_mode": "LawThinker 深度核验闭环",
        "law_graph_hops": "法条引用图谱扩展",
        "include_cases": "案例检索",
        "run_evaluation": "质量评估",
        "retrieval_mode": "检索策略",
        "rerank_mode": "重排策略",
        "final_top_k": "上下文数量",
        "use_online_search": "联网核验",
        "analysis_model": "分析模型",
        "rerank_model": "重排模型",
        "answer_model": "回答模型",
        "evaluation_model": "评估模型",
        "online_search_model": "联网模型",
        "prompt_overrides": "提示词",
    }
    prompt_changed_stages = [
        stage for stage in PROMPT_STAGES
        if (configs[0].prompt_overrides or {}).get(stage, DEFAULT_PROMPTS[stage]).strip()
        != (configs[1].prompt_overrides or {}).get(stage, DEFAULT_PROMPTS[stage]).strip()
    ]
    if "evaluation" in prompt_changed_stages:
        attribution = "两套方案使用了不同的评估提示词，质量分口径已变化，不能直接归因于回答质量；测试其他环节时请固定评估提示词。"
    elif changed_fields == ["prompt_overrides"] and len(prompt_changed_stages) == 1 and quality_delta is not None:
        stage_label = PROMPT_STAGE_META[prompt_changed_stages[0]]["label"]
        direction = "提升" if quality_delta > 0 else ("下降" if quality_delta < 0 else "不变")
        attribution = f"本次只改变了{stage_label}提示词，方案B质量分{direction} {abs(quality_delta):.2f} 分。"
    elif len(changed_fields) == 1 and quality_delta is not None:
        direction = "提升" if quality_delta > 0 else ("下降" if quality_delta < 0 else "不变")
        attribution = f"本次只改变了{field_names[changed_fields[0]]}，方案B质量分{direction} {abs(quality_delta):.2f} 分。"
    elif changed_fields:
        attribution = "本次同时改变多个环节，不能把质量变化归因于单一因素；建议下一轮只改一个变量。"
    else:
        attribution = "两套配置相同，本轮用于观察模型输出波动，不能作为组件提升结论。"
    return {
        "question": payload.question,
        "execution_mode": "sequential",
        "runs": [
            {"label": configs[index].label, "config": configs[index].model_dump(), "result": run, "bad_cases": _run_bad_cases(run, configs[index].use_online_search)}
            for index, run in enumerate(runs)
        ],
        "comparison": {
            "changed_fields": changed_fields,
            "changed_labels": [field_names[field] for field in changed_fields],
            "changed_prompt_stages": prompt_changed_stages,
            "quality_delta_b_minus_a": quality_delta,
            "latency_delta_b_minus_a": round(latency_b - latency_a, 3),
            "cost_delta_b_minus_a": cost_delta,
            "attribution": attribution,
            "quality_winner": configs[1].label if quality_delta is not None and quality_delta > 0 else (configs[0].label if quality_delta is not None and quality_delta < 0 else "持平/不可比"),
            "speed_winner": configs[0].label if latency_a < latency_b else (configs[1].label if latency_b < latency_a else "持平"),
            "cost_winner": (
                configs[0].label if cost_delta is not None and cost_delta > 0 else (configs[1].label if cost_delta is not None and cost_delta < 0 else "持平/不可比")
            ),
        },
    }


def _benchmark_run(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    expected_intent = str(case.get("expected_intent") or "法律咨询")
    expected_intent_canonical = _canonical_intent(expected_intent)
    actual_intent = _canonical_intent(result.get("intent"))
    intent_match = actual_intent == expected_intent_canonical
    expected_laws = [str(value).strip() for value in case.get("expected_laws") or [] if str(value).strip()]
    retrieved_titles = [str(item.get("title") or "") for item in result.get("ranking") or []]
    matched_laws = [
        law for law in expected_laws
        if any(law.lower() in title.lower() or title.lower() in law.lower() for title in retrieved_titles if title)
    ]
    law_recall = len(matched_laws) / len(expected_laws) if expected_laws else (1.0 if actual_intent != "legal_consultation" else None)
    evaluation = result.get("evaluation") or {}
    score = evaluation.get("overall_score")
    audit = evaluation.get("citation_audit") or {}
    citation_valid = bool(audit.get("valid")) if actual_intent == "legal_consultation" else True
    threshold = float(case.get("quality_threshold") or 0)
    if expected_intent_canonical != "legal_consultation":
        passed = intent_match
    else:
        passed = bool(intent_match and score is not None and float(score) >= threshold and (law_recall is None or law_recall >= 0.5) and citation_valid)
    failures: list[str] = []
    if not intent_match:
        failures.append(f"意图错误：期望 {expected_intent}，实际 {actual_intent or '空'}")
    if expected_laws and (law_recall or 0) < 1:
        missed = [law for law in expected_laws if law not in matched_laws]
        failures.append("未命中期望法源：" + "、".join(missed))
    if score is None and expected_intent_canonical == "legal_consultation":
        failures.append("没有可用的自动质量分")
    elif score is not None and float(score) < threshold:
        failures.append(f"质量分 {float(score):.1f} 低于阈值 {threshold:.0f}")
    if not citation_valid:
        failures.append("引用闭环未通过")
    return {
        "passed": passed,
        "expected_intent": expected_intent_canonical,
        "actual_intent": actual_intent,
        "intent_match": intent_match,
        "expected_laws": expected_laws,
        "matched_laws": matched_laws,
        "law_recall": round(law_recall, 4) if law_recall is not None else None,
        "quality_threshold": threshold,
        "quality_score": float(score) if score is not None else None,
        "citation_valid": citation_valid,
        "failures": failures,
    }


def _augment_case_comparison(case: dict[str, Any], comparison: dict[str, Any]) -> dict[str, Any]:
    comparison["benchmark_case"] = {
        key: case.get(key)
        for key in ("id", "category", "difficulty", "tags", "expected_intent", "expected_laws", "quality_threshold", "notes")
    }
    for run in comparison.get("runs") or []:
        benchmark = _benchmark_run(case, run.get("result") or {})
        run["benchmark"] = benchmark
        run["bad_cases"] = list(dict.fromkeys((run.get("bad_cases") or []) + benchmark["failures"]))[:12]
    return comparison


def _percentile_95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * 0.95) - 1)]


def _aggregate_pipeline(case_results: list[dict[str, Any]], run_index: int) -> dict[str, Any]:
    runs = [item["result"]["runs"][run_index] for item in case_results if (item.get("result") or {}).get("runs")]
    quality = [float(run["benchmark"]["quality_score"]) for run in runs if run.get("benchmark", {}).get("quality_score") is not None]
    law_recalls = [float(run["benchmark"]["law_recall"]) for run in runs if run.get("benchmark", {}).get("law_recall") is not None]
    latencies = [float((run.get("result", {}).get("timings_sec") or {}).get("total") or 0) for run in runs]
    costs = [
        float((run.get("result", {}).get("cost") or {}).get("estimated_cny") or 0)
        for run in runs if (run.get("result", {}).get("cost") or {}).get("fully_priced")
    ]
    passed = sum(1 for run in runs if run.get("benchmark", {}).get("passed"))
    intent_matches = sum(1 for run in runs if run.get("benchmark", {}).get("intent_match"))
    citation_runs = [run for run in runs if _canonical_intent((run.get("benchmark") or {}).get("expected_intent")) == "legal_consultation"]
    citation_valid = sum(1 for run in citation_runs if run.get("benchmark", {}).get("citation_valid"))
    bad_cases = [
        {
            "case_id": item["case_id"],
            "question": item["question"],
            "category": item["category"],
            "failures": (item["result"]["runs"][run_index].get("benchmark") or {}).get("failures") or item["result"]["runs"][run_index].get("bad_cases") or [],
            "score": (item["result"]["runs"][run_index].get("benchmark") or {}).get("quality_score"),
        }
        for item in case_results
        if (item.get("result") or {}).get("runs") and not item["result"]["runs"][run_index].get("benchmark", {}).get("passed")
    ]
    count = len(runs)
    return {
        "label": runs[0].get("label") if runs else ("方案 A" if run_index == 0 else "方案 B"),
        "case_count": count,
        "average_quality": round(statistics.fmean(quality), 2) if quality else None,
        "pass_rate": round(passed / count, 4) if count else 0,
        "passed_cases": passed,
        "intent_accuracy": round(intent_matches / count, 4) if count else 0,
        "average_expected_law_recall": round(statistics.fmean(law_recalls), 4) if law_recalls else None,
        "citation_valid_rate": round(citation_valid / len(citation_runs), 4) if citation_runs else None,
        "average_latency_sec": round(statistics.fmean(latencies), 3) if latencies else 0,
        "p95_latency_sec": round(_percentile_95(latencies), 3),
        "total_cost_cny": round(sum(costs), 6),
        "average_cost_cny": round(statistics.fmean(costs), 6) if costs else None,
        "cost_per_passed_case_cny": round(sum(costs) / passed, 6) if costs and passed else None,
        "bad_case_count": len(bad_cases),
        "bad_cases": bad_cases,
    }


def _batch_summary(experiment: dict[str, Any]) -> dict[str, Any]:
    case_results = [item for item in experiment.get("case_results") or [] if not (item.get("result") or {}).get("error")]
    pipeline_a = _aggregate_pipeline(case_results, 0)
    pipeline_b = _aggregate_pipeline(case_results, 1)
    quality_delta = None
    if pipeline_a["average_quality"] is not None and pipeline_b["average_quality"] is not None:
        quality_delta = round(pipeline_b["average_quality"] - pipeline_a["average_quality"], 2)
    changed_fields = []
    for field in ("use_rewrite", "multi_query", "evidence_guard", "include_cases", "retrieval_mode", "final_top_k", "use_online_search", "analysis_model", "rerank_model", "answer_model", "evaluation_model", "online_search_model", "run_evaluation", "prompt_overrides"):
        if experiment["pipeline_a"].get(field) != experiment["pipeline_b"].get(field):
            changed_fields.append(field)
    if len(changed_fields) == 1:
        attribution = f"本批次只改变 {changed_fields[0]}；平均质量变化 {quality_delta:+.2f} 分。" if quality_delta is not None else f"本批次只改变 {changed_fields[0]}，但缺少可比质量分。"
    elif changed_fields:
        attribution = "本批次同时改变多个变量，只能比较整体方案，不能归因到单一环节。"
    else:
        attribution = "两套配置相同，本批次用于测量输出波动，不代表组件增益。"
    return {
        "pipeline_a": pipeline_a,
        "pipeline_b": pipeline_b,
        "delta_b_minus_a": {
            "average_quality": quality_delta,
            "pass_rate": round(pipeline_b["pass_rate"] - pipeline_a["pass_rate"], 4),
            "average_expected_law_recall": (
                round(pipeline_b["average_expected_law_recall"] - pipeline_a["average_expected_law_recall"], 4)
                if pipeline_a["average_expected_law_recall"] is not None and pipeline_b["average_expected_law_recall"] is not None else None
            ),
            "average_latency_sec": round(pipeline_b["average_latency_sec"] - pipeline_a["average_latency_sec"], 3),
            "total_cost_cny": round(pipeline_b["total_cost_cny"] - pipeline_a["total_cost_cny"], 6),
        },
        "changed_fields": changed_fields,
        "attribution": attribution,
        "completed_cases": len(case_results),
        "failed_cases": len(experiment.get("case_results") or []) - len(case_results),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "corpus_cutoff": os.getenv("CORPUS_CUTOFF", "2022-06-24"),
        "pricing_date": MODEL_PRICING_SNAPSHOT_DATE,
    }


async def _execute_batch_experiment(experiment_id: str) -> None:
    try:
        experiment_store.set_experiment_status(experiment_id, "running")
        experiment = await asyncio.to_thread(experiment_store.get_experiment, experiment_id, False)
        if not experiment:
            return
        config_a = ExperimentPipelineConfig(**experiment["pipeline_a"])
        config_b = ExperimentPipelineConfig(**experiment["pipeline_b"])
        for case in experiment["dataset_snapshot"]:
            try:
                payload = CompareRequest(question=case["question"], pipeline_a=config_a, pipeline_b=config_b)
                async with runtime.batch_semaphore:
                    result = await asyncio.to_thread(_run_comparison, payload)
                result = _augment_case_comparison(case, result)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                LOGGER.exception("Batch case failed: experiment=%s case=%s", experiment_id, case.get("id"))
                result = {"error": str(exc), "runs": []}
            await asyncio.to_thread(experiment_store.add_case_result, experiment_id, case, result)
        completed = await asyncio.to_thread(experiment_store.get_experiment, experiment_id, True)
        if completed:
            summary = _batch_summary(completed)
            await asyncio.to_thread(experiment_store.save_summary, experiment_id, summary)
        experiment_store.set_experiment_status(experiment_id, "completed")
    except asyncio.CancelledError:
        experiment_store.set_experiment_status(experiment_id, "cancelled", error="用户取消了批量实验。")
    except Exception as exc:
        LOGGER.exception("Batch experiment failed: %s", experiment_id)
        experiment_store.set_experiment_status(experiment_id, "failed", error=str(exc))
    finally:
        batch_tasks.pop(experiment_id, None)


@app.get("/api/healthz")
async def healthz() -> JSONResponse:
    try:
        es_ok = bool(runtime.es is not None and await asyncio.to_thread(runtime.es.ping))
    except Exception:
        es_ok = False
    status = 200 if runtime.ready else 503
    kb_summary = await asyncio.to_thread(enterprise_kb.overview)
    return JSONResponse(
        status_code=status,
        content={
            "ready": status == 200,
            "elasticsearch": es_ok,
            "lexical_backend": "elasticsearch" if es_ok else ("local_bm25" if runtime.embedder is not None else None),
            "embedding_model_loaded": runtime.embedder is not None,
            "embedding_model": runtime.embedder.model if runtime.embedder is not None else None,
            "law_dense_index_rows": runtime.embedder.law_index.index.ntotal if runtime.embedder is not None else 0,
            "case_dense_index_rows": runtime.embedder.case_index.index.ntotal if runtime.embedder is not None else 0,
            "provider": runtime.provider or None,
            "analysis_model": runtime.analysis_model or None,
            "rerank_model": runtime.rerank_model or None,
            "answer_model": runtime.answer_model or None,
            "verifier_model": runtime.verifier_model or None,
            "evaluation_model": runtime.evaluation_model or None,
            "online_search_model": runtime.online_search_model or None,
            "exact_statute_index_loaded": runtime.exact_statute_index is not None,
            "crime_law_guard_charges": len(runtime.crime_law_guard.charge_to_article) if runtime.crime_law_guard is not None else 0,
            "online_verification": "dashscope_search_info+national_law_database_exact_match+http_fetch",
            "rerank_modes": list(ALLOWED_RERANK_MODES),
            "legal_graph": runtime.legal_graph.diagnostics(exact_index=runtime.exact_statute_index) if runtime.legal_graph is not None else None,
            "law_graph_loaded": runtime.legal_graph is not None,
            "hierar_graph_loaded": bool(runtime.legal_graph is not None and runtime.legal_graph.hierar_loaded),
            "hierar_rule_nodes": len(runtime.legal_graph.rule_nodes) if runtime.legal_graph is not None else 0,
            "case_graph_loaded": bool(runtime.legal_graph is not None and runtime.legal_graph.cases_loaded),
            "case_graph_cases": len(runtime.legal_graph.cases) if runtime.legal_graph is not None else 0,
            "temporal_version_store": {
                "loaded": runtime.temporal_version_store.loaded,
                "total_versions": len(runtime.temporal_version_store.records),
                "historical_versions": sum(1 for r in runtime.temporal_version_store.records if not r.get("is_active")),
                "transitional_rules": sum(1 for r in runtime.temporal_version_store.records if r.get("is_transitional_rule")),
                "hard_filter_invariant": "valid_from <= fact_date < valid_to",
            },
            "enterprise_kb": {
                "enabled": True,
                "active_documents": kb_summary.get("total_active_documents", 0),
                "active_chunks": kb_summary.get("total_active_chunks", 0),
                "roles_count": len(ROLE_PROFILES),
            },
            "interactive_concurrency": runtime.interactive_concurrency,
            "batch_concurrency": runtime.batch_concurrency,
            "calculators_count": len(CALCULATOR_CATALOG),
            "legal_tools_count": len(LEGAL_TOOL_CATALOG),
            "artifact_templates_count": len(ARTIFACT_TEMPLATES),
            "model_options": _model_options(),
            "pricing_date": MODEL_PRICING_SNAPSHOT_DATE,
            "corpus_cutoff": os.getenv("CORPUS_CUTOFF", "2022-06-24"),
            "error": runtime.error or None,
        },
    )


@app.get("/api/prompts")
async def prompt_catalog() -> dict[str, Any]:
    return {
        "stages": [
            {
                "id": stage,
                **PROMPT_STAGE_META[stage],
                "default_prompt": DEFAULT_PROMPTS[stage],
                "version": hashlib.sha256(DEFAULT_PROMPTS[stage].encode("utf-8")).hexdigest()[:12],
            }
            for stage in PROMPT_STAGES
        ]
    }


@app.post("/api/legal-query")
async def legal_query(payload: LegalQueryRequest, request: Request) -> dict[str, Any]:
    if not runtime.ready:
        raise HTTPException(status_code=503, detail=runtime.error or "实时检索服务尚未就绪")
    async with runtime.semaphore:
        try:
            return await asyncio.to_thread(_run_query, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("Live query failed: client=%s", request.client.host if request.client else "unknown")
            raise HTTPException(status_code=502, detail=f"实时链路执行失败：{exc}") from exc


@app.post("/api/chat/sessions")
async def create_chat_session(payload: ChatSessionCreateRequest) -> dict[str, Any]:
    return await asyncio.to_thread(chat_store.create_session, payload.title)


@app.get("/api/chat/sessions")
async def list_chat_sessions(limit: int = 30) -> dict[str, Any]:
    sessions = await asyncio.to_thread(chat_store.list_sessions, limit)
    return {"sessions": sessions, "count": len(sessions)}


@app.get("/api/chat/sessions/{session_id}")
async def get_chat_session(session_id: str) -> dict[str, Any]:
    session = await asyncio.to_thread(chat_store.get_session, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return session


@app.delete("/api/chat/sessions/{session_id}")
async def delete_chat_session(session_id: str) -> dict[str, Any]:
    lock = chat_locks.setdefault(session_id, asyncio.Lock())
    async with lock:
        deleted = await asyncio.to_thread(chat_store.delete_session, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"deleted": True, "id": session_id}


@app.post("/api/chat/sessions/{session_id}/messages")
async def send_chat_message(session_id: str, payload: ChatMessageRequest, request: Request) -> dict[str, Any]:
    # Serialize context read + generation + commit. Taking the snapshot before
    # acquiring the semaphore allowed simultaneous turns to overwrite memory.
    lock = chat_locks.setdefault(session_id, asyncio.Lock())
    async with lock:
        async with runtime.semaphore:
            return await _send_chat_message(session_id, payload, request)


@app.post("/api/chat/sessions/{session_id}/messages/stream")
async def stream_chat_message(session_id: str, payload: ChatMessageRequest, request: Request):
    async def events():
        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def progress(stage, label):
            loop.call_soon_threadsafe(queue.put_nowait, ("progress", {"stage": stage, "label": label}))

        def on_event(event_name, event_payload):
            loop.call_soon_threadsafe(queue.put_nowait, (event_name, event_payload))

        async def run():
            try:
                lock = chat_locks.setdefault(session_id, asyncio.Lock())
                async with lock, runtime.semaphore:
                    result = await _send_chat_message(session_id, payload, request, progress, on_event)
                queue.put_nowait(("result", result))
            except HTTPException as exc:
                queue.put_nowait(("error", {"detail": exc.detail}))
            except Exception:
                LOGGER.exception("Streaming chat failed")
                queue.put_nowait(("error", {"detail": "本轮处理失败，请重新加载会话检查保存状态。"}))

        task = asyncio.create_task(run())
        try:
            while True:
                try:
                    name, data = await asyncio.wait_for(queue.get(), timeout=12)
                except TimeoutError:
                    yield ": heartbeat\n\n"
                    continue
                yield f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                if name in {"result", "error"}:
                    break
        finally:
            # A disconnected client can recover the completed turn from SQLite.
            # Uvicorn keeps serving other requests while the worker finishes.
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                pass

    return StreamingResponse(events(), media_type="text/event-stream", headers={
        "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
    })


async def _send_chat_message(
    session_id: str,
    payload: ChatMessageRequest,
    request: Request,
    progress=None,
    on_event=None,
) -> dict[str, Any]:
    if not runtime.ready:
        raise HTTPException(status_code=503, detail=runtime.error or "实时检索服务尚未就绪")
    session = await asyncio.to_thread(chat_store.get_session, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    previous_messages = [
        {"role": item.get("role", ""), "content": item.get("content", "")}
        for item in session.get("messages", [])[-12:]
    ]
    title = payload.message.strip()[:40] if not previous_messages else None
    default_analysis_model = payload.analysis_model or (runtime.analysis_model if runtime.provider == "dashscope" else None)
    default_answer_model = payload.answer_model or (runtime.answer_model if runtime.provider == "dashscope" else None)
    query = LegalQueryRequest(
        question=payload.message.strip(),
        use_rewrite=payload.use_rewrite,
        multi_query=payload.multi_query,
        auto_route=payload.auto_route,
        evidence_guard=payload.evidence_guard,
        corrective_rag=payload.corrective_rag,
        deep_research_mode=payload.deep_research_mode,
        law_graph_hops=payload.law_graph_hops,
        restore_pii_locally=payload.restore_pii_locally,
        include_cases=payload.include_cases,
        retrieval_mode=payload.retrieval_mode,
        rerank_mode=payload.rerank_mode,
        final_top_k=payload.final_top_k,
        run_evaluation=payload.run_evaluation,
        use_online_search=payload.use_online_search,
        analysis_model=default_analysis_model,
        rerank_model=payload.rerank_model,
        answer_model=default_answer_model,
        verifier_model=payload.verifier_model,
        evaluation_model=payload.evaluation_model,
        online_search_model=payload.online_search_model,
        prompt_profile=payload.prompt_profile,
        prompt_overrides=payload.prompt_overrides,
        conversation_history=previous_messages,
        case_memory=session.get("case_memory") or {},
        skip_rerank=payload.skip_rerank if payload.rerank_mode == "direct_rrf" else False,
        use_private_kb=payload.use_private_kb,
        kb_role=payload.kb_role,
        kb_tenant_id=payload.kb_tenant_id,
        kb_collection_ids=payload.kb_collection_ids,
        kb_modalities=payload.kb_modalities,
        fact_date=payload.fact_date,
        temporal_hard_filter=payload.temporal_hard_filter,
    )
    try:
        kwargs: dict[str, Any] = {}
        try:
            target_fn = getattr(_run_query, "side_effect", None)
            sig_target = target_fn if callable(target_fn) else _run_query
            sig_params = inspect.signature(sig_target).parameters
        except (TypeError, ValueError):
            sig_params = {}
        if progress is not None and ("progress" in sig_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())):
            kwargs["progress"] = progress
        if on_event is not None and ("on_event" in sig_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values())):
            kwargs["on_event"] = on_event
        result = await asyncio.to_thread(_run_query, query, **kwargs) if kwargs else await asyncio.to_thread(_run_query, query)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Chat message failed: session=%s client=%s", session_id, request.client.host if request.client else "unknown")
        raise HTTPException(status_code=502, detail=f"多轮问答失败：{exc}") from exc

    analysis = result.get("analysis") or {}
    case_memory = _merge_case_memory(session.get("case_memory") or {}, analysis, payload.message)
    if (result.get("graph_clarification") or {}).get("applicable"):
        case_memory["graph_clarification"] = result["graph_clarification"]
    deep_research_info = result.get("deep_research") or {}
    if deep_research_info.get("enabled") and deep_research_info.get("verified_labels"):
        active_cid = str(case_memory.get("active_case_id") or "")
        active_obj = (case_memory.get("cases") or {}).get(active_cid)
        if isinstance(active_obj, dict):
            existing_vs = list(active_obj.get("verified_statutes") or [])
            for lbl in deep_research_info["verified_labels"]:
                if lbl and lbl not in existing_vs:
                    existing_vs.append(lbl)
            active_obj["verified_statutes"] = existing_vs[-18:]
    compact_result = {
        "intent": result.get("intent"),
        "analysis": analysis,
        "contexts": result.get("contexts") or [],
        "online_sources": (result.get("online_verification") or {}).get("official_sources") or [],
        "follow_up_questions": result.get("follow_up_questions") or [],
        "risk_notice": result.get("risk_notice") or "",
        "timings_sec": result.get("timings_sec") or {},
        "retrieval_queries": result.get("retrieval_queries") or [],
        "evidence_matrix": result.get("evidence_matrix") or [],
        "correction": result.get("correction") or {},
        "rerank_mode": result.get("rerank_mode") or "direct_rrf",
        "rerank_meta": result.get("rerank_meta") or {},
        "query_route": result.get("query_route") or {},
        "law_graph": result.get("law_graph") or {},
        "deep_research": deep_research_info,
        "case_graph": result.get("case_graph") or {},
        "rewrite_drift_guard": result.get("rewrite_drift_guard") or {},
        "case_analysis": result.get("case_analysis") or {},
        "graph_clarification": result.get("graph_clarification") or {},
        "privacy": result.get("privacy") or {},
        "enterprise_kb": result.get("enterprise_kb") or {},
        "article_verification": (result.get("online_verification") or {}).get("article_checks") or [],
    }
    assistant_message = await asyncio.to_thread(
        chat_store.append_turn,
        session_id,
        payload.message.strip(),
        result.get("answer") or "未生成回答。",
        compact_result,
        case_memory,
        title,
    )
    updated_session = await asyncio.to_thread(chat_store.get_session, session_id)
    return {"session": updated_session, "message": assistant_message, "result": result, "case_memory": case_memory}


@app.post("/api/chat/sessions/{session_id}/facts/confirm")
async def confirm_case_facts(session_id: str, payload: ConfirmFactsRequest) -> dict[str, Any]:
    """Commit user-confirmed facts (e.g. from OCR/document upload) into case_memory."""
    lock = chat_locks.setdefault(session_id, asyncio.Lock())
    async with lock:
        session = await asyncio.to_thread(chat_store.get_session, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="会话不存在")
        memory = json.loads(json.dumps(session.get("case_memory") or {}, ensure_ascii=False))
        cases = dict(memory.get("cases") or {})
        case_id = payload.case_id or str(memory.get("active_case_id") or "case-1")
        case = dict(cases.get(case_id) or {"case_id": case_id, "facts": {}, "legal_issues": [], "proof_gaps": [], "corrections": []})
        facts = _normalize_facts(case.get("facts") or case.get("entities"))
        provenance = _normalize_facts(case.get("fact_provenance"))
        deleted = set(case.get("deleted_facts") or [])
        now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        confirmed_fields: list[str] = []
        for item in payload.facts:
            field = _FACT_ALIASES.get(item.field.strip(), item.field.strip())
            val = item.value.strip()
            if not field or not val:
                continue
            facts[field] = val
            deleted.discard(field)
            provenance[field] = {"source": "user_confirmed", "origin": payload.source, "updated_at": now}
            confirmed_fields.append(field)
        case.update(
            case_id=case_id,
            facts=facts,
            entities=facts,
            fact_provenance=provenance,
            deleted_facts=sorted(deleted),
            updated_at=now,
            summary="；".join(f"{k}：{v}" for k, v in facts.items())[:600],
        )
        cases[case_id] = case
        memory["schema_version"] = 2
        memory["active_case_id"] = case_id
        memory["cases"] = cases
        memory["entities"] = facts
        memory["updated_at"] = now
        await asyncio.to_thread(chat_store.update_memory, session_id, memory)
        return {"case_memory": memory, "confirmed_fields": confirmed_fields}


@app.get("/api/calculators")
async def list_calculators() -> dict[str, Any]:
    return {"calculators": CALCULATOR_CATALOG}


@app.post("/api/calculators/run")
async def execute_calculator(payload: CalculatorRunRequest) -> dict[str, Any]:
    try:
        return run_calculator(payload.calculator_id, payload.params)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/tools")
async def list_legal_tools() -> dict[str, Any]:
    return {
        "total": len(LEGAL_TOOL_CATALOG),
        "tools": LEGAL_TOOL_CATALOG,
        "categories": {
            "explore": [t["id"] for t in LEGAL_TOOL_CATALOG if t["category"] == "explore"],
            "verify": [t["id"] for t in LEGAL_TOOL_CATALOG if t["category"] == "verify"],
            "memorize": [t["id"] for t in LEGAL_TOOL_CATALOG if t["category"] == "memorize"],
        },
    }


@app.post("/api/tools/run")
async def execute_legal_tool(payload: LegalToolRunRequest) -> dict[str, Any]:
    session_memory: dict[str, Any] = {}
    session_obj = None
    if payload.session_id:
        session_obj = await asyncio.to_thread(chat_store.get_session, payload.session_id)
        if session_obj:
            session_memory = json.loads(json.dumps(session_obj.get("case_memory") or {}, ensure_ascii=False))

    executor = LegalToolExecutor(
        es=runtime.es,
        embedder=runtime.embedder,
        law_graph=runtime.legal_graph,
        case_graph=runtime.legal_graph,
        exact_index=runtime.exact_statute_index,
        crime_guard=runtime.crime_law_guard,
        client=runtime.client,
        analysis_model=runtime.analysis_model or "qwen3.5-35b-a3b",
        verifier_model=runtime.verifier_model or runtime.answer_model or "qwen3.5-27b",
    )
    res = await asyncio.to_thread(
        executor.execute,
        payload.tool_name,
        payload.arguments,
        case_memory=session_memory,
    )
    if not res.get("ok"):
        raise HTTPException(status_code=422, detail=res.get("error") or "工具调用失败")

    # Persist `memory_store` directly into active session SQLite case_memory when session_id is supplied
    if payload.tool_name == "memory_store" and payload.session_id and session_obj is not None:
        lock = chat_locks.setdefault(payload.session_id, asyncio.Lock())
        async with lock:
            fresh = await asyncio.to_thread(chat_store.get_session, payload.session_id)
            if fresh is not None:
                mem = json.loads(json.dumps(fresh.get("case_memory") or {}, ensure_ascii=False))
                cases = dict(mem.get("cases") or {})
                cid = str(mem.get("active_case_id") or "case-1")
                cobj = dict(cases.get(cid) or {"case_id": cid, "facts": {}, "legal_issues": [], "proof_gaps": [], "corrections": []})
                mtype = str(res["result"].get("memory_type") or "知识存储")
                content = str(res["result"].get("content") or "").strip()
                now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
                if mtype == "知识存储":
                    vlist = list(cobj.get("verified_statutes") or [])
                    if content and content not in vlist:
                        vlist.append(content)
                    cobj["verified_statutes"] = vlist[-24:]
                else:
                    facts = _normalize_facts(cobj.get("facts") or cobj.get("entities"))
                    if "：" in content:
                        fk, fv = content.split("：", 1)
                    elif ":" in content:
                        fk, fv = content.split(":", 1)
                    else:
                        fk, fv = f"补充核验事实{len(facts)+1}", content
                    fk, fv = fk.strip()[:40], fv.strip()[:300]
                    if fk and fv:
                        facts[fk] = fv
                    cobj["facts"] = facts
                    cobj["entities"] = facts
                    cobj["summary"] = "；".join(f"{k}：{v}" for k, v in facts.items())[:600]
                    mem["entities"] = facts
                cobj["updated_at"] = now
                cases[cid] = cobj
                mem["schema_version"] = 2
                mem["active_case_id"] = cid
                mem["cases"] = cases
                mem["updated_at"] = now
                await asyncio.to_thread(chat_store.update_memory, payload.session_id, mem)
                res["case_memory"] = mem
    return res


@app.post("/api/documents/parse")
async def parse_uploaded_document(payload: DocumentParseRequest) -> dict[str, Any]:
    try:
        raw_b64 = payload.content_base64.split(",", 1)[-1].strip()
        raw_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="上传文件编码无效") from exc
    try:
        extract_model = runtime.analysis_model or None
        return await asyncio.to_thread(
            parse_evidence_document,
            filename=payload.filename,
            raw_bytes=raw_bytes,
            client=runtime.client if payload.use_llm else None,
            extract_model=extract_model,
            use_llm=payload.use_llm and runtime.client is not None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Document parsing failed")
        raise HTTPException(status_code=502, detail=f"证据材料解析失败：{exc}") from exc


@app.post("/api/contracts/review")
async def review_contract_endpoint(payload: ContractReviewRequest) -> dict[str, Any]:
    reference_laws: list[dict[str, Any]] = []
    if payload.retrieve_laws and runtime.embedder is not None:
        try:
            q_sample = payload.contract_type or payload.contract_text[:240]
            bm25_hits, dense_hits, _, _, _ = await asyncio.to_thread(
                retrieve_multiple_queries,
                runtime.es,
                runtime.embedder,
                [q_sample],
                include_dense=False,
                include_bm25=True,
                include_cases=False,
            )
            reference_laws = [
                {"title": (h.get("_source") or {}).get("title", ""), "text": (h.get("_source") or {}).get("text", "")}
                for h in (bm25_hits or dense_hits)[:6]
            ]
        except Exception:
            reference_laws = []
    try:
        return await asyncio.to_thread(
            review_contract,
            contract_text=payload.contract_text,
            contract_type=payload.contract_type,
            client=runtime.client if payload.use_llm else None,
            review_model=runtime.answer_model or runtime.analysis_model or None,
            reference_laws=reference_laws,
            use_llm=payload.use_llm and runtime.client is not None,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Contract review failed")
        raise HTTPException(status_code=502, detail=f"合同审阅失败：{exc}") from exc


@app.get("/api/artifacts/templates")
async def list_artifact_templates() -> dict[str, Any]:
    return {"templates": ARTIFACT_TEMPLATES}


async def _resolve_artifact_memory(payload: ArtifactRequest) -> dict[str, Any]:
    if payload.case_memory is not None:
        return payload.case_memory
    if payload.session_id:
        session = await asyncio.to_thread(chat_store.get_session, payload.session_id)
        if session is not None:
            return session.get("case_memory") or {}
    return {}


@app.post("/api/artifacts/preview")
async def preview_artifact_endpoint(payload: ArtifactRequest) -> dict[str, Any]:
    memory = await _resolve_artifact_memory(payload)
    try:
        return await asyncio.to_thread(
            preview_legal_artifact,
            payload.template_id,
            case_memory=memory,
            overrides=payload.overrides,
            evidence_matrix=payload.evidence_matrix,
            law_citations=payload.law_citations,
            confirmed_only=payload.confirmed_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/artifacts/generate")
async def generate_artifact_endpoint(payload: ArtifactRequest) -> Response:
    memory = await _resolve_artifact_memory(payload)
    try:
        docx_bytes, model = await asyncio.to_thread(
            generate_legal_docx,
            payload.template_id,
            case_memory=memory,
            overrides=payload.overrides,
            evidence_matrix=payload.evidence_matrix,
            law_citations=payload.law_citations,
            confirmed_only=payload.confirmed_only,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    encoded_name = quote(model["filename"])
    return Response(
        content=docx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            "Content-Disposition": f"attachment; filename=\"legal_artifact.docx\"; filename*=UTF-8''{encoded_name}",
            "X-Missing-Fields-Count": str(len(model["missing_fields"])),
        },
    )


@app.post("/api/compare")
async def compare_pipelines(payload: CompareRequest, request: Request) -> dict[str, Any]:
    if not runtime.ready:
        raise HTTPException(status_code=503, detail=runtime.error or "实时检索服务尚未就绪")
    async with runtime.semaphore:
        try:
            return await asyncio.to_thread(_run_comparison, payload)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            LOGGER.exception("Comparison failed: client=%s", request.client.host if request.client else "unknown")
            raise HTTPException(status_code=502, detail=f"对照实验执行失败：{exc}") from exc


@app.get("/api/evaluation-cases")
async def evaluation_cases() -> dict[str, Any]:
    cases = await asyncio.to_thread(experiment_store.list_cases)
    return {"cases": cases, "count": len(cases)}


@app.post("/api/evaluation-cases/import")
async def import_evaluation_cases(payload: EvaluationCaseImportRequest) -> dict[str, Any]:
    result = await asyncio.to_thread(
        experiment_store.upsert_cases,
        [item.model_dump() for item in payload.cases],
    )
    cases = await asyncio.to_thread(experiment_store.list_cases)
    return {**result, "cases": cases, "count": len(cases)}


@app.post("/api/batch-experiments", status_code=202)
async def start_batch_experiment(payload: BatchExperimentRequest) -> dict[str, Any]:
    if not runtime.ready:
        raise HTTPException(status_code=503, detail=runtime.error or "实时检索服务尚未就绪")
    all_cases = await asyncio.to_thread(experiment_store.list_cases)
    by_id = {item["id"]: item for item in all_cases}
    missing = [case_id for case_id in payload.case_ids if case_id not in by_id]
    if missing:
        raise HTTPException(status_code=400, detail="评测样本不存在：" + "、".join(missing[:5]))
    selected = [by_id[case_id] for case_id in dict.fromkeys(payload.case_ids)]
    experiment_id = uuid.uuid4().hex[:16]
    await asyncio.to_thread(
        experiment_store.create_experiment,
        experiment_id,
        payload.name,
        selected,
        payload.pipeline_a.model_dump(),
        payload.pipeline_b.model_dump(),
    )
    task = asyncio.create_task(_execute_batch_experiment(experiment_id), name=f"batch-experiment-{experiment_id}")
    batch_tasks[experiment_id] = task
    return {"id": experiment_id, "status": "queued", "total_cases": len(selected)}


@app.get("/api/batch-experiments")
async def list_batch_experiments(limit: int = 30) -> dict[str, Any]:
    safe_limit = max(1, min(100, limit))
    experiments = await asyncio.to_thread(experiment_store.list_experiments, safe_limit)
    return {"experiments": experiments, "count": len(experiments)}


@app.get("/api/batch-experiments/{experiment_id}")
async def get_batch_experiment(experiment_id: str) -> dict[str, Any]:
    experiment = await asyncio.to_thread(experiment_store.get_experiment, experiment_id, True)
    if experiment is None:
        raise HTTPException(status_code=404, detail="实验记录不存在")
    return experiment


@app.post("/api/batch-experiments/{experiment_id}/cancel")
async def cancel_batch_experiment(experiment_id: str) -> dict[str, Any]:
    experiment = await asyncio.to_thread(experiment_store.get_experiment, experiment_id, False)
    if experiment is None:
        raise HTTPException(status_code=404, detail="实验记录不存在")
    if experiment["status"] not in {"queued", "running", "cancelling"}:
        return {"id": experiment_id, "status": experiment["status"]}
    await asyncio.to_thread(experiment_store.set_experiment_status, experiment_id, "cancelling")
    task = batch_tasks.get(experiment_id)
    if task:
        task.cancel()
    return {"id": experiment_id, "status": "cancelling"}


@app.get("/api/kb/overview")
async def kb_overview(role: str = "partner", tenant_id: str = "default") -> dict[str, Any]:
    ov = await asyncio.to_thread(enterprise_kb.overview, role=role, tenant_id=tenant_id)
    lg = runtime.legal_graph or LegalKnowledgeGraph()
    return {
        **ov,
        "public_corpus": {
            "law_chunks": runtime.embedder.law_index.index.ntotal if runtime.embedder is not None else 0,
            "case_chunks": runtime.embedder.case_index.index.ntotal if runtime.embedder is not None else 0,
            "lexical_backend": "elasticsearch" if runtime.es is not None else "local_bm25",
        },
        "architecture_optimization": lg.diagnostics(exact_index=runtime.exact_statute_index),
    }


@app.get("/api/kb/documents")
async def kb_list_documents(
    role: str = "partner",
    tenant_id: str = "default",
    collection_id: str | None = None,
    modality: str | None = None,
    include_inactive: bool = False,
) -> dict[str, Any]:
    return await asyncio.to_thread(
        enterprise_kb.list_documents,
        role=role,
        tenant_id=tenant_id,
        collection_id=collection_id or None,
        modality=modality or None,
        include_inactive=include_inactive,
    )


@app.post("/api/kb/documents/ingest")
async def kb_ingest_document(payload: KBDocumentIngestRequest) -> dict[str, Any]:
    try:
        doc = await asyncio.to_thread(
            enterprise_kb.ingest_document,
            title=payload.title,
            collection_id=payload.collection_id,
            tenant_id=payload.tenant_id,
            clearance_level=payload.clearance_level,
            allowed_roles=payload.allowed_roles,
            effective_from=payload.effective_from,
            effective_to=payload.effective_to,
            tags=payload.tags,
            filename=payload.filename,
            content_base64=payload.content_base64,
            content_text=payload.content_text,
            visual_caption_hint=payload.visual_caption_hint,
            use_vlm=payload.use_vlm,
            client=runtime.client if payload.use_vlm else None,
            embedder=runtime.embedder if payload.use_dense_embedding else None,
            created_by=payload.actor_role,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"document": doc}


@app.get("/api/kb/documents/{doc_id}")
async def kb_get_document(doc_id: str, role: str = "partner", tenant_id: str = "default") -> dict[str, Any]:
    try:
        doc = await asyncio.to_thread(enterprise_kb.get_document, doc_id, role=role, tenant_id=tenant_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if doc is None:
        raise HTTPException(status_code=404, detail="知识库文档不存在")
    return {"document": doc}


@app.delete("/api/kb/documents/{doc_id}")
async def kb_delete_document(doc_id: str, hard: bool = False, role: str = "partner") -> dict[str, Any]:
    if role not in {"partner", "senior_lawyer"}:
        raise HTTPException(status_code=403, detail="仅律所合伙人或主办律师可执行文档归档/删除操作。")
    result = await asyncio.to_thread(enterprise_kb.delete_document, doc_id, hard=hard, actor_role=role)
    if result is None:
        raise HTTPException(status_code=404, detail="知识库文档不存在")
    return result


@app.post("/api/kb/search")
async def kb_search(payload: KBSearchRequest) -> dict[str, Any]:
    return await asyncio.to_thread(
        enterprise_kb.search,
        payload.query,
        role=payload.role,
        tenant_id=payload.tenant_id,
        collection_ids=payload.collection_ids or None,
        modalities=payload.modalities or None,
        as_of_date=payload.as_of_date,
        top_k=payload.top_k,
        embedder=runtime.embedder if payload.use_dense else None,
        record_audit=True,
    )


@app.get("/api/kb/audit-logs")
async def kb_audit_logs(limit: int = 20) -> dict[str, Any]:
    logs = await asyncio.to_thread(enterprise_kb.list_audit_logs, limit=limit)
    return {"logs": logs, "count": len(logs)}


from server.graph_explorer import GraphExplorerService
from server.criminal_hierar_graph import CriminalHierarGraphEngine
from server.graph_clarifier import GraphGuidedClarifier

graph_explorer = GraphExplorerService(ROOT, lambda: runtime.legal_graph)
criminal_graph_engine = CriminalHierarGraphEngine(ROOT, temporal_store=runtime.temporal_version_store)
graph_clarifier = GraphGuidedClarifier(ROOT, graph_engine=criminal_graph_engine)


def _get_graph_clarifier() -> GraphGuidedClarifier:
    return graph_clarifier


class GraphClarifyRequest(BaseModel):
    query: str = Field(min_length=2, max_length=4000)
    history: list[dict[str, Any]] = Field(default_factory=list)
    case_memory: dict[str, Any] = Field(default_factory=dict)
    max_questions: int = Field(default=2, ge=1, le=4)
    force_criminal: bool = True


@app.post("/api/criminal-graph/clarify")
async def criminal_graph_clarify(payload: GraphClarifyRequest) -> dict[str, Any]:
    real_llm = (
        runtime.client
        if runtime.client is not None and isinstance(getattr(runtime.client, "api_key", None), str)
        else None
    )
    return await asyncio.to_thread(
        graph_clarifier.analyze_and_clarify,
        payload.query,
        history_messages=payload.history,
        case_memory=payload.case_memory,
        llm_client=real_llm,
        llm_model=os.getenv("DASHSCOPE_ANALYSIS_MODEL", "qwen-plus"),
        max_questions=payload.max_questions,
        force_criminal=payload.force_criminal,
    )


@app.get("/api/criminal-graph/overview")
async def criminal_graph_overview() -> dict[str, Any]:
    return await asyncio.to_thread(criminal_graph_engine.overview)


@app.get("/api/criminal-graph/cases")
async def criminal_graph_cases(part: str = "", diff_only: bool = False) -> dict[str, Any]:
    return await asyncio.to_thread(criminal_graph_engine.list_official_cases, part=part.strip(), diff_only=diff_only)


@app.post("/api/criminal-graph/analyze")
async def criminal_graph_analyze(payload: CriminalGraphAnalyzeRequest) -> dict[str, Any]:
    async with runtime.semaphore:
        try:
            return await asyncio.to_thread(
                criminal_graph_engine.analyze_case,
                payload.fact,
                defendant_name=payload.defendant_name,
                auditor_mode=payload.auditor_mode,
                use_community=payload.use_community,
                use_semantic=payload.use_semantic,
                use_charge_anchor=payload.use_charge_anchor,
                enable_temporal_filter=payload.enable_temporal_filter,
                fact_date=payload.fact_date,
                case_id=payload.case_id,
            )
        except Exception as exc:
            LOGGER.exception("Criminal graph live analysis failed")
            raise HTTPException(status_code=502, detail=f"刑事分层图谱推理失败：{exc}") from exc


@app.post("/api/criminal-graph/compare-auditor")
async def criminal_graph_compare_auditor(payload: CriminalGraphCompareRequest) -> dict[str, Any]:
    async with runtime.semaphore:
        try:
            other_mode = "full" if payload.compare_mode == "full" else "soft"
            wo_task = asyncio.to_thread(
                criminal_graph_engine.analyze_case,
                payload.fact,
                defendant_name=payload.defendant_name,
                auditor_mode="none",
                enable_temporal_filter=payload.enable_temporal_filter,
                fact_date=payload.fact_date,
                case_id=payload.case_id,
            )
            with_task = asyncio.to_thread(
                criminal_graph_engine.analyze_case,
                payload.fact,
                defendant_name=payload.defendant_name,
                auditor_mode=other_mode,
                enable_temporal_filter=payload.enable_temporal_filter,
                fact_date=payload.fact_date,
                case_id=payload.case_id,
            )
            wo_res, with_res = await asyncio.gather(wo_task, with_task)
            return {"without_auditor": wo_res, "with_auditor": with_res, "compare_mode": other_mode}
        except Exception as exc:
            LOGGER.exception("Criminal graph auditor comparison failed")
            raise HTTPException(status_code=502, detail=f"Auditor 对比运行失败：{exc}") from exc


@app.get("/api/temporal/overview")
async def temporal_overview() -> dict[str, Any]:
    return await asyncio.to_thread(runtime.temporal_version_store.overview)


@app.get("/api/temporal/timeline")
async def temporal_timeline(law_code: str = "", family: str = "") -> dict[str, Any]:
    return await asyncio.to_thread(
        runtime.temporal_version_store.get_timeline, law_code=law_code.strip(), family=family.strip()
    )


@app.post("/api/temporal/slice-search")
async def temporal_slice_search(payload: TemporalSliceSearchRequest) -> dict[str, Any]:
    anchor = runtime.temporal_version_store.extract_temporal_anchor(
        payload.query, explicit_date=payload.as_of_date
    )
    resolved = None if payload.static_active_only else anchor.get("fact_date")
    result = await asyncio.to_thread(
        runtime.temporal_version_store.search_slice,
        payload.query,
        resolved,
        top_k=payload.top_k,
        include_transitional=payload.include_transitional,
        static_active_only=payload.static_active_only,
    )
    return {"anchor": anchor, **result}


class GraphExpandRequest(BaseModel):
    graph: str = "hierar"
    node_id: str
    existing_ids: list[str] = Field(default_factory=list)
    limit: int = Field(default=10, ge=3, le=20)


class GraphTraceRequest(BaseModel):
    graph: str = "hierar"
    query: str
    limit: int = Field(default=16, ge=6, le=30)


@app.get("/api/graph/overview")
async def graph_overview(graph: str = "hierar") -> dict[str, Any]:
    return await asyncio.to_thread(graph_explorer.overview, graph)


@app.get("/api/graph/subgraph")
async def graph_subgraph(
    graph: str = "hierar",
    mode: str = "panorama",
    id: str = "",
    q: str = "",
    limit: int = 16,
) -> dict[str, Any]:
    safe_limit = max(4, min(42, int(limit)))
    return await asyncio.to_thread(
        graph_explorer.subgraph,
        graph=graph,
        mode=mode,
        target_id=id,
        query=q,
        limit=safe_limit,
    )


@app.post("/api/graph/expand")
async def graph_expand(payload: GraphExpandRequest) -> dict[str, Any]:
    return await asyncio.to_thread(
        graph_explorer.expand,
        graph=payload.graph,
        node_id=payload.node_id,
        existing_ids=payload.existing_ids,
        limit=payload.limit,
    )


@app.get("/api/graph/path")
async def graph_shortest_path(
    graph: str = "hierar",
    source: str = "",
    target: str = "",
) -> dict[str, Any]:
    return await asyncio.to_thread(
        graph_explorer.shortest_path,
        graph=graph,
        source_id=source,
        target_id=target,
    )


@app.post("/api/graph/trace-query")
async def graph_trace_query(payload: GraphTraceRequest) -> dict[str, Any]:
    return await asyncio.to_thread(
        graph_explorer.trace_query,
        graph=payload.graph,
        query=payload.query,
        limit=payload.limit,
    )


# ==================== Legal Agent Harness (6-Pillar Runtime + MCP + Eval) ====================
from fastapi.responses import FileResponse
from server.agent_runtime.context_manager import ArtifactStore as _AgentArtifactStore
from server.agent_runtime.doc_workspace import DocumentWorkspace as _AgentDocWorkspace
from server.agent_runtime.engine import AgentRuntime as _AgentRuntime, RunConfig as _AgentRunConfig
from server.agent_runtime.mcp_server import LegalMCPServer as _LegalMCPServer
from server.agent_runtime.multi_agent import ContractReviewOrchestrator as _ContractOrchestrator, grade_6_trap_recall
from server.agent_runtime.sandbox import PythonSandbox as _AgentPythonSandbox
from server.agent_runtime.tool_registry import LegalToolRegistry as _AgentToolRegistry

_AGENT_DB_PATH = str(ROOT / "data" / "agent_runtime.sqlite3")
_AGENT_EXPORT_DIR = ROOT / "data" / "agent_exports"
_AGENT_BENCH_REPORT_PATH = ROOT / "data" / "benchmarks" / "agent_harness_eval" / "benchmark_report.json"

agent_workspace = _AgentDocWorkspace()
agent_sandbox = _AgentPythonSandbox(timeout_s=3.0)
agent_artifacts = _AgentArtifactStore(_AGENT_DB_PATH)
agent_registry = _AgentToolRegistry(
    workspace=agent_workspace,
    sandbox=agent_sandbox,
    artifact_store=agent_artifacts,
    temporal_store=runtime.temporal_version_store,
    kb_store=enterprise_kb,
    db_path=_AGENT_DB_PATH,
    export_dir=_AGENT_EXPORT_DIR,
)
agent_runtime = _AgentRuntime(
    db_path=_AGENT_DB_PATH,
    registry=agent_registry,
    artifact_store=agent_artifacts,
)
agent_mcp_server = _LegalMCPServer(agent_registry)
agent_orchestrator = _ContractOrchestrator(agent_runtime)


class AgentRunCreateRequest(BaseModel):
    goal: str = Field(min_length=2, max_length=3000)
    provider: str = Field(default="deepseek", max_length=30)
    model: str | None = Field(default=None, max_length=80)
    max_steps: int = Field(default=8, ge=1, le=16)
    tool_routing_mode: str = Field(default="routed_progressive", max_length=30)
    domain_hint: str | None = Field(default=None, max_length=40)
    offload_enabled: bool = True
    compaction_enabled: bool = True
    kv_cache_friendly: bool = True
    hitl_enabled: bool = True
    role: str = Field(default="senior_lawyer", max_length=40)
    tenant_id: str = Field(default="default", max_length=60)
    simulate_crash_at_step: int | None = Field(default=None, ge=1, le=6)
    use_learned_skills: bool = True


class AgentApprovalRequest(BaseModel):
    decision: str = Field(default="approved", max_length=20)
    comment: str = Field(default="", max_length=800)


class AgentReplayRequest(BaseModel):
    step_idx: int = Field(default=1, ge=0, le=20)
    use_learned_skills: bool = True


class AgentOrchestrateRequest(BaseModel):
    doc_id: str = Field(default="contract_xh_equipment_2023", max_length=120)
    provider: str = Field(default="deepseek", max_length=30)
    model: str | None = Field(default=None, max_length=80)
    mode: str = Field(default="parallel", max_length=30)


@app.post("/api/mcp")
async def mcp_jsonrpc_endpoint(request: Request) -> dict[str, Any]:
    body = await request.json()
    resp = await asyncio.to_thread(agent_mcp_server.handle_jsonrpc, body)
    return resp or {"jsonrpc": "2.0", "result": {"acknowledged": True}}


@app.get("/api/agent/overview")
async def agent_harness_overview() -> dict[str, Any]:
    bench_report: dict[str, Any] | None = None
    if _AGENT_BENCH_REPORT_PATH.exists():
        try:
            bench_report = json.loads(_AGENT_BENCH_REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            bench_report = None
    tools = agent_registry.all_tools()
    by_domain: dict[str, int] = {}
    by_side: dict[str, int] = {}
    for t in tools:
        by_domain[t.domain] = by_domain.get(t.domain, 0) + 1
        by_side[t.side_effect] = by_side.get(t.side_effect, 0) + 1
    return {
        "ok": True,
        "tool_count": len(tools),
        "tools_by_domain": by_domain,
        "tools_by_side_effect": by_side,
        "documents": agent_workspace.list_documents(),
        "skills": agent_runtime.list_skills(active_only=True),
        "recent_runs": agent_runtime.list_runs(limit=15),
        "benchmark_report": bench_report,
    }


@app.post("/api/agent/runs")
async def agent_start_run(payload: AgentRunCreateRequest) -> dict[str, Any]:
    skills = [f"{s['title']}：{s['rule_text']}" for s in agent_runtime.list_skills(active_only=True)] if payload.use_learned_skills else []
    cfg = _AgentRunConfig(
        provider=payload.provider,
        model=payload.model,
        max_steps=payload.max_steps,
        tool_routing_mode=payload.tool_routing_mode,
        domain_hint=payload.domain_hint,
        offload_enabled=payload.offload_enabled,
        compaction_enabled=payload.compaction_enabled,
        kv_cache_friendly=payload.kv_cache_friendly,
        hitl_enabled=payload.hitl_enabled,
        role=payload.role,
        tenant_id=payload.tenant_id,
        simulate_crash_at_step=payload.simulate_crash_at_step,
        learned_skills=skills,
    )
    return await asyncio.to_thread(agent_runtime.start_run, payload.goal, cfg)


@app.get("/api/agent/runs/{run_id}")
async def agent_get_run(run_id: str) -> dict[str, Any]:
    rep = await asyncio.to_thread(agent_runtime.get_run_report, run_id)
    if not rep.get("ok"):
        raise HTTPException(status_code=404, detail=rep.get("error", "Run not found"))
    return rep


@app.post("/api/agent/runs/{run_id}/approve")
async def agent_approve_run(run_id: str, payload: AgentApprovalRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            agent_runtime.resolve_approval,
            run_id,
            decision=payload.decision,
            comment=payload.comment,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agent/runs/{run_id}/resume")
async def agent_resume_run(run_id: str) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(agent_runtime.resume_run, run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/agent/runs/{run_id}/replay")
async def agent_replay_run(run_id: str, payload: AgentReplayRequest) -> dict[str, Any]:
    skills = [f"{s['title']}：{s['rule_text']}" for s in agent_runtime.list_skills(active_only=True)] if payload.use_learned_skills else []
    try:
        return await asyncio.to_thread(
            agent_runtime.replay_from_checkpoint,
            run_id,
            payload.step_idx,
            learned_skills=skills,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agent/orchestrate")
async def agent_orchestrate_contract(payload: AgentOrchestrateRequest) -> dict[str, Any]:
    if payload.mode == "monolithic":
        res = await asyncio.to_thread(
            agent_orchestrator.run_monolithic_single_agent,
            payload.doc_id,
            provider=payload.provider,
            model=payload.model,
        )
    else:
        skills = [f"{s['title']}：{s['rule_text']}" for s in agent_runtime.list_skills(active_only=True)]
        res = await asyncio.to_thread(
            agent_orchestrator.run_parallel_isolated,
            payload.doc_id,
            provider=payload.provider,
            model=payload.model,
            learned_skills=skills,
        )
    if res.get("ok"):
        res["trap_grade"] = grade_6_trap_recall(res.get("combined_report") or "")
    return res


@app.get("/api/agent/exports/{filename}")
async def agent_download_export(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = (_AGENT_EXPORT_DIR / safe_name).resolve()
    if not str(target).startswith(str(_AGENT_EXPORT_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Export file not found")
    return FileResponse(
        path=target,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        filename=safe_name,
    )


app.mount("/", StaticFiles(directory=DEMO_DIR, html=True), name="demo")


# Ensure all Pydantic models resolve forward annotations cleanly on Python 3.14+/3.15
for _obj in list(globals().values()):
    if isinstance(_obj, type) and issubclass(_obj, BaseModel) and _obj is not BaseModel:
        _obj.model_rebuild()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server.main:app",
        host=os.getenv("DEMO_HOST", "127.0.0.1"),
        port=int(os.getenv("DEMO_PORT", "8008")),
    )
