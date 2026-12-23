"""Qwen3.7 embedding retrieval for the live legal RAG demo.

BM25 remains the lexical retriever in Elasticsearch. Dense retrieval uses the
same Qwen3.7 API encoder for queries and the offline Qwen3.7 FAISS indexes for
law and case chunks. BGE and Qwen3-Embedding-8B vectors are intentionally not
mixed with this index.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import os
import re
import shutil
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import requests
from dotenv import load_dotenv
from elasticsearch import Elasticsearch
from elasticsearch import NotFoundError
from elastic_transport import ConnectionError as ESConnectionError, ConnectionTimeout

from server.temporal_version_store import is_in_force_on


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = ROOT.parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(WORKSPACE_ROOT / ".env", override=False)


def _resolve_path(value: str, default: Path) -> Path:
    raw = Path(value) if value else default
    if raw.is_absolute():
        return raw
    for candidate in (ROOT / raw, WORKSPACE_ROOT / raw, raw):
        if candidate.exists():
            return candidate.resolve()
    return (WORKSPACE_ROOT / raw).resolve()


def _read_faiss_index(path: Path):
    """Read FAISS on Windows even when the project path contains CJK characters."""
    path_text = str(path)
    if all(ord(char) < 128 for char in path_text):
        return faiss.read_index(path_text)
    temp_path = Path(tempfile.gettempdir()) / f"qwen37_faiss_{os.getpid()}_{path.stat().st_size}.index"
    shutil.copyfile(path, temp_path)
    try:
        return faiss.read_index(str(temp_path))
    finally:
        try:
            temp_path.unlink()
        except OSError:
            pass


class Qwen37FaissIndex:
    """Load a normalized FAISS index and aligned JSONL metadata."""

    def __init__(self, directory: Path, corpus: str) -> None:
        self.directory = directory
        self.corpus = corpus
        index_path = directory / "index.faiss"
        metadata_path = directory / "meta.jsonl"
        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(f"Qwen3.7 index files are missing: {directory}")
        self.index = _read_faiss_index(index_path)
        with metadata_path.open("r", encoding="utf-8") as handle:
            self.metadata = [json.loads(line) for line in handle if line.strip()]
        if self.index.ntotal != len(self.metadata):
            raise RuntimeError(
                f"Qwen3.7 index/metadata mismatch for {directory}: "
                f"index={self.index.ntotal}, metadata={len(self.metadata)}"
            )
        self.dim = self.index.d

    def search(
        self,
        vector: np.ndarray,
        topk: int,
        *,
        as_of_date: str | None = None,
        temporal_stats: dict[str, int] | None = None,
    ) -> list[dict[str, Any]]:
        query = np.asarray(vector, dtype="float32").reshape(1, -1)
        if query.shape[1] != self.dim:
            raise ValueError(f"Qwen3.7 query dimension {query.shape[1]} != index dimension {self.dim}")
        want = max(1, int(topk))
        apply_date_filter = bool(as_of_date and self.corpus == "law")
        fetch_k = min(self.index.ntotal, max(want * 8, 96) if apply_date_filter else want)
        scores, ids = self.index.search(query, fetch_k)
        hits: list[dict[str, Any]] = []
        excluded_future = 0
        excluded_expired = 0
        for score, row_id in zip(scores[0], ids[0]):
            if row_id < 0:
                continue
            raw_meta = self.metadata[int(row_id)]
            if apply_date_filter:
                ok, status = is_in_force_on(raw_meta.get("effective_date"), raw_meta.get("expiry_date"), as_of_date)
                if not ok:
                    if status == "future":
                        excluded_future += 1
                    else:
                        excluded_expired += 1
                    continue
            source = dict(raw_meta)
            source.setdefault("corpus", self.corpus)
            hits.append({"_id": source.get("chunk_id", str(row_id)), "_score": float(score), "_source": source})
            if len(hits) >= want:
                break
        if temporal_stats is not None and apply_date_filter:
            temporal_stats["dense_excluded_future"] = temporal_stats.get("dense_excluded_future", 0) + excluded_future
            temporal_stats["dense_excluded_expired"] = temporal_stats.get("dense_excluded_expired", 0) + excluded_expired
        return hits


class LocalBM25Index:
    """Small in-memory BM25 fallback used when Elasticsearch is unavailable."""

    TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")

    @classmethod
    def _tokenize(cls, text: str) -> list[str]:
        tokens: list[str] = []
        for segment in cls.TOKEN_RE.findall(str(text or "").lower()):
            if segment.isascii():
                tokens.append(segment)
            elif len(segment) == 1:
                tokens.append(segment)
            else:
                # Emit CJK bigrams + unigrams so legal compounds ("劳动合同", "经济补偿")
                # carry distinct IDF weight while preserving recall on single terms.
                for idx in range(len(segment) - 1):
                    tokens.append(segment[idx : idx + 2])
                tokens.extend(segment)
        return tokens

    def __init__(self, documents: list[dict[str, Any]], corpus: str = "law") -> None:
        self.documents = documents
        self.corpus = corpus
        self.term_postings: dict[str, dict[int, int]] = {}
        self.lengths: list[int] = []
        for doc_id, document in enumerate(documents):
            text = f"{document.get('title', '')} {document.get('text', '')}"
            counts: dict[str, int] = {}
            for token in self._tokenize(text):
                counts[token] = counts.get(token, 0) + 1
            self.lengths.append(sum(counts.values()))
            for token, frequency in counts.items():
                self.term_postings.setdefault(token, {})[doc_id] = frequency
        self.average_length = sum(self.lengths) / max(1, len(self.lengths))

    def search(
        self,
        query: str,
        topk: int,
        *,
        as_of_date: str | None = None,
        temporal_stats: dict[str, int] | None = None,
    ) -> list[dict[str, Any]]:
        query_tokens = set(self._tokenize(query))
        scores: dict[int, float] = {}
        total = len(self.documents)
        apply_date_filter = bool(as_of_date and self.corpus == "law")
        excluded_future_ids: set[int] = set()
        excluded_expired_ids: set[int] = set()
        for token in query_tokens:
            postings = self.term_postings.get(token)
            if not postings:
                continue
            document_frequency = len(postings)
            inverse_document_frequency = math.log(1.0 + (total - document_frequency + 0.5) / (document_frequency + 0.5))
            for doc_id, term_frequency in postings.items():
                if apply_date_filter:
                    if doc_id in excluded_future_ids or doc_id in excluded_expired_ids:
                        continue
                    doc = self.documents[doc_id]
                    ok, status = is_in_force_on(doc.get("effective_date"), doc.get("expiry_date"), as_of_date)
                    if not ok:
                        if status == "future":
                            excluded_future_ids.add(doc_id)
                        else:
                            excluded_expired_ids.add(doc_id)
                        continue
                length_norm = 1.2 * (1.0 - 0.75 + 0.75 * self.lengths[doc_id] / max(1.0, self.average_length))
                scores[doc_id] = scores.get(doc_id, 0.0) + inverse_document_frequency * (
                    term_frequency * 2.2 / (term_frequency + length_norm)
                )
        if temporal_stats is not None and apply_date_filter:
            temporal_stats["bm25_excluded_future"] = temporal_stats.get("bm25_excluded_future", 0) + len(excluded_future_ids)
            temporal_stats["bm25_excluded_expired"] = temporal_stats.get("bm25_excluded_expired", 0) + len(excluded_expired_ids)
        hits: list[dict[str, Any]] = []
        for score, doc_id in heapq.nlargest(max(1, topk), ((score, doc_id) for doc_id, score in scores.items())):
            source = dict(self.documents[doc_id])
            source.setdefault("corpus", self.corpus)
            hits.append({"_id": source.get("chunk_id", str(doc_id)), "_score": float(score), "_source": source})
        return hits


class Qwen37APIEmbedder:
    """DashScope OpenAI-compatible Qwen3.7 query encoder with an in-process cache."""

    def __init__(self) -> None:
        self.model = os.getenv("QWEN37_EMBEDDING_MODEL", "qwen3.7-text-embedding")
        self.dimensions = int(os.getenv("QWEN37_EMBEDDING_DIM", "1024"))
        self.batch_size = int(os.getenv("QWEN37_EMBEDDING_BATCH", "20"))
        self.connect_timeout = float(os.getenv("QWEN37_EMBEDDING_CONNECT_TIMEOUT", "5"))
        self.read_timeout = float(os.getenv("QWEN37_EMBEDDING_READ_TIMEOUT", os.getenv("QWEN37_EMBEDDING_TIMEOUT", "30")))
        self.max_retries = max(0, int(os.getenv("QWEN37_EMBEDDING_MAX_RETRIES", "1")))
        self.trust_env = os.getenv("QWEN37_TRUST_ENV", "false").strip().lower() in {"1", "true", "yes"}
        self.verify_ssl = os.getenv("QWEN37_VERIFY_SSL", "true").strip().lower() in {"1", "true", "yes"}
        if not self.verify_ssl:
            requests.packages.urllib3.disable_warnings()  # type: ignore[attr-defined]
        self.api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
        if not self.api_key:
            raise RuntimeError("DASHSCOPE_API_KEY is missing; Qwen3.7 query encoding cannot start")
        base_url = os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").rstrip("/")
        self.endpoint = f"{base_url}/embeddings"
        self.http = requests.Session()
        # The workstation's inherited proxy/network settings caused requests to
        # hang while curl and a direct session completed normally. Direct access
        # is the safe default; set QWEN37_TRUST_ENV=true on proxy-only hosts.
        self.http.trust_env = self.trust_env
        self.cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_max = max(64, int(os.getenv("QWEN37_EMBED_CACHE_MAX", "1024")))
        self._cache_lock = threading.Lock()
        law_default = WORKSPACE_ROOT / "data" / "indexes" / "law_qwen37_api_latest"
        cases_default = WORKSPACE_ROOT / "data" / "indexes" / "cases_qwen37_api_latest"
        self.law_index = Qwen37FaissIndex(_resolve_path(os.getenv("QWEN37_LAW_INDEX_DIR", ""), law_default), "law")
        self.case_index = Qwen37FaissIndex(_resolve_path(os.getenv("QWEN37_CASE_INDEX_DIR", ""), cases_default), "case")
        self._local_bm25: LocalBM25Index | None = None
        self._local_case_bm25: LocalBM25Index | None = None
        self._local_bm25_lock = threading.Lock()
        if self.law_index.dim != self.dimensions or self.case_index.dim != self.dimensions:
            raise RuntimeError(
                "Qwen3.7 configured dimension does not match the offline index: "
                f"configured={self.dimensions}, law={self.law_index.dim}, cases={self.case_index.dim}"
            )

    @property
    def local_bm25(self) -> LocalBM25Index:
        if self._local_bm25 is None:
            with self._local_bm25_lock:
                if self._local_bm25 is None:
                    self._local_bm25 = LocalBM25Index(self.law_index.metadata)
        return self._local_bm25

    @property
    def local_case_bm25(self) -> LocalBM25Index:
        """Build a separate lexical index for case chunks when ES is absent."""
        if self._local_case_bm25 is None:
            with self._local_bm25_lock:
                if self._local_case_bm25 is None:
                    self._local_case_bm25 = LocalBM25Index(self.case_index.metadata, corpus="case")
        return self._local_case_bm25

    def _embed_batch(self, texts: list[str]) -> np.ndarray:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self.http.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json={"model": self.model, "input": texts, "dimensions": self.dimensions},
                    timeout=(self.connect_timeout, self.read_timeout),
                    verify=self.verify_ssl,
                )
                response.raise_for_status()
                break
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_error = exc
                if attempt >= self.max_retries:
                    raise RuntimeError(
                        f"Qwen3.7 embedding request failed after {attempt + 1} attempt(s): {exc}"
                    ) from exc
                time.sleep(0.25 * (attempt + 1))
        else:  # pragma: no cover - the loop either breaks or raises above
            raise RuntimeError(f"Qwen3.7 embedding request failed: {last_error}")
        payload = response.json()
        rows = sorted(payload.get("data") or [], key=lambda item: int(item.get("index", 0)))
        if len(rows) != len(texts):
            raise RuntimeError(f"Qwen3.7 embedding returned {len(rows)} vectors for {len(texts)} inputs")
        vectors = np.asarray([row["embedding"] for row in rows], dtype="float32")
        if vectors.ndim != 2 or vectors.shape[1] != self.dimensions:
            raise RuntimeError(f"Unexpected Qwen3.7 embedding shape: {vectors.shape}")
        return vectors

    def encode(self, texts: str | list[str], normalize_embeddings: bool = True) -> np.ndarray:
        single = isinstance(texts, str)
        values = [texts] if single else [str(value) for value in texts]
        result: list[np.ndarray | None] = [None] * len(values)
        pending: list[tuple[int, str, str]] = []
        for index, value in enumerate(values):
            key = hashlib.sha256(value.encode("utf-8")).hexdigest()
            with self._cache_lock:
                cached = self.cache.get(key)
                if cached is not None:
                    self.cache.move_to_end(key)
                    result[index] = cached.copy()
                    continue
            pending.append((index, key, value))
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start : start + self.batch_size]
            vectors = self._embed_batch([item[2] for item in batch])
            for (index, key, _), vector in zip(batch, vectors):
                if normalize_embeddings:
                    norm = np.linalg.norm(vector)
                    if norm:
                        vector = vector / norm
                stored = vector.astype("float32")
                with self._cache_lock:
                    self.cache[key] = stored
                    self.cache.move_to_end(key)
                    while len(self.cache) > self._cache_max:
                        self.cache.popitem(last=False)
                result[index] = stored.copy()
        matrix = np.asarray([value for value in result if value is not None], dtype="float32")
        return matrix[0] if single else matrix


def retrieve(
    es: Elasticsearch | None,
    model: Qwen37APIEmbedder,
    query: str,
    include_dense: bool = True,
    *,
    as_of_date: str | None = None,
    temporal_stats: dict[str, int] | None = None,
) -> tuple[list[dict], list[dict]]:
    topk = int(os.getenv("BM25_TOPK", "10"))
    if es is not None:
        try:
            fetch_size = topk * 5 if as_of_date else topk
            raw_hits = es.search(
                index=os.getenv("ES_BM25_INDEX", "law_bm25_latest"),
                size=fetch_size,
                query={"multi_match": {"query": query, "fields": ["title^1.5", "text"]}},
            )["hits"]["hits"]
            if as_of_date:
                bm25 = []
                for h in raw_hits:
                    src = h.get("_source") or {}
                    ok, status = is_in_force_on(src.get("effective_date"), src.get("expiry_date"), as_of_date)
                    if ok:
                        bm25.append(h)
                        if len(bm25) >= topk:
                            break
                    elif temporal_stats is not None:
                        key = "bm25_excluded_future" if status == "future" else "bm25_excluded_expired"
                        temporal_stats[key] = temporal_stats.get(key, 0) + 1
            else:
                bm25 = raw_hits
        except (NotFoundError, ESConnectionError, ConnectionTimeout):
            bm25 = (
                model.local_bm25.search(query, topk, as_of_date=as_of_date, temporal_stats=temporal_stats)
                if as_of_date
                else model.local_bm25.search(query, topk)
            )
    else:
        bm25 = (
            model.local_bm25.search(query, topk, as_of_date=as_of_date, temporal_stats=temporal_stats)
            if as_of_date
            else model.local_bm25.search(query, topk)
        )
    if not include_dense:
        return bm25, []
    vector = model.encode(query, normalize_embeddings=True)
    law_topk = int(os.getenv("QWEN37_LAW_TOPK", "10"))
    dense = (
        model.law_index.search(vector, law_topk, as_of_date=as_of_date, temporal_stats=temporal_stats)
        if as_of_date
        else model.law_index.search(vector, law_topk)
    )
    return bm25, dense


def retrieve_cases(model: Qwen37APIEmbedder, query: str) -> list[dict]:
    vector = model.encode(query, normalize_embeddings=True)
    return model.case_index.search(vector, int(os.getenv("QWEN37_CASE_TOPK", "8")))


def retrieve_case_bm25(es: Elasticsearch | None, model: Qwen37APIEmbedder, query: str) -> list[dict]:
    """Retrieve case chunks lexically from ES or the aligned local fallback."""
    topk = int(os.getenv("CASE_BM25_TOPK", os.getenv("BM25_TOPK", "10")))
    if es is not None:
        try:
            return es.search(
                index=os.getenv("ES_CASE_BM25_INDEX", "case_bm25_latest"),
                size=topk,
                query={"multi_match": {"query": query, "fields": ["title^1.5", "text"]}},
            )["hits"]["hits"]
        except (NotFoundError, ESConnectionError, ConnectionTimeout):
            # A deployment may have Elasticsearch running before the case index
            # is built. Keep the demo usable and deterministic by falling back
            # to the aligned local case metadata rather than failing the whole
            # request; the index-build script can be run later without code
            # changes.
            pass
    return model.local_case_bm25.search(query, topk)


def retrieve_cases_hybrid(
    es: Elasticsearch | None, model: Qwen37APIEmbedder, query: str, include_dense: bool = True
) -> tuple[list[dict], list[dict]]:
    """Return (case BM25 hits, case dense hits) using the same query encoder."""
    case_bm25 = retrieve_case_bm25(es, model, query)
    case_dense = retrieve_cases(model, query) if include_dense else []
    return case_bm25, case_dense


def retrieve_evidence(
    es: Elasticsearch | None,
    model: Qwen37APIEmbedder,
    query: str,
    *,
    include_dense: bool = True,
    include_bm25: bool = True,
    include_cases: bool = True,
    as_of_date: str | None = None,
) -> tuple[list[dict], list[dict], list[dict], list[dict], dict[str, float]]:
    """Overlap lexical work with one shared query encoding; time each branch.

    Timings overlap and must not be added to compute wall-clock retrieval time.
    No embedding request or case lookup is submitted when its route is disabled.
    """
    timings: dict[str, Any] = {}
    degraded: dict[str, str] = {}
    temporal_stats: dict[str, int] = {}
    lexical_timeout = float(os.getenv("LEXICAL_TIMEOUT_SECONDS", "8"))
    dense_timeout = float(os.getenv("DENSE_TIMEOUT_SECONDS", "15"))

    def measured(name, function):
        started = time.perf_counter()
        value = function()
        return value, time.perf_counter() - started

    law_bm25, law_dense, case_bm25, case_dense = [], [], [], []
    had_timeout = False
    pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="single-retrieval")
    try:
        jobs = {}
        if include_bm25:
            jobs["law_bm25"] = (
                lexical_timeout,
                pool.submit(
                    measured,
                    "law_bm25",
                    lambda: retrieve(
                        es, model, query, include_dense=False, as_of_date=as_of_date, temporal_stats=temporal_stats
                    )[0],
                ),
            )
            if include_cases:
                jobs["case_bm25"] = (lexical_timeout, pool.submit(measured, "case_bm25", lambda: retrieve_case_bm25(es, model, query)))
        if include_dense:
            jobs["query_embedding"] = (dense_timeout, pool.submit(measured, "query_embedding", lambda: model.encode(query, normalize_embeddings=True)))
        values: dict[str, Any] = {}
        for name, (timeout_s, future) in jobs.items():
            try:
                values[name], elapsed = future.result(timeout=timeout_s)
                timings[name] = round(elapsed, 4)
            except FutureTimeoutError:
                had_timeout = True
                degraded[name] = f"timeout>{timeout_s}s"
                timings[name] = round(timeout_s, 4)
            except Exception as exc:
                degraded[name] = str(exc)[:180]
                timings[name] = 0.0
    finally:
        # Never block the request waiting for an already timed-out slow branch.
        pool.shutdown(wait=not had_timeout, cancel_futures=had_timeout)
    law_bm25 = values.get("law_bm25", [])
    case_bm25 = values.get("case_bm25", [])
    if include_dense and "query_embedding" in values:
        vector = values["query_embedding"]
        try:
            law_topk = int(os.getenv("QWEN37_LAW_TOPK", "10"))
            law_dense, elapsed = measured(
                "law_dense",
                lambda: (
                    model.law_index.search(vector, law_topk, as_of_date=as_of_date, temporal_stats=temporal_stats)
                    if as_of_date
                    else model.law_index.search(vector, law_topk)
                ),
            )
            timings["law_dense"] = round(elapsed, 4)
        except Exception as exc:
            degraded["law_dense"] = str(exc)[:180]
        if include_cases:
            try:
                case_dense, elapsed = measured("case_dense", lambda: model.case_index.search(vector, int(os.getenv("QWEN37_CASE_TOPK", "8"))))
                timings["case_dense"] = round(elapsed, 4)
            except Exception as exc:
                degraded["case_dense"] = str(exc)[:180]
    if degraded:
        timings["degraded_branches"] = degraded
    if as_of_date:
        timings["temporal_prefilter"] = {"as_of_date": as_of_date, **temporal_stats}
    return law_bm25, law_dense, case_bm25, case_dense, timings


_EXPLICIT_STATUTE_QUERY_RE = re.compile(r"(?:《[^《》]{2,30}》|第[零〇一二两三四五六七八九十百千0-9]+条)")


def resolve_rrf_weights(
    query: str = "",
    *,
    bm25_weight: float | None = None,
    dense_weight: float = 1.0,
) -> tuple[float, float]:
    """Return adaptive (bm25_weight, dense_weight) tuned on STARD 200 & LexRAG 200.

    Colloquial legal queries favor Qwen3.7 dense (0.20 : 1.0) so lexical noise does
    not push exact semantic hits out of Top-1; queries citing explicit statute names
    or article numbers boost BM25 to 0.85 : 1.0 for exact lexical precision.
    """
    if bm25_weight is not None:
        return max(0.0, float(bm25_weight)), max(0.0, float(dense_weight))
    default_lexical = float(os.getenv("RRF_BM25_WEIGHT", "0.20"))
    explicit_lexical = float(os.getenv("RRF_BM25_EXPLICIT_WEIGHT", "0.85"))
    lexical_w = explicit_lexical if _EXPLICIT_STATUTE_QUERY_RE.search(str(query or "")) else default_lexical
    return lexical_w, float(dense_weight)


def apply_hierarchy_diversity_cap(
    candidates: list[dict],
    *,
    query: str = "",
    max_per_ji: int = 2,
    top_window: int = 5,
) -> list[dict]:
    """Prevent any single judicial interpretation (hierarchy_rank >= 4) from crowding out
    parent Basic Laws within the Top-K ranking window unless explicitly named in the query.

    Deferred 3rd+ clauses from the same judicial interpretation are placed cleanly right
    after ``top_window`` (never deleted), preserving Top-10 recall while protecting Top-5.
    """
    if max_per_ji <= 0 or top_window <= 0 or len(candidates) <= max_per_ji:
        return candidates
    clean_q = re.sub(r"\s+", "", str(query or ""))
    head: list[dict] = []
    deferred: list[dict] = []
    ji_counts: dict[str, int] = {}
    idx = 0
    while idx < len(candidates) and len(head) < top_window:
        item = candidates[idx]
        idx += 1
        corpus = str(item.get("corpus") or "law")
        law_name = str(item.get("law_name") or "").strip()
        try:
            hr = int(item.get("hierarchy_rank") or 0)
        except (TypeError, ValueError):
            hr = 0
        is_ji = corpus == "law" and (hr >= 4 or "解释" in law_name or "若干规定" in law_name)
        explicitly_asked = bool(law_name) and (law_name in clean_q or (len(law_name) >= 6 and law_name[-6:] in clean_q))
        if is_ji and law_name and not explicitly_asked:
            cnt = ji_counts.get(law_name, 0)
            if cnt >= max_per_ji:
                deferred.append(item)
                continue
            ji_counts[law_name] = cnt + 1
        head.append(item)
    return head + deferred + candidates[idx:]


def rrf_candidates(
    bm25: list[dict],
    dense: list[dict],
    case_dense: list[dict] | None = None,
    rrf_k: int = 60,
    *,
    case_bm25: list[dict] | None = None,
    query: str = "",
    bm25_weight: float | None = None,
    dense_weight: float = 1.0,
    max_per_ji: int | None = None,
) -> list[dict]:
    combined: dict[str, dict] = {}
    lexical_w, semantic_w = resolve_rrf_weights(query, bm25_weight=bm25_weight, dense_weight=dense_weight)
    streams = (
        ("bm25", bm25, lexical_w),
        ("qwen37", dense, semantic_w),
        ("case_bm25", case_bm25 or [], lexical_w),
        ("case_qwen37", case_dense or [], semantic_w),
    )
    for source_name, hits, weight in streams:
        if weight <= 0:
            continue
        for rank, hit in enumerate(hits, start=1):
            source = hit.get("_source", {})
            key = source.get("chunk_id") or hit.get("_id")
            item = combined.setdefault(
                key,
                {
                    "chunk_id": key,
                    "title": source.get("title", ""),
                    "text": source.get("text", ""),
                    "corpus": source.get("corpus") or ("case" if source_name.startswith("case_") else "law"),
                    "ranks": {},
                    "rrf": 0.0,
                },
            )
            item["ranks"][source_name] = rank
            item["rrf"] += weight / (rrf_k + rank)
            # Preserve article/case identity through fusion so callers can
            # group chunks, render citations, and evaluate parent-level hits.
            for field in (
                "parent_id", "article_ids", "article_number", "article_display",
                "law_id", "law_name", "law_code", "law_group", "rel_path", "path", "status",
                "hierarchy_rank", "effective_date", "expiry_date", "valid_from", "valid_to",
                "is_active", "version_uri", "legacy_family", "is_transitional_rule",
                "superseded_by_uri", "transitional_uris", "amendment_note",
                "temporal_slice_status", "temporal_window", "temporal_anchor_date",
                "relation_type", "expanded_from", "applicability",
                "is_procedural", "norm_slot_id", "version_id", "temporal_status",
                "parent_law_key", "case_id", "section_parent_id", "chunk_type",
                "case_type", "section", "summary_type", "source",
            ):
                value = source.get(field)
                if value is not None and value != "":
                    item.setdefault(field, value)
            if source_name.startswith("case_"):
                item["corpus"] = "case"
    ranked = sorted(combined.values(), key=lambda item: item["rrf"], reverse=True)
    cap = int(os.getenv("RRF_MAX_PER_JI", "2")) if max_per_ji is None else int(max_per_ji)
    if cap > 0:
        ranked = apply_hierarchy_diversity_cap(ranked, query=query, max_per_ji=cap, top_window=5)
    return ranked


_OVERREACH_RELATION_RULES: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "婚姻关系越界",
        re.compile(r"(?:婚姻关系|夫妻共同财产|夫妻共同债务|离婚财产|离婚纠纷|协议离婚|诉讼离婚)"),
        re.compile(r"(?:结婚|配偶|老公|老婆|丈夫|妻子|夫妻|离婚|婚姻|彩礼|婚前|婚后)"),
    ),
    (
        "家庭暴力越界",
        re.compile(r"(?:家庭暴力|反家庭暴力法|家暴)"),
        re.compile(r"(?:结婚|配偶|老公|老婆|丈夫|妻子|夫妻|家庭成员|共同生活|同居|父母|子女|家暴|家庭暴力)"),
    ),
    (
        "刑事定性越界",
        re.compile(r"(?:故意杀人罪|抢劫罪|强奸罪|合同诈骗罪|集资诈骗罪|职务侵占罪|挪用资金罪|刑事犯罪|追究刑事责任)"),
        re.compile(r"(?:犯罪|刑法|判刑|坐牢|刑事|立案|警察|报警|公安|持刀|杀|抢劫|强奸|诈骗|盗窃|重伤|轻伤|伤残|殴打|打了我|骗)"),
    ),
    (
        "破产与股东责任越界",
        re.compile(r"(?:破产清算|股东连带责任|刺破公司面纱|抽逃出资)"),
        re.compile(r"(?:公司|股东|破产|清算|法人|注册资本|出资|股权|实控人|老板跑路)"),
    ),
)


def filter_overreach_queries(
    anchor_query: str,
    sub_queries: list[str],
    *,
    context_text: str = "",
) -> tuple[list[str], list[dict[str, str]]]:
    """Block rewritten sub-queries that hallucinate high-stakes legal relations absent from source."""
    source_scope = f"{anchor_query} {context_text}"
    kept: list[str] = []
    blocked: list[dict[str, str]] = []
    for raw in sub_queries:
        cand = str(raw or "").strip()
        if not cand:
            continue
        violated_rule = ""
        for rule_name, overreach_re, prerequisite_re in _OVERREACH_RELATION_RULES:
            if overreach_re.search(cand) and not prerequisite_re.search(source_scope):
                violated_rule = rule_name
                break
        if violated_rule:
            blocked.append({"query": cand, "reason": violated_rule})
        else:
            kept.append(cand)
    return kept, blocked


def retrieve_multiple_queries(
    es,
    model,
    queries,
    *,
    include_dense,
    include_bm25,
    include_cases,
    query_weights: list[float] | None = None,
    drift_threshold: float | None = None,
    as_of_date: str | None = None,
):
    """Batch dense encoding and fuse each retrieval branch across query ranks with anchor weighting and cosine drift gating."""
    if len(queries) == 1:
        return retrieve_evidence(
            es,
            model,
            queries[0],
            include_dense=include_dense,
            include_bm25=include_bm25,
            include_cases=include_cases,
            as_of_date=as_of_date,
        )

    def measured(call):
        started = time.perf_counter()
        return call(), round(time.perf_counter() - started, 4)

    timings: dict[str, Any] = {}
    degraded: dict[str, str] = {}
    temporal_stats: dict[str, int] = {}
    temporal_stats_lock = threading.Lock()
    lexical_timeout = float(os.getenv("LEXICAL_TIMEOUT_SECONDS", "8"))
    dense_timeout = float(os.getenv("DENSE_TIMEOUT_SECONDS", "15"))
    default_exp_weight = float(os.getenv("MULTI_QUERY_EXPANSION_WEIGHT", "0.40"))
    eff_threshold = (
        float(drift_threshold)
        if drift_threshold is not None
        else float(os.getenv("REWRITE_DRIFT_COS_THRESHOLD", "0.35"))
    )
    if query_weights is not None and len(query_weights) == len(queries):
        effective_weights = [max(0.0, float(w)) for w in query_weights]
    else:
        effective_weights = [1.0] + [default_exp_weight] * (len(queries) - 1)

    branches: dict[str, list[tuple[int, list[dict]]]] = {
        name: [] for name in ("law_bm25", "law_dense", "case_bm25", "case_dense")
    }
    drift_filtered: list[dict[str, Any]] = []
    query_cosines: list[float] = [1.0] + [1.0] * (len(queries) - 1)
    had_timeout = False
    pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="query-retrieval")
    try:
        encoding = pool.submit(measured, lambda: model.encode(queries, normalize_embeddings=True)) if include_dense else None
        lexical_jobs = []
        if include_bm25:
            for q_idx, query in enumerate(queries):
                def _run_bm25(query=query):
                    local_stats: dict[str, int] = {}
                    res = retrieve(es, model, query, include_dense=False, as_of_date=as_of_date, temporal_stats=local_stats)[0]
                    if local_stats:
                        with temporal_stats_lock:
                            for k, v in local_stats.items():
                                temporal_stats[k] = temporal_stats.get(k, 0) + v
                    return res

                lexical_jobs.append((q_idx, "law_bm25", pool.submit(measured, _run_bm25)))
                if include_cases:
                    lexical_jobs.append((q_idx, "case_bm25", pool.submit(measured, lambda query=query: retrieve_case_bm25(es, model, query))))
        for q_idx, name, job in lexical_jobs:
            try:
                hits, duration = job.result(timeout=lexical_timeout)
                branches[name].append((q_idx, hits))
                timings[name] = round(timings.get(name, 0) + duration, 4)
            except FutureTimeoutError:
                had_timeout = True
                degraded[name] = f"timeout>{lexical_timeout}s"
            except Exception as exc:
                degraded[name] = str(exc)[:180]
        if encoding is not None:
            try:
                vectors, timings["query_embedding"] = encoding.result(timeout=dense_timeout)
                # Semantic cosine drift gate against index-0 anchor query (0ms, 0 extra API calls)
                if eff_threshold > 0 and len(vectors) == len(queries):
                    anchor_vec = np.asarray(vectors[0], dtype=np.float32).reshape(-1)
                    anchor_norm = float(np.linalg.norm(anchor_vec))
                    if anchor_norm > 0:
                        for q_idx in range(1, len(queries)):
                            sub_vec = np.asarray(vectors[q_idx], dtype=np.float32).reshape(-1)
                            sub_norm = float(np.linalg.norm(sub_vec))
                            sim = float(np.dot(anchor_vec, sub_vec) / (anchor_norm * sub_norm)) if sub_norm > 0 else 0.0
                            query_cosines[q_idx] = round(sim, 4)
                            if sim < eff_threshold:
                                effective_weights[q_idx] = 0.0
                                drift_filtered.append(
                                    {"query": queries[q_idx], "cosine": round(sim, 4), "threshold": eff_threshold, "action": "dropped"}
                                )
                indexes = [("law_dense", model.law_index, int(os.getenv("QWEN37_LAW_TOPK", "10")), True)]
                if include_cases:
                    indexes.append(("case_dense", model.case_index, int(os.getenv("QWEN37_CASE_TOPK", "8")), False))
                for name, index, top_k, is_law_idx in indexes:
                    try:
                        def _search_active(index=index, top_k=top_k, is_law_idx=is_law_idx):
                            out = []
                            for q_idx, vector in enumerate(vectors):
                                if effective_weights[q_idx] <= 0:
                                    continue
                                if is_law_idx and as_of_date:
                                    out.append((q_idx, index.search(vector, top_k, as_of_date=as_of_date, temporal_stats=temporal_stats)))
                                else:
                                    out.append((q_idx, index.search(vector, top_k)))
                            return out
                        branches[name], timings[name] = measured(_search_active)
                    except Exception as exc:
                        degraded[name] = str(exc)[:180]
            except FutureTimeoutError:
                had_timeout = True
                degraded["query_embedding"] = f"timeout>{dense_timeout}s"
            except Exception as exc:
                degraded["query_embedding"] = str(exc)[:180]
    finally:
        pool.shutdown(wait=not had_timeout, cancel_futures=had_timeout)
    if degraded:
        timings["degraded_branches"] = degraded
    if drift_filtered:
        timings["drift_filtered"] = drift_filtered
    if as_of_date:
        timings["temporal_prefilter"] = {"as_of_date": as_of_date, **temporal_stats}
    timings["query_cosines"] = query_cosines

    rrf_k = max(1, int(os.getenv("RRF_K", "60")))

    def merge(indexed_lists):
        combined = {}
        for q_idx, hits in indexed_lists:
            w = effective_weights[q_idx] if 0 <= q_idx < len(effective_weights) else 1.0
            if w <= 0:
                continue
            seen = set()
            for rank, hit in enumerate(hits, start=1):
                key = (hit.get("_source") or {}).get("chunk_id") or hit.get("_id")
                if not key or key in seen:
                    continue
                seen.add(key)
                entry, score = combined.get(key, (hit, 0.0))
                combined[key] = (entry, score + w / (rrf_k + rank))
        return [dict(hit, _score=score) for hit, score in sorted(combined.values(), key=lambda entry: -entry[1])]

    law, dense, cases, case_dense = (merge(lists) for lists in branches.values())
    return law, dense, cases, case_dense, timings
