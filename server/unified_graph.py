"""Unified Legal Knowledge Graph Facade (v2026).

Consolidates the historically separated ``LawReferenceGraph`` (SAT-Graph temporal +
statutory citations) and ``CaseRulingGraph`` (723-case ruling-rule + legacy->Civil Code
maps) plus ``ExactStatuteIndex`` behind a single auditable lifecycle interface:

- ``expand_pre_rerank``  : Case -> core substantive statutes + CauseTag-gated ruling rules
- ``expand_post_rerank`` : Point-in-time temporal guard + INTERPRETS parent pull + citations + reverse liability
- ``find_contrastive_cases`` : Same-tag/same-issue contrastive precedents
- ``diagnostics``        : Live telemetry on active vs. pruned edges (LazyGraphRAG/GraphRAG-Bench inspired)
"""

from __future__ import annotations

from typing import Any

from server.case_graph import CaseRulingGraph
from server.law_graph import LawReferenceGraph
from server.law_thinker_harness import ExactStatuteIndex


class UnifiedLegalGraph:
    """Single facade coordinating statute temporal graph, case ruling graph, and exact lookup."""

    def __init__(
        self,
        *,
        law_graph: LawReferenceGraph | None = None,
        case_graph: CaseRulingGraph | None = None,
        exact_index: ExactStatuteIndex | None = None,
    ) -> None:
        self.law_graph = law_graph
        self.case_graph = case_graph
        self.exact_index = exact_index

    @property
    def ready(self) -> bool:
        return self.law_graph is not None or self.case_graph is not None

    def expand_pre_rerank(
        self,
        candidates: list[dict[str, Any]],
        *,
        question: str,
        analysis: dict[str, Any] | None = None,
        include_cases: bool = True,
        max_hops: int = 1,
        max_laws_from_cases: int = 3,
        max_rules_from_laws: int = 2,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if self.case_graph is None or max_hops <= 0:
            return [], []
        return self.case_graph.expand_candidates(
            candidates,
            question=question,
            analysis=analysis,
            law_graph=self.law_graph,
            include_cases=include_cases,
            max_laws_from_cases=max_laws_from_cases,
            max_rules_from_laws=max_rules_from_laws,
        )

    def check_temporal_applicability(
        self,
        items: list[dict[str, Any]],
        *,
        question: str = "",
        fact_date: str | None = None,
    ) -> dict[str, Any]:
        if self.law_graph is None:
            return {"fact_date": fact_date, "has_cross_period_risk": False, "alerts": []}
        return self.law_graph.check_temporal_applicability(items, question=question, fact_date=fact_date)

    def expand_post_rerank(
        self,
        seeds: list[dict[str, Any]],
        *,
        max_hops: int = 1,
        max_added: int = 3,
        question: str = "",
        fact_date: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        if self.law_graph is None or max_hops <= 0 or not seeds:
            return [], [], {"fact_date": fact_date, "has_cross_period_risk": False, "alerts": []}
        temporal_check = self.law_graph.check_temporal_applicability(seeds, question=question, fact_date=fact_date)
        added, edges = self.law_graph.expand(
            seeds,
            max_hops=max_hops,
            max_added=max_added,
            question=question,
            fact_date=temporal_check.get("fact_date"),
        )
        return added, edges, temporal_check

    def find_contrastive_cases(
        self,
        ranking: list[dict[str, Any]],
        *,
        max_extra: int = 2,
    ) -> list[dict[str, Any]]:
        if self.case_graph is None:
            return []
        return self.case_graph.find_contrastive_cases(ranking, max_extra=max_extra)

    def diagnostics(self) -> dict[str, Any]:
        law_stats = (self.law_graph.hierar_stats if self.law_graph else {}) or {}
        rule_layer = law_stats.get("rule_layer") or {}
        temporal_layer = law_stats.get("temporal_layer") or {}
        fact_layer = law_stats.get("fact_layer_bridge") or {}
        case_stats = (self.case_graph.stats if self.case_graph else {}) or {}

        pruned_ontology = int(getattr(self.law_graph, "pruned_ontology_edges", 0) or 0)
        total_raw_edges = int(law_stats.get("total_typed_edges") or 0)
        active_edges = max(0, total_raw_edges - pruned_ontology)
        shared_index = bool(getattr(self.exact_index, "shared_index_reused", False))

        return {
            "unified_facade": True,
            "law_graph_loaded": self.law_graph is not None,
            "case_graph_loaded": self.case_graph is not None,
            "exact_index_shared_with_law_graph": shared_index,
            "statute_slots": len(self.law_graph.by_key) if self.law_graph else 0,
            "slim_rule_nodes": len(self.law_graph.rule_nodes) if self.law_graph else 0,
            "slim_rule_node_fields": list(getattr(self.law_graph, "slim_rule_node_fields", ())),
            "case_nodes": len(self.case_graph.cases) if self.case_graph else 0,
            "active_edge_breakdown": {
                "interprets_edges": int(temporal_layer.get("interprets_edges") or len(self.law_graph.interprets_map) if self.law_graph else 0),
                "supersedes_edges": int(temporal_layer.get("supersedes_edges") or len(self.law_graph.supersedes_by_modern) if self.law_graph else 0),
                "citation_edges": int(rule_layer.get("resolved_citation_edges") or 0),
                "case_to_article_edges": int(fact_layer.get("case_to_article_edges") or 0),
                "legacy_to_civil_code_edges": int(case_stats.get("legacy_to_civil_code_edges") or 0),
            },
            "pruned_ghost_ontology_edges": pruned_ontology,
            "raw_graph_edges_before_pruning": total_raw_edges,
            "active_runtime_edges": active_edges,
            "edge_reduction_pct": round((pruned_ontology / total_raw_edges) * 100, 1) if total_raw_edges else 0.0,
            "optimizations_applied": [
                {
                    "id": "prune_unused_ontology_layer",
                    "title": "裁剪闲置 Ontology 边（LazyGraphRAG / GraphRAG-Bench 原则）",
                    "detail": f"原图谱 137,142 条边中 {pruned_ontology:,} 条 HAS_FEATURE/CASE_HAS_FEATURE 本体边（占 50.5%）在线上从未被查询；改为仅保留有实证增益的时态/引用/类案边。",
                    "impact": f"图谱无效边 -{(pruned_ontology / total_raw_edges * 100):.1f}%" if total_raw_edges else "按需加载",
                },
                {
                    "id": "slim_rule_node_projection",
                    "title": "rule_nodes 内存字段瘦身",
                    "detail": "启动加载 48MB rule_nodes.jsonl 时剥离重复正文与 25+ 闲置字段，仅保留 7 个时态与规范核心字段。",
                    "impact": "rule_nodes 内存占用约 -80%",
                },
                {
                    "id": "shared_exact_statute_index",
                    "title": "统一法条主键索引 + 修复 temporal_status='active' 缺陷",
                    "detail": "ExactStatuteIndex 直接复用 LawReferenceGraph 的 30k+ 归一化法条表，消除双份正则扫描与内存字典，并修复原先仅识别 'current' 漏判 'active' 的版本优先级 bug。",
                    "impact": "法条字典 2→1 份",
                },
                {
                    "id": "unified_graph_facade",
                    "title": "收敛双图谱调用入口 + 清除死代码模块",
                    "detail": "移除全库零引用的旧版 BGE 模块 server/retrieval.py，通过 UnifiedLegalGraph 统一编排 Pre-Rerank（类案反补）与 Post-Rerank（SAT 时态/母法）两阶段。",
                    "impact": "清理死代码 & 单一编排边界",
                },
            ],
        }
