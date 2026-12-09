"""In-memory Case Ruling-Rule Knowledge Graph (`case_graph.json`) integrated with LawReferenceGraph.

Implements 3 bounded, deterministic online paths with strict anti-noise guardrails:
1. Case -> Core Substantive Provision recovery (including verified legacy->Civil Code maps).
2. Substantive Provision + CauseTag gate -> Authoritative RulingRule attachment (max 2).
3. Contrastive same-tag / same-issue precedent discovery for `case_analysis`.

All expanded candidates are returned BEFORE reranking so `gte-rerank-v2` (or the active
reranker) makes the final relevance decision (Redline #3).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from server.law_graph import LawReferenceGraph, normalize_law_key, parse_article_number

_PROCEDURAL_KEYWORDS = (
    "民事诉讼法",
    "刑事诉讼法",
    "行政诉讼法",
    "诉讼费用交纳办法",
    "仲裁法",
    "人民调解法",
    "公证法",
    "律师法",
)
_DOMAIN_GENERIC_TAGS = {"民事", "刑事", "行政", "执行", "其他", "商事"}
_BROAD_CONTRASTIVE_TAGS = _DOMAIN_GENERIC_TAGS | {"违约", "侵权", "纠纷", "合同", "赔偿", "诉讼", "确认", "撤销"}


def _is_procedural_key(law_key: str) -> bool:
    clean = normalize_law_key(law_key)
    return any(kw in clean for kw in _PROCEDURAL_KEYWORDS)


def _extract_query_terms(question: str, analysis: dict[str, Any] | None = None) -> set[str]:
    parts = [str(question or "")]
    if isinstance(analysis, dict):
        for issue in analysis.get("legal_issues") or []:
            parts.append(str(issue or ""))
        if analysis.get("rewrite_query"):
            parts.append(str(analysis.get("rewrite_query") or ""))
    joined = " ".join(parts)
    tokens: set[str] = set()
    for chunk in re.findall(r"[\u4e00-\u9fff]{2,}", joined):
        tokens.add(chunk)
        for i in range(len(chunk) - 1):
            tokens.add(chunk[i : i + 2])
    return tokens


def _tag_overlap_score(tags: list[str], query_text: str, query_terms: set[str]) -> tuple[int, list[str]]:
    matched: list[str] = []
    score = 0
    for tag in tags:
        clean = str(tag or "").strip()
        if not clean or clean in _DOMAIN_GENERIC_TAGS or len(clean) < 2:
            continue
        if clean in query_text:
            matched.append(clean)
            score += 3
        else:
            tag_bigrams = {clean[i : i + 2] for i in range(len(clean) - 1)}
            common = tag_bigrams & query_terms
            if len(common) >= max(1, min(2, len(tag_bigrams))):
                matched.append(clean)
                score += len(common)
    return score, matched


class CaseRulingGraph:
    """In-memory inverted index over the 723-case Ruling-Rule Graph."""

    def __init__(self, cases: list[dict[str, Any]], *, stats: dict[str, Any] | None = None) -> None:
        self.cases = cases
        self.stats = stats or {"total_cases": len(cases)}
        self.case_by_id: dict[str, dict[str, Any]] = {}
        self.cases_by_provision: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        self.cases_by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.cases_by_issue: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for rec in cases:
            cid = str(rec.get("case_id") or "")
            if not cid:
                continue
            self.case_by_id[cid] = rec
            for tag in rec.get("tags") or []:
                t = str(tag).strip()
                if t and t not in _DOMAIN_GENERIC_TAGS:
                    self.cases_by_tag[t].append(rec)
            for iss in rec.get("issues") or []:
                iname = str((iss or {}).get("issue_name") or "").strip()
                if iname:
                    self.cases_by_issue[iname].append(rec)
            seen_ka: set[tuple[str, int]] = set()
            for prov in rec.get("core_provisions") or []:
                lk = normalize_law_key(prov.get("law_key") or "")
                an = parse_article_number(prov.get("article_number"))
                if not lk or not an or _is_procedural_key(lk):
                    continue
                if (lk, an) not in seen_ka:
                    seen_ka.add((lk, an))
                    self.cases_by_provision[(lk, an)].append(rec)

    @classmethod
    def from_file(cls, path: Path) -> "CaseRulingGraph | None":
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        cases = data.get("cases") if isinstance(data, dict) else []
        if not isinstance(cases, list) or not cases:
            return None
        return cls(cases, stats=data.get("stats") if isinstance(data, dict) else None)

    def expand_candidates(
        self,
        candidates: list[dict[str, Any]],
        *,
        question: str,
        analysis: dict[str, Any] | None = None,
        law_graph: LawReferenceGraph | None = None,
        include_cases: bool = True,
        max_laws_from_cases: int = 3,
        max_rules_from_laws: int = 2,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Expand candidate pool BEFORE reranking using Case<->Provision ruling-rule edges.

        Returns ``(added_candidates, edges)``.
        """
        if not candidates:
            return [], []

        seen_chunks: set[str] = {str(c.get("chunk_id") or "") for c in candidates if c.get("chunk_id")}
        seen_case_ids: set[str] = {
            str(c.get("case_id") or "") for c in candidates if c.get("corpus") == "case" and c.get("case_id")
        }
        seen_law_ka: set[tuple[str, int]] = set()
        for c in candidates:
            if c.get("corpus", "law") == "law":
                lk = normalize_law_key(c.get("law_name") or c.get("title") or "")
                an = parse_article_number(c.get("article_number") or c.get("article_display") or c.get("title"))
                if lk and an:
                    seen_law_ka.add((lk, an))

        added: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        # Path 1: Top retrieved Cases -> Core Substantive Provisions (via LawReferenceGraph)
        if law_graph is not None and max_laws_from_cases > 0:
            laws_added = 0
            seed_cases = [c for c in candidates[:12] if c.get("corpus") == "case" and c.get("case_id")][:4]
            for seed in seed_cases:
                if laws_added >= max_laws_from_cases:
                    break
                cid = str(seed.get("case_id") or "")
                node = self.case_by_id.get(cid)
                if not node:
                    continue
                for prov in node.get("core_provisions") or []:
                    if laws_added >= max_laws_from_cases:
                        break
                    lk = normalize_law_key(prov.get("law_key") or "")
                    an = parse_article_number(prov.get("article_number"))
                    if not lk or not an or _is_procedural_key(lk) or (lk, an) in seen_law_ka:
                        continue
                    target = law_graph.lookup(lk, an)
                    if target is None:
                        continue
                    t_cid = str(target.get("chunk_id") or "")
                    if t_cid and t_cid in seen_chunks:
                        continue
                    seen_law_ka.add((lk, an))
                    if t_cid:
                        seen_chunks.add(t_cid)
                    legacy_note = str(prov.get("mapped_from_legacy") or "")
                    rel = "案例核心法条反补(新旧法映射)" if legacy_note else "案例核心法条反补"
                    added.append(
                        {
                            **target,
                            "corpus": "law",
                            "expanded_from": node["title"],
                            "relation_type": rel,
                            "raw_ref": legacy_note or f"{lk}第{an}条",
                            "ranks": {"case_graph": laws_added + 1},
                            "rrf": max(0.008, float(seed.get("rrf") or 0.01) * 0.75),
                        }
                    )
                    edges.append(
                        {
                            "direction": "case_to_law",
                            "from_title": node["title"],
                            "from_case_id": cid,
                            "to_title": str(target.get("title") or f"{lk}第{an}条"),
                            "to_chunk_id": t_cid,
                            "relation_type": rel,
                            "legacy_ref": legacy_note,
                        }
                    )
                    laws_added += 1

        # Path 2: Top Substantive Provisions + CauseTag gate -> Authoritative RulingRule
        if include_cases and max_rules_from_laws > 0:
            query_text = " ".join(
                [str(question or "")]
                + [str(x) for x in ((analysis or {}).get("legal_issues") or [])]
                + [str((analysis or {}).get("rewrite_query") or "")]
            )
            query_terms = _extract_query_terms(question, analysis)
            scored_rules: list[tuple[int, int, dict[str, Any], dict[str, Any], list[str]]] = []
            seed_laws = [c for c in candidates[:10] if c.get("corpus", "law") == "law"][:5]

            for seed_law in seed_laws:
                lk = normalize_law_key(seed_law.get("law_name") or seed_law.get("title") or "")
                an = parse_article_number(seed_law.get("article_number") or seed_law.get("article_display") or seed_law.get("title"))
                if not lk or not an or _is_procedural_key(lk):
                    continue
                linked_cases = self.cases_by_provision.get((lk, an)) or []
                for case_node in linked_cases:
                    cid = case_node["case_id"]
                    if cid in seen_case_ids:
                        continue
                    rules = case_node.get("ruling_rules") or []
                    if not rules:
                        continue
                    overlap_score, matched_tags = _tag_overlap_score(
                        case_node.get("tags") or [], query_text, query_terms
                    )
                    # Redline #2: strict CauseTag / keyword overlap gate
                    if overlap_score <= 0:
                        continue
                    guiding_bonus = 2 if case_node.get("case_type") == "guiding" else 0
                    scored_rules.append((overlap_score + guiding_bonus, overlap_score, seed_law, case_node, matched_tags))

            scored_rules.sort(key=lambda row: (row[0], row[1]), reverse=True)
            rules_added = 0
            for _, _, seed_law, case_node, matched_tags in scored_rules:
                if rules_added >= max_rules_from_laws:
                    break
                cid = case_node["case_id"]
                if cid in seen_case_ids:
                    continue
                seen_case_ids.add(cid)
                primary_rule = case_node["ruling_rules"][0]
                rule_cid = str(primary_rule.get("chunk_id") or (case_node.get("bound_chunks") or {}).get("summary") or f"rule-{cid}")
                if rule_cid in seen_chunks:
                    continue
                seen_chunks.add(rule_cid)
                law_title = str(seed_law.get("title") or seed_law.get("law_name") or "源法条")
                tags_str = "、".join(matched_tags[:3])
                issue_info = (case_node.get("issues") or [{}])[0]
                text = (
                    f"【最高法{'指导性案例' if case_node.get('case_type') == 'guiding' else '公报案例'}·裁判要点】"
                    f"{primary_rule['text']}"
                )
                added.append(
                    {
                        "chunk_id": rule_cid,
                        "case_id": cid,
                        "parent_id": cid,
                        "corpus": "case",
                        "case_type": "指导性案例" if case_node.get("case_type") == "guiding" else "公报案例",
                        "chunk_type": "ruling_rule",
                        "section": "gist",
                        "title": case_node["title"],
                        "text": text,
                        "expanded_from": law_title,
                        "relation_type": "法条裁判要点挂载",
                        "raw_ref": f"案由闸门:{tags_str}",
                        "court_stance": case_node.get("stance", ""),
                        "issue_name": issue_info.get("issue_name", ""),
                        "ranks": {"case_graph_rule": rules_added + 1},
                        "rrf": max(0.008, float(seed_law.get("rrf") or 0.01) * 0.72),
                    }
                )
                edges.append(
                    {
                        "direction": "law_to_ruling_rule",
                        "from_title": law_title,
                        "to_title": case_node["title"],
                        "to_case_id": cid,
                        "to_chunk_id": rule_cid,
                        "relation_type": "法条裁判要点挂载",
                        "matched_tags": matched_tags[:4],
                        "stance": case_node.get("stance", ""),
                    }
                )
                rules_added += 1

        return added, edges

    def find_contrastive_cases(
        self,
        case_contexts: list[dict[str, Any]],
        *,
        max_extra: int = 2,
    ) -> list[dict[str, Any]]:
        """Path 3: Find same-tag/same-issue cases with complementary stance for precedent analysis."""
        seen = {str(c.get("case_id") or "") for c in case_contexts if c.get("case_id")}
        extras: list[dict[str, Any]] = []
        for ctx in case_contexts[:3]:
            cid = str(ctx.get("case_id") or "")
            node = self.case_by_id.get(cid)
            if not node:
                continue
            my_stance = str(node.get("stance") or "")
            candidate_pool: list[dict[str, Any]] = []
            specific_tags = {t for t in (node.get("tags") or []) if t not in _BROAD_CONTRASTIVE_TAGS}
            for tag in specific_tags:
                candidate_pool.extend(self.cases_by_tag.get(tag) or [])
            for other in candidate_pool:
                oid = other["case_id"]
                if oid in seen or not other.get("ruling_rules"):
                    continue
                shared_specific = sorted(specific_tags & set(other.get("tags") or []))
                if not shared_specific:
                    continue
                if other.get("stance") and other.get("stance") != my_stance:
                    seen.add(oid)
                    extras.append(
                        {
                            "case_id": oid,
                            "title": other["title"],
                            "case_type": "指导性案例" if other.get("case_type") == "guiding" else "公报案例",
                            "stance": other.get("stance", ""),
                            "ruling_rule": other["ruling_rules"][0]["text"][:260],
                            "shared_tags": shared_specific,
                        }
                    )
                    if len(extras) >= max_extra:
                        return extras
        return extras
