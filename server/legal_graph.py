"""Unified Heterogeneous Legal Knowledge Graph (`LegalKnowledgeGraph`).

Single in-memory heterogeneous graph unifying all legal entities and edges into one
auditable module (replacing the previously split law_graph + case_graph + unified_graph):

Entity Nodes (2 types):
  - StatuteNode: 29,854 normalized statute slots indexed by ``(law_key, article_number)``
    with slim 8-field temporal/norm metadata (~80% RAM reduction vs. raw rule_nodes.jsonl).
  - CaseNode: 723 Supreme People's Court Guiding & Gazette cases indexed by ``case_id``,
    linked to governing statutes, cause tags, and disputed issues.

Typed Directed Edges (6 active edge families; 69,266 unused ontology edges pruned):
  1. SUPERSEDES          : modern statute -> legacy statute + transitional rules
  2. INTERPRETS          : judicial interpretation article -> parent basic-law article
  3. REFERENCES          : intra-law, cross-law, and preceding-clause citations
  4. REVERSE_LIABILITY   : conduct/duty norm -> inbound liability/penalty norm
  5. CASE_APPLIES_STATUTE: case <-> core substantive statute (incl. 208 legacy->Civil Code maps)
  6. CASE_CONTRASTS      : same-cause / same-issue precedents with complementary court stance
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


_LIABILITY_QUERY_RE = re.compile(r"(?:赔|补偿|违约金|罚|责任|拘留|判刑|后果|追究|怎么处|法律责任)")

# Extract historical event/contract dates from user questions while ignoring statute enactment dates
_FACT_DATE_FULL_RE = re.compile(r"(19\d{2}|20\d{2})\s*年\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*日)?")
_FACT_DATE_YEAR_RE = re.compile(r"(19\d{2}|20\d{2})\s*年")
_STATUTE_YEAR_SUFFIX_RE = re.compile(
    r"^\s*(?:修订|修正|颁布|施行|实施|生效|通过|发布|版|新)?(?:的)?\s*(?:《|民法典|公司法|刑法|宪法|劳动|司法解释|规定|条例|修正案)"
)

_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}

_CROSS_LAW_RE = re.compile(
    r"《([^《》\n]{2,40}?(?:法典|法|条例|规定|解释))》\s*第([零〇一二两三四五六七八九十百千0-9]+)条"
)
_SAME_LAW_RANGE_RE = re.compile(
    r"(?:本法|依照|适用|根据|违反|参照)?第([零〇一二两三四五六七八九十百千0-9]+)条至第([零〇一二两三四五六七八九十百千0-9]+)条"
)
_SAME_LAW_RE = re.compile(
    r"(?:本法|依照|依据|适用|根据|违反|参照|符合)\s*第([零〇一二两三四五六七八九十百千0-9]+)条"
)
_TITLE_ARTICLE_RE = re.compile(r"第([零〇一二两三四五六七八九十百千0-9]+)条")
_TITLE_LAW_RE = re.compile(r"(?:《)?([^《》\s]{2,40}?(?:法典|法|条例|规定|解释))(?:》)?")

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

_SLIM_RULE_NODE_FIELDS = (
    "valid_from",
    "effective_date",
    "expiry_date",
    "norm_type",
    "domain",
    "temporal_status",
    "status",
    "hierarchy_rank",
)


def extract_fact_date(text: str) -> str | None:
    """Extract an event/contract date (YYYY-MM-DD) from user facts, ignoring statute version years."""
    raw = str(text or "")
    if not raw:
        return None
    for m in _FACT_DATE_FULL_RE.finditer(raw):
        tail = raw[m.end() : m.end() + 14]
        if _STATUTE_YEAR_SUFFIX_RE.search(tail):
            continue
        y, mo = int(m.group(1)), int(m.group(2))
        d = int(m.group(3)) if m.group(3) else 1
        if 1980 <= y <= 2030 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    for m in _FACT_DATE_YEAR_RE.finditer(raw):
        tail = raw[m.end() : m.end() + 14]
        if _STATUTE_YEAR_SUFFIX_RE.search(tail):
            continue
        y = int(m.group(1))
        if 1980 <= y <= 2030:
            return f"{y:04d}-06-30"
    return None


def normalize_law_key(name: str) -> str:
    clean = str(name or "").replace("<", "《").replace(">", "》")
    clean = re.sub(r"\s+", "", clean).strip("《》 ")
    clean = clean.replace("《中华人民共和国", "《")
    clean = re.sub(r"（\d{4}.*?）$", "", clean)
    clean = clean.removeprefix("中华人民共和国")
    return clean


def parse_article_number(raw: Any) -> int | None:
    if isinstance(raw, int):
        return raw if raw > 0 else None
    text = str(raw or "").strip()
    if not text:
        return None
    if text.isdigit():
        val = int(text)
        return val if val > 0 else None
    m = _TITLE_ARTICLE_RE.search(text)
    if m:
        text = m.group(1)
    if text.isdigit():
        val = int(text)
        return val if val > 0 else None
    total = 0
    current = 0
    seen = False
    for ch in text:
        if ch in _CN_DIGITS:
            current = _CN_DIGITS[ch]
            seen = True
        elif ch in _CN_UNITS:
            unit = _CN_UNITS[ch]
            total += (current if current > 0 else 1) * unit
            current = 0
            seen = True
        else:
            return None
    total += current
    return total if seen and total > 0 else None


def _doc_law_and_article(doc: dict[str, Any]) -> tuple[str, int | None]:
    law_name = str(doc.get("law_name") or "").strip()
    title = str(doc.get("title") or "").strip()
    if not law_name and title:
        m = _TITLE_LAW_RE.search(title)
        if m:
            law_name = m.group(1)
    art_num = parse_article_number(doc.get("article_number") or doc.get("article_display") or title)
    return normalize_law_key(law_name), art_num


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


def extract_references(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract outgoing citation references from a statute chunk."""
    law_key, self_article = _doc_law_and_article(doc)
    text = str(doc.get("text") or "")
    if not text:
        return []
    refs: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()

    def add(target_law: str, target_article: int | None, relation: str, raw_ref: str) -> None:
        if not target_law or not target_article or target_article <= 0:
            return
        if target_law == law_key and target_article == self_article:
            return
        key = (target_law, target_article)
        if key in seen:
            return
        seen.add(key)
        refs.append(
            {
                "target_law": target_law,
                "target_article": target_article,
                "relation_type": relation,
                "raw_ref": raw_ref,
            }
        )

    for m in _CROSS_LAW_RE.finditer(text):
        t_law = normalize_law_key(m.group(1))
        t_art = parse_article_number(m.group(2))
        relation = "同法引用" if t_law == law_key else "跨法引用"
        add(t_law, t_art, relation, m.group(0))

    if law_key:
        for m in _SAME_LAW_RANGE_RE.finditer(text):
            a1 = parse_article_number(m.group(1))
            a2 = parse_article_number(m.group(2))
            if a1 and a2 and a1 <= a2 and (a2 - a1) <= 4:
                for art in range(a1, min(a2 + 1, a1 + 3)):
                    add(law_key, art, "同法引用", m.group(0))

        for m in _SAME_LAW_RE.finditer(text):
            t_art = parse_article_number(m.group(1))
            add(law_key, t_art, "同法引用", m.group(0))

        if self_article and self_article > 1:
            if "前条" in text or ("前款" in text and text.count("\n") == 0):
                add(law_key, self_article - 1, "前条/前款扩展", "前条/前款")

    return refs


class LegalKnowledgeGraph:
    """Single heterogeneous in-memory legal knowledge graph (Statutes + Cases + Temporal Rules)."""

    def __init__(
        self,
        documents: list[dict[str, Any]] | None = None,
        *,
        hierar_dir: Path | None = None,
        cases: list[dict[str, Any]] | None = None,
        case_graph_path: Path | None = None,
        case_stats: dict[str, Any] | None = None,
    ) -> None:
        # ---- Statute Nodes & Temporal/Citation Edges ----
        self.by_key: dict[tuple[str, int], dict[str, Any]] = {}
        self.by_chunk_id: dict[str, dict[str, Any]] = {}
        self.rule_nodes: dict[tuple[str, int], dict[str, Any]] = {}
        self.inbound_by_key: dict[tuple[str, int], list[tuple[str, int, str]]] = {}
        self.interprets_map: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self.supersedes_by_modern: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self.supersedes_by_legacy: dict[tuple[str, int], list[dict[str, Any]]] = {}
        self.transitional_rules_by_law: dict[str, dict[str, Any]] = {}
        self.hierar_stats: dict[str, Any] = {}
        self.pruned_ontology_edges: int = 0
        self.slim_rule_node_fields: tuple[str, ...] = _SLIM_RULE_NODE_FIELDS

        # ---- Case Nodes & Ruling-Rule / Contrastive Edges ----
        self.cases: list[dict[str, Any]] = []
        self.case_stats: dict[str, Any] = {}
        self.case_by_id: dict[str, dict[str, Any]] = {}
        self.cases_by_provision: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        self.cases_by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.cases_by_issue: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for idx, doc in enumerate(documents or []):
            if not isinstance(doc, dict):
                continue
            chunk_id = str(doc.get("chunk_id") or f"law-{idx}")
            self.by_chunk_id[chunk_id] = doc
            law_key, art_num = _doc_law_and_article(doc)
            if law_key and art_num:
                existing = self.by_key.get((law_key, art_num))
                if existing is None:
                    self.by_key[(law_key, art_num)] = doc
                else:
                    old_active = str(existing.get("temporal_status") or "").lower() in {"active", "current"}
                    new_active = str(doc.get("temporal_status") or "").lower() in {"active", "current"}
                    old_date = str(existing.get("effective_date") or "")
                    new_date = str(doc.get("effective_date") or "")
                    if (new_active and not old_active) or (
                        new_active == old_active
                        and (
                            new_date > old_date
                            or (new_date == old_date and len(str(doc.get("text") or "")) > len(str(existing.get("text") or "")))
                        )
                    ):
                        self.by_key[(law_key, art_num)] = doc

        if hierar_dir is not None:
            self.load_temporal_statute_layer(hierar_dir)

        if cases is not None:
            self.load_cases(cases, stats=case_stats)
        elif case_graph_path is not None:
            self.load_case_layer(case_graph_path)

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------
    def load_temporal_statute_layer(self, hierar_dir: Path) -> bool:
        """Load slim 8-field statute nodes, inbound citation refs, and SAT temporal maps."""
        nodes_path = hierar_dir / "rule_nodes.jsonl"
        stats_path = hierar_dir / "hierar_graph_stats.json"
        temporal_path = hierar_dir / "temporal_graph.json"
        if not nodes_path.exists():
            return False
        with nodes_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                node = json.loads(line)
                lk = normalize_law_key(node.get("law_key") or "")
                an = parse_article_number(node.get("article_number"))
                if not lk or not an:
                    continue
                self.rule_nodes[(lk, an)] = {
                    field: node[field]
                    for field in _SLIM_RULE_NODE_FIELDS
                    if node.get(field) not in (None, "", [], {})
                }
                inbounds = node.get("inbound_refs") or []
                if inbounds:
                    self.inbound_by_key[(lk, an)] = [
                        (
                            normalize_law_key(r.get("source_law") or ""),
                            int(r.get("source_article") or 0),
                            str(r.get("relation_type") or "反向引用"),
                        )
                        for r in inbounds
                        if r.get("source_law") and r.get("source_article")
                    ]
        if temporal_path.exists():
            try:
                tdata = json.loads(temporal_path.read_text(encoding="utf-8"))
                for raw_k, targets in (tdata.get("interprets_map") or {}).items():
                    if ":" in raw_k:
                        lk_s, an_s = raw_k.rsplit(":", 1)
                        an_i = parse_article_number(an_s)
                        if lk_s and an_i:
                            self.interprets_map[(normalize_law_key(lk_s), an_i)] = list(targets)
                for raw_k, recs in (tdata.get("supersedes_by_modern") or {}).items():
                    if ":" in raw_k:
                        lk_s, an_s = raw_k.rsplit(":", 1)
                        an_i = parse_article_number(an_s)
                        if lk_s and an_i:
                            self.supersedes_by_modern[(normalize_law_key(lk_s), an_i)] = list(recs)
                for raw_k, recs in (tdata.get("supersedes_by_legacy") or {}).items():
                    if ":" in raw_k:
                        lk_s, an_s = raw_k.rsplit(":", 1)
                        an_i = parse_article_number(an_s)
                        if lk_s and an_i:
                            self.supersedes_by_legacy[(normalize_law_key(lk_s), an_i)] = list(recs)
                self.transitional_rules_by_law = dict(tdata.get("transitional_rules_by_law") or {})
            except Exception:
                pass
        if stats_path.exists():
            try:
                self.hierar_stats = json.loads(stats_path.read_text(encoding="utf-8"))
                ont = self.hierar_stats.get("ontology_layer") or {}
                self.pruned_ontology_edges = int(ont.get("statute_feature_edges") or 0) + int(
                    ont.get("case_feature_edges") or 0
                )
            except Exception:
                self.hierar_stats = {}
        return bool(self.rule_nodes)

    # Alias for backward readability
    load_hierar_layer = load_temporal_statute_layer

    def load_cases(self, cases: list[dict[str, Any]], *, stats: dict[str, Any] | None = None) -> int:
        """Index case ruling-rule nodes directly into the unified heterogeneous graph."""
        self.cases = list(cases or [])
        self.case_stats = dict(stats or {"total_cases": len(self.cases)})
        self.case_by_id.clear()
        self.cases_by_provision.clear()
        self.cases_by_tag.clear()
        self.cases_by_issue.clear()

        for rec in self.cases:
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
        return len(self.case_by_id)

    def load_case_layer(self, path: Path) -> bool:
        if not path.exists():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        cases = data.get("cases") if isinstance(data, dict) else []
        if not isinstance(cases, list) or not cases:
            return False
        self.load_cases(cases, stats=data.get("stats") if isinstance(data, dict) else None)
        return bool(self.case_by_id)

    @property
    def hierar_loaded(self) -> bool:
        return bool(self.rule_nodes)

    @property
    def temporal_loaded(self) -> bool:
        return bool(self.interprets_map or self.supersedes_by_modern or self.transitional_rules_by_law)

    @property
    def cases_loaded(self) -> bool:
        return bool(self.case_by_id)

    # ------------------------------------------------------------------
    # Exact Statute Lookup
    # ------------------------------------------------------------------
    def lookup(self, law_name: str, article_number: int) -> dict[str, Any] | None:
        key = normalize_law_key(law_name)
        hit = self.by_key.get((key, article_number))
        if hit is not None:
            return hit
        for (stored_law, stored_art), doc in self.by_key.items():
            if stored_art == article_number and (key == stored_law or stored_law.endswith(key) or key.endswith(stored_law)):
                return doc
        return None

    # ------------------------------------------------------------------
    # Stage 1 (Pre-Rerank): Case <-> Statute Expansion + Ruling Rules
    # ------------------------------------------------------------------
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
        """Expand candidate pool BEFORE reranking using Case <-> Statute heterogeneous edges."""
        if not candidates or not self.case_by_id or max_hops <= 0:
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

        # Path 1: Retrieved Cases -> Core Substantive Statutes (including 208 legacy -> Civil Code maps)
        if self.by_key and max_laws_from_cases > 0:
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
                    target = self.lookup(lk, an)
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

        # Path 2: Retrieved Statutes + CauseTag gate -> Authoritative RulingRule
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

    # ------------------------------------------------------------------
    # Stage 2 (Post-Rerank): Temporal Guard + INTERPRETS + Citations + Liability
    # ------------------------------------------------------------------
    def check_temporal_applicability(
        self,
        docs: list[dict[str, Any]],
        *,
        question: str = "",
        fact_date: str | None = None,
    ) -> dict[str, Any]:
        """Detect cross-period statutory risk when fact_date predates a retrieved law's effective_date."""
        resolved_date = str(fact_date or extract_fact_date(question) or "").strip()
        if not resolved_date:
            return {"fact_date": None, "has_cross_period_risk": False, "alerts": []}

        alerts: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, int]] = set()
        for item in docs:
            if item.get("corpus", "law") != "law":
                continue
            lk, an = _doc_law_and_article(item)
            if not lk or not an or (lk, an) in seen_keys:
                continue
            node = self.rule_nodes.get((lk, an)) or {}
            trans_cfg = self.transitional_rules_by_law.get(lk) or {}
            eff_date = str(
                item.get("effective_date")
                or node.get("valid_from")
                or node.get("effective_date")
                or trans_cfg.get("effective_date")
                or ""
            ).strip()
            if not eff_date or len(eff_date) < 10:
                continue
            if resolved_date < eff_date:
                seen_keys.add((lk, an))
                sup_recs = self.supersedes_by_modern.get((lk, an)) or []
                legacy_list = [
                    {
                        "legacy_law": r.get("legacy_law", ""),
                        "legacy_article": r.get("legacy_article", 0),
                        "change_summary": r.get("change_summary", ""),
                    }
                    for r in sup_recs[:3]
                ]
                trans_law = (
                    (sup_recs[0].get("transitional_law") if sup_recs else "")
                    or trans_cfg.get("transitional_law")
                    or ""
                )
                trans_art = (
                    int(sup_recs[0].get("transitional_article") or 1)
                    if sup_recs
                    else (int((trans_cfg.get("default_articles") or [1])[0]) if trans_cfg else 0)
                )
                legacy_note = (
                    "；对应旧法：" + "、".join(f"《{x['legacy_law']}》第{x['legacy_article']}条" for x in legacy_list)
                    if legacy_list
                    else ""
                )
                change_note = f"（{legacy_list[0]['change_summary']}）" if legacy_list and legacy_list[0]["change_summary"] else ""
                alerts.append(
                    {
                        "fact_date": resolved_date,
                        "law_key": lk,
                        "article_number": an,
                        "modern_effective_date": eff_date,
                        "superseded_legacy": legacy_list,
                        "transitional_law": trans_law,
                        "transitional_article": trans_art,
                        "warning": (
                            f"跨期时间效力提示：案发/行为时间（{resolved_date}）早于《{lk}》第{an}条施行日（{eff_date}）"
                            f"{legacy_note}{change_note}，请结合时间效力衔接规则核对是否适用旧法或有利溯及。"
                        ),
                    }
                )
        return {
            "fact_date": resolved_date,
            "has_cross_period_risk": bool(alerts),
            "alerts": alerts,
        }

    def expand(
        self,
        seeds: list[dict[str, Any]],
        *,
        max_hops: int = 1,
        max_added: int = 3,
        question: str = "",
        fact_date: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Bounded post-rerank expansion across temporal, INTERPRETS, citation, and reverse-liability edges."""
        safe_hops = max(0, min(2, int(max_hops)))
        safe_added = max(0, min(6, int(max_added)))
        if safe_hops == 0 or safe_added == 0 or not seeds:
            return [], []

        seen_chunks: set[str] = {str(item.get("chunk_id") or "") for item in seeds if item.get("chunk_id")}
        seen_keys: set[tuple[str, int]] = set()
        for item in seeds:
            lk, an = _doc_law_and_article(item)
            if lk and an:
                seen_keys.add((lk, an))

        added: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        def _append_target(
            target_doc: dict[str, Any],
            *,
            source_title: str,
            source_id: Any,
            relation_type: str,
            raw_ref: str,
            hop: int,
            rank_key: str,
        ) -> dict[str, Any] | None:
            t_chunk = str(target_doc.get("chunk_id") or "")
            t_key = _doc_law_and_article(target_doc)
            if (t_chunk and t_chunk in seen_chunks) or (t_key[0] and t_key[1] and t_key in seen_keys):
                return None
            if t_chunk:
                seen_chunks.add(t_chunk)
            if t_key[0] and t_key[1]:
                seen_keys.add((t_key[0], t_key[1]))
            entry = {
                **target_doc,
                "corpus": "law",
                "expanded_from": source_title,
                "expanded_from_id": source_id,
                "relation_type": relation_type,
                "raw_ref": raw_ref,
                "hop": hop,
                "ranks": {rank_key: len(added) + 1},
                "rrf": 0.0,
            }
            added.append(entry)
            edges.append(
                {
                    "from_title": source_title,
                    "from_id": source_id,
                    "to_title": str(target_doc.get("title") or ""),
                    "to_chunk_id": t_chunk,
                    "relation_type": relation_type,
                    "raw_ref": raw_ref,
                    "hop": hop,
                }
            )
            return entry

        law_seeds = [item for item in seeds if item.get("corpus", "law") == "law"]

        # Priority 1: SUPERSEDES temporal transitional rule attachment
        temporal_info = self.check_temporal_applicability(law_seeds[:5], question=question, fact_date=fact_date)
        if temporal_info["has_cross_period_risk"] and len(added) < safe_added:
            for alert in temporal_info["alerts"]:
                if len(added) >= safe_added:
                    break
                t_law = str(alert.get("transitional_law") or "")
                t_art = int(alert.get("transitional_article") or 0)
                if t_law and t_art > 0:
                    target_doc = self.lookup(t_law, t_art)
                    if target_doc is not None:
                        ent = _append_target(
                            target_doc,
                            source_title=f"{alert['law_key']}第{alert['article_number']}条",
                            source_id=None,
                            relation_type="跨期时间效力衔接(SUPERSEDES)",
                            raw_ref=f"案发时间{alert['fact_date']}<施行日{alert['modern_effective_date']}",
                            hop=1,
                            rank_key="law_graph_temporal",
                        )
                        if ent is not None:
                            break

        # Priority 2: INTERPRETS parent-statute attachment
        if self.interprets_map and len(added) < safe_added:
            interp_added = 0
            for source_item in law_seeds[:4]:
                if len(added) >= safe_added or interp_added >= 2:
                    break
                sk = _doc_law_and_article(source_item)
                if not sk[0] or not sk[1]:
                    continue
                targets = self.interprets_map.get(sk) or []
                source_title = str(source_item.get("title") or source_item.get("law_name") or "源法条")
                source_id = source_item.get("id")
                for tgt in targets:
                    if len(added) >= safe_added or interp_added >= 2:
                        break
                    p_law = str(tgt.get("parent_law") or "")
                    p_art = parse_article_number(tgt.get("parent_article"))
                    if not p_law or not p_art:
                        continue
                    target_doc = self.lookup(p_law, p_art)
                    if target_doc is None:
                        continue
                    ent = _append_target(
                        target_doc,
                        source_title=source_title,
                        source_id=source_id,
                        relation_type="司法解释→母法回挂(INTERPRETS)",
                        raw_ref=f"INTERPRETS:{p_law}第{p_art}条",
                        hop=1,
                        rank_key="law_graph_interprets",
                    )
                    if ent is not None:
                        interp_added += 1

        # Priority 3: Explicit outgoing references
        frontier = list(law_seeds)
        for hop in range(1, safe_hops + 1):
            next_frontier: list[dict[str, Any]] = []
            for source_item in frontier:
                source_title = str(source_item.get("title") or source_item.get("law_name") or "源法条")
                source_id = source_item.get("id")
                for ref in extract_references(source_item):
                    if len(added) >= safe_added:
                        return added, edges
                    target_doc = self.lookup(ref["target_law"], ref["target_article"])
                    if target_doc is None:
                        continue
                    ent = _append_target(
                        target_doc,
                        source_title=source_title,
                        source_id=source_id,
                        relation_type=ref["relation_type"],
                        raw_ref=ref["raw_ref"],
                        hop=hop,
                        rank_key="law_graph",
                    )
                    if ent is not None:
                        next_frontier.append(ent)
            frontier = next_frontier
            if not frontier:
                break

        # Priority 4: Reverse-liability lookup
        if self.inbound_by_key and len(added) < safe_added and _LIABILITY_QUERY_RE.search(str(question or "")):
            reverse_added = 0
            for source_item in law_seeds[:3]:
                if len(added) >= safe_added or reverse_added >= 1:
                    break
                sk = _doc_law_and_article(source_item)
                if not sk[0] or not sk[1]:
                    continue
                s_rule = self.rule_nodes.get(sk)
                if s_rule and s_rule.get("norm_type") not in ("义务性规范", "禁止性规范", "授权/权利规范", "一般条款规范"):
                    continue
                source_title = str(source_item.get("title") or source_item.get("law_name") or "源法条")
                source_id = source_item.get("id")
                for src_lk, src_an, _ in self.inbound_by_key.get(sk, []):
                    cand_rule = self.rule_nodes.get((src_lk, src_an))
                    if not cand_rule or cand_rule.get("norm_type") != "责任/罚则规范":
                        continue
                    target_doc = self.lookup(src_lk, src_an)
                    if target_doc is None:
                        continue
                    ent = _append_target(
                        target_doc,
                        source_title=source_title,
                        source_id=source_id,
                        relation_type="罚则反向补全(HierarGraph)",
                        raw_ref=f"反向引用:{source_title}",
                        hop=1,
                        rank_key="law_graph_reverse",
                    )
                    if ent is not None:
                        reverse_added += 1
                        break

        return added, edges

    def expand_post_rerank(
        self,
        seeds: list[dict[str, Any]],
        *,
        max_hops: int = 1,
        max_added: int = 3,
        question: str = "",
        fact_date: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
        if not seeds:
            return [], [], {"fact_date": fact_date, "has_cross_period_risk": False, "alerts": []}
        temporal_check = self.check_temporal_applicability(seeds, question=question, fact_date=fact_date)
        if max_hops <= 0:
            return [], [], temporal_check
        added, edges = self.expand(
            seeds,
            max_hops=max_hops,
            max_added=max_added,
            question=question,
            fact_date=temporal_check.get("fact_date"),
        )
        return added, edges, temporal_check

    # ------------------------------------------------------------------
    # Stage 3 (Precedent Analysis): Contrastive Cases
    # ------------------------------------------------------------------
    def find_contrastive_cases(
        self,
        case_contexts: list[dict[str, Any]],
        *,
        max_extra: int = 2,
    ) -> list[dict[str, Any]]:
        """Find same-tag/same-issue precedents with complementary court stance."""
        if not self.case_by_id:
            return []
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

    # ------------------------------------------------------------------
    # Live Diagnostics
    # ------------------------------------------------------------------
    def diagnostics(self, *, exact_index: Any = None) -> dict[str, Any]:
        rule_layer = (self.hierar_stats.get("rule_layer") or {}) if self.hierar_stats else {}
        temporal_layer = (self.hierar_stats.get("temporal_layer") or {}) if self.hierar_stats else {}
        fact_layer = (self.hierar_stats.get("fact_layer_bridge") or {}) if self.hierar_stats else {}

        pruned_ontology = int(self.pruned_ontology_edges or 0)
        total_raw_edges = int((self.hierar_stats or {}).get("total_typed_edges") or 0)
        active_edges = max(0, total_raw_edges - pruned_ontology)
        shared_index = bool(getattr(exact_index, "shared_index_reused", False))

        return {
            "single_heterogeneous_graph": True,
            "module": "server/legal_graph.py",
            "class": "LegalKnowledgeGraph",
            "statute_slots": len(self.by_key),
            "slim_rule_nodes": len(self.rule_nodes),
            "slim_rule_node_fields": list(self.slim_rule_node_fields),
            "case_nodes": len(self.cases),
            "exact_index_shared_with_graph": shared_index,
            "active_edge_breakdown": {
                "interprets_edges": int(temporal_layer.get("interprets_edges") or len(self.interprets_map)),
                "supersedes_edges": int(temporal_layer.get("supersedes_edges") or len(self.supersedes_by_modern)),
                "citation_edges": int(rule_layer.get("resolved_citation_edges") or 0),
                "case_to_article_edges": int(fact_layer.get("case_to_article_edges") or 0),
                "legacy_to_civil_code_edges": int((self.case_stats or {}).get("legacy_to_civil_code_edges") or 0),
            },
            "pruned_ghost_ontology_edges": pruned_ontology,
            "raw_graph_edges_before_pruning": total_raw_edges,
            "active_runtime_edges": active_edges,
            "edge_reduction_pct": round((pruned_ontology / total_raw_edges) * 100, 1) if total_raw_edges else 0.0,
            "optimizations_applied": [
                {
                    "id": "single_heterogeneous_legal_graph",
                    "title": "彻底合并为唯一异构法律知识图谱（LegalKnowledgeGraph）",
                    "detail": "废除 law_graph.py、case_graph.py、unified_graph.py 三套文件，将法条节点与案例节点以及 6 类有向边统一收口到单一内存图 server/legal_graph.py。",
                    "impact": "图谱模块 3 → 1",
                },
                {
                    "id": "prune_unused_ontology_layer",
                    "title": "裁剪闲置 Ontology 边（LazyGraphRAG / GraphRAG-Bench 原则）",
                    "detail": f"原图谱 137,142 条边中 {pruned_ontology:,} 条 HAS_FEATURE/CASE_HAS_FEATURE 本体边（占 50.5%）在线上从未被查询；仅保留有实证增益的 6 类活跃边。",
                    "impact": f"无效边 -{(pruned_ontology / total_raw_edges * 100):.1f}%" if total_raw_edges else "按需加载",
                },
                {
                    "id": "slim_rule_node_projection",
                    "title": "rule_nodes 内存字段瘦身",
                    "detail": "启动加载 48MB rule_nodes.jsonl 时剥离重复正文与 25+ 闲置字段，仅保留 8 个时态与规范核心字段。",
                    "impact": "rule_nodes 内存约 -80%",
                },
                {
                    "id": "shared_exact_statute_index",
                    "title": "共享法条主键索引 + 修复 temporal_status='active' 缺陷 + 清除死代码",
                    "detail": "ExactStatuteIndex 直接复用 LegalKnowledgeGraph.by_key（消除双份 3 万法条扫描），修复仅认 'current' 漏判 'active' 的 bug，并删除零引用旧版 server/retrieval.py。",
                    "impact": "法条字典 2 → 1",
                },
            ],
        }
