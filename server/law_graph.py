"""Statute cross-reference graph for bounded multi-hop legal retrieval expansion.

Parses intra-law references (``本法第X条``, ``依照第X条``, ``第X条至第Y条``),
preceding-provision references (``前条`` / ``前款``), and cross-law references
(``《XX法》第X条``) over the loaded law metadata, enabling bounded-hop expansion
with explicit edge provenance.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_LIABILITY_QUERY_RE = re.compile(r"(?:赔|补偿|违约金|罚|责任|拘留|判刑|后果|追究|怎么处|法律责任)")

# Extract historical event/contract dates from user questions while ignoring statute enactment dates
_FACT_DATE_FULL_RE = re.compile(r"(19\d{2}|20\d{2})\s*年\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*日)?")
_FACT_DATE_YEAR_RE = re.compile(r"(19\d{2}|20\d{2})\s*年")
_STATUTE_YEAR_SUFFIX_RE = re.compile(
    r"^\s*(?:修订|修正|颁布|施行|实施|生效|通过|发布|版|新)?(?:的)?\s*(?:《|民法典|公司法|刑法|宪法|劳动|司法解释|规定|条例|修正案)"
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

    # 1. Cross-law references
    for m in _CROSS_LAW_RE.finditer(text):
        t_law = normalize_law_key(m.group(1))
        t_art = parse_article_number(m.group(2))
        relation = "同法引用" if t_law == law_key else "跨法引用"
        add(t_law, t_art, relation, m.group(0))

    # 2. Intra-law range references (capped to max 3 articles per range)
    if law_key:
        for m in _SAME_LAW_RANGE_RE.finditer(text):
            a1 = parse_article_number(m.group(1))
            a2 = parse_article_number(m.group(2))
            if a1 and a2 and a1 <= a2 and (a2 - a1) <= 4:
                for art in range(a1, min(a2 + 1, a1 + 3)):
                    add(law_key, art, "同法引用", m.group(0))

        # 3. Intra-law single references
        for m in _SAME_LAW_RE.finditer(text):
            t_art = parse_article_number(m.group(1))
            add(law_key, t_art, "同法引用", m.group(0))

        # 4. Preceding article / paragraph references
        if self_article and self_article > 1:
            if "前条" in text or ("前款" in text and text.count("\n") == 0):
                add(law_key, self_article - 1, "前条/前款扩展", "前条/前款")

    return refs


_SLIM_RULE_NODE_FIELDS = (
    "effective_date",
    "expiry_date",
    "norm_type",
    "domain",
    "temporal_status",
    "status",
    "hierarchy_rank",
)


class LawReferenceGraph:
    """In-memory statute lookup and LegalGraphRAG + SAT-Graph Temporal bounded expander."""

    def __init__(self, documents: list[dict[str, Any]], *, hierar_dir: Path | None = None) -> None:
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
        for idx, doc in enumerate(documents):
            if not isinstance(doc, dict):
                continue
            chunk_id = str(doc.get("chunk_id") or f"law-{idx}")
            self.by_chunk_id[chunk_id] = doc
            law_key, art_num = _doc_law_and_article(doc)
            if law_key and art_num:
                # Prefer active/current effective versions, then more complete text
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
            self.load_hierar_layer(hierar_dir)

    def load_hierar_layer(self, hierar_dir: Path) -> bool:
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
                # Slim projection: retain only runtime-consumed temporal/norm fields instead of
                # duplicating 48 MB of body_text, outbound_refs, and unused ontology_features.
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

    @property
    def hierar_loaded(self) -> bool:
        return bool(self.rule_nodes)

    @property
    def temporal_loaded(self) -> bool:
        return bool(self.interprets_map or self.supersedes_by_modern or self.transitional_rules_by_law)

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
            eff_date = str(item.get("effective_date") or node.get("valid_from") or trans_cfg.get("effective_date") or "").strip()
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

    def lookup(self, law_name: str, article_number: int) -> dict[str, Any] | None:
        key = normalize_law_key(law_name)
        hit = self.by_key.get((key, article_number))
        if hit is not None:
            return hit
        # Prefix/suffix soft match for short citations like "劳动法" vs "中华人民共和国劳动法"
        for (stored_law, stored_art), doc in self.by_key.items():
            if stored_art == article_number and (key == stored_law or stored_law.endswith(key) or key.endswith(stored_law)):
                return doc
        return None

    def expand(
        self,
        seeds: list[dict[str, Any]],
        *,
        max_hops: int = 1,
        max_added: int = 3,
        question: str = "",
        fact_date: str | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Expand seed statute entries via:
        1. SAT-Graph INTERPRETS parent-statute attachment (Judicial Interpretation -> Basic Law)
        2. SAT-Graph SUPERSEDES temporal transitional rule attachment (when fact_date < effective_date)
        3. Explicit outgoing statutory citations (intra-law, cross-law, preceding clause)
        4. HierarGraph Rule-Layer reverse-liability lookup

        Returns ``(added_entries, edges)`` where each added entry carries
        ``expanded_from``, ``relation_type``, and ``hop`` provenance.
        """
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

        # Priority 1: SAT-Graph SUPERSEDES temporal transitional rule attachment
        # When fact_date < effective_date, reserve 1 slot first so cross-period cases
        # always receive the governing transitional rule alongside modern statutes.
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

        # Priority 2: SAT-Graph INTERPRETS parent-statute attachment
        # Prevents newer judicial interpretations from crowding out their parent Basic Law anchor.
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

        # Priority 3: Explicit outgoing references (intra-law, cross-law, preceding clause)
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

        # Priority 4: HierarGraph Rule-Layer reverse-liability lookup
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
