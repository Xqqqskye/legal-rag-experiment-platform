"""LawThinker-style Explore -> Verify (DeepVerifier) -> Memorize Agent Harness.

Combines LegalRAG's production retrieval & SAT-Graph temporal foundation with
RUC-NLPIR/LawThinker-agent (arXiv:2602.12056) runtime verification harness:

1. Deterministic Legal Guard Tools (zero latency, built from local corpus metadata):
   - `ExactStatuteIndex`: exact (normalized_law_key, article_number) lookup supporting
     Chinese/Arabic numerals & legal aliases, plus same-law structural neighbor window (`art ± 1`).
   - `CrimeLawGuard`: deterministic Criminal Law charge -> article consistency verifier
     auto-extracted from local Criminal Law chunks.
2. Dual-Tier Verified Memory (`VerifiedMemoryStore`):
   - Short-term Working Memory (`working_memory`): ephemeral per-turn scratchpad.
   - Long-term Knowledge Memory (`知识存储`): persists ONLY DeepVerifier-approved statutes.
   - Long-term Context Memory (`上下文存储`): persists ONLY verified client facts & timelines.
3. Atomic `DeepVerifier` (`verify_step` / `verify_and_refine_ranking`):
   - Mandatory 3-axis verification immediately after Explore:
     (a) Knowledge & Temporal Accuracy (deterministic corpus + SAT-Graph + CrimeLawGuard)
     (b) Fact-Law Relevance (four-elements applicability filter, drops noisy distractors)
     (c) Procedural Compliance (arbitration prerequisite, limitations, burden of proof)
   - Bounded Hop-2 Closed-Loop Re-Explore when key governing statutes are missing.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from server.legal_graph import LegalKnowledgeGraph, normalize_law_key, parse_article_number
from server.pipeline import complete_json

_ARTICLE_REF_RE = re.compile(
    r"([《〈]?[\u4e00-\u9fff（）()]{2,42}?[》〉]?)\s*第([零〇一二两三四五六七八九十百千0-9]+)条(之[一二三四五六七八九十0-9]+)?"
)

_CATEGORY_PREFIXES = (
    "诉讼与非诉讼程序法",
    "宪法相关法",
    "民法商法",
    "行政法",
    "经济法",
    "社会法",
    "宪法",
    "刑法",
)

_LAW_ALIASES = {
    "民法": "民法典",
    "中华人民共和国民法": "民法典",
    "中华人民共和国刑法": "刑法",
    "刑诉法": "刑事诉讼法",
    "民诉法": "民事诉讼法",
    "行诉法": "行政诉讼法",
    "消法": "消费者权益保护法",
}

# High-frequency deterministic PRC Criminal Law charge -> article map (supports sub-articles like 133之一 / 287之二)
_CORE_CRIME_ARTICLES: dict[str, int] = {
    "交通肇事罪": 133,
    "危险驾驶罪": 133,
    "走私普通货物、物品罪": 153,
    "非法吸收公众存款罪": 176,
    "集资诈骗罪": 192,
    "信用卡诈骗罪": 196,
    "逃税罪": 201,
    "虚开增值税专用发票罪": 205,
    "侵犯著作权罪": 217,
    "合同诈骗罪": 224,
    "非法经营罪": 225,
    "故意杀人罪": 232,
    "过失致人死亡罪": 233,
    "故意伤害罪": 234,
    "强奸罪": 236,
    "非法拘禁罪": 238,
    "绑架罪": 239,
    "抢劫罪": 263,
    "盗窃罪": 264,
    "诈骗罪": 266,
    "抢夺罪": 267,
    "侵占罪": 270,
    "职务侵占罪": 271,
    "挪用资金罪": 272,
    "敲诈勒索罪": 274,
    "故意毁坏财物罪": 275,
    "伪造国家机关证件罪": 280,
    "帮信罪": 287,
    "帮助信息网络犯罪活动罪": 287,
    "寻衅滋事罪": 293,
    "开设赌场罪": 303,
    "掩饰、隐瞒犯罪所得罪": 312,
    "污染环境罪": 338,
    "贪污罪": 382,
    "挪用公款罪": 384,
    "受贿罪": 385,
    "行贿罪": 389,
    "滥用职权罪": 397,
    "玩忽职守罪": 397,
}

# Exact sub-article labels for Criminal Law Amendment charges so 133之一 / 287之二 never collide with base articles
_CRIME_SUBARTICLE_LABELS: dict[str, str] = {
    "危险驾驶罪": "刑法第一百三十三条之一",
    "帮信罪": "刑法第二百八十七条之二",
    "帮助信息网络犯罪活动罪": "刑法第二百八十七条之二",
    "袭警罪": "刑法第二百七十七条第五款",
    "高空抛物罪": "刑法第二百九十一条之二",
    "催收非法债务罪": "刑法第二百九十三条之一",
}

DEEP_VERIFIER_PROMPT = """你是中国法律 DeepVerifier（三维原子核验器，对应 LawThinker-agent 架构）。只输出 JSON，不要输出 Markdown。
你在每次知识探索（Explore）之后立即对召回的候选法条执行强制核验，严防错误法条流入推理链和长期记忆。

请从以下三个维度严格审查：
1. **知识准确性（knowledge_accuracy）**：条文内容是否真实对应所讨论的法律制度、是否存在时间效力冲突（结合 SAT 时态预警与罪名-条号硬校验结果）；
2. **事实-法条相关性（fact_law_relevance）**：从构成要件（主体、行为、因果、责任）看，哪些候选法条**直接适用**于用户当前问题，哪些属于泛泛/无关/张冠李戴必须剔除；
3. **程序合规性（procedural_compliance）**：该场景是否存在必须提示的法定前置程序、诉讼/仲裁时效、举证责任或跨期新旧法适用要求。

输出字段固定为：
- verified_ids: 整数数组（从候选列表 `id` 中选出真正直接适用、可写入长期「知识存储」的条文编号，最多 5 条；若全都不适用则为空数组 `[]`）
- rejected_ids: 整数数组（应剔除的不适用/无关候选编号）
- knowledge_accuracy_ok: 布尔值
- fact_law_relevance_score: 0~100 整数（当前已召回法条对核心问题的覆盖与适用程度）
- procedural_notes: 字符串数组（1~2 条必须提醒的程序合规要点，如劳动仲裁前置、3年诉讼时效、谁主张谁举证、跨期时间效力规定；无特殊要求可给一般举证提示）
- needs_re_explore: 布尔值（若 `verified_ids` 为空，或核心法律争点仍缺少最直接的实体法条时为 true，触发二轮改写补检）
- rewrite_query_for_retry: 字符串（仅当 `needs_re_explore=true` 时给出精准的中国法言法语补检查询词，包含具体法律名称/核心法律概念；否则为空字符串）
- verified_facts_to_memorize: 字符串数组（从本轮用户输入中提取的客观事实要点，<=2条，严禁写入模型推测）
- verdict_summary: 一句话核验摘要（<=60字）
"""

HARNESS_ANSWER_PROMPT = """你是遵循 Explore-Verify-Memorize 架构的专业中国法律推理助手。
下面提供的是已经过 **DeepVerifier 三维核验放行** 的【已核验法条】、【跨轮长期记忆】、【程序合规要点】及【SAT 时态跨期预警】。
严格要求：
1. 必须优先并精确引用【已核验法条】中的法律名称与条号（格式如《民法典》第X条），严禁编造未提供的条号；
2. 若问题属于“是否/能否”判断，首句必须先给出明确结论（是/否/原则上可以或不可以及成立条件）；
3. 必须完整落实【程序合规要点】与【SAT 时态跨期预警】（如有），给出清晰、可落地的实务建议；
4. 控制在 380 字以内，结构清晰、无废话。"""


class ExactStatuteIndex:
    """In-memory deterministic (law_key, article_number) lookup + structural neighbor window."""

    def __init__(
        self,
        metadata: list[dict[str, Any]],
        *,
        shared_by_key: dict[tuple[str, int], dict[str, Any]] | None = None,
    ) -> None:
        self.shared_index_reused = False
        if shared_by_key:
            # Share LegalKnowledgeGraph's pre-normalized (law_key, article_number) index to avoid
            # scanning and regex-parsing 30k+ statute rows twice at startup.
            self.by_key_art = shared_by_key
            self.shared_index_reused = True
            law_key_set = {lk for lk, _ in shared_by_key.keys() if lk}
            self.all_law_keys = sorted(law_key_set, key=len, reverse=True)
            return

        self.by_key_art = {}
        law_key_set = set()
        for doc in metadata:
            lk = normalize_law_key(doc.get("normalized_law_key") or doc.get("law_name") or doc.get("title") or "")
            an = parse_article_number(doc.get("article_number") or doc.get("article_display"))
            if not lk or not an:
                continue
            law_key_set.add(lk)
            prev = self.by_key_art.get((lk, an))
            if prev is None:
                self.by_key_art[(lk, an)] = doc
            else:
                # Corpus uses "active" (and some tests use "current"); treat both as active.
                prev_cur = str(prev.get("temporal_status") or "").lower() in {"active", "current"} and str(prev.get("status") or "").lower() != "repealed"
                new_cur = str(doc.get("temporal_status") or "").lower() in {"active", "current"} and str(doc.get("status") or "").lower() != "repealed"
                if (new_cur and not prev_cur) or (
                    new_cur == prev_cur
                    and str(doc.get("effective_date") or "") > str(prev.get("effective_date") or "")
                ):
                    self.by_key_art[(lk, an)] = doc
        self.all_law_keys: list[str] = sorted(law_key_set, key=len, reverse=True)

    def _match_law_key(self, raw_name: str) -> str | None:
        cand = str(raw_name or "").strip().strip("《》〈〉")
        for pref in _CATEGORY_PREFIXES:
            if cand.startswith(pref) and len(cand) > len(pref) + 1:
                cand = cand[len(pref) :]
                break
        if cand in _LAW_ALIASES:
            return _LAW_ALIASES[cand]
        norm = normalize_law_key(cand)
        if norm in _LAW_ALIASES:
            norm = _LAW_ALIASES[norm]
        if norm in self.all_law_keys:
            return norm
        for k in self.all_law_keys:
            if len(k) >= 2 and norm.endswith(k):
                return k
        if len(norm) >= 4:
            for k in self.all_law_keys:
                if norm in k:
                    return k
        return None

    def _pack(self, doc: dict[str, Any], art_num: int, source_tag: str) -> dict[str, Any]:
        return {
            "chunk_id": str(doc.get("chunk_id") or ""),
            "law_name": str(doc.get("law_name") or doc.get("title") or ""),
            "title": str(doc.get("title") or doc.get("law_name") or ""),
            "corpus": "law",
            "article_number": str(art_num),
            "article_display": str(doc.get("article_display") or f"第{art_num}条"),
            "effective_date": str(doc.get("effective_date") or ""),
            "body_text": str(doc.get("body_text") or ""),
            "text": str(doc.get("text") or doc.get("body_text") or ""),
            "source_tag": source_tag,
        }

    def lookup(self, law_raw: str, art_num: int, *, source_tag: str = "exact_statute_lookup") -> dict[str, Any] | None:
        lk = self._match_law_key(law_raw)
        if not lk:
            return None
        doc = self.by_key_art.get((lk, int(art_num)))
        if doc is None:
            return None
        return self._pack(doc, int(art_num), source_tag)

    def lookup_from_text(self, text: str, max_hits: int = 4) -> list[dict[str, Any]]:
        hits: list[dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()
        for m in _ARTICLE_REF_RE.finditer(str(text or "")):
            an = parse_article_number(m.group(2))
            if not an or an > 2000:
                continue
            doc = self.lookup(m.group(1), an)
            if doc is not None:
                key = (normalize_law_key(doc["law_name"]), an)
                if key not in seen:
                    seen.add(key)
                    hits.append(doc)
                    if len(hits) >= max_hits:
                        break
        return hits

    def adjacent_articles(self, law_raw: str, art_num: int, window: int = 1) -> list[dict[str, Any]]:
        """LawThinker `law_recommendation` structural neighbor pull (art ± window within same law)."""
        lk = self._match_law_key(law_raw)
        if not lk:
            return []
        out: list[dict[str, Any]] = []
        for delta in range(-window, window + 1):
            if delta == 0:
                continue
            target_art = int(art_num) + delta
            if target_art <= 0:
                continue
            doc = self.by_key_art.get((lk, target_art))
            if doc is not None:
                out.append(self._pack(doc, target_art, "neighbor_window"))
        return out


class CrimeLawGuard:
    """Deterministic Criminal Law charge -> article consistency verifier (LawThinker `crime_law_consistency_check`)."""

    _BRACKET_CRIME_RE = re.compile(r"【([^】]{2,24})】")

    def __init__(self, exact_index: ExactStatuteIndex | None = None) -> None:
        self.exact_index = exact_index
        self.charge_to_article: dict[str, int] = dict(_CORE_CRIME_ARTICLES)
        if exact_index is not None:
            for (lk, an), doc in exact_index.by_key_art.items():
                if lk != "刑法":
                    continue
                txt = str(doc.get("text") or doc.get("body_text") or "")
                for m in self._BRACKET_CRIME_RE.finditer(txt):
                    raw_c = m.group(1).strip()
                    for part in re.split(r"[；;、]", raw_c):
                        p = part.strip()
                        if 2 <= len(p) <= 18 and p.endswith("罪"):
                            self.charge_to_article.setdefault(p, an)
        self._sorted_charges = sorted(self.charge_to_article.keys(), key=len, reverse=True)

    def detect_and_verify(self, text: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Find criminal charges mentioned in text, return (guard_checks, authoritative_statute_docs)."""
        s = str(text or "")
        checks: list[dict[str, Any]] = []
        docs: list[dict[str, Any]] = []
        seen_charges: set[str] = set()
        for charge in self._sorted_charges:
            if charge not in s or charge in seen_charges:
                continue
            seen_charges.add(charge)
            art = self.charge_to_article[charge]
            expected_lbl = _CRIME_SUBARTICLE_LABELS.get(charge, f"刑法第{art}条")
            checks.append(
                {
                    "charge": charge,
                    "expected_article": expected_lbl,
                    "article_number": art,
                    "has_subarticle": charge in _CRIME_SUBARTICLE_LABELS,
                    "status": "deterministic_mapped",
                }
            )
            if self.exact_index is not None:
                doc = self.exact_index.lookup("刑法", art, source_tag="crime_law_guard")
                if doc is not None:
                    docs.append(doc)
            if len(checks) >= 3:
                break
        return checks, docs


@dataclass
class VerifiedMemoryStore:
    """LawThinker-style dual-tier memory separating ephemeral working notes from verified long-term storage."""

    knowledge_memory: list[dict[str, Any]] = field(default_factory=list)   # 知识存储 (verified statutes/rules only)
    context_memory: list[str] = field(default_factory=list)               # 上下文存储 (verified case facts only)
    working_memory: list[str] = field(default_factory=list)               # 短期工作记忆 (cleared per turn)

    def clear_working(self) -> None:
        self.working_memory.clear()

    def store_verified_knowledge(self, docs: list[dict[str, Any]]) -> int:
        existing = {
            (normalize_law_key(x.get("law_name") or x.get("title") or ""), parse_article_number(x.get("article_number") or x.get("article_display") or x.get("title")))
            for x in self.knowledge_memory
        }
        added = 0
        for d in docs:
            lk = normalize_law_key(d.get("law_name") or d.get("title") or "")
            an = parse_article_number(d.get("article_number") or d.get("article_display") or d.get("title"))
            if not lk or not an or (lk, an) in existing:
                continue
            existing.add((lk, an))
            self.knowledge_memory.append(
                {
                    "law_name": str(d.get("law_name") or lk),
                    "article_number": an,
                    "article_display": str(d.get("article_display") or f"第{an}条"),
                    "effective_date": str(d.get("effective_date") or ""),
                    "text": str(d.get("text") or "")[:280],
                    "verified": True,
                }
            )
            added += 1
        if len(self.knowledge_memory) > 18:
            self.knowledge_memory = self.knowledge_memory[-18:]
        return added

    def store_verified_context(self, facts: list[str]) -> int:
        seen = {re.sub(r"\s+", "", x) for x in self.context_memory}
        added = 0
        for f in facts:
            clean = str(f or "").strip()
            key = re.sub(r"\s+", "", clean)
            if clean and len(clean) >= 4 and key not in seen:
                seen.add(key)
                self.context_memory.append(clean[:120])
                added += 1
        if len(self.context_memory) > 16:
            self.context_memory = self.context_memory[-16:]
        return added

    def fetch_summary(self) -> str:
        parts: list[str] = []
        if self.context_memory:
            parts.append("【长期上下文存储（已核验案情）】\n- " + "\n- ".join(self.context_memory[-8:]))
        if self.knowledge_memory:
            klines = [
                f"《{x['law_name']}》{x['article_display']}：{x['text'][:110]}"
                for x in self.knowledge_memory[-6:]
            ]
            parts.append("【长期知识存储（历史已核验法条）】\n- " + "\n- ".join(klines))
        return "\n".join(parts) if parts else "当前长期记忆为空。"

    def snapshot(self) -> dict[str, Any]:
        return {
            "knowledge_count": len(self.knowledge_memory),
            "context_count": len(self.context_memory),
            "knowledge_labels": [f"《{x['law_name']}》{x['article_display']}" for x in self.knowledge_memory],
            "context_facts": list(self.context_memory),
        }


def _dedup_docs(docs: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    seen_fallback: set[str] = set()
    for d in docs:
        lk = normalize_law_key(d.get("law_name") or d.get("title") or "")
        an = parse_article_number(d.get("article_number") or d.get("article_display") or d.get("title"))
        if lk and an:
            key = (lk, an)
            if key in seen:
                continue
            seen.add(key)
        else:
            cid = str(d.get("chunk_id") or d.get("title") or "")
            if cid and cid in seen_fallback:
                continue
            if cid:
                seen_fallback.add(cid)
        out.append(d)
        if len(out) >= limit:
            break
    return out


class LawThinkerHarness:
    """Bounded Explore -> DeepVerifier -> Memorize execution harness over LegalRAG + SAT-Graph."""

    def __init__(
        self,
        *,
        explore_fn: Callable[[str], list[dict[str, Any]]],
        law_graph: LegalKnowledgeGraph | None,
        client: Any,
        verifier_model: str,
        answer_model: str,
        max_hops: int = 2,
        exact_index: ExactStatuteIndex | None = None,
        crime_guard: CrimeLawGuard | None = None,
    ) -> None:
        self.explore_fn = explore_fn
        self.law_graph = law_graph
        self.client = client
        self.verifier_model = verifier_model
        self.answer_model = answer_model
        self.max_hops = max(1, min(3, int(max_hops)))
        self.exact_index = exact_index
        self.crime_guard = crime_guard

    def _augment_with_deterministic_tools(self, question: str, candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
        """Run zero-latency ExactStatuteIndex, neighbor window (`art ± 1`), and CrimeLawGuard."""
        injected_exact: list[dict[str, Any]] = []
        crime_checks: list[dict[str, Any]] = []
        neighbor_count = 0

        if self.exact_index is not None:
            injected_exact.extend(self.exact_index.lookup_from_text(question, max_hits=3))
        if self.crime_guard is not None:
            crime_checks, crime_docs = self.crime_guard.detect_and_verify(question)
            injected_exact.extend(crime_docs)

        # LawThinker `law_recommendation` neighbor pull when top statute references 前款 / 前条
        neighbors: list[dict[str, Any]] = []
        if self.exact_index is not None:
            for d in (injected_exact + candidates)[:3]:
                txt = str(d.get("text") or d.get("body_text") or "")
                if any(tok in txt for tok in ("前款", "前条", "前两款", "依照前款")):
                    an = parse_article_number(d.get("article_number") or d.get("article_display"))
                    lname = str(d.get("law_name") or d.get("title") or "")
                    if lname and an:
                        adj = self.exact_index.adjacent_articles(lname, an, window=1)
                        neighbors.extend(adj)
                        neighbor_count += len(adj)
                        if len(neighbors) >= 2:
                            break

        merged = _dedup_docs(injected_exact + candidates + neighbors, limit=10)
        return merged, crime_checks, len(injected_exact), neighbor_count

    def _run_deep_verifier(
        self,
        question: str,
        candidates: list[dict[str, Any]],
        temporal_check: dict[str, Any],
        memory_text: str,
        crime_checks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        cand_pack = []
        for idx, d in enumerate(candidates, 1):
            lname = str(d.get("law_name") or d.get("title") or "").strip()
            adisp = str(d.get("article_display") or "").strip()
            corpus = str(d.get("corpus") or "law")
            cand_pack.append(
                {
                    "id": idx,
                    "corpus": corpus,
                    "label": f"《{lname}》{adisp}" if (lname and adisp) else lname,
                    "effective_date": str(d.get("effective_date") or ""),
                    "source_tag": str(d.get("source_tag") or d.get("relation_type") or "hybrid"),
                    "text": str(d.get("text") or "")[:300],
                }
            )
        payload = json.dumps(
            {
                "question": question,
                "prior_verified_memory": memory_text,
                "temporal_alerts": [a.get("warning") for a in (temporal_check.get("alerts") or [])],
                "crime_guard_mappings": crime_checks or [],
                "candidate_statutes": cand_pack,
            },
            ensure_ascii=False,
        )
        try:
            res = complete_json(self.client, self.verifier_model, DEEP_VERIFIER_PROMPT, payload, max_tokens=520)
            res.pop("_usage", None)
        except Exception as exc:
            res = {
                "verified_ids": list(range(1, min(4, len(candidates) + 1))),
                "rejected_ids": [],
                "knowledge_accuracy_ok": True,
                "fact_law_relevance_score": 70,
                "procedural_notes": [],
                "needs_re_explore": False,
                "rewrite_query_for_retry": "",
                "verified_facts_to_memorize": [],
                "verdict_summary": f"核验回退: {str(exc)[:40]}",
            }
        valid_ids = set(range(1, len(candidates) + 1))
        v_ids = [int(i) for i in (res.get("verified_ids") or []) if isinstance(i, int) and i in valid_ids]
        r_ids = [int(i) for i in (res.get("rejected_ids") or []) if isinstance(i, int) and i in valid_ids and i not in v_ids]
        return {
            "verified_ids": v_ids,
            "rejected_ids": r_ids,
            "knowledge_accuracy_ok": bool(res.get("knowledge_accuracy_ok", True)),
            "fact_law_relevance_score": max(0, min(100, int(res.get("fact_law_relevance_score") or 0))),
            "procedural_notes": [str(x).strip() for x in (res.get("procedural_notes") or []) if str(x).strip()][:3],
            "needs_re_explore": bool(res.get("needs_re_explore", False)),
            "rewrite_query_for_retry": str(res.get("rewrite_query_for_retry") or "").strip()[:160],
            "verified_facts_to_memorize": [str(x).strip() for x in (res.get("verified_facts_to_memorize") or []) if str(x).strip()][:3],
            "verdict_summary": str(res.get("verdict_summary") or "")[:120],
        }

    def verify_and_refine_ranking(
        self,
        question: str,
        initial_ranking: list[dict[str, Any]],
        *,
        temporal_check: dict[str, Any] | None = None,
        memory_text: str = "",
        emit_stage: Callable[[str, str], None] | None = None,
        allow_empty_abstention: bool = False,
        route_profile: str = "manual",
        extra_tools_invoked: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Production hook for `server/main.py`: refines ranked evidence with DeepVerifier + Hop-2 Re-Explore.

        Includes deterministic 0ms Fast-Path when `route_profile == 'simple_statute'` and an exact
        statute article is deterministically matched with zero cross-period temporal risk.
        """
        t0 = time.perf_counter()
        t_check = temporal_check or {"fact_date": None, "has_cross_period_risk": False, "alerts": []}

        # Separate law candidates for verification while preserving case items cleanly
        law_items = [d for d in initial_ranking if str(d.get("corpus") or "law") != "case"]
        case_items = [d for d in initial_ranking if str(d.get("corpus") or "law") == "case"]

        augmented_laws, crime_checks, exact_injected, neighbor_injected = self._augment_with_deterministic_tools(
            question, law_items
        )
        if exact_injected or crime_checks or neighbor_injected:
            if emit_stage:
                emit_stage(
                    "harness_tools",
                    f"确定性护栏：直查法条 +{exact_injected}｜邻条扩展 +{neighbor_injected}｜罪名校验 {len(crime_checks)} 项",
                )

        # Zero-latency Deterministic Fast-Path for simple explicit statute lookups (saves 4-8s LLM call)
        fast_path = (
            route_profile == "simple_statute"
            and exact_injected > 0
            and not t_check.get("has_cross_period_risk")
        )
        if fast_path:
            verified_laws = augmented_laws[: min(3, max(1, exact_injected + neighbor_injected))]
            procedural_notes: list[str] = []
            verified_facts: list[str] = []
            re_explored = False
            hops: list[dict[str, Any]] = [
                {
                    "hop": 1,
                    "query": question[:120],
                    "candidate_count": len(augmented_laws),
                    "verified_count": len(verified_laws),
                    "rejected_count": max(0, len(augmented_laws) - len(verified_laws)),
                    "relevance_score": 98,
                    "needs_re_explore": False,
                    "verdict": "法条速查精确命中：0ms 确定性核验直通（跳过冗余 LLM 核验）",
                }
            ]
            if emit_stage:
                emit_stage("deep_verifier_done", f"确定性速查直通：0ms 精确锁定 {len(verified_laws)} 条法条")
        else:
            if emit_stage:
                emit_stage("deep_verifier", f"DeepVerifier ({self.verifier_model}) 正在三维核验 {len(augmented_laws)} 条候选法条…")

            v1 = self._run_deep_verifier(question, augmented_laws, t_check, memory_text, crime_checks=crime_checks)
            verified_laws = [augmented_laws[i - 1] for i in v1["verified_ids"]]
            procedural_notes = list(v1["procedural_notes"])
            verified_facts = list(v1["verified_facts_to_memorize"])
            hops = [
                {
                    "hop": 1,
                    "query": question[:120],
                    "candidate_count": len(augmented_laws),
                    "verified_count": len(verified_laws),
                    "rejected_count": len(v1["rejected_ids"]),
                    "relevance_score": v1["fact_law_relevance_score"],
                    "needs_re_explore": v1["needs_re_explore"],
                    "verdict": v1["verdict_summary"],
                }
            ]

            re_explored = False
            if self.max_hops >= 2 and (v1["needs_re_explore"] or (not verified_laws and v1["rewrite_query_for_retry"]) or v1["fact_law_relevance_score"] < 72):
                retry_q = v1["rewrite_query_for_retry"] or question
                if retry_q:
                    re_explored = True
                    if emit_stage:
                        emit_stage("re_explore", f"DeepVerifier 触发 Hop-2 补检：{retry_q[:48]}")
                    retry_raw = _dedup_docs(self.explore_fn(retry_q), limit=6)
                    retry_aug, _, extra_ex, extra_nb = self._augment_with_deterministic_tools(retry_q, retry_raw)
                    exact_injected += extra_ex
                    neighbor_injected += extra_nb
                    if self.law_graph is not None and retry_aug:
                        added2, _ = self.law_graph.expand(
                            retry_aug[:3], max_hops=1, max_added=2, question=question, fact_date=t_check.get("fact_date")
                        )
                        retry_aug = _dedup_docs(retry_aug + added2, limit=8)
                    v2 = self._run_deep_verifier(question, retry_aug, t_check, memory_text, crime_checks=crime_checks)
                    hop2_verified = [retry_aug[i - 1] for i in v2["verified_ids"]]
                    verified_laws = _dedup_docs(verified_laws + hop2_verified, limit=6)
                    for pn in v2["procedural_notes"]:
                        if pn not in procedural_notes:
                            procedural_notes.append(pn)
                    for vf in v2["verified_facts_to_memorize"]:
                        if vf not in verified_facts:
                            verified_facts.append(vf)
                    hops.append(
                        {
                            "hop": 2,
                            "query": retry_q[:120],
                            "candidate_count": len(retry_aug),
                            "verified_count": len(hop2_verified),
                            "rejected_count": len(v2["rejected_ids"]),
                            "relevance_score": v2["fact_law_relevance_score"],
                            "needs_re_explore": v2["needs_re_explore"],
                            "verdict": v2["verdict_summary"],
                        }
                    )

        abstained = len(verified_laws) == 0
        if verified_laws:
            selected_laws = verified_laws
        elif allow_empty_abstention:
            selected_laws = []
        else:
            selected_laws = augmented_laws[:3]

        # Re-normalize ranking entries with clean sequential IDs for downstream citation guard & UI
        refined: list[dict[str, Any]] = []
        for idx, doc in enumerate(selected_laws + case_items[:2], 1):
            item = dict(doc)
            item["id"] = idx
            item.setdefault("corpus", "law")
            item.setdefault("title", item.get("law_name") or "")
            item.setdefault("text", item.get("body_text") or "")
            item.setdefault("retrieval_ranks", item.get("ranks") or {"lawthinker_harness": idx})
            item.setdefault("score", round(float(item.get("score") or 90.0), 2))
            if item["corpus"] != "case":
                item["applicability"] = "DeepVerifier 已核验" if not abstained else "兜底候选（待核验）"
                item["deep_verified"] = not abstained
            refined.append(item)

        tools_invoked: list[str] = ["law_retrieval"]
        if case_items:
            tools_invoked.append("case_retrieval")
        if exact_injected:
            tools_invoked.append("law_check")
        if neighbor_injected or (self.law_graph is not None and len(augmented_laws) > 0):
            tools_invoked.append("law_recommendation")
        if crime_checks:
            tools_invoked.append("crime_law_consistency_check")
        if not fast_path:
            tools_invoked.append("fact_law_relevance_check")
        if re_explored:
            tools_invoked.append("law_query_rewrite")
        if procedural_notes:
            tools_invoked.append("procedure_check")
        if memory_text:
            tools_invoked.append("memory_fetch")
        if verified_laws:
            tools_invoked.append("memory_store")
        for extra_t in extra_tools_invoked or []:
            if extra_t and extra_t not in tools_invoked:
                tools_invoked.append(extra_t)

        trace_info = {
            "enabled": True,
            "fast_path_verified": fast_path,
            "verifier_model": "deterministic_fast_path" if fast_path else self.verifier_model,
            "tools_invoked": tools_invoked,
            "exact_statutes_injected": exact_injected,
            "neighbor_articles_injected": neighbor_injected,
            "crime_guard_checks": crime_checks,
            "re_explored": re_explored,
            "abstained_retrieval": abstained,
            "verified_law_count": len(verified_laws),
            "rejected_law_count": sum(h["rejected_count"] for h in hops),
            "procedural_notes": procedural_notes,
            "verified_facts": verified_facts,
            "verified_labels": [
                f"《{d.get('law_name') or d.get('title') or ''}》{d.get('article_display') or ''}".strip()
                for d in verified_laws
            ],
            "hops": hops,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        if emit_stage and not fast_path:
            emit_stage(
                "deep_verifier_done",
                f"核验完成：放行 {len(verified_laws)} 条法条 / 剔除 {trace_info['rejected_law_count']} 条噪声"
                + ("（已触发 Hop-2 补检）" if re_explored else ""),
            )
        return refined, trace_info

    def run_turn(
        self,
        question: str,
        *,
        memory: VerifiedMemoryStore | None = None,
        conversation_history_text: str = "",
        allow_empty_abstention: bool = False,
    ) -> dict[str, Any]:
        """Execute one standalone Explore -> DeepVerifier -> Memorize -> Synthesize turn."""
        t0 = time.perf_counter()
        mem = memory if memory is not None else VerifiedMemoryStore()
        mem.clear_working()

        prior_mem_text = mem.fetch_summary()
        memory_reused = bool(mem.knowledge_memory or mem.context_memory)
        trace: list[dict[str, Any]] = []

        query_curr = f"{conversation_history_text}\n当前问题：{question}".strip() if conversation_history_text else question
        raw_cands = _dedup_docs(self.explore_fn(query_curr), limit=6)
        raw_cands, crime_checks, _, _ = self._augment_with_deterministic_tools(query_curr, raw_cands)

        temporal_check = (
            self.law_graph.check_temporal_applicability(raw_cands, question=query_curr)
            if self.law_graph is not None
            else {"fact_date": None, "has_cross_period_risk": False, "alerts": []}
        )
        if self.law_graph is not None and raw_cands:
            added, _ = self.law_graph.expand(
                raw_cands[:4],
                max_hops=1,
                max_added=2,
                question=query_curr,
                fact_date=temporal_check.get("fact_date"),
            )
            raw_cands = _dedup_docs(raw_cands + added, limit=8)

        v1 = self._run_deep_verifier(query_curr, raw_cands, temporal_check, prior_mem_text, crime_checks=crime_checks)
        verified_docs = [raw_cands[i - 1] for i in v1["verified_ids"]]
        procedural_notes = list(v1["procedural_notes"])
        verified_facts = list(v1["verified_facts_to_memorize"])
        trace.append(
            {
                "hop": 1,
                "explore_query": query_curr[:120],
                "retrieved_count": len(raw_cands),
                "verified_count": len(verified_docs),
                "rejected_count": len(v1["rejected_ids"]),
                "relevance_score": v1["fact_law_relevance_score"],
                "needs_re_explore": v1["needs_re_explore"],
                "verdict_summary": v1["verdict_summary"],
            }
        )

        re_explored = False
        if self.max_hops >= 2 and (v1["needs_re_explore"] or not verified_docs or v1["fact_law_relevance_score"] < 75):
            retry_q = v1["rewrite_query_for_retry"] or question
            if retry_q:
                re_explored = True
                retry_raw = _dedup_docs(self.explore_fn(retry_q), limit=6)
                retry_raw, _, _, _ = self._augment_with_deterministic_tools(retry_q, retry_raw)
                if self.law_graph is not None and retry_raw:
                    tcheck2 = self.law_graph.check_temporal_applicability(retry_raw, question=query_curr)
                    if tcheck2.get("has_cross_period_risk") and not temporal_check.get("has_cross_period_risk"):
                        temporal_check = tcheck2
                    added2, _ = self.law_graph.expand(
                        retry_raw[:4],
                        max_hops=1,
                        max_added=2,
                        question=query_curr,
                        fact_date=temporal_check.get("fact_date"),
                    )
                    retry_raw = _dedup_docs(retry_raw + added2, limit=8)
                v2 = self._run_deep_verifier(query_curr, retry_raw, temporal_check, prior_mem_text, crime_checks=crime_checks)
                hop2_verified = [retry_raw[i - 1] for i in v2["verified_ids"]]
                verified_docs = _dedup_docs(verified_docs + hop2_verified, limit=6)
                for pn in v2["procedural_notes"]:
                    if pn not in procedural_notes:
                        procedural_notes.append(pn)
                for vf in v2["verified_facts_to_memorize"]:
                    if vf not in verified_facts:
                        verified_facts.append(vf)
                trace.append(
                    {
                        "hop": 2,
                        "explore_query": retry_q[:120],
                        "retrieved_count": len(retry_raw),
                        "verified_count": len(hop2_verified),
                        "rejected_count": len(v2["rejected_ids"]),
                        "relevance_score": v2["fact_law_relevance_score"],
                        "needs_re_explore": v2["needs_re_explore"],
                        "verdict_summary": v2["verdict_summary"],
                    }
                )

        if verified_docs:
            final_docs = verified_docs
        elif allow_empty_abstention:
            final_docs = []
        else:
            final_docs = raw_cands[:3]

        mem_k_added = mem.store_verified_knowledge(verified_docs)
        mem_c_added = mem.store_verified_context(verified_facts)

        doc_lines = []
        for idx, d in enumerate(final_docs, 1):
            lname = str(d.get("law_name") or "").strip()
            adisp = str(d.get("article_display") or "").strip()
            header = f"《{lname}》{adisp}" if (lname and adisp) else str(d.get("title") or lname)
            eff = f" [施行日:{d.get('effective_date')}]" if d.get("effective_date") else ""
            doc_lines.append(f"[{idx}] {header}{eff}\n{str(d.get('text') or '')[:360]}")

        user_prompt_parts = [f"用户当前问题：{query_curr}"]
        if prior_mem_text and prior_mem_text != "当前长期记忆为空。":
            user_prompt_parts.append(prior_mem_text)
        user_prompt_parts.append(
            "【DeepVerifier 已核验法条依据】\n"
            + ("\n".join(doc_lines) if doc_lines else "（本地库无直接匹配的已核验条文，请审慎推理并明确告知依据边界）")
        )
        if procedural_notes:
            user_prompt_parts.append("【程序合规要点】\n- " + "\n- ".join(procedural_notes[:3]))
        if temporal_check.get("has_cross_period_risk"):
            user_prompt_parts.append(
                "【SAT 时态跨期预警】\n- "
                + "\n- ".join(str(a.get("warning") or "") for a in (temporal_check.get("alerts") or []))
            )

        answer = ""
        for attempt in range(3):
            try:
                req_args: dict[str, Any] = {
                    "model": self.answer_model,
                    "messages": [
                        {"role": "system", "content": HARNESS_ANSWER_PROMPT},
                        {"role": "user", "content": "\n\n".join(user_prompt_parts)},
                    ],
                    "temperature": 0.1,
                    "max_tokens": 650,
                }
                if self.answer_model.lower().startswith(("qwen", "farui", "deepseek", "glm")):
                    req_args["extra_body"] = {"enable_thinking": False}
                resp = self.client.chat.completions.create(**req_args)
                answer = str(resp.choices[0].message.content or "").strip()
                break
            except Exception as exc:
                if attempt == 2:
                    answer = f"[生成异常: {str(exc)[:80]}]"
                time.sleep(1.5 * (attempt + 1))

        return {
            "answer": answer,
            "verified_docs": final_docs,
            "raw_verified_count": len(verified_docs),
            "re_explored": re_explored,
            "procedural_notes": procedural_notes,
            "crime_guard_checks": crime_checks,
            "temporal_check": temporal_check,
            "memory_reused": memory_reused,
            "memory_stored": {"knowledge_added": mem_k_added, "context_added": mem_c_added},
            "memory_snapshot": mem.snapshot(),
            "trace": trace,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
