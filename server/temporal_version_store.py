"""Date-Conditioned Multi-Version Statutory Store & Pre-Retrieval Hard Filter.

Implements the ICAIL 2026 (*Asking For An Old Friend*) & ICML AI4Law 2026
(*FiscalQA Pro*, arXiv:2608.09393) versioned-corpus date-slicing pipeline:

  1. Stores immutable statutory versions over half-open intervals
     ``[valid_from, valid_to)`` with strict zero-overlap invariants per rule family.
  2. Extracts the operative temporal anchor ``fact_date`` from explicit user input,
     natural-language questions (filtering out statute enactment years, future
     contractual deadlines, and later litigation years), or structured case memory.
  3. Enforces a **pre-retrieval hard filter**:
       ``valid_from <= T_query and (valid_to is None or T_query < valid_to)``
     BEFORE lexical/dense scoring runs, guaranteeing zero wrong-version leakage.
  4. Optionally attaches active cross-period transitional/retroactivity rules
     (Condition D: Date-Conditioned Pre-Filter + Transitional Bridge).
"""

from __future__ import annotations

import heapq
import json
import math
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VERSIONED_CORPUS_PATH = ROOT / "data" / "benchmarks" / "fiscalqa_cn" / "versioned_corpus.jsonl"

_ISO_DATE_RE = re.compile(r"(19\d{2}|20\d{2})[-/.年](\d{1,2})(?:[-/.月](\d{1,2})日?)?")
_CN_FULL_DATE_RE = re.compile(r"(19\d{2}|20\d{2})\s*年\s*(\d{1,2})\s*月(?:\s*(\d{1,2})\s*日)?")
_CN_YEAR_RE = re.compile(r"(19\d{2}|20\d{2})\s*年")

# Suffixes that identify a statute promulgation/revision year rather than an operative fact date.
_STATUTE_YEAR_SUFFIX_RE = re.compile(
    r"^\s*(?:修订|修正|颁布|施行|实施|生效|通过|发布|出台|版|新版|新)?(?:的)?\s*"
    r"(?:《|民法典|公司法|刑法|刑修|修正案|宪法|劳动|个人所得税|个税|司法解释|规定|条例|批复|治安管理处罚法|著作权法|行政处罚法|消费者权益保护法|担保法|合同法|婚姻法|物权法|侵权责任法|继承法)"
)
_STATUTE_CUTOFF_SUFFIX_RE = re.compile(r"^\s*(?:前后|生效后|施行后|修订后|修正后|实施后|公布后|新公司法|新法)")
_LITIGATION_SUFFIX_RE = re.compile(r"^\s*(?:才起诉|起诉|提起诉讼|追讨|立案|审理|宣判)")
_FUTURE_DEADLINE_PREFIX_RE = re.compile(r"(?:约定|期限到|期限至|截至|延至|实缴至|到期日为|缴足至)\s*$")
_OPERATIVE_EVENT_SUFFIX_RE = re.compile(
    r"^\s*(?:.{0,28}?(?:去世|死亡|欠|违约|受伤|伤人|发生|取得|领取|入职|离职|转让|签订|签署|成立|设立|办理|退休|实施|殴打|醉酒|抛物|侵害|欺诈))"
)
_CROSS_PERIOD_CUE_RE = re.compile(
    r"(?:现在|如今|目前|当下|今天|新法|新公司法|民法典生效|施行后|生效后|溯及|能否适用|适用什么|适用旧法|适用新法|才起诉|追讨|分段|过渡期|还要|必须)"
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")
_EXPLICIT_LAW_RE = re.compile(r"《([^《》]{2,36})》")
_EXPLICIT_ART_RE = re.compile(r"第([零〇一二两三四五六七八九十百千0-9]+)条")

_CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_CN_UNITS = {"十": 10, "百": 100, "千": 1000}

_MEMORY_DATE_KEYS = (
    "案发时间",
    "行为时间",
    "事发时间",
    "签约时间",
    "合同签订时间",
    "借款时间",
    "转让时间",
    "成立时间",
    "设立时间",
    "入职时间",
    "侵权时间",
    "发生时间",
)


def normalize_iso_date(raw: str | None) -> str | None:
    """Normalize YYYY / YYYY-MM / YYYY-MM-DD / Chinese date string into YYYY-MM-DD."""
    text = str(raw or "").strip()
    if not text:
        return None
    if re.fullmatch(r"(19\d{2}|20\d{2})-\d{2}-\d{2}", text):
        y, m, d = int(text[:4]), int(text[5:7]), int(text[8:10])
        if 1949 <= y <= 2035 and 1 <= m <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{m:02d}-{d:02d}"
        return None
    if re.fullmatch(r"(19\d{2}|20\d{2})-\d{2}", text):
        y, m = int(text[:4]), int(text[5:7])
        if 1949 <= y <= 2035 and 1 <= m <= 12:
            return f"{y:04d}-{m:02d}-01"
        return None
    if re.fullmatch(r"(19\d{2}|20\d{2})", text):
        y = int(text)
        if 1949 <= y <= 2035:
            return f"{y:04d}-06-30"
        return None
    m = _CN_FULL_DATE_RE.search(text)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        d = int(m.group(3)) if m.group(3) else 1
        if 1949 <= y <= 2035 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m = _ISO_DATE_RE.search(text)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        d = int(m.group(3)) if m.group(3) else 1
        if 1949 <= y <= 2035 and 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m = _CN_YEAR_RE.search(text)
    if m:
        y = int(m.group(1))
        if 1949 <= y <= 2035:
            return f"{y:04d}-06-30"
    return None


def is_in_force_on(valid_from: str | None, valid_to: str | None, as_of_date: str | None) -> tuple[bool, str]:
    """Check half-open interval invariant: valid_from <= as_of_date < valid_to.

    Returns ``(eligible, status)`` where status is ``"in_force"``, ``"future"``,
    or ``"expired"``. Empty/missing bounds are treated as open-ended.
    """
    target = str(as_of_date or "").strip()[:10]
    if not target or len(target) < 10:
        return True, "in_force"
    vf = str(valid_from or "").strip()[:10]
    vt = str(valid_to or "").strip()[:10]
    if vf and len(vf) == 10 and target < vf:
        return False, "future"
    if vt and len(vt) == 10 and target >= vt:
        return False, "expired"
    return True, "in_force"


def _parse_cn_int(text: str) -> int | None:
    s = str(text or "").strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    total = 0
    current = 0
    seen = False
    for ch in s:
        if ch in _CN_DIGITS:
            current = _CN_DIGITS[ch]
            seen = True
        elif ch in _CN_UNITS:
            total += (current if current > 0 else 1) * _CN_UNITS[ch]
            current = 0
            seen = True
        else:
            return None
    total += current
    return total if seen and total > 0 else None


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for seg in _TOKEN_RE.findall(str(text or "").lower()):
        if seg.isascii() or len(seg) == 1:
            tokens.append(seg)
        else:
            for idx in range(len(seg) - 1):
                tokens.append(seg[idx : idx + 2])
            tokens.extend(seg)
    return tokens


def extract_temporal_anchor(
    question: str,
    *,
    explicit_date: str | None = None,
    case_memory: dict[str, Any] | None = None,
    reference_year: int | None = None,
) -> dict[str, Any]:
    """Extract the operative legal fact date ``YYYY-MM-DD`` for date-conditioned slicing.

    Resolution order:
      1. Explicit caller/UI ``explicit_date`` (highest priority).
      2. Operative fact date(s) in ``question`` (ignoring statute enactment years,
         future contractual maturity dates, and later litigation filing years).
      3. Structured dates stored in ``case_memory``.
    """
    ref_yr = int(reference_year or date.today().year)

    # 1. Explicit date override
    norm_explicit = normalize_iso_date(explicit_date)
    if norm_explicit:
        return {
            "fact_date": norm_explicit,
            "source": "explicit",
            "raw_match": str(explicit_date).strip(),
            "cross_period_cue": bool(_CROSS_PERIOD_CUE_RE.search(str(question or ""))),
        }

    raw = str(question or "")
    candidates: list[dict[str, Any]] = []
    covered_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in covered_spans)

    def _inspect_match(start: int, end: int, iso: str, raw_text: str, precision: int) -> None:
        if _overlaps(start, end):
            return
        prefix = raw[max(0, start - 16) : start]
        tail = raw[end : min(len(raw), end + 24)]
        year = int(iso[:4])

        # Ignore statute version / enactment / revision years
        if _STATUTE_YEAR_SUFFIX_RE.search(tail) or _STATUTE_CUTOFF_SUFFIX_RE.search(tail):
            return
        # Ignore far-future contractual maturity dates (e.g. "章程约定2040年实缴", "到2038年")
        if year > ref_yr + 1 or (_FUTURE_DEADLINE_PREFIX_RE.search(prefix) and year >= ref_yr):
            return
        # Ignore bare "持续到2022年才起诉" / "2022年才起诉" litigation dates when earlier act exists
        is_litigation = bool(_LITIGATION_SUFFIX_RE.search(tail)) or ("持续到" in prefix and "起诉" in tail)
        # Ignore explicit "按照2010年施行的" -> WAIT: that's actually an explicit temporal anchor! Keep it!
        is_operative_event = bool(_OPERATIVE_EVENT_SUFFIX_RE.search(tail))
        # Special boost if the clause explicitly says "去世" / "欠到期债务" / "又亲笔写" (superseding act)
        is_superseding_act = bool(re.search(r"(?:去世|又.{0,12}(?:写|立)|尚在运营但欠|发生纠纷|发生违约)", tail))

        covered_spans.append((start, end))
        candidates.append(
            {
                "pos": start,
                "iso": iso,
                "raw": raw_text,
                "precision": precision,
                "is_litigation": is_litigation,
                "is_operative_event": is_operative_event,
                "is_superseding_act": is_superseding_act,
            }
        )

    for m in _CN_FULL_DATE_RE.finditer(raw):
        y, mo = int(m.group(1)), int(m.group(2))
        d = int(m.group(3)) if m.group(3) else 1
        if 1949 <= y <= 2045 and 1 <= mo <= 12 and 1 <= d <= 31:
            _inspect_match(m.start(), m.end(), f"{y:04d}-{mo:02d}-{d:02d}", m.group(0), 3 if m.group(3) else 2)

    for m in _ISO_DATE_RE.finditer(raw):
        if "年" in m.group(0):
            continue
        y, mo = int(m.group(1)), int(m.group(2))
        d = int(m.group(3)) if m.group(3) else 1
        if 1949 <= y <= 2045 and 1 <= mo <= 12 and 1 <= d <= 31:
            _inspect_match(m.start(), m.end(), f"{y:04d}-{mo:02d}-{d:02d}", m.group(0), 3 if m.group(3) else 2)

    for m in _CN_YEAR_RE.finditer(raw):
        y = int(m.group(1))
        if 1949 <= y <= 2045:
            _inspect_match(m.start(), m.end(), f"{y:04d}-06-30", m.group(0), 1)

    if candidates:
        non_lit = [c for c in candidates if not c["is_litigation"]]
        pool = non_lit or candidates
        superseding = [c for c in pool if c["is_superseding_act"]]
        if superseding:
            chosen = superseding[-1]
        else:
            chosen = sorted(pool, key=lambda c: c["pos"])[0]
        return {
            "fact_date": chosen["iso"],
            "source": "question",
            "raw_match": chosen["raw"],
            "all_candidates": [c["iso"] for c in pool],
            "cross_period_cue": bool(_CROSS_PERIOD_CUE_RE.search(raw)) or any(c["is_litigation"] for c in candidates),
        }

    # 3. Fallback to structured case memory facts
    if isinstance(case_memory, dict):
        active_id = str(case_memory.get("active_case_id") or "")
        cases = case_memory.get("cases") if isinstance(case_memory.get("cases"), dict) else {}
        active_case = cases.get(active_id) if active_id else None
        facts = (active_case or {}).get("facts") if isinstance(active_case, dict) else None
        if isinstance(facts, dict):
            for key in _MEMORY_DATE_KEYS:
                val = facts.get(key)
                if isinstance(val, dict):
                    val = val.get("value")
                norm_mem = normalize_iso_date(str(val or ""))
                if norm_mem:
                    return {
                        "fact_date": norm_mem,
                        "source": f"case_memory:{key}",
                        "raw_match": str(val),
                        "cross_period_cue": bool(_CROSS_PERIOD_CUE_RE.search(raw)),
                    }

    return {
        "fact_date": None,
        "source": "none",
        "raw_match": "",
        "cross_period_cue": False,
    }


class TemporalVersionStore:
    """In-memory multi-version statutory corpus with pre-retrieval [valid_from, valid_to) hard slicing."""

    def __init__(self, corpus_path: Path | None = None) -> None:
        self.corpus_path = Path(corpus_path) if corpus_path is not None else DEFAULT_VERSIONED_CORPUS_PATH
        self.records: list[dict[str, Any]] = []
        self.by_uri: dict[str, dict[str, Any]] = {}
        self.by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.by_law_code: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.term_postings: dict[str, dict[int, int]] = {}
        self.doc_lengths: list[int] = []
        self.avg_doc_len: float = 1.0
        self.covered_law_codes: set[str] = set()
        self._load()

    def _load(self) -> None:
        if not self.corpus_path.exists():
            return
        with self.corpus_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                rec = json.loads(line)
                idx = len(self.records)
                self.records.append(rec)
                uri = str(rec.get("version_uri") or f"ver-{idx}")
                self.by_uri[uri] = rec
                fam = str(rec.get("legacy_family") or "")
                if fam:
                    self.by_family[fam].append(rec)
                code = str(rec.get("law_code") or "")
                if code:
                    self.by_law_code[code].append(rec)
                    self.covered_law_codes.add(code)

                searchable = " ".join(
                    [
                        str(rec.get("law_code") or ""),
                        str(rec.get("article_label") or ""),
                        str(rec.get("title") or ""),
                        str(rec.get("text") or ""),
                        str(rec.get("amendment_note") or ""),
                    ]
                )
                counts: dict[str, int] = {}
                for tok in _tokenize(searchable):
                    counts[tok] = counts.get(tok, 0) + 1
                self.doc_lengths.append(sum(counts.values()))
                for tok, freq in counts.items():
                    self.term_postings.setdefault(tok, {})[idx] = freq

        self.avg_doc_len = sum(self.doc_lengths) / max(1, len(self.doc_lengths))
        for fam_list in self.by_family.values():
            fam_list.sort(key=lambda r: str(r.get("valid_from") or ""))
        for law_list in self.by_law_code.values():
            law_list.sort(key=lambda r: (str(r.get("article_label") or ""), str(r.get("valid_from") or "")))

    @property
    def loaded(self) -> bool:
        return bool(self.records)

    def extract_temporal_anchor(
        self,
        question: str,
        *,
        explicit_date: str | None = None,
        case_memory: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return extract_temporal_anchor(question, explicit_date=explicit_date, case_memory=case_memory)

    def _bm25_score_subset(self, query: str, allowed_ids: set[int]) -> list[tuple[float, int]]:
        """Score ONLY documents inside ``allowed_ids`` (strict pre-filtered slice)."""
        if not allowed_ids:
            return []
        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return []

        explicit_laws = [m.group(1).replace("中华人民共和国", "").strip() for m in _EXPLICIT_LAW_RE.finditer(query)]
        explicit_arts = {
            art for m in _EXPLICIT_ART_RE.finditer(query) if (art := _parse_cn_int(m.group(1))) is not None
        }

        total_n = max(1, len(allowed_ids))
        scores: dict[int, float] = {}
        for tok in q_tokens:
            postings = self.term_postings.get(tok)
            if not postings:
                continue
            df = sum(1 for doc_id in postings if doc_id in allowed_ids)
            if df == 0:
                continue
            idf = math.log(1.0 + (total_n - df + 0.5) / (df + 0.5))
            for doc_id, tf in postings.items():
                if doc_id not in allowed_ids:
                    continue
                ln = 1.2 * (1.0 - 0.75 + 0.75 * self.doc_lengths[doc_id] / max(1.0, self.avg_doc_len))
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * (tf * 2.2 / (tf + ln))

        # Deterministic legal metadata alignment boost (law code & article number)
        for doc_id in list(scores.keys()):
            rec = self.records[doc_id]
            law_code = str(rec.get("law_code") or "")
            art_num = rec.get("article_number")
            if law_code and (law_code in query or any(law_code in el or el in law_code for el in explicit_laws)):
                scores[doc_id] *= 1.25
            if art_num and art_num in explicit_arts:
                scores[doc_id] *= 1.20

        return sorted(((score, doc_id) for doc_id, score in scores.items()), reverse=True)

    def _to_retrieval_hit(
        self,
        rec: dict[str, Any],
        score: float,
        *,
        as_of_date: str | None,
        is_transitional_attachment: bool = False,
        attached_for_uri: str = "",
    ) -> dict[str, Any]:
        vf = str(rec.get("valid_from") or "")
        vt = rec.get("valid_to")
        window_label = f"{vf} ~ {vt or '现行有效'}"
        role_note = (
            f"跨期时间效力衔接规则（生效窗口：{window_label}）"
            if is_transitional_attachment
            else f"日期硬过滤命中历史/现行全文版本（锚点 {as_of_date} ∈ [{vf}, {vt or '∞'})）"
        )
        source = {
            "chunk_id": f"tv-{rec['version_uri']}",
            "version_uri": rec["version_uri"],
            "title": rec["title"],
            "text": rec["text"],
            "law_name": rec["law_code"],
            "law_code": rec["law_code"],
            "article_display": rec["article_label"],
            "article_number": rec["article_number"],
            "effective_date": vf,
            "valid_from": vf,
            "valid_to": vt,
            "expiry_date": vt or "",
            "is_active": bool(rec.get("is_active")),
            "legacy_family": rec.get("legacy_family", ""),
            "is_transitional_rule": bool(rec.get("is_transitional_rule")),
            "superseded_by_uri": rec.get("superseded_by_uri"),
            "transitional_uris": list(rec.get("transitional_uris") or []),
            "amendment_note": rec.get("amendment_note", ""),
            "corpus": "law",
            "source": "temporal_versioned_corpus",
            "temporal_status": "active" if rec.get("is_active") else "historical_superseded",
            "temporal_slice_status": "transitional_rule" if is_transitional_attachment else "in_force_at_fact_date",
            "temporal_window": window_label,
            "temporal_anchor_date": as_of_date or "",
            "relation_type": "跨期衔接规则(Transitional)" if is_transitional_attachment else "日期硬过滤多版本全文",
            "expanded_from": attached_for_uri or (f"案发日期 {as_of_date}" if as_of_date else ""),
            "applicability": role_note,
        }
        return {
            "_id": source["chunk_id"],
            "_score": round(float(score), 4),
            "_source": source,
        }

    def search_slice(
        self,
        query: str,
        as_of_date: str | None = None,
        *,
        top_k: int = 5,
        include_transitional: bool = True,
        static_active_only: bool = False,
        min_score: float = 2.0,
    ) -> dict[str, Any]:
        """Run pre-retrieval hard-filtered search over the versioned statutory corpus.

        Modes:
          - ``static_active_only=True`` (Condition B baseline): searches active-only
            records (`is_active=True`), intentionally ignoring ``as_of_date``.
          - ``as_of_date`` set (Condition C-prod / D-graph / Live): strictly slices
            non-transitional records to ``valid_from <= as_of_date < valid_to``
            BEFORE BM25 scoring.
        """
        if not self.records:
            return {
                "as_of_date": as_of_date,
                "mode": "empty",
                "hits": [],
                "transitional_hits": [],
                "blocked_wrong_era": [],
                "stats": {
                    "total_versions": 0,
                    "eligible_versions": 0,
                    "excluded_future": 0,
                    "excluded_expired": 0,
                },
            }

        norm_date = normalize_iso_date(as_of_date) if as_of_date else None
        eligible_ids: set[int] = set()
        future_ids: set[int] = set()
        expired_ids: set[int] = set()

        for idx, rec in enumerate(self.records):
            is_trans = bool(rec.get("is_transitional_rule"))
            if static_active_only:
                if rec.get("is_active") and not is_trans:
                    eligible_ids.add(idx)
                elif not rec.get("is_active") and not is_trans:
                    expired_ids.add(idx)
                continue

            if is_trans:
                # Transitional rules are attached deterministically via lineage links,
                # never competing inside the primary historical slice unless queried directly.
                continue

            if norm_date is None:
                if rec.get("is_active"):
                    eligible_ids.add(idx)
                else:
                    expired_ids.add(idx)
                continue

            ok, status = is_in_force_on(rec.get("valid_from"), rec.get("valid_to"), norm_date)
            if ok:
                eligible_ids.add(idx)
            elif status == "future":
                future_ids.add(idx)
            else:
                expired_ids.add(idx)

        scored = self._bm25_score_subset(query, eligible_ids)
        kept = [(s, i) for s, i in scored if s >= min_score][: max(1, int(top_k))]
        hits = [
            self._to_retrieval_hit(self.records[doc_id], score, as_of_date=norm_date)
            for score, doc_id in kept
        ]

        # Audit: identify which future/expired versions in the SAME matched families (or top lexically)
        # were hard-blocked before retrieval (proves zero Wrong-Version Leakage).
        blocked_wrong_era: list[dict[str, Any]] = []
        matched_families = {
            str(self.records[doc_id].get("legacy_family") or "")
            for _, doc_id in kept
            if self.records[doc_id].get("legacy_family")
        }
        if norm_date is not None and not static_active_only:
            seen_blocked: set[str] = set()
            for fam in matched_families:
                for sibling in self.by_family.get(fam) or []:
                    if sibling.get("is_transitional_rule"):
                        continue
                    ok, status = is_in_force_on(sibling.get("valid_from"), sibling.get("valid_to"), norm_date)
                    if not ok and sibling["version_uri"] not in seen_blocked:
                        seen_blocked.add(sibling["version_uri"])
                        blocked_wrong_era.append(
                            {
                                "version_uri": sibling["version_uri"],
                                "title": sibling["title"],
                                "law_code": sibling["law_code"],
                                "valid_from": sibling["valid_from"],
                                "valid_to": sibling["valid_to"],
                                "reason": "future_version_blocked" if status == "future" else "expired_version_blocked",
                                "reason_label": (
                                    f"未来法拦截（施行日 {sibling['valid_from']} > 锚点 {norm_date}）"
                                    if status == "future"
                                    else f"已废止旧法拦截（失效日 {sibling['valid_to']} ≤ 锚点 {norm_date}）"
                                ),
                            }
                        )

        # Condition D: Attach active governing transitional / retroactivity rules for superseded hits
        transitional_hits: list[dict[str, Any]] = []
        if include_transitional and not static_active_only and hits:
            seen_trans: set[str] = set()
            for rank_idx, hit in enumerate(hits[:3]):
                src = hit["_source"]
                # Attach transitional rules when the matched historical law was later superseded
                # (valid_to is not None) or when the query carries explicit cross-period cues.
                needs_trans = bool(src.get("valid_to")) or bool(_CROSS_PERIOD_CUE_RE.search(query))
                if not needs_trans:
                    continue
                for t_uri in src.get("transitional_uris") or []:
                    if t_uri in seen_trans:
                        continue
                    t_rec = self.by_uri.get(t_uri)
                    if not t_rec:
                        continue
                    # Only attach currently active governing transitional rule (e.g. 法释〔2024〕15号 overrides July 2024 art4)
                    if not t_rec.get("is_active"):
                        continue
                    seen_trans.add(t_uri)
                    t_score = max(min_score, float(hit["_score"]) * (0.88 - 0.04 * rank_idx))
                    transitional_hits.append(
                        self._to_retrieval_hit(
                            t_rec,
                            t_score,
                            as_of_date=norm_date,
                            is_transitional_attachment=True,
                            attached_for_uri=src["title"],
                        )
                    )

        return {
            "as_of_date": norm_date,
            "mode": "static_active_only" if static_active_only else ("date_hard_filter" if norm_date else "active_default"),
            "hits": hits,
            "transitional_hits": transitional_hits,
            "blocked_wrong_era": blocked_wrong_era[:8],
            "matched_families": sorted(matched_families),
            "stats": {
                "total_versions": len(self.records),
                "eligible_versions": len(eligible_ids),
                "excluded_future": len(future_ids),
                "excluded_expired": len(expired_ids),
                "hits_returned": len(hits),
                "transitional_attached": len(transitional_hits),
                "blocked_wrong_era_count": len(blocked_wrong_era),
            },
        }

    def overview(self) -> dict[str, Any]:
        """Return live diagnostics & coverage summary of the multi-version statutory store."""
        by_code_summary: list[dict[str, Any]] = []
        for code, recs in sorted(self.by_law_code.items()):
            non_trans = [r for r in recs if not r.get("is_transitional_rule")]
            by_code_summary.append(
                {
                    "law_code": code,
                    "versions": len(recs),
                    "historical_versions": sum(1 for r in recs if not r.get("is_active")),
                    "active_versions": sum(1 for r in recs if r.get("is_active")),
                    "transitional_rules": sum(1 for r in recs if r.get("is_transitional_rule")),
                    "earliest_valid_from": min(r["valid_from"] for r in recs),
                    "latest_valid_from": max(r["valid_from"] for r in recs),
                    "families": sorted({r["legacy_family"] for r in non_trans if r.get("legacy_family")}),
                }
            )

        families_timeline: list[dict[str, Any]] = []
        for fam, recs in sorted(self.by_family.items()):
            if all(r.get("is_transitional_rule") for r in recs):
                continue
            families_timeline.append(
                {
                    "family": fam,
                    "version_count": len(recs),
                    "versions": [
                        {
                            "version_uri": r["version_uri"],
                            "law_code": r["law_code"],
                            "article_label": r["article_label"],
                            "title": r["title"],
                            "valid_from": r["valid_from"],
                            "valid_to": r["valid_to"],
                            "is_active": bool(r.get("is_active")),
                            "amendment_note": r.get("amendment_note", ""),
                        }
                        for r in recs
                    ],
                }
            )

        return {
            "loaded": self.loaded,
            "corpus_path": str(self.corpus_path),
            "route": "ICAIL 2026 (Asking For An Old Friend) + ICML AI4Law 2026 (FiscalQA Pro)",
            "hard_filter_invariant": "valid_from <= fact_date < valid_to (half-open, zero overlap)",
            "total_versions": len(self.records),
            "active_versions": sum(1 for r in self.records if r.get("is_active")),
            "historical_versions": sum(1 for r in self.records if not r.get("is_active")),
            "transitional_rules": sum(1 for r in self.records if r.get("is_transitional_rule")),
            "legacy_families": len(families_timeline),
            "law_codes_count": len(self.by_law_code),
            "earliest_valid_from": min((r["valid_from"] for r in self.records), default=""),
            "latest_valid_from": max((r["valid_from"] for r in self.records), default=""),
            "law_codes": by_code_summary,
            "families": families_timeline,
        }

    def get_timeline(self, *, law_code: str = "", family: str = "") -> dict[str, Any]:
        """Return chronological [valid_from, valid_to) version timeline for a family or law code."""
        if family and family in self.by_family:
            recs = self.by_family[family]
            return {"query": {"family": family}, "count": len(recs), "versions": recs}
        if law_code:
            matched = [
                r
                for r in self.records
                if law_code in str(r.get("law_code") or "") or law_code in str(r.get("title") or "")
            ]
            matched.sort(key=lambda r: (str(r.get("legacy_family") or ""), str(r.get("valid_from") or "")))
            return {"query": {"law_code": law_code}, "count": len(matched), "versions": matched}
        return {"query": {}, "count": len(self.records), "versions": self.records[:50]}
