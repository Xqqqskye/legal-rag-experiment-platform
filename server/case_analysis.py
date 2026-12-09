"""Precedent (case-law) comparative analysis for retrieved guiding/gazette cases.

Extracts fact similarities, key fact differences, court support/rejection
rationales, and explicit sample-scope boundaries, with direct jump targets to
the original case passages in the UI.
"""

from __future__ import annotations

import json
import re
from typing import Any

from server.pipeline import complete_json


_CASE_ANALYSIS_PROMPT = """你是中国法律类案检索与裁判尺度分析器。只输出 JSON。
输入是当前咨询案情（已脱敏）以及本次检索命中的指导性案例/公报案例片段。
严格遵守：
1. 只能依据输入的 cases 片段分析，不得编造未召回的案例或虚构全国统计胜诉率。
2. 明确指出每个类案与本案的“相似事实”“关键差异事实”、法院“支持/不支持/部分支持”的裁判要点。
3. 所有裁判要点必须绑定对应案例的 evidence_id（来自输入的 id 字段）。
输出固定字段：
- overall_takeaway: 120字以内对本次召回类案裁判尺度的审慎归纳
- supported_points: 数组（最多5项），每项含 point（法院支持的主张及理由）、evidence_id
- unsupported_points: 数组（最多5项），每项含 point（法院不支持或限定条件及理由）、evidence_id
- case_comparisons: 数组（最多5项），每项含 evidence_id、title、court_stance（支持/不支持/部分支持/裁判规则）、similarities（数组）、differences（数组）、holding_summary（一句话核心裁判要点）。"""

_SUPPORT_RE = re.compile(r"(?:应当支持|予以支持|依法支持|应予赔偿|应当支付|构成违约|承担赔偿责任|认定.*?成立)")
_REJECT_RE = re.compile(r"(?:不予支持|缺乏.*?依据|驳回.*?请求|不构成|免除.*?责任|不承担|超过.*?时效|举证不能)")


def _extract_sentences(text: str, pattern: re.Pattern[str], limit: int = 2) -> list[str]:
    hits: list[str] = []
    for sentence in re.split(r"[。！？\n]+", str(text or "")):
        clean = sentence.strip()
        if len(clean) < 10:
            continue
        if pattern.search(clean):
            hits.append(clean[:160])
        if len(hits) >= limit:
            break
    return hits


def _fact_overlap_and_diff(user_facts: dict[str, Any], user_issues: list[str], case_text: str) -> tuple[list[str], list[str]]:
    similarities: list[str] = []
    differences: list[str] = []
    for issue in user_issues[:5]:
        clean = str(issue or "").strip()
        if not clean:
            continue
        keywords = [w for w in re.findall(r"[\u4e00-\u9fff]{2,6}", clean) if len(w) >= 2]
        if any(kw in case_text for kw in keywords):
            similarities.append(f"争议焦点重合：{clean}")
        else:
            differences.append(f"本案关注“{clean}”，该类案片段未直接覆盖")

    for k, v in list(user_facts.items())[:6]:
        val = str(v or "").strip()
        if not val:
            continue
        if k in case_text or (len(val) >= 2 and val[:4] in case_text):
            similarities.append(f"涉及同类事实要素：{k}（{val[:24]}）")
        else:
            differences.append(f"本案特定事实“{k}：{val[:24]}”需结合具体案情比对差异")

    if not similarities:
        similarities.append("案例与当前咨询处于相近法律关系或规则域")
    if not differences:
        differences.append("具体主体身份、时间节点及举证充分度仍需逐项比对")
    return similarities[:4], differences[:4]


def analyze_precedents(
    *,
    question: str,
    analysis: dict[str, Any],
    case_contexts: list[dict[str, Any]],
    case_memory: dict[str, Any] | None = None,
    client: Any = None,
    model: str | None = None,
    use_llm: bool = False,
) -> dict[str, Any]:
    """Build structured precedent comparison and stance summary from retrieved cases."""
    cases = [item for item in case_contexts if item.get("corpus") == "case"]
    if not cases:
        return {
            "status": "no_cases",
            "sample_scope": {"case_count": 0, "case_types": [], "note": "本次未召回参考案例或已关闭案例检索。"},
            "overall_takeaway": "",
            "supported_points": [],
            "unsupported_points": [],
            "case_comparisons": [],
        }

    # Deduplicate by case_id / parent_id while keeping primary evidence id for jump link
    unique_cases: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for item in cases:
        key = str(item.get("parent_id") or item.get("case_id") or item.get("title") or item.get("id"))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        unique_cases.append(item)

    case_types = sorted({str(item.get("case_type") or item.get("summary_type") or "参考案例") for item in unique_cases})
    sample_scope = {
        "case_count": len(unique_cases),
        "case_types": case_types,
        "note": f"本分析仅基于本次命中的 {len(unique_cases)} 件本地案例样本（{'、'.join(case_types)}），不代表全国法院统一胜诉率。",
    }

    active_facts = {}
    if isinstance(case_memory, dict):
        active_id = str(case_memory.get("active_case_id") or "")
        all_cases = case_memory.get("cases") if isinstance(case_memory.get("cases"), dict) else {}
        if active_id and isinstance(all_cases.get(active_id), dict):
            active_facts = dict(all_cases[active_id].get("facts") or {})
        elif isinstance(case_memory.get("entities"), dict):
            active_facts = dict(case_memory["entities"])
    if isinstance(analysis.get("entities"), dict):
        active_facts.update(analysis["entities"])
    issues = [str(x) for x in (analysis.get("legal_issues") or []) if str(x).strip()]

    # Deterministic baseline extraction (always available, fast, zero hallucination)
    supported_points: list[dict[str, Any]] = []
    unsupported_points: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []

    for item in unique_cases[:5]:
        eid = int(item.get("id") or 0)
        title = str(item.get("title") or "参考案例")
        text = str(item.get("text") or "")
        sup = _extract_sentences(text, _SUPPORT_RE, limit=2)
        rej = _extract_sentences(text, _REJECT_RE, limit=2)
        for s in sup:
            supported_points.append({"point": s, "evidence_id": eid, "title": title})
        for r in rej:
            unsupported_points.append({"point": r, "evidence_id": eid, "title": title})

        if sup and rej:
            stance = "部分支持"
        elif sup:
            stance = "支持"
        elif rej:
            stance = "不支持"
        else:
            stance = "裁判规则"

        sims, diffs = _fact_overlap_and_diff(active_facts, issues, text)
        holding = (sup[0] if sup else (rej[0] if rej else text[:120].replace("\n", " "))).strip()
        comparisons.append(
            {
                "evidence_id": eid,
                "case_id": str(item.get("case_id") or ""),
                "title": title,
                "court_stance": stance,
                "similarities": sims,
                "differences": diffs,
                "holding_summary": holding,
            }
        )

    result: dict[str, Any] = {
        "status": "completed",
        "sample_scope": sample_scope,
        "overall_takeaway": (
            f"本次共命中 {len(unique_cases)} 件参考案例，提炼支持要点 {len(supported_points)} 条、驳回/限定要点 {len(unsupported_points)} 条；"
            "点击编号可直接定位裁判原文片段核对案情差异。"
        ),
        "supported_points": supported_points[:5],
        "unsupported_points": unsupported_points[:5],
        "case_comparisons": comparisons,
    }

    # Optional LLM enrichment on masked inputs
    if use_llm and client is not None and model:
        try:
            allowed_ids = {int(item.get("id") or 0) for item in unique_cases[:5]}
            payload = {
                "question": question,
                "legal_issues": issues,
                "facts": active_facts,
                "cases": [
                    {"id": int(item.get("id") or 0), "title": item.get("title", ""), "text": str(item.get("text", ""))[:900]}
                    for item in unique_cases[:5]
                ],
            }
            llm_out = complete_json(
                client, model, _CASE_ANALYSIS_PROMPT, json.dumps(payload, ensure_ascii=False), max_tokens=1536
            )
            llm_out.pop("_usage", None)
            if isinstance(llm_out.get("overall_takeaway"), str) and llm_out["overall_takeaway"].strip():
                result["overall_takeaway"] = llm_out["overall_takeaway"].strip()[:260]

            def _clean_points(rows: Any) -> list[dict[str, Any]]:
                cleaned = []
                for row in rows or []:
                    if not isinstance(row, dict):
                        continue
                    try:
                        eid = int(row.get("evidence_id"))
                    except (TypeError, ValueError):
                        continue
                    if eid not in allowed_ids:
                        continue
                    pt = str(row.get("point") or "").strip()
                    if pt:
                        title = next((c["title"] for c in comparisons if c["evidence_id"] == eid), "")
                        cleaned.append({"point": pt[:200], "evidence_id": eid, "title": title})
                return cleaned[:5]

            llm_sup = _clean_points(llm_out.get("supported_points"))
            llm_rej = _clean_points(llm_out.get("unsupported_points"))
            if llm_sup:
                result["supported_points"] = llm_sup
            if llm_rej:
                result["unsupported_points"] = llm_rej

            llm_comps = []
            for row in llm_out.get("case_comparisons") or []:
                if not isinstance(row, dict):
                    continue
                try:
                    eid = int(row.get("evidence_id"))
                except (TypeError, ValueError):
                    continue
                if eid not in allowed_ids:
                    continue
                base = next((c for c in comparisons if c["evidence_id"] == eid), {})
                llm_comps.append(
                    {
                        "evidence_id": eid,
                        "case_id": base.get("case_id", ""),
                        "title": str(row.get("title") or base.get("title") or ""),
                        "court_stance": str(row.get("court_stance") or base.get("court_stance") or "裁判规则"),
                        "similarities": [str(x)[:140] for x in (row.get("similarities") or []) if str(x).strip()][:4] or base.get("similarities", []),
                        "differences": [str(x)[:140] for x in (row.get("differences") or []) if str(x).strip()][:4] or base.get("differences", []),
                        "holding_summary": str(row.get("holding_summary") or base.get("holding_summary") or "")[:200],
                    }
                )
            if llm_comps:
                result["case_comparisons"] = llm_comps
        except Exception:
            pass

    return result
