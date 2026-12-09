"""Query-type dynamic router for legal RAG retrieval and generation budgets.

Zero extra LLM latency: uses the user's question and already-extracted query
analysis signals to select an appropriate retrieval & context profile:
- ``simple_statute``: direct rule/definition/threshold lookup -> 1 query,
  skip case branch, 0-hop graph, tighter generation budget.
- ``dispute_advice``: standard personal/civil/labor dispute -> up to 2–3
  queries, honor user case toggle, 1-hop law graph.
- ``precedent_or_complex``: explicit precedent/judicial-practice query or
  multi-issue complex dispute -> up to 4 queries, enable cases, 1-hop graph.
"""

from __future__ import annotations

import re
from typing import Any


_PRECEDENT_RE = re.compile(
    r"(?:法院(?:会)?怎么判|裁判尺度|类似案例|有没有案例|指导案例|公报案例|判例|司法实践|胜诉率|实务中怎么判|法院支持吗|判赔)"
)
_SIMPLE_RULE_RE = re.compile(
    r"(?:第[零一二三四五六七八九十百千0-9]+条|最长(?:多少|几)|最短(?:多少|几)|期限(?:是)?多少|时效(?:是)?(?:多少|几)|"
    r"是什么(?:意思)?|怎么定义|法律规定|标准是什么|比例是多少|上限是多少|条件是什么|怎么算|如何计算|多长|多久|几个月|几年)"
)
_PERSONAL_DISPUTE_RE = re.compile(
    r"(?:我(?:被|在|跟|和|把|公司|老板|房东|老公|老婆|男朋友|女朋友)|拖欠|辞退|开除|摔伤|撞了|欠我|不退押金|打了我|起诉|仲裁|维权|索赔)"
)


def route_legal_query(
    question: str,
    analysis: dict[str, Any],
    *,
    auto_route: bool,
    requested_include_cases: bool,
    requested_multi_query: bool,
    requested_law_graph_hops: int,
) -> dict[str, Any]:
    """Return routing profile and effective retrieval/generation parameters."""
    if not auto_route:
        return {
            "profile": "manual",
            "label": "手动全量配置",
            "reason": "已关闭动态路由，按用户手动参数执行。",
            "max_queries": 4 if requested_multi_query else 1,
            "include_cases": requested_include_cases,
            "law_graph_hops": requested_law_graph_hops,
            "answer_max_tokens": 2400,
        }

    text = str(question or "").strip()
    issues = [str(x).strip() for x in (analysis.get("legal_issues") or []) if str(x).strip()]
    raw_entities = analysis.get("entities") if isinstance(analysis.get("entities"), dict) else {}
    entities = {
        k: v
        for k, v in raw_entities.items()
        if str(v or "").strip() not in {"", "无", "未知", "未提及", "未说明", "不明确", "未提供", "None", "null", "[]", "{}"}
    }
    urgency = str(analysis.get("urgency") or "普通").strip()
    asks_precedent = bool(_PRECEDENT_RE.search(text))

    # 1. Explicit precedent / judicial-practice query -> full retrieval power
    if asks_precedent:
        return {
            "profile": "precedent_or_complex",
            "label": "类案与复杂深研",
            "reason": "问题明确涉及类案裁判尺度，启用多子查询、类案召回与法条图谱。",
            "max_queries": 4 if requested_multi_query else 1,
            "include_cases": True,
            "law_graph_hops": max(1, requested_law_graph_hops) if requested_law_graph_hops > 0 else 0,
            "answer_max_tokens": 2560,
        }

    # 2. Simple statutory / rule / definition lookup -> fast path
    # Check before LLM-extracted issue count because the analyzer often
    # speculatively expands short statutory questions into 2-3 related points
    # or fills generic schema fields in entities.
    is_short_rule = (
        len(text) <= 40
        and (len(text) <= 24 or len(entities) <= 2)
        and urgency != "紧急"
        and bool(_SIMPLE_RULE_RE.search(text))
        and not bool(_PERSONAL_DISPUTE_RE.search(text))
    )
    if is_short_rule:
        return {
            "profile": "simple_statute",
            "label": "法条速查通道",
            "reason": "单一法规规则/期限/定义查询，直出法条跳过类案与多跳扩展以大幅提速。",
            "max_queries": 1,
            "include_cases": False,
            "law_graph_hops": 0,
            "answer_max_tokens": 1536,
        }

    # 3. Complex multi-issue dispute -> full retrieval power
    if len(issues) >= 3:
        return {
            "profile": "precedent_or_complex",
            "label": "类案与复杂深研",
            "reason": "问题包含多个复合法律争点，启用多子查询、类案召回与法条图谱。",
            "max_queries": 4 if requested_multi_query else 1,
            "include_cases": requested_include_cases,
            "law_graph_hops": max(1, requested_law_graph_hops) if requested_law_graph_hops > 0 else 0,
            "answer_max_tokens": 2560,
        }

    # 3. Standard dispute advice -> balanced 2-query path
    return {
        "profile": "dispute_advice",
        "label": "纠纷综合研判",
        "reason": "具体案情纠纷咨询，启用精选双子查询 + 混合检索与 1 跳法条关联。",
        "max_queries": 2 if requested_multi_query else 1,
        "include_cases": requested_include_cases,
        "law_graph_hops": requested_law_graph_hops,
        "answer_max_tokens": 2048,
    }
