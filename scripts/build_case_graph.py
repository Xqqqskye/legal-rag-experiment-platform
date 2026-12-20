"""Build the 723-case Ruling-Rule Knowledge Graph (case_graph.json) from local guiding & gazette cases.

Schema (5 node types, 6 edge types, mutual chunk_id indexing):
- Case: case_id, title, case_type, domain, stance, bound_chunks
- CauseTag: domain + normalized keywords + cause-of-action extracted from title
- RulingRule: authoritative ruling要点 from `gist` / `来源摘要` bound to chunk_id
- Issue: normalized legal issue + stance + key_facts_for / key_facts_against
- Provision: substantive (law_key, article_number) from `relatedLaws` / `reasoning`
  with procedural law filtering and verified legacy-to-Civil-Code mapping.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_external_benchmarks import norm_law
from scripts.update_statutes_incremental import is_procedural_law
from server.legal_graph import parse_article_number

_STATUTE_REF_RE = re.compile(
    r"《([^《》\n]{2,45}?(?:法典|法|条例|规定|解释|办法))》\s*第([零〇一二两三四五六七八九十百千0-9]+)条"
)
_CAUSE_IN_TITLE_RE = re.compile(
    r"(?:居间合同|买卖合同|房屋买卖合同|商品房买卖合同|租赁合同|借款合同|民间借贷|劳动争议|劳动合同|工伤保险|"
    r"建设工程施工合同|委托合同|承揽合同|保险合同|运输合同|融资租赁合同|股权转让|合伙协议|保证合同|抵押合同|"
    r"服务合同|物业服务合同|旅游合同|著作权|商标权|专利权|不正当竞争|名誉权|肖像权|生命权|健康权|身体权|"
    r"离婚|抚养|赡养|继承|机动车交通事故责任|产品责任|医疗损害责任|环境污染责任|行政处罚|行政协议|国家赔偿|"
    r"故意伤害|故意杀人|盗窃|诈骗|合同诈骗|职务侵占|受贿|贪污|交通肇事|危险驾驶|非法吸收公众存款)"
)

# Verified high-frequency legacy statute -> Civil Code (民法典) article correspondences
# Used strictly for explicit MAPS_TO_CURRENT bridging; original legacy ref is always preserved.
LEGACY_TO_CIVIL_CODE: dict[tuple[str, int], tuple[str, int]] = {
    ("合同法", 8): ("民法典", 465),
    ("合同法", 44): ("民法典", 502),
    ("合同法", 52): ("民法典", 153),
    ("合同法", 54): ("民法典", 147),
    ("合同法", 58): ("民法典", 157),
    ("合同法", 60): ("民法典", 509),
    ("合同法", 94): ("民法典", 563),
    ("合同法", 97): ("民法典", 566),
    ("合同法", 107): ("民法典", 577),
    ("合同法", 113): ("民法典", 584),
    ("合同法", 114): ("民法典", 585),
    ("合同法", 122): ("民法典", 186),
    ("合同法", 424): ("民法典", 961),
    ("合同法", 426): ("民法典", 963),
    ("合同法", 427): ("民法典", 964),
    ("物权法", 9): ("民法典", 209),
    ("物权法", 106): ("民法典", 311),
    ("物权法", 179): ("民法典", 394),
    ("侵权责任法", 2): ("民法典", 1164),
    ("侵权责任法", 6): ("民法典", 1165),
    ("侵权责任法", 8): ("民法典", 1168),
    ("侵权责任法", 15): ("民法典", 179),
    ("侵权责任法", 16): ("民法典", 1179),
    ("侵权责任法", 26): ("民法典", 1173),
    ("侵权责任法", 34): ("民法典", 1191),
    ("侵权责任法", 36): ("民法典", 1194),
    ("侵权责任法", 37): ("民法典", 1198),
    ("侵权责任法", 65): ("民法典", 1229),
    ("婚姻法", 17): ("民法典", 1062),
    ("婚姻法", 18): ("民法典", 1063),
    ("婚姻法", 32): ("民法典", 1079),
    ("婚姻法", 39): ("民法典", 1087),
    ("继承法", 10): ("民法典", 1127),
    ("继承法", 17): ("民法典", 1134),
    ("担保法", 18): ("民法典", 688),
    ("担保法", 19): ("民法典", 686),
    ("民法总则", 143): ("民法典", 143),
    ("民法总则", 188): ("民法典", 188),
}

_DOMAIN_WORDS = {"民事", "刑事", "行政", "执行", "国家赔偿", "海事", "知识产权", "商事"}


def _extract_domain_and_tags(summary_text: str, title: str) -> tuple[str, list[str]]:
    domain = "其他"
    tags: list[str] = []
    if "关键词：" in summary_text:
        after = summary_text.split("关键词：", 1)[1]
        for stop in ("来源摘要：", "裁判要点", "基本案情"):
            if stop in after:
                after = after.split(stop, 1)[0]
        raw_parts = [p.strip(" \t\r\n、，,;；。") for p in re.split(r"[\n/／、，,;；]+", after)]
        for part in raw_parts:
            if not part or len(part) > 24:
                continue
            if part in _DOMAIN_WORDS and domain == "其他":
                domain = part
            if part not in tags:
                tags.append(part)

    # Supplement with clean cause-of-action keywords from title
    for m in _CAUSE_IN_TITLE_RE.finditer(title):
        cause = m.group(0)
        if cause not in tags:
            tags.append(cause)

    if domain == "其他":
        joined = f"{title} {' '.join(tags)}"
        if any(w in joined for w in ("罪", "刑事", "故意", "盗窃", "诈骗", "受贿")):
            domain = "刑事"
        elif any(w in joined for w in ("行政", "政府", "公安局", "处罚", "拆迁", "登记")):
            domain = "行政"
        elif any(w in joined for w in ("执行", "查封", "拍卖")):
            domain = "执行"
        else:
            domain = "民事"
    return domain, tags[:10]


def _extract_ruling_rules(case_chunks: list[dict[str, Any]], summary_chunk: dict[str, Any] | None) -> list[dict[str, Any]]:
    rules: list[dict[str, Any]] = []
    seen_texts: set[str] = set()

    def add_rule(text: str, chunk_id: str, source_sec: str) -> None:
        clean = re.sub(r"^《[^《》]+》\s*", "", str(text or "").strip())
        clean = re.sub(r"^(?:裁判要点|裁判摘要|裁判要旨|来源摘要)[:：\s]*", "", clean).strip()
        if len(clean) < 18:
            return
        sig = clean[:60]
        if sig in seen_texts:
            return
        seen_texts.add(sig)
        rules.append(
            {
                "rule_id": f"rule:{chunk_id}:{len(rules) + 1}",
                "text": clean[:600],
                "chunk_id": chunk_id,
                "source_section": source_sec,
            }
        )

    # Prefer explicit gist chunks first
    for ch in case_chunks:
        if ch.get("section") == "gist":
            add_rule(str(ch.get("text") or ""), str(ch.get("chunk_id") or ""), "gist")

    # Fallback / supplement from case_summary 来源摘要
    if not rules and summary_chunk is not None:
        txt = str(summary_chunk.get("text") or "")
        if "来源摘要：" in txt:
            add_rule(txt.split("来源摘要：", 1)[1], str(summary_chunk.get("chunk_id") or ""), "case_summary")
        elif "裁判要点" in txt:
            add_rule(txt.split("裁判要点", 1)[1], str(summary_chunk.get("chunk_id") or ""), "case_summary")
        else:
            add_rule(txt, str(summary_chunk.get("chunk_id") or ""), "case_summary")

    return rules[:4]


def _detect_stance(text: str) -> str:
    t = str(text or "")
    has_support = bool(re.search(r"(?:应当支持|予以支持|依法支持|合法有效|构成违约|承担.*责任|有权请求|应当赔偿)", t))
    has_reject = bool(re.search(r"(?:不予支持|不构成违约|无权|不承担|驳回.*诉讼请求|无效|不应支持|不应当)", t))
    if has_support and has_reject:
        return "条件认定/部分支持"
    if has_reject:
        return "驳回/不予支持"
    if has_support:
        return "支持/成立"
    return "规则阐释"


def _extract_conditions(rule_text: str) -> tuple[list[str], list[str]]:
    sentences = [s.strip() for s in re.split(r"[。；;]", rule_text) if len(s.strip()) >= 10]
    for_list: list[str] = []
    against_list: list[str] = []
    for sent in sentences:
        if re.search(r"(?:但是|但|除外|不构成|不予支持|无权|不承担|不得|无效)", sent):
            against_list.append(sent[:140])
        elif re.search(r"(?:应当|可以|有权|合法有效|构成|承担|支持|适用)", sent):
            for_list.append(sent[:140])
    return for_list[:3], against_list[:3]


def _extract_provisions(
    case_chunks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract substantive core provisions (filtering procedural laws) and legacy mappings."""
    # Prioritize relatedLaws, then gist, then reasoning, then gazette body sections
    priority_order = {"relatedLaws": 1, "gist": 2, "reasoning": 3, "case_summary": 4}
    sorted_chunks = sorted(
        case_chunks,
        key=lambda c: priority_order.get(str(c.get("section") or ""), 5 if str(c.get("section") or "").startswith("body_section") else 9),
    )

    core_provisions: list[dict[str, Any]] = []
    legacy_mappings: list[dict[str, Any]] = []
    seen_ka: set[tuple[str, int]] = set()
    seen_legacy: set[tuple[str, int]] = set()

    for ch in sorted_chunks:
        sec = str(ch.get("section") or "")
        is_body = sec.startswith("body_section")
        if sec not in priority_order and not is_body and ch.get("chunk_type") != "case_summary":
            continue
        text = str(ch.get("text") or "")
        for m in _STATUTE_REF_RE.finditer(text):
            lk = norm_law(m.group(1))
            an = parse_article_number(m.group(2))
            if not lk or not an:
                continue
            if is_procedural_law(lk):
                continue
            src_kind = "relatedLaws" if sec == "relatedLaws" else "text_citation"
            if (lk, an) not in seen_ka:
                seen_ka.add((lk, an))
                core_provisions.append(
                    {
                        "law_key": lk,
                        "article_number": an,
                        "source_section": src_kind,
                        "mapped_from_legacy": "",
                    }
                )
            # Check verified legacy -> Civil Code mapping
            mapped = LEGACY_TO_CIVIL_CODE.get((lk, an))
            if mapped is not None:
                mlk, man = mapped
                if (lk, an) not in seen_legacy:
                    seen_legacy.add((lk, an))
                    legacy_mappings.append(
                        {"legacy": [lk, an], "current": [mlk, man]}
                    )
                if (mlk, man) not in seen_ka:
                    seen_ka.add((mlk, man))
                    core_provisions.append(
                        {
                            "law_key": mlk,
                            "article_number": man,
                            "source_section": "legacy_to_civil_code",
                            "mapped_from_legacy": f"{lk}第{an}条",
                        }
                    )
            if len(core_provisions) >= 10:
                break
        if len(core_provisions) >= 10:
            break

    return core_provisions, legacy_mappings


def build_case_graph(case_meta_path: Path, output_path: Path) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with case_meta_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            cid = str(row.get("case_id") or "")
            if cid:
                grouped[cid].append(row)

    cases_out: list[dict[str, Any]] = []
    tag_counter: Counter[str] = Counter()
    prov_counter: Counter[tuple[str, int]] = Counter()
    issue_counter: Counter[str] = Counter()
    legacy_mapped_count = 0
    cases_with_provisions = 0
    cases_with_rules = 0

    for cid, chunks in sorted(grouped.items()):
        summary_chunk = next((c for c in chunks if c.get("chunk_type") == "case_summary"), None)
        first = summary_chunk or chunks[0]
        title = str(first.get("title") or cid).strip()
        case_type = str(first.get("case_type") or "case")
        summary_text = str(summary_chunk.get("text") or "") if summary_chunk else ""

        domain, tags = _extract_domain_and_tags(summary_text, title)
        rules = _extract_ruling_rules(chunks, summary_chunk)
        core_provisions, legacy_mappings = _extract_provisions(chunks)

        if core_provisions:
            cases_with_provisions += 1
        if rules:
            cases_with_rules += 1
        legacy_mapped_count += len(legacy_mappings)

        primary_rule_text = rules[0]["text"] if rules else summary_text[:300]
        stance = _detect_stance(primary_rule_text)
        key_for, key_against = _extract_conditions(primary_rule_text)

        # Normalize primary issue name from cause/tags
        non_domain_tags = [t for t in tags if t not in _DOMAIN_WORDS]
        issue_name = "·".join(non_domain_tags[:2]) if non_domain_tags else (title[:18] or cid)
        issues = [
            {
                "issue_name": issue_name,
                "stance": stance,
                "key_facts_for": key_for,
                "key_facts_against": key_against,
            }
        ]

        bound_chunks = {
            "summary": str(summary_chunk.get("chunk_id") or "") if summary_chunk else "",
            "gist": [str(c.get("chunk_id") or "") for c in chunks if c.get("section") == "gist"][:4],
            "facts": [str(c.get("chunk_id") or "") for c in chunks if c.get("section") == "facts"][:6],
            "reasoning": [str(c.get("chunk_id") or "") for c in chunks if c.get("section") == "reasoning"][:6],
            "related_laws": [str(c.get("chunk_id") or "") for c in chunks if c.get("section") == "relatedLaws"][:4],
        }

        for t in tags:
            tag_counter[t] += 1
        for p in core_provisions:
            prov_counter[(p["law_key"], int(p["article_number"]))] += 1
        issue_counter[issue_name] += 1

        cases_out.append(
            {
                "case_id": cid,
                "title": title,
                "case_type": case_type,
                "domain": domain,
                "stance": stance,
                "tags": tags,
                "ruling_rules": rules,
                "issues": issues,
                "core_provisions": core_provisions,
                "legacy_mappings": legacy_mappings,
                "bound_chunks": bound_chunks,
            }
        )

    payload = {
        "schema_version": "case_ruling_graph_v1",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "stats": {
            "total_cases": len(cases_out),
            "cases_with_ruling_rules": cases_with_rules,
            "cases_with_core_provisions": cases_with_provisions,
            "unique_tags": len(tag_counter),
            "unique_provisions_linked": len(prov_counter),
            "unique_issues": len(issue_counter),
            "legacy_to_civil_code_edges": legacy_mapped_count,
            "top_tags": tag_counter.most_common(12),
            "top_linked_provisions": [[f"{k[0]}第{k[1]}条", v] for k, v in prov_counter.most_common(12)],
        },
        "cases": cases_out,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload["stats"]


def main() -> None:
    case_meta = WORKSPACE / "data" / "indexes" / "cases_qwen37_api_latest" / "meta.jsonl"
    out_path = WORKSPACE / "data" / "indexes" / "cases_qwen37_api_latest" / "case_graph.json"
    stats = build_case_graph(case_meta, out_path)
    print("CASE_GRAPH_STATS:", json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
