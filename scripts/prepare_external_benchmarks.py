"""Convert GitHub STARD and LexRAG benchmarks to local-corpus-aligned evaluation sets.

Outputs under data/evaluation/:
- stard_real_200/:
  - full_covered.jsonl
  - benchmark_200.jsonl (100 single-article + 100 multi-article real 12348 queries)
  - demo_import_30.json (ready for /api/evaluation-cases/import)
  - coverage_report.json
- lexrag_multiturn_200/:
  - full_covered_conversations.jsonl
  - benchmark_200_turns.jsonl (40 complete 5-turn dialogues = 200 turns with history)
  - demo_import_30.json (ready for /api/evaluation-cases/import)
  - coverage_report.json
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from server.legal_graph import parse_article_number

ART_SPLIT_RE = re.compile(r"^(.*?)第([零〇一二两三四五六七八九十百千0-9]+)条")


def norm_law(name: str) -> str:
    clean = str(name or "").strip()
    clean = clean.replace("<", "《").replace(">", "》")
    clean = re.sub(r"\s+", "", clean)
    clean = clean.strip("《》 ")
    clean = clean.replace("《中华人民共和国", "《")
    clean = re.sub(r"（\d{4}.*?）$", "", clean)
    clean = clean.removeprefix("中华人民共和国")
    return clean


def parse_statute_label(label: str) -> tuple[str | None, int | None]:
    s = str(label or "").strip()
    m = ART_SPLIT_RE.search(s)
    if not m:
        return None, None
    lk = norm_law(m.group(1))
    an = parse_article_number(m.group(2))
    return (lk or None), an


def load_local_law_index() -> tuple[dict[tuple[str, int], dict[str, Any]], set[str]]:
    local_meta = WORKSPACE / "data" / "indexes" / "law_qwen37_api_latest" / "meta.jsonl"
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    laws: set[str] = set()
    with local_meta.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            lk = norm_law(d.get("law_name") or d.get("title") or "")
            an = parse_article_number(d.get("article_number") or d.get("article_display") or d.get("title") or "")
            if lk:
                laws.add(lk)
            if lk and an and (lk, an) not in by_key:
                by_key[(lk, an)] = {
                    "law_key": lk,
                    "article_number": an,
                    "law_name": str(d.get("law_name") or lk),
                    "parent_id": str(d.get("parent_id") or d.get("chunk_id") or ""),
                    "title": str(d.get("title") or ""),
                }
    return by_key, laws


def match_local_key(
    local_keys: dict[tuple[str, int], dict[str, Any]],
    lk: str | None,
    an: int | None,
) -> dict[str, Any] | None:
    if not lk or not an:
        return None
    hit = local_keys.get((lk, an))
    if hit is not None:
        return hit
    for (slk, san), info in local_keys.items():
        if san == an and (slk.endswith(lk) or lk.endswith(slk)):
            return info
    return None


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_stard(local_keys: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    src = ROOT / "data" / "evaluation" / "external" / "STARD" / "data" / "queries.json"
    out_dir = ROOT / "data" / "evaluation" / "stard_real_200"
    out_dir.mkdir(parents=True, exist_ok=True)

    queries = json.loads(src.read_text(encoding="utf-8"))
    total = len(queries)
    any_cov = 0
    all_cov = 0
    missing_laws: Counter[str] = Counter()
    covered_rows: list[dict[str, Any]] = []

    for q in queries:
        question = str(q.get("问题") or "").strip()
        raw_names = q.get("match_name") or list((q.get("相关法规") or {}).keys())
        if not question or not raw_names:
            continue
        parsed = [parse_statute_label(x) for x in raw_names]
        matched = [match_local_key(local_keys, lk, an) for lk, an in parsed]
        hits = [m for m in matched if m is not None]
        for (lk, _), m in zip(parsed, matched):
            if m is None and lk:
                missing_laws[lk] += 1
        if hits:
            any_cov += 1
        if len(hits) == len(raw_names):
            all_cov += 1
            dedup_hits: list[dict[str, Any]] = []
            seen_ka: set[tuple[str, int]] = set()
            for h in hits:
                ka = (h["law_key"], h["article_number"])
                if ka not in seen_ka:
                    seen_ka.add(ka)
                    dedup_hits.append(h)
            law_names = list(dict.fromkeys(h["law_key"] for h in dedup_hits))
            covered_rows.append(
                {
                    "id": f"stard-{q.get('query_id')}",
                    "source": "STARD",
                    "question": question,
                    "expected_articles": [[h["law_key"], h["article_number"]] for h in dedup_hits],
                    "expected_parent_ids": [h["parent_id"] for h in dedup_hits if h["parent_id"]],
                    "expected_labels": [f"{h['law_key']}第{h['article_number']}条" for h in dedup_hits],
                    "expected_laws": law_names,
                    "article_count": len(dedup_hits),
                    "category": f"STARD·{law_names[0][:10]}" if law_names else "STARD",
                    "difficulty": "高" if len(dedup_hits) >= 2 else "中",
                    "tags": ["STARD", "12348真实咨询", "多法条" if len(dedup_hits) >= 2 else "单法条"],
                    "expected_intent": "法律咨询",
                    "quality_threshold": 80,
                    "notes": "STARD 真实民众法律咨询基准；期望法条：" + "、".join(
                        f"{h['law_key']}第{h['article_number']}条" for h in dedup_hits[:5]
                    ),
                }
            )

    rng = random.Random(42)
    single = [r for r in covered_rows if r["article_count"] == 1]
    multi = [r for r in covered_rows if r["article_count"] >= 2]
    rng.shuffle(single)
    rng.shuffle(multi)
    sample_200 = single[:100] + multi[:100]
    rng.shuffle(sample_200)

    write_jsonl(out_dir / "full_covered.jsonl", covered_rows)
    write_jsonl(out_dir / "benchmark_200.jsonl", sample_200)

    demo_30 = [
        {
            "id": r["id"],
            "question": r["question"],
            "category": r["category"],
            "difficulty": r["difficulty"],
            "tags": r["tags"],
            "expected_intent": r["expected_intent"],
            "expected_laws": r["expected_laws"],
            "quality_threshold": r["quality_threshold"],
            "notes": r["notes"],
        }
        for r in (multi[:20] + single[:10])
    ]
    (out_dir / "demo_import_30.json").write_text(json.dumps(demo_30, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "benchmark": "STARD (oneal2000/STARD)",
        "total_queries": total,
        "any_article_covered": any_cov,
        "any_article_coverage_rate": round(any_cov / max(1, total), 4),
        "all_articles_covered": all_cov,
        "all_articles_coverage_rate": round(all_cov / max(1, total), 4),
        "single_article_covered": len(single),
        "multi_article_covered": len(multi),
        "sample_200_count": len(sample_200),
        "top_missing_laws": missing_laws.most_common(15),
    }
    (out_dir / "coverage_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def prepare_lexrag(local_keys: dict[tuple[str, int], dict[str, Any]]) -> dict[str, Any]:
    src = ROOT / "data" / "evaluation" / "external" / "LexRAG" / "data" / "dataset.json"
    out_dir = ROOT / "data" / "evaluation" / "lexrag_multiturn_200"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = json.loads(src.read_text(encoding="utf-8"))
    total_convs = len(dataset)
    total_turns = 0
    turns_with_art = 0
    turns_any = 0
    turns_all = 0
    missing_laws: Counter[str] = Counter()
    covered_convs: list[dict[str, Any]] = []

    for conv in dataset:
        cid = conv.get("id")
        turns = conv.get("conversation") or []
        conv_ok = True
        parsed_turns: list[dict[str, Any]] = []
        for t_idx, t in enumerate(turns, 1):
            total_turns += 1
            user_q = str(t.get("user") or "").strip()
            arts = t.get("article") or []
            if not arts:
                conv_ok = False
                continue
            turns_with_art += 1
            parsed = [parse_statute_label(x) for x in arts]
            matched = [match_local_key(local_keys, lk, an) for lk, an in parsed]
            hits = [m for m in matched if m is not None]
            for (lk, _), m in zip(parsed, matched):
                if m is None and lk:
                    missing_laws[lk] += 1
            if hits:
                turns_any += 1
            if len(hits) == len(arts):
                turns_all += 1
                dedup_hits: list[dict[str, Any]] = []
                seen_ka: set[tuple[str, int]] = set()
                for h in hits:
                    ka = (h["law_key"], h["article_number"])
                    if ka not in seen_ka:
                        seen_ka.add(ka)
                        dedup_hits.append(h)
                parsed_turns.append(
                    {
                        "turn": t_idx,
                        "user": user_q,
                        "reference_answer": str(t.get("assistant") or "").strip(),
                        "expected_articles": [[h["law_key"], h["article_number"]] for h in dedup_hits],
                        "expected_parent_ids": [h["parent_id"] for h in dedup_hits if h["parent_id"]],
                        "expected_labels": [f"{h['law_key']}第{h['article_number']}条" for h in dedup_hits],
                        "expected_laws": list(dict.fromkeys(h["law_key"] for h in dedup_hits)),
                    }
                )
            else:
                conv_ok = False
        if conv_ok and len(parsed_turns) == len(turns) and len(parsed_turns) >= 5:
            covered_convs.append({"conv_id": cid, "turns": parsed_turns})

    rng = random.Random(42)
    shuffled_convs = list(covered_convs)
    rng.shuffle(shuffled_convs)
    selected_40 = shuffled_convs[:40]

    turn_rows: list[dict[str, Any]] = []
    for conv in selected_40:
        cid = conv["conv_id"]
        history_users: list[str] = []
        history_pairs: list[dict[str, str]] = []
        for t in conv["turns"][:5]:
            user_q = t["user"]
            # Context-enriched query simulating multi-turn user history accumulation
            context_query = (
                user_q
                if not history_users
                else f"前情咨询：{'；'.join(history_users[-3:])}\n当前追问：{user_q}"
            )
            turn_rows.append(
                {
                    "id": f"lexrag-{cid}-t{t['turn']}",
                    "source": "LexRAG",
                    "conv_id": cid,
                    "turn": t["turn"],
                    "question": user_q,
                    "question_with_history": context_query,
                    "history": list(history_pairs),
                    "expected_articles": t["expected_articles"],
                    "expected_parent_ids": t["expected_parent_ids"],
                    "expected_labels": t["expected_labels"],
                    "expected_laws": t["expected_laws"],
                    "reference_answer": t["reference_answer"],
                    "category": f"LexRAG·第{t['turn']}轮",
                    "difficulty": "高" if t["turn"] >= 3 else "中",
                    "tags": ["LexRAG", "多轮法律咨询", f"Turn-{t['turn']}"],
                    "expected_intent": "法律咨询",
                    "quality_threshold": 80,
                    "notes": "LexRAG 多轮真实咨询基准；期望法条：" + "、".join(t["expected_labels"][:5]),
                }
            )
            history_users.append(user_q)
            history_pairs.append({"user": user_q, "assistant": t["reference_answer"][:180]})

    write_jsonl(out_dir / "full_covered_conversations.jsonl", covered_convs)
    write_jsonl(out_dir / "benchmark_200_turns.jsonl", turn_rows)

    # Pick 30 diverse turns (15 Turn-1 standalone + 15 Turn-3/4/5 with context) for UI batch eval
    t1 = [r for r in turn_rows if r["turn"] == 1][:15]
    t_late = [r for r in turn_rows if r["turn"] >= 3][:15]
    demo_30 = [
        {
            "id": r["id"],
            "question": r["question_with_history"] if r["turn"] >= 2 else r["question"],
            "category": r["category"],
            "difficulty": r["difficulty"],
            "tags": r["tags"],
            "expected_intent": r["expected_intent"],
            "expected_laws": r["expected_laws"],
            "quality_threshold": r["quality_threshold"],
            "notes": r["notes"],
        }
        for r in (t1 + t_late)
    ]
    (out_dir / "demo_import_30.json").write_text(json.dumps(demo_30, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "benchmark": "LexRAG (CSHaitao/LexRAG)",
        "total_conversations": total_convs,
        "total_turns": total_turns,
        "turns_with_article": turns_with_art,
        "turns_any_covered": turns_any,
        "turns_any_coverage_rate": round(turns_any / max(1, turns_with_art), 4),
        "turns_all_covered": turns_all,
        "turns_all_coverage_rate": round(turns_all / max(1, turns_with_art), 4),
        "full_5turn_conversations_covered": len(covered_convs),
        "sample_conversations": len(selected_40),
        "sample_turns": len(turn_rows),
        "top_missing_laws": missing_laws.most_common(15),
    }
    (out_dir / "coverage_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    local_keys, local_laws = load_local_law_index()
    print(f"Loaded local law index: {len(local_laws)} laws, {len(local_keys)} unique (law, article) pairs")
    stard_report = prepare_stard(local_keys)
    lexrag_report = prepare_lexrag(local_keys)
    print("STARD_REPORT:", json.dumps(stard_report, ensure_ascii=False))
    print("LEXRAG_REPORT:", json.dumps(lexrag_report, ensure_ascii=False))


if __name__ == "__main__":
    main()
