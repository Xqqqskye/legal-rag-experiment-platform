"""Official Benchmark Reproduction of RUC-NLPIR/LawThinker-agent (arXiv:2602.12056, Table 2).

Evaluates 3 controlled paradigms on the EXACT official static benchmarks and tasks specified in
Appendix C of LawThinker (arXiv:2602.12056v1):
  1. Official LawBench (`open-compass/LawBench`, zero-shot): tasks 1-1, 1-2, 3-1, 3-2, 3-6
     - Scored using LawBench's LITERAL official `evaluation_functions`:
       * 1-1 (ftcs, 法条背诵): official ROUGE-L
       * 1-2 (jec_kd, 司考知识单选): official multi_choice_judge Accuracy
       * 3-1 (ljp_article, 刑法法条预测): official exact article-set F1
       * 3-2 (cjft, 情景法条识别): official ROUGE-L
       * 3-6 (jec_ac, 司考案例分析单选): official multi_choice_judge Accuracy
  2. Official LexEval (`CSHaitao/LexEval`): tasks 1_1, 1_2, 3_1, 3_2, 3_4
     - Scored using LexEval's LITERAL official `find_valid_substrings` exact Accuracy.

Compares 3 Arms on the SAME backbone (`qwen3.8-flash`) and SAME 200 official questions
(100 stratified LawBench + 100 stratified LexEval, 20 per task):
  - Arm 1: Direct Reasoning (bare qwen3.8-flash, zero retrieval)
  - Arm 2: Workflow RAG (single-pass Hybrid FAISS+ES BM25+RRF + gte-rerank-v2)
  - Arm 3: LawThinker Harness (Explore [Exact Statute Tool + Hybrid + gte-rerank-v2 + SAT-Graph]
           -> Atomic 3-Axis DeepVerifier -> Hop-2 Re-Explore -> Verified Memorize -> Grounded Answer)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from elasticsearch import Elasticsearch

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
load_dotenv(ROOT / ".env", override=False)
load_dotenv(WORKSPACE / ".env", override=False)
sys.path.insert(0, str(ROOT))

# Add official LawBench evaluation directory to sys.path for literal official scorers
LAWBENCH_EVAL_DIR = ROOT / "data" / "evaluation" / "external" / "LawBench" / "evaluation"
sys.path.insert(0, str(LAWBENCH_EVAL_DIR))

from evaluation_functions import cjft, ftcs, jec_ac, jec_kd, ljp_article  # type: ignore  # noqa: E402

from server.legal_graph import LegalKnowledgeGraph, normalize_law_key, parse_article_number  # noqa: E402
from server.law_thinker_harness import VerifiedMemoryStore  # noqa: E402
from server.pipeline import complete_json, llm_client  # noqa: E402
from server.qwen37_retrieval import Qwen37APIEmbedder, retrieve_evidence, rrf_candidates  # noqa: E402
from server.reranker import _dashscope_gte_rerank  # noqa: E402


# Official LawThinker Paper Table 2 published numbers (Qwen3-32B, arXiv:2602.12056v1)
PAPER_TABLE_2 = {
    "Direct Reasoning": {"LawBench": 52.0, "LexEval": 67.1, "Unilaw-R1-Eval": 48.3, "Avg_all3": 55.8, "Avg_2": 59.55},
    "ReAct": {"LawBench": 56.2, "LexEval": 68.6, "Unilaw-R1-Eval": 51.3, "Avg_all3": 58.7, "Avg_2": 62.40},
    "Plan-and-Solve": {"LawBench": 57.9, "LexEval": 66.6, "Unilaw-R1-Eval": 50.3, "Avg_all3": 58.3, "Avg_2": 62.25},
    "Plan-and-Execute": {"LawBench": 57.0, "LexEval": 68.1, "Unilaw-R1-Eval": 52.0, "Avg_all3": 59.0, "Avg_2": 62.55},
    "Search-o1": {"LawBench": 55.3, "LexEval": 69.0, "Unilaw-R1-Eval": 49.7, "Avg_all3": 58.0, "Avg_2": 62.15},
    "LawThinker": {"LawBench": 62.0, "LexEval": 71.1, "Unilaw-R1-Eval": 53.7, "Avg_all3": 62.3, "Avg_2": 66.55},
}

LAWBENCH_TASKS = ["1-1", "1-2", "3-1", "3-2", "3-6"]
LEXEVAL_TASKS = ["1_1", "1_2", "3_1", "3_2", "3_4"]

# LexEval official option extractor (from CSHaitao/LexEval code/evaluation/process.py)
def lexeval_find_valid_substrings(s: str) -> str:
    s = str(s or "").split("解析")[0].split("分析")[0]
    s = (
        s.replace("、", "")
        .replace(".", "")
        .replace(",", "")
        .replace(";", "")
        .replace("，", "")
        .replace("和", "")
        .replace(", ", "")
        .replace(" ", "")
    )
    substrings = re.findall(r"[ABCDE]{1,5}", s)
    valid = [sub for sub in substrings if len(sub) == len(set(sub))]
    joined = "".join(valid)
    return "".join(OrderedDict.fromkeys(joined))


def extract_tag_or_clean(raw: str, open_tag: str, close_tag: str = "<eoa>") -> str:
    s = str(raw or "").strip()
    m = re.search(re.escape(open_tag) + r"\s*(.*?)\s*" + re.escape(close_tag), s, re.DOTALL)
    if m:
        return m.group(1).strip()
    return s


# =====================================================================
# Exact Statute + Article Lookup Tool (Local 30,132-chunk Law Index)
# =====================================================================
_ARTICLE_REF_RE = re.compile(
    r"([《〈]?[\u4e00-\u9fff（）()]{2,42}?[》〉]?)\s*第([零〇一二两三四五六七八九十百千0-9]+)条"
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


class StatuteExactIndex:
    """In-memory exact lookup over local law_qwen37_api_latest/meta.jsonl."""

    def __init__(self, meta_path: Path) -> None:
        self.by_key_art: dict[tuple[str, int], dict[str, Any]] = {}
        self.all_law_keys: list[str] = []
        law_key_set: set[str] = set()
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                lk = normalize_law_key(d.get("normalized_law_key") or d.get("law_name") or d.get("title") or "")
                an = parse_article_number(d.get("article_number") or d.get("article_display"))
                if not lk or not an:
                    continue
                law_key_set.add(lk)
                prev = self.by_key_art.get((lk, an))
                # Prefer current / latest effective_date / first chunk
                if prev is None:
                    self.by_key_art[(lk, an)] = d
                else:
                    prev_cur = str(prev.get("temporal_status") or "") == "current"
                    new_cur = str(d.get("temporal_status") or "") == "current"
                    if (new_cur and not prev_cur) or (
                        new_cur == prev_cur
                        and str(d.get("effective_date") or "") > str(prev.get("effective_date") or "")
                    ):
                        self.by_key_art[(lk, an)] = d
        # Longest keys first for suffix matching
        self.all_law_keys = sorted(law_key_set, key=len, reverse=True)

    def _match_law_key(self, raw_name: str) -> str | None:
        cand = str(raw_name or "").strip().strip("《》〈〉")
        # Strip LawBench category prefix if present
        for pref in _CATEGORY_PREFIXES:
            if cand.startswith(pref) and len(cand) > len(pref) + 1:
                cand = cand[len(pref) :]
                break
        if cand in _LAW_ALIASES:
            return _LAW_ALIASES[cand]
        norm = normalize_law_key(cand)
        if norm in _LAW_ALIASES:
            norm = _LAW_ALIASES[norm]
        if any(k == norm for k in self.all_law_keys):
            return norm
        # Suffix match against known law keys (handles prefixes like "我国", "根据", "某地")
        for k in self.all_law_keys:
            if len(k) >= 2 and norm.endswith(k):
                return k
        # Substring fallback if cand is specific enough (>=4 chars)
        if len(norm) >= 4:
            for k in self.all_law_keys:
                if norm in k:
                    return k
        return None

    def lookup(self, law_raw: str, art_num: int) -> dict[str, Any] | None:
        lk = self._match_law_key(law_raw)
        if not lk:
            return None
        doc = self.by_key_art.get((lk, art_num))
        if doc is None:
            return None
        return {
            "law_name": str(doc.get("law_name") or doc.get("title") or lk),
            "title": str(doc.get("title") or doc.get("law_name") or lk),
            "article_number": str(art_num),
            "article_display": str(doc.get("article_display") or f"第{art_num}条"),
            "effective_date": str(doc.get("effective_date") or ""),
            "body_text": str(doc.get("body_text") or ""),
            "text": str(doc.get("text") or doc.get("body_text") or ""),
            "source_tag": "exact_statute_lookup",
            "chunk_id": str(doc.get("chunk_id") or ""),
        }

    def lookup_from_text(self, text: str, max_hits: int = 6) -> list[dict[str, Any]]:
        hits: list[dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()
        for m in _ARTICLE_REF_RE.finditer(str(text or "")):
            raw_law = m.group(1)
            an = parse_article_number(m.group(2))
            if not an or an > 2000:
                continue
            doc = self.lookup(raw_law, an)
            if doc is not None:
                key = (normalize_law_key(doc["law_name"]), an)
                if key not in seen:
                    seen.add(key)
                    hits.append(doc)
                    if len(hits) >= max_hits:
                        break
        return hits


# =====================================================================
# Prompts for All 3 Arms (Fair, Identical Output JSON Schema!)
# =====================================================================
STATIC_DEEP_VERIFIER_PROMPT = """你是中国法律 DeepVerifier（对应 LawThinker-agent 三维原子核验器）。只输出 JSON，不要输出 Markdown。
给你一道中国法律基准题（可能含选项）和检索到的候选法条列表。
请从三个维度严格审查候选法条：
1. **知识准确性（knowledge_accuracy）**：法条编号与正文是否准确匹配题目/选项所指法条；对于法条选择题（如选项直接列出刑法第X条），仅放行与选项条号精确一致的条文，剔除邻近罪名干扰条文；
2. **事实-法条相关性（fact_law_relevance）**：候选法条是否真正直接决定本题答案（或对应选项正误），剔除泛泛相关、张冠李戴或不同部门法的干扰条文；
3. **程序与选项完备性（procedural_compliance）**：若题目涉及具体罪名、特定法条、多选各选项考点，当前候选是否足以直接定案，还是遗漏关键法条需要二轮精准补检。

输出字段固定为：
- verified_ids: 整数数组（从候选列表 `id` 中选出真正直接有用的法条编号，最多 5 条；若全部无关/跑偏则为空数组 `[]`）
- fact_law_relevance_score: 0~100 整数（当前已核验法条对解出本题的直接覆盖度）
- needs_re_explore: 布尔值（若当前缺失关键实体法条/准确条号且通过更精准法律检索词可补回时为 true；若本题属纯法理学概念题或本地法条库已精准命中则 false）
- rewrite_query: 字符串（仅当 `needs_re_explore=true` 时给出精准的中国法言法语检索词，可含具体法律名与关键词/条号；否则为空字符串）
- verdict: 一句话核验结论（<=50字）
"""


def _build_task_system_prompt(bench: str, task: str, with_rag: bool, is_harness: bool) -> str:
    evidence_rule = ""
    if is_harness:
        evidence_rule = (
            "\n下面附带经过【DeepVerifier 三维核验放行】的法条依据（若为空说明本地法库无直接对应条文，请依靠扎实中国法学知识严谨推理）。"
            "凡是已核验法条有明确原文的，必须严格以法条原文与条号为准，严禁脱离核验法条凭记忆臆测。"
        )
    elif with_rag:
        evidence_rule = "\n下面附带初步检索到的参考法条，请结合参考法条与法律知识作答。"

    if bench == "LawBench" and task == "1-1":
        return (
            "你是中国法律法条精确记忆与检索专家。只输出 JSON：{\"analysis\": \"简要核对\", \"answer\": \"法条正文\"}。"
            + evidence_rule
            + "\n注意：`answer` 字段只需直接输出该法条的完整原文内容（不要加多余开场白或“答案:”前缀）。"
        )
    if bench == "LawBench" and task == "3-2":
        return (
            "你是中国法律情景法条适用专家。只输出 JSON：{\"analysis\": \"简要分析\", \"answer\": \"根据《某法》第X条，...\"}。"
            + evidence_rule
            + "\n注意：`answer` 字段直接给出“根据《具体法律名称》第X条，[核心条文内容]”，每个场景仅聚焦最核心的一条法律依据，简洁准确。"
        )
    if bench == "LawBench" and task == "3-1":
        return (
            "你是中国刑法法条预测专家。只输出 JSON：{\"analysis\": \"逐一核对罪名与刑法分则/总则对应条号\", \"answer\": \"[法条]刑法第X条<eoa>\"}。"
            + evidence_rule
            + "\n注意：只需给出案件直接适用的刑法分则罪名条号（若有数罪或明示总则加重情节可并用顿号分隔，如 `[法条]刑法第264条<eoa>`），不要滥填大量无关总则条文。"
        )
    if bench == "LawBench" and task in ("1-2", "3-6"):
        return (
            "你是中国国家统一法律职业资格考试（法考）单选题专家。只输出 JSON：{\"analysis\": \"逐项排除分析A/B/C/D\", \"answer\": \"[正确答案]X<eoa>\"}。"
            + evidence_rule
            + "\n注意：本题为**单选题**，只能选一个字母（A/B/C/D），`answer` 必须严格写成 `[正确答案]A<eoa>` 格式（替换A为唯一正确选项）。"
        )
    if bench == "LexEval":
        if task in ("1_1", "3_4"):
            return (
                "你是中国法律职业资格考试选择题专家。只输出 JSON：{\"analysis\": \"逐项核验A/B/C/D正误\", \"answer\": \"选项字母\"}。"
                + evidence_rule
                + "\n注意：本题可能是**单选题**也可能是**多选题**！请逐项严谨判断每个选项的对错，将所有正确选项的字母按字母序拼接写入 `answer`（例如 `B` 或 `AD` 或 `ABCD`），不要包含任何其他文字。"
            )
        return (
            "你是中国法律选择题专家。只输出 JSON：{\"analysis\": \"逐项核验A/B/C/D\", \"answer\": \"唯一正确选项字母\"}。"
            + evidence_rule
            + "\n注意：本题为**单选题**，`answer` 只输出单个大写字母（如 `A`、`B`、`C` 或 `D`），不要包含任何其他文字。"
        )
    return "你是中国法律专家。只输出 JSON：{\"analysis\": \"...\", \"answer\": \"...\"}。"


def _dedup_docs(docs: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for d in docs:
        lk = normalize_law_key(d.get("law_name") or d.get("title") or "")
        an = parse_article_number(d.get("article_number") or d.get("article_display") or d.get("title"))
        key = (lk, an or 0)
        if lk and an and key in seen:
            continue
        if lk and an:
            seen.add(key)
        out.append(d)
        if len(out) >= limit:
            break
    return out


def _format_docs_for_prompt(docs: list[dict[str, Any]], max_chars_each: int = 420) -> str:
    if not docs:
        return "（无直接匹配的已核验法条，请依据严谨中国法律知识推理）"
    lines = []
    for idx, d in enumerate(docs, 1):
        lname = str(d.get("law_name") or d.get("title") or "").strip()
        adisp = str(d.get("article_display") or "").strip()
        header = f"《{lname}》{adisp}" if (lname and adisp) else lname
        tag = f" [{d.get('source_tag')}]" if d.get("source_tag") else ""
        body = str(d.get("body_text") or d.get("text") or "").strip()[:max_chars_each]
        lines.append(f"[{idx}] {header}{tag}\n{body}")
    return "\n\n".join(lines)


def _sample_uniform(rows: list[dict[str, Any]], n: int) -> list[tuple[int, dict[str, Any]]]:
    total = len(rows)
    if n >= total:
        return list(enumerate(rows))
    step = total / n
    return [(int(i * step), rows[int(i * step)]) for i in range(n)]


def build_official_dataset(per_task: int = 20) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    lb_dir = ROOT / "data" / "evaluation" / "external" / "LawBench" / "data" / "zero_shot"
    for t in LAWBENCH_TASKS:
        rows = json.loads((lb_dir / f"{t}.json").read_text(encoding="utf-8"))
        for orig_idx, row in _sample_uniform(rows, per_task):
            items.append(
                {
                    "uid": f"LawBench_{t}_{orig_idx}",
                    "bench": "LawBench",
                    "task": t,
                    "orig_idx": orig_idx,
                    "instruction": str(row.get("instruction") or ""),
                    "question": str(row.get("question") or ""),
                    "gold": str(row.get("answer") or ""),
                }
            )
    le_dir = ROOT / "data" / "evaluation" / "external" / "LexEval" / "data"
    for t in LEXEVAL_TASKS:
        raw_txt = (le_dir / f"{t}.json").read_text(encoding="utf-8").strip()
        if raw_txt.startswith("["):
            rows = json.loads(raw_txt)
        else:
            rows = [json.loads(line) for line in raw_txt.splitlines() if line.strip()]
        for orig_idx, row in _sample_uniform(rows, per_task):
            items.append(
                {
                    "uid": f"LexEval_{t}_{orig_idx}",
                    "bench": "LexEval",
                    "task": t,
                    "orig_idx": orig_idx,
                    "instruction": str(row.get("instruction") or ""),
                    "question": str(row.get("input") or ""),
                    "gold": str(row.get("answer") or "").strip(),
                }
            )
    return items


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-task", type=int, default=20, help="Uniform samples per task (default 20 -> 100 LawBench + 100 LexEval)")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent workers")
    parser.add_argument("--model", type=str, default="qwen3.8-flash", help="Backbone model")
    parser.add_argument("--fresh", action="store_true", help="Ignore existing checkpoint")
    parser.add_argument("--retry-empty", action="store_true", help="Re-run only items where any arm had empty answer")
    parser.add_argument("--out-dir", type=str, default="", help="Custom output directory (defaults to model-based dir)")
    args = parser.parse_args()

    if args.out_dir:
        out_dir = Path(args.out_dir)
        if not out_dir.is_absolute():
            out_dir = ROOT / out_dir
    else:
        slug = re.sub(r"[^a-zA-Z0-9]+", "_", args.model).strip("_").lower()
        out_dir = ROOT / "data" / "evaluation" / (
            "official_lawbench_lexeval_repro" if slug == "qwen3_8_flash" else f"official_lawbench_lexeval_{slug}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "results_checkpoint.jsonl"
    report_path = out_dir / "repro_report.json"

    if args.fresh and ckpt_path.exists():
        ckpt_path.unlink()

    print(f"[Init] Loading official LawBench ({LAWBENCH_TASKS}) + LexEval ({LEXEVAL_TASKS}), per_task={args.per_task}...")
    dataset = build_official_dataset(per_task=args.per_task)
    print(f"[Init] Loaded {len(dataset)} official benchmark items.")

    # Load existing checkpoint
    done_map: dict[str, dict[str, Any]] = {}
    if ckpt_path.exists():
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if args.retry_empty and any(
                    not str(rec.get(a, {}).get("answer") or "").strip()
                    for a in ("direct", "workflow_rag", "lawthinker")
                ):
                    continue
                done_map[str(rec["uid"])] = rec
        print(f"[Init] Resuming with {len(done_map)}/{len(dataset)} valid items already completed.")

    # Initialize local LegalRAG stack (FAISS + ES BM25 + Exact Statute Index + SAT-Graph + DashScope Rerank)
    law_index_dir = WORKSPACE / "data" / "indexes" / "law_qwen37_api_latest"
    meta_path = law_index_dir / "meta.jsonl"
    exact_idx = StatuteExactIndex(meta_path)
    print(f"[Init] StatuteExactIndex ready: {len(exact_idx.by_key_art)} exact (law, article) entries across {len(exact_idx.all_law_keys)} laws.")

    es = Elasticsearch(os.getenv("ES_URL", "http://127.0.0.1:9200"), request_timeout=25)
    assert es.ping(), "Elasticsearch not reachable on http://127.0.0.1:9200!"
    emb = Qwen37APIEmbedder()
    law_graph = LegalKnowledgeGraph(emb.law_index.metadata, hierar_dir=WORKSPACE / "data" / "indexes" / "law_hierar_graph")
    rrf_k = int(os.getenv("RRF_K", "60"))
    client, _, _ = llm_client()
    dashscope_key = os.getenv("DASHSCOPE_API_KEY", "")

    # Thread-safe verified memory store + checkpoint writer
    mem_lock = threading.Lock()
    ckpt_lock = threading.Lock()
    verified_mem = VerifiedMemoryStore()

    def hybrid_retrieve(query: str, top_k: int = 5, use_rerank: bool = True) -> list[dict[str, Any]]:
        q_clean = str(query or "").strip()[:500]
        if not q_clean:
            return []
        try:
            lb, ld, _, _, _ = retrieve_evidence(
                es,
                emb,
                q_clean,
                include_dense=True,
                include_bm25=True,
                include_cases=False,
            )
            cands = _dedup_docs(rrf_candidates(lb, ld, [], rrf_k, query=q_clean, max_per_ji=2), limit=12)
        except Exception:
            cands = []
        if not cands:
            return []
        if use_rerank and dashscope_key:
            try:
                reranked = _dashscope_gte_rerank(
                    q_clean,
                    cands[:12],
                    top_n=top_k,
                    model_name="gte-rerank-v2",
                )
                if reranked:
                    return reranked[:top_k]
            except Exception:
                pass
        return cands[:top_k]

    def call_answer_json(sys_p: str, user_p: str, max_tokens: int = 1600) -> dict[str, Any]:
        concise_sys = sys_p + "\n重要：`analysis` 务必精简控制在 120 字以内，确保输出完整合法 JSON 且 `answer` 字段绝不为空。"
        for attempt in range(3):
            try:
                obj = complete_json(client, args.model, concise_sys, user_p, max_tokens=max_tokens)
                obj.pop("_usage", None)
                ans = str(obj.get("answer") or "").strip()
                if ans:
                    return {"analysis": str(obj.get("analysis") or "")[:300], "answer": ans}
            except Exception:
                pass
            time.sleep(1.0 * (attempt + 1))
        # Deterministic plain-text fallback if JSON parser failed
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": sys_p + "\n请直接只输出最终答案，不要输出长篇解释。"},
                    {"role": "user", "content": user_p},
                ],
                temperature=0.0,
                max_tokens=300,
                extra_body={"enable_thinking": False},
            )
            raw = str(resp.choices[0].message.content or "").strip()
            return {"analysis": "plain_fallback", "answer": raw}
        except Exception as exc:
            return {"analysis": f"err:{str(exc)[:60]}", "answer": ""}

    def run_deep_verifier(question: str, candidates: list[dict[str, Any]]) -> dict[str, Any]:
        cand_pack = []
        for idx, d in enumerate(candidates, 1):
            lname = str(d.get("law_name") or d.get("title") or "").strip()
            adisp = str(d.get("article_display") or "").strip()
            cand_pack.append(
                {
                    "id": idx,
                    "label": f"《{lname}》{adisp}" if (lname and adisp) else lname,
                    "source": str(d.get("source_tag") or "hybrid"),
                    "text": str(d.get("body_text") or d.get("text") or "")[:340],
                }
            )
        payload = json.dumps({"question": question[:1400], "candidate_statutes": cand_pack}, ensure_ascii=False)
        for attempt in range(2):
            try:
                res = complete_json(client, args.model, STATIC_DEEP_VERIFIER_PROMPT, payload, max_tokens=360)
                res.pop("_usage", None)
                valid_ids = set(range(1, len(candidates) + 1))
                v_ids = [int(i) for i in (res.get("verified_ids") or []) if isinstance(i, int) and i in valid_ids]
                return {
                    "verified_ids": v_ids[:5],
                    "relevance_score": max(0, min(100, int(res.get("fact_law_relevance_score") or 0))),
                    "needs_re_explore": bool(res.get("needs_re_explore", False)),
                    "rewrite_query": str(res.get("rewrite_query") or "").strip()[:180],
                    "verdict": str(res.get("verdict") or "")[:100],
                }
            except Exception:
                time.sleep(1.0)
        return {
            "verified_ids": list(range(1, min(4, len(candidates) + 1))),
            "relevance_score": 60,
            "needs_re_explore": False,
            "rewrite_query": "",
            "verdict": "fallback",
        }

    def process_item(item: dict[str, Any]) -> dict[str, Any]:
        uid = item["uid"]
        bench = item["bench"]
        task = item["task"]
        q_full = f"{item['instruction']}\n{item['question']}".strip()
        q_body = item["question"]

        # ---------------- Arm 1: Direct Reasoning ----------------
        t0 = time.perf_counter()
        sys_direct = _build_task_system_prompt(bench, task, with_rag=False, is_harness=False)
        res_direct = call_answer_json(sys_direct, q_full)
        t_direct = round(time.perf_counter() - t0, 2)

        # ---------------- Arm 2: Workflow RAG (single-pass Hybrid + gte-rerank-v2) ----------------
        t1 = time.perf_counter()
        wf_docs = hybrid_retrieve(q_body, top_k=5, use_rerank=True)
        sys_wf = _build_task_system_prompt(bench, task, with_rag=True, is_harness=False)
        user_wf = f"{q_full}\n\n【参考法条】\n{_format_docs_for_prompt(wf_docs)}"
        res_wf = call_answer_json(sys_wf, user_wf)
        t_wf = round(time.perf_counter() - t1, 2)

        # ---------------- Arm 3: LawThinker Harness (Explore -> DeepVerifier -> Re-Explore -> Memorize) ----------------
        t2 = time.perf_counter()
        # Hop 1 Explore: Exact Statute Lookup (question + options) + Hybrid + SAT-Graph
        exact_hits = exact_idx.lookup_from_text(q_body, max_hits=5)
        # Reuse verified memory if exact match already stored
        mem_reused = False
        if exact_hits:
            with mem_lock:
                existing_keys = {
                    (normalize_law_key(x["law_name"]), int(x["article_number"]))
                    for x in verified_mem.knowledge_memory
                }
                for eh in exact_hits:
                    k = (normalize_law_key(eh["law_name"]), parse_article_number(eh["article_number"]) or 0)
                    if k in existing_keys:
                        mem_reused = True
                        break

        # Combine exact hits + hybrid hits (reuse wf_docs for Hop-1 hybrid to save duplicate embedding cost!)
        hop1_cands = _dedup_docs(exact_hits + wf_docs, limit=7)
        if hop1_cands:
            try:
                added_g, _ = law_graph.expand(hop1_cands[:3], max_hops=1, max_added=2, question=q_body)
                for ag in added_g:
                    ag["source_tag"] = "sat_graph_expand"
                hop1_cands = _dedup_docs(hop1_cands + added_g, limit=8)
            except Exception:
                pass

        # Hop 1 Atomic DeepVerifier
        v1 = run_deep_verifier(q_body, hop1_cands)
        verified_docs = [hop1_cands[i - 1] for i in v1["verified_ids"]]

        # Hop 2 Closed-Loop Re-Explore if DeepVerifier flags insufficient/missing key statute
        re_explored = False
        hop2_verdict = ""
        if v1["needs_re_explore"] and v1["rewrite_query"]:
            re_explored = True
            rq = v1["rewrite_query"]
            ex2 = exact_idx.lookup_from_text(rq, max_hits=4)
            hy2 = hybrid_retrieve(rq, top_k=5, use_rerank=True)
            hop2_cands = _dedup_docs(ex2 + hy2, limit=7)
            if hop2_cands:
                v2 = run_deep_verifier(q_body, hop2_cands)
                hop2_verdict = v2["verdict"]
                v2_docs = [hop2_cands[i - 1] for i in v2["verified_ids"]]
                verified_docs = _dedup_docs(verified_docs + v2_docs, limit=6)

        # Memorize ONLY DeepVerifier-approved statutes (zero unverified pollution!)
        if verified_docs:
            with mem_lock:
                verified_mem.store_verified_knowledge(verified_docs)

        # Final Grounded Answer (Notice: if verified_docs == [], abstain retrieval cleanly!)
        sys_lt = _build_task_system_prompt(bench, task, with_rag=True, is_harness=True)
        user_lt = f"{q_full}\n\n【DeepVerifier 已核验法条依据】\n{_format_docs_for_prompt(verified_docs)}"
        res_lt = call_answer_json(sys_lt, user_lt)
        t_lt = round(time.perf_counter() - t2, 2)

        return {
            "uid": uid,
            "bench": bench,
            "task": task,
            "orig_idx": item["orig_idx"],
            "question_preview": q_body[:160],
            "gold": item["gold"],
            "direct": {"answer": res_direct["answer"], "elapsed_sec": t_direct},
            "workflow_rag": {"answer": res_wf["answer"], "elapsed_sec": t_wf},
            "lawthinker": {
                "answer": res_lt["answer"],
                "elapsed_sec": t_lt,
                "exact_hits_count": len(exact_hits),
                "verified_count": len(verified_docs),
                "abstained_retrieval": len(verified_docs) == 0,
                "re_explored": re_explored,
                "mem_reused": mem_reused,
                "v1_score": v1["relevance_score"],
                "v1_verdict": v1["verdict"],
                "hop2_verdict": hop2_verdict,
            },
        }

    todo = [it for it in dataset if it["uid"] not in done_map]
    print(f"[Run] Processing {len(todo)} remaining items with {args.workers} workers (model={args.model})...")
    t_start = time.perf_counter()
    completed = len(done_map)

    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(process_item, it): it["uid"] for it in todo}
            for fut in as_completed(futs):
                rec = fut.result()
                done_map[rec["uid"]] = rec
                completed += 1
                with ckpt_lock:
                    with ckpt_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if completed % 10 == 0 or completed == len(dataset):
                    el = time.perf_counter() - t_start
                    print(
                        f"  [{completed}/{len(dataset)}] {rec['uid']} | "
                        f"direct={rec['direct']['answer'][:18]!r} | "
                        f"wf={rec['workflow_rag']['answer'][:18]!r} | "
                        f"lt={rec['lawthinker']['answer'][:18]!r} | "
                        f"re_exp={rec['lawthinker']['re_explored']} | {el:.1f}s",
                        flush=True,
                    )

    # =====================================================================
    # Official Scoring (Literal LawBench & LexEval Evaluators!)
    # =====================================================================
    ordered_recs = [done_map[it["uid"]] for it in dataset]
    arms = ["direct", "workflow_rag", "lawthinker"]
    lb_funcs = {
        "1-1": ftcs.compute_ftcs,
        "1-2": jec_kd.compute_jec_kd,
        "3-1": ljp_article.compute_ljp_article,
        "3-2": cjft.compute_cjft,
        "3-6": jec_ac.compute_jec_ac,
    }

    summary: dict[str, Any] = {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "model": args.model,
            "per_task_samples": args.per_task,
            "total_items": len(ordered_recs),
            "lawbench_tasks": LAWBENCH_TASKS,
            "lexeval_tasks": LEXEVAL_TASKS,
            "total_elapsed_sec": round(time.perf_counter() - t_start, 1),
        },
        "paper_table2_qwen3_32b": PAPER_TABLE_2,
        "arms": {},
        "harness_diagnostics": {},
    }

    for arm in arms:
        lb_task_scores: dict[str, float] = {}
        for t in LAWBENCH_TASKS:
            sub = [r for r in ordered_recs if r["bench"] == "LawBench" and r["task"] == t]
            eval_list = []
            for r in sub:
                raw_pred = str(r[arm]["answer"] or "")
                if t in ("1-2", "3-6"):
                    pred = extract_tag_or_clean(raw_pred, "[正确答案]", "<eoa>")
                elif t == "3-1":
                    pred = extract_tag_or_clean(raw_pred, "[法条]", "<eoa>")
                else:
                    pred = raw_pred.replace("答案:", "").strip()
                eval_list.append({"origin_prompt": r["question_preview"], "prediction": pred, "refr": r["gold"]})
            sc = lb_funcs[t](eval_list)
            lb_task_scores[t] = round(float(sc["score"]) * 100.0, 2)

        le_task_scores: dict[str, float] = {}
        for t in LEXEVAL_TASKS:
            sub = [r for r in ordered_recs if r["bench"] == "LexEval" and r["task"] == t]
            hits = 0
            for r in sub:
                pred_letters = "".join(sorted(lexeval_find_valid_substrings(r[arm]["answer"])))
                gold_letters = "".join(sorted(lexeval_find_valid_substrings(r["gold"])))
                if pred_letters and pred_letters == gold_letters:
                    hits += 1
            le_task_scores[t] = round((hits / max(1, len(sub))) * 100.0, 2)

        lb_avg = round(sum(lb_task_scores.values()) / len(lb_task_scores), 2)
        le_avg = round(sum(le_task_scores.values()) / len(le_task_scores), 2)
        avg_2 = round((lb_avg + le_avg) / 2.0, 2)
        lat_avg = round(sum(float(r[arm]["elapsed_sec"]) for r in ordered_recs) / len(ordered_recs), 2)

        summary["arms"][arm] = {
            "LawBench_avg": lb_avg,
            "LawBench_tasks": lb_task_scores,
            "LexEval_avg": le_avg,
            "LexEval_tasks": le_task_scores,
            "Avg_2": avg_2,
            "avg_latency_sec": lat_avg,
        }

    # Harness diagnostic statistics
    lt_recs = [r["lawthinker"] for r in ordered_recs]
    summary["harness_diagnostics"] = {
        "exact_statute_hit_rate": round(sum(1 for x in lt_recs if x["exact_hits_count"] > 0) / len(lt_recs) * 100, 1),
        "re_explore_trigger_rate": round(sum(1 for x in lt_recs if x["re_explored"]) / len(lt_recs) * 100, 1),
        "retrieval_abstention_rate": round(sum(1 for x in lt_recs if x["abstained_retrieval"]) / len(lt_recs) * 100, 1),
        "memory_reuse_rate": round(sum(1 for x in lt_recs if x["mem_reused"]) / len(lt_recs) * 100, 1),
        "avg_verified_docs": round(sum(x["verified_count"] for x in lt_recs) / len(lt_recs), 2),
        "avg_v1_relevance_score": round(sum(x["v1_score"] for x in lt_recs) / len(lt_recs), 1),
    }

    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n================ OFFICIAL REPRODUCTION SUMMARY ================")
    print(json.dumps(summary["arms"], ensure_ascii=False, indent=2))
    print("\n================ HARNESS DIAGNOSTICS ================")
    print(json.dumps(summary["harness_diagnostics"], ensure_ascii=False, indent=2))
    print(f"\nSaved full official report -> {report_path}")


if __name__ == "__main__":
    main()
