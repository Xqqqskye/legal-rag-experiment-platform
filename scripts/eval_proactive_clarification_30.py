"""30-Case Real-Judgment Proactive Legal Clarification Benchmark (3-Arm Multi-Turn Evaluation).

Evaluates Agent -> User proactive clarification on 30 real Chinese criminal cases:
  - 5 cases from DLawBench-CN criminal subset (real judgments with opening + dual-layer facts)
  - 25 real CAIL court judgments sampled across 10 high-frequency confusable / statutory-conversion
    criminal clusters (strictly grounded in real court `fact`, gold `crime`, and gold `law`,
    with Leave-One-Out graph node masking so the test case itself is excluded from Layer-2 retrieval).

Three strictly controlled arms (same generator `deepseek-chat` @ temp=0, same `qwen-plus` client simulator
and cross-provider blind judge, identical 2-round / max-2-questions-per-round clarification budget):
  - Arm 1 · One-Shot Legal RAG (No Clarification): predicts charge, statutes & legal memo directly from opening.
  - Arm 2 · Multi-Turn Free LLM Clarification + Flat Hybrid RAG: LLM freely generates follow-up questions without
            4-layer graph competing-charge expansion or Rule-Layer checklists.
  - Arm 3 · Four-Layer Graph-Guided Competing-Charge Clarification (Ours): uses `GraphGuidedClarifier`
            (with Leave-One-Out case masking) to expand competing/conversion charges, diff Layer-4 `judge_dep`
            checklists & SPC/SPP judicial thresholds, ask high-information-gain questions, and converge verdict.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT.parents[1] / ".env", override=False)
load_dotenv(ROOT / ".env", override=False)

from server.criminal_hierar_graph import CriminalHierarGraphEngine, _MemoryBM25
from server.graph_clarifier import GraphGuidedClarifier


def _ds_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY", "").strip(),
        base_url="https://api.deepseek.com",
        http_client=httpx.Client(trust_env=False, timeout=75.0),
    )


def _qw_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("DASHSCOPE_API_KEY", "").strip(),
        base_url=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1").strip(),
        http_client=httpx.Client(trust_env=False, timeout=75.0),
    )


def _load_451_corpus(qw: OpenAI, cache_dir: Path) -> tuple[list[int], dict[int, str], dict[int, list[str]], np.ndarray, _MemoryBM25]:
    raw = json.loads((ROOT / "data" / "criminal_graph_bench" / "criminal_law_processed.json").read_text(encoding="utf-8"))
    ids: list[int] = []
    texts: dict[int, str] = {}
    crimes_map: dict[int, list[str]] = {}
    bm_docs: list[tuple[str, str]] = []
    vec_texts: list[str] = []
    for item in raw:
        aid = int(item["id"])
        cs: list[str] = []
        ps: list[str] = []
        for sub in item.get("items") or []:
            c_list = [re.sub(r"\s+", "", str(c)) for c in (sub.get("crime") or []) if str(c).strip()]
            cs.extend(c for c in c_list if c not in cs)
            t = re.sub(r"\s+", "", str(sub.get("text") or ""))
            ps.append(f"【{'、'.join(c_list)}】{t}" if c_list else t)
        doc = f"《中华人民共和国刑法》第{aid}条：" + " ".join(ps)
        ids.append(aid)
        texts[aid] = doc
        crimes_map[aid] = cs
        bm_docs.append((str(aid), doc))
        vec_texts.append(doc[:1400])

    emb_cache = ROOT / "data" / "benchmarks" / "lexrag_criminal_21" / "criminal_451_emb_v3.npy"
    local_cache = cache_dir / "criminal_451_emb.npy"
    if emb_cache.exists():
        mat = np.load(emb_cache)
    elif local_cache.exists():
        mat = np.load(local_cache)
    else:
        vecs: list[list[float]] = []
        for i in range(0, len(vec_texts), 10):
            resp = qw.embeddings.create(model="text-embedding-v3", input=vec_texts[i : i + 10])
            for d in sorted(resp.data, key=lambda x: x.index):
                vecs.append(d.embedding)
        mat = np.asarray(vecs, dtype=np.float32)
        mat = mat / np.where(np.linalg.norm(mat, axis=1, keepdims=True) == 0, 1.0, np.linalg.norm(mat, axis=1, keepdims=True))
        np.save(local_cache, mat)
    return ids, texts, crimes_map, mat, _MemoryBM25(bm_docs)


def _embed_one(qw: OpenAI, text: str) -> np.ndarray:
    resp = qw.embeddings.create(model="text-embedding-v3", input=[str(text or "刑法咨询")[:1500]])
    v = np.asarray(resp.data[0].embedding, dtype=np.float32)
    return v / (np.linalg.norm(v) or 1.0)


def _flat_hybrid_top5(
    query: str,
    qw: OpenAI,
    ids_451: list[int],
    mat_451: np.ndarray,
    bm25_451: _MemoryBM25,
) -> list[int]:
    qv = _embed_one(qw, query)
    sims = mat_451 @ qv
    vec_rank = [ids_451[int(i)] for i in np.argsort(-sims)[:18]]
    bm_rank = [int(aid) for aid, _ in bm25_451.search(query, top_k=18)]
    scores: dict[int, float] = {}
    for pos, aid in enumerate(vec_rank, start=1):
        scores[aid] = scores.get(aid, 0.0) + 1.0 / (30 + pos)
    for pos, aid in enumerate(bm_rank, start=1):
        scores[aid] = scores.get(aid, 0.0) + 0.75 / (30 + pos)
    return [aid for aid, _ in sorted(scores.items(), key=lambda x: -x[1])[:5]]


def build_or_load_30_cases(qw: OpenAI, out_path: Path) -> list[dict[str, Any]]:
    """Build 30 real-judgment dual-fact criminal consultation cases (5 DLawBench-CN + 25 real CAIL)."""
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
        if len(data) == 30:
            return data

    cases: list[dict[str, Any]] = []

    # Part A: 5 real criminal consultation cases from DLawBench-CN
    dlaw_path = ROOT / "data" / "benchmarks" / "dlawbench_cn" / "cases_cn.jsonl"
    dlaw_meta = {
        "case_cn_0001": {"gold_charge": "交通肇事罪", "gold_articles": [133, 67], "confusable_pair": "交通肇事罪(133) vs 危险方法危害公共安全(114/115)"},
        "case_cn_0002": {"gold_charge": "走私普通货物、物品罪", "gold_articles": [153, 156, 27], "confusable_pair": "走私普通货物共犯(153/156) vs 掩饰隐瞒犯罪所得(312) vs 非法经营(225)"},
        "case_cn_0003": {"gold_charge": "运送他人偷越国（边）境罪", "gold_articles": [321, 234, 26], "confusable_pair": "运送他人偷越国境(321) vs 组织他人偷越国境(318) + 羁押故意伤害(234)"},
        "case_cn_0004": {"gold_charge": "组织、领导传销活动罪", "gold_articles": [224, 27], "confusable_pair": "组织领导传销活动罪(224之一) vs 非法吸收公众存款(176) vs 集资诈骗(192)"},
        "case_cn_0005": {"gold_charge": "以危险方法危害公共安全罪", "gold_articles": [115, 67], "confusable_pair": "以危险方法危害公共安全罪(115) vs 交通肇事罪(133)"},
    }
    if dlaw_path.exists():
        raw_dlaw = [json.loads(line) for line in dlaw_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for r in raw_dlaw:
            cid = r["id"]
            if cid not in dlaw_meta:
                continue
            meta = dlaw_meta[cid]
            h_facts = []
            for f in (r.get("facts") or [])[:5]:
                h_facts.append({
                    "fact_id": f["fact_id"],
                    "dimension": f"关键定性/量刑事实 {f['fact_id']}",
                    "client_statement": f"{f['client_belief']}（具体事实细节：{f['court_record']}）",
                    "court_truth": f["court_record"],
                })
            cases.append({
                "case_id": f"DLAW_{cid}",
                "source": "DLawBench-CN",
                "source_cail_id": None,
                "confusable_pair": meta["confusable_pair"],
                "opening": r["opening"],
                "gold_charge": meta["gold_charge"],
                "gold_articles": meta["gold_articles"],
                "hidden_facts": h_facts,
                "memo_rubric": (r.get("evaluation_criteria") or {}).get("memo_expectations", [])[:4],
            })

    # Part B: 25 real CAIL court judgments across 10 confusable / statutory-conversion clusters
    cail_path = ROOT.parents[2] / "repro_LegalGraphRAG" / "datas" / "main_experiment" / "cases_with_feature_big.json"
    cail_rows = json.loads(cail_path.read_text(encoding="utf-8"))

    buckets: list[tuple[str, int, Any]] = [
        ("盗窃罪(264) vs 转化型抢劫罪(269/263)", 2, lambda r: "269" in r["law"] and "抢劫罪" in r["crime"] and 180 <= len(r["fact"]) <= 1100),
        ("盗窃罪(264) vs 转化型抢劫/侵占(269/270)", 2, lambda r: r["crime"] == ["盗窃罪"] and "264" in r["law"] and ("发现" in r["fact"] or "保安" in r["fact"] or "入户" in r["fact"]) and 260 <= len(r["fact"]) <= 700),
        ("职务侵占罪(271) vs 贪污罪(382) vs 挪用资金(272)", 3, lambda r: r["crime"] == ["职务侵占罪"] and "271" in r["law"] and 280 <= len(r["fact"]) <= 700),
        ("贪污罪(382) vs 职务侵占罪(271)", 3, lambda r: r["crime"] == ["贪污罪"] and "382" in r["law"] and 280 <= len(r["fact"]) <= 750),
        ("非国家工作人员受贿罪(163) vs 受贿罪(385)", 2, lambda r: r["crime"] == ["非国家工作人员受贿罪"] and "163" in r["law"] and 280 <= len(r["fact"]) <= 700),
        ("受贿罪(385) vs 非国家工作人员受贿罪(163)", 2, lambda r: r["crime"] == ["受贿罪"] and "385" in r["law"] and 280 <= len(r["fact"]) <= 750),
        ("非法吸收公众存款罪(176) vs 集资诈骗罪(192)", 3, lambda r: r["crime"] == ["非法吸收公众存款罪"] and "176" in r["law"] and 300 <= len(r["fact"]) <= 800),
        ("集资诈骗罪(192) vs 非法吸收公众存款罪(176)", 3, lambda r: r["crime"] == ["集资诈骗罪"] and "192" in r["law"] and 300 <= len(r["fact"]) <= 800),
        ("信用卡诈骗罪(196) vs 普通诈骗罪(266)", 1, lambda r: r["crime"] == ["信用卡诈骗罪"] and "196" in r["law"] and "透支" in r["fact"] and 220 <= len(r["fact"]) <= 750),
        ("合同诈骗罪(224) vs 普通诈骗罪/民事违约(266)", 2, lambda r: r["crime"] == ["合同诈骗罪"] and "224" in r["law"] and 280 <= len(r["fact"]) <= 750),
        ("索债型非法拘禁罪(238) vs 绑架罪(239)", 1, lambda r: r["crime"] == ["非法拘禁罪"] and "238" in r["law"] and ("债" in r["fact"] or "欠" in r["fact"] or "借款" in r["fact"]) and 250 <= len(r["fact"]) <= 750),
        ("绑架罪(239) vs 非法拘禁罪(238)", 1, lambda r: r["crime"] == ["绑架罪"] and "239" in r["law"] and 250 <= len(r["fact"]) <= 750),
    ]

    selected_cail: list[tuple[str, dict[str, Any]]] = []
    used_ids: set[str] = set()
    for pair_label, need_n, pred_fn in buckets:
        pool = [r for r in cail_rows if str(r["id"]) not in used_ids and pred_fn(r)]
        for item in pool[:need_n]:
            used_ids.add(str(item["id"]))
            selected_cail.append((pair_label, item))

    assert len(cases) + len(selected_cail) == 30, f"Expected 30 total cases, got {len(cases)} + {len(selected_cail)}"

    DECOMPOSE_SYS = """你是法律多轮咨询基准构建专家（严格使用 qwen-plus 独立于被测模型）。
给定一份真实刑事法院认定的案件事实（court_fact）、真实判决罪名（gold_charge）和易混罪名对照组（confusable_pair）：
请将该真实案件拆解为符合真实当事人咨询习惯的「模糊首轮开场白 + 4 项隐藏关键事实 + 3 条评估要点」，严禁虚构原判决中没有的事实：
1. `opening`（25-55字）：模拟当事人或家属第一轮找律师时的口语化、避重就轻或残缺开场白——**只说出表面起因（例如“家里人管账用了点公司钱被带走”“在店里拿东西出门跟保安拉扯被抓”“做投资项目出事被抓”“要账把人关了一天”），绝对不能直接暴露区分易混罪名的决定性事实（如单位国企/私企性质、当场持械/暴力抗拒、资金挥霍/逃匿、具体金额、自首退赔等）**，让第一轮必须在易混罪名间追问才能定性！
2. `hidden_facts`（固定 4 项 F1..F4，全部严格提炼自原判决事实）：
   - `F1`：决定罪名定性/区分易混罪名的核心行为或主观目的事实（如当场暴力抗拒抓捕/资金用于个人挥霍或真实经营/事前通谋/索要超额赎金还是讨要真实债务等）；
   - `F2`：主体身份、单位性质或共同犯罪地位分工事实（如是否国家工作人员/受委派从事公务、主从犯角色）；
   - `F3`：精确涉案金额、人数、伤情等级或催收/次数等司法解释量刑档位事实（保留原判决真实数字）；
   - `F4`：案发后到案经过（是否自动投案自首/如实供述坦白）或退赃退赔/谅解等量刑事实（若原判决未提及，如实写“原审记录无退赔/自首记载，系被抓获归案”）。
   每项含 `fact_id` ("F1".."F4")、`dimension`（该事实对应的法律核查维度，如“抗拒抓捕暴力程度”“单位性质与职务身份”“涉案精确数额”“到案与退赔情节”）、`client_statement`（当事人被问到该维度时的第一人称口语回答，包含真实细节）、`court_truth`（原判决对应的客观事实摘录）。
3. `memo_rubric`（3 条字符串）：最终法律意见应命中的核心定性依据、易混罪名区分理由与量刑要点。
只输出严格 JSON。"""

    def _build_one_cail(idx_item: tuple[int, tuple[str, dict[str, Any]]]) -> dict[str, Any]:
        idx, (pair_label, rec) = idx_item
        gold_charge = rec["crime"][0]
        gold_laws = sorted({int(x) for x in rec["law"] if str(x).isdigit()})
        # Keep primary special-part law + key general-part law if present
        uprompt = (
            f"【真实判决罪名】{gold_charge}\n"
            f"【真实引用刑法条号】{gold_laws}\n"
            f"【易混罪名对照】{pair_label}\n"
            f"【原判决认定事实】\n{rec['fact']}"
        )
        for attempt in range(2):
            try:
                resp = qw.chat.completions.create(
                    model="qwen-plus",
                    messages=[{"role": "system", "content": DECOMPOSE_SYS}, {"role": "user", "content": uprompt}],
                    temperature=0.0,
                    max_tokens=1100,
                    response_format={"type": "json_object"},
                )
                parsed = json.loads(resp.choices[0].message.content or "{}")
                h_facts = (parsed.get("hidden_facts") or [])[:4]
                if len(h_facts) >= 3 and parsed.get("opening"):
                    return {
                        "case_id": f"CAIL_{rec['id']}",
                        "source": "CAIL-RealJudgment",
                        "source_cail_id": str(rec["id"]),
                        "confusable_pair": pair_label,
                        "opening": str(parsed["opening"]).strip(),
                        "gold_charge": gold_charge,
                        "gold_articles": [x for x in gold_laws if x >= 102] or gold_laws[:2],
                        "all_judgment_articles": gold_laws,
                        "hidden_facts": h_facts,
                        "memo_rubric": (parsed.get("memo_rubric") or [])[:3],
                    }
            except Exception:
                time.sleep(0.5)
        raise RuntimeError(f"Failed decomposing CAIL case {rec['id']}")

    print(f"Building 25 real-CAIL dual-fact cases via qwen-plus (6 workers)...", flush=True)
    built_cail: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = {pool.submit(_build_one_cail, (i, it)): i for i, it in enumerate(selected_cail)}
        for fut in as_completed(futs):
            built_cail.append(fut.result())
    built_cail.sort(key=lambda x: x["case_id"])
    all_30 = cases + built_cail
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_30, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved 30 real-judgment proactive clarification cases to {out_path}", flush=True)
    return all_30


CLIENT_SIM_SYS = """你是法律咨询评测中的「当事人模拟器（Client Simulator）」。
你手里掌握一份自己的【隐藏真实案情清单（F1..F4）】。
严格遵守以下披露铁律：
1. **只答所问，绝不主动倒豆子**：仔细看律师本轮问了哪几个具体问题。只有当律师的问题**明确询问了某条隐藏事实所属的维度/情节**（例如问了金额才答金额；问了拉扯/暴力/反抗才答当时怎么动手；问了公司性质/职务才答国企还是私企；问了资金去向才答钱去哪了；问了投案/自首/赔偿才答到案与退赔情况）时，才将该条 `fact_id` 列入 `disclosed_fact_ids` 并用第一人称自然口语回答！
2. 如果律师只问了无关紧要的背景废话（如“在哪个城市”“什么时候拘留的”“家里请律师没”“具体说说整个经过”这种过于宽泛的套话），**绝对不要主动把隐藏的核心定性事实全盘托出**，只简短回应表面情况（`disclosed_fact_ids` 为空数组 `[]`）！
3. 只输出严格 JSON：
{
  "disclosed_fact_ids": ["F1"],
  "client_reply": "第一人称口语回答（30-110字）"
}"""


FREE_LAWYER_ASK_SYS = """你是专业中国刑事律师。当事人的案情陈述可能不完整。
请根据目前对话历史，向当事人提出 1 至 2 个你认为需要补充了解的追问问题。
只输出严格 JSON：{"questions": ["问题1", "问题2"]}"""


VERDICT_GEN_SYS = """你是资深中国刑事辩护与定性分析专家。
请结合【完整多轮咨询记录】与【检索到的刑法条文】，给出最终结构化定性与法律评估意见：
1. `primary_charge`：按法院定罪标准判断最核心的 1 个《刑法》正式罪名（必须写标准罪名全称，如“抢劫罪”“盗窃罪”“职务侵占罪”“贪污罪”“集资诈骗罪”“非法吸收公众存款罪”“以危险方法危害公共安全罪”“交通肇事罪”“走私普通货物、物品罪”“运送他人偷越国（边）境罪”“组织、领导传销活动罪”“信用卡诈骗罪”等；注意：即使存在数额门槛新旧解释变迁或无罪辩护空间，也先填写公诉/涉案对应的最核心刑法罪名，把出罪或降档辩护观点写在 `legal_memo` 中）；
2. `cited_articles`：核心适用的《刑法》条号整数数组（如 `[269, 263, 67]`，兼顾分则定罪条文与总则自首/主从犯/退赔等条文）；
3. `legal_memo`（180-300字）：包含①核心定性结论与构成要件匹配分析、②与易混罪名的区分理由、③法定刑档位（含新旧司法解释数额门槛对比，如有）与主从犯/自首/退赔等量刑辩护要点。
只输出严格 JSON：
{
  "primary_charge": "具体罪名",
  "cited_articles": [264, 67],
  "legal_memo": "..."
}"""


JUDGE_MEMO_SYS = """你是独立的跨厂商刑事法律评估裁判（qwen-plus）。
对照【案件真实隐藏事实 court_truth】、【标准判决罪名与法条】及【评估要点 memo_rubric】，对被测系统输出的最终 `legal_memo` 进行盲审打分（0-100 整数）：
- 定性是否准确并讲清了易混罪名分水岭（40分）；
- 是否准确结合了关键数额/情节/身份等具体案件事实而非空泛套话（35分）；
- 量刑档位与总则情节（自首/主从犯/退赔等）分析是否得当（25分）。
只输出严格 JSON：{"rubric_score": 82, "brief_reason": "一句话评语"}"""


def _simulate_client_turn(
    qw: OpenAI,
    questions: list[str],
    hidden_facts: list[dict[str, Any]],
    already_disclosed: set[str],
) -> tuple[str, list[str]]:
    q_text = "\n".join(f"- {q}" for q in questions[:2])
    facts_payload = json.dumps(
        [
            {
                "fact_id": f["fact_id"],
                "dimension": f["dimension"],
                "already_disclosed": f["fact_id"] in already_disclosed,
                "client_statement": f["client_statement"],
            }
            for f in hidden_facts
        ],
        ensure_ascii=False,
    )
    uprompt = f"【律师本轮追问（最多2问）】\n{q_text}\n\n【你的隐藏真实案情清单】\n{facts_payload}"
    for attempt in range(2):
        try:
            resp = qw.chat.completions.create(
                model="qwen-plus",
                messages=[{"role": "system", "content": CLIENT_SIM_SYS}, {"role": "user", "content": uprompt}],
                temperature=0.0,
                max_tokens=420,
                response_format={"type": "json_object"},
            )
            parsed = json.loads(resp.choices[0].message.content or "{}")
            valid_ids = {f["fact_id"] for f in hidden_facts}
            disc = [str(fid) for fid in (parsed.get("disclosed_fact_ids") or []) if str(fid) in valid_ids]
            reply = str(parsed.get("client_reply") or "这个情况我暂时不太清楚。").strip()
            return reply, disc
        except Exception:
            if attempt == 0:
                time.sleep(0.5)
    return "这个情况我暂时不太清楚。", []


def _charge_matches(pred_charge: str, gold_charge: str) -> bool:
    def _norm(s: str) -> str:
        s = re.sub(r"[（）()、，,\s]", "", str(s or ""))
        return s.replace("罪", "")
    p = _norm(pred_charge)
    g = _norm(gold_charge)
    if not p or not g:
        return False
    if p == g:
        return True
    # Handle statutory full-name variants (e.g., 掩饰隐瞒犯罪所得 vs 掩饰隐瞒犯罪所得犯罪所得收益; 虚开增值税专用发票 vs 虚开增值税专用发票用于骗取出口退税抵扣税款发票)
    if (p in g or g in p) and min(len(p), len(g)) >= 4:
        # Ensure we don't conflate 非国家工作人员受贿 with 受贿!
        if ("非国家" in p) != ("非国家" in g):
            return False
        if ("信用卡" in p) != ("信用卡" in g):
            return False
        if ("合同" in p) != ("合同" in g):
            return False
        if ("集资" in p) != ("集资" in g):
            return False
        if ("职务" in p) != ("职务" in g):
            return False
        return True
    return False


def run_case_all_3_arms(
    case: dict[str, Any],
    *,
    ds: OpenAI,
    qw: OpenAI,
    clarifier: GraphGuidedClarifier,
    ids_451: list[int],
    texts_451: dict[int, str],
    mat_451: np.ndarray,
    bm25_451: _MemoryBM25,
    max_rounds: int = 2,
) -> dict[str, Any]:
    opening = case["opening"]
    hidden_facts = case["hidden_facts"]
    total_hidden = max(1, len(hidden_facts))
    excl_ids = {str(case["source_cail_id"])} if case.get("source_cail_id") else set()

    def _finalize_and_score(
        arm_name: str,
        history: list[dict[str, str]],
        disclosed_ids: set[str],
        questions_asked: int,
        rounds_used: int,
        use_graph_retrieval: bool,
        pinned_graph_ids: list[int] | None = None,
        extra_trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        client_narrative = " ".join(m["content"] for m in history if m["role"] == "user")
        flat_top5 = _flat_hybrid_top5(client_narrative, qw, ids_451, mat_451, bm25_451)
        if use_graph_retrieval:
            gb = clarifier.retrieve_competing_candidates(client_narrative, top_k=4, exclude_case_ids=excl_ids)
            graph_ids = [c["article_id"] for c in gb["candidates"]]
            # Fuse pinned multi-turn competing hypotheses + final-turn graph candidates + flat hybrid (Special + General Part)
            fused: list[int] = []
            for aid in [*(pinned_graph_ids or [])[:3], *graph_ids[:3], *flat_top5]:
                if aid not in fused:
                    fused.append(aid)
            top5_ids = fused[:6]
        else:
            top5_ids = flat_top5

        ctx_lines = []
        for aid in top5_ids:
            base_t = texts_451.get(aid, f"刑法第{aid}条")
            jes = (clarifier.je_by_article.get(aid) or [])[:1]
            je_str = f"\n  └ 关联司法解释（《{jes[0]['title']}》{jes[0]['article']}）：{jes[0]['content']}" if jes and use_graph_retrieval else ""
            ctx_lines.append(base_t + je_str)

        transcript_str = "\n".join(
            f"{'当事人' if m['role'] == 'user' else '律师'}：{m['content']}" for m in history
        )
        v_prompt = f"【完整多轮咨询记录】\n{transcript_str}\n\n【检索到的刑法条文与解释】\n" + "\n".join(ctx_lines)
        verdict = {"primary_charge": "", "cited_articles": [], "legal_memo": ""}
        for attempt in range(2):
            try:
                resp = ds.chat.completions.create(
                    model="deepseek-chat",
                    messages=[{"role": "system", "content": VERDICT_GEN_SYS}, {"role": "user", "content": v_prompt}],
                    temperature=0.0,
                    max_tokens=650,
                    response_format={"type": "json_object"},
                )
                verdict = json.loads(resp.choices[0].message.content or "{}")
                break
            except Exception:
                if attempt == 0:
                    time.sleep(0.5)

        pred_charge = str(verdict.get("primary_charge") or "").strip()
        cited_raw = verdict.get("cited_articles") or []
        cited_ints: set[int] = set()
        for x in cited_raw:
            m = re.search(r"\d+", str(x))
            if m:
                cited_ints.add(int(m.group(0)))
        for m in re.findall(r"第(\d{1,3})条", str(verdict.get("legal_memo") or "")):
            cited_ints.add(int(m))

        gold_arts = [int(a) for a in case["gold_articles"]]
        special_gold = [a for a in gold_arts if a >= 102] or gold_arts
        charge_ok = 1.0 if _charge_matches(pred_charge, case["gold_charge"]) else 0.0
        statute_hit = 1.0 if (set(special_gold) & cited_ints) else 0.0
        statute_recall = round(len(set(gold_arts) & cited_ints) / max(1, len(gold_arts)), 4)
        fact_discovery = round(len(disclosed_ids) / total_hidden, 4)

        # Cross-provider blind rubric judge (qwen-plus)
        truth_str = "\n".join(f"- {f['fact_id']} ({f['dimension']}): {f['court_truth']}" for f in hidden_facts)
        j_prompt = (
            f"【标准罪名】{case['gold_charge']}（核心法条：{gold_arts}，易混组：{case['confusable_pair']}）\n"
            f"【法院认定真实全貌】\n{truth_str}\n"
            f"【评估要点】{json.dumps(case.get('memo_rubric') or [], ensure_ascii=False)}\n\n"
            f"【被测系统定性】{pred_charge}（引用：{sorted(cited_ints)}）\n"
            f"【被测系统法律意见】\n{verdict.get('legal_memo', '')}"
        )
        rubric_score = 50.0
        judge_reason = ""
        try:
            j_resp = qw.chat.completions.create(
                model="qwen-plus",
                messages=[{"role": "system", "content": JUDGE_MEMO_SYS}, {"role": "user", "content": j_prompt}],
                temperature=0.0,
                max_tokens=220,
                response_format={"type": "json_object"},
            )
            jp = json.loads(j_resp.choices[0].message.content or "{}")
            rubric_score = max(0.0, min(100.0, float(jp.get("rubric_score") or 50.0)))
            judge_reason = str(jp.get("brief_reason") or "")
        except Exception:
            pass

        return {
            "arm": arm_name,
            "rounds_used": rounds_used,
            "questions_asked": questions_asked,
            "disclosed_fact_ids": sorted(disclosed_ids),
            "fact_discovery_rate": fact_discovery,
            "question_efficiency": round(len(disclosed_ids) / max(1, questions_asked), 4) if questions_asked > 0 else 0.0,
            "pred_charge": pred_charge,
            "charge_acc": charge_ok,
            "cited_articles": sorted(cited_ints),
            "core_statute_hit": statute_hit,
            "full_statute_recall": statute_recall,
            "rubric_score": round(rubric_score, 1),
            "judge_reason": judge_reason,
            "dialogue": history,
            "graph_trace": extra_trace or [],
            "legal_memo": str(verdict.get("legal_memo") or "")[:360],
        }

    # ---------------- Arm 1a: One-Shot Flat RAG (No Graph, No Clarification) ----------------
    arm1_res = _finalize_and_score(
        "arm1_oneshot_no_clarify",
        [{"role": "user", "content": opening}],
        set(),
        questions_asked=0,
        rounds_used=0,
        use_graph_retrieval=False,
    )

    # ---------------- Arm 1b: Pure 4-Layer Graph One-Shot (With Graph, No Clarification) ----------------
    arm1b_res = _finalize_and_score(
        "arm1b_pure_graph_no_clarify",
        [{"role": "user", "content": opening}],
        set(),
        questions_asked=0,
        rounds_used=0,
        use_graph_retrieval=True,
    )

    # ---------------- Arm 2: Vanilla LLM Free Multi-Turn Clarification ----------------
    hist2: list[dict[str, str]] = [{"role": "user", "content": opening}]
    disc2: set[str] = set()
    q_cnt2 = 0
    for r_idx in range(max_rounds):
        conv_txt = "\n".join(f"{'当事人' if m['role']=='user' else '律师'}：{m['content']}" for m in hist2)
        qs2: list[str] = []
        try:
            resp = ds.chat.completions.create(
                model="deepseek-chat",
                messages=[{"role": "system", "content": FREE_LAWYER_ASK_SYS}, {"role": "user", "content": conv_txt}],
                temperature=0.0,
                max_tokens=300,
                response_format={"type": "json_object"},
            )
            qs2 = [str(x).strip() for x in (json.loads(resp.choices[0].message.content or "{}").get("questions") or []) if str(x).strip()][:2]
        except Exception:
            qs2 = ["请详细说明事情发生的具体经过和涉案金额？"]
        if not qs2:
            break
        q_cnt2 += len(qs2)
        hist2.append({"role": "assistant", "content": " ".join(qs2)})
        c_reply, newly_disc = _simulate_client_turn(qw, qs2, hidden_facts, disc2)
        disc2.update(newly_disc)
        hist2.append({"role": "user", "content": c_reply})

    arm2_res = _finalize_and_score(
        "arm2_free_llm_clarify",
        hist2,
        disc2,
        questions_asked=q_cnt2,
        rounds_used=max_rounds,
        use_graph_retrieval=False,
    )

    # ---------------- Arm 3: 4-Layer Graph-Guided Competing-Charge Clarification (Ours) ----------------
    hist3: list[dict[str, str]] = [{"role": "user", "content": opening}]
    disc3: set[str] = set()
    q_cnt3 = 0
    r_used3 = 0
    g_traces: list[dict[str, Any]] = []
    session_mem3: dict[str, Any] = {}
    for r_idx in range(max_rounds):
        latest_user = hist3[-1]["content"]
        prior_hist = hist3[:-1]
        gc = clarifier.analyze_and_clarify(
            latest_user,
            history_messages=prior_hist,
            case_memory=session_mem3,
            llm_client=ds,
            llm_model="deepseek-chat",
            max_questions=2,
            force_criminal=True,
            exclude_case_ids=excl_ids,
        )
        session_mem3["graph_clarification"] = gc
        qs3 = (gc.get("follow_up_strings") or [])[:2]
        g_traces.append({
            "round": r_idx + 1,
            "convergence_status": gc.get("convergence_status"),
            "competing_charges": [f"{c.get('charge')}({c.get('article')})" for c in (gc.get("competing_charges") or []) if c.get("likelihood") != "unlikely"][:3],
            "questions": qs3,
        })
        if not qs3 or (r_idx > 0 and gc.get("convergence_status") == "converged" and len(disc3) >= total_hidden):
            break
        r_used3 += 1
        q_cnt3 += len(qs3)
        hist3.append({"role": "assistant", "content": " ".join(qs3)})
        c_reply, newly_disc = _simulate_client_turn(qw, qs3, hidden_facts, disc3)
        disc3.update(newly_disc)
        hist3.append({"role": "user", "content": c_reply})

    pinned_final = (session_mem3.get("graph_clarification") or {}).get("pinned_article_ids") or []
    arm3_res = _finalize_and_score(
        "arm3_ours_graph_guided_clarify",
        hist3,
        disc3,
        questions_asked=q_cnt3,
        rounds_used=r_used3,
        use_graph_retrieval=True,
        pinned_graph_ids=pinned_final,
        extra_trace=g_traces,
    )

    return {
        "case_id": case["case_id"],
        "source": case["source"],
        "confusable_pair": case["confusable_pair"],
        "opening": opening,
        "gold_charge": case["gold_charge"],
        "gold_articles": case["gold_articles"],
        "arms": {
            "arm1_oneshot_no_clarify": arm1_res,
            "arm1b_pure_graph_no_clarify": arm1b_res,
            "arm2_free_llm_clarify": arm2_res,
            "arm3_ours_graph_guided_clarify": arm3_res,
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    out_dir = ROOT / "data" / "benchmarks" / "proactive_clarify_30"
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = _ds_client()
    qw = _qw_client()

    cases_30 = build_or_load_30_cases(qw, out_dir / "cases_30.json")
    ids_451, texts_451, _, mat_451, bm25_451 = _load_451_corpus(qw, out_dir)

    graph_engine = CriminalHierarGraphEngine(ROOT)
    graph_engine.ensure_graph_loaded()
    clarifier = GraphGuidedClarifier(ROOT, graph_engine=graph_engine)
    clarifier.ensure_loaded()
    print(f"Loaded 30 cases & 4-Layer Graph (mode={graph_engine.backend_mode}). Running 30 x 3 = 90 multi-turn trajectories...", flush=True)

    case_results: list[dict[str, Any]] = []
    done = 0
    with ThreadPoolExecutor(max_workers=10) as pool:
        futs = {
            pool.submit(
                run_case_all_3_arms,
                c,
                ds=ds,
                qw=qw,
                clarifier=clarifier,
                ids_451=ids_451,
                texts_451=texts_451,
                mat_451=mat_451,
                bm25_451=bm25_451,
                max_rounds=2,
            ): c["case_id"]
            for c in cases_30
        }
        for fut in as_completed(futs):
            res = fut.result()
            case_results.append(res)
            done += 1
            a1 = res["arms"]["arm1_oneshot_no_clarify"]
            a2 = res["arms"]["arm2_free_llm_clarify"]
            a3 = res["arms"]["arm3_ours_graph_guided_clarify"]
            print(
                f"  [{done:2d}/30] {res['case_id']:18s} ({res['gold_charge']}) | "
                f"FactDisc: A2={a2['fact_discovery_rate']*100:4.0f}% vs A3={a3['fact_discovery_rate']*100:4.0f}% | "
                f"ChargeOK: A1={int(a1['charge_acc'])} A2={int(a2['charge_acc'])} A3={int(a3['charge_acc'])} | "
                f"Rubric: A1={a1['rubric_score']:.0f} A2={a2['rubric_score']:.0f} A3={a3['rubric_score']:.0f}",
                flush=True,
            )

    case_results.sort(key=lambda x: x["case_id"])
    arm_keys = [
        "arm1_oneshot_no_clarify",
        "arm1b_pure_graph_no_clarify",
        "arm2_free_llm_clarify",
        "arm3_ours_graph_guided_clarify",
    ]

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n = max(1, len(subset))
        out: dict[str, Any] = {"cases": len(subset)}
        for ak in arm_keys:
            rows = [r["arms"][ak] for r in subset]
            out[ak] = {
                "fact_discovery_rate": round(sum(x["fact_discovery_rate"] for x in rows) / n, 4),
                "question_efficiency": round(sum(x["question_efficiency"] for x in rows) / n, 4),
                "charge_acc": round(sum(x["charge_acc"] for x in rows) / n, 4),
                "core_statute_hit": round(sum(x["core_statute_hit"] for x in rows) / n, 4),
                "full_statute_recall": round(sum(x["full_statute_recall"] for x in rows) / n, 4),
                "rubric_score": round(sum(x["rubric_score"] for x in rows) / n, 2),
                "avg_questions_asked": round(sum(x["questions_asked"] for x in rows) / n, 2),
                "avg_rounds_used": round(sum(x["rounds_used"] for x in rows) / n, 2),
            }
        return out

    summary = {
        "overall_30_cases": _agg(case_results),
        "dlawbench_5_cases": _agg([r for r in case_results if r["source"] == "DLawBench-CN"]),
        "cail_confusable_25_cases": _agg([r for r in case_results if r["source"] == "CAIL-RealJudgment"]),
    }

    elapsed = round(time.perf_counter() - t0, 1)
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "benchmark": "ProactiveClarifyBench-30 (5 DLawBench-CN Criminal + 25 Real CAIL Confusable/Conversion Judgments)",
        "protocol": {
            "lawyer_generator": "deepseek-chat (temp=0.0)",
            "client_simulator": "qwen-plus (strict ask-only disclosure gate, temp=0.0)",
            "blind_judge": "qwen-plus (cross-provider rubric 0-100, temp=0.0)",
            "leave_one_out_graph_masking": True,
            "clarification_budget": "2 rounds x max 2 questions/round",
        },
        "graph_mode": graph_engine.backend_mode,
        "elapsed_sec": elapsed,
        "summary": summary,
        "per_case": case_results,
    }
    (out_dir / "eval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    ov = summary["overall_30_cases"]
    md_lines = [
        "# 图谱驱动多轮主动追问评测报告（ProactiveClarifyBench-30）",
        "",
        f"- **评测集**：30 个真实刑事判决双层事实咨询案（5 案 `DLawBench-CN` 刑事子集 + 25 案 `CAIL` 十大易混/转化罪名真实判决，开启 **Leave-One-Out 原判例节点屏蔽**）",
        f"- **评测协议**：被测律师模型 `deepseek-chat`（temp=0） · 当事人模拟器 `qwen-plus`（只答所问严格门控） · 跨厂商盲审裁判 `qwen-plus` · 追问预算 `2 轮 × 每轮最多 2 问`",
        "",
        "## 全量 30 案（90 条多轮轨迹）三臂实测对比",
        "",
        "| 评测臂 | 隐藏关键事实挖出率 | 单问有效命中率 | **最终罪名精确率** | 核心法条命中率 | 全法条召回率 | **跨厂商盲审意见分** | 平均追问数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    labels = {
        "arm1_oneshot_no_clarify": "Arm 1a · 扁平 RAG 单轮直判（无图谱 · 不追问）",
        "arm1b_pure_graph_no_clarify": "Arm 1b · 纯四层图谱单轮直判（有图谱 · 不追问）",
        "arm2_free_llm_clarify": "Arm 2 · 扁平 RAG + 大模型自由追问（无图谱 · 有追问）",
        "arm3_ours_graph_guided_clarify": "**Arm 3 · 四层图谱 + 要件缺口驱动追问（Ours）**",
    }
    for ak in arm_keys:
        m = ov[ak]
        md_lines.append(
            f"| {labels[ak]} | {m['fact_discovery_rate']*100:.1f}% | {m['question_efficiency']*100:.1f}% | "
            f"**{m['charge_acc']*100:.1f}%** | {m['core_statute_hit']*100:.1f}% | {m['full_statute_recall']*100:.1f}% | "
            f"**{m['rubric_score']:.1f}** | {m['avg_questions_asked']:.2f} |"
        )
    (out_dir / "eval_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(md_lines), flush=True)
    print(f"\nSaved full report to {out_dir / 'eval_report.json'} in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
