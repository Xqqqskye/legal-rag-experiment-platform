"""Graph-Guided Proactive Clarification & Competing-Charge Element Gap Solver.

Bridges colloquial, incomplete multi-turn client narratives to Criminal Law statutes and
SPC/SPP judicial explanations through the Four-Layer Criminal Hierarchical Graph:

  Layer 1 (Ontology Communities) -> Layer 2 (14k Precedent Cases)
      -> Layer 3 (Criminal Statutes & Competing Charges)
      -> Layer 4 (Atomic `judge_dep` Element Checklists + 657 SPC/SPP Judicial Thresholds)

Instead of letting an LLM guess charges from partial facts or ask generic boilerplate questions,
`GraphGuidedClarifier`:
  1. Retrieves top candidate statutes via 3-route graph traversal (`R_com U R_sem U R_chg`)
     and expands 1-hop statutory conversion / confusable neighbor charges;
  2. Pulls each candidate's Layer-4 `judge_dep` constituent checklist and SPC/SPP judicial
     explanation numeric/aggravating thresholds;
  3. Diffs required elements against accumulated multi-turn `case_memory` + dialogue history;
  4. Ranks missing facts by Competing-Charge Information Gain (罪名分水岭 > 司法解释入罪/升档阈值 > 总则从宽阻却要件)
     and outputs 1-2 targeted follow-up questions plus structured UI diagnostic cards.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from server.criminal_hierar_graph import CriminalHierarGraphEngine, _MemoryBM25, _parse_entry_int, _tokenize_zh


# Colloquial scene -> competing statutory hypothesis anchors (R_chg colloquial bridge)
_COLLOQUIAL_SCENE_ANCHORS: list[tuple[re.Pattern[str], list[int]]] = [
    (re.compile(r"(投资|理财|集资|平台|拉.{0,6}投钱|分红|下线|传销)"), [176, 192, 224]),
    (re.compile(r"(免税|代购|代卖|走私|海关)"), [153, 225, 312]),
    (re.compile(r"(外国人|边境|偷渡|出境|入境)"), [321, 318, 322]),
    (re.compile(r"(开车|驾驶|撞了|交通事故|车祸|超速|逆行|醉驾|酒驾)"), [133, 115, 114]),
    (re.compile(r"(管账|财务|出纳|公司.{0,8}钱|公款|货款|账上|挪用)"), [271, 382, 272, 384]),
    (re.compile(r"(回扣|好处费|感谢费|收了.{0,6}钱|行贿|受贿)"), [163, 385, 386]),
    (re.compile(r"(要账|讨债|欠钱|关在|拘禁|扣押人质|赎金|绑架)"), [238, 239]),
    (re.compile(r"(顺走|偷|拿了.{0,6}东西|拿了.{0,6}手机|保安|拉扯|推搡|抗拒抓捕)"), [264, 269, 263]),
    (re.compile(r"(信用卡|透支|催收)"), [196, 266]),
    (re.compile(r"(签了合同|预付款|定金|货款没发|合同骗)"), [224, 266]),
    (re.compile(r"(银行卡|跑分|帮信|收卡|转账流水)"), [287, 312, 266]),
    (re.compile(r"(发票|增值税|专票|抵扣税)"), [205, 201]),
]
CONFUSABLE_CHARGE_GRAPH: dict[int, list[int]] = {
    114: [115, 133],
    115: [114, 133, 232, 234],
    133: [114, 115, 234],          # 交通肇事 / 危险驾驶 vs 以危险方法危害公共安全
    151: [153, 225, 347],
    153: [156, 312, 225, 151],     # 走私普通货物物品(含156事前通谋共犯) vs 掩饰隐瞒犯罪所得(312) vs 非法经营(225)
    156: [153, 312],
    163: [385, 386, 271],          # 非国家工作人员受贿 vs 受贿罪
    176: [192, 224, 266],          # 非法吸收公众存款 vs 集资诈骗 / 组织领导传销(224之一)
    191: [312, 287],               # 洗钱 vs 掩饰隐瞒犯罪所得 vs 帮信
    192: [176, 266, 224],
    196: [266, 177],               # 信用卡诈骗 vs 普通诈骗
    205: [201, 225],               # 虚开增值税专用发票 vs 虚开发票 / 逃税
    224: [266, 176, 225],          # 合同诈骗 vs 普通诈骗 / 民事违约
    225: [153, 266, 303],          # 非法经营 vs 走私 / 诈骗 / 赌博
    232: [234, 233, 20],           # 故意杀人 vs 故意伤害 / 过失致人死亡 / 正当防卫
    234: [232, 292, 293, 20],      # 故意伤害 vs 聚众斗殴 / 寻衅滋事 / 正当防卫
    236: [237],                    # 强奸 vs 强制猥亵
    238: [239, 293],               # 非法拘禁（索债型） vs 绑架
    239: [238, 263, 232],          # 绑架 vs 非法拘禁 / 抢劫
    263: [264, 269, 267, 274],     # 抢劫 vs 转化型抢劫 / 盗窃 / 抢夺 / 敲诈勒索
    264: [269, 263, 270, 271],     # 盗窃 vs 转化型抢劫(269) / 侵占(270) / 职务侵占(271)
    266: [224, 196, 192, 176, 274],# 诈骗 vs 合同诈骗 / 信用卡诈骗 / 集资诈骗 / 敲诈勒索
    267: [263, 264, 269],          # 抢夺 vs 携带凶器抢夺(267-2->263) / 转化抢劫
    269: [264, 263, 267],          # 转化型抢劫枢纽
    270: [264, 271],               # 侵占 vs 盗窃 / 职务侵占
    271: [382, 383, 264, 272],     # 职务侵占 vs 贪污 / 挪用资金
    272: [384, 271],               # 挪用资金 vs 挪用公款 / 职务侵占
    274: [263, 266, 226],          # 敲诈勒索 vs 抢劫 / 诈骗 / 强迫交易
    277: [234, 293],               # 妨害公务 / 袭警 vs 故意伤害 / 寻衅滋事
    287: [312, 266, 253],          # 帮信 vs 掩隐 / 诈骗共犯
    292: [234, 293],               # 聚众斗殴（转化234/232） vs 寻衅滋事
    293: [234, 292, 274],
    303: [225, 266],               # 赌博 vs 开设赌场
    312: [287, 191, 264],          # 掩饰隐瞒犯罪所得 vs 帮信 / 盗窃共犯
    318: [321, 322],               # 组织他人偷越国(边)境 vs 运送他人偷越国(边)境 vs 偷越国(边)境
    321: [318, 322],
    347: [348, 354],               # 走私贩卖运输制造毒品 vs 非法持有毒品 / 容留他人吸毒
    382: [383, 271, 384],          # 贪污 vs 职务侵占 / 挪用公款
    385: [386, 163, 388],          # 受贿 vs 非国家工作人员受贿 / 利用影响力受贿
}

_CRIMINAL_DETECTION_RE = re.compile(
    r"(刑事|犯罪|坐牢|判刑|判几年|判多久|被抓|拘留|刑拘|逮捕|看守所|取保候审|检察院|公安|派出所|办案机关|"
    r"自首|坦白|立功|缓刑|累犯|主犯|从犯|共同犯罪|正当防卫|防卫过当|盗窃|偷了|顺走|抢劫|抢夺|诈骗|被骗|集资|"
    r"非法吸收|职务侵占|贪污|受贿|行贿|挪用|故意伤害|打架|斗殴|砍伤|重伤|轻伤|故意杀人|强奸|猥亵|绑架|非法拘禁|"
    r"敲诈勒索|寻衅滋事|醉驾|酒驾|危险驾驶|交通肇事|逃逸|走私|免税|代购|偷渡|运送外国人|边境|毒品|冰毒|吸毒|"
    r"赌博|赌场|帮信|银行卡|跑分|洗钱|掩饰隐瞒|假账|虚开发票|增值税|信用卡透支|拒不支付劳动报酬)"
)

_CIVIL_EXCLUSION_RE = re.compile(
    r"(离婚抚养|彩礼返还|物业费|相邻采光|商品房逾期交房|年假折算|未签劳动合同双倍工资|工龄经济补偿2N)"
)


def _clean_je_title(filename: str) -> str:
    stem = re.sub(r"\.(txt|md|docx?)$", "", str(filename or "").strip(), flags=re.I)
    return re.sub(r"^\d+[_-]?", "", stem).strip() or "最高法、最高检司法解释"


_CLARIFIER_SYSTEM_PROMPT = """你是中国刑事法律「四层图谱要件缺口诊断与主动追问专家」。
你将收到：
1. 【当前已掌握的案情与多轮对话历史】
2. 【四层刑事图谱召回的候选罪名、法定构成要件清单（judge_dep）、两高司法解释具体数额/情节标准，以及刑法总则必查量刑要件槽位】

你的核心任务是通过严格比对「图谱法定要件/司法解释阈值 + 总则必查槽位」与「已知事实」，计算高信息增益的缺失事实并发起精准追问：
1. **剔除牵强罪名干扰**：先在候选罪名中识别真正现实可争辩的 1-2 个核心/易混罪名（将明显不符合基本场景的边缘罪名标为 `"unlikely"`，**绝对不要浪费追问名额去问 `"unlikely"` 边缘罪名的要件**）。
2. **严禁重复追问 & 严禁空泛废话**：仔细阅读【前序多轮对话记录】，凡是当事人已经回答过的维度（如已知金额、已知资金去向），严禁换个说法重复再问；严禁问“在哪个城市”“请没请律师”等无意义背景。
3. **两阶段高密度追问策略（每轮输出 1-2 个互补且互不重叠的精准问题，覆盖不同缺失槽位）**：
   - **槽位 A · 定性分水岭与主体/共犯分工**：区分 Top-2 易混/转化罪名的决定性行为或主观目的（如：当场暴力/威胁抗拒抓捕 vs 单纯挣脱；国企受委派公务 vs 民企职务；资金用于真实经营 vs 个人挥霍/赌博/还债；事前通谋共犯 vs 事后代销；追逐竞驶/主观放任 vs 普通交通违章；索要超额赎金 vs 讨要真实债务）以及单位性质/本人组织层级作用（主从犯 第26-28条）；
   - **槽位 B · 两高司法解释硬指标（数额/人数/伤情/次数）**：追问决定入罪门槛与“数额巨大/特别巨大/情节严重”升档线的精确金额、涉案人数/批次、伤情鉴定等级、催收时间与血检数值等；
   - **槽位 C · 刑法总则必查量刑要件（第67条自首坦白 / 退赃退赔谅解）**：一旦前两项已知或进入第 2 轮追问，必须核查：①到案经过（是主动投案自首还是被抓获归案、到案后是否如实供述）与②退赃退赔、补缴税款及是否取得被害人谅解！
   *提示：每个问题可以把紧密关联的两个小点自然合在一句口语发问里，单个问题控制在 28-62 字，自然恳切、像资深刑辩律师面谈。*
4. **严格遵守两高司法解释例外规则（避免教科书式机械错误）**：
   - 例如《刑法》第269条转化型抢劫，依据最高法《审理抢劫刑事案件意见》（法发〔2005〕8号）第5条，**并非必须先达到盗窃“数额较大”才转化**——即使财物价值未达“数额较大”，若当场使用暴力致人轻伤以上或持凶器威胁，同样构成转化型抢劫；只有“财物未达数额较大 **且** 仅为轻微拉扯挣脱、未致轻伤且无凶器”才不按抢劫论。请务必准确参考输入中挂载的司法解释原文。
5. **同时输出 3 个直接服务前端对话体验的结构化字段**：
   - `extracted_facts`：从当事人已说内容中提炼 3-6 条简洁键值对（如 `{"案发时间": "昨晚", "涉案财物": "一部手机", "抗拒行为": "出门被保安拽住时推搡打了几下", "当前状态": "已被派出所带走"}`），绝不虚构未提及内容；
   - `concise_intake_reply`：当 `convergence_status` 为 `"needs_clarification"` 时，写一段 **150-240 字的真人刑辩律师口语回复**——不要背法条教科书！先用 2 句话挑明最核心的罪名分水岭与刑期利害（可自然引用 `[1]` `[2]` 对应候选法条序号），紧接着直接编号列出这 1-2 个最关键的追问问题，说明问清后就能给出精准定性与量刑评估；
   - `quick_replies`：每个追问附带 2-3 个 6-14 字的常见情况快捷回复短语（供当事人一键点选补充）。
6. **明确的停止/收敛铁律（既防过早误停，也防死缠烂打）**：
   - **严禁过早收敛**：只要**仍存在 2 个及以上可争辩的竞争罪名**未明确排除，或者**数额/伤情档位**与**到案自首/退赔谅解**尚未向当事人核实过，就必须保持 `"convergence_status": "needs_clarification"` 并提出针对性追问；
   - **何时必须收敛（`"convergence_status": "converged"` 且 `"proactive_questions": []`）**：
     只要同时满足：① 竞争罪名已收敛到唯一主罪名（核心定性分水岭事实已获答复）、② 主要数额/伤情档位及到案/退赔情况已得到当事人回应（即使当事人答复“不太清楚/没退赔/被抓的”也视为已核查完毕），**必须立即输出 `"converged"` 并停止追问**，严禁继续问无关细节。

严格只输出如下 JSON 对象：
{
  "convergence_status": "needs_clarification" | "converged",
  "case_stage_summary": "一句话概括当前已确认事实与尚待核实的定性/量刑关键缺口",
  "extracted_facts": {
    "案发时间": "昨晚",
    "核心行为": "顺走手机后与保安推搡"
  },
  "concise_intake_reply": "这事眼下最核心的分水岭是普通盗窃/治安违法，还是《刑法》第269条转化型抢劫（三年起跳）[1][2]。按两高意见，哪怕手机不贵，只要动手致人轻伤或亮了凶器也可能转化抢劫；如果只是轻微挣脱且价值不高，性质完全不同。\n\n为了帮您准确判断，请先核实这两个关键点：\n1. ...\n2. ...",
  "competing_charges": [
    {
      "article": "第264条",
      "charge": "盗窃罪",
      "likelihood": "leading" | "competing" | "unlikely",
      "satisfied_elements": ["已满足要件"],
      "missing_elements": ["待核实要件或司法解释数额档位"]
    }
  ],
  "decisive_gaps": [
    {
      "missing_fact": "缺失的决定性事实",
      "distinguishes": "区分 X罪 与 Y罪 / 核定司法解释量刑档与总则从宽情节",
      "statutory_anchor": "对应刑法条号及司法解释"
    }
  ],
  "proactive_questions": [
    {
      "question": "自然口语追问1（28-62字）",
      "target_element": "瞄准的法定要件/司法解释阈值",
      "distinguishes": "区分 X罪 vs Y罪 / 核定量刑档",
      "quick_replies": ["常见情况A（简短）", "常见情况B（简短）"]
    }
  ]
}"""


class GraphGuidedClarifier:
    """Four-Layer Criminal Graph-Guided Competing-Charge & Element-Gap Clarifier."""

    def __init__(
        self,
        platform_root: Path,
        graph_engine: CriminalHierarGraphEngine | None = None,
    ) -> None:
        self.platform_root = Path(platform_root).resolve()
        self.graph_engine = graph_engine or CriminalHierarGraphEngine(self.platform_root)
        self.bench_dir = self.platform_root / "data" / "criminal_graph_bench"

        self.articles_by_id: dict[int, dict[str, Any]] = {}
        self.charge_to_articles: dict[str, list[int]] = defaultdict(list)
        self.je_by_article: dict[int, list[dict[str, str]]] = defaultdict(list)
        self.mined_confusable_edges: dict[int, list[int]] = {}
        self._law_bm25: _MemoryBM25 | None = None
        self._loaded = False

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        law_path = self.bench_dir / "criminal_law_processed.json"
        bm25_docs: list[tuple[str, str]] = []
        if law_path.exists():
            raw_laws = json.loads(law_path.read_text(encoding="utf-8"))
            for row in raw_laws:
                aid = int(row["id"])
                crimes: list[str] = []
                texts: list[str] = []
                checklists: list[str] = []
                rel_ids: set[int] = set()
                for sub in row.get("items") or []:
                    for c in sub.get("crime") or []:
                        c_clean = re.sub(r"\s+", "", str(c)).strip()
                        if c_clean and c_clean not in crimes:
                            crimes.append(c_clean)
                            self.charge_to_articles[c_clean].append(aid)
                            self.charge_to_articles[c_clean.replace("罪", "")].append(aid)
                    txt = re.sub(r"\s+", "", str(sub.get("text") or "")).strip()
                    if txt:
                        texts.append(txt)
                    for dep in sub.get("judge_dep") or []:
                        d_clean = re.sub(r"\s+", "", str(dep)).strip()
                        if d_clean and d_clean not in checklists:
                            checklists.append(d_clean)
                    for rl in sub.get("related_laws") or []:
                        if isinstance(rl, dict) and rl.get("id"):
                            rel_ids.add(int(rl["id"]))
                        elif isinstance(rl, int):
                            rel_ids.add(rl)
                full_txt = " ".join(texts)
                self.articles_by_id[aid] = {
                    "id": aid,
                    "crimes": crimes,
                    "text": full_txt,
                    "judge_dep": checklists,
                    "related_laws": sorted(rel_ids),
                }
                if aid >= 102:
                    bm25_docs.append((str(aid), f"第{aid}条 {' '.join(crimes)} {full_txt} {' '.join(checklists)}"))

        self._law_bm25 = _MemoryBM25(bm25_docs)

        # Load 657 SPC/SPP judicial explanations (from bundled bench_dir first, fallback to repro_root)
        je_candidates = [self.bench_dir / "judicial_explanations.json"]
        if self.graph_engine.repro_root is not None:
            je_candidates.append(self.graph_engine.repro_root / "raw_data" / "judicial_explanations.json")
        for jp in je_candidates:
            if jp.exists():
                try:
                    raw_je = json.loads(jp.read_text(encoding="utf-8"))
                    for item in raw_je:
                        title = _clean_je_title(item.get("source", ""))
                        art_ref = str(item.get("article") or "").strip()
                        content = re.sub(r"\s+", " ", str(item.get("content") or "")).strip()
                        rec = {"title": title, "article": art_ref, "content": content[:260]}
                        for entry in item.get("laws") or []:
                            try:
                                self.je_by_article[int(entry)].append(rec)
                            except (TypeError, ValueError):
                                continue
                    break
                except Exception:
                    pass

        # Load data-mined confusable charge edges from 14,047 cases (covers 287 articles automatically)
        mined_path = self.bench_dir / "mined_confusable_edges.json"
        if mined_path.exists():
            try:
                raw_mined = json.loads(mined_path.read_text(encoding="utf-8"))
                for src_str, targets in (raw_mined.get("edges") or {}).items():
                    src_id = int(src_str)
                    self.mined_confusable_edges[src_id] = [
                        int(t["article"]) for t in (targets or []) if isinstance(t, dict) and t.get("article")
                    ]
            except Exception:
                pass

        self._loaded = True

    def is_criminal_consultation(
        self,
        query: str,
        history_text: str = "",
        case_memory: dict[str, Any] | None = None,
    ) -> bool:
        combined = f"{query or ''} {history_text or ''}"
        if case_memory:
            combined += " " + json.dumps(case_memory.get("entities") or {}, ensure_ascii=False)
            prev_gc = case_memory.get("graph_clarification") or {}
            if prev_gc.get("applicable"):
                return True
        if _CRIMINAL_DETECTION_RE.search(combined):
            return True
        if _CIVIL_EXCLUSION_RE.search(combined):
            return False
        return False

    def retrieve_competing_candidates(
        self,
        narrative: str,
        *,
        query_vec: np.ndarray | None = None,
        top_k: int = 4,
        exclude_case_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Run 4-Layer Graph traversal (`R_com U R_sem U R_chg`) + 1-hop confusable charge expansion."""
        self.ensure_loaded()
        self.graph_engine.ensure_graph_loaded()
        excluded = exclude_case_ids or set()

        law_scores: dict[int, float] = defaultdict(float)
        bridge_cases: list[dict[str, Any]] = []
        matched_communities: list[str] = []

        qv = query_vec
        if qv is None and self.graph_engine.backend_mode == "hierargraph_pkl_vector":
            qv = self.graph_engine._embed_text(narrative[:1400])

        if qv is not None and self.graph_engine.backend_mode == "hierargraph_pkl_vector":
            qv = qv / (np.linalg.norm(qv) or 1.0)
            # Route 1: R_com (Communities -> Member Cases -> Laws)
            c_mat = self.graph_engine.vec_mats.get("Cluster")
            c_ids = self.graph_engine.vec_ids.get("Cluster") or []
            case_mat = self.graph_engine.vec_mats.get("Cases")
            case_ids = self.graph_engine.vec_ids.get("Cases") or []
            case_idx_map = {nid: idx for idx, nid in enumerate(case_ids)}

            if c_mat is not None and len(c_ids):
                csims = c_mat @ qv
                for ci in np.argsort(-csims)[:3]:
                    cid_cl = c_ids[int(ci)]
                    cl_data = (self.graph_engine.nodes_data.get(cid_cl) or {}).get("data") or {}
                    matched_communities.append(str(cl_data.get("code") or cid_cl))
                    members = [m for m in (self.graph_engine.cluster_members.get(cid_cl) or []) if m not in excluded]
                    m_idxs = [case_idx_map[m] for m in members if m in case_idx_map]
                    if case_mat is not None and m_idxs:
                        msims = case_mat[m_idxs] @ qv
                        for rank_p, ti in enumerate(np.argsort(-msims)[:5]):
                            mc_id = case_ids[m_idxs[int(ti)]]
                            w = (0.55 * max(0.0, float(msims[int(ti)]))) / (1.0 + 0.2 * rank_p)
                            for lid, _ in self.graph_engine.out_edges.get(mc_id, {}).get("RELATES_TO_LAW") or []:
                                entry = _parse_entry_int(str((self.graph_engine.nodes_data.get(lid, {}).get("data") or {}).get("entry") or lid))
                                if entry and entry >= 102:
                                    law_scores[entry] += w

            # Route 2: R_sem (Top-10 Similar Precedent Cases + 1-hop SIMILAR_TO contrastive cases)
            if case_mat is not None and len(case_ids):
                sims = case_mat @ qv
                for rank_p, idx in enumerate(np.argsort(-sims)[:14]):
                    cid = case_ids[int(idx)]
                    if cid in excluded:
                        continue
                    sim = max(0.0, float(sims[int(idx)]))
                    cdata = (self.graph_engine.nodes_data.get(cid) or {}).get("data") or {}
                    case_laws: list[int] = []
                    for lid, _ in self.graph_engine.out_edges.get(cid, {}).get("RELATES_TO_LAW") or []:
                        entry = _parse_entry_int(str((self.graph_engine.nodes_data.get(lid, {}).get("data") or {}).get("entry") or lid))
                        if entry and entry >= 102:
                            law_scores[entry] += (1.20 * sim) / (1.0 + 0.18 * rank_p)
                            case_laws.append(entry)
                    if len(bridge_cases) < 3 and case_laws:
                        bridge_cases.append({
                            "case_id": cid,
                            "similarity": round(sim, 3),
                            "summary": str(cdata.get("fact") or cdata.get("text") or cdata.get("description") or "")[:140],
                            "articles": sorted(set(case_laws)),
                        })
                    # Follow 1-hop SIMILAR_TO edge in Layer 2 to surface neighboring borderline charges
                    if rank_p < 4:
                        for nb_cid, _ in (self.graph_engine.out_edges.get(cid, {}).get("SIMILAR_TO") or [])[:2]:
                            for lid, _ in self.graph_engine.out_edges.get(nb_cid, {}).get("RELATES_TO_LAW") or []:
                                entry = _parse_entry_int(str((self.graph_engine.nodes_data.get(lid, {}).get("data") or {}).get("entry") or lid))
                                if entry and entry >= 102:
                                    law_scores[entry] += 0.22 * sim

            # Route 3: R_chg (Crimes vector similarity -> RELATED_CRIME -> Laws) + Direct Law vector similarity
            crime_mat = self.graph_engine.vec_mats.get("Crimes")
            crime_ids = self.graph_engine.vec_ids.get("Crimes") or []
            if crime_mat is not None and len(crime_ids):
                cr_sims = crime_mat @ qv
                for rank_p, idx in enumerate(np.argsort(-cr_sims)[:8]):
                    cr_id = crime_ids[int(idx)]
                    for lid, _ in self.graph_engine.in_edges.get(cr_id, {}).get("RELATED_CRIME") or []:
                        entry = _parse_entry_int(str((self.graph_engine.nodes_data.get(lid, {}).get("data") or {}).get("entry") or lid))
                        if entry and entry >= 102:
                            law_scores[entry] += (0.95 * max(0.0, float(cr_sims[int(idx)]))) / (1.0 + 0.2 * rank_p)

            law_mat = self.graph_engine.vec_mats.get("Laws")
            law_ids = self.graph_engine.vec_ids.get("Laws") or []
            if law_mat is not None and len(law_ids):
                lsims = law_mat @ qv
                for rank_p, idx in enumerate(np.argsort(-lsims)[:8]):
                    lid = law_ids[int(idx)]
                    entry = _parse_entry_int(str((self.graph_engine.nodes_data.get(lid, {}).get("data") or {}).get("entry") or lid))
                    if entry and entry >= 102:
                        law_scores[entry] += (0.90 * max(0.0, float(lsims[int(idx)]))) / (1.0 + 0.2 * rank_p)

        # Colloquial scene -> competing statutory hypothesis anchor boost (R_chg colloquial bridge)
        for pat, anchor_aids in _COLLOQUIAL_SCENE_ANCHORS:
            if pat.search(narrative):
                for pos_i, aid in enumerate(anchor_aids):
                    if aid in self.articles_by_id:
                        law_scores[aid] += 2.6 / (1.0 + 0.15 * pos_i)

        # Blend lexical BM25 over Layer-3/4 checklists (downweighted when vector graph is active;
        # neutralize "便利店" -> "商店" so "便利" never collides with "利用职务上的便利"!)
        bm25_query = re.sub(r"便利店", "商店", narrative)
        bm25_weight = 0.04 if (qv is not None and self.graph_engine.backend_mode == "hierargraph_pkl_vector") else 0.12
        if self._law_bm25 is not None:
            for aid_str, b_score in self._law_bm25.search(bm25_query, top_k=8):
                aid = int(aid_str)
                law_scores[aid] += bm25_weight * min(12.0, b_score)

        # Direct charge name mention boost
        for ch_key, aids in self.charge_to_articles.items():
            if len(ch_key) >= 2 and ch_key in narrative:
                for aid in aids:
                    if aid >= 102:
                        law_scores[aid] += 1.4

        seed_ranked = sorted(law_scores.items(), key=lambda x: -x[1])
        primary_ids = [aid for aid, _ in seed_ranked[: max(2, top_k - 1)]]

        # Expand 1-hop confusable / statutory conversion charges:
        # Use explicit statutory conversion rules first; automatically fall back to 14k-case graph-mined
        # SIMILAR_TO co-occurrence edges (covering 287 articles) + statutory related_laws for full generalization.
        expanded_ids: list[int] = list(primary_ids)
        for pid in primary_ids[:2]:
            neighbors: list[int] = []
            if pid in CONFUSABLE_CHARGE_GRAPH:
                neighbors.extend(CONFUSABLE_CHARGE_GRAPH[pid])
            else:
                neighbors.extend((self.mined_confusable_edges.get(pid) or [])[:3])
            for nb in self.articles_by_id.get(pid, {}).get("related_laws") or []:
                if nb not in neighbors:
                    neighbors.append(nb)
            if pid in CONFUSABLE_CHARGE_GRAPH:
                for nb in (self.mined_confusable_edges.get(pid) or [])[:2]:
                    if nb not in neighbors:
                        neighbors.append(nb)
            for nb in neighbors:
                if nb >= 102 and nb in self.articles_by_id and nb not in expanded_ids:
                    expanded_ids.append(nb)
                    if len(expanded_ids) >= top_k + 1:
                        break
            if len(expanded_ids) >= top_k + 1:
                break

        for aid, _ in seed_ranked:
            if len(expanded_ids) >= top_k:
                break
            if aid not in expanded_ids:
                expanded_ids.append(aid)

        candidates: list[dict[str, Any]] = []
        for aid in expanded_ids[: max(top_k, 4)]:
            art = self.articles_by_id.get(aid)
            if not art:
                continue
            jes = (self.je_by_article.get(aid) or [])[:2]
            candidates.append({
                "article_id": aid,
                "article_label": f"刑法第{aid}条",
                "charges": art["crimes"][:3],
                "statute_excerpt": art["text"][:320],
                "judge_dep": art["judge_dep"][:8],
                "judicial_explanations": jes,
                "graph_score": round(float(law_scores.get(aid, 0.25)), 3),
                "is_confusable_expansion": aid not in primary_ids,
            })

        return {
            "candidates": candidates,
            "bridge_cases": bridge_cases,
            "matched_communities": matched_communities[:3],
            "graph_mode": self.graph_engine.backend_mode,
        }

    def _deterministic_gap_fallback(
        self,
        narrative: str,
        candidates: list[dict[str, Any]],
        max_questions: int = 2,
    ) -> dict[str, Any]:
        """Offline/mock-safe element gap solver over Layer-4 `judge_dep` checklists."""
        competing = []
        gaps = []
        questions = []
        nav_tokens = set(_tokenize_zh(narrative))

        for idx, cand in enumerate(candidates[:3]):
            sat: list[str] = []
            miss: list[str] = []
            for dep in cand.get("judge_dep") or []:
                dep_core = re.sub(r"^是否", "", dep)
                dtoks = set(_tokenize_zh(dep_core))
                overlap = len(dtoks & nav_tokens) / max(1, len(dtoks))
                if overlap >= 0.45:
                    sat.append(dep)
                else:
                    miss.append(dep)
            if not miss and cand.get("judicial_explanations"):
                miss.append("具体涉案数额或司法解释入罪/升档情节")
            charge_name = " / ".join(cand["charges"]) or cand["article_label"]
            competing.append({
                "article": f"第{cand['article_id']}条",
                "charge": charge_name,
                "likelihood": "leading" if idx == 0 else "competing",
                "satisfied_elements": sat[:4],
                "missing_elements": miss[:4],
            })
            if miss and len(gaps) < max_questions:
                other_name = (
                    " / ".join(candidates[1 - idx]["charges"])
                    if len(candidates) > 1 and idx in (0, 1)
                    else f"{charge_name}量刑档位"
                )
                target_el = miss[0]
                dist = f"区分 {charge_name}({cand['article_label']}) 与 {other_name}"
                gaps.append({
                    "missing_fact": target_el,
                    "distinguishes": dist,
                    "statutory_anchor": cand["article_label"],
                })
                clean_q = re.sub(r"^是否", "", target_el)
                questions.append({
                    "question": f"为了准确判断罪名与量刑档位，请确认本案中是否存在「{clean_q}」的具体情况（包括具体数额或当时的行为细节）？",
                    "target_element": target_el,
                    "distinguishes": dist,
                    "quick_replies": ["存在该情形（请补充细节）", "不存在该情形"],
                })

        top_names = "、".join(c["charge"] for c in competing[:2]) or "相关罪名"
        q_lines = "\n".join(f"{i+1}. {q['question']}" for i, q in enumerate(questions[:max_questions]))
        intake_reply = (
            f"根据您目前提供的信息，本案主要在 **{top_names}** 之间存在定性分叉 [1][2]，关键事实尚未齐备，暂时不宜直接下结论。\n\n"
            f"为了帮您准确区分罪名与量刑档位，请先确认：\n{q_lines}"
            if questions
            else f"已核对 {top_names} 的主要构成要件。"
        )
        return {
            "convergence_status": "needs_clarification" if questions else "converged",
            "case_stage_summary": "已依据四层刑事图谱锁定候选罪名与待核实构成要件。",
            "extracted_facts": {},
            "concise_intake_reply": intake_reply,
            "competing_charges": competing,
            "decisive_gaps": gaps,
            "proactive_questions": questions[:max_questions],
        }

    def analyze_and_clarify(
        self,
        query: str,
        *,
        history_messages: list[dict[str, Any]] | None = None,
        case_memory: dict[str, Any] | None = None,
        llm_client: Any = None,
        llm_model: str = "deepseek-chat",
        max_questions: int = 2,
        force_criminal: bool = False,
        exclude_case_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """End-to-end 4-layer graph competing-charge diagnosis & proactive follow-up generator."""
        user_turns: list[str] = []
        if history_messages:
            for m in history_messages[-8:]:
                role = m.get("role", "")
                content = str(m.get("content") or "").strip()
                if content:
                    prefix = "当事人" if role == "user" else "律师"
                    user_turns.append(f"{prefix}：{content[:260]}")
        history_text = "\n".join(user_turns)

        if not force_criminal and not self.is_criminal_consultation(query, history_text, case_memory):
            return {"applicable": False}

        mem_facts_lines: list[str] = []
        if case_memory and isinstance(case_memory.get("entities"), dict):
            for k, v in list((case_memory.get("entities") or {}).items())[:16]:
                val = v.get("value") if isinstance(v, dict) else v
                st = v.get("status", "confirmed") if isinstance(v, dict) else "confirmed"
                if val not in (None, "", []):
                    mem_facts_lines.append(f"- {k}: {val} ({st})")

        # Build client-only narrative for graph retrieval (avoids assistant boilerplate polluting embedding)
        client_only_parts = [
            str(m.get("content") or "").strip()
            for m in (history_messages or [])[-6:]
            if m.get("role") == "user" and str(m.get("content") or "").strip()
        ]
        client_only_parts.append(str(query or "").strip())
        retrieval_narrative = " ".join(client_only_parts)
        if mem_facts_lines:
            retrieval_narrative += " " + " ".join(mem_facts_lines)

        prior_pinned_ids: list[int] = []
        if case_memory and isinstance(case_memory.get("graph_clarification"), dict):
            for pid in case_memory["graph_clarification"].get("pinned_article_ids") or []:
                if isinstance(pid, int) and pid in self.articles_by_id and pid not in prior_pinned_ids:
                    prior_pinned_ids.append(pid)

        graph_bundle = self.retrieve_competing_candidates(
            retrieval_narrative, top_k=4, exclude_case_ids=exclude_case_ids
        )
        candidates = list(graph_bundle["candidates"])
        cand_id_set = {c["article_id"] for c in candidates}
        for pid in prior_pinned_ids[:2]:
            if pid not in cand_id_set and pid in self.articles_by_id:
                art = self.articles_by_id[pid]
                candidates.append({
                    "article_id": pid,
                    "article_label": f"刑法第{pid}条",
                    "charges": art["crimes"][:3],
                    "statute_excerpt": art["text"][:320],
                    "judge_dep": art["judge_dep"][:8],
                    "judicial_explanations": (self.je_by_article.get(pid) or [])[:2],
                    "graph_score": 0.85,
                    "is_confusable_expansion": True,
                })
                cand_id_set.add(pid)
        if not candidates:
            return {"applicable": False}

        # Format Layer-3 & Layer-4 statutory checklists + judicial thresholds + General-Part mandatory sentencing slots
        rule_packet_lines: list[str] = []
        for cand in candidates[:5]:
            ch_str = " / ".join(cand["charges"]) or cand["article_label"]
            tag = "（易混/转化对照罪名）" if cand.get("is_confusable_expansion") else "（图谱类案主召回）"
            rule_packet_lines.append(
                f"### {cand['article_label']}【{ch_str}】{tag}\n"
                f"- 条文摘要：{cand['statute_excerpt']}\n"
                f"- 构成要件清单(judge_dep)：{'；'.join(cand['judge_dep']) or '见条文正文'}"
            )
            for je in cand.get("judicial_explanations") or []:
                rule_packet_lines.append(f"- 两高司法解释（《{je['title']}》{je['article']}）：{je['content']}")
        rule_packet_lines.append(
            "### 刑法总则必查量刑与阻却要件槽位（第17/20/25-28/64/67/72条）\n"
            "- 主体与共犯分工：单位性质（国企公务/民企/个体）、共同犯罪中起组织策划主要作用还是受雇辅助从犯作用；\n"
            "- 到案与悔罪赔偿：是否主动投案并如实供述（第67条自首/坦白）、是否已退赃退赔/补缴税款/取得被害人谅解。"
        )

        diagnostic: dict[str, Any] | None = None
        if llm_client is not None and hasattr(llm_client, "chat"):
            user_payload = (
                f"【已确认案件记忆槽位】\n{chr(10).join(mem_facts_lines) or '（暂无已锁定槽位）'}\n\n"
                f"【前序多轮对话记录】\n{history_text or '（当前为第 1 轮开场咨询）'}\n\n"
                f"【当事人本轮最新陈述】\n{query}\n\n"
                f"【四层刑事图谱召回的候选罪名、要件清单与司法解释标准】\n{chr(10).join(rule_packet_lines)}"
            )
            try:
                req_kwargs: dict[str, Any] = {
                    "model": llm_model,
                    "messages": [
                        {"role": "system", "content": _CLARIFIER_SYSTEM_PROMPT},
                        {"role": "user", "content": user_payload},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 1600,
                    "response_format": {"type": "json_object"},
                }
                if str(llm_model or "").lower().startswith(("qwen", "farui", "glm", "zhipu/")):
                    req_kwargs["extra_body"] = {"enable_thinking": False}
                resp = llm_client.chat.completions.create(**req_kwargs)
                raw = (resp.choices[0].message.content or "{}").strip()
                m_obj = re.search(r"\{[\s\S]*\}", raw)
                diagnostic = json.loads(m_obj.group(0) if m_obj else raw)
            except Exception:
                diagnostic = None

        if not isinstance(diagnostic, dict) or not diagnostic.get("competing_charges"):
            diagnostic = self._deterministic_gap_fallback(retrieval_narrative, candidates, max_questions=max_questions)

        conv_status = str(diagnostic.get("convergence_status") or "needs_clarification").strip().lower()
        if conv_status == "converged":
            proactive_qs = []
            question_strings = []
        else:
            conv_status = "needs_clarification"
            proactive_qs = (diagnostic.get("proactive_questions") or [])[:max_questions]
            question_strings = [
                str(q.get("question") or "").strip()
                for q in proactive_qs
                if isinstance(q, dict) and str(q.get("question") or "").strip()
            ]
            if not question_strings:
                conv_status = "converged"

        # Pin realistic leading/competing article IDs across turns so early hypotheses are never lost
        pinned_ids: list[int] = []
        for cc in (diagnostic.get("competing_charges") or []):
            if str(cc.get("likelihood") or "") == "unlikely":
                continue
            aid = _parse_entry_int(str(cc.get("article") or ""))
            if aid and aid in self.articles_by_id and aid not in pinned_ids:
                pinned_ids.append(aid)
        for pid in prior_pinned_ids:
            if pid not in pinned_ids:
                pinned_ids.append(pid)

        raw_ef = diagnostic.get("extracted_facts")
        clean_ef: dict[str, str] = {}
        if isinstance(raw_ef, dict):
            for k, v in raw_ef.items():
                ks, vs = str(k or "").strip(), str(v or "").strip()
                if ks and vs:
                    clean_ef[ks[:24]] = vs[:180]

        return {
            "applicable": True,
            "graph_mode": graph_bundle["graph_mode"],
            "matched_communities": graph_bundle["matched_communities"],
            "bridge_cases": graph_bundle["bridge_cases"],
            "retrieved_candidates": candidates,
            "pinned_article_ids": pinned_ids[:5],
            "convergence_status": conv_status,
            "case_stage_summary": str(diagnostic.get("case_stage_summary") or ""),
            "extracted_facts": clean_ef,
            "concise_intake_reply": str(diagnostic.get("concise_intake_reply") or "").strip(),
            "competing_charges": (diagnostic.get("competing_charges") or [])[:4],
            "decisive_gaps": (diagnostic.get("decisive_gaps") or [])[:3],
            "proactive_questions": proactive_qs,
            "follow_up_strings": question_strings,
        }
