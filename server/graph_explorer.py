"""Interactive Graph Explorer backend serving BOTH:
1. The 4-layer Criminal Hierarchical Knowledge Graph (HierarGraph) (15,196 nodes / 73,349 edges)
   + paired w/o Auditor vs Full reproduction replay cases.
2. The platform's unified single LegalKnowledgeGraph (29,854 statutes + 723 SPC cases + 6 edge families).
"""
from __future__ import annotations

import json
import re
import threading
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

from server.legal_graph import (
    LegalKnowledgeGraph,
    extract_references,
    normalize_law_key,
    parse_article_number,
)


_ENTRY_RE = re.compile(r"第?\s*(\d{1,4})\s*条?")
_ZH_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9]+")

_AMT_RE = re.compile(
    r"(?:共计|价值|收受|收取|索取|骗取|盗窃|窃取|贪污|挪用|侵占|赔偿|损失|金额|获利|回扣款|赃款|人民币|现金)[^\d]{0,6}(\d+(?:\.\d+)?\s*余?\s*万?元)"
)
_FALLBACK_AMT_RE = re.compile(r"(\d{3,}(?:\.\d+)?\s*余?\s*万?元|\d+(?:\.\d+)?\s*余?万元)")
_INJURY_RE = re.compile(r"(重伤[一二]级|轻伤[一二]级|轻微伤|致人死亡|死亡|流产|鼻骨骨折|颅骨骨折|肋骨骨折|截肢|失明)")
_DRUG_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*余?(?:千克|公斤|克)(?:的)?(?:冰毒|海洛因|甲基苯丙胺|氯胺酮|K粉|麻古|大麻|鸦片|毒品)?|"
    r"(?:冰毒|海洛因|甲基苯丙胺|氯胺酮|K粉|麻古)\s*\d+(?:\.\d+)?\s*余?(?:千克|公斤|克))"
)
_YEAR_RE = re.compile(r"(20\d{2}|199\d)年")
_PROSECUTION_PREFIX_RE = re.compile(
    r"^.*?(?:起诉书指控[：:，,]?|起诉指控[：:，,]?|人民检察院指控[：:，,]?|公诉机关指控[：:，,]?|经审理查明[：:，,]?|审理查明[：:，,]?)"
)

_ACTOR_ROLE_RULES: list[tuple[str, str]] = [
    (r"村党支部书记|村主任|村委会主任|村文书|村委会委员", "村干部"),
    (r"医院副院长|中医院副院长|卫生院副院长", "医院副院长"),
    (r"医院院长|中医院院长|卫生院院长", "医院院长"),
    (r"骨伤科主任|科室主任|主治医师|医生", "医院医师"),
    (r"卫生局[^，。；]{0,6}科长", "卫生局科长"),
    (r"国土所所长|国土资源所所长", "国土所长"),
    (r"巡逻警察支队支队长|公安局[^，。；]{0,8}支队长", "警队支队长"),
    (r"公安局[^，。；]{0,10}(?:主任科员|民警|所长|副局长|局长)", "公安人员"),
    (r"建筑业管理处主任|城建办主任|规划局|住建局", "城建官员"),
    (r"采购部[^，。；]{0,8}(?:管理师|经理|主管|部长)", "国企采购员"),
    (r"电信[^，。；]{0,10}(?:经理|主管)|分公司[^，。；]{0,8}经理", "公司经理"),
    (r"出纳|会计|财务(?:总监|经理|主管)", "财务人员"),
    (r"镇长|乡长|副镇长|街道办", "乡镇干部"),
    (r"局长|副局长|处长|科长|主任|所长|站长", "公职人员"),
]


def _clean_crime_name(crime: str) -> str:
    s = re.sub(r"\s+", "", str(crime or ""))
    s = re.sub(r"的处罚规定$", "", s)
    s = re.sub(r"^单位犯", "", s)
    return s


def _build_cluster_display(top_crimes: list[str], raw_summary: str) -> tuple[str, str]:
    cleaned_crimes: list[str] = []
    for c in top_crimes or []:
        cc = _clean_crime_name(c)
        if cc and cc not in cleaned_crimes:
            cleaned_crimes.append(cc)
    if len(cleaned_crimes) >= 2:
        c1 = re.sub(r"罪$", "", cleaned_crimes[0])[:8]
        c2 = re.sub(r"罪$", "", cleaned_crimes[1])[:8]
        title = f"{c1}与{c2}" if len(c1) + len(c2) <= 11 else cleaned_crimes[0][:12]
    elif cleaned_crimes:
        title = cleaned_crimes[0][:12]
    else:
        title = "综合刑事社区"

    desc = re.sub(r"\s+", "", str(raw_summary or ""))
    desc = re.sub(r"^犯罪行为[：:]\s*", "", desc)
    if cleaned_crimes and (not desc or len(desc) < 4):
        desc = "、".join(cleaned_crimes[:3])
    elif cleaned_crimes and len(desc) <= 8:
        desc = f"{desc}（含{'、'.join(cleaned_crimes[:2])}）"
    return title, desc


def _compact_amount(raw: str) -> str:
    s = re.sub(r"\s+|余", "", str(raw or ""))
    m = re.fullmatch(r"(\d+(?:\.\d+)?)元", s)
    if m:
        val = float(m.group(1))
        if val >= 10000:
            w = val / 10000.0
            return f"{w:.1f}万" if w < 100 else f"{w:.0f}万"
        return f"{int(val)}元" if val.is_integer() else f"{val:g}元"
    return s.replace("万元", "万")


def _extract_actor_role(body: str) -> str:
    head = body[:200]
    for pat, lbl in _ACTOR_ROLE_RULES:
        if re.search(pat, head):
            return lbl
    return ""


def _extract_concrete_case_info(fact: str, crimes: list[str]) -> tuple[str, list[str], list[str]]:
    """Extract a natural, grammatical Chinese Subject+Verb+Object+Figure headline from real court text."""
    clean = re.sub(r"\s+", "", str(fact or ""))
    cleaned_crimes = [_clean_crime_name(c) for c in (crimes or []) if _clean_crime_name(c)]
    c0 = cleaned_crimes[0] if cleaned_crimes else "刑事案件"
    all_crimes_str = " ".join(cleaned_crimes)
    if not clean:
        return c0, [], []

    body = _PROSECUTION_PREFIX_RE.sub("", clean, count=1)
    role = _extract_actor_role(body)

    m_yr = _YEAR_RE.search(body)
    yr = f"{m_yr.group(1)}年" if m_yr else ""
    m_amt = _AMT_RE.search(body) or _FALLBACK_AMT_RE.search(body)
    amt = _compact_amount(m_amt.group(1)) if m_amt else ""
    m_drug = _DRUG_RE.search(body)
    drug = re.sub(r"\s+|的", "", m_drug.group(1)) if m_drug else ""
    m_inj = _INJURY_RE.search(body)
    inj = m_inj.group(1) if m_inj else ""

    tags: list[str] = []
    for t in (yr, role, drug, inj, amt):
        if t and t not in tags:
            tags.append(t)

    # 1) Corruption / Bribery / Duty / Embezzlement (check ANY crime in list so 诈骗+贪污 / 诈骗+职务侵占 land here!)
    if any(k in all_crimes_str for k in ("受贿", "贪污", "行贿", "挪用", "职务侵占", "滥用职权", "玩忽职守")):
        if re.search(r"耗材|药品|医疗器械", body) and re.search(r"回扣|收受|贿赂", body):
            core = f"{role or '医院人员'}采购收受回扣"
        elif re.search(r"公路修建|道路修建|修路", body) and re.search(r"收取|收受", body):
            core = f"{role or '村干部'}修公路受贿"
        elif re.search(r"招投标|投标", body) and re.search(r"收受|收取|贿赂", body):
            core = f"{role or '公职人员'}项目招投标受贿"
        elif re.search(r"建工险|意外伤害保险|保险公司", body) and re.search(r"要求|收受|贿赂", body):
            core = f"{role or '城建官员'}指定保险受贿"
        elif re.search(r"承接工程|改造工程|工程项目|装潢", body) and re.search(r"收受|收取|贿赂", body):
            core = f"{role or '公职人员'}承揽工程受贿"
        elif re.search(r"虚报([^，。；]{2,12}).*?骗取([^，。；]{2,8})", body):
            m = re.search(r"虚报([^，。；]{2,12}).*?骗取([^，。；]{2,8})", body)
            obj = re.sub(r"微型|建设来?", "", m.group(1))[:6]
            tgt = re.sub(r"^骗取?", "", m.group(2))[:6]
            core = f"虚报{obj}骗取{tgt}"
        elif re.search(r"逃避(?:或减轻)?(?:刑事)?处罚|减轻处罚", body):
            core = f"{role or '公职人员'}收钱帮嫌犯脱罪"
        elif re.search(r"非法养殖和捕捞|非法养殖", body) and re.search(r"提供帮助|收受", body):
            core = f"{role or '警队官员'}助非法养殖受贿"
        elif re.search(r"采购|备件|供应商", body) and re.search(r"收受|收取|贿赂", body):
            core = f"{role or '采购人员'}收供应商贿赂"
        elif re.search(r"购物卡", body) and re.search(r"收受|收取", body):
            core = f"{role or '公职人员'}收现金购物卡受贿"
        elif re.search(r"索取([^，。；]{2,8}?)(?:\d+余?[部台辆套个])?[,，]?(?:低价卖|变卖|出售)", body):
            m = re.search(r"索取([^，。；]{2,6}?)(?:\d+余?[部台辆套个])?[,，]?(?:低价卖|变卖|出售)", body)
            core = f"{role or '员工'}索取{m.group(1)}变卖"
        elif re.search(r"骗取国家补贴|套取国家|侵吞公款|挪用公款|挪用资金", body):
            m = re.search(r"(骗取国家补贴|套取国家[^，。；]{2,6}|侵吞公款|挪用公款|挪用资金)", body)
            core = f"{role}{m.group(1)}" if role and len(role) <= 4 else m.group(1)
        else:
            act = "职务侵占" if "职务侵占" in all_crimes_str else ("挪用公款" if "挪用" in all_crimes_str else ("贪污公款" if "贪污" in all_crimes_str else "利用职权受贿"))
            core = f"{role}{act}" if role else act
        hl = f"{core} {amt}".strip() if amt and amt not in core else core
        return hl, tags[:5], []

    # 2) Theft / Robbery / Fraud / Extortion
    if any(k in all_crimes_str for k in ("盗窃", "抢劫", "抢夺", "诈骗", "敲诈")):
        if re.search(r"砸车窗|砸碎车窗", body):
            m_obj = re.search(r"(?:盗窃|窃取|盗走)[^，。；]{0,14}?(女士挎包|手提包|挎包|钱包|手机|现金|财物)", body)
            core = f"砸车窗盗{m_obj.group(1) if m_obj else '车内财物'}"
        elif re.search(r"撬窗|爬窗|撬锁|撬门|溜门入室|技术开锁", body):
            m_way = re.search(r"(撬窗|爬窗|撬锁|撬门|溜门入室|技术开锁)", body)
            m_obj = re.search(r"(?:盗窃|窃取|盗走|窃取得)[^，。；]{0,14}?(数码相机|相机|笔记本电脑|手机|现金|首饰|财物|摩托车|电动车)", body)
            core = f"{m_way.group(1)}盗{m_obj.group(1) if m_obj else '室内财物'}"
        elif re.search(r"手机银行|支付宝|微信转账|银行卡", body) and re.search(r"盗走|盗刷|窃取|转走", body):
            core = "盗转手机银行/支付账户"
        elif re.search(r"网吧|网咖", body) and re.search(r"盗窃|窃取", body):
            core = "网吧多次盗窃手机财物"
        elif re.search(r"停车场|车棚|路边", body) and re.search(r"摩托车|电动三轮车|电动车", body):
            m_v = re.search(r"(摩托车|电动三轮车|电动车)", body)
            core = f"停车场盗走{m_v.group(1)}"
        elif re.search(r"黄杨树|电缆|变压器|原油|家禽|耕牛", body):
            m_o = re.search(r"(黄杨树|电缆|变压器|原油|家禽|耕牛)", body)
            core = f"盗窃{m_o.group(1)}"
        elif re.search(r"冒充(军人|警察|客服|公检法|领导)", body):
            m_r = re.search(r"冒充(军人|警察|客服|公检法|领导)", body)
            core = f"冒充{m_r.group(1)}实施诈骗"
        elif re.search(r"收购[^，。；]{0,6}(?:赃车|被盗)", body) or "掩饰、隐瞒" in all_crimes_str:
            core = "收购/销赃被盗财物"
        elif re.search(r"持刀|水果刀|菜刀|威胁|殴打", body) and "抢劫" in all_crimes_str:
            core = "持械威胁抢劫财物"
        elif "抢夺" in all_crimes_str and re.search(r"摩托车|电动车", body):
            core = "骑车飞车抢夺财物"
        else:
            m_o = re.search(r"(?:盗窃|窃取|盗走|骗取|抢走)[^，。；]{0,14}?(摩托车|电动车|手机|钱包|现金|挎包|汽车|财物|货款|款项)", body)
            verb = "诈骗" if "诈骗" in c0 else ("抢劫" if "抢劫" in c0 else ("抢夺" if "抢夺" in c0 else "盗窃"))
            core = f"{verb}{m_o.group(1)}" if m_o else f"{verb}他人财物"
        hl = f"{core} {amt}".strip() if amt and amt not in core else core
        return hl, tags[:5], []

    # 3) Violent / Assault / Injury
    if any(k in all_crimes_str for k in ("伤害", "杀人", "寻衅滋事", "聚众斗殴")):
        if re.search(r"孕妇|怀孕", body) and re.search(r"踢|殴打|流产", body):
            core = "口角踢打孕妇致流产"
        elif re.search(r"停车", body) and re.search(r"殴打|打伤", body):
            core = f"停车纠纷殴打致{inj or '受伤'}"
        elif re.search(r"(瓷碗|啤酒瓶|水果刀|菜刀|尖刀|铁棍|木棒|砖块)", body):
            m_w = re.search(r"(瓷碗|啤酒瓶|水果刀|菜刀|尖刀|铁棍|木棒|砖块)", body)
            w = m_w.group(1)
            verb = "砸伤" if w in ("瓷碗", "啤酒瓶", "砖块") else ("砍刺" if "刀" in w else "打伤")
            core = f"持{w}{verb}·{inj}" if inj else f"口角持{w}{verb}他人"
        else:
            core = f"纠纷殴打致{inj}" if inj else f"{c0.replace('罪', '')}案"
        return core, tags[:5], []

    # 4) Drugs
    if "毒品" in all_crimes_str or "吸毒" in all_crimes_str:
        if "容留" in all_crimes_str and "贩卖" in all_crimes_str:
            act = "贩卖毒品并容留吸毒"
        elif "容留" in all_crimes_str:
            act = "容留多人吸食毒品"
        elif "运输" in c0:
            act = "运输毒品"
        else:
            act = "贩卖毒品"
        tail = drug or amt
        return f"{act} {tail}".strip(), tags[:5], []

    # 5) Traffic / Forgery / Tax / Smuggling / Environment
    if "交通" in all_crimes_str or "危险驾驶" in all_crimes_str:
        if "醉酒" in body:
            return f"醉酒驾驶机动车 {inj}".strip(), tags[:5], []
        if "逃逸" in body:
            return f"交通肇事后逃逸 {inj}".strip(), tags[:5], []
        return f"违章驾驶致事故 {inj or amt}".strip(), tags[:5], []

    if re.search(r"(伪造|变造|虚开)([^，。；]{2,10})", body):
        m_f = re.search(r"(伪造|变造|虚开)([^，。；]{2,10})", body)
        obj = re.sub(r"了?一?[本张份个套]", "", m_f.group(2))[:8]
        core = f"{m_f.group(1)}{obj}"
        return f"{core} {amt}".strip() if amt else core, tags[:5], []

    # 6) Clean grammatical fallback (NEVER bare noun or bare number!)
    base = re.sub(r"罪$", "", c0)[:10] or "刑事案件"
    tail = drug or inj or amt
    hl = f"{role}{base} {tail}".strip() if role else f"{base} {tail}".strip()
    return hl, tags[:5], []


def _format_judicial_explanation(item: dict[str, Any]) -> dict[str, Any]:
    raw_from = re.sub(r"\.txt$", "", str(item.get("from") or "")).strip()
    if "直接受理立案侦查案件立案标准" in raw_from:
        short_src = "高检立案标准"
    else:
        short_src = re.sub(r"^最高人民法院(?:、最高人民检察院)?(?:、公安部)?关于(?:办理|审理)?", "", raw_from)
        short_src = re.sub(r"(?:刑事)?案件(?:具体)?(?:适用|应用)法律若干问题的解释$", "解释", short_src)
        short_src = re.sub(r"若干问题的(?:解释|规定)$", "解释", short_src)
        short_src = short_src[:12]

    raw_text = str(item.get("explain") or "").strip()
    clean_text = re.sub(r"[ \t\u3000]+", " ", raw_text).replace("\r\n", "\n").strip()
    compact = re.sub(r"\s+", "", clean_text)
    m_art = re.match(r"^(第[零〇一二两三四五六七八九十百千0-9]+条)", compact)
    art_str = m_art.group(1) if m_art else ""
    body_only = compact[len(art_str):]

    # Build a crisp, human-readable Chinese rule meaning (never raw slash numbers or broken prefixes!)
    m_sec = re.match(r"^（[一二三四五六七八九十]+）([\u4e00-\u9fff]{2,10}案)", body_only)
    m_bribe = re.search(
        r"(贪污或者受贿)数额在(三万元以上不满二十万元|二十万元以上不满三百万元|三百万元以上).*?(“数额(?:较大|巨大|特别巨大)”)",
        body_only,
    )
    if m_sec:
        card_gist = f"{m_sec.group(1)}立案与职务便利界定"
    elif m_bribe:
        tier = (
            m_bribe.group(2)
            .replace("以上不满", "~")
            .replace("三百万元", "300万")
            .replace("二十万元", "20万")
            .replace("三万元", "3万")
        )
        card_gist = f"贪污受贿 {tier}（{m_bribe.group(3).strip('“”')}）"
    elif "一千元至三千元以上" in body_only and "三万元至十万元以上" in body_only:
        card_gist = "盗窃 1千/3万/30万三档标准"
    else:
        clause = re.sub(r"^刑法第[一二三四五六七八九十百千]+条(?:第[一二三四]款)?(?:规定的)?", "", body_only)
        clause = re.split(r"[。；]", clause)[0]
        card_gist = clause[:16] + ("…" if len(clause) > 16 else "")

    return {
        "source_title": raw_from,
        "short_title": f"{short_src}{art_str}",
        "article_ref": art_str,
        "card_gist": card_gist,
        "text": clean_text,
    }

_CRIMINAL_DOMAINS: list[tuple[str, str, str, tuple[str, ...]]] = [
    (
        "property",
        "侵犯财产罪",
        "#f59e0b",
        ("盗窃", "诈骗", "抢劫", "抢夺", "敲诈勒索", "侵占", "毁坏财物", "挪用资金", "职务侵占"),
    ),
    (
        "person",
        "人身与公共安全",
        "#f43f5e",
        ("伤害", "杀人", "强奸", "交通肇事", "危险驾驶", "寻衅滋事", "拘禁", "拐卖", "放火", "失火", "爆炸", "枪支", "弹药", "猥亵", "遗弃", "虐待"),
    ),
    (
        "economy",
        "经济与职务犯罪",
        "#06b6d4",
        ("贪污", "受贿", "行贿", "挪用公款", "滥用职权", "玩忽职守", "走私", "虚开", "增值税", "发票", "商标", "假药", "劣药", "非法吸收", "信用卡", "集资", "合同诈骗", "生产、销售", "伪劣"),
    ),
    (
        "society",
        "妨害社会管理",
        "#8b5cf6",
        ("毒品", "贩卖", "容留", "吸毒", "赌博", "赌场", "伪造", "变造", "证件", "印章", "妨害公务", "卖淫", "掩饰", "盗伐", "滥伐", "猎捕", "野生动物", "聚众斗殴", "污染", "计算机", "偷越"),
    ),
]


def _classify_criminal_domain(text: str) -> tuple[str, str, str]:
    blob = str(text or "")
    best_id, best_label, best_color, best_hits = "society", "妨害社会管理", "#8b5cf6", 0
    for did, dlabel, dcolor, kws in _CRIMINAL_DOMAINS:
        hits = sum(1 for kw in kws if kw in blob)
        if hits > best_hits:
            best_id, best_label, best_color, best_hits = did, dlabel, dcolor, hits
    return best_id, best_label, best_color


def _extract_zh_terms(text: str) -> list[str]:
    cleaned = re.sub(r"便利店", "商店", str(text or ""))
    stop_grams = {"什么", "现在", "朋友", "昨晚", "一个", "一部", "一下", "时候", "我们", "他们", "已经", "可以", "怎么", "这个", "那个"}
    terms: list[str] = []
    seen: set[str] = set()
    for m in _ZH_TOKEN_RE.findall(cleaned):
        if len(m) <= 4:
            if m not in seen and m not in stop_grams:
                seen.add(m)
                terms.append(m)
        else:
            # Sliding 2-char and 3-char windows for colloquial Chinese matching
            for n in (2, 3, 4):
                for i in range(0, len(m) - n + 1):
                    sub = m[i : i + n]
                    if sub not in seen and sub not in stop_grams:
                        seen.add(sub)
                        terms.append(sub)
    return terms[:120]


def _find_repro_root(platform_root: Path) -> Path | None:
    candidates = [
        platform_root.parents[2] / "repro_LegalGraphRAG",
        platform_root.parents[1] / "repro_LegalGraphRAG",
        platform_root / "repro_LegalGraphRAG",
    ]
    for p in candidates:
        if (p / "outputs" / "main_experiment" / "hierargraph_viz.json").exists():
            return p
    return None


class HierarGraphVizStore:
    """Lazy-loaded pure-JSON query engine for the 4-layer Criminal HierarGraph."""

    def __init__(self, repro_root: Path | None, platform_root: Path | None = None) -> None:
        self.repro_root = repro_root
        self.platform_root = Path(platform_root).resolve() if platform_root is not None else Path(__file__).resolve().parents[1]
        self._loaded = False
        self._load_lock = threading.Lock()
        self.snapshot_mode = "unavailable"
        self.stats: dict[str, Any] = {}
        self.nodes: dict[str, dict[str, Any]] = {}
        self.edges: list[dict[str, Any]] = []
        self.out_edges: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.in_edges: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.cluster_members: dict[str, list[str]] = defaultdict(list)
        self.laws_by_entry: dict[int, list[str]] = defaultdict(list)
        self.repro_summary: dict[str, Any] = {}
        self.repro_cases: list[dict[str, Any]] = []
        self.repro_cases_by_id: dict[str, dict[str, Any]] = {}
        self._panorama_cache: dict[int, dict[str, Any]] = {}
        self._law_case_counts: dict[str, int] = {}
        self._case_cluster_map: dict[str, str] = {}
        self.raw_cases_by_id: dict[str, dict[str, Any]] = {}
        self.je_by_entry: dict[int, list[dict[str, Any]]] = defaultdict(list)
        self._cluster_scenes: dict[str, dict[str, Any]] = {}

    @property
    def _viz_path(self) -> Path | None:
        if self.repro_root is not None:
            full_p = self.repro_root / "outputs" / "main_experiment" / "hierargraph_viz.json"
            if full_p.exists():
                return full_p
        lite_p = self.platform_root / "data" / "criminal_graph_bench" / "hierargraph_viz_lite.json"
        if lite_p.exists():
            return lite_p
        return None

    @property
    def available(self) -> bool:
        return self._viz_path is not None

    def ensure_loaded(self) -> bool:
        if self._loaded:
            return bool(self.nodes)
        with self._load_lock:
            if self._loaded:
                return bool(self.nodes)
            viz_path = self._viz_path
            if viz_path is None:
                self._loaded = True
                return False

            payload = json.loads(viz_path.read_text(encoding="utf-8"))
            self.snapshot_mode = str(payload.get("snapshot_mode") or "full_local")
            self.stats = payload.get("stats") or {}
            self.nodes = payload.get("nodes") or {}
            self.edges = payload.get("edges") or []

            for e in self.edges:
                u, v, rel = e["source"], e["target"], e["relation"]
                self.out_edges[u].append(e)
                self.in_edges[v].append(e)
                if rel == "BELONGS_TO":
                    self.cluster_members[v].append(u)
                    self._case_cluster_map[u] = v
                elif rel == "RELATES_TO_LAW":
                    self._law_case_counts[v] = self._law_case_counts.get(v, 0) + 1

            for nid, n in self.nodes.items():
                if n.get("type") == "Laws" and n.get("entry"):
                    self.laws_by_entry[int(n["entry"])].append(nid)
                    if n.get("full_case_count"):
                        self._law_case_counts[nid] = max(
                            self._law_case_counts.get(nid, 0), int(n["full_case_count"])
                        )

            self._load_concrete_legal_assets()
            self._load_repro_comparison()
            self._loaded = True
            return bool(self.nodes)

    def _load_concrete_legal_assets(self) -> None:
        """Load raw CAIL court fact narratives (when local) and 657 bundled SPC/SPP judicial explanations."""
        # 1) Full court judgment facts (local full repro asset when present)
        if self.repro_root is not None:
            big_path = self.repro_root / "datas" / "main_experiment" / "cases_with_feature_big.json"
            if big_path.exists():
                try:
                    raw_list = json.loads(big_path.read_text(encoding="utf-8"))
                    for rec in raw_list:
                        cid = str(rec.get("id") or "")
                        if cid:
                            raw_name = rec.get("name")
                            if isinstance(raw_name, list):
                                clean_name = "、".join(str(x).strip() for x in raw_name if str(x).strip())
                            else:
                                clean_name = str(raw_name or "").strip()
                            clean_name = re.sub(r"^被告人\s*", "", clean_name)
                            self.raw_cases_by_id[cid] = {
                                "name": clean_name,
                                "fact": str(rec.get("fact") or "").replace("\r\n", "\n").strip(),
                            }
                except Exception:
                    pass

        # 2) 657 real SPC/SPP judicial explanation articles (prefer bundled bench file, fallback to repro_root)
        je_candidates = [self.platform_root / "data" / "criminal_graph_bench" / "judicial_explanations.json"]
        if self.repro_root is not None:
            je_candidates.append(self.repro_root / "raw_data" / "judicial_explanations.json")
        je_path = next((p for p in je_candidates if p.exists()), None)
        if je_path is not None:
            try:
                je_list = json.loads(je_path.read_text(encoding="utf-8"))
                for raw_item in je_list:
                    norm_item = raw_item
                    if "explain" not in raw_item and "content" in raw_item:
                        norm_item = {
                            "from": raw_item.get("source") or "",
                            "explain": f"{raw_item.get('article') or ''} {raw_item.get('content') or ''}".strip(),
                            "laws": raw_item.get("laws") or [],
                        }
                    formatted = _format_judicial_explanation(norm_item)
                    for entry in raw_item.get("laws") or []:
                        try:
                            self.je_by_entry[int(entry)].append(formatted)
                        except (TypeError, ValueError):
                            continue
                # Rank explanations whose source filename directly matches the statute's main crime first!
                for entry, items in self.je_by_entry.items():
                    lids = self.laws_by_entry.get(entry) or []
                    crime_stems = []
                    if lids:
                        for c in (self.nodes[lids[0]].get("crimes") or []):
                            stem = re.sub(r"罪$", "", str(c)).strip()
                            if len(stem) >= 2:
                                crime_stems.append(stem[:4])
                    items.sort(
                        key=lambda it: (
                            0 if any(st in it["source_title"] for st in crime_stems) else 1,
                            0 if "第一条" in it["article_ref"] or "第二条" in it["article_ref"] else 1,
                            len(it["source_title"]),
                        )
                    )
            except Exception:
                pass

        # 3) Precompute readable community display titles, descriptions & 3 vivid sample cases per community
        for cid, members in self.cluster_members.items():
            cnode = self.nodes.get(cid) or {}
            d_title, d_desc = _build_cluster_display(cnode.get("top_crimes") or [], cnode.get("summary") or "")
            ranked = sorted(
                members,
                key=lambda m: float((self.nodes.get(m) or {}).get("pagerank") or 0),
                reverse=True,
            )[:18]
            samples: list[dict[str, Any]] = []
            seen_hl: set[str] = set()
            for mid in ranked:
                mnode = self.nodes.get(mid) or {}
                raw = self.raw_cases_by_id.get(str(mnode.get("caseId") or ""))
                if not raw:
                    continue
                hl, tags, _ = _extract_concrete_case_info(raw["fact"], mnode.get("crime") or [])
                if len(samples) < 3 and hl and hl not in seen_hl:
                    seen_hl.add(hl)
                    samples.append(
                        {
                            "id": mid,
                            "caseId": str(mnode.get("caseId") or ""),
                            "headline": hl,
                            "tags": tags[:3],
                            "excerpt": re.sub(r"\s+", " ", raw["fact"])[:110],
                        }
                    )
            self._cluster_scenes[cid] = {
                "display_title": d_title,
                "display_desc": d_desc,
                "sample_cases": samples,
            }

    def _load_repro_comparison(self) -> None:
        repro_dir = None
        if self.repro_root is not None and (self.repro_root / "outputs" / "repro_run" / "repro_summary.json").exists():
            repro_dir = self.repro_root / "outputs" / "repro_run"
        else:
            bundled = Path(__file__).resolve().parents[1] / "data" / "criminal_graph_bench" / "repro_run"
            if (bundled / "repro_summary.json").exists():
                repro_dir = bundled
        if repro_dir is None:
            return
        sum_path = repro_dir / "repro_summary.json"
        a3_path = repro_dir / "arm3_wo_auditor_results.json"
        a4_path = repro_dir / "arm4_full_results.json"
        if sum_path.exists():
            self.repro_summary = json.loads(sum_path.read_text(encoding="utf-8"))
        if not (a3_path.exists() and a4_path.exists()):
            return

        a3 = json.loads(a3_path.read_text(encoding="utf-8"))
        a4 = json.loads(a4_path.read_text(encoding="utf-8"))

        def _norm_chg(vals: Any) -> list[str]:
            if vals is None:
                return []
            if not isinstance(vals, list):
                vals = [vals]
            out = []
            for v in vals:
                s = str(v).strip()
                if not s:
                    continue
                if s != "无罪" and not s.endswith("罪"):
                    s += "罪"
                out.append(s)
            return out

        def _norm_laws(vals: Any) -> list[int]:
            if vals is None:
                return []
            if not isinstance(vals, list):
                vals = [vals]
            out = []
            for v in vals:
                m = re.findall(r"\d+", str(v))
                if m:
                    out.append(int(m[0]))
            return sorted(set(out))

        items = []
        for c3, c4 in zip(a3, a4):
            cid = str(c3.get("id"))
            true_charges = _norm_chg(c3.get("true_charge"))
            true_laws = _norm_laws(c3.get("law_article"))
            j3_list = c3.get("judge_res") or []
            j4_list = c4.get("judge_res") or []
            if not j3_list or not j4_list:
                continue
            j3, j4 = j3_list[0], j4_list[0]
            jr3 = j3.get("judge_result") or {}
            jr4 = j4.get("judge_result") or {}
            pred3_chg = _norm_chg(jr3.get("charge_name"))
            pred4_chg = _norm_chg(jr4.get("charge_name"))
            pred3_laws = _norm_laws(jr3.get("law_article"))
            pred4_laws = _norm_laws(jr4.get("law_article"))
            ret_entries = sorted(set(int(x) for x in (j4.get("retrieved_law_entries") or [])))
            ver_entries = sorted(set(int(x) for x in (j4.get("verified_law_entries") or [])))
            pruned_entries = [x for x in ret_entries if x not in ver_entries]

            chg3_ok = set(pred3_chg) == set(true_charges)
            chg4_ok = set(pred4_chg) == set(true_charges)
            law3_ok = set(pred3_laws) == set(true_laws)
            law4_ok = set(pred4_laws) == set(true_laws)

            if not ver_entries:
                tag = "over_pruned_empty"
                tag_label = "Auditor 全部剪空"
                priority = 2
            elif (chg4_ok and not chg3_ok) or (law4_ok and not law3_ok):
                tag = "auditor_improved"
                tag_label = "Auditor 纠偏提分"
                priority = 0
            elif (chg3_ok and not chg4_ok) or (law3_ok and not law4_ok):
                tag = "auditor_overpruned"
                tag_label = "Auditor 过度裁剪"
                priority = 1
            else:
                tag = "same_outcome"
                tag_label = "结果一致"
                priority = 3

            rec = {
                "case_id": cid,
                "defendant": j4.get("name", "被告人"),
                "fact_preview": str(c3.get("fact", ""))[:260],
                "true_charges": true_charges,
                "true_laws": true_laws,
                "true_term": (c3.get("term_of_imprisonment") or {}).get("imprisonment"),
                "wo_auditor": {
                    "charges": pred3_chg,
                    "laws": pred3_laws,
                    "term": (jr3.get("term_of_imprisonment") or {}).get("imprisonment"),
                    "charge_ok": chg3_ok,
                    "law_ok": law3_ok,
                },
                "with_auditor": {
                    "charges": pred4_chg,
                    "laws": pred4_laws,
                    "term": (jr4.get("term_of_imprisonment") or {}).get("imprisonment"),
                    "charge_ok": chg4_ok,
                    "law_ok": law4_ok,
                },
                "retrieved_law_entries": ret_entries,
                "verified_law_entries": ver_entries,
                "pruned_law_entries": pruned_entries,
                "tag": tag,
                "tag_label": tag_label,
                "_priority": priority,
            }
            items.append(rec)
            self.repro_cases_by_id[cid] = rec

        items.sort(key=lambda r: (r["_priority"], -len(r["pruned_law_entries"]), int(r["case_id"]) if r["case_id"].isdigit() else 9999))
        for it in items:
            it.pop("_priority", None)
        self.repro_cases = items

    def overview(self) -> dict[str, Any]:
        if not self.ensure_loaded():
            return {"available": False, "error": "HierarGraph 离线快照尚未生成"}

        nc = self.stats.get("node_counts") or {}
        ec = self.stats.get("edge_counts") or {}

        clusters = []
        for nid, n in self.nodes.items():
            if n.get("type") != "Cluster":
                continue
            members = self.cluster_members.get(nid) or []
            dom_id, dom_label, dom_color = _classify_criminal_domain(
                " ".join(n.get("top_crimes") or []) + " " + str(n.get("summary") or "")
            )
            sc_info = self._cluster_scenes.get(nid) or {}
            d_title, d_desc = _build_cluster_display(n.get("top_crimes") or [], n.get("summary") or "")
            clusters.append(
                {
                    "id": nid,
                    "label": n.get("label") or f"社区 #{nid}",
                    "display_title": sc_info.get("display_title") or d_title,
                    "summary": sc_info.get("display_desc") or d_desc,
                    "top_crimes": [_clean_crime_name(c) for c in (n.get("top_crimes") or [])[:5]],
                    "case_count": len(members),
                    "domain": dom_id,
                    "domain_label": dom_label,
                    "domain_color": dom_color,
                }
            )
        clusters.sort(key=lambda c: c["case_count"], reverse=True)

        top_laws = []
        seen_entries: set[int] = set()
        law_ranked = []
        for nid, n in self.nodes.items():
            if n.get("type") != "Laws" or not n.get("entry"):
                continue
            in_cnt = sum(1 for e in (self.in_edges.get(nid) or []) if e.get("relation") == "RELATES_TO_LAW")
            law_ranked.append((in_cnt, int(n["entry"]), nid, n))
        law_ranked.sort(key=lambda row: (-row[0], row[1]))
        for in_cnt, entry_num, nid, n in law_ranked:
            if entry_num in seen_entries:
                continue
            seen_entries.add(entry_num)
            crimes = [str(c) for c in (n.get("crimes") or []) if str(c).strip()]
            top_laws.append(
                {
                    "id": nid,
                    "entry": entry_num,
                    "label": f"刑法第{entry_num}条",
                    "crimes": crimes[:3],
                    "case_count": in_cnt,
                    "dep_count": len(n.get("judge_dep") or []),
                }
            )
            if len(top_laws) >= 32:
                break

        return {
            "available": True,
            "graph_id": "hierar",
            "title": "四层刑事要件知识图谱（HierarGraph）",
            "subtitle": "Ontology 本体社区层 + Fact 案情/法条/罪名层 + Rule 诊断清单层（14,047 真实刑事案例全量构建）",
            "stats": self.stats,
            "layers": [
                {
                    "id": "ontology_cluster",
                    "name": "Ontology 社区层",
                    "node_type": "Cluster",
                    "count": int(nc.get("Cluster", 0)),
                    "color": "#a78bfa",
                    "desc": "Louvain 社区检测聚出的 61 个主题案件社区 + LLM 摘要",
                },
                {
                    "id": "fact_case",
                    "name": "Fact 案例特征层",
                    "node_type": "Cases",
                    "count": int(nc.get("Cases", 0)),
                    "color": "#2dd4bf",
                    "desc": "四维本体对齐（被告/行为/财物/主观意图）真实刑事案例 + kNN 语义相似网",
                },
                {
                    "id": "fact_law_crime",
                    "name": "Fact 法条/罪名层",
                    "node_type": "Laws",
                    "count": int(nc.get("Laws", 0)) + int(nc.get("Crimes", 0)),
                    "color": "#60a5fa",
                    "desc": f"{int(nc.get('Laws', 0))} 条刑法分则条文与 {int(nc.get('Crimes', 0))} 项罪名锚点",
                },
                {
                    "id": "rule_elements",
                    "name": "Rule 司法解释&要件",
                    "node_type": "RuleElement",
                    "count": sum(len(n.get("judge_dep") or []) for n in self.nodes.values() if n.get("type") == "Laws")
                    + sum(len(v) for v in self.je_by_entry.values()),
                    "color": "#34d399",
                    "desc": "两高司法解释具体入罪数额/裁判细则 + 刑法构成要件诊断清单（Rule Layer · 司法解释与要件层）",
                },
            ],
            "schema_links": [
                {
                    "from": "Cases",
                    "to": "Cluster",
                    "relation": "BELONGS_TO",
                    "label": "归属社区",
                    "count": int(ec.get("BELONGS_TO", 0)),
                    "color": "#8b5cf6",
                },
                {
                    "from": "Cases",
                    "to": "Cases",
                    "relation": "SIMILAR_TO",
                    "label": "kNN 语义相似 (Top-3)",
                    "count": int(ec.get("SIMILAR_TO", 0)),
                    "color": "#14b8a6",
                },
                {
                    "from": "Cases",
                    "to": "Laws",
                    "relation": "RELATES_TO_LAW",
                    "label": "案例适用法条",
                    "count": int(ec.get("RELATES_TO_LAW", 0)),
                    "color": "#3b82f6",
                },
                {
                    "from": "Laws",
                    "to": "Crimes",
                    "relation": "RELATED_CRIME",
                    "label": "法条规定罪名",
                    "count": int(ec.get("RELATED_CRIME", 0)),
                    "color": "#f59e0b",
                },
            ],
            "clusters": clusters,
            "top_laws": top_laws,
            "repro_cases": self.repro_cases[:30],
            "repro_summary": self.repro_summary,
        }

    def _pack_subgraph(
        self,
        node_ids: set[str],
        *,
        center_id: str | None = None,
        extra_nodes: list[dict[str, Any]] | None = None,
        extra_edges: list[dict[str, Any]] | None = None,
        title: str = "",
        subtitle: str = "",
        repro_detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        packed_nodes = []
        for nid in node_ids:
            n = self.nodes.get(nid)
            if not n:
                continue
            item = dict(n)
            item["is_center"] = (nid == center_id)
            ntype = item.get("type")
            if ntype == "Cluster":
                item["case_count"] = len(self.cluster_members.get(nid) or [])
                dom_id, dom_label, dom_color = _classify_criminal_domain(
                    " ".join(item.get("top_crimes") or []) + " " + str(item.get("summary") or "")
                )
                item["domain"] = dom_id
                item["domain_label"] = dom_label
                item["domain_color"] = dom_color
                sc_info = self._cluster_scenes.get(nid) or {}
                d_title, d_desc = _build_cluster_display(item.get("top_crimes") or [], item.get("summary") or "")
                item["display_title"] = sc_info.get("display_title") or d_title
                item["summary"] = sc_info.get("display_desc") or d_desc
                item["top_crimes"] = [_clean_crime_name(c) for c in (item.get("top_crimes") or [])]
                item["sample_cases"] = sc_info.get("sample_cases") or []
            elif ntype == "Cases":
                raw = self.raw_cases_by_id.get(str(item.get("caseId") or ""))
                if raw and raw.get("fact"):
                    hl, ftags, _ = _extract_concrete_case_info(raw["fact"], item.get("crime") or [])
                    item["fact_headline"] = hl
                    item["fact_tags"] = ftags
                    item["fact_full"] = raw["fact"][:1400]
                    item["defendant_name"] = raw.get("name") or ""
            elif ntype == "Laws":
                item["case_count"] = self._law_case_counts.get(nid, 0)
                entry_num = int(item.get("entry") or 0)
                je_items = self.je_by_entry.get(entry_num) or []
                if je_items:
                    item["judicial_explanations"] = je_items[:12]
                    if not item.get("related_laws"):
                        item["related_laws"] = [f"《{x['source_title']}》{x['text'][:240]}" for x in je_items[:10]]
            item["degree"] = int(item.get("degree") or (len(self.out_edges.get(nid, [])) + len(self.in_edges.get(nid, []))))
            packed_nodes.append(item)
        if extra_nodes:
            packed_nodes.extend(extra_nodes)

        packed_edges = []
        seen_e: set[tuple[str, str, str]] = set()
        for nid in node_ids:
            for e in self.out_edges.get(nid, []):
                if e["target"] in node_ids:
                    key = (e["source"], e["target"], e["relation"])
                    if key not in seen_e:
                        seen_e.add(key)
                        packed_edges.append(e)
        if extra_edges:
            for e in extra_edges:
                key = (e["source"], e["target"], e["relation"])
                if key not in seen_e:
                    seen_e.add(key)
                    packed_edges.append(e)

        return {
            "graph_id": "hierar",
            "title": title,
            "subtitle": subtitle,
            "center_id": center_id,
            "nodes": packed_nodes,
            "edges": packed_edges,
            "edge_type_counts": dict(Counter(e["relation"] for e in packed_edges)),
            "repro_detail": repro_detail,
        }

    def panorama_subgraph(self, max_laws: int = 18) -> dict[str, Any]:
        """Macro Constellation Panorama: all 61 Louvain communities + top bridge criminal laws + cross-community bridges."""
        if not self.ensure_loaded():
            return {"nodes": [], "edges": [], "title": "未加载"}
        k_laws = max(8, min(28, int(max_laws)))
        if k_laws in self._panorama_cache:
            return self._panorama_cache[k_laws]

        cluster_ids = [nid for nid, n in self.nodes.items() if n.get("type") == "Cluster"]
        cluster_set = set(cluster_ids)

        # Compute cluster -> law weights & community span per law
        cl_law_counts: dict[str, Counter[str]] = defaultdict(Counter)
        law_clusters: dict[str, set[str]] = defaultdict(set)
        cross_sim_weights: Counter[tuple[str, str]] = Counter()

        for e in self.edges:
            rel = e["relation"]
            u, v = e["source"], e["target"]
            if rel == "RELATES_TO_LAW":
                cid = self._case_cluster_map.get(u)
                if cid and cid in cluster_set:
                    cl_law_counts[cid][v] += 1
                    law_clusters[v].add(cid)
            elif rel == "SIMILAR_TO":
                cu = self._case_cluster_map.get(u)
                cv = self._case_cluster_map.get(v)
                if cu and cv and cu != cv:
                    pair = (cu, cv) if cu < cv else (cv, cu)
                    cross_sim_weights[pair] += 1

        # Pick top bridge statutes ranked by (community span, total cited cases)
        law_candidates = []
        seen_entries: set[int] = set()
        for lid, cset in law_clusters.items():
            lnode = self.nodes.get(lid) or {}
            entry = int(lnode.get("entry") or 0)
            if not entry:
                continue
            law_candidates.append((len(cset), self._law_case_counts.get(lid, 0), entry, lid))
        law_candidates.sort(key=lambda row: (-row[0], -row[1], row[2]))

        hub_law_ids: list[str] = []
        for _, _, entry, lid in law_candidates:
            if entry in seen_entries:
                continue
            seen_entries.add(entry)
            hub_law_ids.append(lid)
            if len(hub_law_ids) >= k_laws:
                break
        hub_law_set = set(hub_law_ids)

        packed_nodes: list[dict[str, Any]] = []
        for cid in cluster_ids:
            c = dict(self.nodes[cid])
            members = self.cluster_members.get(cid) or []
            dom_id, dom_label, dom_color = _classify_criminal_domain(
                " ".join(c.get("top_crimes") or []) + " " + str(c.get("summary") or "")
            )
            c["case_count"] = len(members)
            c["domain"] = dom_id
            c["domain_label"] = dom_label
            c["domain_color"] = dom_color
            c["degree"] = len(cl_law_counts.get(cid) or {})
            c["is_center"] = False
            sc_info = self._cluster_scenes.get(cid) or {}
            d_title, d_desc = _build_cluster_display(c.get("top_crimes") or [], c.get("summary") or "")
            c["display_title"] = sc_info.get("display_title") or d_title
            c["summary"] = sc_info.get("display_desc") or d_desc
            c["top_crimes"] = [_clean_crime_name(x) for x in (c.get("top_crimes") or [])]
            c["sample_cases"] = sc_info.get("sample_cases") or []
            packed_nodes.append(c)

        for lid in hub_law_ids:
            lw = dict(self.nodes[lid])
            dom_id, dom_label, dom_color = _classify_criminal_domain(
                " ".join(lw.get("crimes") or []) + " " + str(lw.get("description") or "")[:120]
            )
            lw["case_count"] = self._law_case_counts.get(lid, 0)
            lw["community_span"] = len(law_clusters.get(lid) or set())
            lw["domain"] = dom_id
            lw["domain_label"] = dom_label
            lw["domain_color"] = dom_color
            lw["is_center"] = False
            lw["is_hub"] = True
            je_items = self.je_by_entry.get(int(lw.get("entry") or 0)) or []
            if je_items:
                lw["judicial_explanations"] = je_items[:10]
            packed_nodes.append(lw)

        packed_edges: list[dict[str, Any]] = []
        # Connect each cluster to its top 2 hub statutes (ensures clean bridge skeleton)
        for cid in cluster_ids:
            added = 0
            for lid, w in cl_law_counts[cid].most_common(6):
                if lid in hub_law_set and w >= 2:
                    packed_edges.append({"source": cid, "target": lid, "relation": "CLUSTER_LAW_BRIDGE", "weight": int(w)})
                    added += 1
                    if added >= 2:
                        break

        # Add top cross-community semantic similarity bridges so constellation feels organically connected
        cl_sim_deg: Counter[str] = Counter()
        for (cu, cv), w in cross_sim_weights.most_common(140):
            if w < 3:
                break
            if cl_sim_deg[cu] >= 3 and cl_sim_deg[cv] >= 3:
                continue
            packed_edges.append({"source": cu, "target": cv, "relation": "CROSS_COMMUNITY_SIM", "weight": int(w)})
            cl_sim_deg[cu] += 1
            cl_sim_deg[cv] += 1
            if len([e for e in packed_edges if e["relation"] == "CROSS_COMMUNITY_SIM"]) >= 68:
                break

        result = {
            "graph_id": "hierar",
            "mode": "panorama",
            "title": "四层刑事要件图谱 · 全景星座图（61 主题社区 × 核心刑法枢纽）",
            "subtitle": f"浓缩 15,196 节点 / 73,349 边全貌：按刑法四大领域分区展示全部 {len(cluster_ids)} 个社区与 {len(hub_law_ids)} 条高频枢纽法条 · 双击任意节点下钻",
            "center_id": None,
            "nodes": packed_nodes,
            "edges": packed_edges,
            "edge_type_counts": dict(Counter(e["relation"] for e in packed_edges)),
            "domains": [
                {"id": did, "label": dlabel, "color": dcolor}
                for did, dlabel, dcolor, _ in _CRIMINAL_DOMAINS
            ],
        }
        self._panorama_cache[k_laws] = result
        return result

    def _build_rule_elements(
        self,
        law_ids: list[str],
        *,
        max_per_law: int = 6,
        max_total: int = 8,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Materialize Rule Layer: real SPC/SPP judicial explanations FIRST + concrete constituent elements."""
        rule_nodes: list[dict[str, Any]] = []
        rule_edges: list[dict[str, Any]] = []
        for lid in law_ids:
            if len(rule_nodes) >= max_total:
                break
            lnode = self.nodes.get(lid)
            if not lnode or lnode.get("type") != "Laws":
                continue
            entry = int(lnode.get("entry") or 0)
            llabel = lnode.get("label") or f"刑法第{entry}条"

            # 1) Real SPC/SPP Judicial Interpretation articles (concrete thresholds & sentencing standards!)
            je_items = self.je_by_entry.get(entry) or []
            je_cap = min(3, max(2, max_per_law // 2))
            for jidx, je in enumerate(je_items[:je_cap]):
                if len(rule_nodes) >= max_total:
                    break
                jid = f"jrule:{lid}:{jidx}"
                rule_nodes.append(
                    {
                        "id": jid,
                        "type": "JudicialRule",
                        "label": je["short_title"],
                        "card_gist": je["card_gist"],
                        "source_title": je["source_title"],
                        "article_ref": je["article_ref"],
                        "law_id": lid,
                        "law_label": llabel,
                        "entry": entry,
                        "description": je["text"],
                        "degree": 1,
                        "is_center": False,
                    }
                )
                rule_edges.append({"source": lid, "target": jid, "relation": "HAS_JUDICIAL_RULE"})

            # 2) Core constituent-element diagnostic rules (skip tautologies like "犯贪污罪")
            raw_deps = [str(d).strip() for d in (lnode.get("judge_dep") or []) if str(d).strip()]
            meaningful_deps = [d for d in raw_deps if not re.fullmatch(r"(?:是否)?犯[\u4e00-\u9fff]{2,8}罪", d)]
            deps = meaningful_deps or raw_deps
            dep_cap = max(2, max_per_law - min(len(je_items), je_cap))
            for idx, dep in enumerate(deps[:dep_cap]):
                if len(rule_nodes) >= max_total:
                    break
                rid = f"rule:{lid}:{idx}"
                rule_nodes.append(
                    {
                        "id": rid,
                        "type": "RuleElement",
                        "label": dep,
                        "law_id": lid,
                        "law_label": llabel,
                        "entry": entry,
                        "element_index": idx + 1,
                        "description": f"《刑法》第{entry}条（{'、'.join((lnode.get('crimes') or [])[:2])}）构成要件第 {idx + 1} 项规则：{dep}",
                        "degree": 1,
                        "is_center": False,
                    }
                )
                rule_edges.append({"source": lid, "target": rid, "relation": "HAS_ELEMENT"})
        return rule_nodes, rule_edges

    def cluster_subgraph(self, cluster_id: str, max_cases: int = 12) -> dict[str, Any]:
        if not self.ensure_loaded():
            return {"nodes": [], "edges": [], "title": "未加载"}
        cid = str(cluster_id)
        if cid not in self.nodes:
            return {"nodes": [], "edges": [], "title": f"未找到社区 {cid}"}

        members = list(self.cluster_members.get(cid) or [])
        member_set = set(members)
        members.sort(
            key=lambda m: (
                float(self.nodes[m].get("pagerank") or 0) * 0.7 + int(self.nodes[m].get("degree") or 0) * 0.3
            ),
            reverse=True,
        )
        target_cases = max(6, min(28, max_cases))

        # Similarity-connected sampling so real SIMILAR_TO case webs appear instead of an isolated tree!
        chosen_cases: list[str] = []
        chosen_set: set[str] = set()
        seed_count = max(4, target_cases // 2)
        for m in members[:seed_count]:
            chosen_cases.append(m)
            chosen_set.add(m)

        for seed in list(chosen_cases):
            if len(chosen_cases) >= target_cases:
                break
            sim_neighbors = [
                e["target"] for e in self.out_edges.get(seed, []) if e["relation"] == "SIMILAR_TO"
            ] + [
                e["source"] for e in self.in_edges.get(seed, []) if e["relation"] == "SIMILAR_TO"
            ]
            # Prefer same-community similar cases first so community cohesion is clear
            sim_neighbors.sort(key=lambda x: (0 if x in member_set else 1, -float((self.nodes.get(x) or {}).get("pagerank") or 0)))
            for nb in sim_neighbors[:2]:
                if nb not in chosen_set and nb in self.nodes and len(chosen_cases) < target_cases:
                    chosen_cases.append(nb)
                    chosen_set.add(nb)

        for m in members:
            if len(chosen_cases) >= target_cases:
                break
            if m not in chosen_set:
                chosen_cases.append(m)
                chosen_set.add(m)

        node_ids: set[str] = {cid, *chosen_cases}

        # Pull connected Laws and Crimes for those cases (plus up to 2 neighbor communities bridged by similar cases)
        law_freq: Counter[str] = Counter()
        bridge_clusters: Counter[str] = Counter()
        for m in chosen_cases:
            for e in self.out_edges.get(m, []):
                if e["relation"] == "RELATES_TO_LAW":
                    law_freq[e["target"]] += 1
                elif e["relation"] == "BELONGS_TO" and e["target"] != cid:
                    bridge_clusters[e["target"]] += 1

        for bc, _ in bridge_clusters.most_common(2):
            node_ids.add(bc)

        top_laws = [lid for lid, _ in law_freq.most_common(min(8, max(4, target_cases // 2)))]
        node_ids.update(top_laws)

        crime_ids: list[str] = []
        for lid in top_laws[:5]:
            for e in self.out_edges.get(lid, []):
                if e["relation"] == "RELATED_CRIME" and len(crime_ids) < 8:
                    crime_ids.append(e["target"])
        node_ids.update(crime_ids)

        # Attach real Rule Layer constituent elements for the top 2 laws in this community
        rule_nodes, rule_edges = self._build_rule_elements(top_laws[:3], max_per_law=3, max_total=8)

        cnode = self.nodes[cid]
        return self._pack_subgraph(
            node_ids,
            center_id=cid,
            extra_nodes=rule_nodes,
            extra_edges=rule_edges,
            title=f"社区 #{cid} · {cnode.get('summary', '')[:42]}",
            subtitle=f"共 {len(members)} 件案例，展示 {len(chosen_cases)} 案语义网、{len(top_laws)} 条核心刑法与 {len(rule_nodes)} 项 Rule 构成要件",
        )

    def expand_node(self, node_id: str, existing_ids: list[str], limit: int = 10) -> dict[str, Any]:
        """Incrementally bloom unvisited neighbors of a node onto the live canvas."""
        if not self.ensure_loaded() or node_id not in self.nodes:
            return {"new_nodes": [], "new_edges": []}
        existing = set(existing_ids or [])
        existing.add(node_id)

        candidates: list[tuple[int, float, str]] = []
        seen_c: set[str] = set()
        rel_priority = {
            "RELATES_TO_LAW": 0,
            "RELATED_CRIME": 1,
            "SIMILAR_TO": 2,
            "BELONGS_TO": 3,
        }
        for e in self.out_edges.get(node_id, []):
            nb = e["target"]
            if nb not in existing and nb not in seen_c and nb in self.nodes:
                seen_c.add(nb)
                pr = float(self.nodes[nb].get("pagerank") or 0) + self._law_case_counts.get(nb, 0) * 0.001
                candidates.append((rel_priority.get(e["relation"], 5), -pr, nb))
        for e in self.in_edges.get(node_id, []):
            nb = e["source"]
            if nb not in existing and nb not in seen_c and nb in self.nodes:
                seen_c.add(nb)
                pr = float(self.nodes[nb].get("pagerank") or 0) + self._law_case_counts.get(nb, 0) * 0.001
                candidates.append((rel_priority.get(e["relation"], 5) + 1, -pr, nb))

        candidates.sort()
        picked = [nid for _, _, nid in candidates[: max(4, min(16, limit))]]
        if not picked:
            return {"new_nodes": [], "new_edges": []}

        all_ids = existing | set(picked)
        packed = self._pack_subgraph(all_ids, center_id=node_id)
        picked_set = set(picked)
        new_nodes = [n for n in packed["nodes"] if n["id"] in picked_set]
        new_edges = [e for e in packed["edges"] if e["source"] in picked_set or e["target"] in picked_set]
        return {"new_nodes": new_nodes, "new_edges": new_edges}

    def shortest_path(self, source_id: str, target_id: str) -> dict[str, Any]:
        """Compute cross-layer shortest reasoning path across the full 15,196-node HierarGraph."""
        if not self.ensure_loaded():
            return {"found": False, "error": "图谱未加载"}
        if source_id not in self.nodes or target_id not in self.nodes:
            return {"found": False, "error": "起点或终点节点不存在"}
        if source_id == target_id:
            return {"found": True, "path_node_ids": [source_id], "path_edge_keys": [], "hop_count": 0}

        q: deque[str] = deque([source_id])
        parent: dict[str, tuple[str, dict[str, Any]] | None] = {source_id: None}
        depth: dict[str, int] = {source_id: 0}
        found = False

        while q:
            cur = q.popleft()
            d = depth[cur]
            if d >= 6:
                continue
            # Traverse both outgoing and incoming edges across all layers
            neighbors: list[tuple[str, dict[str, Any]]] = []
            for e in self.out_edges.get(cur, []):
                neighbors.append((e["target"], e))
            for e in self.in_edges.get(cur, []):
                neighbors.append((e["source"], e))
            for nb, edge in neighbors:
                if nb in parent:
                    continue
                parent[nb] = (cur, edge)
                depth[nb] = d + 1
                if nb == target_id:
                    found = True
                    break
                # Avoid exploding through giant 700-case clusters unless target is directly inside
                if self.nodes.get(nb, {}).get("type") == "Cluster" and d >= 2:
                    continue
                q.append(nb)
            if found:
                break

        if not found:
            return {"found": False, "error": "两节点在 6 跳内无连通路径"}

        path_nodes: list[str] = []
        path_edges: list[dict[str, Any]] = []
        cur = target_id
        while cur is not None:
            path_nodes.append(cur)
            prev = parent[cur]
            if prev is None:
                break
            prev_id, edge = prev
            path_edges.append(edge)
            cur = prev_id
        path_nodes.reverse()
        path_edges.reverse()

        # Enrich context around the path so the path sits naturally inside its neighborhood
        ctx_ids: set[str] = set(path_nodes)
        for pid in path_nodes:
            for e in self.out_edges.get(pid, [])[:4]:
                if len(ctx_ids) < 26:
                    ctx_ids.add(e["target"])
            for e in self.in_edges.get(pid, [])[:3]:
                if len(ctx_ids) < 26:
                    ctx_ids.add(e["source"])

        src_lbl = self.nodes[source_id].get("label", source_id)
        tgt_lbl = self.nodes[target_id].get("label", target_id)
        sub = self._pack_subgraph(
            ctx_ids,
            center_id=source_id,
            title=f"跨层路径追踪 · {src_lbl} → {tgt_lbl}（{len(path_edges)} 跳）",
            subtitle="高亮展示 四层刑事要件图谱 全图最短跨层推理路径及其 1-hop 上下文",
        )
        sub["path_node_ids"] = path_nodes
        sub["path_edge_keys"] = [f"{e['source']}->{e['target']}:{e['relation']}" for e in path_edges]
        return {
            "found": True,
            "hop_count": len(path_edges),
            "path_node_ids": path_nodes,
            "path_edge_keys": sub["path_edge_keys"],
            "path_steps": [
                {
                    "id": nid,
                    "type": self.nodes[nid].get("type"),
                    "label": self.nodes[nid].get("label", nid),
                }
                for nid in path_nodes
            ],
            "subgraph": sub,
        }

    def trace_query(
        self,
        query_text: str,
        limit: int = 14,
        clarifier: Any = None,
        focus_articles: list[int] | None = None,
    ) -> dict[str, Any]:
        """Run unified 4-layer hierarchical graph trace (Query -> Community/Cases -> Core Competing Laws -> L4 Rules)."""
        if not self.ensure_loaded():
            return {"nodes": [], "edges": [], "title": "图谱未就绪"}
        q = str(query_text or "").strip()
        if not q:
            return self.panorama_subgraph()
        terms = _extract_zh_terms(q)
        if not terms:
            terms = [q]

        def _score_blob(blob: str) -> float:
            if not blob:
                return 0.0
            s = 0.0
            for t in terms:
                if t in blob:
                    s += 1.0 + 0.45 * min(len(t), 4)
            return s

        top_clusters: list[str] = []
        top_cases: list[str] = []
        top_laws: list[str] = []
        top_crimes: list[str] = []
        case_target = max(4, min(6, limit // 3 + 1))

        # 1) Prioritize exact diagnosed competing articles from the active chat session when supplied
        valid_focus = [int(a) for a in (focus_articles or []) if isinstance(a, int) and int(a) >= 102]
        for aid in valid_focus[:3]:
            for lid in self.laws_by_entry.get(aid, []):
                if lid not in top_laws:
                    top_laws.append(lid)
                    break

        # 2) Unified semantic + colloquial bridge retrieval via GraphGuidedClarifier
        bundle: dict[str, Any] = {}
        if clarifier is not None:
            try:
                bundle = clarifier.retrieve_competing_candidates(q, top_k=4)
                has_bank_kw = bool(re.search(r"(银行|信用社|金融机构|柜员|行长)", q))
                if not top_laws:
                    for cand in (bundle.get("candidates") or [])[:5]:
                        aid = int(cand["article_id"])
                        if aid == 187 and not has_bank_kw:
                            continue
                        for lid in self.laws_by_entry.get(aid, []):
                            if lid not in top_laws:
                                top_laws.append(lid)
                                break
                        if len(top_laws) >= 3:
                            break
            except Exception:
                bundle = {}

        if top_laws:
            law_set = set(top_laws[:3])
            # Prefer vector-matched bridge_cases ONLY if they actually connect to one of the core top_laws!
            for bc in bundle.get("bridge_cases") or []:
                bc_id = str(bc.get("case_id") or "")
                if bc_id in self.nodes and bc_id not in top_cases:
                    bc_laws = {
                        oe["target"] for oe in self.out_edges.get(bc_id, [])
                        if oe["relation"] == "RELATES_TO_LAW"
                    }
                    if bc_laws & law_set:
                        top_cases.append(bc_id)

            # Ensure balanced real precedent cases covering EVERY core competing law (so no competing law looks orphaned!)
            per_law_quota = max(2, case_target // max(1, len(top_laws)))
            seen_c = set(top_cases)
            for lid in top_laws[:3]:
                cand_for_law: list[tuple[int, float, float, str]] = []
                for e in self.in_edges.get(lid, []):
                    if e["relation"] != "RELATES_TO_LAW":
                        continue
                    cid = e["source"]
                    if cid in seen_c or cid not in self.nodes:
                        continue
                    cn = self.nodes[cid]
                    linked_n = sum(
                        1 for oe in self.out_edges.get(cid, [])
                        if oe["relation"] == "RELATES_TO_LAW" and oe["target"] in law_set
                    )
                    lex_sc = _score_blob(" ".join(cn.get("crime") or []) + " " + str(cn.get("description") or ""))
                    cand_for_law.append((linked_n, lex_sc, float(cn.get("pagerank") or 0), cid))
                cand_for_law.sort(reverse=True)
                added = 0
                for _, _, _, cid in cand_for_law:
                    if cid not in seen_c:
                        seen_c.add(cid)
                        top_cases.append(cid)
                        added += 1
                    if added >= per_law_quota or len(top_cases) >= case_target:
                        break
            top_cases = top_cases[:case_target]

            # ONLY keep 1-2 communities that directly own the selected precedent cases (zero unrelated communities!)
            cl_votes: Counter[str] = Counter()
            for cid in top_cases:
                cl_id = self._case_cluster_map.get(cid)
                if cl_id and cl_id in self.nodes:
                    cl_votes[cl_id] += 1
            top_clusters = [cid for cid, _ in cl_votes.most_common(2)]

        if not top_laws:
            # Lexical fallback when clarifier is unavailable
            cl_scored = []
            for nid, n in self.nodes.items():
                if n.get("type") != "Cluster":
                    continue
                blob = " ".join(n.get("top_crimes") or []) * 2 + " " + str(n.get("summary") or "")
                sc = _score_blob(blob)
                if sc > 0:
                    cl_scored.append((sc, len(self.cluster_members.get(nid) or []), nid))
            cl_scored.sort(reverse=True)
            top_clusters = [nid for _, _, nid in cl_scored[:2]]

            case_pool: set[str] = set()
            for cid in top_clusters:
                case_pool.update((self.cluster_members.get(cid) or [])[:120])
            if len(case_pool) < 120:
                for nid, n in self.nodes.items():
                    if n.get("type") == "Cases":
                        case_pool.add(nid)
                        if len(case_pool) >= 2500:
                            break
            case_scored = []
            for nid in case_pool:
                n = self.nodes.get(nid) or {}
                blob = " ".join(n.get("crime") or []) * 2 + " " + str(n.get("description") or "")
                sc = _score_blob(blob)
                if sc > 0:
                    case_scored.append((sc, float(n.get("pagerank") or 0), nid))
            case_scored.sort(reverse=True)
            top_cases = [nid for _, _, nid in case_scored[:case_target]]

            law_scores: Counter[str] = Counter()
            for m in _ENTRY_RE.findall(q):
                for lid in self.laws_by_entry.get(int(m), []):
                    law_scores[lid] += 25
            for cid_case in top_cases:
                for e in self.out_edges.get(cid_case, []):
                    if e["relation"] == "RELATES_TO_LAW":
                        law_scores[e["target"]] += 4
            for nid, n in self.nodes.items():
                if n.get("type") == "Laws":
                    sc = _score_blob(" ".join(n.get("crimes") or []) + " " + str(n.get("description") or "")[:240])
                    if sc >= 3.0:
                        law_scores[nid] += int(sc)
            top_laws = [lid for lid, _ in law_scores.most_common(3)]

        # In trace mode, Laws cards already carry the crime title cleanly; omitting redundant separate Crimes cards
        # keeps Column 3 uncluttered and directly aligned with L2 Cases and L4 JudicialRules/RuleElements.
        node_ids: set[str] = set(top_clusters) | set(top_cases) | set(top_laws)
        if not node_ids:
            return self.search_subgraph(q)

        qnode_id = "query:live"
        qnode = {
            "id": qnode_id,
            "type": "QueryCase",
            "label": "输入案情起点",
            "description": q,
            "is_center": True,
            "matched_channels": {
                "R_com": len(top_clusters),
                "R_sem": len(top_cases),
                "R_chg": len(top_laws),
                "candidate_laws": [self.nodes[lid].get("label", lid) for lid in top_laws],
            },
        }
        extra_edges: list[dict[str, Any]] = []
        for cid in top_clusters:
            extra_edges.append({"source": qnode_id, "target": cid, "relation": "QUERY_R_COM"})
        for case_id in top_cases:
            extra_edges.append({"source": qnode_id, "target": case_id, "relation": "QUERY_R_SEM"})
        for lid in top_laws[:3]:
            extra_edges.append({"source": qnode_id, "target": lid, "relation": "QUERY_R_CHG"})

        rule_nodes, rule_edges = self._build_rule_elements(top_laws[:3], max_per_law=2, max_total=6)
        sub = self._pack_subgraph(
            node_ids,
            center_id=qnode_id,
            extra_nodes=[qnode, *rule_nodes],
            extra_edges=[*extra_edges, *rule_edges],
            title=f"案情检索路径追踪 · 聚焦 {len(top_laws)} 条核心竞争刑法",
            subtitle=f"四层链路：{len(top_clusters)} 社区 (R_com) → {len(top_cases)} 相似判例 (R_sem) → {len(top_laws)} 竞争法条 (R_chg) → {len(rule_nodes)} 项司法解释与要件",
        )
        # Attach explicit vertical ordering rank so top_laws & aligned cases/rules render top-to-bottom without spaghetti crossings
        law_order = {lid: idx for idx, lid in enumerate(top_laws)}
        rule_parent = {re_item["target"]: re_item["source"] for re_item in rule_edges}
        for n in sub["nodes"]:
            nid = n["id"]
            if nid == qnode_id:
                n["trace_order"] = 0
            elif nid in law_order:
                n["trace_order"] = law_order[nid]
            elif nid in rule_parent and rule_parent[nid] in law_order:
                n["trace_order"] = law_order[rule_parent[nid]] * 10 + (0 if n.get("type") == "JudicialRule" else 1)
            elif n.get("type") == "Cases":
                linked_ranks = [
                    law_order[oe["target"]] for oe in self.out_edges.get(nid, [])
                    if oe["relation"] == "RELATES_TO_LAW" and oe["target"] in law_order
                ]
                n["trace_order"] = min(linked_ranks) if linked_ranks else 99
            elif n.get("type") == "Cluster":
                n["trace_order"] = top_clusters.index(nid) if nid in top_clusters else 99

        sub["mode"] = "trace"
        # Light up ALL core 4-layer nodes & edges in the focused trace subgraph (no dimmed-out core laws or invisible L2->L3->L4 edges!)
        sub["path_node_ids"] = [n["id"] for n in sub["nodes"]]
        sub["path_edge_keys"] = [
            f"{e['source']}->{e['target']}:{e['relation']}"
            for e in sub["edges"]
            if e["relation"] in (
                "QUERY_R_COM",
                "QUERY_R_SEM",
                "QUERY_R_CHG",
                "BELONGS_TO",
                "RELATES_TO_LAW",
                "HAS_JUDICIAL_RULE",
                "HAS_ELEMENT",
            )
        ]
        return sub

    def node_subgraph(self, node_id: str, max_neighbors: int = 20) -> dict[str, Any]:
        if not self.ensure_loaded():
            return {"nodes": [], "edges": [], "title": "图谱未加载"}

        # Clicking a virtual RuleElement / JudicialRule node re-centers on its parent Law cleanly
        if (node_id.startswith("rule:") or node_id.startswith("jrule:")) and node_id not in self.nodes:
            parts = node_id.split(":")
            if len(parts) >= 2 and parts[1] in self.nodes:
                node_id = parts[1]

        if node_id not in self.nodes:
            return {"nodes": [], "edges": [], "title": "节点不存在"}

        center = self.nodes[node_id]
        ctype = center.get("type")
        density = max(6, min(28, int(max_neighbors // 2) if max_neighbors > 28 else int(max_neighbors)))

        if ctype == "Cluster":
            return self.cluster_subgraph(node_id, max_cases=density)

        node_ids: set[str] = {node_id}
        rule_nodes: list[dict[str, Any]] = []
        rule_edges: list[dict[str, Any]] = []

        if ctype == "Laws":
            # Stratified cross-community + multi-law sampling so high-degree hubs like 第264条 reveal true topology!
            in_cases = [e["source"] for e in self.in_edges.get(node_id, []) if e["relation"] == "RELATES_TO_LAW" and e["source"] in self.nodes]
            case_target = max(6, min(20, density))

            # Separate multi-law/cross-community bridge cases vs primary-community canonical cases
            cl_freq = Counter(self._case_cluster_map.get(c) for c in in_cases if self._case_cluster_map.get(c))
            primary_cl = cl_freq.most_common(1)[0][0] if cl_freq else None

            bridge_by_cl: dict[str, list[tuple[int, float, str]]] = defaultdict(list)
            primary_cases: list[tuple[int, float, str]] = []
            for c in in_cases:
                other_laws = [e["target"] for e in self.out_edges.get(c, []) if e["relation"] == "RELATES_TO_LAW" and e["target"] != node_id]
                pr = float(self.nodes[c].get("pagerank") or 0)
                cl = self._case_cluster_map.get(c) or ""
                if other_laws or (primary_cl and cl and cl != primary_cl):
                    bridge_by_cl[cl].append((len(other_laws), pr, c))
                else:
                    primary_cases.append((len(self.out_edges.get(c, [])), pr, c))

            for arr in bridge_by_cl.values():
                arr.sort(reverse=True)
            primary_cases.sort(reverse=True)

            chosen_cases: list[str] = []
            chosen_set: set[str] = set()

            # 1) Round-robin across diverse communities (prioritizing multi-law cases that bridge to co-occurring statutes)
            bridge_quota = max(4, int(case_target * 0.62))
            ordered_cls = [cl for cl, _ in cl_freq.most_common() if cl in bridge_by_cl]
            rr = 0
            while len(chosen_cases) < bridge_quota and ordered_cls:
                progressed = False
                for cl in ordered_cls:
                    if len(chosen_cases) >= bridge_quota:
                        break
                    arr = bridge_by_cl[cl]
                    if rr < len(arr):
                        cid_case = arr[rr][2]
                        if cid_case not in chosen_set:
                            chosen_cases.append(cid_case)
                            chosen_set.add(cid_case)
                            progressed = True
                if not progressed:
                    break
                rr += 1

            # 2) Fill remaining quota with top primary-community cases + their SIMILAR_TO neighbors
            for _, _, c in primary_cases:
                if len(chosen_cases) >= case_target:
                    break
                if c not in chosen_set:
                    chosen_cases.append(c)
                    chosen_set.add(c)
                    for e in self.out_edges.get(c, []):
                        if e["relation"] == "SIMILAR_TO" and e["target"] in in_cases and e["target"] not in chosen_set and len(chosen_cases) < case_target:
                            chosen_cases.append(e["target"])
                            chosen_set.add(e["target"])

            node_ids.update(chosen_cases)

            # Attach distinct communities (up to 5) & top co-occurring Laws (up to 4) + Crimes
            picked_clusters: list[str] = []
            co_law_freq: Counter[str] = Counter()
            for c in chosen_cases:
                cl = self._case_cluster_map.get(c)
                if cl and cl in self.nodes and cl not in picked_clusters and len(picked_clusters) < 5:
                    picked_clusters.append(cl)
                for e in self.out_edges.get(c, []):
                    if e["relation"] == "RELATES_TO_LAW" and e["target"] != node_id:
                        co_law_freq[e["target"]] += 1
            node_ids.update(picked_clusters)

            co_laws = [lid for lid, _ in co_law_freq.most_common(min(5, max(3, density // 4)))]
            node_ids.update(co_laws)

            # Attach Crimes for center law + co-occurring laws
            for e in self.out_edges.get(node_id, []):
                if e["relation"] == "RELATED_CRIME":
                    node_ids.add(e["target"])
            for lid in co_laws[:3]:
                for e in self.out_edges.get(lid, [])[:1]:
                    if e["relation"] == "RELATED_CRIME":
                        node_ids.add(e["target"])

            # Attach TRUE Rule Layer constituent elements (judge_dep) for the centered Law!
            max_rules = min(8, max(5, density // 2))
            rule_nodes, rule_edges = self._build_rule_elements([node_id], max_per_law=max_rules, max_total=max_rules)

            total_c = len(in_cases)
            total_cl = len(cl_freq)
            return self._pack_subgraph(
                node_ids,
                center_id=node_id,
                extra_nodes=rule_nodes,
                extra_edges=rule_edges,
                title=f"{center.get('label', node_id)} · 三层关联子图",
                subtitle=f"全库 {total_c} 案 / 跨 {total_cl} 社区 · 展示 {len(picked_clusters)} 社区、{len(chosen_cases)} 多样案例、{len(co_laws)} 共现法条与 {len(rule_nodes)} 项 Rule 构成要件",
            )

        # Crimes or Cases center node: balanced diverse sampling honoring density slider
        out_e = self.out_edges.get(node_id, [])
        in_e = self.in_edges.get(node_id, [])
        by_rel: dict[str, list[str]] = defaultdict(list)
        for e in out_e:
            by_rel[e["relation"]].append(e["target"])
        for e in in_e:
            by_rel[f"IN_{e['relation']}"].append(e["source"])

        budget = max(12, min(42, density * 2))
        cap_main = max(8, min(18, density))
        for rel, nlist in by_rel.items():
            # Sort by PageRank/degree rather than raw insertion order
            ranked = sorted(
                nlist,
                key=lambda x: float((self.nodes.get(x) or {}).get("pagerank") or 0) + self._law_case_counts.get(x, 0) * 0.001,
                reverse=True,
            )
            cap = cap_main if ("Cases" in str(rel) or "RELATES_TO_LAW" in rel or "SIMILAR_TO" in rel) else 6
            for nid in ranked[:cap]:
                if len(node_ids) < budget:
                    node_ids.add(nid)

        # Bridge 2nd hop so all 3 layers (Ontology / Fact / Rule) appear
        snapshot = list(node_ids)
        law_ids_found: list[str] = []
        for nid in snapshot:
            nt = (self.nodes.get(nid) or {}).get("type")
            if nt == "Cases":
                for e in self.out_edges.get(nid, []):
                    if e["relation"] == "BELONGS_TO":
                        node_ids.add(e["target"])
                    elif e["relation"] == "RELATES_TO_LAW" and len(node_ids) < budget + 8:
                        node_ids.add(e["target"])
                        if e["target"] not in law_ids_found:
                            law_ids_found.append(e["target"])
            elif nt == "Laws":
                if nid not in law_ids_found:
                    law_ids_found.append(nid)
                for e in self.out_edges.get(nid, []):
                    if e["relation"] == "RELATED_CRIME" and len(node_ids) < budget + 10:
                        node_ids.add(e["target"])
                # For Crimes center, pull representative cases for its Laws
                if ctype == "Crimes":
                    law_cases = [e["source"] for e in self.in_edges.get(nid, []) if e["relation"] == "RELATES_TO_LAW"]
                    for lc in law_cases[: max(4, density // 2)]:
                        if len(node_ids) < budget + 10:
                            node_ids.add(lc)
                            cl = self._case_cluster_map.get(lc)
                            if cl:
                                node_ids.add(cl)

        if law_ids_found:
            rule_nodes, rule_edges = self._build_rule_elements(law_ids_found[:2], max_per_law=3, max_total=6)

        return self._pack_subgraph(
            node_ids,
            center_id=node_id,
            extra_nodes=rule_nodes,
            extra_edges=rule_edges,
            title=f"{center.get('label', node_id)} · 三层关联子图",
            subtitle=f"展示「{center.get('label', node_id)}」跨 Ontology / Fact / Rule 三层相邻节点与有向关系边",
        )

    def search_subgraph(self, query: str, limit: int = 16) -> dict[str, Any]:
        if not self.ensure_loaded():
            return {"nodes": [], "edges": [], "title": "图谱未就绪"}
        q = str(query or "").strip()
        if not q:
            return self.panorama_subgraph()

        # 1. Exact article number match (e.g. "266" or "第266条")
        m_art = _ENTRY_RE.fullmatch(q.replace("刑法", "").strip())
        if m_art:
            entry = int(m_art.group(1))
            lids = self.laws_by_entry.get(entry) or []
            if lids:
                return self.node_subgraph(lids[0], max_neighbors=limit)

        # 2. Crime exact / substring match
        crime_hits = [nid for nid, n in self.nodes.items() if n.get("type") == "Crimes" and q in str(n.get("label", ""))]
        if crime_hits:
            crime_hits.sort(key=lambda nid: len(str(self.nodes[nid].get("label", ""))))
            return self.node_subgraph(crime_hits[0], max_neighbors=limit)

        # 3. Cluster summary / top_crimes match
        for nid, n in self.nodes.items():
            if n.get("type") == "Cluster":
                blob = str(n.get("summary", "")) + " " + " ".join(n.get("top_crimes") or [])
                if q in blob:
                    return self.cluster_subgraph(nid, max_cases=limit)

        # 4. Law description match
        for nid, n in self.nodes.items():
            if n.get("type") == "Laws" and q in str(n.get("description", "")):
                return self.node_subgraph(nid, max_neighbors=limit)

        # 5. Case description match
        for nid, n in self.nodes.items():
            if n.get("type") == "Cases" and q in str(n.get("description", "")):
                return self.node_subgraph(nid, max_neighbors=limit)

        return {"nodes": [], "edges": [], "title": f"未检索到包含「{q}」的节点"}

    def repro_case_subgraph(self, case_id: str) -> dict[str, Any]:
        if not self.ensure_loaded():
            return {"nodes": [], "edges": [], "title": "未加载"}
        rec = self.repro_cases_by_id.get(str(case_id))
        if not rec:
            return {"nodes": [], "edges": [], "title": f"未找到复现案例 #{case_id}"}

        qnode_id = f"repro_case_{rec['case_id']}"
        qnode = {
            "id": qnode_id,
            "type": "QueryCase",
            "label": f"测试案 #{rec['case_id']}（{rec['defendant']}）",
            "description": rec["fact_preview"],
            "true_charges": rec["true_charges"],
            "true_laws": rec["true_laws"],
            "is_center": True,
        }

        node_ids: set[str] = set()
        extra_edges: list[dict[str, Any]] = []
        law_status_override: dict[str, dict[str, Any]] = {}

        verified_set = set(rec["verified_law_entries"])
        gold_set = set(rec["true_laws"])
        all_entries = sorted(set(rec["retrieved_law_entries"]) | gold_set)

        for entry in all_entries[:10]:
            lids = self.laws_by_entry.get(entry) or []
            if not lids:
                continue
            lid = lids[0]
            node_ids.add(lid)
            in_ret = entry in rec["retrieved_law_entries"]
            in_ver = entry in verified_set
            if in_ret and in_ver:
                rel = "AUDITOR_VERIFIED"
                st = "verified"
            elif in_ret and not in_ver:
                rel = "AUDITOR_PRUNED"
                st = "pruned"
            else:
                rel = "GOLD_MISSED"
                st = "missed"
            law_status_override[lid] = {"auditor_status": st, "is_gold_law": entry in gold_set}
            extra_edges.append({"source": qnode_id, "target": lid, "relation": rel})

            # Attach connected crimes & 2 sample historical cases for context
            for e in self.out_edges.get(lid, []):
                if e["relation"] == "RELATED_CRIME":
                    node_ids.add(e["target"])
            added_c = 0
            for e in self.in_edges.get(lid, []):
                if e["relation"] == "RELATES_TO_LAW" and added_c < 2:
                    cid = e["source"]
                    node_ids.add(cid)
                    added_c += 1
                    for ce in self.out_edges.get(cid, []):
                        if ce["relation"] == "BELONGS_TO":
                            node_ids.add(ce["target"])

        sub = self._pack_subgraph(
            node_ids,
            center_id=qnode_id,
            extra_nodes=[qnode],
            extra_edges=extra_edges,
            title=f"复现回放 · 案 #{rec['case_id']}（{rec['tag_label']}）",
            subtitle=f"真实罪名：{'、'.join(rec['true_charges'])} | 绿实线=Auditor 放行，红虚线=Auditor 裁剪",
            repro_detail=rec,
        )
        for n in sub["nodes"]:
            if n["id"] in law_status_override:
                n.update(law_status_override[n["id"]])
        return sub


class UnifiedLegalGraphExplorer:
    """Visual subgraph explorer over the platform's own single LegalKnowledgeGraph."""

    CURATED_HUBS = [
        {"id": "statute:民法典:686", "label": "《民法典》第686条", "note": "保证方式推定反转（旧《担保法》第19条 + 时间效力规定）"},
        {"id": "statute:公司法:47", "label": "《公司法》第47条", "note": "2024 限期5年实缴制（替代旧第28条 + 时间效力）"},
        {"id": "statute:民法典:1087", "label": "《民法典》第1087条", "note": "离婚财产照顾无过错方（旧《婚姻法》39条 + 司法解释 + 类案）"},
        {"id": "statute:公司法:88", "label": "《公司法》第88条", "note": "未届期股权转让责任（替代旧第71条 + 过渡规则）"},
        {"id": "statute:民法典:577", "label": "《民法典》第577条", "note": "违约责任（高连接度母法 + 多件最高法案例）"},
        {"id": "statute:民法典:153", "label": "《民法典》第153条", "note": "合同无效（208条旧法映射核心枢纽 + 31件最高法类案）"},
        {"id": "statute:劳动合同法:38", "label": "《劳动合同法》第38条", "note": "被迫解除劳动合同与经济补偿"},
    ]

    def __init__(self, graph: LegalKnowledgeGraph | None) -> None:
        self.graph = graph

    def overview(self) -> dict[str, Any]:
        g = self.graph
        if g is None:
            return {"available": False, "error": "LegalKnowledgeGraph 尚未加载"}
        st = g.diagnostics()
        active = st.get("active_edge_breakdown") or {}
        edge_counts = {
            "SUPERSEDES": int(active.get("supersedes_edges", 0)),
            "INTERPRETS": int(active.get("interprets_edges", 0)),
            "REFERENCES": int(active.get("citation_edges", 0)),
            "CASE_APPLIES_STATUTE": int(active.get("case_to_article_edges", 0)),
            "LEGACY_MAP": int(active.get("legacy_to_civil_code_edges", 0)),
        }
        return {
            "available": True,
            "graph_id": "unified",
            "title": "本平台 · LegalKnowledgeGraph（统一异构单图谱）",
            "subtitle": "2 类实体（法条槽位 + 最高法案例）× 6 大高价值有向边，已裁剪 69,266 条闲置本体边（-50.5%）",
            "stats": {
                "total_nodes": int(st.get("statute_slots", 0)) + int(st.get("case_nodes", 0)),
                "total_edges": int(sum(edge_counts.values())),
                "node_counts": {
                    "Statute": int(st.get("statute_slots", 0)),
                    "Case": int(st.get("case_nodes", 0)),
                },
                "edge_counts": edge_counts,
                "pruned_ontology_edges": int(st.get("pruned_ghost_ontology_edges", 0)),
            },
            "layers": [
                {"id": "case", "name": "最高法案例层", "node_type": "Case", "count": int(st.get("case_nodes", 0)), "color": "#0f766e", "desc": "723 件指导性案例 & 公报案例（裁判要点 + 法院立场）"},
                {"id": "ji", "name": "司法解释 & 过渡规则", "node_type": "JudicialInterp", "count": int(active.get("interprets_edges", 0)), "color": "#7c3aed", "desc": "司法解释回挂母法（INTERPRETS）与时间效力过渡条款"},
                {"id": "statute", "name": "现行法条核心层", "node_type": "Statute", "count": int(st.get("statute_slots", 0)), "color": "#1d4ed8", "desc": "502 部法规、29,854 条精简 8 字段规范法条槽位"},
                {"id": "legacy", "name": "被替代旧法 / 反向罚则", "node_type": "LegacyStatute", "count": int(active.get("supersedes_edges", 0)), "color": "#d97706", "desc": "旧《担保法/合同法/婚姻法/公司法》替代边与反向责任规范"},
            ],
            "schema_links": [
                {"from": "Case", "to": "Statute", "relation": "CASE_APPLIES_STATUTE", "label": "案例适用核心法条", "count": int(active.get("case_to_article_edges", 0)), "color": "#14b8a6"},
                {"from": "JudicialInterp", "to": "Statute", "relation": "INTERPRETS", "label": "司法解释回挂母法", "count": int(active.get("interprets_edges", 0)), "color": "#8b5cf6"},
                {"from": "Statute", "to": "LegacyStatute", "relation": "SUPERSEDES", "label": "新法替代旧法 / 过渡衔接", "count": int(active.get("supersedes_edges", 0)), "color": "#f59e0b"},
                {"from": "Statute", "to": "Statute", "relation": "REFERENCES", "label": "显式法条引用", "count": int(active.get("citation_edges", 0)), "color": "#3b82f6"},
                {"from": "Statute", "to": "Statute", "relation": "REVERSE_LIABILITY", "label": "行为规范→反向罚则", "count": len(g.inbound_by_key), "color": "#ef4444"},
            ],
            "hubs": self.CURATED_HUBS,
        }

    def _statute_node(self, law_key: str, art_num: int, *, ntype: str = "Statute", is_center: bool = False) -> dict[str, Any]:
        g = self.graph
        doc = g.lookup(law_key, art_num) if g else None
        rnode = (g.rule_nodes.get((normalize_law_key(law_key), art_num)) or {}) if g else {}
        return {
            "id": f"statute:{normalize_law_key(law_key)}:{art_num}",
            "type": ntype,
            "label": f"《{normalize_law_key(law_key)}》第{art_num}条",
            "law_key": normalize_law_key(law_key),
            "article_number": art_num,
            "description": str((doc or {}).get("text") or "（旧法/映射节点，用于跨期对照）")[:600],
            "effective_date": str((doc or {}).get("effective_date") or rnode.get("effective_date") or rnode.get("valid_from") or ""),
            "norm_type": str(rnode.get("norm_type") or ""),
            "domain": str(rnode.get("domain") or ""),
            "temporal_status": str((doc or {}).get("temporal_status") or rnode.get("temporal_status") or ""),
            "is_center": is_center,
        }

    def subgraph(self, target: str) -> dict[str, Any]:
        g = self.graph
        if g is None:
            return {"nodes": [], "edges": [], "title": "图谱未加载"}

        raw = str(target or "").strip() or "statute:民法典:686"
        if raw.startswith("case:"):
            cid = raw[5:]
            return self._case_subgraph(cid)

        law_key, art_num = "", None
        if raw.startswith("statute:"):
            parts = raw.split(":")
            if len(parts) >= 3:
                law_key = normalize_law_key(parts[1])
                art_num = parse_article_number(parts[2])
        else:
            m_art = re.search(r"第?([零〇一二两三四五六七八九十百千0-9]+)条?", raw)
            if m_art:
                art_num = parse_article_number(m_art.group(1))
                law_part = raw[: m_art.start()].strip("《》 ")
                if law_part:
                    law_key = normalize_law_key(law_part)

        # Fallback search across statutes & cases
        if not (law_key and art_num):
            for (lk, an), doc in g.by_key.items():
                title = str(doc.get("title") or "")
                if raw in title or raw in lk:
                    law_key, art_num = lk, an
                    break
        if not (law_key and art_num):
            for c in g.cases:
                if raw in str(c.get("title") or "") or any(raw in str(t) for t in (c.get("tags") or [])):
                    return self._case_subgraph(c["case_id"])
            return {"nodes": [], "edges": [], "title": f"未找到与「{raw}」匹配的法条或案例"}

        key = (law_key, int(art_num))
        center_node = self._statute_node(law_key, int(art_num), is_center=True)
        center_id = center_node["id"]
        nodes_map: dict[str, dict[str, Any]] = {center_id: center_node}
        edges: list[dict[str, Any]] = []

        # 1. SUPERSEDES (modern -> legacy + transitional rule)
        for rec in (g.supersedes_by_modern.get(key) or [])[:4]:
            leg_law = normalize_law_key(rec.get("legacy_law") or "")
            leg_art = parse_article_number(rec.get("legacy_article"))
            if leg_law and leg_art:
                lnode = self._statute_node(leg_law, leg_art, ntype="LegacyStatute")
                lnode["change_summary"] = rec.get("change_summary", "")
                nodes_map[lnode["id"]] = lnode
                edges.append({"source": center_id, "target": lnode["id"], "relation": "SUPERSEDES", "note": rec.get("change_summary", "")})
            t_law = normalize_law_key(rec.get("transitional_law") or "")
            t_art = parse_article_number(rec.get("transitional_article"))
            if t_law and t_art:
                tnode = self._statute_node(t_law, t_art, ntype="JudicialInterp")
                nodes_map[tnode["id"]] = tnode
                edges.append({"source": tnode["id"], "target": center_id, "relation": "INTERPRETS", "note": "时间效力过渡规定"})

        # Also check reverse legacy -> modern
        for rec in (g.supersedes_by_legacy.get(key) or [])[:3]:
            mod_law = normalize_law_key(rec.get("modern_law") or "")
            mod_art = parse_article_number(rec.get("modern_article"))
            if mod_law and mod_art:
                mnode = self._statute_node(mod_law, mod_art, ntype="Statute")
                nodes_map[mnode["id"]] = mnode
                edges.append({"source": mnode["id"], "target": center_id, "relation": "SUPERSEDES", "note": rec.get("change_summary", "")})

        # 2. INTERPRETS (both outgoing if center is JI, and incoming JIs interpreting center)
        for tgt in (g.interprets_map.get(key) or [])[:4]:
            p_law = normalize_law_key(tgt.get("parent_law") or "")
            p_art = parse_article_number(tgt.get("parent_article"))
            if p_law and p_art:
                pnode = self._statute_node(p_law, p_art, ntype="Statute")
                nodes_map[pnode["id"]] = pnode
                edges.append({"source": center_id, "target": pnode["id"], "relation": "INTERPRETS"})

        ji_added = 0
        for (ji_law, ji_art), targets in g.interprets_map.items():
            if ji_added >= 5:
                break
            if any(normalize_law_key(t.get("parent_law") or "") == law_key and parse_article_number(t.get("parent_article")) == art_num for t in targets):
                jnode = self._statute_node(ji_law, ji_art, ntype="JudicialInterp")
                nodes_map[jnode["id"]] = jnode
                edges.append({"source": jnode["id"], "target": center_id, "relation": "INTERPRETS"})
                ji_added += 1

        # 3. REFERENCES (outgoing explicit citations)
        center_doc = g.lookup(law_key, int(art_num))
        if center_doc:
            for ref in extract_references(center_doc)[:5]:
                t_law, t_art = ref["target_law"], ref["target_article"]
                rnode = self._statute_node(t_law, t_art, ntype="Statute")
                nodes_map.setdefault(rnode["id"], rnode)
                edges.append({"source": center_id, "target": rnode["id"], "relation": "REFERENCES", "note": ref.get("relation_type", "")})

        # 4. REVERSE_LIABILITY (inbound citations)
        for src_law, src_art, rel_label in (g.inbound_by_key.get(key) or [])[:5]:
            snode = self._statute_node(src_law, src_art, ntype="LegacyStatute")
            nodes_map.setdefault(snode["id"], snode)
            edges.append({"source": center_id, "target": snode["id"], "relation": "REVERSE_LIABILITY", "note": rel_label})

        # 5. CASE_APPLIES_STATUTE (Supreme Court cases applying this statute)
        for c in (g.cases_by_provision.get(key) or [])[:6]:
            cid = f"case:{c['case_id']}"
            rules = c.get("ruling_rules") or []
            nodes_map[cid] = {
                "id": cid,
                "type": "Case",
                "label": str(c.get("title") or c["case_id"])[:28],
                "full_title": str(c.get("title") or ""),
                "case_type": "指导性案例" if c.get("case_type") == "guiding" else "公报案例",
                "stance": str(c.get("stance") or ""),
                "tags": (c.get("tags") or [])[:6],
                "description": str(rules[0].get("text") if rules else "")[:500],
            }
            edges.append({"source": cid, "target": center_id, "relation": "CASE_APPLIES_STATUTE"})

        return {
            "graph_id": "unified",
            "title": f"{center_node['label']} · 多维关系子图",
            "subtitle": f"共展开 {len(nodes_map)} 个关联节点、{len(edges)} 条有向边（新旧法过渡 / 司法解释 / 显式引用 / 最高法案例）",
            "center_id": center_id,
            "nodes": list(nodes_map.values()),
            "edges": edges,
            "edge_type_counts": dict(Counter(e["relation"] for e in edges)),
        }

    def _case_subgraph(self, case_id: str) -> dict[str, Any]:
        g = self.graph
        c = g.case_by_id.get(case_id) if g else None
        if not c:
            return {"nodes": [], "edges": [], "title": f"未找到案例 {case_id}"}
        cid = f"case:{c['case_id']}"
        rules = c.get("ruling_rules") or []
        nodes_map: dict[str, dict[str, Any]] = {
            cid: {
                "id": cid,
                "type": "Case",
                "label": str(c.get("title") or c["case_id"])[:28],
                "full_title": str(c.get("title") or ""),
                "case_type": "指导性案例" if c.get("case_type") == "guiding" else "公报案例",
                "stance": str(c.get("stance") or ""),
                "tags": (c.get("tags") or [])[:6],
                "description": str(rules[0].get("text") if rules else "")[:500],
                "is_center": True,
            }
        }
        edges: list[dict[str, Any]] = []
        for prov in (c.get("core_provisions") or [])[:8]:
            lk = normalize_law_key(prov.get("law_key") or "")
            an = parse_article_number(prov.get("article_number"))
            if lk and an:
                snode = self._statute_node(lk, an, ntype="Statute")
                nodes_map[snode["id"]] = snode
                edges.append({"source": cid, "target": snode["id"], "relation": "CASE_APPLIES_STATUTE", "note": str(prov.get("mapped_from_legacy") or "")})
        return {
            "graph_id": "unified",
            "title": f"{c.get('title', case_id)} · 案法关系子图",
            "subtitle": f"关联 {len(edges)} 条核心法条（含旧法→《民法典》自动映射）",
            "center_id": cid,
            "nodes": list(nodes_map.values()),
            "edges": edges,
            "edge_type_counts": dict(Counter(e["relation"] for e in edges)),
        }

    def panorama_subgraph(self) -> dict[str, Any]:
        """Macro panorama across all curated core legal hubs, legacy laws, judicial interpretations, and Supreme Court cases."""
        g = self.graph
        if g is None:
            return {"nodes": [], "edges": [], "title": "图谱未加载"}

        nodes_map: dict[str, dict[str, Any]] = {}
        edges: list[dict[str, Any]] = []
        seen_e: set[tuple[str, str, str]] = set()

        def _add_edge(u: str, v: str, rel: str, note: str = "") -> None:
            k = (u, v, rel)
            if k not in seen_e:
                seen_e.add(k)
                edges.append({"source": u, "target": v, "relation": rel, "note": note})

        domain_of_law = {
            "民法典": ("civil", "民法典与合同担保", "#3b82f6"),
            "公司法": ("company", "公司法与股权治理", "#06b6d4"),
            "劳动合同法": ("labor", "劳动用工与保障", "#10b981"),
        }

        for hub in self.CURATED_HUBS:
            sub = self.subgraph(hub["id"])
            # Keep center hub + top 5 diverse neighbors per hub
            h_nodes = sub.get("nodes") or []
            h_edges = sub.get("edges") or []
            picked_ids: set[str] = {hub["id"]}
            rel_cap: Counter[str] = Counter()
            for e in h_edges:
                other = e["target"] if e["source"] == hub["id"] else e["source"]
                if rel_cap[e["relation"]] < 2:
                    picked_ids.add(other)
                    rel_cap[e["relation"]] += 1
            for n in h_nodes:
                if n["id"] not in picked_ids:
                    continue
                item = dict(n)
                item["is_center"] = False
                if n["id"] == hub["id"]:
                    item["is_hub"] = True
                lk = str(item.get("law_key") or "")
                dom_id, dom_label, dom_color = domain_of_law.get(lk, ("other", "司法解释与案例", "#8b5cf6"))
                item["domain"] = dom_id
                item["domain_label"] = dom_label
                item["domain_color"] = dom_color
                nodes_map.setdefault(item["id"], item)
            for e in h_edges:
                if e["source"] in picked_ids and e["target"] in picked_ids:
                    _add_edge(e["source"], e["target"], e["relation"], e.get("note", ""))

        return {
            "graph_id": "unified",
            "mode": "panorama",
            "title": "本平台 · 统一单图谱生态全景（跨法典 × 司法解释 × 最高法案例）",
            "subtitle": f"汇聚 {len(self.CURATED_HUBS)} 大高频枢纽法条及其新旧法替代、司法解释与最高法裁判案例（共 {len(nodes_map)} 节点 / {len(edges)} 边）· 双击节点深度下钻",
            "center_id": None,
            "nodes": list(nodes_map.values()),
            "edges": edges,
            "edge_type_counts": dict(Counter(e["relation"] for e in edges)),
            "domains": [
                {"id": "civil", "label": "民法典与合同担保", "color": "#3b82f6"},
                {"id": "company", "label": "公司法与股权治理", "color": "#06b6d4"},
                {"id": "labor", "label": "劳动用工与保障", "color": "#10b981"},
                {"id": "other", "label": "司法解释与案例", "color": "#8b5cf6"},
            ],
        }

    def expand_node(self, node_id: str, existing_ids: list[str], limit: int = 10) -> dict[str, Any]:
        sub = self.subgraph(node_id)
        existing = set(existing_ids or [])
        existing.add(node_id)
        new_nodes = [n for n in (sub.get("nodes") or []) if n["id"] not in existing][: max(4, min(14, limit))]
        picked_ids = {n["id"] for n in new_nodes}
        all_ids = existing | picked_ids
        new_edges = [
            e
            for e in (sub.get("edges") or [])
            if (e["source"] in picked_ids or e["target"] in picked_ids)
            and e["source"] in all_ids
            and e["target"] in all_ids
        ]
        return {"new_nodes": new_nodes, "new_edges": new_edges}

    def trace_query(self, query_text: str) -> dict[str, Any]:
        g = self.graph
        if g is None:
            return {"nodes": [], "edges": [], "title": "图谱未加载"}
        q = str(query_text or "").strip()
        terms = _extract_zh_terms(q) or [q]

        # Try matching curated hubs + statutes + cases
        best_target = ""
        best_sc = 0.0
        for (lk, an), doc in g.by_key.items():
            blob = f"{lk} 第{an}条 {doc.get('title', '')} {str(doc.get('text', ''))[:160]}"
            sc = sum(1.0 + 0.4 * min(len(t), 4) for t in terms if t in blob)
            if sc > best_sc:
                best_sc = sc
                best_target = f"statute:{lk}:{an}"
        if not best_target:
            best_target = "statute:民法典:686"

        sub = self.subgraph(best_target)
        qnode_id = "query:live"
        qnode = {"id": qnode_id, "type": "QueryCase", "label": "用户法律问题", "description": q, "is_center": True}
        sub["nodes"] = [qnode, *(sub.get("nodes") or [])]
        sub["edges"] = [
            {"source": qnode_id, "target": sub.get("center_id") or best_target, "relation": "QUERY_R_SEM"},
            *(sub.get("edges") or []),
        ]
        sub["center_id"] = qnode_id
        sub["mode"] = "trace"
        sub["title"] = f"问题检索定位 · {sub.get('title', '')}"
        sub["edge_type_counts"] = dict(Counter(e["relation"] for e in sub["edges"]))
        return sub


class GraphExplorerService:
    def __init__(self, platform_root: Path, legal_graph_getter, clarifier_getter=None) -> None:
        self.hierar = HierarGraphVizStore(_find_repro_root(platform_root), platform_root=platform_root)
        self._legal_graph_getter = legal_graph_getter
        self._clarifier_getter = clarifier_getter

    @property
    def unified(self) -> UnifiedLegalGraphExplorer:
        return UnifiedLegalGraphExplorer(self._legal_graph_getter())

    def overview(self, graph: str = "hierar") -> dict[str, Any]:
        if graph == "unified":
            return self.unified.overview()
        return self.hierar.overview()

    def subgraph(self, *, graph: str = "hierar", mode: str = "cluster", target_id: str = "", query: str = "", limit: int = 12) -> dict[str, Any]:
        if graph == "unified":
            if mode == "panorama":
                return self.unified.panorama_subgraph()
            return self.unified.subgraph(target_id or query or "statute:民法典:686")
        if mode == "panorama":
            return self.hierar.panorama_subgraph(max_laws=max(12, min(26, limit)))
        if mode == "repro_case" and target_id:
            return self.hierar.repro_case_subgraph(target_id)
        if mode == "node" and target_id:
            return self.hierar.node_subgraph(target_id, max_neighbors=limit)
        if mode == "search" and query:
            return self.hierar.search_subgraph(query, limit=limit)
        if target_id:
            return self.hierar.cluster_subgraph(target_id, max_cases=limit)
        return self.hierar.panorama_subgraph()

    def expand(self, *, graph: str = "hierar", node_id: str, existing_ids: list[str], limit: int = 10) -> dict[str, Any]:
        if graph == "unified":
            return self.unified.expand_node(node_id, existing_ids, limit=limit)
        return self.hierar.expand_node(node_id, existing_ids, limit=limit)

    def shortest_path(self, *, graph: str = "hierar", source_id: str, target_id: str) -> dict[str, Any]:
        if graph == "unified":
            # Lightweight 1-2 hop path check via subgraphs
            s1 = self.unified.subgraph(source_id)
            if any(n["id"] == target_id for n in (s1.get("nodes") or [])):
                edge = next((e for e in (s1.get("edges") or []) if {e["source"], e["target"]} == {source_id, target_id}), None)
                s1["path_node_ids"] = [source_id, target_id]
                s1["path_edge_keys"] = [f"{edge['source']}->{edge['target']}:{edge['relation']}"] if edge else []
                return {"found": True, "hop_count": 1, "path_node_ids": [source_id, target_id], "path_edge_keys": s1["path_edge_keys"], "subgraph": s1}
            return {"found": False, "error": "统一单图谱暂支持直接关联路径追踪"}
        return self.hierar.shortest_path(source_id, target_id)

    def trace_query(
        self,
        *,
        graph: str = "hierar",
        query: str,
        limit: int = 16,
        focus_articles: list[int] | None = None,
    ) -> dict[str, Any]:
        if graph == "unified":
            return self.unified.trace_query(query)
        clarifier = self._clarifier_getter() if callable(self._clarifier_getter) else None
        return self.hierar.trace_query(
            query,
            limit=limit,
            clarifier=clarifier,
            focus_articles=focus_articles,
        )
