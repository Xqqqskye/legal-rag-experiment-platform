"""Restructure the 30,177-chunk statute dataset into a LegalGraphRAG-style 3-Layer HierarGraph.

Inspired by XMUDeepLIT/LegalGraphRAG (ACL):
- Layer 1 (Rule Graph, G_rule): Law -> Book/Chapter/Section -> Article hierarchy,
  normative rule decomposition (norm_type, condition_text, consequence_text),
  explicit outbound & inbound citation edges, and chapter sibling links.
- Layer 2 (Ontology Graph, G_ont): Standardized Chinese legal feature nodes across
  5 legal dimensions (subject_role, conduct, mental_state, liability_remedy, domain)
  bridging both statutes (29,854 articles) and cases (723 guiding/gazette cases).
- Layer 3 (Fact Graph Link, G_fac): Explicit links to `case_graph.json` (723 cases,
  ruling rules, and verified legacy->Civil Code mappings).

Outputs under E:\\LLMall\\数据集+代码\\data\\indexes\\law_hierar_graph\\:
- rule_nodes.jsonl          (29,854 restructured statute nodes with full HierarGraph schema)
- ontology_graph.json       (feature nodes + inverted indexes for statutes & cases)
- hierar_edges.jsonl        (Neo4j/graph-ready typed edges across all 3 layers)
- hierar_graph_stats.json   (complete dataset audit & distribution stats)

Non-destructive: does NOT modify index.faiss vectors; optionally enriches meta.jsonl
in-place with norm_type, domain, and ontology_features while preserving vector alignment.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parents[1]
sys.path.insert(0, str(ROOT))

from server.legal_graph import extract_references, normalize_law_key, parse_article_number

# ---------------------------------------------------------------------------
# SAT-Graph Temporal Versioning & Norm-Evolution Mapping Rules
# ---------------------------------------------------------------------------

# Judicial Interpretation title -> Parent Basic Law key
_JI_PARENT_LAW_RE = re.compile(
    r"(?:关于适用|关于审理|关于办理).*?《(?:中华人民共和国)?([^《》]{2,24}?(?:法典|法))》"
)
_JI_TOPIC_PARENT_HINTS: tuple[tuple[str, str], ...] = (
    ("劳动争议", "劳动合同法"),
    ("民间借贷", "民法典"),
    ("买卖合同", "民法典"),
    ("建设工程施工合同", "民法典"),
    ("城镇房屋租赁合同", "民法典"),
    ("人身损害赔偿", "民法典"),
    ("旅游纠纷", "民法典"),
    ("食品药品纠纷", "食品安全法"),
    ("网络消费纠纷", "消费者权益保护法"),
    ("预付式消费", "消费者权益保护法"),
    ("商品房买卖合同", "民法典"),
    ("婚姻家庭编", "民法典"),
    ("合同编通则", "民法典"),
    ("侵权责任编", "民法典"),
    ("物权编", "民法典"),
    ("担保制度", "民法典"),
    ("时间效力", "民法典"),
)

# High-value topic-level INTERPRETS links when a judicial interpretation details a core parent article
# without quoting the article number verbatim in the clause text.
_JI_SEMANTIC_PARENT_ARTICLES: tuple[tuple[str, str, tuple[str, ...], int], ...] = (
    # 婚姻家庭编司法解释（一/二） -> 民法典婚姻家庭编核心母法
    ("婚姻家庭编", "民法典", ("分割", "共同财产", "房产", "房屋", "出资", "股权", "增值", "给予", "赠与"), 1087),
    ("婚姻家庭编", "民法典", ("夫妻共同财产", "婚姻关系存续期间", "收益", "投资"), 1062),
    ("婚姻家庭编", "民法典", ("抚养权", "抚养费", "直接抚养", "子女", "探望"), 1084),
    ("婚姻家庭编", "民法典", ("共同债务", "共签", "日常生活需要"), 1064),
    ("婚姻家庭编", "民法典", ("重婚", "同居", "家暴", "家庭暴力", "过错", "损害赔偿"), 1091),
    ("婚姻家庭编", "民法典", ("彩礼", "返还", "缔结婚姻"), 1042),
    ("婚姻家庭编", "民法典", ("离婚协议", "撤销", "隐藏", "转移", "变卖"), 1092),
    # 合同编通则司法解释 -> 民法典合同编核心母法
    ("合同编通则", "民法典", ("格式条款", "提示", "说明义务"), 496),
    ("合同编通则", "民法典", ("违约金", "过分高于", "适当减少", "调整"), 585),
    ("合同编通则", "民法典", ("解除", "合同目的不能实现", "根本违约"), 563),
    ("合同编通则", "民法典", ("情势变更", "重新协商"), 533),
    ("合同编通则", "民法典", ("代位权", "怠于行使"), 535),
    ("合同编通则", "民法典", ("撤销权", "明显不合理低价", "无偿"), 538),
    # 劳动争议司法解释（一/二） -> 劳动合同法核心母法
    ("劳动争议", "劳动合同法", ("未订立书面劳动合同", "二倍工资", "双倍工资"), 82),
    ("劳动争议", "劳动合同法", ("竞业限制", "经济补偿", "保密"), 23),
    ("劳动争议", "劳动合同法", ("无固定期限", "连续订立二次"), 14),
    ("劳动争议", "劳动合同法", ("社会保险", "不缴纳", "经济补偿"), 38),
    ("劳动争议", "劳动合同法", ("违法解除", "赔偿金", "继续履行"), 48),
    ("劳动争议", "劳动合同法", ("加班", "劳动报酬", "工资"), 30),
    # 担保制度司法解释 -> 民法典担保核心母法
    ("担保制度", "民法典", ("一般保证", "连带责任保证", "没有约定"), 686),
    ("担保制度", "民法典", ("从属性", "主合同无效", "担保合同无效"), 682),
    ("担保制度", "民法典", ("越权担保", "法定代表人", "决议"), 504),
    # 民间借贷司法解释 -> 民法典借款合同核心母法
    ("民间借贷", "民法典", ("利率", "利息", "LPR", "四倍", "高利"), 680),
    ("民间借贷", "民法典", ("提前还款", "实际借款期间"), 677),
)

# Curated major Chinese statutory revision SUPERSEDES edges (in addition to 208 case-graph legacy edges)
_CURATED_SUPERSEDES_EDGES: tuple[dict[str, Any], ...] = (
    {
        "modern_law": "公司法",
        "modern_article": 47,
        "legacy_law": "公司法（2018修正）",
        "legacy_article": 28,
        "effective_date": "2024-07-01",
        "change_summary": "2023新公司法改完全认缴为5年内缴足出资（旧法第28条无5年上限）",
        "transitional_law": "最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定",
        "transitional_article": 1,
    },
    {
        "modern_law": "公司法",
        "modern_article": 54,
        "legacy_law": "公司法（2018修正）",
        "legacy_article": 28,
        "effective_date": "2024-07-01",
        "change_summary": "2023新公司法确立非破产情形下的股东出资加速到期规则",
        "transitional_law": "最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定",
        "transitional_article": 4,
    },
    {
        "modern_law": "公司法",
        "modern_article": 88,
        "legacy_law": "公司法（2018修正）",
        "legacy_article": 71,
        "effective_date": "2024-07-01",
        "change_summary": "2023新公司法新增未届出资期限股权转让后原股东补充责任规则（注意2024年底全国人大法工委批复不溯及既往）",
        "transitional_law": "最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定",
        "transitional_article": 4,
    },
    {
        "modern_law": "公司法",
        "modern_article": 23,
        "legacy_law": "公司法（2018修正）",
        "legacy_article": 20,
        "effective_date": "2024-07-01",
        "change_summary": "2023新公司法新增横向法人人格否认（关联公司连带责任）",
        "transitional_law": "最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定",
        "transitional_article": 1,
    },
    {
        "modern_law": "民法典",
        "modern_article": 1087,
        "legacy_law": "婚姻法",
        "legacy_article": 39,
        "effective_date": "2021-01-01",
        "change_summary": "民法典离婚财产分割新增照顾无过错方权益原则（旧婚姻法39条仅列子女和女方）",
        "transitional_law": "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定",
        "transitional_article": 1,
    },
    {
        "modern_law": "民法典",
        "modern_article": 686,
        "legacy_law": "担保法",
        "legacy_article": 19,
        "effective_date": "2021-01-01",
        "change_summary": "重大反转：民法典将未约定保证方式由旧担保法第19条的连带责任保证改为一般保证",
        "transitional_law": "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定",
        "transitional_article": 2,
    },
    {
        "modern_law": "民法典",
        "modern_article": 580,
        "legacy_law": "合同法",
        "legacy_article": 110,
        "effective_date": "2021-01-01",
        "change_summary": "民法典新增合同僵局下的违约方申请终止合同权利",
        "transitional_law": "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定",
        "transitional_article": 1,
    },
    {
        "modern_law": "民法典",
        "modern_article": 1077,
        "legacy_law": "婚姻法",
        "legacy_article": 31,
        "effective_date": "2021-01-01",
        "change_summary": "民法典新增协议离婚三十日冷静期制度",
        "transitional_law": "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定",
        "transitional_article": 1,
    },
)

_TRANSITIONAL_RULES_BY_LAW: dict[str, dict[str, Any]] = {
    "民法典": {
        "effective_date": "2021-01-01",
        "transitional_law": "最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定",
        "default_articles": [1, 2, 3],
        "legacy_laws": ["合同法", "物权法", "侵权责任法", "婚姻法", "继承法", "担保法", "民法总则", "民法通则", "收养法"],
    },
    "公司法": {
        "effective_date": "2024-07-01",
        "transitional_law": "最高人民法院关于适用《中华人民共和国公司法》时间效力的若干规定",
        "default_articles": [1, 4],
        "legacy_laws": ["公司法（2018修正）"],
    },
}


def infer_ji_parent_law(law_name: str, hierarchy_rank: int) -> str:
    """Infer the parent statute key for a judicial interpretation (hierarchy_rank >= 4)."""
    name = str(law_name or "")
    if hierarchy_rank < 4 and "解释" not in name and "若干规定" not in name:
        return ""
    m = _JI_PARENT_LAW_RE.search(name)
    if m:
        return normalize_law_key(m.group(1))
    for kw, parent_lk in _JI_TOPIC_PARENT_HINTS:
        if kw in name:
            return parent_lk
    return ""


def infer_interprets_targets(
    law_name: str,
    body: str,
    hierarchy_rank: int,
    outbound_refs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build INTERPRETS links from a judicial interpretation clause to its parent statute article(s).

    Captures:
    1. Bracketed explicit citations (`《民法典》第X条`)
    2. Unbracketed statutory citations common in SPC judicial interpretations
       (e.g. `民法典第一千零五十一条`, `民事诉讼法第十九条`, chained `、第四百六十六条`)
    3. Topic-level parent article alignment for major judicial interpretations
    """
    parent_law = infer_ji_parent_law(law_name, hierarchy_rank)
    if not parent_law:
        return []
    targets: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()

    def _add(plk: str, pan: int | None, src: str) -> None:
        if not plk or not pan or pan <= 0:
            return
        if (plk, pan) not in seen:
            seen.add((plk, pan))
            targets.append({"parent_law": plk, "parent_article": pan, "source": src})

    # 1. Explicit bracketed citations
    for ref in outbound_refs:
        tlk = normalize_law_key(ref.get("target_law") or "")
        tan = parse_article_number(ref.get("target_article"))
        if tlk and tan and (tlk == parent_law or tlk.endswith(parent_law) or parent_law.endswith(tlk)):
            _add(parent_law, tan, "explicit_citation")

    # 2. Unbracketed SPC style citations: "民法典第一百四十二条第一款、第四百六十六条"
    unbracketed_re = re.compile(
        rf"{re.escape(parent_law)}第([零〇一二两三四五六七八九十百千0-9]+)条"
        r"((?:第[一二三四五六七八九十]+款)?(?:第[一二三四五六七八九十]+项)?(?:(?:、|或者|和|及)第[零〇一二两三四五六七八九十百千0-9]+条(?:第[一二三四五六七八九十]+款)?)*)"
    )
    chained_re = re.compile(r"(?:、|或者|和|及)第([零〇一二两三四五六七八九十百千0-9]+)条")
    for m in unbracketed_re.finditer(body):
        _add(parent_law, parse_article_number(m.group(1)), "explicit_citation")
        for cm in chained_re.finditer(m.group(2) or ""):
            _add(parent_law, parse_article_number(cm.group(1)), "explicit_citation")

    # 3. Topic-level parent article links for major judicial interpretations
    if not targets:
        for kw, target_law, terms, target_art in _JI_SEMANTIC_PARENT_ARTICLES:
            if kw in law_name and target_law == parent_law:
                hits = sum(1 for t in terms if t in body)
                if hits >= 2 or (hits >= 1 and len(terms) <= 3):
                    _add(target_law, target_art, "topic_alignment")
    return targets[:4]

# ---------------------------------------------------------------------------
# Standardized Chinese Legal Ontology (5 Dimensions matching LegalGraphRAG)
# ---------------------------------------------------------------------------

DOMAIN_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("劳动与社保", ("劳动", "工会", "工伤", "社会保险", "就业促进", "职业病", "工资", "试用期", "加班", "辞退", "经济补偿")),
    ("婚姻家庭继承", ("婚姻", "家庭", "离婚", "结婚", "扶养", "抚养", "赡养", "收养", "继承", "遗嘱", "遗产", "彩礼", "反家庭暴力")),
    ("合同与债", ("合同", "借款", "借贷", "买卖", "租赁", "居间", "中介", "委托", "承揽", "运输", "保管", "建设工程", "违约", "定金", "不当得利", "无因管理")),
    ("物权与担保", ("物权", "所有权", "用益物权", "土地承包", "宅基地", "建筑物区分所有权", "抵押", "质押", "留置", "担保", "保证", "不动产登记")),
    ("侵权责任", ("侵权", "人身损害", "安全保障义务", "医疗损害", "机动车交通事故", "产品责任", "高度危险", "环境污染", "饲养动物", "高空抛物")),
    ("公司与商事", ("公司", "股东", "合伙企业", "个人独资", "破产", "票据", "证券", "期货", "保险", "信托", "商业银行", "外商投资", "招投标")),
    ("知识产权", ("著作权", "专利", "商标", "反不正当竞争", "商业秘密", "植物新品种", "集成电路")),
    ("消费者与市场监管", ("消费者权益", "食品安全", "药品管理", "产品质量", "广告", "价格", "反垄断", "电子商务", "旅游", "个人信息保护", "网络安全", "数据安全")),
    ("刑事犯罪", ("刑法", "犯罪", "有期徒刑", "无期徒刑", "拘役", "管制", "死刑", "罚金", "没收财产", "故意", "过失致人", "盗窃", "诈骗", "抢劫", "受贿", "贪污")),
    ("行政与治安", ("行政处罚", "行政许可", "行政强制", "行政复议", "治安管理", "国家赔偿", "公务员", "警察", "消防", "道路交通安全", "环境保护", "税收", "土地管理", "城乡规划")),
    ("诉讼仲裁与执行", ("民事诉讼", "刑事诉讼", "行政诉讼", "仲裁", "人民调解", "公证", "律师", "诉讼费用", "执行", "举证", "管辖", "诉讼时效")),
    ("宪法与民法总则", ("宪法", "立法法", "选举法", "民法典", "民事权利能力", "民事行为能力", "监护", "代理", "民事法律行为", "人格权", "名誉权", "肖像权", "隐私权")),
]

ONTOLOGY_TAXONOMY: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "subject_role": [
        ("用人单位", ("用人单位", "雇主", "企业事业单位")),
        ("劳动者", ("劳动者", "职工", "员工", "从业人员")),
        ("消费者", ("消费者", "买受人", "购房人", "旅游者")),
        ("经营者", ("经营者", "生产者", "销售者", "电子商务平台", "旅行社", "物业服务人")),
        ("债权人", ("债权人", "出借人", "贷款人")),
        ("债务人", ("债务人", "借款人", "欠款人")),
        ("出租人与承租人", ("出租人", "承租人", "房东", "租户")),
        ("担保人", ("保证人", "抵押人", "出质人", "担保人")),
        ("监护人与未成年人", ("监护人", "未成年人", "无民事行为能力人", "限制民事行为能力人")),
        ("配偶与家庭成员", ("夫妻", "配偶", "父母", "子女", "继承人", "被继承人", "家庭成员")),
        ("公司与股东高管", ("股东", "董事", "监事", "高级管理人员", "法定代表人", "公司")),
        ("医疗机构与患者", ("医疗机构", "医务人员", "患者")),
        ("国家机关与公职人员", ("人民政府", "行政机关", "公安机关", "人民法院", "人民检察院", "国家工作人员")),
        ("行为人与受害人", ("行为人", "侵权人", "被侵权人", "受害人", "被害人", "被告人", "犯罪嫌疑人")),
    ],
    "conduct": [
        ("合同订立与效力", ("订立合同", "合同成立", "合同生效", "格式条款", "无效", "可撤销", "显失公平")),
        ("合同履行与违约", ("履行义务", "不履行合同", "违约", "迟延履行", "逾期", "拒绝履行")),
        ("合同解除与终止", ("解除合同", "解除劳动合同", "单方解除", "终止合同", "辞退", "解雇")),
        ("工资与加班报酬", ("劳动报酬", "工资", "加班", "试用期", "竞业限制", "经济补偿")),
        ("借贷与担保物权", ("借款", "利息", "利率", "抵押", "质押", "留置", "保证", "定金", "押金")),
        ("侵权与人身财产损害", ("侵害", "人身损害", "财产损害", "安全保障义务", "交通事故", "医疗损害", "环境污染", "高空抛物")),
        ("欺诈胁迫与虚假宣传", ("欺诈", "胁迫", "重大误解", "虚假宣传", "虚假广告", "隐瞒", "伪造")),
        ("婚姻离婚与遗产继承", ("结婚", "离婚", "共同财产", "抚养费", "探望权", "赡养", "遗嘱", "法定继承", "家庭暴力")),
        ("工伤与社会保障", ("工伤", "社会保险", "养老保险", "医疗保险", "失业保险", "职业病")),
        ("知识产权侵害", ("著作权", "专利权", "商标专用权", "商业秘密", "不正当竞争", "假冒")),
        ("刑事犯罪行为", ("故意伤害", "故意杀人", "盗窃", "诈骗", "抢劫", "敲诈勒索", "职务侵占", "挪用资金", "受贿", "交通肇事", "危险驾驶", "正当防卫", "紧急避险")),
        ("行政执法与监管", ("行政处罚", "行政许可", "行政强制", "查封", "扣押", "冻结", "吊销", "行政复议")),
        ("诉讼举证与时效程序", ("诉讼时效", "仲裁时效", "举证责任", "管辖", "财产保全", "强制执行", "调解", "起诉")),
    ],
    "mental_state": [
        ("故意", ("故意", "蓄意", "明知而")),
        ("过失", ("过失", "疏忽大意", "过于自信")),
        ("重大过失", ("重大过失", "严重不负责任")),
        ("恶意", ("恶意", "恶意串通")),
        ("明知或应知", ("明知", "应当知道", "知道或者应当知道")),
        ("善意", ("善意", "善意取得", "不知情")),
        ("无过错责任", ("不论有无过错", "无过错", "不能证明自己没有过错")),
    ],
    "liability_remedy": [
        ("民事损害赔偿", ("赔偿损失", "损害赔偿", "承担赔偿责任", "医疗费", "误工费", "精神损害赔偿")),
        ("违约金与定金罚则", ("违约金", "双倍返还定金", "继续履行", "采取补救措施")),
        ("劳动补偿与二倍赔偿", ("经济补偿", "二倍支付赔偿金", "二倍的工资", "赔偿金")),
        ("惩罚性赔偿", ("三倍", "十倍", "惩罚性赔偿", "增加赔偿")),
        ("效力否定与返还", ("无效", "撤销", "返还财产", "恢复原状", "折价补偿")),
        ("停止侵害与消除影响", ("停止侵害", "排除妨碍", "消除危险", "消除影响", "恢复名誉", "赔礼道歉")),
        ("行政责任", ("警告", "罚款", "没收违法所得", "责令停产停业", "吊销", "行政拘留", "处分")),
        ("刑事责任", ("有期徒刑", "无期徒刑", "拘役", "管制", "罚金", "没收财产", "剥夺政治权利", "追究刑事责任")),
        ("免责与减责", ("不承担责任", "不承担民事责任", "减轻责任", "免除责任", "不可抗力", "正当防卫")),
    ],
}

_CONDITION_RE = re.compile(
    r"((?:有下列情形之一的|违反本法规定|因[^，。；]{2,40}的|[^，。；]{2,45}(?:时|的|未按照|未经|拒不|擅自|超过|不足|符合)[^，。；]{0,35})[，,:：])"
)
_CONSEQUENCE_RE = re.compile(
    r"((?:应当|可以|有权|不得|由[^，。；]{2,25}责令|承担[^，。；]{2,25}责任|处[^，。；]{2,30}(?:罚款|拘留|有期徒刑|拘役|罚金)|支付[^，。；]{2,25}(?:补偿|赔偿金|违约金)|无效|可撤销)[^。；]{0,90})"
)


def classify_norm_type(body: str, is_procedural: bool) -> str:
    text = str(body or "")
    if re.search(
        r"(?:处[^。；]{1,25}(?:有期徒刑|无期徒刑|拘役|罚金|罚款|拘留)|承担[^。；]{1,20}责任|赔偿损失|"
        r"(?:支付|加付|给付)[^。；]{0,25}(?:赔偿金|违约金|经济补偿|二倍的工资)|"
        r"责令[^。；]{1,25}(?:改正|限期支付|停产停业|关闭)|吊销|没收违法所得|追究刑事责任)",
        text,
    ):
        return "责任/罚则规范"
    if re.search(r"(?:不得|禁止|严禁|不准)", text):
        return "禁止性规范"
    if is_procedural or re.search(r"(?:诉讼时效|仲裁时效|举证|管辖|受理|立案|审理期限|执行程序|复议期限)", text):
        return "程序/时效规范"
    if re.search(r"(?:本法所称|是指|为了[^，。]{2,30}制定本法|适用本法|调整[^，。]{2,25}关系)", text):
        return "定义/适用范围规范"
    if re.search(r"(?:应当|必须|负有[^，。]{1,15}义务)", text):
        return "义务性规范"
    if re.search(r"(?:有权|可以|享有)", text):
        return "授权/权利规范"
    return "一般条款规范"


def extract_rule_logic(body: str) -> tuple[str, str]:
    clean = re.sub(r"\s+", " ", str(body or "")).strip()
    m_cond = _CONDITION_RE.search(clean)
    m_cons = _CONSEQUENCE_RE.search(clean)
    cond = m_cond.group(1).strip(" ，,:：")[:120] if m_cond else ""
    cons = m_cons.group(1).strip(" ，,:：")[:140] if m_cons else ""
    return cond, cons


def extract_domain(law_name: str, path: list[str], body: str) -> str:
    header = f"{law_name} {' '.join(path)}"
    for domain, kws in DOMAIN_RULES:
        if any(kw in header for kw in kws):
            return domain
    snippet = body[:240]
    for domain, kws in DOMAIN_RULES:
        if any(kw in snippet for kw in kws):
            return domain
    return "综合法规"


def extract_ontology_features(law_name: str, path: list[str], body: str) -> dict[str, list[str]]:
    text = f"{law_name} {' '.join(path)} {body[:600]}"
    features: dict[str, list[str]] = {}
    for dim, entries in ONTOLOGY_TAXONOMY.items():
        matched: list[str] = []
        for label, kws in entries:
            if any(kw in text for kw in kws):
                matched.append(label)
        features[dim] = matched[:5]
    return features


def build_hierar_graph(
    *,
    law_meta_path: Path,
    case_graph_path: Path,
    out_dir: Path,
    enrich_meta_inplace: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_chunks = [json.loads(l) for l in law_meta_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Group chunks by unique (normalized_law_key, article_number) -> canonical Rule Node
    grouped_chunks: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    chunk_to_ka: dict[str, tuple[str, int]] = {}
    for ch in raw_chunks:
        lk = normalize_law_key(ch.get("normalized_law_key") or ch.get("law_name") or ch.get("title") or "")
        an = parse_article_number(ch.get("article_number") or ch.get("article_display") or ch.get("title"))
        if not lk or not an:
            continue
        grouped_chunks[(lk, an)].append(ch)
        if ch.get("chunk_id"):
            chunk_to_ka[str(ch["chunk_id"])] = (lk, an)

    # First pass: build Rule Nodes + Hierarchy Tree + Ontology Features
    rule_nodes: dict[tuple[str, int], dict[str, Any]] = {}
    law_hierarchy_chapters: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    chapter_articles: dict[tuple[str, tuple[str, ...]], list[int]] = defaultdict(list)
    articles_by_feature: dict[str, list[str]] = defaultdict(list)
    domain_counter: Counter[str] = Counter()
    norm_type_counter: Counter[str] = Counter()
    feature_counter: Counter[str] = Counter()

    for (lk, an), chunks in sorted(grouped_chunks.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        primary = max(chunks, key=lambda c: len(str(c.get("body_text") or c.get("text") or "")))
        law_name = str(primary.get("law_name") or primary.get("title") or lk)
        path = [str(x).strip() for x in (primary.get("path") or []) if str(x).strip()]
        body = str(primary.get("body_text") or primary.get("text") or "").strip()
        is_proc = bool(primary.get("is_procedural", False))

        article_id = f"art:{lk}:{an}"
        domain = extract_domain(law_name, path, body)
        norm_type = classify_norm_type(body, is_proc)
        cond_text, cons_text = extract_rule_logic(body)
        ont = extract_ontology_features(law_name, path, body)
        refs = extract_references(primary)

        domain_counter[domain] += 1
        norm_type_counter[norm_type] += 1

        path_tuple = tuple(path)
        if path_tuple:
            law_hierarchy_chapters[lk].add(path_tuple)
        chapter_articles[(lk, path_tuple)].append(an)

        feature_keys: list[str] = [f"domain:{domain}"]
        feature_counter[f"domain:{domain}"] += 1
        articles_by_feature[f"domain:{domain}"].append(article_id)
        for dim, vals in ont.items():
            for v in vals:
                fk = f"{dim}:{v}"
                feature_keys.append(fk)
                feature_counter[fk] += 1
                articles_by_feature[fk].append(article_id)

        eff_date = str(primary.get("effective_date") or "")
        exp_date = str(primary.get("expiry_date") or "")
        hier_rank = int(primary.get("hierarchy_rank") or 4)
        status_str = str(primary.get("status") or "effective")
        temporal_status = "superseded" if status_str in {"superseded", "repealed", "amended_out"} or exp_date else "active"
        parent_law_key = infer_ji_parent_law(law_name, hier_rank)
        interprets_targets = infer_interprets_targets(law_name, body, hier_rank, refs)

        rule_nodes[(lk, an)] = {
            "article_id": article_id,
            # SAT-Graph Temporal Slot + Version Identity
            "norm_slot_id": f"slot:{lk}:{an}",
            "version_id": f"ver:{lk}:{an}:{eff_date or 'current'}",
            "valid_from": eff_date,
            "valid_to": exp_date,
            "temporal_status": temporal_status,
            "parent_law_key": parent_law_key,
            "interprets_articles": interprets_targets,
            "law_key": lk,
            "law_name": law_name,
            "law_id": str(primary.get("law_id") or ""),
            "law_group": str(primary.get("law_group") or ""),
            "hierarchy_rank": hier_rank,
            "article_number": an,
            "article_display": str(primary.get("article_display") or f"第{an}条"),
            "hierarchy_path": path,
            "status": status_str,
            "effective_date": eff_date,
            "expiry_date": exp_date,
            "is_procedural": is_proc,
            # LegalGraphRAG Rule-Layer fields
            "domain": domain,
            "norm_type": norm_type,
            "condition_text": cond_text,
            "consequence_text": cons_text,
            "body_text": body,
            # LegalGraphRAG Ontology-Layer feature bindings
            "ontology_features": ont,
            "feature_keys": feature_keys,
            # Graph links (inbound & siblings filled in second pass)
            "outbound_refs": [
                {
                    "target_law": r["target_law"],
                    "target_article": r["target_article"],
                    "relation_type": r["relation_type"],
                    "raw_ref": r["raw_ref"],
                }
                for r in refs
            ],
            "inbound_refs": [],
            "prev_article": None,
            "next_article": None,
            "linked_case_ids": [],
            "bound_chunk_ids": [str(c.get("chunk_id") or "") for c in chunks if c.get("chunk_id")],
        }

    # Second pass: compute chapter prev/next siblings + inbound citation back-links
    for (lk, path_tuple), arts in chapter_articles.items():
        arts.sort()
        for idx, an in enumerate(arts):
            node = rule_nodes[(lk, an)]
            if idx > 0:
                node["prev_article"] = arts[idx - 1]
            if idx + 1 < len(arts):
                node["next_article"] = arts[idx + 1]

    # Soft lookup index for resolving outbound refs -> inbound_refs
    laws_by_suffix: dict[str, list[str]] = defaultdict(list)
    all_law_keys = {lk for (lk, _) in rule_nodes}
    for lk in all_law_keys:
        laws_by_suffix[lk].append(lk)

    def resolve_ka(t_law: str, t_art: int) -> tuple[str, int] | None:
        if (t_law, t_art) in rule_nodes:
            return (t_law, t_art)
        for cand_lk in all_law_keys:
            if (cand_lk, t_art) in rule_nodes and (cand_lk.endswith(t_law) or t_law.endswith(cand_lk)):
                return (cand_lk, t_art)
        return None

    edges: list[dict[str, Any]] = []
    # Hierarchy CONTAINS edges
    seen_hier_edges: set[tuple[str, str]] = set()
    for (lk, an), node in rule_nodes.items():
        parent_id = f"law:{lk}"
        for level_idx, seg in enumerate(node["hierarchy_path"], 1):
            seg_id = f"hier:{lk}:L{level_idx}:{seg}"
            if (parent_id, seg_id) not in seen_hier_edges:
                seen_hier_edges.add((parent_id, seg_id))
                edges.append({"head": parent_id, "relation": "CONTAINS", "tail": seg_id, "layer": "rule"})
            parent_id = seg_id
        edges.append({"head": parent_id, "relation": "CONTAINS", "tail": node["article_id"], "layer": "rule"})

    # Citation REFERENCES edges + inbound back-pointers
    resolved_ref_edges = 0
    for (lk, an), node in rule_nodes.items():
        for ref in node["outbound_refs"]:
            target_ka = resolve_ka(ref["target_law"], int(ref["target_article"]))
            if target_ka is None or target_ka == (lk, an):
                continue
            target_node = rule_nodes[target_ka]
            target_node["inbound_refs"].append(
                {
                    "source_article_id": node["article_id"],
                    "source_law": lk,
                    "source_article": an,
                    "relation_type": ref["relation_type"],
                }
            )
            edges.append(
                {
                    "head": node["article_id"],
                    "relation": "REFERENCES",
                    "tail": target_node["article_id"],
                    "layer": "rule",
                    "relation_type": ref["relation_type"],
                }
            )
            resolved_ref_edges += 1

    # SAT-Graph Temporal Layer edges: HAS_VERSION, INTERPRETS (JI -> Parent Statute), AMENDS, SUPERSEDES
    has_version_edges = 0
    interprets_edges = 0
    amends_edges = 0
    interprets_map: dict[str, list[dict[str, Any]]] = {}
    for (lk, an), node in rule_nodes.items():
        # 1. Slot -> Version identity edge
        edges.append(
            {
                "head": node["norm_slot_id"],
                "relation": "HAS_VERSION",
                "tail": node["version_id"],
                "layer": "temporal",
                "valid_from": node["valid_from"],
                "valid_to": node["valid_to"],
                "temporal_status": node["temporal_status"],
            }
        )
        has_version_edges += 1

        # 2. INTERPRETS edges (Judicial Interpretation -> Parent Basic Law Article)
        resolved_interp: list[dict[str, Any]] = []
        for tgt in node.get("interprets_articles") or []:
            t_ka = resolve_ka(tgt["parent_law"], int(tgt["parent_article"]))
            if t_ka is None or t_ka == (lk, an):
                continue
            t_node = rule_nodes[t_ka]
            resolved_interp.append(
                {
                    "parent_law": t_ka[0],
                    "parent_article": t_ka[1],
                    "parent_article_id": t_node["article_id"],
                    "source": tgt.get("source", "explicit_citation"),
                }
            )
            edges.append(
                {
                    "head": node["article_id"],
                    "relation": "INTERPRETS",
                    "tail": t_node["article_id"],
                    "layer": "temporal",
                    "source": tgt.get("source", "explicit_citation"),
                    "effective_date": node["valid_from"],
                }
            )
            interprets_edges += 1
        if resolved_interp:
            node["interprets_articles"] = resolved_interp
            interprets_map[f"{lk}:{an}"] = resolved_interp

        # 3. AMENDS / transitional rule links (时间效力规定 -> 母法)
        if "时间效力" in node["law_name"] and node["parent_law_key"]:
            edges.append(
                {
                    "head": node["article_id"],
                    "relation": "AMENDS",
                    "tail": f"law:{node['parent_law_key']}",
                    "layer": "temporal",
                    "effective_date": node["valid_from"],
                    "relation_type": "时间效力衔接规范",
                }
            )
            amends_edges += 1

    # Ontology HAS_FEATURE edges for statutes
    statute_ont_edges = 0
    for node in rule_nodes.values():
        for fk in node["feature_keys"]:
            edges.append({"head": node["article_id"], "relation": "HAS_FEATURE", "tail": f"ont:{fk}", "layer": "ontology"})
            statute_ont_edges += 1

    # Layer 3 (Fact Graph): link 723 cases into BOTH shared Ontology Features and Rule Articles
    # Plus extract verified legacy -> modern SUPERSEDES edges!
    cases_by_feature: dict[str, list[str]] = defaultdict(list)
    case_ont_edges = 0
    case_art_edges = 0
    total_cases_linked = 0
    supersedes_records: list[dict[str, Any]] = []
    seen_supersedes: set[tuple[str, int, str, int]] = set()
    _legacy_ref_re = re.compile(r"([^\s第]{2,20})第([0-9一二三四五六七八九十百千]+)条")

    def _add_supersedes(
        modern_law: str,
        modern_art: int,
        legacy_law: str,
        legacy_art: int,
        *,
        effective_date: str,
        change_summary: str,
        transitional_law: str,
        transitional_article: int,
        source: str,
    ) -> None:
        m_lk = normalize_law_key(modern_law)
        l_lk = normalize_law_key(legacy_law)
        dedup_k = (m_lk, int(modern_art), l_lk, int(legacy_art))
        if not m_lk or not l_lk or dedup_k in seen_supersedes:
            return
        seen_supersedes.add(dedup_k)
        rec = {
            "modern_law": m_lk,
            "modern_article": int(modern_art),
            "legacy_law": l_lk,
            "legacy_article": int(legacy_art),
            "effective_date": effective_date,
            "change_summary": change_summary,
            "transitional_law": normalize_law_key(transitional_law),
            "transitional_article": int(transitional_article),
            "source": source,
        }
        supersedes_records.append(rec)
        edges.append(
            {
                "head": f"art:{m_lk}:{modern_art}",
                "relation": "SUPERSEDES",
                "tail": f"legacy:{l_lk}:{legacy_art}",
                "layer": "temporal",
                "effective_date": effective_date,
                "change_summary": change_summary,
                "transitional_law": rec["transitional_law"],
                "transitional_article": int(transitional_article),
            }
        )

    for cur in _CURATED_SUPERSEDES_EDGES:
        _add_supersedes(
            cur["modern_law"],
            cur["modern_article"],
            cur["legacy_law"],
            cur["legacy_article"],
            effective_date=cur["effective_date"],
            change_summary=cur["change_summary"],
            transitional_law=cur["transitional_law"],
            transitional_article=cur["transitional_article"],
            source="curated_statutory_revision",
        )
    # Also ingest all verified LEGACY_TO_CIVIL_CODE mappings from build_case_graph
    try:
        from scripts.build_case_graph import LEGACY_TO_CIVIL_CODE
        for (leg_law, leg_art), (mod_law, mod_art) in LEGACY_TO_CIVIL_CODE.items():
            _add_supersedes(
                mod_law,
                mod_art,
                leg_law,
                leg_art,
                effective_date="2021-01-01",
                change_summary=f"民法典编纂整合原《{leg_law}》第{leg_art}条",
                transitional_law="最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定",
                transitional_article=1,
                source="verified_civil_code_table",
            )
    except Exception:
        pass

    if case_graph_path.exists():
        cg_data = json.loads(case_graph_path.read_text(encoding="utf-8"))
        for case in cg_data.get("cases") or []:
            cid = str(case.get("case_id") or "")
            if not cid:
                continue
            total_cases_linked += 1
            rule_text = " ".join(str(r.get("text") or "") for r in (case.get("ruling_rules") or []))
            tags = [str(t) for t in (case.get("tags") or [])]
            c_domain = extract_domain(case.get("title") or "", tags, rule_text)
            c_ont = extract_ontology_features(case.get("title") or "", tags, rule_text)
            c_fks = [f"domain:{c_domain}"] + [f"{d}:{v}" for d, vs in c_ont.items() for v in vs]
            for fk in dict.fromkeys(c_fks):
                cases_by_feature[fk].append(cid)
                edges.append({"head": f"case:{cid}", "relation": "CASE_HAS_FEATURE", "tail": f"ont:{fk}", "layer": "ontology"})
                case_ont_edges += 1
            for prov in case.get("core_provisions") or []:
                plk = normalize_law_key(prov.get("law_key") or "")
                pan = parse_article_number(prov.get("article_number"))
                if not plk or not pan:
                    continue
                target_ka = resolve_ka(plk, pan)
                if target_ka is not None:
                    t_node = rule_nodes[target_ka]
                    if cid not in t_node["linked_case_ids"]:
                        t_node["linked_case_ids"].append(cid)
                    legacy_ref = str(prov.get("mapped_from_legacy") or "")
                    edges.append(
                        {
                            "head": f"case:{cid}",
                            "relation": "CASE_INTERPRETS_ARTICLE",
                            "tail": t_node["article_id"],
                            "layer": "fact_to_rule",
                            "legacy_ref": legacy_ref,
                        }
                    )
                    case_art_edges += 1
                    if legacy_ref:
                        m_leg = _legacy_ref_re.search(legacy_ref)
                        if m_leg:
                            leg_law = m_leg.group(1)
                            leg_art = parse_article_number(m_leg.group(2))
                            if leg_art:
                                _add_supersedes(
                                    target_ka[0],
                                    target_ka[1],
                                    leg_law,
                                    leg_art,
                                    effective_date="2021-01-01" if target_ka[0] == "民法典" else t_node["valid_from"],
                                    change_summary=f"民法典编纂整合原《{leg_law}》第{leg_art}条",
                                    transitional_law="最高人民法院关于适用《中华人民共和国民法典》时间效力的若干规定",
                                    transitional_article=1,
                                    source="case_graph_verified_legacy_map",
                                )

    # Write restructured Rule Graph dataset (rule_nodes.jsonl)
    rule_nodes_path = out_dir / "rule_nodes.jsonl"
    with rule_nodes_path.open("w", encoding="utf-8") as f:
        for node in rule_nodes.values():
            f.write(json.dumps(node, ensure_ascii=False) + "\n")

    # Write SAT-Graph Temporal Index (temporal_graph.json) for O(1) online lookup
    supersedes_by_modern: dict[str, list[dict[str, Any]]] = defaultdict(list)
    supersedes_by_legacy: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in supersedes_records:
        supersedes_by_modern[f"{rec['modern_law']}:{rec['modern_article']}"].append(rec)
        supersedes_by_legacy[f"{rec['legacy_law']}:{rec['legacy_article']}"].append(rec)
    temporal_payload = {
        "schema_version": "sat_temporal_legal_graph_v2",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "interprets_map": interprets_map,
        "supersedes_by_modern": dict(supersedes_by_modern),
        "supersedes_by_legacy": dict(supersedes_by_legacy),
        "transitional_rules_by_law": _TRANSITIONAL_RULES_BY_LAW,
    }
    (out_dir / "temporal_graph.json").write_text(
        json.dumps(temporal_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Write Ontology Graph (ontology_graph.json)
    ontology_payload = {
        "schema_version": "legal_hierar_ontology_v2",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "dimensions": ["domain"] + list(ONTOLOGY_TAXONOMY.keys()),
        "feature_counts": dict(feature_counter.most_common()),
        "articles_by_feature": dict(articles_by_feature),
        "cases_by_feature": dict(cases_by_feature),
    }
    (out_dir / "ontology_graph.json").write_text(
        json.dumps(ontology_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Write full typed edge table (hierar_edges.jsonl)
    edges_path = out_dir / "hierar_edges.jsonl"
    with edges_path.open("w", encoding="utf-8") as f:
        for e in edges:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")

    # Non-destructively enrich law_qwen37_api_latest/meta.jsonl (same row count & order as index.faiss!)
    enriched_rows = 0
    if enrich_meta_inplace:
        enriched_lines: list[str] = []
        for ch in raw_chunks:
            cid = str(ch.get("chunk_id") or "")
            ka = chunk_to_ka.get(cid)
            if ka and ka in rule_nodes:
                rn = rule_nodes[ka]
                ch = {
                    **ch,
                    "norm_slot_id": rn["norm_slot_id"],
                    "version_id": rn["version_id"],
                    "temporal_status": rn["temporal_status"],
                    "parent_law_key": rn["parent_law_key"],
                    "domain": rn["domain"],
                    "norm_type": rn["norm_type"],
                    "condition_text": rn["condition_text"],
                    "consequence_text": rn["consequence_text"],
                    "ontology_features": rn["ontology_features"],
                    "inbound_refs_count": len(rn["inbound_refs"]),
                    "linked_case_ids": rn["linked_case_ids"][:8],
                }
                enriched_rows += 1
            enriched_lines.append(json.dumps(ch, ensure_ascii=False))
        tmp_meta = law_meta_path.with_suffix(".jsonl.tmp")
        tmp_meta.write_text("\n".join(enriched_lines) + "\n", encoding="utf-8")
        tmp_meta.replace(law_meta_path)

    most_cited = sorted(
        ((n["article_id"], len(n["inbound_refs"])) for n in rule_nodes.values() if n["inbound_refs"]),
        key=lambda x: x[1],
        reverse=True,
    )[:12]

    stats = {
        "schema_version": "legal_hierar_graph_v2 (LegalGraphRAG 3-Layer + SAT-Graph Temporal)",
        "built_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "output_dir": str(out_dir),
        "rule_layer": {
            "unique_laws": len(all_law_keys),
            "unique_articles": len(rule_nodes),
            "hierarchy_sections": sum(len(v) for v in law_hierarchy_chapters.values()),
            "resolved_citation_edges": resolved_ref_edges,
            "articles_with_condition_logic": sum(1 for n in rule_nodes.values() if n["condition_text"]),
            "articles_with_consequence_logic": sum(1 for n in rule_nodes.values() if n["consequence_text"]),
            "norm_type_distribution": dict(norm_type_counter.most_common()),
            "top_inbound_cited_articles": most_cited,
        },
        "temporal_layer": {
            "norm_slots": len(rule_nodes),
            "has_version_edges": has_version_edges,
            "interprets_edges": interprets_edges,
            "ji_clauses_linked_to_parent": len(interprets_map),
            "supersedes_edges": len(supersedes_records),
            "amends_transitional_edges": amends_edges,
            "laws_with_transitional_rules": list(_TRANSITIONAL_RULES_BY_LAW.keys()),
        },
        "ontology_layer": {
            "unique_feature_nodes": len(feature_counter),
            "statute_feature_edges": statute_ont_edges,
            "case_feature_edges": case_ont_edges,
            "domain_distribution": dict(domain_counter.most_common()),
            "top_features": feature_counter.most_common(15),
        },
        "fact_layer_bridge": {
            "cases_indexed": total_cases_linked,
            "case_to_article_edges": case_art_edges,
            "articles_linked_to_cases": sum(1 for n in rule_nodes.values() if n["linked_case_ids"]),
        },
        "total_typed_edges": len(edges),
        "meta_jsonl_enriched_rows": enriched_rows,
    }
    (out_dir / "hierar_graph_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "data" / "evaluation" / "law_hierar_graph_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LegalGraphRAG 3-layer HierarGraph statute dataset")
    parser.add_argument(
        "--law-meta",
        type=Path,
        default=WORKSPACE / "data" / "indexes" / "law_qwen37_api_latest" / "meta.jsonl",
    )
    parser.add_argument(
        "--case-graph",
        type=Path,
        default=WORKSPACE / "data" / "indexes" / "cases_qwen37_api_latest" / "case_graph.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=WORKSPACE / "data" / "indexes" / "law_hierar_graph",
    )
    parser.add_argument("--no-enrich-meta", action="store_true")
    args = parser.parse_args()

    stats = build_hierar_graph(
        law_meta_path=args.law_meta,
        case_graph_path=args.case_graph,
        out_dir=args.out_dir,
        enrich_meta_inplace=not args.no_enrich_meta,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
