"""Unified 15-Tool Legal Registry inspired by RUC-NLPIR/LawThinker-agent (arXiv:2602.12056).

Implements all 15 specialized legal tools across Explore (7), Verify (6), and Memorize (2),
upgraded onto LegalRAG's production SAT-Graph + Hybrid Retrieval + Qwen3.5 stack:

Explore (探索类 · 7):
  1. law_retrieval              - Hybrid ES BM25 + Qwen3.7 FAISS + RRF statute search
  2. law_recommendation         - SAT-Graph citation/temporal expansion + art ± 2 neighbors
  3. case_retrieval             - 723 Guiding/Gazette cases Hybrid + CaseRulingGraph search
  4. charge_expansion           - PRC Criminal Law same-chapter & cross-chapter confusable charges
  5. procedure_retrieval        - Civil / Criminal / Labor Arbitration procedural stage guide
  6. template_retrieval         - Statutory drafting templates (起诉状/答辩状/劳动仲裁/律师函/证据清单)
  7. plan_generation            - Case-aware drafting & fact-collection checklist generator

Verify (核验类 · 6):
  8. law_check                  - Deterministic exact statute text & temporal status lookup
  9. fact_law_relevance_check   - Four-elements (四要件) applicability check via verifier model
 10. crime_law_consistency_check- Deterministic Criminal Law charge <-> article verifier
 11. law_query_rewrite          - Legal-terminology query rewrite with overreach drift check
 12. procedure_check            - Mandatory stage / prerequisite / limitation compliance audit
 13. document_format_check      - Statutory pleading format & missing-placeholder audit

Memorize (记忆类 · 2):
 14. memory_store               - Persist verified statutes (知识存储) or facts (上下文存储)
 15. memory_fetch               - Fetch verified statutes & facts for current case session
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from server.legal_graph import normalize_law_key, parse_article_number
from server.law_thinker_harness import _CRIME_SUBARTICLE_LABELS, CrimeLawGuard, ExactStatuteIndex
from server.pipeline import complete_json
from server.qwen37_retrieval import filter_overreach_queries, retrieve_evidence, rrf_candidates


# =====================================================================
# 15-Tool Catalog Metadata (for /api/tools & Interactive Frontend)
# =====================================================================
LEGAL_TOOL_CATALOG: list[dict[str, Any]] = [
    # --- Explore (7) ---
    {
        "id": "law_retrieval",
        "name": "法条混合检索",
        "category": "explore",
        "category_label": "探索 (Explore)",
        "description": "ES BM25 + Qwen3.7 FAISS 双路并发召回 + 自适应 RRF 检索相关法条",
        "params": [
            {"name": "query", "label": "法律查询词", "type": "text", "required": True, "placeholder": "如：未签书面劳动合同双倍工资时效"},
            {"name": "topk", "label": "返回条数", "type": "number", "required": False, "default": 5},
        ],
    },
    {
        "id": "law_recommendation",
        "name": "关联法条推荐",
        "category": "explore",
        "category_label": "探索 (Explore)",
        "description": "基于 SAT-Graph 跨法引用/司法解释 + 同法前后邻条（±2）+ 语义近邻扩展关联条文",
        "params": [
            {"name": "law", "label": "目标法条", "type": "text", "required": True, "placeholder": "如：民法典第686条 或 刑法第264条"},
        ],
    },
    {
        "id": "case_retrieval",
        "name": "类案裁判检索",
        "category": "explore",
        "category_label": "探索 (Explore)",
        "description": "检索 723 份最高法指导性/公报案例并关联裁判规则图谱",
        "params": [
            {"name": "type", "label": "案件类型", "type": "select", "required": True, "options": ["全部", "民事案件", "刑事案件"], "default": "全部"},
            {"name": "query", "label": "案情检索词", "type": "text", "required": True, "placeholder": "如：借款合同担保责任纠纷"},
        ],
    },
    {
        "id": "charge_expansion",
        "name": "易混罪名扩展",
        "category": "explore",
        "category_label": "探索 (Explore)",
        "description": "扩展同章节关联罪名与跨章节易混淆罪名，并附对应刑法条号",
        "params": [
            {"name": "charges", "label": "初始罪名（顿号或逗号分隔）", "type": "text", "required": True, "placeholder": "如：盗窃罪、诈骗罪"},
        ],
    },
    {
        "id": "procedure_retrieval",
        "name": "司法程序检索",
        "category": "explore",
        "category_label": "探索 (Explore)",
        "description": "查询民事法庭、刑事法庭、劳动仲裁法定程序与各阶段要点（stage=0 查全流程）",
        "params": [
            {"name": "court_type", "label": "程序类型", "type": "select", "required": True, "options": ["民事法庭", "刑事法庭", "劳动仲裁"], "default": "民事法庭"},
            {"name": "stage", "label": "阶段编号 (0=全流程)", "type": "number", "required": False, "default": 0},
        ],
    },
    {
        "id": "template_retrieval",
        "name": "法律文书模板",
        "category": "explore",
        "category_label": "探索 (Explore)",
        "description": "获取起诉状、答辩状、劳动仲裁申请书、律师函、证据清单规范模板与填写要点",
        "params": [
            {"name": "template_type", "label": "文书类型", "type": "select", "required": True, "options": ["起诉状", "答辩状", "劳动仲裁申请书", "律师函", "证据清单"], "default": "起诉状"},
        ],
    },
    {
        "id": "plan_generation",
        "name": "起草规划清单",
        "category": "explore",
        "category_label": "探索 (Explore)",
        "description": "结合当前会话案件记忆，生成文书起草信息收集计划并标注已采集/待补项",
        "params": [
            {"name": "document_type", "label": "文书类型", "type": "select", "required": True, "options": ["起诉状", "答辩状", "劳动仲裁申请书", "律师函"], "default": "起诉状"},
        ],
    },
    # --- Verify (6) ---
    {
        "id": "law_check",
        "name": "法条原文核查",
        "category": "verify",
        "category_label": "核验 (Verify)",
        "description": "确定性精确查验指定法条原文、施行日期与现行状态（支持中/阿数字与简称）",
        "params": [
            {"name": "law_name", "label": "法条名称与条号", "type": "text", "required": True, "placeholder": "如：民法典第1084条 或 刑法第264条"},
        ],
    },
    {
        "id": "fact_law_relevance_check",
        "name": "四要件适用核验",
        "category": "verify",
        "category_label": "核验 (Verify)",
        "description": "从主体/主观/客观/责任四要件核查目标法条是否直接适用于当前案件事实",
        "params": [
            {"name": "fact", "label": "案件事实", "type": "textarea", "required": True, "placeholder": "如：2023年入职未签合同，工作8个月后被口头辞退"},
            {"name": "law", "label": "待核验法条", "type": "text", "required": True, "placeholder": "如：劳动合同法第82条"},
        ],
    },
    {
        "id": "crime_law_consistency_check",
        "name": "罪名-条号硬校验",
        "category": "verify",
        "category_label": "核验 (Verify)",
        "description": "确定性核验刑法罪名与刑法条号是否一致，错配时立即纠偏并附法条原文",
        "params": [
            {"name": "crime", "label": "罪名", "type": "text", "required": True, "placeholder": "如：盗窃罪"},
            {"name": "law", "label": "拟引用条号", "type": "text", "required": True, "placeholder": "如：第264条 或 第266条"},
        ],
    },
    {
        "id": "law_query_rewrite",
        "name": "法言检索词改写",
        "category": "verify",
        "category_label": "核验 (Verify)",
        "description": "结合案情将口语化提问改写为精准法律检索词，并过法律关系越界漂移门禁",
        "params": [
            {"name": "query", "label": "原始查询", "type": "text", "required": True, "placeholder": "如：老板拖欠工资不给还让我走怎么办"},
            {"name": "context", "label": "案件背景（可选）", "type": "textarea", "required": False, "placeholder": "如：2024年入职，已拖欠2个月工资"},
        ],
    },
    {
        "id": "procedure_check",
        "name": "程序合规审查",
        "category": "verify",
        "category_label": "核验 (Verify)",
        "description": "核查庭审/仲裁/起诉文本是否遗漏法定必经阶段、仲裁前置或关键程序告知",
        "params": [
            {"name": "court_type", "label": "程序类型", "type": "select", "required": True, "options": ["民事法庭", "刑事法庭", "劳动仲裁"], "default": "民事法庭"},
            {"name": "transcript", "label": "待检程序/庭审文本（可选）", "type": "textarea", "required": False, "placeholder": "粘贴庭审记录或诉讼方案；留空则输出完整程序核查清单"},
        ],
    },
    {
        "id": "document_format_check",
        "name": "文书格式质检",
        "category": "verify",
        "category_label": "核验 (Verify)",
        "description": "核查起诉状/答辩状/仲裁申请书/律师函的必备栏目、主体要素及未填占位符",
        "params": [
            {"name": "document_type", "label": "文书类型", "type": "select", "required": True, "options": ["起诉状", "答辩状", "劳动仲裁申请书", "律师函"], "default": "起诉状"},
            {"name": "document", "label": "待质检文书全文", "type": "textarea", "required": True, "placeholder": "粘贴法律文书草稿进行格式与要素质检…"},
        ],
    },
    # --- Memorize (2) ---
    {
        "id": "memory_store",
        "name": "核验记忆写入",
        "category": "memorize",
        "category_label": "记忆 (Memorize)",
        "description": "将已核验的法条（知识存储）或已确认案情事实（上下文存储）持久化写入当前案件会话",
        "params": [
            {"name": "memory_type", "label": "记忆分区", "type": "select", "required": True, "options": ["知识存储", "上下文存储"], "default": "知识存储"},
            {"name": "content", "label": "写入内容", "type": "textarea", "required": True, "placeholder": "如：《劳动合同法》第八十二条 或 入职时间：2023年5月"},
        ],
    },
    {
        "id": "memory_fetch",
        "name": "核验记忆读取",
        "category": "memorize",
        "category_label": "记忆 (Memorize)",
        "description": "读取当前案件会话的长期「知识存储」（已核验法条）与「上下文存储」（已确认事实）",
        "params": [
            {"name": "memory_type", "label": "记忆分区", "type": "select", "required": True, "options": ["全部", "知识存储", "上下文存储"], "default": "全部"},
        ],
    },
]

# =====================================================================
# Criminal Law Chapter Taxonomy + Confusable Charge Clusters (Tool #4)
# =====================================================================
_CRIME_CHAPTERS: dict[str, list[str]] = {
    "危害公共安全罪": ["放火罪", "失火罪", "以危险方法危害公共安全罪", "交通肇事罪", "危险驾驶罪", "重大责任事故罪"],
    "破坏社会主义市场经济秩序罪": [
        "生产、销售伪劣产品罪", "走私普通货物、物品罪", "非国家工作人员受贿罪", "非法吸收公众存款罪",
        "集资诈骗罪", "贷款诈骗罪", "信用卡诈骗罪", "保险诈骗罪", "逃税罪", "虚开增值税专用发票罪",
        "假冒注册商标罪", "侵犯著作权罪", "侵犯商业秘密罪", "合同诈骗罪", "非法经营罪", "强迫交易罪",
    ],
    "侵犯公民人身权利、民主权利罪": [
        "故意杀人罪", "过失致人死亡罪", "故意伤害罪", "强奸罪", "强制猥亵、侮辱罪",
        "非法拘禁罪", "绑架罪", "拐卖妇女、儿童罪", "诬告陷害罪", "侮辱罪", "诽谤罪", "侵犯公民个人信息罪",
    ],
    "侵犯财产罪": [
        "抢劫罪", "盗窃罪", "诈骗罪", "抢夺罪", "侵占罪", "职务侵占罪",
        "挪用资金罪", "敲诈勒索罪", "故意毁坏财物罪", "拒不支付劳动报酬罪",
    ],
    "妨害社会管理秩序罪": [
        "妨害公务罪", "袭警罪", "伪造国家机关证件罪", "招摇撞骗罪", "帮信罪", "帮助信息网络犯罪活动罪",
        "聚众斗殴罪", "寻衅滋事罪", "开设赌场罪", "赌博罪", "伪证罪", "窝藏、包庇罪",
        "掩饰、隐瞒犯罪所得罪", "污染环境罪", "走私、贩卖、运输、制造毒品罪",
    ],
    "贪污贿赂与渎职罪": ["贪污罪", "挪用公款罪", "受贿罪", "利用影响力受贿罪", "行贿罪", "巨额财产来源不明罪", "滥用职权罪", "玩忽职守罪"],
}

_CROSS_CHAPTER_CONFUSABLE: dict[str, list[str]] = {
    "盗窃罪": ["诈骗罪", "侵占罪", "抢夺罪", "职务侵占罪", "信用卡诈骗罪"],
    "诈骗罪": ["合同诈骗罪", "集资诈骗罪", "盗窃罪", "敲诈勒索罪", "招摇撞骗罪"],
    "合同诈骗罪": ["诈骗罪", "职务侵占罪", "非法经营罪", "民事合同违约（非罪）"],
    "非法吸收公众存款罪": ["集资诈骗罪", "非法经营罪", "组织、领导传销活动罪"],
    "集资诈骗罪": ["非法吸收公众存款罪", "诈骗罪", "合同诈骗罪"],
    "职务侵占罪": ["贪污罪", "盗窃罪", "挪用资金罪", "侵占罪"],
    "贪污罪": ["职务侵占罪", "挪用公款罪", "受贿罪"],
    "挪用公款罪": ["挪用资金罪", "贪污罪", "受贿罪"],
    "挪用资金罪": ["挪用公款罪", "职务侵占罪", "侵占罪"],
    "受贿罪": ["非国家工作人员受贿罪", "利用影响力受贿罪", "贪污罪", "敲诈勒索罪"],
    "故意伤害罪": ["故意杀人罪", "寻衅滋事罪", "聚众斗殴罪", "过失致人死亡罪"],
    "故意杀人罪": ["故意伤害罪", "过失致人死亡罪", "以危险方法危害公共安全罪"],
    "非法拘禁罪": ["绑架罪", "抢劫罪", "敲诈勒索罪"],
    "绑架罪": ["非法拘禁罪", "抢劫罪", "敲诈勒索罪"],
    "抢劫罪": ["抢夺罪", "敲诈勒索罪", "盗窃罪", "寻衅滋事罪"],
    "危险驾驶罪": ["交通肇事罪", "以危险方法危害公共安全罪"],
    "交通肇事罪": ["危险驾驶罪", "以危险方法危害公共安全罪", "过失致人死亡罪"],
    "帮助信息网络犯罪活动罪": ["掩饰、隐瞒犯罪所得罪", "诈骗罪（共犯）", "非法利用信息网络罪"],
    "帮信罪": ["掩饰、隐瞒犯罪所得罪", "诈骗罪（共犯）", "非法利用信息网络罪"],
    "掩饰、隐瞒犯罪所得罪": ["帮助信息网络犯罪活动罪", "洗钱罪", "窝藏、包庇罪"],
    "寻衅滋事罪": ["故意伤害罪", "聚众斗殴罪", "敲诈勒索罪", "抢劫罪"],
}

# =====================================================================
# Structured Judicial Procedures (Tool #5 & Tool #12)
# =====================================================================
_PROCEDURES: dict[str, dict[str, Any]] = {
    "民事法庭": {
        "basis": "《中华人民共和国民事诉讼法》第122条、第137条至第151条",
        "stages": {
            1: {"name": "开庭审理（庭前准备）", "keywords": ["核实身份", "审判庭构成", "适用程序", "诉讼权利", "申请回避", "缺席后果"], "steps": [
                "核实原告、被告及诉讼代理人身份与代理权限；",
                "宣布合议庭/独任审判员组成及适用程序（普通/简易/小额）；",
                "告知双方诉讼权利义务及申请回避权利，询问是否申请回避；",
                "告知无正当理由拒不到庭或中途退庭的缺席审理法律后果。",
            ]},
            2: {"name": "法庭调查", "keywords": ["原告陈述", "被告答辩", "举证质证", "法官发问"], "steps": [
                "原告宣读起诉状或陈述诉讼请求、事实与理由；",
                "被告陈述答辩意见（是否认可事实与诉请、有无反诉或时效抗辩）；",
                "法庭归纳争议焦点，组织原被告依次举证、质证（三性：真实性、合法性、关联性）；",
                "法官就关键事实向双方发问（此阶段区分于法庭辩论）。",
            ]},
            3: {"name": "法庭辩论", "keywords": ["争议焦点", "责任划分", "法律适用", "最后陈述"], "steps": [
                "围绕争议焦点、事实认定、责任划分与法律适用由原告、被告依次发表辩论意见；",
                "进行第二轮补充辩论；",
                "辩论终结，由双方依次发表最后陈述意见。",
            ]},
            4: {"name": "法庭调解", "keywords": ["询问是否同意调解"], "steps": [
                "依据自愿、合法原则分别询问原告、被告是否同意在法庭主持下调解；",
                "调解成则制作民事调解书；不成则及时转入判决程序。",
            ]},
            5: {"name": "最终宣判", "keywords": ["判决主文", "法律依据", "上诉权利"], "steps": [
                "结合查明事实与法律依据进行裁判说理，作出明确判决主文；",
                "写明诉讼费用负担、履行期限及上诉期限（判决书送达之日起15日内）。",
            ]},
        },
    },
    "刑事法庭": {
        "basis": "《中华人民共和国刑事诉讼法》第190条至第202条",
        "stages": {
            1: {"name": "开庭审理（庭前审查）", "keywords": ["核实身份", "前科劣迹", "明确罪名", "审判程序", "申请回避", "认罪认罚"], "steps": [
                "查明被告人身份、出生日期、户籍及有无前科劣迹，核对起诉书送达时间（不少于10日）；",
                "宣布合议庭组成、公诉人及辩护人名单，告知申请回避与辩护权；",
                "核实被告人是否自愿认罪认罚、是否知晓认罪认罚法律后果。",
            ]},
            2: {"name": "法庭调查", "keywords": ["宣读起诉书", "被告陈述", "法庭讯问", "举证质证"], "steps": [
                "公诉人宣读起诉书指控的犯罪事实与罪名；",
                "被告人及辩护人就起诉书指控发表意见；",
                "公诉人、辩护人及法官依次讯问/发问被告人；",
                "控辩双方出示物证、书证、证人证言等证据并进行质证（注意非法证据排除审查）。",
            ]},
            3: {"name": "法庭辩论与最后陈述", "keywords": ["定罪量刑辩论", "最后陈述"], "steps": [
                "控辩双方就定罪、罪名适用、自首/立功/谅解等量刑情节展开辩论；",
                "审判长宣布辩论终结，保障被告人发表最后陈述。",
            ]},
            4: {"name": "评议与最终宣判", "keywords": ["判决结果", "刑法条文", "上诉期限"], "steps": [
                "合议庭评议后宣判，列明构成罪名、主刑/附加刑及所依据的《刑法》与《刑诉法》条文；",
                "告知上诉期限（接到判决书第二日起10日内）。",
            ]},
        },
    },
    "劳动仲裁": {
        "basis": "《中华人民共和国劳动争议调解仲裁法》第2条、第5条、第27条、第47条",
        "stages": {
            1: {"name": "仲裁前置与时效核查", "keywords": ["仲裁前置", "一年仲裁时效", "管辖仲裁委"], "steps": [
                "劳动争议未经劳动仲裁前置程序不得直接向法院起诉（《劳动法》第79条）；",
                "核查 1 年仲裁申请时效（劳动关系存续期间拖欠劳动报酬不受1年限制，自终止之日起1年内提出）；",
                "确定管辖：劳动合同履行地或用人单位所在地劳动人事争议仲裁委员会。",
            ]},
            2: {"name": "申请受理与举证通知", "keywords": ["仲裁申请书", "举证责任", "用人单位举证"], "steps": [
                "提交劳动仲裁申请书、身份证明、用人单位工商登记信息及初步证据清单；",
                "注意举证倒置：考勤记录、工资发放表、解除决定等由用人单位掌握管理的证据，用人单位不提供承担不利后果。",
            ]},
            3: {"name": "开庭审理与先行调解", "keywords": ["庭审调查", "质证", "调解"], "steps": [
                "核对仲裁员与回避权，陈述仲裁请求与答辩意见；",
                "逐项出示证据并质证，仲裁庭在裁决前应当先行调解。",
            ]},
            4: {"name": "裁决与诉讼衔接", "keywords": ["一裁终局", "15日起诉期"], "steps": [
                "小额追索劳动报酬/工伤医疗费/经济补偿或赔偿金（不超过当地月最低工资标准12个月金额）适用一裁终局；",
                "非终局裁决不服的，自收到仲裁裁决书之日起 15 日内向人民法院提起诉讼。",
            ]},
        },
    },
}

# =====================================================================
# Templates & Drafting Plans (Tool #6, #7, #13)
# =====================================================================
_TEMPLATES: dict[str, dict[str, Any]] = {
    "起诉状": {
        "required_sections": ["原告：", "被告：", "诉讼请求：", "事实和理由：", "证据和证据来源"],
        "required_facts": ["原告身份/名称", "被告身份/名称", "案由与核心事实", "明确诉讼请求与金额", "关键证据清单", "管辖法院"],
        "template": (
            "民事起诉状\n\n"
            "原告：【自然人写姓名、性别、出生日期、民族、住址、联系方式；法人写名称、统一社会信用代码、住所、法定代表人】\n"
            "被告：【自然人或法人完整身份信息】\n\n"
            "诉讼请求：\n"
            "1. 判令被告向原告支付/返还【具体金额及计算明细】；\n"
            "2. 判令被告承担本案全部诉讼费用。\n\n"
            "事实和理由：\n"
            "【按时间线陈述法律关系形成、履约经过、违约/侵权事实、损失金额及对应法条依据】\n\n"
            "证据和证据来源，证人姓名和住所：\n"
            "1. 【合同/借条/转账凭证/聊天记录等】\n\n"
            "此致\n【有管辖权的】人民法院\n\n"
            "具状人：【签名/盖章】\n日期：【YYYY年MM月DD日】"
        ),
        "notes": "注意区分自然人与法人写法；勿保留“原告（如果是自然人）：”等提示语；诉请金额必须具体明确。",
    },
    "答辩状": {
        "required_sections": ["答辩人：", "答辩意见", "事实和理由", "证据和证据来源"],
        "required_facts": ["答辩人身份/名称", "案号与原告名称", "逐项答辩意见", "抗辩事实与法律依据（含时效/管辖/履约抗辩）", "反驳证据清单"],
        "template": (
            "民事答辩状\n\n"
            "答辩人：【姓名/名称、性别、出生日期、民族、住址/住所、法定代表人及联系方式】\n\n"
            "答辩人因原告【原告名称】诉答辩人【案由】一案（案号：【XXXX】），现提出答辩如下：\n\n"
            "答辩意见：\n"
            "请求人民法院依法驳回原告的全部/部分诉讼请求。\n\n"
            "事实和理由：\n"
            "1. 【程序抗辩：管辖异议 / 诉讼时效抗辩（如有）】；\n"
            "2. 【实体抗辩：针对原告主张逐一回应并援引法条】。\n\n"
            "证据和证据来源，证人姓名和住所：\n"
            "1. 【履约凭证 / 还款记录 / 沟通记录等】\n\n"
            "此致\n【受理案件的】人民法院\n\n"
            "答辩人：【签名/盖章】\n日期：【YYYY年MM月DD日】"
        ),
        "notes": "民事答辩状应在收到起诉状副本之日起 15 日内提交；可先审查是否超过 3 年诉讼时效或存在管辖异议。",
    },
    "劳动仲裁申请书": {
        "required_sections": ["申请人：", "被申请人：", "仲裁请求：", "事实与理由：", "证据"],
        "required_facts": ["申请人身份信息", "用人单位名称与住所", "入职与离职日期", "月平均工资标准", "争议事由与补偿/赔偿计算", "劳动关系与解除证据"],
        "template": (
            "劳动人事争议仲裁申请书\n\n"
            "申请人：【姓名、性别、出生年月、身份证号、住址、电话】\n"
            "被申请人：【用人单位全称、统一社会信用代码、住所、法定代表人】\n\n"
            "仲裁请求：\n"
            "1. 裁决被申请人支付违法解除劳动合同赔偿金（2N）/经济补偿金（N）共计【金额】元；\n"
            "2. 裁决被申请人支付拖欠工资/未签书面劳动合同二倍工资差额【金额】元。\n\n"
            "事实与理由：\n"
            "【写明入职时间、岗位、月薪、未签合同/拖欠工资/违法辞退经过及《劳动合同法》对应条款】\n\n"
            "证据清单：\n"
            "1. 劳动合同/入职通知/社保记录/银行工资流水/辞退通知书等。\n\n"
            "此致\n【劳动合同履行地或单位所在地】劳动人事争议仲裁委员会\n\n"
            "申请人：【签名】\n日期：【YYYY年MM月DD日】"
        ),
        "notes": "需附被申请人国家企业信用信息公示系统工商登记页；注意 1 年仲裁时效。",
    },
    "律师函": {
        "required_sections": ["致：", "事实经过", "法律依据", "限期履行要求"],
        "required_facts": ["发函方信息", "收函方名称/地址", "违约/侵权核心事实", "明确履行金额或行为要求", "宽限期限（如 7 日内）"],
        "template": (
            "律师催告函\n\n"
            "致：【收函人/公司全称】\n\n"
            "一、事实经过：\n【简明客观陈述双方合同/债权债务及违约经过】\n\n"
            "二、法律依据：\n【援引《民法典》等现行法条说明对方违约/侵权责任】\n\n"
            "三、限期履行要求：\n"
            "请贵方于收到本函之日起【7】日内完成【付款/交付/停止侵权】，否则委托人将依法采取诉讼/仲裁及财产保全措施。\n\n"
            "发函方/委托律师：【落款】\n日期：【YYYY年MM月DD日】"
        ),
        "notes": "采用 EMS 快递寄送并注明内件为“催告函”，保留签收底单可用于中断诉讼时效。",
    },
    "证据清单": {
        "required_sections": ["序号", "证据名称", "证明目的"],
        "required_facts": ["争议焦点/案由", "核心书证/电子数据清单", "每项证据的证明目的与来源"],
        "template": (
            "证据清单\n\n"
            "| 序号 | 证据名称 | 形式（原件/复印件/电子数据） | 来源 | 证明目的 |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| 1 | 【合同/借条/入职记录】 | 原件/扫描件 | 当事人持有 | 证明双方成立合法法律关系 |\n"
            "| 2 | 【银行流水/微信转账】 | 电子回单 | 银行/微信导出 | 证明款项交付或工资标准 |\n"
            "| 3 | 【聊天记录/通知截图】 | 电子数据 | 手机原始载体 | 证明催告、违约或解除事实 |"
        ),
        "notes": "电子数据（微信聊天/录音/邮件）须保留原始载体，不可仅留截屏删除原记录。",
    },
}


# =====================================================================
# Unified 15-Tool Execution Engine
# =====================================================================
class LegalToolExecutor:
    """Executes any of the 15 LawThinker tools backed by LegalRAG's live runtime."""

    def __init__(
        self,
        *,
        es: Any = None,
        embedder: Any = None,
        law_graph: Any = None,
        case_graph: Any = None,
        exact_index: ExactStatuteIndex | None = None,
        crime_guard: CrimeLawGuard | None = None,
        client: Any = None,
        analysis_model: str = "qwen3.5-35b-a3b",
        verifier_model: str = "qwen3.5-27b",
    ) -> None:
        self.es = es
        self.embedder = embedder
        self.law_graph = law_graph
        self.case_graph = case_graph
        self.exact_index = exact_index
        self.crime_guard = crime_guard or CrimeLawGuard(exact_index)
        self.client = client
        self.analysis_model = analysis_model
        self.verifier_model = verifier_model

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        case_memory: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        args = arguments or {}
        name = str(tool_name or "").strip()
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            return {
                "ok": False,
                "tool": name,
                "error": f"未知工具：{name}。支持的工具共 15 个。",
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }
        try:
            data = handler(args, case_memory=case_memory or {})
            return {
                "ok": True,
                "tool": name,
                "result": data,
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }
        except Exception as exc:
            return {
                "ok": False,
                "tool": name,
                "error": str(exc),
                "elapsed_sec": round(time.perf_counter() - t0, 3),
            }

    # --- 1. law_retrieval ---
    def _tool_law_retrieval(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("缺少参数 query")
        topk = max(1, min(10, int(args.get("topk") or 5)))
        if self.embedder is None:
            raise RuntimeError("检索底座尚未初始化")
        lb, ld, _, _, timings = retrieve_evidence(self.es, self.embedder, query, include_dense=True, include_bm25=True, include_cases=False)
        hits = rrf_candidates(lb, ld, [], int(os.getenv("RRF_K", "60")), query=query, max_per_ji=2)[:topk]
        items = [
            {
                "law_name": h.get("law_name") or h.get("title") or "",
                "article_display": h.get("article_display") or "",
                "effective_date": h.get("effective_date") or "",
                "text": str(h.get("text") or "")[:360],
                "ranks": h.get("ranks") or {},
            }
            for h in hits
        ]
        return {"query": query, "count": len(items), "items": items, "timings": timings}

    # --- 2. law_recommendation ---
    def _tool_law_recommendation(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        law_ref = str(args.get("law") or "").strip()
        if not law_ref:
            raise ValueError("缺少参数 law")
        base_doc = None
        if self.exact_index is not None:
            hits = self.exact_index.lookup_from_text(law_ref, max_hits=1)
            base_doc = hits[0] if hits else None
        neighbors: list[dict[str, Any]] = []
        graph_related: list[dict[str, Any]] = []
        if base_doc is not None and self.exact_index is not None:
            an = parse_article_number(base_doc.get("article_number") or base_doc.get("article_display"))
            if an:
                neighbors = [
                    {
                        "law_name": n["law_name"],
                        "article_display": n["article_display"],
                        "relation": "同法相邻条文 (±2)",
                        "text": n["text"][:260],
                    }
                    for n in self.exact_index.adjacent_articles(base_doc["law_name"], an, window=2)
                ]
        if base_doc is not None and self.law_graph is not None:
            added, edges = self.law_graph.expand([base_doc], max_hops=1, max_added=4, question=law_ref)
            for item in added:
                graph_related.append(
                    {
                        "law_name": item.get("law_name") or item.get("title") or "",
                        "article_display": item.get("article_display") or "",
                        "relation": item.get("relation_type") or "SAT-Graph 关联引用",
                        "text": str(item.get("text") or "")[:260],
                    }
                )
        semantic: list[dict[str, Any]] = []
        if self.embedder is not None:
            seed_q = str((base_doc or {}).get("text") or law_ref)[:240]
            lb, ld, _, _, _ = retrieve_evidence(self.es, self.embedder, seed_q, include_dense=True, include_bm25=True, include_cases=False)
            for h in rrf_candidates(lb, ld, [], 60, query=seed_q, max_per_ji=2)[:4]:
                if base_doc and h.get("chunk_id") == base_doc.get("chunk_id"):
                    continue
                semantic.append(
                    {
                        "law_name": h.get("law_name") or h.get("title") or "",
                        "article_display": h.get("article_display") or "",
                        "relation": "语义相近法条",
                        "text": str(h.get("text") or "")[:260],
                    }
                )
        return {
            "target": f"《{base_doc['law_name']}》{base_doc['article_display']}" if base_doc else law_ref,
            "target_text": str((base_doc or {}).get("text") or "未在本地法条库精确匹配该条号")[:360],
            "graph_related": graph_related,
            "adjacent_neighbors": neighbors,
            "semantic_related": semantic[:3],
        }

    # --- 3. case_retrieval ---
    def _tool_case_retrieval(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        case_type = str(args.get("type") or "全部").strip()
        query = str(args.get("query") or "").strip()
        if not query:
            raise ValueError("缺少参数 query")
        if self.embedder is None:
            raise RuntimeError("检索底座尚未初始化")
        search_q = f"{case_type} {query}" if case_type in {"民事案件", "刑事案件"} else query
        _, _, cb, cd, _ = retrieve_evidence(self.es, self.embedder, search_q, include_dense=True, include_bm25=True, include_cases=True)
        merged = rrf_candidates([], [], cd, 60, case_bm25=cb, query=search_q)[:6]
        seen_cid: set[str] = set()
        items: list[dict[str, Any]] = []
        for m in merged:
            cid = str(m.get("case_id") or m.get("title") or "")
            if cid in seen_cid:
                continue
            seen_cid.add(cid)
            items.append(
                {
                    "case_id": cid,
                    "title": m.get("title") or "",
                    "section": m.get("section") or "",
                    "text": str(m.get("text") or "")[:400],
                }
            )
            if len(items) >= 3:
                break
        return {"case_type": case_type, "query": query, "count": len(items), "cases": items}

    # --- 4. charge_expansion ---
    def _tool_charge_expansion(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        raw = args.get("charges")
        if isinstance(raw, list):
            charge_list = [str(x).strip() for x in raw if str(x).strip()]
        else:
            charge_list = [x.strip() for x in re.split(r"[、,，;；\s]+", str(raw or "")) if x.strip()]
        if not charge_list:
            raise ValueError("缺少参数 charges")

        expanded: list[dict[str, Any]] = []
        for ch in charge_list[:4]:
            canon = ch if ch.endswith("罪") else ch + "罪"
            chapter_name = ""
            same_chapter: list[str] = []
            for chap, members in _CRIME_CHAPTERS.items():
                if canon in members or ch in members:
                    chapter_name = chap
                    same_chapter = [m for m in members if m not in {canon, ch}][:4]
                    break
            cross_chapter = list(_CROSS_CHAPTER_CONFUSABLE.get(canon) or _CROSS_CHAPTER_CONFUSABLE.get(ch) or [])[:4]
            if not same_chapter and not cross_chapter:
                # Fuzzy substring match across taxonomy
                for chap, members in _CRIME_CHAPTERS.items():
                    hits = [m for m in members if any(tok in m for tok in (ch[:2], canon[:2])) and m != canon]
                    if hits:
                        chapter_name = chapter_name or chap
                        same_chapter.extend(hits)
                same_chapter = list(dict.fromkeys(same_chapter))[:4]

            def _with_art(c_name: str) -> dict[str, Any]:
                if c_name in _CRIME_SUBARTICLE_LABELS:
                    return {"charge": c_name, "article": _CRIME_SUBARTICLE_LABELS[c_name]}
                art = self.crime_guard.charge_to_article.get(c_name)
                return {"charge": c_name, "article": f"刑法第{art}条" if art else "待核查"}

            in_art = _CRIME_SUBARTICLE_LABELS.get(canon) or (
                f"刑法第{self.crime_guard.charge_to_article[canon]}条" if canon in self.crime_guard.charge_to_article else "待核查"
            )
            expanded.append(
                {
                    "input_charge": canon,
                    "input_article": in_art,
                    "chapter": chapter_name or "刑法分则",
                    "same_chapter_charges": [_with_art(x) for x in same_chapter],
                    "cross_chapter_confusable": [_with_art(x) for x in cross_chapter],
                }
            )
        return {"expanded": expanded}

    # --- 5. procedure_retrieval ---
    def _tool_procedure_retrieval(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        court_type = str(args.get("court_type") or "民事法庭").strip()
        stage = int(args.get("stage") or 0)
        proc = _PROCEDURES.get(court_type)
        if proc is None:
            raise ValueError(f"不支持的程序类型：{court_type}（可选：民事法庭、刑事法庭、劳动仲裁）")
        if stage == 0:
            return {
                "court_type": court_type,
                "basis": proc["basis"],
                "stages": [{"stage": k, **v} for k, v in proc["stages"].items()],
            }
        st = proc["stages"].get(stage)
        if st is None:
            raise ValueError(f"{court_type} 阶段编号无效（应为 0~{len(proc['stages'])}）")
        return {"court_type": court_type, "basis": proc["basis"], "stages": [{"stage": stage, **st}]}

    # --- 6. template_retrieval ---
    def _tool_template_retrieval(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        ttype = str(args.get("template_type") or "起诉状").strip()
        tpl = _TEMPLATES.get(ttype)
        if tpl is None:
            raise ValueError(f"不支持的文书类型：{ttype}（可选：{', '.join(_TEMPLATES.keys())}）")
        return {
            "template_type": ttype,
            "required_sections": tpl["required_sections"],
            "template": tpl["template"],
            "notes": tpl["notes"],
        }

    # --- 7. plan_generation ---
    def _tool_plan_generation(self, args: dict[str, Any], *, case_memory: dict[str, Any] | None = None) -> dict[str, Any]:
        dtype = str(args.get("document_type") or "起诉状").strip()
        tpl = _TEMPLATES.get(dtype)
        if tpl is None:
            raise ValueError(f"不支持的文书类型：{dtype}（可选：起诉状、答辩状、劳动仲裁申请书、律师函）")
        mem = case_memory or {}
        active_id = str(mem.get("active_case_id") or "")
        active_case = (mem.get("cases") or {}).get(active_id) or {}
        known_facts = dict(active_case.get("facts") or mem.get("entities") or {})
        known_summary = " ".join(f"{k}:{v}" for k, v in known_facts.items())

        checklist = []
        for idx, req in enumerate(tpl["required_facts"], 1):
            # Lightweight check whether current case_memory already covers part of this item
            matched = any(tok in known_summary for tok in re.findall(r"[\u4e00-\u9fff]{2}", req))
            checklist.append(
                {
                    "step": idx,
                    "item": req,
                    "status": "已有部分事实记录（请复核）" if matched and known_facts else "待向当事人收集",
                }
            )
        return {
            "document_type": dtype,
            "known_facts_count": len(known_facts),
            "known_facts": known_facts,
            "collection_plan": checklist,
            "notes": tpl["notes"],
        }

    # --- 8. law_check ---
    def _tool_law_check(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        law_name = str(args.get("law_name") or "").strip()
        if not law_name:
            raise ValueError("缺少参数 law_name")
        if self.exact_index is None:
            raise RuntimeError("精确法条索引未加载")
        hits = self.exact_index.lookup_from_text(law_name, max_hits=2)
        if not hits:
            return {"found": False, "query": law_name, "message": f"未在本地 29,854 条法条库中精确命中「{law_name}」，建议检查法律名称或条号。"}
        doc = hits[0]
        return {
            "found": True,
            "label": f"《{doc['law_name']}》{doc['article_display']}",
            "law_name": doc["law_name"],
            "article_number": doc["article_number"],
            "article_display": doc["article_display"],
            "effective_date": doc.get("effective_date") or "",
            "text": doc.get("body_text") or doc.get("text") or "",
        }

    # --- 9. fact_law_relevance_check ---
    def _tool_fact_law_relevance_check(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        fact = str(args.get("fact") or "").strip()
        law = str(args.get("law") or "").strip()
        if not fact or not law:
            raise ValueError("缺少参数 fact 或 law")
        statute_info = self._tool_law_check({"law_name": law}) if self.exact_index is not None else {"found": False, "text": ""}
        if self.client is None:
            return {
                "applicable": bool(statute_info.get("found")),
                "statute": statute_info.get("label") or law,
                "statute_text": statute_info.get("text") or "",
                "four_elements": "离线模式：已完成条文原文核查，需联网调用模型完成四要件涵摄。",
            }
        sys_p = (
            "你是中国法律四要件适用性核验专家。只输出 JSON，不要输出 Markdown。\n"
            "输出字段：applicable(布尔), confidence(0~100整数), subject_check(主体要件), "
            "conduct_check(行为/事实要件), liability_check(后果/责任要件), missing_facts(字符串数组), conclusion(一句话结论)。"
        )
        user_p = json.dumps(
            {"case_fact": fact, "target_law": statute_info.get("label") or law, "statute_text": statute_info.get("text") or "(未提供原文，请先核实)"},
            ensure_ascii=False,
        )
        res = complete_json(self.client, self.verifier_model, sys_p, user_p, max_tokens=500)
        res.pop("_usage", None)
        return {
            "statute": statute_info.get("label") or law,
            "statute_found": bool(statute_info.get("found")),
            "statute_text": str(statute_info.get("text") or "")[:300],
            "verifier_model": self.verifier_model,
            "verification": res,
        }

    # --- 10. crime_law_consistency_check ---
    def _tool_crime_law_consistency_check(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        crime = str(args.get("crime") or "").strip()
        law = str(args.get("law") or "").strip()
        if not crime or not law:
            raise ValueError("缺少参数 crime 或 law")
        canon_crime = crime if crime.endswith("罪") else crime + "罪"
        expected_art = self.crime_guard.charge_to_article.get(canon_crime) or self.crime_guard.charge_to_article.get(crime)
        given_art = parse_article_number(law)
        if expected_art is None:
            return {
                "consistent": None,
                "crime": canon_crime,
                "given_article": f"刑法第{given_art}条" if given_art else law,
                "message": f"内置高频罪名硬校验表暂未收录「{canon_crime}」，建议结合 law_retrieval 核对刑法分则原文。",
            }
        expected_lbl = _CRIME_SUBARTICLE_LABELS.get(canon_crime, f"刑法第{expected_art}条")
        sub_m = re.search(r"之([一二三四五1-5])", expected_lbl)
        if sub_m:
            req_sub = sub_m.group(1)
            sub_aliases = {req_sub, {"一": "1", "二": "2", "三": "3", "1": "一", "2": "二", "3": "三"}.get(req_sub, req_sub)}
            has_right_sub = any(f"之{s}" in law or f"-{s}" in law for s in sub_aliases)
            consistent = bool(given_art == expected_art and has_right_sub)
        else:
            consistent = bool(given_art is not None and int(given_art) == int(expected_art) and "之" not in law)
        doc = self.exact_index.lookup("刑法", expected_art) if self.exact_index is not None else None
        return {
            "consistent": consistent,
            "crime": canon_crime,
            "given_article": law if "之" in law else (f"刑法第{given_art}条" if given_art else law),
            "expected_article": expected_lbl,
            "message": (
                f"核验通过：「{canon_crime}」与{expected_lbl}一致。"
                if consistent
                else f"核验不通过：「{canon_crime}」与所填条号（{law}）不匹配，正确条号应为《{expected_lbl}》！"
            ),
            "authoritative_text": str((doc or {}).get("text") or "")[:360],
        }

    # --- 11. law_query_rewrite ---
    def _tool_law_query_rewrite(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        query = str(args.get("query") or "").strip()
        context = str(args.get("context") or "").strip()
        if not query:
            raise ValueError("缺少参数 query")
        if self.client is None:
            return {"original_query": query, "rewritten_queries": [query], "blocked": []}
        sys_p = (
            "你是中国法律检索词改写专家。只输出 JSON：{\"standalone_query\": \"保真原问\", \"retrieval_queries\": [\"法言法语检索词1\", \"检索词2\"]}。\n"
            "要求：严禁改变核心法律关系，不要跨部门法瞎扩展，输出 2~3 条精准中国法条检索词。"
        )
        user_p = f"案件背景：{context or '无'}\n原始问题：{query}"
        res = complete_json(self.client, self.analysis_model, sys_p, user_p, max_tokens=300)
        res.pop("_usage", None)
        standalone = str(res.get("standalone_query") or query).strip()
        raw_qs = [str(q).strip() for q in (res.get("retrieval_queries") or []) if str(q).strip()]
        kept, blocked = filter_overreach_queries(standalone, raw_qs)
        return {
            "model": self.analysis_model,
            "original_query": query,
            "standalone_query": standalone,
            "rewritten_queries": kept or [standalone],
            "overreach_blocked": blocked,
        }

    # --- 12. procedure_check ---
    def _tool_procedure_check(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        court_type = str(args.get("court_type") or "民事法庭").strip()
        transcript = str(args.get("transcript") or "").strip()
        proc = _PROCEDURES.get(court_type)
        if proc is None:
            raise ValueError(f"不支持的程序类型：{court_type}")
        if not transcript:
            return {
                "court_type": court_type,
                "mode": "checklist",
                "basis": proc["basis"],
                "required_stages": [{"stage": k, "name": v["name"], "keywords": v["keywords"]} for k, v in proc["stages"].items()],
                "summary": f"已返回「{court_type}」{len(proc['stages'])} 个法定必经阶段核查标准。",
            }
        missing_stages: list[dict[str, Any]] = []
        passed_stages: list[str] = []
        for k, v in proc["stages"].items():
            matched_kw = [kw for kw in v["keywords"] if kw in transcript or any(sub in transcript for sub in (v["name"][:4], kw[:2]))]
            if not matched_kw:
                missing_stages.append({"stage": k, "name": v["name"], "expected_keywords": v["keywords"]})
            else:
                passed_stages.append(v["name"])
        return {
            "court_type": court_type,
            "mode": "audit",
            "basis": proc["basis"],
            "compliant": len(missing_stages) == 0,
            "passed_stages": passed_stages,
            "missing_stages": missing_stages,
            "summary": (
                f"程序核验通过：{court_type}全部 {len(proc['stages'])} 个关键阶段均已覆盖。"
                if not missing_stages
                else f"发现 {len(missing_stages)} 处程序缺漏：建议补齐 {', '.join(x['name'] for x in missing_stages)}。"
            ),
        }

    # --- 13. document_format_check ---
    def _tool_document_format_check(self, args: dict[str, Any], **_: Any) -> dict[str, Any]:
        dtype = str(args.get("document_type") or "起诉状").strip()
        doc = str(args.get("document") or "").strip()
        if not doc:
            raise ValueError("缺少参数 document")
        tpl = _TEMPLATES.get(dtype)
        if tpl is None:
            raise ValueError(f"不支持的文书类型：{dtype}")

        issues: list[str] = []
        # Check legacy prompt artifacts
        for bad in ("原告（自然人）：", "原告（如果是自然人）：", "原告（如果是法人）：", "被告（如果是自然人）：", "被告（如果是法人）："):
            if bad in doc:
                issues.append(f"存在模板提示语「{bad}」，应规范改为“原告：”或“被告：”。")
        # Check required sections
        for sec in tpl["required_sections"]:
            clean_sec = sec.rstrip("：:")
            if clean_sec not in doc:
                issues.append(f"缺少必备栏目：「{clean_sec}」")
        # Check unresolved placeholders
        placeholders = re.findall(r"(?:【[^】]{1,30}】|XXX+|____+)", doc)
        if placeholders:
            issues.append(f"存在 {len(placeholders)} 处未填占位符：{', '.join(placeholders[:5])}")
        # Check natural-person completeness cleanly (fixes LawThinker's `not in or not in` bug!)
        if dtype in {"起诉状", "答辩状", "劳动仲裁申请书"} and "法定代表人" not in doc:
            if not ("男" in doc or "女" in doc):
                issues.append("自然人当事人信息可能缺少性别字段，请核实补充。")
            if not re.search(r"(?:19|20)\d{2}年|\d{17}[\dXx]", doc):
                issues.append("自然人当事人信息建议补充出生年月或身份证号以便法院核验身份。")
        if "此致" not in doc and dtype in {"起诉状", "答辩状", "劳动仲裁申请书"}:
            issues.append("缺少文末受文机关落款（「此致 XX人民法院/仲裁委员会」）。")

        return {
            "document_type": dtype,
            "passed": len(issues) == 0,
            "issue_count": len(issues),
            "issues": issues,
            "summary": "文书格式与必备要素质检通过！" if not issues else f"发现 {len(issues)} 项格式或要素问题，请逐项修订。",
        }

    # --- 14. memory_store ---
    def _tool_memory_store(self, args: dict[str, Any], *, case_memory: dict[str, Any] | None = None) -> dict[str, Any]:
        mtype = str(args.get("memory_type") or "知识存储").strip()
        content = str(args.get("content") or "").strip()
        if not content:
            raise ValueError("缺少参数 content")
        if mtype not in {"知识存储", "上下文存储"}:
            raise ValueError("memory_type 必须为「知识存储」或「上下文存储」")
        return {
            "memory_type": mtype,
            "content": content[:240],
            "persisted": True,
            "message": f"已写入「{mtype}」：{content[:100]}",
        }

    # --- 15. memory_fetch ---
    def _tool_memory_fetch(self, args: dict[str, Any], *, case_memory: dict[str, Any] | None = None) -> dict[str, Any]:
        mtype = str(args.get("memory_type") or "全部").strip()
        mem = case_memory or {}
        active_id = str(mem.get("active_case_id") or "")
        active_case = (mem.get("cases") or {}).get(active_id) or {}
        verified_statutes = list(active_case.get("verified_statutes") or [])
        facts = dict(active_case.get("facts") or mem.get("entities") or {})
        out: dict[str, Any] = {"memory_type": mtype, "active_case_id": active_id or "default"}
        if mtype in {"全部", "知识存储"}:
            out["knowledge_memory"] = verified_statutes
        if mtype in {"全部", "上下文存储"}:
            out["context_memory"] = facts
        return out

    # =====================================================================
    # Zero-Latency Intent-Triggered Auto-Tool Router for Live Chat Pipeline
    # =====================================================================
    def auto_route_contextual_tools(
        self,
        question: str,
        *,
        case_memory: dict[str, Any] | None = None,
    ) -> tuple[list[str], dict[str, Any]]:
        """Automatically invoke deterministic domain tools (charge_expansion / procedure_retrieval / plan_generation)
        when the user's question matches criminal charge distinction, procedural stages, or pleading drafting.
        Zero LLM latency, bridges the 15-tool registry directly into live `_run_query`.
        """
        q = str(question or "")
        invoked: list[str] = []
        outputs: dict[str, Any] = {}

        # 1. Confusable Criminal Charge Expansion
        detected_charges, _ = self.crime_guard.detect_and_verify(q)
        if detected_charges and any(k in q for k in ("区别", "区分", "还是", "构成什么罪", "定什么罪", "属于什么罪", "认定")):
            res = self.execute("charge_expansion", {"charges": [c["charge"] for c in detected_charges[:2]]})
            if res.get("ok"):
                invoked.append("charge_expansion")
                outputs["charge_expansion"] = res["result"]["expanded"]

        # 2. Judicial / Arbitration Procedure Retrieval
        if any(k in q for k in ("庭审流程", "开庭流程", "怎么开庭", "仲裁流程", "怎么申请劳动仲裁", "诉讼流程", "审判流程")):
            if "劳动" in q or "仲裁" in q:
                ctype = "劳动仲裁"
            elif any(k in q for k in ("刑事", "公诉", "辩护", "罪")):
                ctype = "刑事法庭"
            else:
                ctype = "民事法庭"
            res = self.execute("procedure_retrieval", {"court_type": ctype, "stage": 0})
            if res.get("ok"):
                invoked.append("procedure_retrieval")
                outputs["procedure_guide"] = {
                    "court_type": ctype,
                    "basis": res["result"]["basis"],
                    "stages": [f"{s['stage']}.{s['name']}" for s in res["result"]["stages"]],
                }

        # 3. Document Drafting Collection Plan
        for dtype, kw in (("劳动仲裁申请书", "仲裁申请书"), ("答辩状", "答辩状"), ("起诉状", "起诉状"), ("律师函", "律师函")):
            if kw in q:
                res = self.execute("plan_generation", {"document_type": dtype}, case_memory=case_memory)
                if res.get("ok"):
                    invoked.append("plan_generation")
                    outputs["drafting_plan"] = {
                        "document_type": dtype,
                        "pending_items": [x["item"] for x in res["result"]["collection_plan"] if "待" in x["status"]],
                    }
                break

        return invoked, outputs
