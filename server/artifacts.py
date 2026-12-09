"""Pure-Python OOXML (.docx) legal deliverable generator with yellow missing-field markers.

Generates standards-compliant Word documents (``evidence_list``,
``labor_arbitration``, ``civil_complaint``, ``lawyer_letter``) from confirmed
case facts. Missing fields are explicitly tagged as ``【待补：...】`` and rendered
with Word yellow highlight (``<w:highlight w:val="yellow"/>``) so users can
review and fill gaps before filing or sending.
"""

from __future__ import annotations

import io
import re
import zipfile
from datetime import date
from typing import Any
from xml.sax.saxutils import escape as xml_escape


ARTIFACT_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "evidence_list",
        "name": "证据清单",
        "filename": "证据清单.docx",
        "description": "按证明目的整理已有证据与待补证据，含编号、来源与状态表格。",
        "recommended_fields": ["当事人姓名", "对方名称", "争议焦点", "入职时间", "月工资"],
    },
    {
        "id": "labor_arbitration",
        "name": "劳动仲裁申请书",
        "filename": "劳动争议仲裁申请书.docx",
        "description": "依据确认的劳动关系事实生成仲裁请求、事实与理由草稿。",
        "recommended_fields": [
            "劳动者姓名", "身份证号", "联系电话", "住址",
            "用人单位名称", "法定代表人", "单位地址",
            "入职时间", "离职时间", "月工资", "劳动合同", "解除方式", "解除理由", "仲裁请求金额", "仲裁委员会名称",
        ],
    },
    {
        "id": "civil_complaint",
        "name": "民事起诉状",
        "filename": "民事起诉状.docx",
        "description": "适用于民间借贷、房屋租赁、侵权赔偿等民事纠纷起诉草稿。",
        "recommended_fields": [
            "原告姓名", "原告身份证号", "原告联系电话", "原告住址",
            "被告名称", "被告联系电话", "被告住址",
            "争议焦点", "诉讼请求金额", "事实经过", "管辖法院名称",
        ],
    },
    {
        "id": "lawyer_letter",
        "name": "律师函 / 催告函",
        "filename": "律师函_催告函.docx",
        "description": "用于正式书面催告履行义务、固定时效中断证据的函件草稿。",
        "recommended_fields": [
            "致送对象名称", "致送对象地址", "委托人/发函人姓名", "发函人联系电话",
            "争议焦点", "主张金额", "履行期限天数", "收款账号说明",
        ],
    },
]

_PLACEHOLDER_RE = re.compile(r"(【待补：[^】]+】)")

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "劳动者姓名": ("劳动者姓名", "当事人姓名", "申请人姓名", "姓名", "原告姓名"),
    "原告姓名": ("原告姓名", "当事人姓名", "姓名", "申请人姓名", "劳动者姓名"),
    "当事人姓名": ("当事人姓名", "姓名", "劳动者姓名", "原告姓名", "申请人姓名"),
    "委托人/发函人姓名": ("委托人/发函人姓名", "当事人姓名", "姓名", "原告姓名", "劳动者姓名"),
    "用人单位名称": ("用人单位名称", "用人单位", "公司名称", "单位名称", "被申请人名称", "被告名称", "对方名称"),
    "被告名称": ("被告名称", "对方名称", "公司名称", "单位名称", "用人单位名称"),
    "对方名称": ("对方名称", "被告名称", "用人单位名称", "公司名称", "单位名称"),
    "致送对象名称": ("致送对象名称", "对方名称", "被告名称", "用人单位名称", "公司名称", "单位名称"),
    "联系电话": ("联系电话", "手机号", "原告联系电话", "发函人联系电话"),
    "原告联系电话": ("原告联系电话", "联系电话", "手机号"),
    "发函人联系电话": ("发函人联系电话", "联系电话", "手机号"),
    "身份证号": ("身份证号", "原告身份证号"),
    "原告身份证号": ("原告身份证号", "身份证号"),
    "住址": ("住址", "原告住址", "联系地址", "送达地址", "工作地点"),
    "原告住址": ("原告住址", "住址", "联系地址", "送达地址"),
    "月工资": ("月工资", "月薪", "工资", "平均工资"),
    "仲裁请求金额": ("仲裁请求金额", "主张金额", "诉讼请求金额", "欠薪金额", "赔偿金额"),
    "诉讼请求金额": ("诉讼请求金额", "主张金额", "借款本金", "赔偿金额", "押金金额"),
    "主张金额": ("主张金额", "诉讼请求金额", "仲裁请求金额", "借款本金", "欠薪金额", "押金金额"),
}


def _collect_facts(
    case_memory: dict[str, Any] | None,
    overrides: dict[str, Any] | None,
    *,
    confirmed_only: bool = False,
) -> tuple[dict[str, str], dict[str, Any]]:
    memory = case_memory or {}
    active_id = str(memory.get("active_case_id") or "")
    cases = memory.get("cases") if isinstance(memory.get("cases"), dict) else {}
    active_case = cases.get(active_id) if active_id and isinstance(cases.get(active_id), dict) else {}
    raw_facts = active_case.get("facts") if isinstance(active_case.get("facts"), dict) else memory.get("entities") or {}
    provenance = active_case.get("fact_provenance") if isinstance(active_case.get("fact_provenance"), dict) else {}

    merged: dict[str, str] = {}
    if isinstance(raw_facts, dict):
        for k, v in raw_facts.items():
            if confirmed_only and (provenance.get(k) or {}).get("source") != "user_confirmed":
                continue
            text = v.strip() if isinstance(v, str) else (str(v).strip() if v not in (None, "", [], {}) else "")
            if text:
                merged[str(k).strip()] = text

    for k, v in (overrides or {}).items():
        text = v.strip() if isinstance(v, str) else (str(v).strip() if v not in (None, "", [], {}) else "")
        if text:
            merged[str(k).strip()] = text

    return merged, active_case


class _FieldResolver:
    def __init__(self, facts: dict[str, str]) -> None:
        self.facts = facts
        self.missing: list[str] = []
        self.filled: dict[str, str] = {}

    def get(self, label: str, *, default: str = "") -> str:
        candidates = _FIELD_ALIASES.get(label, (label,))
        for key in candidates:
            val = self.facts.get(key)
            if val:
                self.filled[label] = val
                return val
        if default:
            self.filled[label] = default
            return default
        if label not in self.missing:
            self.missing.append(label)
        return f"【待补：{label}】"


def _build_document_model(
    template_id: str,
    *,
    case_memory: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
    evidence_matrix: list[dict[str, Any]] | None = None,
    law_citations: list[str] | None = None,
    confirmed_only: bool = False,
) -> dict[str, Any]:
    facts, active_case = _collect_facts(case_memory, overrides, confirmed_only=confirmed_only)
    resolver = _FieldResolver(facts)
    today_str = date.today().strftime("%Y年%m月%d日")
    summary_text = str(active_case.get("summary") or "").strip()
    issues = [str(x).strip() for x in (active_case.get("legal_issues") or []) if str(x).strip()]
    proof_gaps = [str(x).strip() for x in (active_case.get("proof_gaps") or []) if str(x).strip()]
    laws_line = "、".join(law_citations[:5]) if law_citations else "相关现行有效法律法规（提交前请核对具体条文号）"

    blocks: list[dict[str, Any]] = []

    if template_id == "evidence_list":
        title = "证 据 清 单"
        party = resolver.get("当事人姓名")
        opponent = resolver.get("对方名称")
        dispute = resolver.get("争议焦点", default="、".join(issues[:3]) if issues else "")
        blocks.append({"type": "heading", "text": title})
        blocks.append({"type": "paragraph", "text": f"提交人：{party}    相对方：{opponent}    案由/争议焦点：{dispute}"})
        blocks.append({"type": "paragraph", "text": "说明：标黄项为尚未确认或缺失的证据/信息，请在提交仲裁委或法院前补充完整并逐页编号装订。"})

        table_rows: list[list[str]] = [["序号", "证据名称", "证据形式/来源", "拟证明目的", "准备状态"]]
        idx = 1
        for k, v in facts.items():
            table_rows.append([str(idx), f"关于“{k}”的证明材料", "【待补：原件/复印件/电子存证】", f"证明“{k}”为：{v}", "已陈述（待核验原件）"])
            idx += 1
        for row in (evidence_matrix or [])[:8]:
            needed = str(row.get("needed") or "").strip()
            element = str(row.get("element") or "").strip()
            status = str(row.get("status") or "待证").strip()
            if needed or element:
                table_rows.append([str(idx), needed or f"【待补：{element}相关凭证】", "【待补：材料来源】", f"证明要件：{element}", status])
                idx += 1
        for gap in proof_gaps[:6]:
            table_rows.append([str(idx), f"【待补：{gap}】", "【待补：收集渠道】", f"补齐待证事实：{gap}", "缺失/待补"])
            idx += 1
        if idx == 1:
            table_rows.append(["1", "【待补：核心合同/协议/借条】", "【待补：原件/电子版】", "证明双方基础法律关系成立", "待补"])
            table_rows.append(["2", "【待补：银行转账/工资流水/聊天记录】", "【待补：银行盖章流水/原始载体】", "证明履行、欠款或侵权违约事实", "待补"])
        blocks.append({"type": "table", "rows": table_rows})
        blocks.append({"type": "paragraph", "text": f"提交人签章：{party}        日期：{today_str}", "align": "right"})

    elif template_id == "labor_arbitration":
        title = "劳动争议仲裁申请书"
        worker = resolver.get("劳动者姓名")
        id_no = resolver.get("身份证号")
        phone = resolver.get("联系电话")
        addr = resolver.get("住址")
        company = resolver.get("用人单位名称")
        legal_rep = resolver.get("法定代表人")
        comp_addr = resolver.get("单位地址")
        hire_date = resolver.get("入职时间")
        leave_date = resolver.get("离职时间")
        wage = resolver.get("月工资")
        contract = resolver.get("劳动合同")
        term_mode = resolver.get("解除方式")
        term_reason = resolver.get("解除理由")
        claim_amt = resolver.get("仲裁请求金额")
        arb_comm = resolver.get("仲裁委员会名称")

        blocks.extend([
            {"type": "heading", "text": title},
            {"type": "subheading", "text": "一、当事人信息"},
            {"type": "paragraph", "text": f"申请人（劳动者）：{worker}，公民身份号码：{id_no}，联系电话：{phone}，住址：{addr}。"},
            {"type": "paragraph", "text": f"被申请人（用人单位）：{company}，法定代表人：{legal_rep}，住所地：{comp_addr}。"},
            {"type": "subheading", "text": "二、仲裁请求"},
            {"type": "paragraph", "text": f"1. 请求裁决被申请人向申请人支付拖欠工资/经济补偿金/违法解除赔偿金合计人民币 {claim_amt}（具体明细见后附测算表）；"},
            {"type": "paragraph", "text": "2. 请求裁决被申请人依法为申请人出具解除或终止劳动合同证明，并办理档案和社会保险关系转移手续；"},
            {"type": "paragraph", "text": "3. 【待补：如有未签书面劳动合同二倍工资差额、加班费或未休年休假工资，请在此补充具体金额与起止期间】。"},
            {"type": "subheading", "text": "三、事实与理由"},
            {"type": "paragraph", "text": f"申请人于 {hire_date} 入职被申请人处工作，月工资标准为 {wage}，书面劳动合同签订情况为：{contract}。"},
            {"type": "paragraph", "text": f"至 {leave_date}，双方劳动关系发生变动，解除/终止方式为：{term_mode}，涉及理由为：{term_reason}。{summary_text}"},
            {"type": "paragraph", "text": f"申请人认为，被申请人的上述行为侵害了申请人的合法劳动权益。依据 {laws_line} 及《劳动争议调解仲裁法》相关规定，特向贵委提起劳动仲裁，请求依法支持申请人的全部仲裁请求。"},
            {"type": "paragraph", "text": f"此致\n{arb_comm}"},
            {"type": "paragraph", "text": f"申请人（签字）：{worker}\n日期：{today_str}", "align": "right"},
        ])

    elif template_id == "civil_complaint":
        title = "民 事 起 诉 状"
        plaintiff = resolver.get("原告姓名")
        p_id = resolver.get("原告身份证号")
        p_phone = resolver.get("原告联系电话")
        p_addr = resolver.get("原告住址")
        defendant = resolver.get("被告名称")
        d_phone = resolver.get("被告联系电话")
        d_addr = resolver.get("被告住址")
        dispute = resolver.get("争议焦点", default="、".join(issues[:3]) if issues else "")
        claim_amt = resolver.get("诉讼请求金额")
        fact_story = resolver.get("事实经过", default=summary_text)
        court = resolver.get("管辖法院名称")

        blocks.extend([
            {"type": "heading", "text": title},
            {"type": "subheading", "text": "一、当事人信息"},
            {"type": "paragraph", "text": f"原告：{plaintiff}，公民身份号码：{p_id}，联系电话：{p_phone}，住址：{p_addr}。"},
            {"type": "paragraph", "text": f"被告：{defendant}，联系电话：{d_phone}，住所地/住址：{d_addr}。"},
            {"type": "subheading", "text": "二、诉讼请求"},
            {"type": "paragraph", "text": f"1. 判令被告向原告支付/赔偿款项人民币 {claim_amt}；"},
            {"type": "paragraph", "text": "2. 【待补：如需主张逾期利息、违约金或解除合同，请补充起算日、利率标准及具体计算方式】；"},
            {"type": "paragraph", "text": "3. 判令本案全部诉讼费用由被告承担。"},
            {"type": "subheading", "text": "三、事实与理由"},
            {"type": "paragraph", "text": f"本案核心争议焦点为：{dispute}。具体事实经过如下：{fact_story}"},
            {"type": "paragraph", "text": f"原告认为，被告的行为已构成违约/侵权并造成原告合法权益受损。依据 {laws_line} 及《中华人民共和国民事诉讼法》之规定，现特向贵院提起民事诉讼，望判如所请。"},
            {"type": "paragraph", "text": f"此致\n{court}"},
            {"type": "paragraph", "text": f"具状人（签字）：{plaintiff}\n日期：{today_str}", "align": "right"},
        ])

    elif template_id == "lawyer_letter":
        title = "正式催告函 / 律师函（草稿）"
        recipient = resolver.get("致送对象名称")
        rec_addr = resolver.get("致送对象地址")
        sender = resolver.get("委托人/发函人姓名")
        s_phone = resolver.get("发函人联系电话")
        dispute = resolver.get("争议焦点", default="、".join(issues[:3]) if issues else "")
        claim_amt = resolver.get("主张金额")
        deadline_days = resolver.get("履行期限天数", default="7")
        account_info = resolver.get("收款账号说明")

        blocks.extend([
            {"type": "heading", "text": title},
            {"type": "paragraph", "text": f"致：{recipient}（地址：{rec_addr}）"},
            {"type": "subheading", "text": "一、事实背景"},
            {"type": "paragraph", "text": f"发函人 {sender} 就与贵方之间的“{dispute}”事宜正式致函。{summary_text or '【待补：简要补充签约、履行、欠款或违约时间节点】'}"},
            {"type": "subheading", "text": "二、法律分析与正式要求"},
            {"type": "paragraph", "text": f"依据 {laws_line} 及双方约定，贵方负有及时履行义务/支付款项之法律责任。现正式催告贵方："},
            {"type": "paragraph", "text": f"1. 请贵方于收到本函之日起 {deadline_days} 日内，向指定账户支付应付款项人民币 {claim_amt}（收款信息：{account_info}）；"},
            {"type": "paragraph", "text": f"2. 如贵方对金额或履行方式有协商意愿，请于上述期限内联系 {sender}（电话：{s_phone}）书面确认履行方案。"},
            {"type": "subheading", "text": "三、保留权利声明"},
            {"type": "paragraph", "text": "如贵方逾期仍未履行上述义务，发函人将依法采取包括但不限于提起劳动仲裁、民事诉讼、申请财产保全及主张逾期利息/违约金在内的一切合法救济措施，由此产生的诉讼费、保全费及信用风险均由贵方承担。本函亦作为主张权利及中断诉讼/仲裁时效之正式书面凭证。"},
            {"type": "paragraph", "text": f"发函人/受托人：{sender}\n日期：{today_str}", "align": "right"},
        ])
    else:
        raise ValueError(f"不支持的文书模板：{template_id}")

    blocks.append({
        "type": "disclaimer",
        "text": "风险提示：本文书为基于已录入案情事实自动生成的草稿，标黄项【待补：…】须由当事人核对补齐，正式提交前请核验管辖、时效、金额计算及原件证据，必要时咨询执业律师。",
    })

    # Collect any inline 【待补：...】 markers that appeared in boilerplate too
    plain_lines: list[str] = []
    all_missing = list(resolver.missing)
    for block in blocks:
        if block["type"] == "table":
            for row in block["rows"]:
                line = " | ".join(row)
                plain_lines.append(line)
                for m in _PLACEHOLDER_RE.findall(line):
                    label = m[4:-1]
                    if label not in all_missing:
                        all_missing.append(label)
        else:
            txt = block["text"]
            plain_lines.append(txt)
            for m in _PLACEHOLDER_RE.findall(txt):
                label = m[4:-1]
                if label not in all_missing:
                    all_missing.append(label)

    meta = next((item for item in ARTIFACT_TEMPLATES if item["id"] == template_id), {"filename": f"{template_id}.docx", "name": title})
    return {
        "template_id": template_id,
        "title": title,
        "filename": meta["filename"],
        "blocks": blocks,
        "filled_fields": resolver.filled,
        "missing_fields": all_missing,
        "plain_text": "\n\n".join(plain_lines),
    }


def _runs_xml(text: str, *, bold: bool = False, size_half_pt: int = 24, color: str = "202C40", italic: bool = False) -> str:
    parts = _PLACEHOLDER_RE.split(text)
    out: list[str] = []
    for part in parts:
        if not part:
            continue
        is_missing = bool(_PLACEHOLDER_RE.fullmatch(part))
        rpr_bits = [
            '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="仿宋"/>',
            f'<w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/>',
            f'<w:color w:val="{"9A3412" if is_missing else color}"/>',
        ]
        if bold or is_missing:
            rpr_bits.append("<w:b/>")
        if italic:
            rpr_bits.append("<w:i/>")
        if is_missing:
            rpr_bits.append('<w:highlight w:val="yellow"/>')
        rpr = f"<w:rPr>{''.join(rpr_bits)}</w:rPr>"
        lines = part.split("\n")
        for idx, seg in enumerate(lines):
            if idx > 0:
                out.append("<w:r><w:br/></w:r>")
            if seg:
                out.append(f'<w:r>{rpr}<w:t xml:space="preserve">{xml_escape(seg)}</w:t></w:r>')
    return "".join(out)


def _paragraph_xml(
    text: str,
    *,
    bold: bool = False,
    size_half_pt: int = 24,
    align: str = "left",
    space_before: int = 80,
    space_after: int = 120,
    color: str = "202C40",
    italic: bool = False,
) -> str:
    jc = {"center": "center", "right": "right", "both": "both"}.get(align, "left")
    ppr = (
        f'<w:pPr><w:jc w:val="{jc}"/>'
        f'<w:spacing w:before="{space_before}" w:after="{space_after}" w:line="360" w:lineRule="auto"/></w:pPr>'
    )
    return f"<w:p>{ppr}{_runs_xml(text, bold=bold, size_half_pt=size_half_pt, color=color, italic=italic)}</w:p>"


def _table_xml(rows: list[list[str]]) -> str:
    tbl_pr = (
        "<w:tblPr>"
        '<w:tblW w:w="9000" w:type="dxa"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
        '<w:left w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
        '<w:right w:val="single" w:sz="6" w:space="0" w:color="94A3B8"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        "</w:tblBorders>"
        "</w:tblPr>"
    )
    row_xmls: list[str] = []
    for r_idx, row in enumerate(rows):
        is_header = r_idx == 0
        cells: list[str] = []
        for cell_text in row:
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="EDF2F8"/>' if is_header else ""
            tc_pr = f"<w:tcPr>{shd}<w:tcMar><w:top w:w='80' w:type='dxa'/><w:bottom w:w='80' w:type='dxa'/><w:left w:w='100' w:type='dxa'/><w:right w:w='100' w:type='dxa'/></w:tcMar></w:tcPr>"
            p = _paragraph_xml(cell_text, bold=is_header, size_half_pt=20, space_before=40, space_after=40)
            cells.append(f"<w:tc>{tc_pr}{p}</w:tc>")
        row_xmls.append(f"<w:tr>{''.join(cells)}</w:tr>")
    return f"<w:tbl>{tbl_pr}{''.join(row_xmls)}</w:tbl>"


def render_docx_bytes(doc_model: dict[str, Any]) -> bytes:
    """Serialize a structured document model into a valid OOXML .docx binary."""
    body_parts: list[str] = []
    for block in doc_model["blocks"]:
        btype = block["type"]
        if btype == "heading":
            body_parts.append(_paragraph_xml(block["text"], bold=True, size_half_pt=36, align="center", space_before=120, space_after=240, color="182E51"))
        elif btype == "subheading":
            body_parts.append(_paragraph_xml(block["text"], bold=True, size_half_pt=28, align="left", space_before=180, space_after=100, color="233E68"))
        elif btype == "table":
            body_parts.append(_table_xml(block["rows"]))
        elif btype == "disclaimer":
            body_parts.append(_paragraph_xml(block["text"], size_half_pt=19, align="left", space_before=240, space_after=80, color="6C788B", italic=True))
        else:
            body_parts.append(_paragraph_xml(block["text"], size_half_pt=24, align=block.get("align", "left")))

    sect_pr = '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/></w:sectPr>'
    document_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{''.join(body_parts)}{sect_pr}</w:body>"
        "</w:document>"
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
        "</Types>"
    )
    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    doc_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>'
        "</w:styles>"
    )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
        zf.writestr("word/styles.xml", styles_xml)
        zf.writestr("word/document.xml", document_xml)
    return buffer.getvalue()


def preview_legal_artifact(
    template_id: str,
    *,
    case_memory: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
    evidence_matrix: list[dict[str, Any]] | None = None,
    law_citations: list[str] | None = None,
    confirmed_only: bool = False,
) -> dict[str, Any]:
    return _build_document_model(
        template_id,
        case_memory=case_memory,
        overrides=overrides,
        evidence_matrix=evidence_matrix,
        law_citations=law_citations,
        confirmed_only=confirmed_only,
    )


def generate_legal_docx(
    template_id: str,
    *,
    case_memory: dict[str, Any] | None = None,
    overrides: dict[str, Any] | None = None,
    evidence_matrix: list[dict[str, Any]] | None = None,
    law_citations: list[str] | None = None,
    confirmed_only: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    model = _build_document_model(
        template_id,
        case_memory=case_memory,
        overrides=overrides,
        evidence_matrix=evidence_matrix,
        law_citations=law_citations,
        confirmed_only=confirmed_only,
    )
    return render_docx_bytes(model), model
