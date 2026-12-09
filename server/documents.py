"""Multimodal evidence parsing (PDF/DOCX/Image OCR) and Contract Risk Review.

All cloud calls (Vision OCR, LLM fact extraction, contract risk review) mask
PII through ``ConsultationMask`` before leaving the local host and restore
placeholders only for the authorized local response. Extracted facts are always
returned as ``proposed_facts`` and require explicit user confirmation before
entering durable ``case_memory``.
"""

from __future__ import annotations

import base64
import difflib
import io
import json
import os
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path
from typing import Any

from server.pipeline import complete_json
from server.privacy import ConsultationMask


MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))  # 10 MB
MAX_PDF_PAGES = int(os.getenv("MAX_PDF_PAGES", "30"))
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg", ".webp"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}

_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_CLAUSE_HEADING_RE = re.compile(
    r"^(?:第[零一二三四五六七八九十百千0-9]+[条款章节]\s*|[一二三四五六七八九十]+[、.．]\s*|\d+[.、．]\s*|\(\d+\)\s*|（[一二三四五六七八九十0-9]+）\s*)"
)

_EXTRACTION_PROMPT = """你是中国法律证据材料结构化抽取助手。只输出 JSON。
输入是一份用户上传的法律材料（如合同、借条、辞退通知书、工资条、聊天记录 OCR 文本）。
请识别材料类型，并仅抽取材料中明确记载的客观事实，严禁编造或推测。
输出固定字段：
- document_type: 材料类型（如“劳动合同”“解除劳动合同通知书”“借条/欠条”“租赁合同”“微信聊天记录”“转账凭证”“其他”）
- summary: 120字以内的客观内容摘要
- proposed_facts: 数组，最多12项，每项含 field（优先使用标准键如 入职时间、离职时间、月工资、劳动合同、解除方式、解除理由、工作地点、借款本金、约定利率、借款日期、还款日期、押金金额、月租金、争议焦点）、value（明确值）、source_excerpt（原文不超过80字的依据片段）、confidence（高/中/低）
- risk_signals: 数组，最多5条材料中初步可见的法律风险或证据瑕疵提示。"""

_CONTRACT_REVIEW_PROMPT = """你是资深中国执业律师兼合同风控审查器。只输出 JSON。
输入是已按条款编号切分并完成脱敏的合同文本，以及与合同相关的参考法条。
请逐条排查潜在法律风险（如违法条款、显失公平、权利义务失衡、违约责任模糊、解除权不对等、管辖不利、竞业限制补偿缺失、试用期超限、押金/扣款不合法等）。
输出固定字段：
- contract_type: 合同类型
- overall_risk: high / medium / low
- executive_summary: 150字以内的总体风控评估
- clause_reviews: 数组，只返回存在风险或需重点关注的条款（最多15项），每项含：
  - clause_index: 对应输入 clauses 中的 index（整数）
  - risk_level: high / medium / low
  - risk_title: 简短风险标题（如“试用期超法定上限”）
  - issue: 具体风险说明
  - legal_basis: 明确法条依据（优先依据给定参考法条；无对应法条时写明需进一步核对具体条款）
  - suggested_clause: 可直接替换原文的规范修改条款（保留原有占位符如【单位名称1】）
  - negotiation_tip: 谈判/修改建议。"""

# Deterministic baseline contract risk rules (run locally and also augment/fallback LLM review)
_CONTRACT_RULES: list[dict[str, Any]] = [
    {
        "id": "unlawful_probation",
        "pattern": re.compile(r"试用期.{0,20}(?:[789十]|1[0-2])\s*个月|试用期[^。；;\n]{0,20}不(?:予)?缴纳社保|试用期[^。；;\n]{0,15}无工资"),
        "risk_level": "high",
        "risk_title": "试用期期限或待遇涉嫌违法",
        "issue": "《劳动合同法》规定试用期最长不得超过6个月，且试用期包含在劳动合同期限内，依法必须缴纳社会保险并支付不低于法定标准的工资。",
        "legal_basis": "《中华人民共和国劳动合同法》第19条、第20条；《社会保险法》第58条",
        "suggest": lambda orig: re.sub(
            r"试用期[^。；;\n]*",
            "试用期期限严格依据《劳动合同法》第19条确定（最长不超过6个月），试用期工资不低于本合同约定工资的80%且不低于当地最低工资标准，用人单位自用工之日起30日内依法办理社会保险登记并足额缴纳社保",
            orig,
            count=1,
        ),
        "tip": "要求明确合同总期限并按法定上限调整试用期，删除“试用期不缴社保”等无效免责表述。",
    },
    {
        "id": "waive_social_security",
        "pattern": re.compile(r"(?:自愿放弃|不缴纳|无需缴纳|折现|补贴代替).{0,12}(?:社保|社会保险|五险)"),
        "risk_level": "high",
        "risk_title": "放弃或折现社保条款无效且风险极高",
        "issue": "缴纳社会保险是用人单位与劳动者的法定义务，约定“自愿放弃社保”或以补贴代替社保的条款依法无效；劳动者仍可据此被迫解除合同并主张经济补偿。",
        "legal_basis": "《中华人民共和国社会保险法》第58条、第60条；《劳动合同法》第38条、第46条",
        "suggest": lambda orig: "甲乙双方依法参加社会保险，甲方自用工之日起三十日内为乙方办理社会保险登记，并按法定基数和比例按月足额代扣代缴社会保险费。",
        "tip": "该条款对双方均存在重大合规与工伤赔付风险，必须改为依法足额参保。",
    },
    {
        "id": "unilateral_termination",
        "pattern": re.compile(r"(?:甲方|公司|出租方|平台).{0,18}(?:随时|任意|单方无条件|无需理由|有权随时).{0,10}(?:解除|终止|辞退|清退|调整岗位|降薪)"),
        "risk_level": "high",
        "risk_title": "单方任意解除/调岗降薪条款权利失衡",
        "issue": "赋予一方无条件单方解除合同、任意调岗或单方降薪的条款，在劳动合同中涉嫌违法解除，在民商事格式合同中可能被认定为不合理免除己方责任或限制对方主要权利。",
        "legal_basis": "《中华人民共和国民法典》第497条、第562条；《劳动合同法》第35条、第39条、第40条",
        "suggest": lambda orig: "任何一方变更合同核心条款或解除本合同的，应当基于法定事由或经双方书面协商一致，并提前30日书面通知对方；单方无正当理由解除的，应依法承担违约或赔偿责任。",
        "tip": "补充明确的触发条件、书面通知期以及双向对等的解除权和违约责任。",
    },
    {
        "id": "non_compete_no_pay",
        "pattern": re.compile(r"竞业限制(?![^。；;\n]{0,80}(?:经济补偿|补偿金|补偿标准))"),
        "risk_level": "high",
        "risk_title": "竞业限制未明确约定经济补偿或范围过宽",
        "issue": "约定离职后竞业限制义务但未明确按月支付经济补偿标准、期限（最长不得超过2年）及竞业范围的，极易引发履行争议。",
        "legal_basis": "《中华人民共和国劳动合同法》第23条、第24条；《最高法劳动争议司法解释（一）》第36条",
        "suggest": lambda orig: orig.rstrip("。；; ") + "。竞业限制期限不超过离职后2年，且甲方须在竞业限制期限内按月向乙方支付不低于离职前12个月平均工资30%（且不低于当地最低工资标准）的经济补偿；未按月支付满3个月的，乙方有权解除竞业限制约定。",
        "tip": "明确适用人员范围、竞业企业清单、期限上限及按月支付的经济补偿比例。",
    },
    {
        "id": "blanket_exemption",
        "pattern": re.compile(r"(?:概不负责|不承担任何责任|免除一切责任|最终解释权归.{0,10}所有|一经售出概不退换)"),
        "risk_level": "high",
        "risk_title": "格式条款免责/最终解释权涉嫌无效",
        "issue": "免除造成对方人身损害责任、因故意或重大过失造成财产损失责任，或排除对方主要权利的格式条款依法无效。",
        "legal_basis": "《中华人民共和国民法典》第496条、第497条、第506条；《消费者权益保护法》第26条",
        "suggest": lambda orig: "双方均应按照诚实信用原则履行本合同；因一方违约、故意或重大过失造成对方人身或财产损害的，责任方应当依法承担赔偿责任。合同条款发生理解分歧时，依照《民法典》格式条款解释规则处理。",
        "tip": "删除“概不负责”“最终解释权”等无效霸王措辞，改为清晰的过错责任划分。",
    },
    {
        "id": "excessive_penalty",
        "pattern": re.compile(r"违约金.{0,25}(?:[3-9]\d%|100%|双倍|三倍|五倍|十倍|扣除全部押金|没收全部)"),
        "risk_level": "medium",
        "risk_title": "违约金/没收押金比例可能过高",
        "issue": "约定的违约金过分高于造成损失（通常超过实际损失30%）的，当事人可以请求法院或仲裁机构适当减少；动辄没收全部押金缺乏比例原则。",
        "legal_basis": "《中华人民共和国民法典》第585条",
        "suggest": lambda orig: "任一方违约的，应赔偿守约方因此遭受的直接实际损失；约定违约金不超过合同总价款（或剩余租金）的20%，押金仅可用于抵扣经双方核对确认的实际欠费或损坏赔偿，余额应于交接后7日内退还。",
        "tip": "将违约金设定在合理区间（如 10%–20%），并明确押金扣减须提供凭证和结算清单。",
    },
    {
        "id": "auto_renewal_or_jurisdiction",
        "pattern": re.compile(r"(?:自动续期|自动续费|默认续约)|(?:只能|仅限|专属).{0,12}(?:甲方所在地|本公司所在地).{0,8}(?:法院|仲裁)"),
        "risk_level": "medium",
        "risk_title": "自动续期或单方偏向管辖条款需关注",
        "issue": "未设置提前提醒和便捷取消机制的自动续期条款容易产生隐性费用；约定由对方所在地法院管辖会显著抬高异地维权成本。",
        "legal_basis": "《中华人民共和国民法典》第496条；《民事诉讼法》第35条",
        "suggest": lambda orig: "本合同期满前15日双方以书面方式确认是否续约，未经书面确认不自动续期；因本合同发生争议协商不成的，可向合同履行地或被告住所地有管辖权的人民法院提起诉讼。",
        "tip": "取消默示自动续费，或争取约定“合同履行地 / 原告住所地”管辖。",
    },
]


def _validate_upload(filename: str, raw_bytes: bytes) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError(f"不支持的文件类型：{ext or '未知'}。仅支持 {', '.join(sorted(ALLOWED_EXTENSIONS))}")
    if not raw_bytes:
        raise ValueError("上传文件内容为空")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise ValueError(f"文件超过大小上限（{MAX_UPLOAD_BYTES // (1024 * 1024)} MB）")
    if ext == ".pdf" and not raw_bytes.startswith(b"%PDF"):
        raise ValueError("PDF 文件头无效，请确认文件未损坏")
    if ext == ".png" and not raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("PNG 图片文件头无效")
    if ext in {".jpg", ".jpeg"} and not raw_bytes.startswith(b"\xff\xd8"):
        raise ValueError("JPEG 图片文件头无效")
    if ext == ".webp" and not (raw_bytes.startswith(b"RIFF") and b"WEBP" in raw_bytes[:16]):
        raise ValueError("WEBP 图片文件头无效")
    return ext


def _extract_docx_text(raw_bytes: bytes) -> tuple[str, int]:
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise ValueError("DOCX 文件缺少 word/document.xml")
            xml_bytes = zf.read("word/document.xml")
    except zipfile.BadZipFile as exc:
        raise ValueError("DOCX 文件损坏，无法解压读取") from exc

    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for p in root.findall(".//w:p", ns):
        texts = [node.text for node in p.findall(".//w:t", ns) if node.text]
        line = "".join(texts).strip()
        if line:
            paragraphs.append(line)
    full_text = "\n".join(paragraphs)
    # Approximate page count for limit checks (~900 CJK chars/page)
    approx_pages = max(1, (len(full_text) + 899) // 900)
    if approx_pages > MAX_PDF_PAGES:
        raise ValueError(f"DOCX 估算页数超过上限（{MAX_PDF_PAGES} 页）")
    return full_text, approx_pages


def _decode_pdf_literal(raw: bytes) -> str:
    raw = raw.replace(b"\\n", b"\n").replace(b"\\r", b"\r").replace(b"\\t", b"\t")
    raw = raw.replace(b"\\(", b"(").replace(b"\\)", b")").replace(b"\\\\", b"\\")
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="ignore")
    for enc in ("utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return ""


def _extract_pdf_text_pure_python(raw_bytes: bytes) -> tuple[str, int]:
    """Dependency-free PDF page count & basic text stream extractor."""
    page_count = len(re.findall(rb"/Type\s*/Page\b(?!s)", raw_bytes))
    page_count = max(1, page_count)
    if page_count > MAX_PDF_PAGES:
        raise ValueError(f"PDF 页数（{page_count} 页）超过上限（{MAX_PDF_PAGES} 页）")

    chunks: list[str] = []
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw_bytes, flags=re.DOTALL):
        stream_data = match.group(1)
        data = stream_data
        try:
            data = zlib.decompress(stream_data)
        except zlib.error:
            pass
        # Extract literal strings (...) Tj / TJ and UTF-16 hex strings <FEFF...>
        for lit in re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*T[jJ]", data):
            decoded = _decode_pdf_literal(lit).strip()
            if decoded:
                chunks.append(decoded)
        for hex_str in re.findall(rb"<([0-9A-Fa-f]{4,})>\s*T[jJ]", data):
            try:
                raw_hex = bytes.fromhex(hex_str.decode("ascii"))
                decoded = raw_hex.decode("utf-16-be", errors="ignore").strip()
                if decoded:
                    chunks.append(decoded)
            except ValueError:
                continue
    return "\n".join(chunks).strip(), page_count


def _extract_pdf_text(raw_bytes: bytes) -> tuple[str, int]:
    # Prefer pypdf or PyMuPDF if installed; fall back to pure-Python parser.
    try:
        import pypdf  # type: ignore

        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        page_count = len(reader.pages)
        if page_count > MAX_PDF_PAGES:
            raise ValueError(f"PDF 页数（{page_count} 页）超过上限（{MAX_PDF_PAGES} 页）")
        text = "\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()
        return text, page_count
    except ImportError:
        pass
    try:
        import fitz  # type: ignore

        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        page_count = len(doc)
        if page_count > MAX_PDF_PAGES:
            raise ValueError(f"PDF 页数（{page_count} 页）超过上限（{MAX_PDF_PAGES} 页）")
        text = "\n".join(page.get_text("text").strip() for page in doc).strip()
        return text, page_count
    except ImportError:
        return _extract_pdf_text_pure_python(raw_bytes)


def _vision_ocr(client: Any, raw_bytes: bytes, ext: str) -> tuple[str, str]:
    """Run vision OCR via DashScope/OpenAI multimodal endpoint when available."""
    if client is None:
        return "", "offline_no_client"
    vision_model = os.getenv("DASHSCOPE_VISION_MODEL", os.getenv("OPENAI_VISION_MODEL", "qwen-vl-plus")).strip()
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    mime = _IMAGE_MIME.get(ext, "image/png")
    try:
        response = client.chat.completions.create(
            model=vision_model,
            temperature=0.0,
            max_tokens=2048,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "请准确逐字识别图片中的所有中文和数字文字（如合同条款、借条、工资条、辞退通知或聊天记录），保持原有段落结构，不要编造或省略任何金额和日期。只输出识别文本。",
                        },
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }
            ],
        )
        content = str((response.choices[0].message.content or "")).strip()
        return content, f"vision_ocr:{vision_model}"
    except Exception as exc:
        return "", f"vision_ocr_failed:{str(exc)[:160]}"


def _heuristic_extract_facts(text: str) -> list[dict[str, Any]]:
    """Fast local regex extraction used as baseline or offline fallback."""
    proposed: list[dict[str, Any]] = []
    patterns = [
        ("入职时间", r"(?:入职时间|入职日期|自)\s*[:：]?\s*(\d{4}[-年/.]\d{1,2}[-月/.]\d{1,2}日?)"),
        ("离职时间", r"(?:离职时间|解除日期|终止日期|最后工作日)\s*[:：]?\s*(\d{4}[-年/.]\d{1,2}[-月/.]\d{1,2}日?)"),
        ("月工资", r"(?:月工资|月薪|基本工资|税前工资)(?:标准)?\s*[:：为]?\s*([0-9,]+(?:\.\d+)?\s*元(?:/月)?)"),
        ("借款本金", r"(?:借款本金|借款金额|今借到|人民币)\s*[:：]?\s*([0-9,]+(?:\.\d+)?\s*元)"),
        ("约定利率", r"(?:年利率|月利率|利息按)\s*[:：]?\s*([0-9]+(?:\.\d+)?%)"),
        ("押金金额", r"(?:押金|保证金)\s*[:：为]?\s*([0-9,]+(?:\.\d+)?\s*元)"),
        ("月租金", r"(?:月租金|租金标准)\s*[:：为]?\s*([0-9,]+(?:\.\d+)?\s*元(?:/月)?)"),
        ("解除理由", r"(?:解除原因|解除理由|辞退理由)\s*[:：]\s*([^\n。；;]{3,60})"),
    ]
    seen_fields: set[str] = set()
    for field, regex in patterns:
        match = re.search(regex, text)
        if match and field not in seen_fields:
            seen_fields.add(field)
            start = max(0, match.start() - 10)
            end = min(len(text), match.end() + 20)
            proposed.append(
                {
                    "field": field,
                    "value": match.group(1).strip(),
                    "source_excerpt": text[start:end].replace("\n", " ").strip()[:80],
                    "confidence": "中",
                }
            )
    return proposed


def parse_evidence_document(
    *,
    filename: str,
    raw_bytes: bytes,
    client: Any = None,
    extract_model: str | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Validate, parse/OCR, PII-mask before cloud extraction, and return proposed facts."""
    ext = _validate_upload(filename, raw_bytes)
    parser_used = "text"
    page_count = 1
    ocr_note = ""

    if ext in {".txt", ".md"}:
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                extracted_text = raw_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            extracted_text = raw_bytes.decode("utf-8", errors="ignore")
        parser_used = "plain_text"
    elif ext == ".docx":
        extracted_text, page_count = _extract_docx_text(raw_bytes)
        parser_used = "docx_ooxml"
    elif ext == ".pdf":
        extracted_text, page_count = _extract_pdf_text(raw_bytes)
        parser_used = "pdf_text"
        if len(extracted_text.strip()) < 20:
            ocr_note = "该 PDF 可能为扫描件或加密图片版，纯文本提取内容极少；可转为单页图片上传以调用视觉 OCR，或直接粘贴文本。"
    else:  # image
        extracted_text, parser_used = _vision_ocr(client, raw_bytes, ext)
        if not extracted_text:
            ocr_note = "当前环境未完成云端图片 OCR，可检查视觉模型配置（DASHSCOPE_VISION_MODEL）或粘贴文字内容。"

    extracted_text = extracted_text.strip()
    mask = ConsultationMask()
    masked_text = mask.text(extracted_text[:12000])

    document_type = "证据材料"
    summary = extracted_text[:140] + ("…" if len(extracted_text) > 140 else "")
    proposed_facts = _heuristic_extract_facts(extracted_text)
    risk_signals: list[str] = []

    if use_llm and client is not None and extract_model and len(masked_text) >= 10:
        try:
            llm_out = complete_json(
                client,
                extract_model,
                _EXTRACTION_PROMPT,
                json.dumps({"filename": filename, "masked_text": masked_text}, ensure_ascii=False),
                max_tokens=1536,
            )
            llm_out.pop("_usage", None)
            restored = mask.restore_data(llm_out)
            if isinstance(restored.get("document_type"), str) and restored["document_type"].strip():
                document_type = restored["document_type"].strip()[:40]
            if isinstance(restored.get("summary"), str) and restored["summary"].strip():
                summary = restored["summary"].strip()[:240]
            llm_facts = []
            for item in restored.get("proposed_facts") or []:
                if isinstance(item, dict) and str(item.get("field") or "").strip() and str(item.get("value") or "").strip():
                    llm_facts.append(
                        {
                            "field": str(item["field"]).strip()[:60],
                            "value": str(item["value"]).strip()[:300],
                            "source_excerpt": str(item.get("source_excerpt") or "").strip()[:120],
                            "confidence": str(item.get("confidence") or "中")[:10],
                        }
                    )
            if llm_facts:
                proposed_facts = llm_facts[:12]
            risk_signals = [str(s).strip()[:160] for s in (restored.get("risk_signals") or []) if str(s).strip()][:5]
        except Exception:
            # Keep deterministic heuristic facts on cloud error
            pass

    return {
        "filename": filename,
        "extension": ext,
        "size_bytes": len(raw_bytes),
        "page_count": page_count,
        "parser": parser_used,
        "ocr_note": ocr_note,
        "document_type": document_type,
        "summary": summary,
        "text_preview": extracted_text[:4000],
        "text_length": len(extracted_text),
        "proposed_facts": proposed_facts,
        "risk_signals": risk_signals,
        "requires_user_confirmation": True,
        "privacy": mask.audit_summary(restored_locally=True),
    }


def split_contract_clauses(text: str) -> list[dict[str, Any]]:
    """Split contract text into reviewable clauses preserving exact text."""
    raw_lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not raw_lines:
        return []
    clauses: list[str] = []
    current: list[str] = []
    for line in raw_lines:
        if _CLAUSE_HEADING_RE.match(line) and current:
            clauses.append("\n".join(current))
            current = [line]
        else:
            current.append(line)
            if len("\n".join(current)) >= 280 and line.endswith(("。", "；", ";")):
                clauses.append("\n".join(current))
                current = []
    if current:
        clauses.append("\n".join(current))
    return [{"index": idx, "text": clause} for idx, clause in enumerate(clauses[:80], start=1)]


def compute_clause_diff(original: str, suggested: str) -> list[dict[str, str]]:
    """Produce fine-grained diff tokens for side-by-side / inline red-green rendering."""
    matcher = difflib.SequenceMatcher(a=original or "", b=suggested or "")
    tokens: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            tokens.append({"op": "equal", "text": original[i1:i2]})
        elif tag == "delete":
            tokens.append({"op": "delete", "text": original[i1:i2]})
        elif tag == "insert":
            tokens.append({"op": "insert", "text": suggested[j1:j2]})
        elif tag == "replace":
            tokens.append({"op": "delete", "text": original[i1:i2]})
            tokens.append({"op": "insert", "text": suggested[j1:j2]})
    return tokens


def review_contract(
    *,
    contract_text: str,
    contract_type: str = "",
    client: Any = None,
    review_model: str | None = None,
    reference_laws: list[dict[str, Any]] | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Review contract clauses for legal risk with PII masking and word-level diffs."""
    text = str(contract_text or "").strip()
    if len(text) < 15:
        raise ValueError("合同文本过短，请粘贴完整条款或上传合同文件")
    if len(text) > 30000:
        raise ValueError("单次合同审阅最多支持 30,000 字符，请拆分附件后审阅")

    clauses = split_contract_clauses(text)
    mask = ConsultationMask()
    masked_clauses = [{"index": c["index"], "text": mask.text(c["text"])} for c in clauses]

    # Step 1: Deterministic rule-based baseline risks (works even offline!)
    findings_by_index: dict[int, dict[str, Any]] = {}
    for clause in clauses:
        orig = clause["text"]
        for rule in _CONTRACT_RULES:
            if rule["pattern"].search(orig):
                suggested = rule["suggest"](orig)
                findings_by_index[clause["index"]] = {
                    "clause_index": clause["index"],
                    "risk_level": rule["risk_level"],
                    "risk_title": rule["risk_title"],
                    "issue": rule["issue"],
                    "legal_basis": rule["legal_basis"],
                    "original_clause": orig,
                    "suggested_clause": suggested,
                    "diff_tokens": compute_clause_diff(orig, suggested),
                    "negotiation_tip": rule["tip"],
                    "source": "rule_engine",
                }
                break

    detected_type = contract_type.strip() or ("劳动合同" if "试用期" in text or "劳动合同" in text else ("租赁合同" if "租金" in text or "押金" in text else "民商事合同"))
    executive_summary = ""

    # Step 2: Optional LLM deep review on masked clauses
    if use_llm and client is not None and review_model:
        try:
            laws_payload = [
                {"title": item.get("title", ""), "text": str(item.get("text", ""))[:500]}
                for item in (reference_laws or [])[:6]
            ]
            llm_raw = complete_json(
                client,
                review_model,
                _CONTRACT_REVIEW_PROMPT,
                json.dumps(
                    {
                        "contract_type": detected_type,
                        "clauses": masked_clauses[:40],
                        "reference_laws": laws_payload,
                    },
                    ensure_ascii=False,
                ),
                max_tokens=2560,
            )
            llm_raw.pop("_usage", None)
            restored = mask.restore_data(llm_raw)
            if isinstance(restored.get("contract_type"), str) and restored["contract_type"].strip():
                detected_type = restored["contract_type"].strip()[:40]
            if isinstance(restored.get("executive_summary"), str) and restored["executive_summary"].strip():
                executive_summary = restored["executive_summary"].strip()[:400]
            clause_map = {c["index"]: c["text"] for c in clauses}
            for item in restored.get("clause_reviews") or []:
                if not isinstance(item, dict):
                    continue
                try:
                    c_idx = int(item.get("clause_index"))
                except (TypeError, ValueError):
                    continue
                if c_idx not in clause_map:
                    continue
                level = str(item.get("risk_level") or "medium").strip().lower()
                if level not in {"high", "medium", "low"}:
                    level = "medium"
                orig = clause_map[c_idx]
                suggested = str(item.get("suggested_clause") or orig).strip() or orig
                findings_by_index[c_idx] = {
                    "clause_index": c_idx,
                    "risk_level": level,
                    "risk_title": str(item.get("risk_title") or "条款风险提示").strip()[:80],
                    "issue": str(item.get("issue") or "").strip()[:400],
                    "legal_basis": str(item.get("legal_basis") or "需结合具体法律条文核对").strip()[:200],
                    "original_clause": orig,
                    "suggested_clause": suggested,
                    "diff_tokens": compute_clause_diff(orig, suggested),
                    "negotiation_tip": str(item.get("negotiation_tip") or "").strip()[:240],
                    "source": "llm_and_rule",
                }
        except Exception:
            pass

    reviews = [findings_by_index[idx] for idx in sorted(findings_by_index)]
    counts = {
        "high": sum(1 for r in reviews if r["risk_level"] == "high"),
        "medium": sum(1 for r in reviews if r["risk_level"] == "medium"),
        "low": sum(1 for r in reviews if r["risk_level"] == "low"),
    }
    overall_risk = "high" if counts["high"] > 0 else ("medium" if counts["medium"] > 0 else "low")
    if not executive_summary:
        executive_summary = (
            f"共审查 {len(clauses)} 段条款，识别高风险 {counts['high']} 处、中风险 {counts['medium']} 处、低风险 {counts['low']} 处。"
            + ("建议优先修改标红高风险条款后再签署。" if counts["high"] else "整体未见典型违法条款，建议结合履约细节人工复核。")
        )

    annotated_clauses = []
    for clause in clauses:
        hit = findings_by_index.get(clause["index"])
        annotated_clauses.append(
            {
                "index": clause["index"],
                "text": clause["text"],
                "risk_level": hit["risk_level"] if hit else "safe",
                "risk_title": hit["risk_title"] if hit else "",
            }
        )

    return {
        "contract_type": detected_type,
        "overall_risk": overall_risk,
        "executive_summary": executive_summary,
        "risk_counts": counts,
        "clauses": annotated_clauses,
        "clause_reviews": reviews,
        "privacy": mask.audit_summary(restored_locally=True),
    }
