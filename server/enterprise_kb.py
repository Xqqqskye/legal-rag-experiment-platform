"""Enterprise Multimodal & Private Domain Knowledge Base Engine (v2026).

Implements modern enterprise RAG best practices (2025-2026):
1. Pre-Retrieval RBAC / ACL Hard Filtering:
   Every chunk carries ``tenant_id``, ``clearance_level``, ``allowed_roles``, and
   temporal validity windows (``effective_from`` / ``effective_to``). Unauthorized
   or expired chunks are mathematically excluded BEFORE lexical/vector scoring,
   and blocked hits are recorded in an auditable trail (``kb_audit_logs``).
2. Dual-Track Multimodal Ingestion (Docling/MinerU layout + ColQwen2/VLM vision):
   - Layout Track: Parses PDF, DOCX (paragraphs + ``<w:tbl>`` XML tables), Markdown
     (prose + pipe tables), CSV spreadsheets, and plain text into typed parent-child
     chunks (``modality`` in ``text`` / ``table`` / ``scan_page`` / ``image``)
     without mangling table rows or losing section/page provenance.
   - Vision Track: Validates images (PNG/JPG/WEBP), generates bounded visual
     thumbnails for UI provenance, and optionally calls Qwen-VL for structured OCR,
     layout classification, entity/seal extraction, and table Markdown reconstruction
     with PII masking and safe offline fallback.
3. Incremental Versioning & Lightfoot-Style Deterministic Deletion:
   - Re-ingesting a document with the same ``(collection_id, title)`` bumps version
     and marks prior versions ``superseded`` (temporal lineage).
   - Deterministic soft-archive or full cascade hard-delete requires zero LLM calls.
4. Hybrid Pre-Filtered Retrieval (CJK Bigram BM25 + optional Dense Cosine RRF):
   - Produces evidence entries compatible with LegalRAG's main pipeline with clear
     authority tiers (``public_statute`` vs ``private_kb`` vs ``multimodal_evidence``).
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import os
import re
import sqlite3
import threading
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from server.documents import (
    ALLOWED_EXTENSIONS as _BASE_ALLOWED_EXTS,
    IMAGE_EXTENSIONS,
    MAX_UPLOAD_BYTES,
    _extract_pdf_text,
    _validate_upload,
    _vision_ocr,
)
from server.privacy import ConsultationMask


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_KB_DB_PATH = ROOT / "output" / "enterprise_kb" / "enterprise_kb.sqlite3"
KB_ALLOWED_EXTENSIONS = _BASE_ALLOWED_EXTS | {".csv", ".tsv"}
MAX_THUMBNAIL_BYTES = 260_000  # Keep inline thumbnails lightweight in SQLite / JSON responses

CLEARANCE_ORDER: dict[str, int] = {
    "public": 0,
    "internal": 1,
    "confidential": 2,
    "restricted": 3,
}

CLEARANCE_LABELS: dict[str, str] = {
    "public": "公开 (Public)",
    "internal": "企业内部 (Internal)",
    "confidential": "机密 (Confidential)",
    "restricted": "绝密 (Restricted)",
}

MODALITY_LABELS: dict[str, str] = {
    "text": "结构化文本",
    "table": "结构化表格",
    "image": "视觉图像/凭证",
    "scan_page": "扫描页面",
}

ROLE_PROFILES: dict[str, dict[str, Any]] = {
    "partner": {
        "role": "partner",
        "label": "律所合伙人",
        "max_clearance": "restricted",
        "cross_tenant": True,
        "description": "最高权限：可检索公域法条、全所合规/SOP、全部客户绝密卷宗与多模态证据。",
    },
    "senior_lawyer": {
        "role": "senior_lawyer",
        "label": "主办律师",
        "max_clearance": "confidential",
        "cross_tenant": False,
        "description": "机密权限：可检索公域法条、内部红线/SOP 及当前租户机密卷宗；绝密底稿硬隔离。",
    },
    "legal_counsel": {
        "role": "legal_counsel",
        "label": "企业法务",
        "max_clearance": "internal",
        "cross_tenant": False,
        "description": "内部权限：可检索公域法条与企业内部合规红线/模板；机密/绝密案件卷宗硬隔离。",
    },
    "extern_client": {
        "role": "extern_client",
        "label": "外部客户",
        "max_clearance": "public",
        "cross_tenant": False,
        "description": "公开权限：仅可访问公域法条及当前客户名下的公开资料，所有内部与机密知识 0 泄露。",
    },
}

DEFAULT_COLLECTIONS: list[dict[str, Any]] = [
    {
        "id": "compliance_redlines",
        "name": "企业合规红线库",
        "domain_type": "private_policy",
        "authority_tier": "enterprise_policy",
        "default_clearance": "internal",
        "description": "企业内部劳动用工、采购审批、数据合规与合同审查红线标准（高于法定底线时需标注差异）。",
    },
    {
        "id": "firm_sop_templates",
        "name": "律所办案 SOP 与模板库",
        "domain_type": "private_sop",
        "authority_tier": "firm_sop",
        "default_clearance": "confidential",
        "description": "律所内部沉淀的争议质检清单、举证路线、谈判口径与非公开判例复盘台账。",
    },
    {
        "id": "client_dossiers",
        "name": "客户机密卷宗空间",
        "domain_type": "private_dossier",
        "authority_tier": "case_dossier",
        "default_clearance": "restricted",
        "description": "按 tenant_id 与角色密级严格隔离的客户尽调、股权回购、交易备忘录等机密私域资料。",
    },
    {
        "id": "multimodal_evidence",
        "name": "多模态证据与表格归档",
        "domain_type": "multimodal",
        "authority_tier": "multimodal_evidence",
        "default_clearance": "confidential",
        "description": "扫描件、工资条/考勤表、印章合同页、聊天截图等跨模态解析入库与视觉溯源凭证。",
    },
]

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_HEADING_RE = re.compile(r"^(#{1,4}\s+.+|第[零一二三四五六七八九十百千0-9]+[章节条款]\s*.*)$")

_IMAGE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}

_DEMO_VOUCHER_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="520" height="270" viewBox="0 0 520 270">
  <rect width="520" height="270" rx="10" fill="#fbfcfe" stroke="#cbd5e1" stroke-width="2"/>
  <rect x="0" y="0" width="520" height="40" rx="10" fill="#233e68"/>
  <text x="18" y="25" fill="#ffffff" font-family="sans-serif" font-size="14" font-weight="bold">星海科技 · 2025年9月工资条与加班考勤确认单（扫描件归档）</text>
  <text x="18" y="64" fill="#334155" font-family="sans-serif" font-size="12">员工编号：XH-2021-0847   部门：研发中心   工龄：4年3个月   计薪月：2025-09</text>
  <line x1="16" y1="76" x2="504" y2="76" stroke="#e2e8f0" stroke-width="1"/>
  <g font-family="sans-serif" font-size="11.5" fill="#1e293b">
    <rect x="16" y="84" width="488" height="24" fill="#edf2f8"/>
    <text x="24" y="100" font-weight="bold">核算项目</text>
    <text x="180" y="100" font-weight="bold">应发/工时</text>
    <text x="310" y="100" font-weight="bold">实发/状态</text>
    <text x="415" y="100" font-weight="bold">备注</text>
    <text x="24" y="126">基本工资 + 岗位津贴</text><text x="180" y="126">¥18,000.00</text><text x="310" y="126">¥18,000.00</text><text x="415" y="126">银行代发</text>
    <text x="24" y="148">工作日延时加班</text><text x="180" y="148">24 小时</text><text x="310" y="148" fill="#ba4052">¥0（未发放）</text><text x="415" y="148">OA 已审批</text>
    <text x="24" y="170">休息日加班（未调休）</text><text x="180" y="170">16 小时</text><text x="310" y="170" fill="#ba4052">¥0（单方转调休）</text><text x="415" y="170">未经协商</text>
    <text x="24" y="192">代扣五险一金与个税</text><text x="180" y="192">-¥3,420.00</text><text x="310" y="192">实发 ¥14,580.00</text><text x="415" y="192">已签收</text>
  </g>
  <line x1="16" y1="208" x2="504" y2="208" stroke="#e2e8f0" stroke-width="1"/>
  <circle cx="435" cy="236" r="24" fill="none" stroke="#ba4052" stroke-width="2" stroke-dasharray="3 2"/>
  <text x="435" y="234" text-anchor="middle" fill="#ba4052" font-family="sans-serif" font-size="8.5" font-weight="bold">薪酬核验章</text>
  <text x="435" y="245" text-anchor="middle" fill="#ba4052" font-family="sans-serif" font-size="7.5">2025.10.10</text>
  <text x="18" y="232" fill="#475569" font-family="sans-serif" font-size="11">视觉检测：包含红色圆形“薪酬核验章”及 OA 考勤导出水印，无涂改痕迹</text>
  <text x="18" y="250" fill="#138579" font-family="sans-serif" font-size="11">多模态定位：Page 1 · Table Block + Stamp Region (bbox: 390,210,480,262)</text>
</svg>"""

_DEMO_CONTRACT_AMEND_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="520" height="275" viewBox="0 0 520 275">
  <rect width="520" height="275" rx="10" fill="#fffdf9" stroke="#d4cec3" stroke-width="2"/>
  <rect x="0" y="0" width="520" height="38" rx="10" fill="#1b304d"/>
  <text x="18" y="24" fill="#ffffff" font-family="sans-serif" font-size="13.5" font-weight="bold">智能产线设备采购补充协议（签章与手写批注扫描页 · P4）</text>
  <text x="18" y="60" fill="#334155" font-family="sans-serif" font-size="11.5">合同编号：XH-EQ-2026-019   签约日期：2026-04-12   合同总额：¥6,800,000.00</text>
  <line x1="16" y1="70" x2="504" y2="70" stroke="#e5e0d5" stroke-width="1"/>
  <g font-family="sans-serif" font-size="11.5" fill="#1e293b">
    <text x="20" y="92" font-weight="bold">第三条 违约责任与尾款支付（打印原文）：</text>
    <text x="20" y="112" fill="#64748b" text-decoration="line-through">3.1 任一方逾期履约，违约金按合同总额 30% 计算；尾款于货到后 7 日内付清。</text>
    <rect x="18" y="122" width="484" height="46" rx="6" fill="#eff6ff" stroke="#3b82f6" stroke-dasharray="4 2"/>
    <text x="26" y="140" fill="#1d4ed8" font-weight="bold">【蓝笔手写批注 · 双方代表会签】</text>
    <text x="26" y="158" fill="#1e40af">改为：违约金上限降至合同总额 15%（¥102万）；尾款于终验合格后 30 日内付清。</text>
    <text x="20" y="188">甲方签字：林致远（签字确认）   乙方签字：周明华（签字确认）</text>
  </g>
  <circle cx="462" cy="224" r="28" fill="none" stroke="#c81e1e" stroke-width="2.2"/>
  <circle cx="462" cy="224" r="22" fill="none" stroke="#c81e1e" stroke-width="1" stroke-dasharray="2 2"/>
  <text x="462" y="221" text-anchor="middle" fill="#c81e1e" font-family="sans-serif" font-size="8.5" font-weight="bold">星海科技</text>
  <text x="462" y="233" text-anchor="middle" fill="#c81e1e" font-family="sans-serif" font-size="8">合同专用章</text>
  <text x="18" y="224" fill="#475569" font-family="sans-serif" font-size="10.5">视觉检测：手写修改条款优于打印稿 · 双方会签+红章完整</text>
  <text x="18" y="244" fill="#0f766e" font-family="sans-serif" font-size="10.5">多模态定位：Handwriting (18,122,502,168) + Seal (432,194,492,254)</text>
</svg>"""

_DEMO_CAPITAL_VOUCHER_SVG = """<svg xmlns="http://www.w3.org/2000/svg" width="520" height="270" viewBox="0 0 520 270">
  <rect width="520" height="270" rx="10" fill="#fafcff" stroke="#cbd5e1" stroke-width="2"/>
  <rect x="0" y="0" width="520" height="38" rx="10" fill="#0f5c55"/>
  <text x="18" y="24" fill="#ffffff" font-family="sans-serif" font-size="13.5" font-weight="bold">新公司法五年实缴 · 股东出资明细与催缴通知扫描件（公开示例）</text>
  <text x="18" y="60" fill="#334155" font-family="sans-serif" font-size="11.5">主体：云帆智能有限公司（2022年设立）   注册资本：¥1,000 万元   核对日：2026-08-01</text>
  <line x1="16" y1="70" x2="504" y2="70" stroke="#e2e8f0" stroke-width="1"/>
  <g font-family="sans-serif" font-size="11" fill="#1e293b">
    <rect x="16" y="78" width="488" height="22" fill="#e6f4f1"/>
    <text x="24" y="93" font-weight="bold">股东名称</text>
    <text x="140" y="93" font-weight="bold">认缴金额</text>
    <text x="240" y="93" font-weight="bold">已实缴</text>
    <text x="335" y="93" font-weight="bold">调整后实缴截止</text>
    <text x="445" y="93" font-weight="bold">状态</text>
    <text x="24" y="118">陈启明（大股东）</text><text x="140" y="118">¥600万</text><text x="240" y="118">¥600万</text><text x="335" y="118">已完成</text><text x="445" y="118" fill="#0f766e">足额实缴</text>
    <text x="24" y="140">启航创投基金</text><text x="140" y="140">¥250万</text><text x="240" y="140">¥250万</text><text x="335" y="140">已完成</text><text x="445" y="140" fill="#0f766e">足额实缴</text>
    <text x="24" y="162">李某（原股东已转）</text><text x="140" y="162">¥150万</text><text x="240" y="162" fill="#b91c1c">¥0（逾期）</text><text x="335" y="162">2032-06-30</text><text x="445" y="162" fill="#b91c1c">催缴宽限60日</text>
  </g>
  <line x1="16" y1="184" x2="504" y2="184" stroke="#e2e8f0" stroke-width="1"/>
  <rect x="404" y="198" width="94" height="44" rx="4" fill="none" stroke="#b91c1c" stroke-width="1.8"/>
  <text x="451" y="217" text-anchor="middle" fill="#b91c1c" font-family="sans-serif" font-size="9" font-weight="bold">财务收款复核章</text>
  <text x="451" y="232" text-anchor="middle" fill="#b91c1c" font-family="sans-serif" font-size="8">2026-08-01</text>
  <text x="18" y="214" fill="#475569" font-family="sans-serif" font-size="11">视觉检测：识别银行验资回单编号 + 董事会 60 日书面催缴失权预警条款</text>
  <text x="18" y="234" fill="#0f766e" font-family="sans-serif" font-size="11">法源关联：《公司法》第47/52/88条 · 存量公司 2027-06-30 前须调整出资期限</text>
</svg>"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _today_str() -> str:
    return time.strftime("%Y-%m-%d")


def _tokenize_zh(text: str) -> list[str]:
    tokens: list[str] = []
    for segment in _TOKEN_RE.findall(str(text or "").lower()):
        if segment.isascii():
            tokens.append(segment)
        elif len(segment) == 1:
            tokens.append(segment)
        else:
            for idx in range(len(segment) - 1):
                tokens.append(segment[idx : idx + 2])
            tokens.extend(segment)
    return tokens


def _svg_to_data_uri(svg: str) -> str:
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def _format_markdown_table(rows: list[list[str]]) -> str:
    clean_rows = [[str(c or "").replace("\n", " ").replace("|", "\\|").strip() for c in r] for r in rows if any(str(c or "").strip() for c in r)]
    if not clean_rows:
        return ""
    width = max(len(r) for r in clean_rows)
    padded = [r + [""] * (width - len(r)) for r in clean_rows]
    header = padded[0]
    sep = ["---"] * width
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _table_rows_to_searchable_text(rows: list[list[str]], title: str = "") -> str:
    if not rows:
        return ""
    headers = [str(c or "").strip() for c in rows[0]]
    lines = [f"表格标题：{title}"] if title else []
    for r_idx, row in enumerate(rows[1:], start=1):
        pairs = []
        for idx, val in enumerate(row):
            v = str(val or "").strip()
            if not v:
                continue
            h = headers[idx] if idx < len(headers) and headers[idx] else f"列{idx + 1}"
            pairs.append(f"{h}={v}")
        if pairs:
            lines.append(f"第{r_idx}行：" + "；".join(pairs))
    return "\n".join(lines)


def _extract_docx_multimodal_blocks(raw_bytes: bytes) -> list[dict[str, Any]]:
    """Layout-aware DOCX parser preserving both prose paragraphs and <w:tbl> XML tables."""
    blocks: list[dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as archive:
        if "word/document.xml" not in archive.namelist():
            raise ValueError("DOCX 文件缺少正文内容（word/document.xml）。")
        root = ET.fromstring(archive.read("word/document.xml"))

    body = None
    for elem in root.iter():
        if elem.tag.endswith("}body") or elem.tag == "body":
            body = elem
            break
    if body is None:
        return []

    current_heading = "正文"
    para_buffer: list[str] = []

    def _flush_paras() -> None:
        nonlocal para_buffer
        if not para_buffer:
            return
        text = "\n".join(para_buffer).strip()
        if text:
            blocks.append(
                {
                    "modality": "text",
                    "section_path": current_heading,
                    "page_no": 1,
                    "text": text,
                }
            )
        para_buffer = []

    for child in list(body):
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            runs = [node.text for node in child.iter() if node.tag.endswith("}t") and node.text]
            line = "".join(runs).strip()
            if not line:
                continue
            if _HEADING_RE.match(line) and len(line) <= 60:
                _flush_paras()
                current_heading = line.lstrip("# ").strip()
            para_buffer.append(line)
            if sum(len(x) for x in para_buffer) >= 700:
                _flush_paras()
        elif tag == "tbl":
            _flush_paras()
            rows: list[list[str]] = []
            for tr in child.iter():
                if tr.tag.rsplit("}", 1)[-1] != "tr":
                    continue
                cells: list[str] = []
                for tc in tr:
                    if tc.tag.rsplit("}", 1)[-1] != "tc":
                        continue
                    cell_text = "".join(t.text for t in tc.iter() if t.tag.endswith("}t") and t.text).strip()
                    cells.append(cell_text)
                if any(cells):
                    rows.append(cells)
            if rows:
                md_table = _format_markdown_table(rows)
                flat_text = _table_rows_to_searchable_text(rows, title=current_heading)
                blocks.append(
                    {
                        "modality": "table",
                        "section_path": current_heading,
                        "page_no": 1,
                        "text": f"{flat_text}\n\n{md_table}".strip(),
                        "table_markdown": md_table,
                        "table_schema": {
                            "rows": max(0, len(rows) - 1),
                            "cols": max(len(r) for r in rows),
                            "headers": rows[0],
                        },
                    }
                )
    _flush_paras()
    return blocks


def _parse_markdown_multimodal_blocks(text: str, *, default_page: int = 1) -> list[dict[str, Any]]:
    """Split Markdown / plain text into layout-aware text chunks and intact Markdown table chunks."""
    lines = str(text or "").replace("\r\n", "\n").replace("\r", "\n").splitlines()
    blocks: list[dict[str, Any]] = []
    section = "正文"
    text_buf: list[str] = []
    idx = 0

    def _flush_text() -> None:
        nonlocal text_buf
        merged = "\n".join(text_buf).strip()
        if not merged:
            text_buf = []
            return
        # Chunk long prose along paragraph boundaries while keeping each chunk concise
        if len(merged) <= 850:
            blocks.append({"modality": "text", "section_path": section, "page_no": default_page, "text": merged})
        else:
            cur: list[str] = []
            for para in re.split(r"\n{2,}", merged):
                para = para.strip()
                if not para:
                    continue
                if cur and sum(len(x) for x in cur) + len(para) > 800:
                    blocks.append({"modality": "text", "section_path": section, "page_no": default_page, "text": "\n\n".join(cur)})
                    cur = []
                cur.append(para)
            if cur:
                blocks.append({"modality": "text", "section_path": section, "page_no": default_page, "text": "\n\n".join(cur)})
        text_buf = []

    while idx < len(lines):
        line = lines[idx]
        stripped = line.strip()
        # Detect Markdown pipe table: header row followed by separator row
        if (
            "|" in line
            and idx + 1 < len(lines)
            and _MD_TABLE_SEP_RE.match(lines[idx + 1])
        ):
            _flush_text()
            table_lines = [line, lines[idx + 1]]
            idx += 2
            while idx < len(lines) and "|" in lines[idx] and lines[idx].strip():
                table_lines.append(lines[idx])
                idx += 1
            rows: list[list[str]] = []
            for t_idx, raw_row in enumerate(table_lines):
                if t_idx == 1:
                    continue
                cells = [c.strip() for c in raw_row.strip().strip("|").split("|")]
                if any(cells):
                    rows.append(cells)
            if rows:
                md_table = _format_markdown_table(rows)
                flat = _table_rows_to_searchable_text(rows, title=section)
                blocks.append(
                    {
                        "modality": "table",
                        "section_path": section,
                        "page_no": default_page,
                        "text": f"{flat}\n\n{md_table}".strip(),
                        "table_markdown": md_table,
                        "table_schema": {
                            "rows": max(0, len(rows) - 1),
                            "cols": max(len(r) for r in rows),
                            "headers": rows[0],
                        },
                    }
                )
            continue

        if stripped and _HEADING_RE.match(stripped) and len(stripped) <= 70:
            _flush_text()
            section = stripped.lstrip("# ").strip()
            text_buf.append(stripped)
        else:
            text_buf.append(line)
        idx += 1

    _flush_text()
    return blocks


def _parse_csv_multimodal_blocks(text: str, *, delimiter: str = ",", title: str = "结构化数据表") -> list[dict[str, Any]]:
    reader = csv.reader(io.StringIO(text.strip()), delimiter=delimiter)
    rows = [[cell.strip() for cell in row] for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return []
    headers = rows[0]
    data_rows = rows[1:]
    blocks: list[dict[str, Any]] = []
    batch_size = 25
    if not data_rows:
        md = _format_markdown_table(rows)
        return [
            {
                "modality": "table",
                "section_path": title,
                "page_no": 1,
                "text": md,
                "table_markdown": md,
                "table_schema": {"rows": 0, "cols": len(headers), "headers": headers},
            }
        ]
    for start in range(0, len(data_rows), batch_size):
        slice_rows = [headers] + data_rows[start : start + batch_size]
        md = _format_markdown_table(slice_rows)
        flat = _table_rows_to_searchable_text(slice_rows, title=f"{title}（第{start + 1}-{start + len(slice_rows) - 1}行）")
        blocks.append(
            {
                "modality": "table",
                "section_path": f"{title} · Rows {start + 1}-{start + len(slice_rows) - 1}",
                "page_no": (start // batch_size) + 1,
                "text": f"{flat}\n\n{md}".strip(),
                "table_markdown": md,
                "table_schema": {"rows": len(slice_rows) - 1, "cols": len(headers), "headers": headers},
            }
        )
    return blocks


def _validate_kb_upload(filename: str, raw_bytes: bytes) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext not in KB_ALLOWED_EXTENSIONS:
        raise ValueError(f"不支持的文件格式（{ext or '无后缀'}），仅支持 PDF / DOCX / CSV / TSV / TXT / MD / PNG / JPG / WEBP。")
    if ext in {".csv", ".tsv"}:
        if not raw_bytes:
            raise ValueError("上传文件为空。")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError(f"文件大小超过限制（上限 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB）。")
        return ext
    return _validate_upload(filename, raw_bytes)


class EnterpriseKBStore:
    """SQLite-backed Enterprise Multimodal & Private Domain Knowledge Base with Pre-Retrieval RBAC."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_KB_DB_PATH
        self._lock = threading.RLock()
        self._initialized = False

    @contextmanager
    def _connect(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def initialize(self, *, seed_demo: bool = True) -> None:
        with self._lock:
            with self._connect() as conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS kb_collections (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        domain_type TEXT NOT NULL,
                        authority_tier TEXT NOT NULL,
                        default_clearance TEXT NOT NULL,
                        description TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS kb_documents (
                        id TEXT PRIMARY KEY,
                        collection_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        filename TEXT NOT NULL DEFAULT '',
                        file_ext TEXT NOT NULL DEFAULT '',
                        tenant_id TEXT NOT NULL DEFAULT 'default',
                        clearance_level TEXT NOT NULL DEFAULT 'internal',
                        allowed_roles_json TEXT NOT NULL DEFAULT '[]',
                        status TEXT NOT NULL DEFAULT 'active',
                        version INTEGER NOT NULL DEFAULT 1,
                        superseded_by TEXT NOT NULL DEFAULT '',
                        effective_from TEXT NOT NULL DEFAULT '',
                        effective_to TEXT NOT NULL DEFAULT '',
                        source_sha256 TEXT NOT NULL DEFAULT '',
                        modalities_json TEXT NOT NULL DEFAULT '[]',
                        tags_json TEXT NOT NULL DEFAULT '[]',
                        pii_detected_count INTEGER NOT NULL DEFAULT 0,
                        pii_types_json TEXT NOT NULL DEFAULT '[]',
                        summary TEXT NOT NULL DEFAULT '',
                        created_by TEXT NOT NULL DEFAULT 'system',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        FOREIGN KEY(collection_id) REFERENCES kb_collections(id)
                    );

                    CREATE TABLE IF NOT EXISTS kb_chunks (
                        id TEXT PRIMARY KEY,
                        doc_id TEXT NOT NULL,
                        collection_id TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        modality TEXT NOT NULL DEFAULT 'text',
                        page_no INTEGER NOT NULL DEFAULT 1,
                        section_path TEXT NOT NULL DEFAULT '',
                        text TEXT NOT NULL,
                        table_markdown TEXT NOT NULL DEFAULT '',
                        table_schema_json TEXT NOT NULL DEFAULT '{}',
                        visual_caption TEXT NOT NULL DEFAULT '',
                        thumbnail_data_uri TEXT NOT NULL DEFAULT '',
                        bbox_hint TEXT NOT NULL DEFAULT '',
                        embedding_json TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        FOREIGN KEY(doc_id) REFERENCES kb_documents(id) ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_kb_docs_collection ON kb_documents(collection_id, status);
                    CREATE INDEX IF NOT EXISTS idx_kb_docs_tenant ON kb_documents(tenant_id, clearance_level, status);
                    CREATE INDEX IF NOT EXISTS idx_kb_chunks_doc ON kb_chunks(doc_id, chunk_index);
                    CREATE INDEX IF NOT EXISTS idx_kb_chunks_mod ON kb_chunks(modality);

                    CREATE TABLE IF NOT EXISTS kb_audit_logs (
                        id TEXT PRIMARY KEY,
                        action TEXT NOT NULL,
                        actor_role TEXT NOT NULL,
                        tenant_id TEXT NOT NULL,
                        query_preview TEXT NOT NULL DEFAULT '',
                        returned_count INTEGER NOT NULL DEFAULT 0,
                        acl_filtered_count INTEGER NOT NULL DEFAULT 0,
                        doc_ids_json TEXT NOT NULL DEFAULT '[]',
                        created_at TEXT NOT NULL
                    );
                    """
                )
                now = _utc_now()
                for col in DEFAULT_COLLECTIONS:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO kb_collections
                        (id, name, domain_type, authority_tier, default_clearance, description, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            col["id"],
                            col["name"],
                            col["domain_type"],
                            col["authority_tier"],
                            col["default_clearance"],
                            col["description"],
                            now,
                        ),
                    )
            self._initialized = True
            if seed_demo:
                self._seed_demo_if_empty()

    def _seed_demo_if_empty(self) -> None:
        with self._connect() as conn:
            existing_files = {
                str(r[0])
                for r in conn.execute("SELECT filename FROM kb_documents WHERE status != 'deleted'").fetchall()
                if r and r[0]
            }

        def _missing(fname: str) -> bool:
            return fname not in existing_files

        # 1. Enterprise Compliance Redline Handbook (Internal, prose + Markdown table)
        if _missing("xinghai_labor_compliance_2026.md"):
            self.ingest_document(
                title="星海科技 2026 版劳动用工与竞业限制合规红线手册",
                collection_id="compliance_redlines",
                tenant_id="global",
                clearance_level="internal",
                allowed_roles=["partner", "senior_lawyer", "legal_counsel"],
                effective_from="2026-01-01",
                tags=["劳动合规", "竞业限制", "加班调休", "企业红线"],
                filename="xinghai_labor_compliance_2026.md",
                content_text=(
                    "# 一、竞业限制分级签署与补偿红线（严于法定下限）\n"
                    "本公司对核心技术与管理岗实行分级竞业限制管理，严禁“全员竞业”。凡未按下列红线标准约定按月经济补偿的协议，法务部一律退回重签：\n\n"
                    "| 职级区间 | 是否允许签署竞业协议 | 竞业期限上限 | 月度经济补偿标准（企业红线） | 法定参考底线 |\n"
                    "| --- | --- | --- | --- | --- |\n"
                    "| P5 及以下普通岗 | 严禁签署 | 0 个月 | 不适用（已签自动解除） | 须限于负有保密义务人员 |\n"
                    "| P6-P7 骨干岗 | 须事业部 VP 审批 | 12 个月 | 离职前12个月平均工资的 40% | 司法解释一第36条参考 30% |\n"
                    "| P8+ 高管/核心研发 | 强制报备法务与HRD | 24 个月 | 离职前12个月平均工资的 50% | 《劳动合同法》第24条上限2年 |\n\n"
                    "# 二、加班审批与调休抵扣内部红线\n"
                    "1. 工作日延时加班（超过每日8小时）严禁以“调休”替代，必须依法按不低于工资 150% 支付加班费。\n"
                    "2. 休息日加班可优先安排补休，但必须在 90 日内经员工书面确认；未经员工同意单方长期挂账调休且离职不结算的，HR 须按 200% 补发。\n"
                    "3. 试用期一律依法在入职 30 日内足额缴纳五险一金，任何部门不得要求员工签署“自愿放弃社保承诺书”。\n"
                ),
                created_by="seed:legal_ops",
            )

        # 2. Law Firm SOP Checklist (Confidential, prose + Markdown table)
        if _missing("firm_dispute_sop_2026.md"):
            self.ingest_document(
                title="劳动争议与人身损害办案质检清单（SOP-2026-08）",
                collection_id="firm_sop_templates",
                tenant_id="global",
                clearance_level="confidential",
                allowed_roles=["partner", "senior_lawyer"],
                effective_from="2026-03-01",
                tags=["办案SOP", "举证质检", "仲裁时效", "人身损害"],
                filename="firm_dispute_sop_2026.md",
                content_text=(
                    "# 一、劳动仲裁案件立案前必查五项（质检门禁）\n"
                    "主办律师出具正式法律意见书前，必须完成下列五项核验并写入本案上下文记忆：\n\n"
                    "| 核查阶段 | 必查核心项 | 风险红线 | 必备原始凭证 |\n"
                    "| --- | --- | --- | --- |\n"
                    "| 仲裁时效 | 劳动报酬争议适用离职后 1 年特殊时效 | 切勿误按普通民事 3 年计算 | 离职证明、工资流水、催告微信记录 |\n"
                    "| 经济补偿/赔偿 | 区分 N / N+1 / 2N 及社平工资三倍封顶 | 违法解除须同时核查是否超过12年封顶 | 劳动合同、解除通知书、个税APP收入明细 |\n"
                    "| 加班事实 | 区分工作日延时、休息日、法定节假日 | 工作日加班不得以调休抵扣 | OA加班审批单、考勤打卡导出、邮件时间戳 |\n"
                    "| 竞业限制 | 核对按月补偿支付是否连续逾期 3 个月 | 逾期满3个月可通知解除竞业义务 | 竞业协议、银行流水、解除通知函 |\n\n"
                    "# 二、公共场所人身损害（如餐厅滑倒）取证 SOP\n"
                    "黄金 72 小时内应第一时间发函或报警固定监控录像（多数商户监控仅保留 7-15 天），同时留存现场地面湿滑无警示牌照片、急诊病历、诊断证明、医药费发票与误工扣薪证明；切忌在缺少过错比例证据时向客户承诺“对方全责”。\n"
                ),
                created_by="seed:partner_committee",
            )

        # 3. Partner-only Restricted Client Dossier (Restricted, tenant: client-alpha)
        if _missing("alpha_redemption_memo_restricted.md"):
            self.ingest_document(
                title="Alpha 项目股权对赌回购备忘录与风险底稿（绝密）",
                collection_id="client_dossiers",
                tenant_id="client-alpha",
                clearance_level="restricted",
                allowed_roles=["partner"],
                effective_from="2026-06-01",
                tags=["股权回购", "对赌协议", "绝密卷宗", "Alpha项目"],
                filename="alpha_redemption_memo_restricted.md",
                content_text=(
                    "# Alpha 轮投资回购条款核心风控底稿（仅限合伙人阅览）\n"
                    "目标公司未能在 2026 年 12 月 31 日前完成合格 IPO，触发《股东协议》第 11.2 条回购权。关键内部谈判底线如下：\n\n"
                    "| 回购主体 | 本金与年化利率约定 | 内部底线妥协区间 | 关键法律障碍（九民纪要/新公司法） |\n"
                    "| --- | --- | --- | --- |\n"
                    "| 创始人个人连带回购 | 本金 3,000 万元 + 10% 单利 | 可接受分 18 个月分期、年化降至 6% | 须核查回购行权期是否超过合理期限（最高法法答网参考6个月） |\n"
                    "| 目标公司连带回购 | 本金 3,000 万元 + 10% 单利 | 仅作谈判筹码，不作为主诉求 | 须先完成《公司法》减资程序且受利润分配限制 |\n\n"
                    "保密指令：该底线方案严禁向外部客户或非 Alpha 项目组成员披露，发送外部律师函前须先完成 PII 与商业估值脱敏。\n"
                ),
                created_by="seed:managing_partner",
            )

        # 4. Multimodal Scanned Payroll & Overtime Evidence
        if _missing("payroll_overtime_scan_202509.png"):
            voucher_uri = _svg_to_data_uri(_DEMO_VOUCHER_SVG)
            self._insert_prebuilt_multimodal_doc(
                title="星海科技员工 2025年9月工资条与加班考勤凭证（扫描件+结构化表）",
                collection_id="multimodal_evidence",
                tenant_id="global",
                clearance_level="confidential",
                allowed_roles=["partner", "senior_lawyer"],
                effective_from="2025-10-10",
                filename="payroll_overtime_scan_202509.png",
                file_ext=".png",
                tags=["多模态证据", "工资条扫描件", "加班费", "调休争议"],
                summary="包含 2025 年 9 月工资条与加班考勤扫描图像（带红色薪酬核验章）及结构化核算表：工作日延时加班 24 小时未发费、休息日加班 16 小时未经协商单方转调休。",
                chunks=[
                    {
                        "modality": "image",
                        "page_no": 1,
                        "section_path": "Page 1 · 视觉扫描凭证与印章核验",
                        "text": (
                            "【多模态视觉解析摘要】星海科技 2025年9月工资条与加班考勤确认单扫描件。"
                            "图像右下角检测到红色圆形“薪酬核验章（2025.10.10）”及 OA 考勤导出水印，无涂改痕迹。"
                            "关键证据事实：员工工龄 4 年 3 个月，月基本工资+岗位津贴 ¥18,000，实发 ¥14,580；"
                            "工作日延时加班 24 小时（OA已审批但实发 ¥0）、休息日加班 16 小时（未经员工协商被单方转调休，实发 ¥0）。"
                        ),
                        "visual_caption": "2025年9月工资条与加班考勤确认单扫描件，含红色圆形“薪酬核验章”，标红显示工作日延时加班 24h 未发费、休息日加班 16h 未经协商单方转调休。",
                        "thumbnail_data_uri": voucher_uri,
                        "bbox_hint": "stamp:390,210,480,262 | table:16,84,504,205",
                    },
                    {
                        "modality": "table",
                        "page_no": 1,
                        "section_path": "Page 1 · 工资与加班明细表（Layout OCR 还原）",
                        "text": (
                            "表格标题：2025年9月工资条与加班考勤明细\n"
                            "第1行：核算项目=基本工资+岗位津贴；应发/工时=¥18,000.00；实发/状态=¥18,000.00；备注=银行代发\n"
                            "第2行：核算项目=工作日延时加班；应发/工时=24小时；实发/状态=¥0（未发放）；备注=OA已审批\n"
                            "第3行：核算项目=休息日加班（未调休）；应发/工时=16小时；实发/状态=¥0（单方转调休）；备注=未经协商\n"
                            "第4行：核算项目=代扣五险一金与个税；应发/工时=-¥3,420.00；实发/状态=实发¥14,580.00；备注=已签收\n\n"
                            "| 核算项目 | 应发/工时 | 实发/状态 | 备注 |\n"
                            "| --- | --- | --- | --- |\n"
                            "| 基本工资 + 岗位津贴 | ¥18,000.00 | ¥18,000.00 | 银行代发 |\n"
                            "| 工作日延时加班 | 24 小时 | ¥0（未发放） | OA 已审批 |\n"
                            "| 休息日加班（未调休） | 16 小时 | ¥0（单方转调休） | 未经协商 |\n"
                            "| 代扣五险一金与个税 | -¥3,420.00 | 实发 ¥14,580.00 | 已签收 |"
                        ),
                        "table_markdown": (
                            "| 核算项目 | 应发/工时 | 实发/状态 | 备注 |\n"
                            "| --- | --- | --- | --- |\n"
                            "| 基本工资 + 岗位津贴 | ¥18,000.00 | ¥18,000.00 | 银行代发 |\n"
                            "| 工作日延时加班 | 24 小时 | ¥0（未发放） | OA 已审批 |\n"
                            "| 休息日加班（未调休） | 16 小时 | ¥0（单方转调休） | 未经协商 |\n"
                            "| 代扣五险一金与个税 | -¥3,420.00 | 实发 ¥14,580.00 | 已签收 |"
                        ),
                        "table_schema": {"rows": 4, "cols": 4, "headers": ["核算项目", "应发/工时", "实发/状态", "备注"]},
                        "thumbnail_data_uri": voucher_uri,
                    },
                ],
                created_by="seed:evidence_pipeline",
            )

        # 5. Compliance Redline #2: 2026 New Company Law 5-Year Paid-In Capital & Directors Compliance
        if _missing("company_law_2026_compliance.md"):
            self.ingest_document(
                title="2026 新《公司法》五年实缴与董监高履职合规指引",
                collection_id="compliance_redlines",
                tenant_id="global",
                clearance_level="internal",
                allowed_roles=["partner", "senior_lawyer", "legal_counsel"],
                effective_from="2026-01-01",
                tags=["新公司法", "五年实缴", "股权转让", "董监高责任"],
                filename="company_law_2026_compliance.md",
                content_text=(
                    "# 一、注册资本五年实缴过渡期与减资路线图\n"
                    "集团及控股子公司须严格对照 2024 年新《公司法》第 47 条及国务院注册资本登记管理规定，在过渡期截止日前完成章程修订或减资实缴：\n\n"
                    "| 公司设立时间 | 过渡调整截止日 | 实缴完成上限 | 法务应对动作 |\n"
                    "| --- | --- | --- | --- |\n"
                    "| 2024-07-01 后新设有限公司 | 设立即生效 | 自成立之日起 5 年内缴足 | 严禁认缴虚高注册资本，立项须经财务评估 |\n"
                    "| 2024-06-30 前存量有限公司（剩余期限>5年） | 2027-06-30 前完成调整 | 2032-06-30 前全部实缴 | 启动定向减资或股东实缴排期表 |\n"
                    "| 未届期股权转让（2024-07-01 后） | 转让即适用第 88 条 | 受让人未按期实缴由转让人承担补充责任 | 股权转让协议须增加受让人履约担保与追偿条款 |\n\n"
                    "# 二、董事会催缴失权与董监高连带赔偿红线\n"
                    "1. 董事会负有核查股东出资的法定义务：发现股东逾期未缴的，必须以书面催缴并给予不少于 60 日宽限期；宽限期满仍未缴的，经董事会决议发出失权通知。\n"
                    "2. 董事未尽催缴义务导致公司损失的，对公司承担赔偿责任；协助股东抽逃出资或违法分红的，负有责任的董监高须与股东承担连带赔偿责任。\n"
                ),
                created_by="seed:legal_ops",
            )

        # 6. Compliance Redline #3: Data Privacy, Facial Recognition & Cross-Border Transfer
        if _missing("data_privacy_facial_compliance_2026.md"):
            self.ingest_document(
                title="企业数据出境、个人信息与人脸识别隐私合规红线（2026版）",
                collection_id="compliance_redlines",
                tenant_id="global",
                clearance_level="internal",
                allowed_roles=["partner", "senior_lawyer", "legal_counsel"],
                effective_from="2026-02-01",
                tags=["数据合规", "人脸识别", "个人信息保护", "跨境传输"],
                filename="data_privacy_facial_compliance_2026.md",
                content_text=(
                    "# 一、人脸识别与生物特征采集禁令（绝对红线）\n"
                    "依据《个人信息保护法》第 28-29 条及最高法《审理使用人脸识别技术处理个人信息相关民事案件规定》，公司办公园区、物业门禁及门店业务执行以下强制标准：\n\n"
                    "| 业务场景 | 是否允许采集人脸 | 强制替代方案 | 合规门槛 |\n"
                    "| --- | --- | --- | --- |\n"
                    "| 园区/小区门禁与考勤 | 严禁“唯一强制刷脸” | 必须同步提供实体门禁卡/密码/扫码通行 | 须取得员工或业主书面“单独同意” |\n"
                    "| 门店客流统计/会员识别 | 严禁静默抓拍人脸 | 仅允许匿名计数，不得留存生物模板 | 须显著标识提示并定期 7 日内销毁 |\n"
                    "| 外调大模型接口处理案卷 | 严禁明文发送 PII | 必须经过本地深度 PII 脱敏网关替换 | 身份证/手机号/银行卡/姓名全量脱敏 |\n\n"
                    "# 二、数据出境三大合规通道阈值（2024 促进和规范数据跨境流动规定）\n"
                    "1. 非关键信息基础设施运营者自当年 1 月 1 日起累计向境外提供 10 万人以下非敏感个人信息的，免予申报安全评估与标准合同。\n"
                    "2. 累计提供 10 万至 100 万人非敏感个人信息，或 1 万人以下敏感个人信息的，须签署《个人信息出境标准合同》并向省级网信办备案。\n"
                    "3. 涉及重要数据或累计提供超过 100 万人个人信息 / 1 万人以上敏感个人信息的，强制通过国家网信办数据出境安全评估。\n"
                ),
                created_by="seed:legal_ops",
            )

        # 7. Public Law Firm Handbook (Public clearance — accessible even to extern_client!)
        if _missing("commercial_contract_risk_guide_public.md"):
            self.ingest_document(
                title="民商事合同审查 12 项高危条款对照手册（公开版）",
                collection_id="firm_sop_templates",
                tenant_id="global",
                clearance_level="public",
                allowed_roles=["partner", "senior_lawyer", "legal_counsel", "extern_client"],
                effective_from="2026-01-15",
                tags=["合同审查", "违约金", "保证方式", "公开指引"],
                filename="commercial_contract_risk_guide_public.md",
                content_text=(
                    "# 民商事合同签署前必查高危条款速查表（面向客户与法务公开）\n"
                    "本手册汇总高频民商事合同纠纷的 6 大核心雷区与《民法典》最新裁判口径，供企业签约前自检：\n\n"
                    "| 高危条款类型 | 常见踩坑写法 | 最新法律后果（民法典口径） | 推荐改写示范 |\n"
                    "| --- | --- | --- | --- |\n"
                    "| 保证方式未约定 | 仅写“丙方提供担保”，未明示连带 | 2021 起《民法典》第686条推定为**一般保证**（享有先诉抗辩权） | 明确写明“丙方承担连带责任保证，保证期间为债务届满后二年” |\n"
                    "| 违约金畸高 | 约定日万分之十或 30% 以上违约金 | 超过实际损失 30% 可依第585条请求法院调减 | 约定“违约金为合同总额 15%，并承担维权律师费与保全保险费” |\n"
                    "| 格式免责条款 | 小字隐藏在附件背面、未加粗提示 | 依第496条未尽提示说明义务的，对方可主张**不成为合同内容** | 关键免责/限责条款黑体加粗并设独立签字栏 |\n"
                    "| 管辖地陷阱 | 约定“对方所在地法院”或“先仲裁后诉讼” | “或裁或审”导致仲裁条款无效；异地管辖大幅推高维权成本 | 明确约定“由我方住所地有管辖权的人民法院管辖” |\n"
                    "| 验收与付款脱节 | 仅写“收到发票后付款”或“终验合格付款” | 付款条件易被恶意拖延构成不正当阻止条件成就 | 增设“收货后 15 日内未书面提异议即视为验收合格” |\n"
                    "| 知识产权归属 | 委托开发合同未约定源码/专利归属 | 依第840条未约定时技术成果原则归受托方 | 明确“定制成果及源码著作权自交付起归委托方独家所有” |\n"
                ),
                created_by="seed:partner_committee",
            )

        # 8. Law Firm SOP #3: Trade Secret & Non-Compete Evidence Collection
        if _missing("trade_secret_noncompete_sop_2026.md"):
            self.ingest_document(
                title="商业秘密侵权与竞业违约穿透取证 SOP（内部版）",
                collection_id="firm_sop_templates",
                tenant_id="global",
                clearance_level="internal",
                allowed_roles=["partner", "senior_lawyer", "legal_counsel"],
                effective_from="2026-04-01",
                tags=["商业秘密", "竞业违约", "电子取证", "影子入职"],
                filename="trade_secret_noncompete_sop_2026.md",
                content_text=(
                    "# 一、商业秘密“三性”立案前证据固定清单\n"
                    "主张离职员工侵害技术秘密或经营秘密前，必须逐项补齐下列三性证据链，否则极易在秘密性环节败诉：\n\n"
                    "| 法定要件 | 必须固定的证据 | 常见败诉原因 |\n"
                    "| --- | --- | --- |\n"
                    "| 秘密性（不为公众所知悉） | 研发日志、Git 提交记录、非公知性鉴定报告 | 未明确划定“秘点边界”，泛泛主张整套代码或客户名单 |\n"
                    "| 价值性（具商业价值） | 研发投入凭证、历史成交合同、利润率测算 | 仅停留在构想阶段，无具体经济竞争优势证明 |\n"
                    "| 保密性（相应保密措施） | 分级权限日志、水印审计、离职保密协议与电脑镜像公证 | 全员无权限隔离可随意下载、未签署保密义务条款 |\n\n"
                    "# 二、竞业限制“影子入职 / 第三方代缴社保”穿透取证\n"
                    "1. 调查目标员工是否通过外包人力公司代缴社保、实际每日进入竞品办公楼打卡（公证录像连续 5 个工作日）。\n"
                    "2. 核查竞品公司对外公开的专利发明人、开源代码提交邮箱、招投标文件项目负责人及企业微信对外名片。\n"
                ),
                created_by="seed:partner_committee",
            )

        # 9. Confidential Client Dossier #2: Construction Project 42M Arrears (default tenant, visible to partner & senior_lawyer!)
        if _missing("huadong_construction_42m_dossier.md"):
            self.ingest_document(
                title="华东建工 4,200 万元建设工程欠款结算与优先受偿权卷宗（机密）",
                collection_id="client_dossiers",
                tenant_id="default",
                clearance_level="confidential",
                allowed_roles=["partner", "senior_lawyer"],
                effective_from="2026-05-20",
                tags=["建设工程", "工程欠款", "优先受偿权", "机密卷宗"],
                filename="huadong_construction_42m_dossier.md",
                content_text=(
                    "# 华东建工总承包项目欠付工程款追索核心账目（机密卷宗）\n"
                    "委托人华东建工已于 2025 年 11 月 18 日完成案涉商业综合体竣工验收并交付使用，发包方盛泰置业尚欠工程进度款与结算尾款合计 4,200 万元。\n\n"
                    "| 款项明细 | 审定金额（万元） | 到期应付日 | 优先受偿权 18 个月除斥截止日 | 拟主张逾期利率 |\n"
                    "| --- | --- | --- | --- | --- |\n"
                    "| 主体结构进度款尾差 | 2,400 万元 | 2025-11-18 | 2027-05-18（高优先级） | 1年期 LPR 1.3 倍 |\n"
                    "| 竣工结算增量签证款 | 1,350 万元 | 2026-01-15 | 2027-07-15 | 1年期 LPR |\n"
                    "| 质保金（未到期暂列） | 450 万元 | 2027-11-18 | 暂未届期，另案保留 | — |\n\n"
                    "# 诉讼策略要点\n"
                    "1. 依据《民法典》第 807 条及建工司法解释（一）第 41 条，优先受偿权 18 个月为不变除斥期间，务必在 2027-05-18 前起诉并明确主张对案涉 1-3 号楼折价或拍卖价款优先受偿（不含违约金与停窝工损失）。\n"
                    "2. 立案同步申请诉前财产保全，优先查封盛泰置业名下未售商铺及监管账户余额，避免抵押权银行抢先执行。\n"
                ),
                created_by="seed:senior_partner",
            )

        # 10. Restricted Client Dossier #3: Cross-tenant Beta Biotech (tenant: client-beta, partner only!)
        if _missing("beta_biotech_ip_dd_restricted.md"):
            self.ingest_document(
                title="Beta 生物跨境 License-out 与核心专利 FTO 尽调底稿（绝密 · 独立租户）",
                collection_id="client_dossiers",
                tenant_id="client-beta",
                clearance_level="restricted",
                allowed_roles=["partner"],
                effective_from="2026-07-10",
                tags=["跨境许可", "专利FTO", "绝密卷宗", "Beta租户"],
                filename="beta_biotech_ip_dd_restricted.md",
                content_text=(
                    "# Beta 生物海外管线授权交易绝密底稿（租户：client-beta）\n"
                    "本次 License-out 首付款 4,500 万美元 + 里程碑 3.2 亿美元。FTO 检索发现一项欧洲同族专利存在潜在侵权风险，内部应对方案：\n\n"
                    "| 风险专利号 | 覆盖区域 | 失效日 | 内部规避/谈判预案 |\n"
                    "| --- | --- | --- | --- |\n"
                    "| EP-3849210-B1 | 欧盟五国 | 2029-11-02 | 启动工艺路线 B 替代设计，同步预留 300 万美元交叉许可预算 |\n"
                    "| US-11298405 | 美国 | 2033-04-18 | 权利要求 1 存在现有技术抗辩点，备妥无效宣告检索报告 |\n\n"
                    "租户隔离声明：本文档仅限 `client-beta` 租户下的律所合伙人查阅，严禁在 `default` 或 `client-alpha` 租户中出现。\n"
                ),
                created_by="seed:managing_partner",
            )

        # 11. Multimodal Evidence #2: Scanned Contract Amendment with Stamp & Handwritten Annotation
        if _missing("equipment_amendment_handwritten_p4.png"):
            amend_uri = _svg_to_data_uri(_DEMO_CONTRACT_AMEND_SVG)
            self._insert_prebuilt_multimodal_doc(
                title="《智能产线设备采购补充协议》公章与手写批注扫描页（P4）",
                collection_id="multimodal_evidence",
                tenant_id="default",
                clearance_level="confidential",
                allowed_roles=["partner", "senior_lawyer"],
                effective_from="2026-04-12",
                filename="equipment_amendment_handwritten_p4.png",
                file_ext=".png",
                tags=["多模态证据", "合同手写批注", "印章核验", "违约金"],
                summary="包含《智能产线设备采购补充协议》第 4 页扫描件：检测到蓝色手写批注将违约金从 30% 下调至 15%（¥102万）、尾款改为终验合格后 30 日内付清，且双方代表会签并加盖红色星海科技合同专用章。",
                chunks=[
                    {
                        "modality": "image",
                        "page_no": 4,
                        "section_path": "Page 4 · 手写批注与红色合同专用章视觉检测",
                        "text": (
                            "【多模态视觉解析摘要】《智能产线设备采购补充协议》（编号 XH-EQ-2026-019，总额 ¥680 万）第 4 页扫描件。"
                            "视觉定位检测到打印条文 3.1 被划线删除，下方蓝笔手写批注明确约定：“违约金上限降至合同总额 15%（¥102万）；尾款于终验合格后 30 日内付清”，"
                            "两侧有甲乙双方代表签字及完整红色圆形“星海科技合同专用章”。依据合同解释规则，双方会签的手写修改条款效力优先于印刷格式条款。"
                        ),
                        "visual_caption": "设备采购补充协议 P4 扫描件：蓝笔手写修改违约金上限至 15%（¥102万）与终验后 30 日付尾款，含双方签字及红色合同专用章。",
                        "thumbnail_data_uri": amend_uri,
                        "bbox_hint": "handwriting:18,122,502,168 | seal:398,194,458,254",
                    },
                    {
                        "modality": "table",
                        "page_no": 4,
                        "section_path": "Page 4 · 打印原文 vs 手写批注条款比对表",
                        "text": (
                            "表格标题：补充协议第 3.1 条打印稿与手写批注比对\n"
                            "第1行：核心条款=违约金上限；打印原文=合同总额 30%（¥204万）；手写会签批注=降至合同总额 15%（¥102万）；法律效力=手写会签优先\n"
                            "第2行：核心条款=尾款支付节点；打印原文=货到后 7 日内付清；手写会签批注=终验合格后 30 日内付清；法律效力=手写会签优先\n"
                            "第3行：核心条款=签章完整性；打印原文=无批注；手写会签批注=双方代表签字+星海科技合同专用章；法律效力=合法有效\n\n"
                            "| 核心条款 | 打印原文 | 手写会签批注 | 法律效力判定 |\n"
                            "| --- | --- | --- | --- |\n"
                            "| 违约金上限 | 合同总额 30%（¥204万） | 降至合同总额 15%（¥102万） | 手写会签优先 |\n"
                            "| 尾款支付节点 | 货到后 7 日内付清 | 终验合格后 30 日内付清 | 手写会签优先 |\n"
                            "| 签章完整性 | — | 双方代表签字 + 合同专用章 | 印章清晰无涂改 |"
                        ),
                        "table_markdown": (
                            "| 核心条款 | 打印原文 | 手写会签批注 | 法律效力判定 |\n"
                            "| --- | --- | --- | --- |\n"
                            "| 违约金上限 | 合同总额 30%（¥204万） | 降至合同总额 15%（¥102万） | 手写会签优先 |\n"
                            "| 尾款支付节点 | 货到后 7 日内付清 | 终验合格后 30 日内付清 | 手写会签优先 |\n"
                            "| 签章完整性 | — | 双方代表签字 + 合同专用章 | 印章清晰无涂改 |"
                        ),
                        "table_schema": {"rows": 3, "cols": 4, "headers": ["核心条款", "打印原文", "手写会签批注", "法律效力判定"]},
                        "thumbnail_data_uri": amend_uri,
                    },
                ],
                created_by="seed:evidence_pipeline",
            )

        # 12. Multimodal Evidence #3: Public Capital Contribution & 60-Day Call Notice Scan (visible even to extern_client!)
        if _missing("shareholder_capital_voucher_2026.png"):
            cap_uri = _svg_to_data_uri(_DEMO_CAPITAL_VOUCHER_SVG)
            self._insert_prebuilt_multimodal_doc(
                title="新公司法股东出资实缴明细与 60 日催缴凭证扫描件（公开示例）",
                collection_id="multimodal_evidence",
                tenant_id="global",
                clearance_level="public",
                allowed_roles=["partner", "senior_lawyer", "legal_counsel", "extern_client"],
                effective_from="2026-08-01",
                filename="shareholder_capital_voucher_2026.png",
                file_ext=".png",
                tags=["多模态证据", "股东实缴", "催缴失权", "公开示例"],
                summary="包含云帆智能有限公司 1,000 万元注册资本实缴核对单扫描件（带红色财务收款复核章）及结构化明细表：显示原股东李某 150 万元未届期股权转让后逾期未缴，已启动 60 日书面催缴宽限期。",
                chunks=[
                    {
                        "modality": "image",
                        "page_no": 1,
                        "section_path": "Page 1 · 股东实缴核对单与财务复核章扫描件",
                        "text": (
                            "【多模态视觉解析摘要】云帆智能有限公司（2022 年设立，注册资本 1,000 万元）2026-08-01 股东出资核对单扫描件。"
                            "右下角加盖红色矩形“财务收款复核章（2026-08-01）”。明细显示陈启明（600万）、启航创投（250万）已足额实缴，"
                            "原股东李某转让的 150 万元出资逾期未实缴，已触发《公司法》第 52 条 60 日书面催缴宽限期及第 88 条转让人补充责任预警。"
                        ),
                        "visual_caption": "股东出资实缴核对单与催缴通知扫描件，含红色财务收款复核章，标红显示 150 万元逾期出资进入 60 日书面催缴宽限期。",
                        "thumbnail_data_uri": cap_uri,
                        "bbox_hint": "table:16,78,504,178 | stamp:404,198,498,242",
                    },
                    {
                        "modality": "table",
                        "page_no": 1,
                        "section_path": "Page 1 · 股东认缴与实缴明细表（Layout OCR 还原）",
                        "text": (
                            "表格标题：云帆智能股东认缴与实缴状态表\n"
                            "第1行：股东名称=陈启明（大股东）；认缴金额=¥600万；已实缴=¥600万；调整后实缴截止=已完成；状态=足额实缴\n"
                            "第2行：股东名称=启航创投基金；认缴金额=¥250万；已实缴=¥250万；调整后实缴截止=已完成；状态=足额实缴\n"
                            "第3行：股东名称=李某（原股东已转）；认缴金额=¥150万；已实缴=¥0（逾期）；调整后实缴截止=2032-06-30；状态=催缴宽限60日\n\n"
                            "| 股东名称 | 认缴金额 | 已实缴 | 调整后实缴截止 | 状态 |\n"
                            "| --- | --- | --- | --- | --- |\n"
                            "| 陈启明（大股东） | ¥600万 | ¥600万 | 已完成 | 足额实缴 |\n"
                            "| 启航创投基金 | ¥250万 | ¥250万 | 已完成 | 足额实缴 |\n"
                            "| 李某（原股东已转） | ¥150万 | ¥0（逾期） | 2032-06-30 | 催缴宽限60日 |"
                        ),
                        "table_markdown": (
                            "| 股东名称 | 认缴金额 | 已实缴 | 调整后实缴截止 | 状态 |\n"
                            "| --- | --- | --- | --- | --- |\n"
                            "| 陈启明（大股东） | ¥600万 | ¥600万 | 已完成 | 足额实缴 |\n"
                            "| 启航创投基金 | ¥250万 | ¥250万 | 已完成 | 足额实缴 |\n"
                            "| 李某（原股东已转） | ¥150万 | ¥0（逾期） | 2032-06-30 | 催缴宽限60日 |"
                        ),
                        "table_schema": {"rows": 3, "cols": 5, "headers": ["股东名称", "认缴金额", "已实缴", "调整后实缴截止", "状态"]},
                        "thumbnail_data_uri": cap_uri,
                    },
                ],
                created_by="seed:evidence_pipeline",
            )

    def _insert_prebuilt_multimodal_doc(
        self,
        *,
        title: str,
        collection_id: str,
        tenant_id: str,
        clearance_level: str,
        allowed_roles: list[str],
        effective_from: str,
        filename: str,
        file_ext: str,
        tags: list[str],
        summary: str,
        chunks: list[dict[str, Any]],
        created_by: str,
    ) -> dict[str, Any]:
        doc_id = f"kbdoc-{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        full_text = "\n".join(c.get("text", "") for c in chunks)
        sha = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
        mask = ConsultationMask()
        mask.text(full_text)
        pii_audit = mask.audit_summary(restored_locally=True)
        modalities = sorted({str(c.get("modality") or "text") for c in chunks})
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO kb_documents (
                    id, collection_id, title, filename, file_ext, tenant_id, clearance_level,
                    allowed_roles_json, status, version, superseded_by, effective_from, effective_to,
                    source_sha256, modalities_json, tags_json, pii_detected_count, pii_types_json,
                    summary, created_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', 1, '', ?, '', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    collection_id,
                    title,
                    filename,
                    file_ext,
                    tenant_id,
                    clearance_level,
                    json.dumps(allowed_roles, ensure_ascii=False),
                    effective_from,
                    sha,
                    json.dumps(modalities, ensure_ascii=False),
                    json.dumps(tags, ensure_ascii=False),
                    int(pii_audit.get("masked_identifiers") or 0),
                    json.dumps(pii_audit.get("entity_counts") or {}, ensure_ascii=False),
                    summary,
                    created_by,
                    now,
                    now,
                ),
            )
            for idx, chunk in enumerate(chunks, start=1):
                cid = f"{doc_id}::c{idx:03d}"
                conn.execute(
                    """
                    INSERT INTO kb_chunks (
                        id, doc_id, collection_id, chunk_index, modality, page_no, section_path,
                        text, table_markdown, table_schema_json, visual_caption, thumbnail_data_uri,
                        bbox_hint, embedding_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?)
                    """,
                    (
                        cid,
                        doc_id,
                        collection_id,
                        idx,
                        str(chunk.get("modality") or "text"),
                        int(chunk.get("page_no") or 1),
                        str(chunk.get("section_path") or ""),
                        str(chunk.get("text") or ""),
                        str(chunk.get("table_markdown") or ""),
                        json.dumps(chunk.get("table_schema") or {}, ensure_ascii=False),
                        str(chunk.get("visual_caption") or ""),
                        str(chunk.get("thumbnail_data_uri") or ""),
                        str(chunk.get("bbox_hint") or ""),
                        now,
                    ),
                )
        return self.get_document(doc_id) or {"id": doc_id}

    def _is_doc_authorized(
        self,
        doc: dict[str, Any],
        *,
        role: str,
        tenant_id: str,
        as_of_date: str | None = None,
        include_inactive: bool = False,
    ) -> tuple[bool, str]:
        """Deterministic Pre-Retrieval RBAC + Tenant + Temporal Validity gate."""
        if not include_inactive and str(doc.get("status") or "active") != "active":
            return False, "status_inactive"

        profile = ROLE_PROFILES.get(role) or ROLE_PROFILES["extern_client"]
        role_rank = CLEARANCE_ORDER.get(profile["max_clearance"], 0)
        doc_clearance = str(doc.get("clearance_level") or "internal").lower()
        doc_rank = CLEARANCE_ORDER.get(doc_clearance, 1)
        if doc_rank > role_rank:
            return False, "clearance_denied"

        allowed_roles = doc.get("allowed_roles")
        if isinstance(allowed_roles, str):
            try:
                allowed_roles = json.loads(allowed_roles)
            except Exception:
                allowed_roles = []
        if allowed_roles and role not in allowed_roles:
            return False, "role_not_in_acl"

        doc_tenant = str(doc.get("tenant_id") or "default").strip() or "default"
        req_tenant = str(tenant_id or "default").strip() or "default"
        if not profile.get("cross_tenant") and doc_tenant not in {"global", req_tenant}:
            return False, "tenant_isolated"

        check_date = (as_of_date or "").strip()
        if check_date:
            eff_from = str(doc.get("effective_from") or "").strip()
            eff_to = str(doc.get("effective_to") or "").strip()
            if eff_from and check_date < eff_from:
                return False, "not_yet_effective"
            if eff_to and check_date > eff_to:
                return False, "expired"

        return True, "allowed"

    def _row_to_doc(self, row: sqlite3.Row, *, chunk_count: int | None = None, collection_name: str | None = None) -> dict[str, Any]:
        d = dict(row)
        d["allowed_roles"] = json.loads(d.pop("allowed_roles_json", "[]") or "[]")
        d["modalities"] = json.loads(d.pop("modalities_json", "[]") or "[]")
        d["tags"] = json.loads(d.pop("tags_json", "[]") or "[]")
        d["pii_types"] = json.loads(d.pop("pii_types_json", "{}") or "{}")
        d["clearance_label"] = CLEARANCE_LABELS.get(d.get("clearance_level", ""), d.get("clearance_level", ""))
        if chunk_count is not None:
            d["chunk_count"] = int(chunk_count)
        if collection_name is not None:
            d["collection_name"] = collection_name
        return d

    def _row_to_chunk(self, row: sqlite3.Row) -> dict[str, Any]:
        c = dict(row)
        c["table_schema"] = json.loads(c.pop("table_schema_json", "{}") or "{}")
        c["has_embedding"] = bool(c.pop("embedding_json", ""))
        c["modality_label"] = MODALITY_LABELS.get(c.get("modality", "text"), c.get("modality", "text"))
        return c

    def _log_audit(
        self,
        *,
        action: str,
        actor_role: str,
        tenant_id: str,
        query_preview: str = "",
        returned_count: int = 0,
        acl_filtered_count: int = 0,
        doc_ids: list[str] | None = None,
        conn: sqlite3.Connection | None = None,
    ) -> str:
        audit_id = f"aud-{uuid.uuid4().hex[:10]}"
        params = (
            audit_id,
            action,
            actor_role,
            tenant_id,
            str(query_preview or "")[:120],
            int(returned_count),
            int(acl_filtered_count),
            json.dumps(list(dict.fromkeys(doc_ids or []))[:12], ensure_ascii=False),
            _utc_now(),
        )
        sql = """
            INSERT INTO kb_audit_logs
            (id, action, actor_role, tenant_id, query_preview, returned_count, acl_filtered_count, doc_ids_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        if conn is not None:
            conn.execute(sql, params)
        else:
            with self._connect() as c:
                c.execute(sql, params)
        return audit_id

    def ingest_document(
        self,
        *,
        title: str,
        collection_id: str = "compliance_redlines",
        tenant_id: str = "default",
        clearance_level: str = "internal",
        allowed_roles: list[str] | None = None,
        effective_from: str = "",
        effective_to: str = "",
        tags: list[str] | None = None,
        filename: str = "",
        content_base64: str = "",
        content_text: str = "",
        visual_caption_hint: str = "",
        use_vlm: bool = False,
        client: Any = None,
        vlm_model: str = "qwen-vl-plus",
        embedder: Any = None,
        created_by: str = "user",
    ) -> dict[str, Any]:
        """Dual-Track Multimodal Ingestion with incremental versioning, PII scan, and optional dense indexing."""
        if not self._initialized:
            self.initialize(seed_demo=False)

        clean_title = str(title or "").strip()
        if not clean_title:
            clean_title = Path(filename).stem if filename else "未命名企业文档"
        clean_clearance = str(clearance_level or "internal").strip().lower()
        if clean_clearance not in CLEARANCE_ORDER:
            raise ValueError(f"无效密级：{clearance_level}")

        clean_roles = [r for r in (allowed_roles or []) if r in ROLE_PROFILES]
        if not clean_roles:
            min_rank = CLEARANCE_ORDER[clean_clearance]
            clean_roles = [r for r, p in ROLE_PROFILES.items() if CLEARANCE_ORDER[p["max_clearance"]] >= min_rank]

        blocks: list[dict[str, Any]] = []
        raw_bytes = b""
        file_ext = Path(filename or "").suffix.lower()

        if content_base64:
            payload_b64 = content_base64.split(",", 1)[1] if "," in content_base64 else content_base64
            try:
                raw_bytes = base64.b64decode(payload_b64, validate=True)
            except Exception as exc:
                raise ValueError(f"文件 Base64 解码失败：{exc}") from exc
            file_ext = _validate_kb_upload(filename or "upload.txt", raw_bytes)

            if file_ext in IMAGE_EXTENSIONS:
                mime = _IMAGE_MIME.get(file_ext, "image/png")
                thumb_uri = (
                    f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
                    if len(raw_bytes) <= MAX_THUMBNAIL_BYTES
                    else _svg_to_data_uri(
                        f'<svg xmlns="http://www.w3.org/2000/svg" width="360" height="140"><rect width="360" height="140" rx="8" fill="#edf2f8" stroke="#cbd5e1"/>'
                        f'<text x="18" y="55" fill="#233e68" font-family="sans-serif" font-size="13" font-weight="bold">图像证据已归档（{len(raw_bytes)//1024} KB）</text>'
                        f'<text x="18" y="85" fill="#64748b" font-family="sans-serif" font-size="11">{clean_title[:28]}</text></svg>'
                    )
                )
                ocr_text = ""
                if use_vlm and client is not None:
                    try:
                        ocr_text, _ = _vision_ocr(client, raw_bytes, file_ext)
                    except Exception:
                        ocr_text = ""
                combined_caption = "\n".join(x for x in [visual_caption_hint.strip(), ocr_text.strip(), content_text.strip()] if x).strip()
                if not combined_caption:
                    combined_caption = f"图像证据《{clean_title}》（{filename}，{len(raw_bytes)} 字节），已保存视觉缩略图；可补充说明或开启 Qwen-VL 自动识别。"
                blocks.append(
                    {
                        "modality": "image",
                        "page_no": 1,
                        "section_path": "Page 1 · 视觉图像与 VLM 解析",
                        "text": combined_caption,
                        "visual_caption": combined_caption[:320],
                        "thumbnail_data_uri": thumb_uri,
                        "bbox_hint": "full_image",
                    }
                )
                # If OCR/caption also contains a Markdown table, split it out as a dedicated table chunk
                for extra in _parse_markdown_multimodal_blocks(combined_caption):
                    if extra.get("modality") == "table":
                        extra["thumbnail_data_uri"] = thumb_uri
                        blocks.append(extra)
            elif file_ext == ".docx":
                blocks = _extract_docx_multimodal_blocks(raw_bytes)
            elif file_ext == ".pdf":
                pdf_text, pdf_pages = _extract_pdf_text(raw_bytes)
                if pdf_text.strip():
                    blocks = _parse_markdown_multimodal_blocks(pdf_text)
                    for b in blocks:
                        if pdf_pages and b.get("page_no", 1) > pdf_pages:
                            b["page_no"] = pdf_pages
                else:
                    blocks = [
                        {
                            "modality": "scan_page",
                            "page_no": 1,
                            "section_path": "Page 1 · 扫描版 PDF",
                            "text": visual_caption_hint.strip() or f"扫描版 PDF《{clean_title}》（未检出文本层，建议结合 VLM/OCR 补充文字说明）。",
                            "visual_caption": visual_caption_hint.strip() or "扫描版 PDF 占位块",
                        }
                    ]
            elif file_ext in {".csv", ".tsv"}:
                decoded = raw_bytes.decode("utf-8", errors="replace")
                blocks = _parse_csv_multimodal_blocks(decoded, delimiter="\t" if file_ext == ".tsv" else ",", title=clean_title)
            else:
                decoded = raw_bytes.decode("utf-8", errors="replace")
                blocks = _parse_markdown_multimodal_blocks(decoded)
        elif content_text.strip():
            file_ext = file_ext or ".md"
            blocks = _parse_markdown_multimodal_blocks(content_text)
            if visual_caption_hint.strip():
                blocks.insert(
                    0,
                    {
                        "modality": "image",
                        "page_no": 1,
                        "section_path": "视觉说明 / 图像标注",
                        "text": visual_caption_hint.strip(),
                        "visual_caption": visual_caption_hint.strip()[:320],
                    },
                )
        else:
            raise ValueError("请上传文件或输入文档正文/Markdown 表格内容。")

        if not blocks:
            raise ValueError("未能从文档中解析出有效内容块。")

        full_text = "\n".join(str(b.get("text") or "") for b in blocks)
        sha = hashlib.sha256(raw_bytes if raw_bytes else full_text.encode("utf-8")).hexdigest()
        mask = ConsultationMask()
        mask.text(full_text)
        pii_audit = mask.audit_summary(restored_locally=True)
        modalities = sorted({str(b.get("modality") or "text") for b in blocks})
        summary = re.sub(r"\s+", " ", full_text).strip()[:160]

        # Optional dense embeddings via Qwen3.7 API embedder (best-effort, never blocks local ingest)
        chunk_vectors: list[list[float]] = [[] for _ in blocks]
        if embedder is not None and hasattr(embedder, "encode_queries"):
            try:
                vecs = embedder.encode_queries([f"{clean_title} {b['text'][:600]}" for b in blocks])
                if vecs is not None and len(vecs) == len(blocks):
                    chunk_vectors = [np.asarray(v, dtype="float32").tolist() for v in vecs]
            except Exception:
                pass

        doc_id = f"kbdoc-{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        clean_tags = [str(t).strip() for t in (tags or []) if str(t).strip()][:12]
        eff_from = str(effective_from or "").strip() or _today_str()
        eff_to = str(effective_to or "").strip()

        with self._lock, self._connect() as conn:
            # Verify collection exists (auto-fallback to compliance_redlines if unknown)
            col_row = conn.execute("SELECT id FROM kb_collections WHERE id = ?", (collection_id,)).fetchone()
            if col_row is None:
                collection_id = "compliance_redlines"

            # Temporal versioning: supersede previous active versions of the same (collection, title, tenant)
            prev_rows = conn.execute(
                """
                SELECT id, version FROM kb_documents
                WHERE collection_id = ? AND title = ? AND tenant_id = ? AND status = 'active'
                ORDER BY version DESC
                """,
                (collection_id, clean_title, tenant_id or "default"),
            ).fetchall()
            next_version = (int(prev_rows[0]["version"]) + 1) if prev_rows else 1
            for prev in prev_rows:
                conn.execute(
                    "UPDATE kb_documents SET status = 'superseded', superseded_by = ?, updated_at = ? WHERE id = ?",
                    (doc_id, now, prev["id"]),
                )

            conn.execute(
                """
                INSERT INTO kb_documents (
                    id, collection_id, title, filename, file_ext, tenant_id, clearance_level,
                    allowed_roles_json, status, version, superseded_by, effective_from, effective_to,
                    source_sha256, modalities_json, tags_json, pii_detected_count, pii_types_json,
                    summary, created_by, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, '', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    collection_id,
                    clean_title,
                    filename or f"{clean_title}{file_ext}",
                    file_ext,
                    tenant_id or "default",
                    clean_clearance,
                    json.dumps(clean_roles, ensure_ascii=False),
                    next_version,
                    eff_from,
                    eff_to,
                    sha,
                    json.dumps(modalities, ensure_ascii=False),
                    json.dumps(clean_tags, ensure_ascii=False),
                    int(pii_audit.get("masked_identifiers") or 0),
                    json.dumps(pii_audit.get("entity_counts") or {}, ensure_ascii=False),
                    summary,
                    created_by,
                    now,
                    now,
                ),
            )
            for idx, (blk, vec) in enumerate(zip(blocks, chunk_vectors), start=1):
                cid = f"{doc_id}::c{idx:03d}"
                conn.execute(
                    """
                    INSERT INTO kb_chunks (
                        id, doc_id, collection_id, chunk_index, modality, page_no, section_path,
                        text, table_markdown, table_schema_json, visual_caption, thumbnail_data_uri,
                        bbox_hint, embedding_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cid,
                        doc_id,
                        collection_id,
                        idx,
                        str(blk.get("modality") or "text"),
                        int(blk.get("page_no") or 1),
                        str(blk.get("section_path") or ""),
                        str(blk.get("text") or ""),
                        str(blk.get("table_markdown") or ""),
                        json.dumps(blk.get("table_schema") or {}, ensure_ascii=False),
                        str(blk.get("visual_caption") or ""),
                        str(blk.get("thumbnail_data_uri") or ""),
                        str(blk.get("bbox_hint") or ""),
                        json.dumps(vec) if vec else "",
                        now,
                    ),
                )
            self._log_audit(
                action="ingest",
                actor_role=created_by,
                tenant_id=tenant_id or "default",
                query_preview=f"入库《{clean_title}》v{next_version}（{len(blocks)} 块）",
                returned_count=len(blocks),
                doc_ids=[doc_id],
                conn=conn,
            )

        return self.get_document(doc_id) or {"id": doc_id}

    def list_documents(
        self,
        *,
        role: str = "partner",
        tenant_id: str = "default",
        collection_id: str | None = None,
        modality: str | None = None,
        include_inactive: bool = False,
    ) -> dict[str, Any]:
        if not self._initialized:
            self.initialize()
        with self._lock, self._connect() as conn:
            col_names = {r["id"]: r["name"] for r in conn.execute("SELECT id, name FROM kb_collections").fetchall()}
            chunk_counts = {
                r["doc_id"]: r["cnt"]
                for r in conn.execute("SELECT doc_id, COUNT(*) AS cnt FROM kb_chunks GROUP BY doc_id").fetchall()
            }
            rows = conn.execute("SELECT * FROM kb_documents ORDER BY updated_at DESC, created_at DESC").fetchall()

        visible: list[dict[str, Any]] = []
        hidden_by_acl = 0
        for row in rows:
            doc = self._row_to_doc(
                row,
                chunk_count=chunk_counts.get(row["id"], 0),
                collection_name=col_names.get(row["collection_id"], row["collection_id"]),
            )
            if collection_id and doc["collection_id"] != collection_id:
                continue
            if modality and modality not in (doc.get("modalities") or []):
                continue
            ok, reason = self._is_doc_authorized(doc, role=role, tenant_id=tenant_id, include_inactive=include_inactive)
            if not ok:
                if reason in {"clearance_denied", "role_not_in_acl", "tenant_isolated"}:
                    hidden_by_acl += 1
                continue
            visible.append(doc)
        return {
            "role": role,
            "role_profile": ROLE_PROFILES.get(role, ROLE_PROFILES["extern_client"]),
            "tenant_id": tenant_id,
            "documents": visible,
            "visible_count": len(visible),
            "acl_hidden_count": hidden_by_acl,
        }

    def get_document(self, doc_id: str, *, role: str | None = None, tenant_id: str = "default") -> dict[str, Any] | None:
        if not self._initialized:
            self.initialize()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM kb_documents WHERE id = ?", (doc_id,)).fetchone()
            if row is None:
                return None
            col = conn.execute("SELECT name, authority_tier FROM kb_collections WHERE id = ?", (row["collection_id"],)).fetchone()
            chunks = conn.execute(
                "SELECT * FROM kb_chunks WHERE doc_id = ? ORDER BY chunk_index ASC", (doc_id,)
            ).fetchall()
        doc = self._row_to_doc(row, chunk_count=len(chunks), collection_name=col["name"] if col else row["collection_id"])
        if role is not None:
            ok, reason = self._is_doc_authorized(doc, role=role, tenant_id=tenant_id, include_inactive=True)
            if not ok:
                raise PermissionError(f"当前角色（{role}）无权查看该文档（原因：{reason}）。")
        doc["authority_tier"] = col["authority_tier"] if col else "private"
        doc["chunks"] = [self._row_to_chunk(c) for c in chunks]
        return doc

    def delete_document(self, doc_id: str, *, hard: bool = False, actor_role: str = "partner") -> dict[str, Any] | None:
        """Lightfoot-style deterministic soft-archive or zero-LLM cascade hard delete."""
        if not self._initialized:
            self.initialize()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT id, title, tenant_id FROM kb_documents WHERE id = ?", (doc_id,)).fetchone()
            if row is None:
                return None
            chunk_cnt = conn.execute("SELECT COUNT(*) FROM kb_chunks WHERE doc_id = ?", (doc_id,)).fetchone()[0]
            if hard:
                conn.execute("DELETE FROM kb_chunks WHERE doc_id = ?", (doc_id,))
                conn.execute("DELETE FROM kb_documents WHERE id = ?", (doc_id,))
                mode = "hard_deleted"
            else:
                conn.execute(
                    "UPDATE kb_documents SET status = 'archived', updated_at = ? WHERE id = ?",
                    (_utc_now(), doc_id),
                )
                mode = "soft_archived"
            self._log_audit(
                action=mode,
                actor_role=actor_role,
                tenant_id=row["tenant_id"],
                query_preview=f"删除/归档《{row['title']}》（{chunk_cnt} 块）",
                returned_count=chunk_cnt,
                doc_ids=[doc_id],
                conn=conn,
            )
        return {"id": doc_id, "title": row["title"], "mode": mode, "affected_chunks": int(chunk_cnt)}

    def search(
        self,
        query: str,
        *,
        role: str = "senior_lawyer",
        tenant_id: str = "default",
        collection_ids: list[str] | None = None,
        modalities: list[str] | None = None,
        as_of_date: str | None = None,
        top_k: int = 5,
        embedder: Any = None,
        record_audit: bool = True,
    ) -> dict[str, Any]:
        """Pre-Retrieval RBAC-filtered Hybrid Search (CJK Bigram BM25 + optional Dense RRF)."""
        if not self._initialized:
            self.initialize()

        q_tokens = _tokenize_zh(query)
        q_counts = Counter(q_tokens)
        col_filter = set(collection_ids or [])
        mod_filter = set(modalities or [])

        with self._lock, self._connect() as conn:
            collections = {r["id"]: dict(r) for r in conn.execute("SELECT * FROM kb_collections").fetchall()}
            doc_rows = conn.execute("SELECT * FROM kb_documents WHERE status = 'active'").fetchall()
            chunk_rows = conn.execute("SELECT * FROM kb_chunks").fetchall()

        authorized_docs: dict[str, dict[str, Any]] = {}
        unauthorized_docs: dict[str, dict[str, Any]] = {}
        for row in doc_rows:
            doc = self._row_to_doc(row, collection_name=(collections.get(row["collection_id"]) or {}).get("name", row["collection_id"]))
            if col_filter and doc["collection_id"] not in col_filter:
                continue
            ok, reason = self._is_doc_authorized(doc, role=role, tenant_id=tenant_id, as_of_date=as_of_date)
            if ok:
                authorized_docs[doc["id"]] = doc
            elif reason in {"clearance_denied", "role_not_in_acl", "tenant_isolated"}:
                unauthorized_docs[doc["id"]] = doc

        # Pre-filter chunks strictly BEFORE scoring
        auth_chunks: list[tuple[dict[str, Any], dict[str, Any], list[str], str]] = []
        blocked_match_chunks = 0
        blocked_doc_titles: set[str] = set()

        for row in chunk_rows:
            did = row["doc_id"]
            if mod_filter and row["modality"] not in mod_filter:
                continue
            if did in authorized_docs:
                doc = authorized_docs[did]
                searchable = f"{doc['title']} {' '.join(doc.get('tags') or [])} {row['section_path']} {row['visual_caption']} {row['text']}"
                auth_chunks.append((dict(row), doc, _tokenize_zh(searchable), row["embedding_json"]))
            elif did in unauthorized_docs and q_tokens:
                # Only count blocked chunks that would actually have matched lexical terms (for truthful RBAC audit)
                doc = unauthorized_docs[did]
                searchable = f"{doc['title']} {' '.join(doc.get('tags') or [])} {row['text'][:600]}"
                overlap = set(q_tokens) & set(_tokenize_zh(searchable))
                if len(overlap) >= min(2, max(1, len(set(q_tokens)))):
                    blocked_match_chunks += 1
                    blocked_doc_titles.add(doc["clearance_level"])

        if not auth_chunks or not q_tokens:
            audit_id = (
                self._log_audit(
                    action="search",
                    actor_role=role,
                    tenant_id=tenant_id,
                    query_preview=query,
                    returned_count=0,
                    acl_filtered_count=blocked_match_chunks,
                )
                if record_audit
                else ""
            )
            return {
                "query": query,
                "role": role,
                "tenant_id": tenant_id,
                "hits": [],
                "acl_filtered_count": blocked_match_chunks,
                "blocked_clearances": sorted(blocked_doc_titles),
                "authorized_chunk_pool": len(auth_chunks),
                "audit_id": audit_id,
            }

        # Compute BM25 over strictly authorized chunks only
        n_docs = len(auth_chunks)
        df: Counter[str] = Counter()
        doc_tfs: list[Counter[str]] = []
        doc_lens: list[int] = []
        for _, _, toks, _ in auth_chunks:
            tf = Counter(toks)
            doc_tfs.append(tf)
            doc_lens.append(len(toks) or 1)
            for t in tf.keys():
                df[t] += 1
        avgdl = sum(doc_lens) / max(1, n_docs)

        k1 = 1.5
        b = 0.75
        bm25_scores: list[float] = []
        for tf, dl in zip(doc_tfs, doc_lens):
            score = 0.0
            for term, qf in q_counts.items():
                freq = tf.get(term, 0)
                if not freq:
                    continue
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
                score += idf * ((freq * (k1 + 1.0)) / denom) * (1.0 + 0.15 * min(qf - 1, 3))
            bm25_scores.append(score)

        # Optional Dense similarity over authorized chunks that carry stored vectors
        dense_scores = [0.0] * n_docs
        has_any_vec = any(bool(emb_json) for _, _, _, emb_json in auth_chunks)
        if has_any_vec and embedder is not None and hasattr(embedder, "encode_queries"):
            try:
                q_vec = embedder.encode_queries([query])[0]
                q_norm = np.linalg.norm(q_vec) or 1.0
                q_unit = q_vec / q_norm
                for i, (_, _, _, emb_json) in enumerate(auth_chunks):
                    if not emb_json:
                        continue
                    v = np.asarray(json.loads(emb_json), dtype="float32")
                    if v.shape == q_unit.shape:
                        dense_scores[i] = float(np.dot(q_unit, v / (np.linalg.norm(v) or 1.0)))
            except Exception:
                pass

        # Fuse BM25 + Dense via RRF (falling back smoothly to BM25 when chunks have no dense vectors)
        bm25_order = sorted(range(n_docs), key=lambda i: bm25_scores[i], reverse=True)
        dense_order = sorted(range(n_docs), key=lambda i: dense_scores[i], reverse=True) if any(s > 0 for s in dense_scores) else []
        bm25_rank = {idx: r for r, idx in enumerate(bm25_order, start=1) if bm25_scores[idx] > 0}
        dense_rank = {idx: r for r, idx in enumerate(dense_order, start=1) if dense_scores[idx] > 0.25}

        scored: list[tuple[float, int]] = []
        for idx in range(n_docs):
            if idx not in bm25_rank and idx not in dense_rank:
                continue
            rrf = (1.0 / (40 + bm25_rank[idx]) if idx in bm25_rank else 0.0) + (
                1.0 / (40 + dense_rank[idx]) if idx in dense_rank else 0.0
            )
            # Modality boost: structured tables/images carry dense facts so break ties cleanly
            mod = auth_chunks[idx][0].get("modality")
            if mod in {"table", "image"}:
                rrf *= 1.04
            scored.append((rrf, idx))

        scored.sort(key=lambda pair: (pair[0], bm25_scores[pair[1]]), reverse=True)
        top_hits: list[dict[str, Any]] = []
        hit_doc_ids: list[str] = []

        for rrf_score, idx in scored[: max(1, int(top_k))]:
            raw_chunk, doc, _, _ = auth_chunks[idx]
            col_meta = collections.get(doc["collection_id"]) or {}
            mod = str(raw_chunk.get("modality") or "text")
            scope = "multimodal_evidence" if (doc["collection_id"] == "multimodal_evidence" or mod in {"image", "scan_page"}) else "private_kb"
            hit_doc_ids.append(doc["id"])
            loc_label = raw_chunk["section_path"] or f"P{raw_chunk['page_no']}"
            top_hits.append(
                {
                    "chunk_id": raw_chunk["id"],
                    "doc_id": doc["id"],
                    "title": f"{doc['title']}（{loc_label}）",
                    "doc_title": doc["title"],
                    "corpus": scope,
                    "knowledge_scope": scope,
                    "modality": mod,
                    "modality_label": MODALITY_LABELS.get(mod, mod),
                    "collection_id": doc["collection_id"],
                    "collection_name": col_meta.get("name", doc["collection_id"]),
                    "authority_tier": col_meta.get("authority_tier", "private"),
                    "clearance_level": doc["clearance_level"],
                    "clearance_label": doc["clearance_label"],
                    "tenant_id": doc["tenant_id"],
                    "version": doc["version"],
                    "effective_date": doc.get("effective_from") or "",
                    "page_no": int(raw_chunk.get("page_no") or 1),
                    "section": raw_chunk.get("section_path") or "",
                    "text": raw_chunk["text"],
                    "table_markdown": raw_chunk.get("table_markdown") or "",
                    "table_schema": json.loads(raw_chunk.get("table_schema_json") or "{}"),
                    "visual_caption": raw_chunk.get("visual_caption") or "",
                    "thumbnail_data_uri": raw_chunk.get("thumbnail_data_uri") or "",
                    "bbox_hint": raw_chunk.get("bbox_hint") or "",
                    "score": round(float(bm25_scores[idx]), 4),
                    "dense_score": round(float(dense_scores[idx]), 4),
                    "rrf": round(float(rrf_score), 5),
                }
            )

        audit_id = (
            self._log_audit(
                action="search",
                actor_role=role,
                tenant_id=tenant_id,
                query_preview=query,
                returned_count=len(top_hits),
                acl_filtered_count=blocked_match_chunks,
                doc_ids=hit_doc_ids,
            )
            if record_audit
            else ""
        )

        return {
            "query": query,
            "role": role,
            "role_profile": ROLE_PROFILES.get(role, ROLE_PROFILES["extern_client"]),
            "tenant_id": tenant_id,
            "hits": top_hits,
            "acl_filtered_count": blocked_match_chunks,
            "blocked_clearances": sorted(blocked_doc_titles),
            "authorized_chunk_pool": len(auth_chunks),
            "audit_id": audit_id,
        }

    def list_audit_logs(self, *, limit: int = 20) -> list[dict[str, Any]]:
        if not self._initialized:
            self.initialize()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM kb_audit_logs ORDER BY created_at DESC LIMIT ?", (max(1, min(100, int(limit))),)
            ).fetchall()
        logs = []
        for r in rows:
            d = dict(r)
            d["doc_ids"] = json.loads(d.pop("doc_ids_json", "[]") or "[]")
            logs.append(d)
        return logs

    def overview(self, *, role: str = "partner", tenant_id: str = "default") -> dict[str, Any]:
        if not self._initialized:
            self.initialize()
        with self._lock, self._connect() as conn:
            collections = [dict(r) for r in conn.execute("SELECT * FROM kb_collections ORDER BY id").fetchall()]
            docs = conn.execute("SELECT * FROM kb_documents WHERE status = 'active'").fetchall()
            chunks = conn.execute("SELECT doc_id, modality, collection_id FROM kb_chunks").fetchall()

        active_doc_ids = {r["id"] for r in docs}
        by_collection: Counter[str] = Counter()
        by_clearance: Counter[str] = Counter()
        by_modality: Counter[str] = Counter()
        visible_docs = 0
        acl_hidden = 0

        for r in docs:
            d = self._row_to_doc(r)
            by_collection[d["collection_id"]] += 1
            by_clearance[d["clearance_level"]] += 1
            ok, reason = self._is_doc_authorized(d, role=role, tenant_id=tenant_id)
            if ok:
                visible_docs += 1
            elif reason in {"clearance_denied", "role_not_in_acl", "tenant_isolated"}:
                acl_hidden += 1

        active_chunk_count = 0
        for c in chunks:
            if c["doc_id"] in active_doc_ids:
                active_chunk_count += 1
                by_modality[c["modality"]] += 1

        for col in collections:
            col["doc_count"] = by_collection.get(col["id"], 0)
            col["default_clearance_label"] = CLEARANCE_LABELS.get(col["default_clearance"], col["default_clearance"])

        return {
            "total_active_documents": len(docs),
            "total_active_chunks": active_chunk_count,
            "visible_documents_for_role": visible_docs,
            "acl_hidden_for_role": acl_hidden,
            "collections": collections,
            "clearance_distribution": dict(by_clearance),
            "modality_distribution": {
                k: {"count": by_modality.get(k, 0), "label": v} for k, v in MODALITY_LABELS.items()
            },
            "roles": list(ROLE_PROFILES.values()),
            "recent_audit_logs": self.list_audit_logs(limit=12),
        }
