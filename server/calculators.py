"""Deterministic PRC legal calculators with explicit statutory basis and formulas.

Never let an LLM perform statutory arithmetic mentally. Each calculator accepts
explicitly confirmed inputs, returns verifiable step-by-step formulas, cites
the exact statute version, and flags edge cases that require manual review.
"""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from typing import Any


CALCULATOR_CATALOG: list[dict[str, Any]] = [
    {
        "id": "labor_severance",
        "name": "劳动经济补偿 / 赔偿金（N / N+1 / 2N）",
        "statute": "《中华人民共和国劳动合同法》（2012年修正）第40、46、47、87条",
        "summary": "按入离职日期精确折算工龄 N，支持 3 倍社平封顶及 12 年上限规则。",
        "fields": [
            {"name": "monthly_wage", "label": "离职前12个月平均应发月工资（元）", "type": "number", "required": True, "placeholder": "12000"},
            {"name": "start_date", "label": "入职日期（YYYY-MM-DD）", "type": "date", "required": False, "placeholder": "2021-03-01"},
            {"name": "end_date", "label": "解除/终止日期（YYYY-MM-DD）", "type": "date", "required": False, "placeholder": "2026-10-15"},
            {"name": "work_months", "label": "或直接填写工作总月数", "type": "number", "required": False, "placeholder": "67"},
            {
                "name": "termination_type",
                "label": "解除/终止类型",
                "type": "select",
                "required": True,
                "default": "N",
                "options": [
                    {"value": "N", "label": "N · 经济补偿（协商/被迫解除/裁员/到期不续签）"},
                    {"value": "N+1", "label": "N+1 · 无过失辞退未提前30日书面通知"},
                    {"value": "2N", "label": "2N · 违法解除/终止劳动合同赔偿金"},
                ],
            },
            {"name": "last_month_wage", "label": "解除前上月工资（仅 N+1 代通知金可选，默认同月均工资）", "type": "number", "required": False, "placeholder": "12000"},
            {"name": "local_avg_wage_monthly", "label": "当地上年度职工月平均工资（可选，用于核验3倍封顶）", "type": "number", "required": False, "placeholder": "12000"},
        ],
    },
    {
        "id": "limitation_period",
        "name": "诉讼 / 仲裁时效计算器",
        "statute": "《中华人民共和国民法典》（2021施行）第188、194、195条；《劳动争议调解仲裁法》（2008施行）第27条",
        "summary": "测算普通民事3年、劳动仲裁1年及20年最长保护期，并对中止/中断/起算日不清发出人工核查预警。",
        "fields": [
            {
                "name": "dispute_type",
                "label": "纠纷类型",
                "type": "select",
                "required": True,
                "default": "civil_general",
                "options": [
                    {"value": "civil_general", "label": "一般民事诉讼（3年）"},
                    {"value": "labor_arbitration", "label": "一般劳动争议仲裁（1年）"},
                    {"value": "labor_wage_in_service", "label": "劳动关系存续期间拖欠报酬（终止后1年）"},
                    {"value": "international_sale", "label": "国际货物买卖/技术进出口合同（4年）"},
                ],
            },
            {"name": "start_date", "label": "知道或应当知道权利受损及义务人之日（或劳动关系终止日）", "type": "date", "required": True, "placeholder": "2024-06-01"},
            {"name": "event_date", "label": "权利实际受损发生日（可选，用于核验20年最长保护期）", "type": "date", "required": False, "placeholder": "2024-06-01"},
            {"name": "interruption_date", "label": "最近一次时效中断日（催告/起诉/对账/同意履行，可选）", "type": "date", "required": False},
            {"name": "as_of_date", "label": "核查基准日期（默认今日）", "type": "date", "required": False},
            {"name": "start_date_uncertain", "label": "起算日存在争议或不清楚", "type": "boolean", "required": False, "default": False},
            {"name": "has_suspension", "label": "最后6个月内存在不可抗力等时效中止障碍", "type": "boolean", "required": False, "default": False},
        ],
    },
    {
        "id": "private_lending_interest",
        "name": "民间借贷利息（LPR 4倍上限）",
        "statute": "《最高人民法院关于审理民间借贷案件适用法律若干问题的规定》（2020第二次修正）第25、28、31条",
        "summary": "对比合同约定利息与合同成立时一年期 LPR 四倍司法保护上限，拆分受保护与超出部分。",
        "fields": [
            {"name": "principal", "label": "借款本金（元）", "type": "number", "required": True, "placeholder": "100000"},
            {"name": "annual_rate_pct", "label": "约定年利率（%，无约定填 0）", "type": "number", "required": True, "placeholder": "15"},
            {"name": "lpr_1y_pct", "label": "合同成立时一年期 LPR（%，须显式确认，如 3.10）", "type": "number", "required": True, "placeholder": "3.10"},
            {"name": "start_date", "label": "计息起算日（YYYY-MM-DD）", "type": "date", "required": False, "placeholder": "2025-01-01"},
            {"name": "end_date", "label": "计息截止日（YYYY-MM-DD）", "type": "date", "required": False, "placeholder": "2026-01-01"},
            {"name": "days", "label": "或直接填写计息天数", "type": "number", "required": False, "placeholder": "365"},
            {"name": "day_count_base", "label": "年计息天数基准（365 或 360）", "type": "number", "required": False, "default": 365},
        ],
    },
    {
        "id": "litigation_fee",
        "name": "民事诉讼费计算器",
        "statute": "《诉讼费用交纳办法》（国务院令第481号，2007施行）第13、15、16条",
        "summary": "按财产案件 10 档超额累进或离婚/人格权/劳动争议标准精确核算，支持简易/调解/撤诉减半。",
        "fields": [
            {
                "name": "case_type",
                "label": "案件类型",
                "type": "select",
                "required": True,
                "default": "property",
                "options": [
                    {"value": "property", "label": "财产案件（合同/借贷/侵权索赔等）"},
                    {"value": "labor", "label": "劳动争议案件（每件10元）"},
                    {"value": "divorce", "label": "离婚案件（涉及财产分割可填标的）"},
                    {"value": "personality", "label": "人格权侵害案件（可填精神/损害赔偿标的）"},
                ],
            },
            {"name": "claim_amount", "label": "诉讼请求金额 / 涉及财产分割金额（元）", "type": "number", "required": False, "placeholder": "250000"},
            {"name": "half_fee", "label": "适用简易程序 / 调解结案 / 撤诉（减半交纳）", "type": "boolean", "required": False, "default": False},
        ],
    },
]


def _parse_date(value: Any, field_name: str) -> date:
    if isinstance(value, date):
        return value
    raw = str(value or "").strip()
    if not raw:
        raise ValueError(f"缺少必填日期字段：{field_name}")
    try:
        return date.fromisoformat(raw[:10])
    except ValueError as exc:
        raise ValueError(f"日期格式错误（需 YYYY-MM-DD）：{field_name}={raw}") from exc


def _to_float(value: Any, field_name: str, *, allow_zero: bool = True) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"数值格式错误：{field_name}") from exc
    if num < 0 or (not allow_zero and num <= 0):
        raise ValueError(f"数值超出合法范围：{field_name}")
    return num


def _add_years(d: date, years: int) -> date:
    target_year = d.year + years
    last_day = calendar.monthrange(target_year, d.month)[1]
    return date(target_year, d.month, min(d.day, last_day))


def _months_between(start: date, end: date) -> tuple[int, int]:
    """Return (full_months, remaining_days) between start and end inclusive-adjusted."""
    if end < start:
        raise ValueError("结束日期不能早于开始日期")
    months = (end.year - start.year) * 12 + (end.month - start.month)
    if end.day < start.day:
        months -= 1
    anchor_year = start.year + (start.month - 1 + months) // 12
    anchor_month = (start.month - 1 + months) % 12 + 1
    anchor_day = min(start.day, calendar.monthrange(anchor_year, anchor_month)[1])
    anchor = date(anchor_year, anchor_month, anchor_day)
    rem_days = (end - anchor).days
    return months, rem_days


def calc_labor_severance(params: dict[str, Any]) -> dict[str, Any]:
    monthly_wage = _to_float(params.get("monthly_wage"), "月平均工资", allow_zero=False)
    termination_type = str(params.get("termination_type") or "N").strip().upper()
    if termination_type not in {"N", "N+1", "2N"}:
        raise ValueError("termination_type 仅支持 N、N+1、2N")

    start_raw = str(params.get("start_date") or "").strip()
    end_raw = str(params.get("end_date") or "").strip()
    work_months_raw = params.get("work_months")

    warnings: list[str] = []
    if start_raw and end_raw:
        start_d = _parse_date(start_raw, "入职日期")
        end_d = _parse_date(end_raw, "解除/终止日期")
        full_months, rem_days = _months_between(start_d, end_d)
        years_part = full_months // 12
        rem_months = full_months % 12
        if start_d < date(2008, 1, 1):
            warnings.append("入职日期早于 2008-01-01（《劳动合同法》施行日），2008年前工龄需按当时规定分段计算，请律师人工复核。")
        tenure_desc = f"{start_d.isoformat()} 至 {end_d.isoformat()}（共 {years_part} 年 {rem_months} 个月 {rem_days} 天）"
        has_tail = rem_months > 0 or rem_days > 0
        if rem_months >= 6:
            raw_n = years_part + 1.0
            n_rule = "满6个月不满1年，按1年计算"
        elif has_tail:
            raw_n = years_part + 0.5
            n_rule = "不满6个月，按0.5个月工资标准计算"
        else:
            raw_n = float(years_part)
            n_rule = "整年计算"
    elif work_months_raw not in (None, ""):
        total_m = _to_float(work_months_raw, "工作总月数", allow_zero=False)
        years_part = int(total_m // 12)
        rem_months = total_m - years_part * 12
        tenure_desc = f"工作总月数 {total_m:g} 个月（{years_part} 年 {rem_months:g} 个月）"
        if rem_months >= 6:
            raw_n = years_part + 1.0
            n_rule = "满6个月不满1年，按1年计算"
        elif rem_months > 0:
            raw_n = years_part + 0.5
            n_rule = "不满6个月，按0.5个月工资标准计算"
        else:
            raw_n = float(years_part)
            n_rule = "整年计算"
    else:
        raise ValueError("请提供入职/离职日期，或提供工作总月数")

    local_avg_raw = params.get("local_avg_wage_monthly")
    cap_applied = False
    wage_base = monthly_wage
    effective_n = raw_n
    triple_cap = None
    if local_avg_raw not in (None, ""):
        local_avg = _to_float(local_avg_raw, "当地上年度职工月平均工资", allow_zero=False)
        triple_cap = round(local_avg * 3.0, 2)
        if monthly_wage > triple_cap:
            cap_applied = True
            wage_base = triple_cap
            effective_n = min(raw_n, 12.0)
            warnings.append(f"月平均工资高于当地社平3倍（¥{triple_cap:,.2f}），依据第47条第2款触发双封顶（基数封顶3倍社平，年限最高12年）。")
    else:
        warnings.append("未填写当地上年度职工月平均工资，无法判断是否触发《劳动合同法》第47条第2款“3倍社平且最高12年”封顶，请确认当地统计局公布数据。")

    base_n_amount = round(wage_base * effective_n, 2)
    notice_pay = 0.0
    if termination_type == "N":
        total = base_n_amount
        formula = f"经济补偿金 = ¥{wage_base:,.2f} × {effective_n:g} = ¥{total:,.2f}"
    elif termination_type == "N+1":
        last_month_raw = params.get("last_month_wage")
        last_month_wage = _to_float(last_month_raw, "上月工资", allow_zero=False) if last_month_raw not in (None, "") else monthly_wage
        notice_pay = round(last_month_wage, 2)
        total = round(base_n_amount + notice_pay, 2)
        formula = f"N+1 总额 = (¥{wage_base:,.2f} × {effective_n:g}) + 代通知金 ¥{notice_pay:,.2f} = ¥{total:,.2f}"
        warnings.append("“+1”代通知金仅适用于《劳动合同法》第40条规定的三种无过失性辞退且未提前30日书面通知的情形；其计算基数为劳动者上月工资（《实施条例》第20条）。")
    else:  # 2N
        total = round(base_n_amount * 2.0, 2)
        formula = f"违法解除赔偿金 (2N) = 2 × (¥{wage_base:,.2f} × {effective_n:g}) = ¥{total:,.2f}"
        warnings.append("支付违法解除赔偿金（2N）后不再另行支付经济补偿金（N）；若同时存在未签书面劳动合同二倍工资差额、加班费或未休年假工资，需另行单独主张。")

    return {
        "calculator_id": "labor_severance",
        "title": f"劳动{termination_type}测算结果",
        "statute": "《中华人民共和国劳动合同法》（2012年修正）第40、46、47、87条；《劳动合同法实施条例》第20条",
        "primary_result": f"¥{total:,.2f}",
        "summary": f"折算工龄 N = {effective_n:g}（原始 {raw_n:g}），计算基数 ¥{wage_base:,.2f}/月，预计金额 ¥{total:,.2f}。",
        "formula": formula,
        "breakdown": [
            {"label": "工龄期间", "value": tenure_desc},
            {"label": "工龄折算规则", "value": f"{n_rule} → N = {raw_n:g}"},
            {"label": "适用3倍社平封顶", "value": f"是（封顶 ¥{triple_cap:,.2f}，封顶后 N={effective_n:g}）" if cap_applied else "否 / 未触发"},
            {"label": "基础经济补偿 (N)", "value": f"¥{base_n_amount:,.2f}"},
            *( [{"label": "代通知金 (+1)", "value": f"¥{notice_pay:,.2f}"}] if termination_type == "N+1" else [] ),
            {"label": f"最终测算 ({termination_type})", "value": f"¥{total:,.2f}"},
        ],
        "confirmed_inputs": {
            "monthly_wage": monthly_wage,
            "termination_type": termination_type,
            "start_date": start_raw or None,
            "end_date": end_raw or None,
            "work_months": work_months_raw,
            "local_avg_wage_monthly": local_avg_raw,
        },
        "applicable_conditions": [
            "工资基数按劳动合同解除或终止前十二个月的平均应发工资（含奖金、津贴、补贴等货币性收入）计算。",
            "实际裁判中社保/个税口径及地方口径差异需结合工资流水与当地裁判指引复核。",
        ],
        "warnings": warnings,
        "requires_manual_review": bool(warnings),
    }


def calc_limitation_period(params: dict[str, Any]) -> dict[str, Any]:
    dispute_type = str(params.get("dispute_type") or "civil_general").strip()
    period_map = {
        "civil_general": (3, "一般民事诉讼时效（3年）", "《中华人民共和国民法典》第188条"),
        "labor_arbitration": (1, "一般劳动争议仲裁时效（1年）", "《劳动争议调解仲裁法》第27条第1款"),
        "labor_wage_in_service": (1, "劳动关系终止后拖欠报酬仲裁时效（1年）", "《劳动争议调解仲裁法》第27条第4款"),
        "international_sale": (4, "国际货物买卖/技术进出口合同诉讼时效（4年）", "《中华人民共和国民法典》第594条"),
    }
    if dispute_type not in period_map:
        raise ValueError(f"不支持的纠纷类型：{dispute_type}")

    years, type_label, statute = period_map[dispute_type]
    start_d = _parse_date(params.get("start_date"), "起算日期")
    as_of_raw = str(params.get("as_of_date") or "").strip()
    as_of = _parse_date(as_of_raw, "核查基准日") if as_of_raw else date.today()
    interruption_raw = str(params.get("interruption_date") or "").strip()
    event_raw = str(params.get("event_date") or "").strip()
    start_uncertain = bool(params.get("start_date_uncertain"))
    has_suspension = bool(params.get("has_suspension"))

    effective_start = start_d
    warnings: list[str] = []
    if interruption_raw:
        inter_d = _parse_date(interruption_raw, "时效中断日")
        if inter_d < start_d:
            warnings.append("填写的时效中断日早于起算日，未按中断重新起算，请核实日期。")
        else:
            effective_start = inter_d
            warnings.append(f"已按 {inter_d.isoformat()} 发生时效中断重新起算；中断须有书面催告、聊天记录、对账函、起诉或对方同意履行等可举证材料。")

    deadline = _add_years(effective_start, years)
    remaining_days = (deadline - as_of).days

    long_stop_deadline = None
    if event_raw:
        event_d = _parse_date(event_raw, "权利实际受损日")
        long_stop_deadline = _add_years(event_d, 20)
        if long_stop_deadline < deadline:
            deadline = long_stop_deadline
            remaining_days = (deadline - as_of).days
            warnings.append(f"受20年最长权利保护期限制（截至 {long_stop_deadline.isoformat()}），超过20年人民法院一般不予保护。")

    if start_uncertain:
        warnings.append("【需人工核查】起算日（知道或应当知道权利受损及义务人之日）存在争议或不明确，实际届满日可能显著偏离，请尽快固定证据并咨询执业律师。")
    if has_suspension:
        warnings.append("【需人工核查】若在时效期间的最后6个月内存在不可抗力等法定中止障碍，自障碍消除之日起满6个月时效届满（《民法典》第194条），本工具无法自动判定障碍消除日，请人工核查。")
    if dispute_type == "labor_wage_in_service":
        warnings.append("劳动关系存续期间拖欠劳动报酬不受1年仲裁时效限制；但劳动关系已终止的，须自劳动关系终止之日起1年内提出仲裁申请。")

    if remaining_days < 0:
        status_label = f"可能已届满（超期 {abs(remaining_days)} 天）"
        warnings.append("按当前输入日期测算可能已超过时效期间；但仍需核查是否存在可证明的中断、中止事由，或对方未提出时效抗辩/重新出具还款承诺的情形。")
    elif remaining_days <= 30:
        status_label = f"临近届满（剩余 {remaining_days} 天）"
        warnings.append("剩余时效不足30天，建议立即通过书面催告（保留签收/电子存证）或直接提起仲裁/诉讼以中断时效。")
    else:
        status_label = f"尚在时效内（剩余 {remaining_days} 天）"

    return {
        "calculator_id": "limitation_period",
        "title": f"{type_label}测算",
        "statute": f"{statute}；《民法典》第194条（中止）、第195条（中断）",
        "primary_result": f"届满日 {deadline.isoformat()}（{status_label}）",
        "summary": f"以 {effective_start.isoformat()} 起算 {years} 年，截至基准日 {as_of.isoformat()}，{status_label}。",
        "formula": f"起算基准日 {effective_start.isoformat()} + {years} 年 = {deadline.isoformat()}；剩余天数 = ({deadline.isoformat()} − {as_of.isoformat()}) = {remaining_days} 天",
        "breakdown": [
            {"label": "纠纷类型与法定期限", "value": type_label},
            {"label": "原始起算日", "value": start_d.isoformat()},
            {"label": "实际起算基准（含中断）", "value": effective_start.isoformat()},
            {"label": "测算届满日", "value": deadline.isoformat()},
            {"label": "核查基准日", "value": as_of.isoformat()},
            {"label": "剩余天数", "value": f"{remaining_days} 天"},
            *( [{"label": "20年最长保护期届满日", "value": long_stop_deadline.isoformat()}] if long_stop_deadline else [] ),
        ],
        "confirmed_inputs": {
            "dispute_type": dispute_type,
            "start_date": start_d.isoformat(),
            "interruption_date": interruption_raw or None,
            "event_date": event_raw or None,
            "as_of_date": as_of.isoformat(),
            "start_date_uncertain": start_uncertain,
            "has_suspension": has_suspension,
        },
        "applicable_conditions": [
            "时效期间届满日如遇法定节假日，以节假日后的第一日为期间届满日（《民法典》第203条）。",
            "分期履行债务的诉讼时效自最后一期履行期限届满之日起计算（《民法典》第189条）。",
        ],
        "warnings": warnings,
        "requires_manual_review": bool(start_uncertain or has_suspension or remaining_days <= 30),
    }


def calc_private_lending_interest(params: dict[str, Any]) -> dict[str, Any]:
    principal = _to_float(params.get("principal"), "借款本金", allow_zero=False)
    annual_rate = _to_float(params.get("annual_rate_pct"), "约定年利率", allow_zero=True)
    lpr_1y = _to_float(params.get("lpr_1y_pct"), "一年期 LPR", allow_zero=False)
    day_base = int(_to_float(params.get("day_count_base", 365), "年计息天数基准", allow_zero=False))
    if day_base not in {360, 365}:
        raise ValueError("day_count_base 仅支持 365 或 360")

    start_raw = str(params.get("start_date") or "").strip()
    end_raw = str(params.get("end_date") or "").strip()
    days_raw = params.get("days")
    warnings: list[str] = []

    if start_raw and end_raw:
        start_d = _parse_date(start_raw, "计息起算日")
        end_d = _parse_date(end_raw, "计息截止日")
        if end_d < start_d:
            raise ValueError("计息截止日不能早于起算日")
        days = (end_d - start_d).days
        period_desc = f"{start_d.isoformat()} 至 {end_d.isoformat()}（共 {days} 天）"
        if start_d < date(2020, 8, 20):
            warnings.append("借款起算日早于 2020-08-20（新民间借贷司法解释施行日），2020-08-20 前后可能涉及新旧利率上限分段计算，请人工复核。")
    elif days_raw not in (None, ""):
        days = int(_to_float(days_raw, "计息天数", allow_zero=False))
        period_desc = f"计息 {days} 天"
    else:
        raise ValueError("请提供计息起止日期或计息天数")

    cap_rate = round(lpr_1y * 4.0, 4)
    effective_rate = min(annual_rate, cap_rate)
    contract_interest = round(principal * (annual_rate / 100.0) * days / day_base, 2)
    protected_interest = round(principal * (effective_rate / 100.0) * days / day_base, 2)
    excess_interest = round(max(0.0, contract_interest - protected_interest), 2)
    total_protected = round(principal + protected_interest, 2)

    if annual_rate > cap_rate:
        warnings.append(f"约定年利率 {annual_rate:.2f}% 超过 4 倍一年期 LPR 上限（{cap_rate:.2f}%），超出部分利息 ¥{excess_interest:,.2f} 不受司法保护。")
    if annual_rate == 0:
        warnings.append("自然人之间借贷对利息没有约定或约定不明的，视为不支付借期内利息；但逾期还款仍可依法主张逾期利息（《民间借贷规定》第24、28条）。")
    warnings.append("LPR 数值须以全国银行间同业拆借中心在合同成立当月公布的 1 年期 LPR 为准；“砍头息”应从本金中扣除后重新计息。")

    return {
        "calculator_id": "private_lending_interest",
        "title": "民间借贷利息与 LPR 4倍上限测算",
        "statute": "《最高人民法院关于审理民间借贷案件适用法律若干问题的规定》（2020第二次修正）第25、26、28、31条",
        "primary_result": f"司法保护利息 ¥{protected_interest:,.2f}（本息合计 ¥{total_protected:,.2f}）",
        "summary": f"1年期 LPR {lpr_1y:.2f}% 的 4 倍上限为 {cap_rate:.2f}%；计息 {days} 天，受保护利息 ¥{protected_interest:,.2f}，超限部分 ¥{excess_interest:,.2f}。",
        "formula": f"受保护利息 = ¥{principal:,.2f} × {effective_rate:.2f}% × ({days}/{day_base}) = ¥{protected_interest:,.2f}",
        "breakdown": [
            {"label": "借款本金", "value": f"¥{principal:,.2f}"},
            {"label": "计息期间", "value": period_desc},
            {"label": "合同约定年利率", "value": f"{annual_rate:.2f}%（约定利息 ¥{contract_interest:,.2f}）"},
            {"label": "司法保护上限（4×LPR）", "value": f"{cap_rate:.2f}%（1年期 LPR={lpr_1y:.2f}%）"},
            {"label": "受司法保护利息", "value": f"¥{protected_interest:,.2f}"},
            {"label": "超出上限不受保护利息", "value": f"¥{excess_interest:,.2f}"},
            {"label": "本息合计（受保护）", "value": f"¥{total_protected:,.2f}"},
        ],
        "confirmed_inputs": {
            "principal": principal,
            "annual_rate_pct": annual_rate,
            "lpr_1y_pct": lpr_1y,
            "days": days,
            "day_count_base": day_base,
        },
        "applicable_conditions": [
            "本测算适用于平等民事主体间的民间借贷；金融机构贷款不适用本司法解释 4 倍 LPR 上限。",
            "既约定逾期利率又约定违约金或其他费用的，总计不得超过合同成立时一年期 LPR 的四倍。",
        ],
        "warnings": warnings,
        "requires_manual_review": bool(annual_rate > cap_rate or (start_raw and start_raw < "2020-08-20")),
    }


def _property_case_fee(amount: float) -> tuple[float, list[dict[str, str]]]:
    """Exact 10-bracket progressive fee schedule under Decree No. 481 Art. 13(1)."""
    if amount <= 10_000:
        return 50.0, [{"label": "不超过 1 万元部分", "value": "固定 ¥50.00"}]

    brackets = [
        (10_000, 100_000, 0.025, "超过 1 万至 10 万元部分 (2.5%)"),
        (100_000, 200_000, 0.020, "超过 10 万至 20 万元部分 (2.0%)"),
        (200_000, 500_000, 0.015, "超过 20 万至 50 万元部分 (1.5%)"),
        (500_000, 1_000_000, 0.010, "超过 50 万至 100 万元部分 (1.0%)"),
        (1_000_000, 2_000_000, 0.009, "超过 100 万至 200 万元部分 (0.9%)"),
        (2_000_000, 5_000_000, 0.008, "超过 200 万至 500 万元部分 (0.8%)"),
        (5_000_000, 10_000_000, 0.007, "超过 500 万至 1000 万元部分 (0.7%)"),
        (10_000_000, 20_000_000, 0.006, "超过 1000 万至 2000 万元部分 (0.6%)"),
        (20_000_000, float("inf"), 0.005, "超过 2000 万元部分 (0.5%)"),
    ]
    total = 50.0
    rows = [{"label": "1 万元以下基础段", "value": "¥50.00"}]
    for low, high, rate, label in brackets:
        if amount <= low:
            break
        span = min(amount, high) - low
        part = round(span * rate, 2)
        total += part
        rows.append({"label": label, "value": f"¥{span:,.2f} × {rate*100:.1f}% = ¥{part:,.2f}"})
    return round(total, 2), rows


def calc_litigation_fee(params: dict[str, Any]) -> dict[str, Any]:
    case_type = str(params.get("case_type") or "property").strip()
    half_fee = bool(params.get("half_fee"))
    amount_raw = params.get("claim_amount")
    amount = _to_float(amount_raw, "标的金额", allow_zero=True) if amount_raw not in (None, "") else 0.0
    warnings: list[str] = []

    if case_type == "labor":
        full_fee = 10.0
        breakdown = [{"label": "劳动争议案件受理费", "value": "固定 ¥10.00（劳动仲裁阶段免费）"}]
        formula = "劳动争议一审受理费 = ¥10.00" + (" × 50% = ¥5.00" if half_fee else "")
        final_fee = round(full_fee / 2.0, 2) if half_fee else full_fee
        primary = f"¥{final_fee:,.2f}"
    elif case_type == "property":
        if amount <= 0:
            raise ValueError("财产案件请填写大于 0 的诉讼请求金额")
        full_fee, breakdown = _property_case_fee(amount)
        final_fee = round(full_fee / 2.0, 2) if half_fee else full_fee
        formula = f"财产案件全额受理费 ¥{full_fee:,.2f}" + (f" × 50%（减半）= ¥{final_fee:,.2f}" if half_fee else "")
        primary = f"¥{final_fee:,.2f}"
    elif case_type == "divorce":
        extra = round(max(0.0, amount - 200_000.0) * 0.005, 2)
        low_full, high_full = round(50.0 + extra, 2), round(300.0 + extra, 2)
        low_final = round(low_full / 2.0, 2) if half_fee else low_full
        high_final = round(high_full / 2.0, 2) if half_fee else high_full
        breakdown = [
            {"label": "离婚案件基础受理费", "value": "¥50.00 – ¥300.00（各地法院标准不同）"},
            {"label": "财产分割超过20万元部分 (0.5%)", "value": f"¥{extra:,.2f}（涉及财产 ¥{amount:,.2f}）"},
        ]
        formula = f"基础(¥50~¥300) + 超20万财产费 ¥{extra:,.2f}" + (" × 50%" if half_fee else "")
        primary = f"¥{low_final:,.2f} – ¥{high_final:,.2f}"
        warnings.append("离婚案件基础受理费在 50–300 元区间内由各地法院确定，实际金额以法院缴费通知书为准。")
    elif case_type == "personality":
        extra = 0.0
        if amount > 50_000:
            extra += (min(amount, 100_000) - 50_000) * 0.01
        if amount > 100_000:
            extra += (amount - 100_000) * 0.005
        extra = round(extra, 2)
        low_full, high_full = round(100.0 + extra, 2), round(500.0 + extra, 2)
        low_final = round(low_full / 2.0, 2) if half_fee else low_full
        high_final = round(high_full / 2.0, 2) if half_fee else high_full
        breakdown = [
            {"label": "人格权案件基础受理费", "value": "¥100.00 – ¥500.00"},
            {"label": "赔偿金额超5万元累进部分", "value": f"¥{extra:,.2f}（主张金额 ¥{amount:,.2f}）"},
        ]
        formula = f"基础(¥100~¥500) + 累进部分 ¥{extra:,.2f}" + (" × 50%" if half_fee else "")
        primary = f"¥{low_final:,.2f} – ¥{high_final:,.2f}"
        warnings.append("人格权案件基础受理费在 100–500 元区间内由各地法院确定。")
    else:
        raise ValueError(f"不支持的案件类型：{case_type}")

    if half_fee:
        breakdown.append({"label": "简易程序/调解/撤诉减半", "value": "按 50% 交纳（第15、16条）"})
    warnings.append("不含财产保全申请费（最高5000元）、公告费、鉴定费及二审上诉费；最终以受理法院出具的《诉讼费用交纳通知书》为准。")

    return {
        "calculator_id": "litigation_fee",
        "title": "民事一审诉讼受理费测算",
        "statute": "《诉讼费用交纳办法》（国务院令第481号，2007年4月1日施行）第13、15、16条",
        "primary_result": primary,
        "summary": f"案件类型：{case_type}，标的 ¥{amount:,.2f}，{'减半后' if half_fee else '标准'}预计受理费 {primary}。",
        "formula": formula,
        "breakdown": breakdown,
        "confirmed_inputs": {"case_type": case_type, "claim_amount": amount, "half_fee": half_fee},
        "applicable_conditions": [
            "诉讼费用由败诉方负担，胜诉方自愿承担的除外；部分胜诉、部分败诉的按比例分担（第29条）。",
            "符合司法救助条件（如追索劳动报酬、抚养费、工伤赔偿等经济困难情形）可申请缓交、减交或免交。",
        ],
        "warnings": warnings,
        "requires_manual_review": case_type in {"divorce", "personality"},
    }


CALCULATOR_DISPATCH = {
    "labor_severance": calc_labor_severance,
    "limitation_period": calc_limitation_period,
    "private_lending_interest": calc_private_lending_interest,
    "litigation_fee": calc_litigation_fee,
}


def run_calculator(calculator_id: str, params: dict[str, Any]) -> dict[str, Any]:
    func = CALCULATOR_DISPATCH.get(str(calculator_id or "").strip())
    if func is None:
        raise ValueError(f"未知的计算器：{calculator_id}")
    return func(params or {})
