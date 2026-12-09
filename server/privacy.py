"""Deep PII masking and authorized local restoration for legal consultations.

Masks structured and unstructured Chinese PII (IDs, phones, emails, bank/credit
codes, personal names, organization names, and detailed addresses) with
request-consistent placeholders before any text leaves the local process for
cloud LLM, OCR, contract review, or online legal search endpoints.
"""

from __future__ import annotations

import re
from typing import Any

_SURNAMES = (
    "赵钱孙李周吴郑王冯陈褚卫蒋沈韩杨朱秦尤许何吕施张孔曹严华金魏陶姜"
    "戚谢邹喻柏水窦章云苏潘葛奚范彭郎鲁韦昌马苗凤花方俞任袁柳酆鲍史唐"
    "费廉岑薛雷贺倪汤滕殷罗毕郝邬安常乐于时傅皮卞齐康伍余元卜顾孟平黄"
    "和穆萧尹姚邵湛汪祁毛禹狄米贝明臧计伏成戴谈宋茅庞熊纪舒屈项祝董梁"
    "杜阮蓝闵席季麻强贾路娄危江童颜郭梅盛林刁钟徐邱骆高夏蔡田樊胡凌霍"
    "虞万支柯昝管卢莫经房裘缪干解应宗丁宣贲邓郁单杭洪包诸左石崔吉钮龚"
    "程嵇邢滑裴陆荣翁荀羊於惠甄曲家封芮羿储靳汲邴糜松井段富巫乌焦巴弓"
    "牧隗山谷车侯宓蓬全郗班仰秋仲伊宫宁仇栾暴甘钭厉戎祖武符刘景詹束龙"
    "叶幸司韶郜黎蓟薄印宿白怀蒲邰从鄂索咸籍赖卓蔺屠蒙池乔阴郁胥能苍双"
    "闻莘党翟谭贡劳逄姬申扶堵冉宰郦雍郤璩桑桂濮牛寿通边扈燕冀郏浦尚农"
    "温别庄晏柴瞿阎充慕连茹习宦艾鱼容向古易慎戈廖庾终暨居衡步都耿满弘"
    "匡国文寇广禄阙东欧殳沃利蔚越夔隆师巩厍聂晁勾敖融冷訾辛阚那简饶空"
    "曾毋沙乜养鞠须丰巢关蒯相查后荆红游竺权逯盖益桓公欧阳司马东方诸葛"
)

_NAME_STOPWORDS = {
    "应当", "可以", "不得", "不能", "已经", "没有", "认为", "主张", "要求", "拒绝",
    "同意", "签字", "起诉", "报警", "维权", "辞退", "拖欠", "赔偿", "支付", "履行",
    "解除", "终止", "约定", "提供", "出具", "承担", "负责", "公司", "单位", "个人",
    "本人", "对方", "自己", "我们", "他们", "先生", "女士", "同志", "经理", "老板",
    "律师", "法官", "仲裁", "法院", "员工", "职工", "人员", "代表", "书面", "口头",
}

_ROLE_PREFIX = (
    r"(?:原告|被告|申请人|被申请人|上诉人|被上诉人|法定代表人|委托代理人|劳动者|"
    r"借款人|出借人|担保人|出租人|承租人|房东|租客|甲方|乙方|丙方|联系人|当事人|"
    r"员工|同事|主管|经理|总监|老板|负责人)"
)

_ORG_SUFFIX = (
    r"(?:有限责任公司|股份有限公司|集团有限公司|科技有限公司|网络科技有限公司|"
    r"信息科技有限公司|贸易有限公司|实业有限公司|商贸有限公司|建筑工程有限公司|"
    r"餐饮管理有限公司|文化传媒有限公司|物业管理有限公司|房地产开发有限公司|"
    r"有限公司|律师事务所|会计师事务所|合伙企业|医院|银行股份有限公司|支行)"
)

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("身份证号", re.compile(r"(?<!\d)\d{6}(?:18|19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[0-9Xx](?!\d)")),
    ("信用代码", re.compile(r"(?<![A-Za-z0-9])9[1239][0-9A-HJ-NPQRTUWXY]{16}(?![A-Za-z0-9])")),
    ("邮箱", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("手机号", re.compile(r"(?<!\d)(?:(?:\+86|0086)[ -]?)?1[3-9]\d{9}(?!\d)")),
    ("账号", re.compile(r"(?<!\d)\d{16,19}(?!\d)")),
    ("姓名", re.compile(r"((?:姓名|联系人|当事人姓名|我叫|名叫|签署人)\s*[:：]?\s*)[\u4e00-\u9fff·]{2,12}(?=[\s，。；、,.！!（(]|$)")),
    ("单位名称", re.compile(r"((?:单位名称|公司名称|用人单位名称|用人单位|工作单位|签约单位|开户单位)\s*[:：]\s*)[^\s，。；、,;\n]{2,80}")),
    ("单位名称", re.compile(r"()([^\s，。；、,;\n与和及向对被在的将曾于从【】（）()]{2,24}" + _ORG_SUFFIX + r")")),
    ("地址", re.compile(r"((?:住址|住所地|联系地址|家庭住址|通讯地址|送达地址)\s*[:：]\s*)[^\n，。；;]{4,80}")),
    ("地址", re.compile(r"()([\u4e00-\u9fff]{2,8}(?:省|市|自治区)[\u4e00-\u9fff]{2,8}(?:市|区|县)[\u4e00-\u9fff0-9\-号楼单元室路街道巷弄]{4,40})")),
)

_ROLE_NAME_RE = re.compile(
    rf"({_ROLE_PREFIX}\s*[:：]?\s*)(?P<name>[{_SURNAMES}][\u4e00-\u9fff]{{1,2}})(?=[\s，。；、,.！!（(与和及向对被在的也已未称说将曾于从]|手机|电话|身份|先生|女士|$)"
)

_STRUCTURED_NAME_KEYS = {
    "姓名", "联系人姓名", "当事人姓名", "劳动者姓名", "申请人姓名",
    "原告姓名", "被告姓名", "法定代表人", "借款人姓名", "出借人姓名",
}
_STRUCTURED_ORG_KEYS = {
    "单位名称", "公司名称", "用人单位名称", "用人单位", "被申请人名称",
    "被告公司", "甲方名称", "乙方名称",
}
_STRUCTURED_ADDR_KEYS = {"住址", "住所地", "联系地址", "送达地址", "家庭住址"}


class ConsultationMask:
    """Request-scoped PII masker with consistent placeholders and local restore."""

    def __init__(self) -> None:
        self.identifiers: dict[tuple[str, str], str] = {}
        self._placeholder_to_value: dict[str, str] = {}
        self._category_counts: dict[str, int] = {}

    def _token(self, label: str, value: str) -> str:
        clean = value.strip()
        if not clean:
            return value
        key = (label, clean)
        existing = self.identifiers.get(key)
        if existing is not None:
            return existing
        placeholder = f"【{label}{len(self.identifiers) + 1}】"
        self.identifiers[key] = placeholder
        self._placeholder_to_value[placeholder] = clean
        self._category_counts[label] = self._category_counts.get(label, 0) + 1
        return placeholder

    def _mask_role_names(self, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            prefix = match.group(1)
            candidate = match.group("name")
            if candidate in _NAME_STOPWORDS or any(word in candidate for word in ("公司", "单位", "法院", "律师", "仲裁")):
                return match.group(0)
            return prefix + self._token("姓名", candidate)

        return _ROLE_NAME_RE.sub(replace, text)

    def text(self, text: str) -> str:
        if not isinstance(text, str) or not text:
            return text
        # Re-apply already seen names/orgs/addresses first so mentions stay consistent across the turn.
        known = sorted(self.identifiers.items(), key=lambda pair: len(pair[0][1]), reverse=True)
        for (label, value), placeholder in known:
            if label in {"姓名", "单位名称", "地址"} and value in text:
                text = text.replace(value, placeholder)

        for label, pattern in _PATTERNS:
            def replace(match: re.Match[str], _label: str = label) -> str:
                prefix = match.group(1) if match.lastindex and match.lastindex >= 1 else ""
                raw_val = match.group(0)[len(prefix):]
                if not raw_val or raw_val.startswith("【"):
                    return match.group(0)
                if _label == "姓名" and raw_val in _NAME_STOPWORDS:
                    return match.group(0)
                return prefix + self._token(_label, raw_val)

            text = pattern.sub(replace, text)

        text = self._mask_role_names(text)
        # Second pass: apply newly discovered names/orgs/addresses consistently across the full text.
        known_after = sorted(self.identifiers.items(), key=lambda pair: len(pair[0][1]), reverse=True)
        for (label, value), placeholder in known_after:
            if label in {"姓名", "单位名称", "地址"} and value in text:
                text = text.replace(value, placeholder)
        return text

    def data(self, value: Any) -> Any:
        if isinstance(value, dict):
            masked: dict[str, Any] = {}
            for key, item in value.items():
                label = str(key)
                if isinstance(item, str) and item.strip() and not item.strip().startswith("【"):
                    if label in _STRUCTURED_NAME_KEYS:
                        item = self._token("姓名", item.strip())
                    elif label in _STRUCTURED_ORG_KEYS:
                        item = self._token("单位名称", item.strip())
                    elif label in _STRUCTURED_ADDR_KEYS:
                        item = self._token("地址", item.strip())
                masked[self.text(label)] = self.data(item)
            return masked
        if isinstance(value, list):
            return [self.data(item) for item in value]
        return self.text(value) if isinstance(value, str) else value

    def restore(self, text: str) -> str:
        """Restore masked placeholders back to original values for authorized local display."""
        if not isinstance(text, str) or not text or not self._placeholder_to_value:
            return text
        restored = text
        for placeholder in sorted(self._placeholder_to_value, key=len, reverse=True):
            if placeholder in restored:
                restored = restored.replace(placeholder, self._placeholder_to_value[placeholder])
        return restored

    def restore_data(self, value: Any) -> Any:
        if isinstance(value, dict):
            return {self.restore(str(k)): self.restore_data(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.restore_data(item) for item in value]
        return self.restore(value) if isinstance(value, str) else value

    def audit_summary(self, *, restored_locally: bool = False) -> dict[str, Any]:
        return {
            "masked_identifiers": len(self.identifiers),
            "categories": dict(self._category_counts),
            "placeholders": sorted(self._placeholder_to_value.keys()),
            "restored_locally": restored_locally,
        }
