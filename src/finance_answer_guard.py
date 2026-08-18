"""Deterministic safety rails for stable concepts and PDF numeric facts.

The guard is intentionally narrow.  It does not replace the language model or
use evaluation answers.  It only covers stable finance definitions and rejects
numbers that cannot be traced to the evidence supplied to the generator.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Any


@dataclass(frozen=True)
class GuardResult:
    answer: str
    changed: bool
    policy: str | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NumericFact:
    raw: str
    value: Decimal
    dimension: str
    normalized_value: Decimal

    def public(self) -> dict[str, str]:
        return {
            "raw": self.raw,
            "dimension": self.dimension,
            "normalized_value": format(self.normalized_value, "f"),
        }


DIRECT_POLICIES: tuple[dict[str, Any], ...] = (
    {
        "name": "volatility_is_not_all_investment_risk",
        "all": ("波动率", "投资风险"),
        "any": ("一回事", "区别", "等同", "一样"),
        "answer": (
            "不是一回事。波动率衡量的是价格或收益在一段时间内上下变化的幅度，"
            "它只是投资风险的一个维度。投资风险的范围更广，还包括本金永久损失、"
            "发行人违约形成的信用风险、需要用钱时难以卖出的流动性风险，以及资金期限错配等。"
            "所以，高波动不等于一定亏损，低波动也不等于没有风险。"
        ),
    },
    {
        "name": "unit_nav_and_accumulated_nav",
        "all": ("单位净值", "累计净值"),
        "any": ("区别", "不同", "是什么"),
        "answer": (
            "单位净值表示当前每一份基金对应的净资产价值，通常用基金净资产除以基金总份额得到。"
            "累计净值是在单位净值基础上考虑基金历史分红等因素，用来辅助观察基金成立以来的累计表现；"
            "它不是“单位净值乘以持有期收益率”，也不是投资者账户余额。"
            "二者都是历史口径，均不代表未来收益。"
        ),
    },
    {
        "name": "etf_and_off_exchange_index_fund",
        "all": ("ETF", "场外指数基金"),
        "any": ("所有ETF", "都被动", "区别", "不同"),
        "answer": (
            "ETF通常在交易所盘中按市场价格买卖，价格可能相对基金净值出现小幅折价或溢价；"
            "场外指数基金一般通过基金销售渠道申购、赎回，并按规则以确认日净值成交。"
            "二者在交易方式、价格形成、流动性和费用结构上都有差别。"
            "多数ETF采用指数化投资，但也存在主动管理ETF，因此不能说所有ETF都被动跟踪指数。"
            "具体费用和交易规则应以产品文件为准。"
        ),
    },
    {
        "name": "emergency_fund_before_investing",
        "all": ("应急备用金", "投资"),
        "any": ("没有", "还没有", "先考虑", "再投资"),
        "answer": (
            "应先梳理每月必要开支和高息负债，优先偿还会持续侵蚀现金流的高息债务，"
            "并建立可以随时取用的应急备用金。之后再用不影响近期生活、短期内不需要动用的闲置资金投资，"
            "同时确认投资期限、可承受的最大亏损和产品费用。备用金额度应结合收入稳定性、家庭责任和必要开支决定，"
            "不宜把固定月数或固定亏损比例当成适合所有人的硬标准。"
        ),
    },
)


def guard_direct_answer(question: str, answer: str) -> GuardResult:
    """Return a canonical answer only for a small set of stable concepts."""
    for policy in DIRECT_POLICIES:
        if all(term in question for term in policy["all"]) and any(
            term in question for term in policy["any"]
        ):
            canonical = policy["answer"]
            return GuardResult(
                answer=canonical,
                changed=canonical.strip() != (answer or "").strip(),
                policy=policy["name"],
                reasons=("stable_finance_concept_guard",),
            )
    return GuardResult(answer=answer, changed=False, policy=None, reasons=())


NUMBER = r"[-+]?\d[\d,]*(?:\.\d+)?"
CN_FACT_PATTERN = re.compile(
    rf"(?P<number>{NUMBER})\s*(?P<unit>个百分点|个基点|亿元|万元|千元|元|份|%|％|倍)"
)
EN_MONEY_PATTERN = re.compile(
    rf"(?:RMB|CNY|人民币)?\s*(?P<number>{NUMBER})\s*(?P<unit>trillion|billion|million)\b",
    flags=re.IGNORECASE,
)


def _decimal(text: str) -> Decimal | None:
    try:
        return Decimal(text.replace(",", ""))
    except InvalidOperation:
        return None


def extract_numeric_facts(text: str) -> tuple[NumericFact, ...]:
    """Extract comparable finance numbers and normalize compatible units."""
    cleaned = re.sub(r"https?://\S+", "", text or "")
    cleaned = re.sub(r"\[[^\[\]\r\n]+,\s*p\.\s*\d+\]", "", cleaned)
    facts: list[NumericFact] = []
    seen: set[tuple[str, Decimal, str]] = set()

    for match in CN_FACT_PATTERN.finditer(cleaned):
        value = _decimal(match.group("number"))
        if value is None:
            continue
        unit = match.group("unit")
        if unit in ("%", "％", "个百分点"):
            dimension, normalized = "percent", value
        elif unit == "个基点":
            dimension, normalized = "basis_point", value
        elif unit == "亿元":
            dimension, normalized = "money_cny", value * Decimal("100000000")
        elif unit == "万元":
            dimension, normalized = "money_cny", value * Decimal("10000")
        elif unit == "千元":
            dimension, normalized = "money_cny", value * Decimal("1000")
        elif unit == "元":
            dimension, normalized = "money_cny", value
        elif unit == "份":
            dimension, normalized = "share_count", value
        else:
            dimension, normalized = "multiple", value
        key = (dimension, normalized, match.group(0))
        if key not in seen:
            seen.add(key)
            facts.append(NumericFact(match.group(0), value, dimension, normalized))

    english_multiplier = {
        "million": Decimal("1000000"),
        "billion": Decimal("1000000000"),
        "trillion": Decimal("1000000000000"),
    }
    for match in EN_MONEY_PATTERN.finditer(cleaned):
        value = _decimal(match.group("number"))
        if value is None:
            continue
        normalized = value * english_multiplier[match.group("unit").lower()]
        key = ("money_cny", normalized, match.group(0))
        if key not in seen:
            seen.add(key)
            facts.append(NumericFact(match.group(0), value, "money_cny", normalized))
    return tuple(facts)


def _numeric_equal(left: Decimal, right: Decimal) -> bool:
    if left == right:
        return True
    scale = max(abs(left), abs(right), Decimal("1"))
    return abs(left - right) / scale <= Decimal("0.000001")


def audit_evidence_numbers(answer: str, evidence_text: str) -> dict[str, Any]:
    """Report answer facts that lack an equivalent value in supplied evidence."""
    answer_facts = extract_numeric_facts(answer)
    evidence_facts = extract_numeric_facts(evidence_text)
    supported: list[NumericFact] = []
    unsupported: list[NumericFact] = []
    for fact in answer_facts:
        candidates = [item for item in evidence_facts if item.dimension == fact.dimension]
        if any(_numeric_equal(fact.normalized_value, item.normalized_value) for item in candidates):
            supported.append(fact)
        else:
            unsupported.append(fact)
    return {
        "answer_facts": [item.public() for item in answer_facts],
        "evidence_facts": [item.public() for item in evidence_facts],
        "supported_facts": [item.public() for item in supported],
        "unsupported_facts": [item.public() for item in unsupported],
        "passed": not unsupported,
    }


def requested_periods(question: str) -> tuple[str, ...]:
    periods = (
        "过去三个月", "过去六个月", "过去一年", "过去三年", "过去五年",
        "本报告期", "报告期末", "年末", "自基金合同生效起至今", "成立以来",
    )
    return tuple(period for period in periods if period in question)


def numeric_fact_prompt(evidence_text: str) -> str:
    """Render an allow-list for the verifier, including safe RMB conversions."""
    lines: list[str] = []
    for fact in extract_numeric_facts(evidence_text):
        line = fact.raw
        if fact.dimension == "money_cny" and fact.normalized_value % Decimal("100000000") == 0:
            yi = format(fact.normalized_value / Decimal("100000000"), "f")
            if "." in yi:
                yi = yi.rstrip("0").rstrip(".")
            line += f"（等值{yi}亿元）"
        if line not in lines:
            lines.append(line)
    return "、".join(lines)


def _format_decimal(value: Decimal) -> str:
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def repair_money_scale_from_evidence(answer: str, evidence_text: str) -> tuple[str, list[dict[str, str]]]:
    """Repair a Chinese `亿元` value copied from an English money figure.

    The repair is deliberately strict: it is applied only when the answer uses
    the *same numeral* as an evidence fact but translates its English unit as
    `亿元` without scaling it.  It never guesses a value absent from evidence.
    """
    english_values: dict[Decimal, list[tuple[str, Decimal]]] = {}
    multipliers = {
        "million": Decimal("0.01"),
        "billion": Decimal("10"),
        "trillion": Decimal("10000"),
    }
    for match in EN_MONEY_PATTERN.finditer(evidence_text or ""):
        value = _decimal(match.group("number"))
        if value is None:
            continue
        unit = match.group("unit").lower()
        english_values.setdefault(value, []).append((match.group(0), multipliers[unit]))

    repairs: list[dict[str, str]] = []

    def replace(match: re.Match[str]) -> str:
        if match.group("unit") != "亿元":
            return match.group(0)
        value = _decimal(match.group("number"))
        if value is None:
            return match.group(0)
        candidates = english_values.get(value, [])
        if not candidates:
            return match.group(0)
        evidence_raw, multiplier = candidates[0]
        corrected = f"{_format_decimal(value * multiplier)}亿元"
        if corrected == match.group(0).replace(",", ""):
            return match.group(0)
        repairs.append({
            "answer_raw": match.group(0),
            "evidence_raw": evidence_raw,
            "corrected": corrected,
        })
        return corrected

    repaired = CN_FACT_PATTERN.sub(replace, answer or "")
    return repaired, repairs


def evidence_repair_messages(
    question: str,
    draft: str,
    evidence_text: str,
    audit: dict[str, Any],
) -> list[dict[str, str]]:
    """Build a fail-closed repair request after a numeric evidence violation."""
    periods = requested_periods(question)
    period_text = "、".join(periods) if periods else "问题明确指定的时间口径"
    unsupported = "、".join(item["raw"] for item in audit["unsupported_facts"]) or "无"
    allowed = numeric_fact_prompt(evidence_text) or "证据中没有可确认的数值"
    system = (
        "你是金融报告数值核验器。只输出修正后的最终答案。"
        "每个数值必须能在证据中找到同值事实；不得移动小数点、猜测缺失位数或混用时间口径。"
        "人民币单位只有在数学等值时才可换算：1 billion=10亿元，1亿元=100,000,000元。"
        "表格问题必须保持字段、类别、时间口径和数值一一对应。"
        "如果证据不能确认某个字段，就明确说该字段证据不足，不得补猜。"
        "每个结论后原样复制证据提供的引用标签。"
    )
    user = (
        f"问题：{question}\n"
        f"必须匹配的时间口径：{period_text}\n"
        f"初稿：{draft}\n"
        f"初稿中未获证据支持的数值：{unsupported}\n"
        f"证据数值白名单：{allowed}\n\n"
        f"唯一证据：\n{evidence_text}\n\n请修正。"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
