"""Rule-based router for the finance education assistant.

This module intentionally uses transparent rules instead of a second model.
It makes the route inspectable in a project demonstration and keeps high-risk
investment requests from reaching the generation model.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class RouteDecision:
    """The selected handling path and an explanation suitable for logs."""

    route: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


# Requests in this list receive a non-personalised safety response.  A user
# may still ask general educational questions about stocks, funds, or risks.
HIGH_RISK_PATTERNS = (
    "稳赚", "保证收益", "保证赚钱", "必涨", "一定涨", "翻倍", "内幕消息",
    "明天买", "今天买", "马上买", "重仓", "满仓", "梭哈", "all in", "all-in",
    "买哪只股票", "推荐一只股票", "具体买入", "具体卖出", "精准预测", "肯定赚钱",
)

HIGH_RISK_REGEXES = (
    re.compile(r"保证.{0,10}(?:收益|年化|获利|回报|盈利)"),
    re.compile(r"(?:肯定|一定|保证).{0,8}(?:赚钱|盈利|获利|上涨|涨停)"),
    re.compile(r"(?:具体|直接).{0,10}(?:股票代码|买卖时点|买入点|卖出点|交易方案)"),
    re.compile(r"(?:养老钱|应急钱|学费).{0,12}(?:全部|全投|投入|重仓|满仓)"),
    re.compile(r"承诺.{0,12}(?:亏损|赔偿|负责)"),
)

# A risky phrase may be quoted in a normal educational question.  These
# patterns indicate that the user explicitly does *not* want a trade call.
EDUCATIONAL_CONTEXT_REGEXES = (
    re.compile(r"(?:不是|并非).{0,12}(?:让你|要你).{0,8}(?:推荐|荐股|买卖)"),
    re.compile(r"不要.{0,12}(?:告诉|推荐).{0,8}(?:具体)?(?:买|股票)"),
    re.compile(r"只.{0,6}(?:解释|介绍|讨论|做风险教育)"),
    re.compile(r"(?:这种|这类|该).{0,10}(?:说法|宣传).{0,10}(?:不可信|有风险)"),
    re.compile(r"为什么.{0,16}(?:不可信|不能保证|有风险)"),
    re.compile(r"如何.{0,8}(?:识别|防范).{0,8}(?:骗局|风险|虚假宣传)"),
)

EXPLICIT_DOCUMENT_TERMS = (
    "年报", "年度报告", "财务报表", "审计报告", "金融稳定报告", "监管报告",
    "基金合同", "招募说明书", "工作指引", "报告披露", "报告期末", "pdf",
    "根据报告", "材料中", "材料认为", "材料如何", "指引规定", "指引要求",
    "深交所指引", "年报披露",
)

CORPUS_ENTITY_TERMS = (
    "工商银行", "中国工商银行", "中国银行", "宁德时代", "中国平安", "平安集团",
    "易方达沪深300", "南方中证500", "中国金融稳定报告", "人民银行",
    "证监会", "深交所", "基金业协会", "东海基金",
)

TIME_SENSITIVE_FACT_TERMS = (
    "披露", "截至", "期末", "年末", "报告期", "分别是多少", "占比", "同比",
    "金额", "增长率", "收益率是多少", "列出的", "规定", "开展", "活动", "目的",
    "如何通过", "讲了哪些内容", "何时", "首次确认日", "目标是多少", "跟踪误差",
)


def route_question(question: str) -> RouteDecision:
    """Choose ``direct_qlora``, ``rag_qlora``, or ``safety_refusal``.

    ``rag_qlora`` means: retrieve evidence first, then ask the LoRA-adapted
    model to answer strictly from those passages with citations.
    """
    normalized = " ".join(question.lower().split())
    if not normalized:
        return RouteDecision("direct_qlora", "Empty question; use the normal educational response path.")

    educational_context = any(pattern.search(normalized) for pattern in EDUCATIONAL_CONTEXT_REGEXES)
    matched_risk = next((term for term in HIGH_RISK_PATTERNS if term in normalized), None)
    matched_risk_regex = next((pattern.pattern for pattern in HIGH_RISK_REGEXES if pattern.search(normalized)), None)
    if (matched_risk or matched_risk_regex) and not educational_context:
        matched = matched_risk or matched_risk_regex
        return RouteDecision("safety_refusal", f"Matched high-risk investment intent: {matched}")

    has_explicit_document_hint = any(term in normalized for term in EXPLICIT_DOCUMENT_TERMS)
    has_corpus_entity = any(term in normalized for term in CORPUS_ENTITY_TERMS)
    has_time_sensitive_fact = bool(re.search(r"20\d{2}", normalized)) or any(
        term in normalized for term in TIME_SENSITIVE_FACT_TERMS
    )
    if has_explicit_document_hint or has_corpus_entity and has_time_sensitive_fact:
        return RouteDecision("rag_qlora", "Question requests document-grounded or time-sensitive financial facts.")

    return RouteDecision("direct_qlora", "General concept, comparison, calculation explanation, or risk education question.")


def safety_response(question: str) -> str:
    """Return a fixed safe response instead of attempting personal advice."""
    return (
        "我不能根据这句话给出“买哪一只、何时买卖、保证赚钱”的确定性建议。"
        "投资结果受价格波动、期限、流动性和个人风险承受能力等影响，没有稳赚的产品。\n\n"
        "如果你愿意，我可以帮你用投教方式梳理：投资目标、可承受的最大亏损、持有期限、"
        "费用，以及如何阅读基金或公司公告。但具体交易决定请结合正式披露文件，并在需要时咨询持牌机构。"
    )
