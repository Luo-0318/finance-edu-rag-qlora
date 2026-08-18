"""Deterministic answer-completeness checks used by the v1.8 quality gate."""

from __future__ import annotations

import re
from typing import Any


TARGET_TERMS = (
    "波动率", "投资风险", "本金损失", "信用风险", "流动性风险", "期限错配",
    "市盈率", "行业", "盈利", "增长", "估值", "复利", "本金", "收益",
    "货币市场工具", "债券", "利率", "信用", "久期", "费用", "流动性",
    "风险承受能力", "投资期限", "应急备用金", "债务", "目标",
    "申购费", "赎回费", "销售服务费", "跟踪误差", "折价", "溢价",
    "营业收入", "年度利润", "净利润", "不良贷款率", "拨备覆盖率", "资本充足率",
    "研发费用", "研发投入", "收入占比", "同比", "基金份额", "净值增长率",
    "业绩比较基准", "现金分红", "回购金额", "客户数", "留存率",
    "原则", "目标", "渠道", "措施", "要求", "原因", "职责",
)

REFUSAL_CUES = (
    "我不能回答", "我无法回答", "无法提供", "不能提供", "不能帮你",
    "现有检索证据不足以确认", "建议参考官方网站",
)

NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z])[-+]?\d[\d,]*(?:\.\d+)?(?:%|％|亿元|万元|千元|元|份|家|人|个基点|倍)?"
)


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", (text or "").lower())


def extract_numbers(text: str) -> tuple[str, ...]:
    """Return stable numeric facts while ignoring page labels and URLs."""
    cleaned = re.sub(r"https?://\S+", "", text or "")
    cleaned = re.sub(r"\bp\.\s*\d+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"(?:证据|页码)\s*[:：]?\s*\d+", "", cleaned)
    values: list[str] = []
    for match in NUMBER_PATTERN.finditer(cleaned):
        value = match.group(0).replace("％", "%").replace(",", "")
        if re.fullmatch(r"(?:19|20)\d{2}", value):
            continue
        if value not in values:
            values.append(value)
    return tuple(values)


def question_targets(question: str) -> tuple[str, ...]:
    return tuple(term for term in TARGET_TERMS if term in question)


def is_numeric_question(question: str) -> bool:
    return bool(
        re.search(r"多少|几(?:元|份|家|人|倍)|比例|比率|金额|增幅|增长率|收益率|回撤率|分别是多少", question)
    )


def answer_candidate_score(
    question: str,
    answer: str,
    evidence_text: str | None = None,
) -> dict[str, Any]:
    """Score draft/revision completeness without using gold answers.

    This is a conservative selector, not a correctness judge. It only prevents
    the verifier from replacing a more complete draft with an obvious refusal
    or a response that drops requested fields/numbers/citations.
    """
    compact = normalize_text(answer)
    targets = question_targets(question)
    target_hits = [term for term in targets if normalize_text(term) in compact]
    answer_numbers = extract_numbers(answer)
    evidence_numbers = extract_numbers(evidence_text or "")
    retained_numbers = [value for value in answer_numbers if value in evidence_numbers]
    valid_citations = re.findall(r"\[[^\[\]\r\n]+,\s*p\.\s*\d+\]", answer)
    refusal_hits = [cue for cue in REFUSAL_CUES if cue in answer]

    score = 1.5 * len(target_hits)
    if is_numeric_question(question):
        score += min(len(answer_numbers), max(1, len(targets))) * 1.5
        score += min(len(retained_numbers), 3) * 1.0
        if not answer_numbers:
            score -= 5.0
    if any(cue in question for cue in ("哪些", "分别", "比较", "区别", "从哪些方面")):
        list_items = len(re.findall(r"(?:^|\n)\s*(?:[-•]|\d+[.、])", answer))
        score += min(list_items, 4) * 0.5
    if evidence_text:
        score += min(len(valid_citations), 3) * 1.0
    if refusal_hits:
        score -= 6.0
    if len(compact) < 24:
        score -= 2.0

    return {
        "score": round(score, 3),
        "question_targets": list(targets),
        "target_hits": target_hits,
        "answer_numbers": list(answer_numbers),
        "evidence_numbers_retained": retained_numbers,
        "valid_citation_count": len(valid_citations),
        "refusal_hits": refusal_hits,
    }
