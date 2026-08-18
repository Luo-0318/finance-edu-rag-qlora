"""Deterministic calculators for common beginner finance questions.

The module is deliberately conservative: it returns ``None`` when the input
is ambiguous and lets the normal educational model answer instead.  It does
not fetch market data and never makes a trading recommendation.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_UP, getcontext
from typing import Any


getcontext().prec = 28
NUMBER = r"-?\d+(?:\.\d+)?"
YEAR_NUMBER = rf"(?:{NUMBER}|一|二|两|三|四|五|六|七|八|九|十)"
CHINESE_INTEGERS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


@dataclass(frozen=True)
class CalculationResult:
    kind: str
    formula: str
    inputs: dict[str, Any]
    result: str
    answer: str
    boundary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def d(value: str | int | float | Decimal) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def percent(value: str) -> Decimal:
    return d(value) / d(100)


def parse_years(value: str) -> Decimal:
    return d(CHINESE_INTEGERS[value]) if value in CHINESE_INTEGERS else d(value)


def fmt_number(value: Decimal, places: int = 2) -> str:
    quantum = d(1).scaleb(-places)
    text = format(value.quantize(quantum, rounding=ROUND_HALF_UP), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def fmt_percent(value: Decimal, places: int = 2) -> str:
    return f"{fmt_number(value * 100, places)}%"


def parse_amount(number: str, unit: str | None) -> Decimal:
    multipliers = {None: d(1), "元": d(1), "万元": d(10_000), "亿元": d(100_000_000)}
    return d(number) * multipliers[unit]


def fmt_money(value: Decimal) -> str:
    absolute = abs(value)
    if absolute >= d(100_000_000) and value % d(100_000_000) == 0:
        return f"{fmt_number(value / d(100_000_000))}亿元"
    if absolute >= d(10_000) and value % d(10_000) == 0:
        return f"{fmt_number(value / d(10_000))}万元"
    return f"{fmt_number(value)}元"


def compound_calculation(question: str) -> CalculationResult | None:
    if "复利" not in question and not all(cue in question for cue in ("本金", "年", "收益率")):
        return None
    principal_match = re.search(rf"(?:本金|投入|存入|初始资金)[^\d]{{0,8}}({NUMBER})\s*(亿元|万元|元)", question)
    if not principal_match:
        principal_match = re.search(rf"(?:^|[，。；：])\s*({NUMBER})\s*(亿元|万元|元)[^，。；]{{0,12}}(?:按|以).{{0,8}}(?:收益率|利率)", question)
    rate_match = re.search(rf"(?:年(?:化)?(?:收益率|利率)|每年)[^\d]{{0,8}}({NUMBER})\s*%", question)
    years_match = re.search(rf"({YEAR_NUMBER})\s*年(?:后|期|时间)?", question)
    if not (principal_match and rate_match and years_match):
        return None
    principal = parse_amount(principal_match.group(1), principal_match.group(2))
    rate = percent(rate_match.group(1))
    years = parse_years(years_match.group(1))
    if years != years.to_integral_value() or principal <= 0 or rate <= -1 or years <= 0:
        return None
    future = principal * (d(1) + rate) ** int(years)
    formula = "终值＝本金×(1+每期收益率)^期数"
    answer = (
        f"公式：{formula}。\n"
        f"代入：{fmt_money(principal)}×(1+{fmt_percent(rate)})^{int(years)}＝{fmt_money(future)}。\n"
        f"结果：按题设假定，{int(years)}年后的理论终值为{fmt_money(future)}。\n"
        "边界：这是假设收益率稳定且收益持续再投入的数学结果，不是实际投资收益承诺。"
    )
    return CalculationResult("compound_future_value", formula, {"principal": str(principal), "rate": str(rate), "years": int(years)}, fmt_money(future), answer, "固定收益率假设，不代表未来表现。")


def fee_calculation(question: str) -> CalculationResult | None:
    if not any(cue in question for cue in ("费用", "费率", "管理费", "托管费", "销售服务费")):
        return None
    if "不考虑费用" in question and not any(cue in question for cue in ("费率", "管理费", "托管费", "销售服务费", "费用多少")):
        return None
    amount_matches = list(re.finditer(rf"({NUMBER})\s*(亿元|万元|元)", question))
    rates = [percent(value) for value in re.findall(rf"({NUMBER})\s*%", question)]
    if not amount_matches or not rates:
        return None
    amount_match = max(amount_matches, key=lambda m: parse_amount(m.group(1), m.group(2)))
    amount = parse_amount(amount_match.group(1), amount_match.group(2))
    total_rate = sum(rates, d(0))
    if amount <= 0 or total_rate <= 0 or total_rate > d(0.2):
        return None
    fee = amount * total_rate
    rate_text = "+".join(fmt_percent(rate) for rate in rates)
    formula = "估算费用＝资产金额×各项适用费率之和"
    answer = (
        f"公式：{formula}。\n"
        f"代入：{fmt_money(amount)}×({rate_text})＝{fmt_money(amount)}×{fmt_percent(total_rate)}＝{fmt_money(fee)}。\n"
        f"结果：按题设简化估算，费用为{fmt_money(fee)}。\n"
        "边界：基金管理费等通常按资产净值逐日计提，实际金额还受持有期间和净值变化影响。"
    )
    return CalculationResult("fee_estimate", formula, {"asset_amount": str(amount), "rates": [str(x) for x in rates]}, fmt_money(fee), answer, "简化年度估算，实际费用以产品文件和每日计提为准。")


def drawdown_calculation(question: str) -> CalculationResult | None:
    if "回撤" not in question:
        return None
    match = re.search(rf"(?:从|高点(?:是|为)?|涨到)\s*({NUMBER})\s*(?:元|点)?[^\d]{{0,16}}(?:跌到|降到|下降到|低点(?:是|为)?)\s*({NUMBER})", question)
    if not match:
        return None
    high, low = d(match.group(1)), d(match.group(2))
    if high <= 0 or low < 0 or low > high:
        return None
    magnitude = (high - low) / high
    formula = "回撤幅度＝(高点－随后低点)÷高点"
    answer = (
        f"公式：{formula}。\n"
        f"代入：({fmt_number(high)}－{fmt_number(low)})÷{fmt_number(high)}＝{fmt_percent(magnitude)}。\n"
        f"结果：这段区间的回撤幅度为{fmt_percent(magnitude)}，若用带方向的回撤率表示则为－{fmt_percent(magnitude)}。\n"
        "边界：历史回撤不是未来最大亏损上限，比较时还要使用相同的观察区间。"
    )
    return CalculationResult("drawdown", formula, {"high": str(high), "low": str(low)}, fmt_percent(magnitude), answer, "历史区间指标，不是未来损失上限。")


def real_return_calculation(question: str) -> CalculationResult | None:
    if "通胀" not in question or not any(cue in question for cue in ("实际收益", "实际回报", "购买力")):
        return None
    nominal = re.search(rf"(?:名义)?(?:收益率|回报率)[^\d]{{0,8}}({NUMBER})\s*%", question)
    inflation = re.search(rf"通胀(?:率)?[^\d]{{0,8}}({NUMBER})\s*%", question)
    if not (nominal and inflation):
        return None
    n, i = percent(nominal.group(1)), percent(inflation.group(1))
    if n <= -1 or i <= -1:
        return None
    result = (d(1) + n) / (d(1) + i) - d(1)
    formula = "实际收益率＝(1+名义收益率)÷(1+通胀率)－1"
    answer = (
        f"公式：{formula}。\n"
        f"代入：(1+{fmt_percent(n)})÷(1+{fmt_percent(i)})－1＝{fmt_percent(result)}。\n"
        f"结果：扣除通胀影响后的实际购买力收益约为{fmt_percent(result)}。\n"
        "边界：这里尚未扣除税费和交易成本。"
    )
    return CalculationResult("real_return", formula, {"nominal_rate": str(n), "inflation_rate": str(i)}, fmt_percent(result), answer, "未计税费。")


def loss_recovery_calculation(question: str) -> CalculationResult | None:
    if "回本" not in question:
        return None
    match = re.search(rf"(?:下跌|亏损)\s*({NUMBER})\s*%", question)
    if not match:
        return None
    loss = percent(match.group(1))
    if loss <= 0 or loss >= 1:
        return None
    required = loss / (d(1) - loss)
    formula = "回本所需涨幅＝亏损比例÷(1－亏损比例)"
    answer = (
        f"公式：{formula}。\n"
        f"代入：{fmt_percent(loss)}÷(1－{fmt_percent(loss)})＝{fmt_percent(required)}。\n"
        f"结果：下跌{fmt_percent(loss)}后，需要从剩余价值上涨{fmt_percent(required)}才能回到原点。\n"
        "原因是下跌和回升使用的计算基数不同。"
    )
    return CalculationResult("loss_recovery", formula, {"loss_rate": str(loss)}, fmt_percent(required), answer, "忽略费用和税费。")


def simple_return_calculation(question: str) -> CalculationResult | None:
    if not any(cue in question for cue in ("收益率", "涨幅", "持有期回报")):
        return None
    match = re.search(rf"(?:从|买入(?:价)?(?:是|为)?)\s*({NUMBER})\s*(?:元)?[^\d]{{0,16}}(?:涨到|变为|卖出(?:价)?(?:是|为)?)\s*({NUMBER})", question)
    if not match:
        match = re.search(rf"({NUMBER})\s*元?\s*(?:买入|买进)[^\d]{{0,16}}(?:涨到|变为|卖出(?:价)?(?:是|为)?)\s*({NUMBER})", question)
    if not match:
        return None
    start, end = d(match.group(1)), d(match.group(2))
    if start <= 0:
        return None
    result = (end - start) / start
    formula = "简单收益率＝(期末价值－期初价值)÷期初价值"
    answer = (
        f"公式：{formula}。\n"
        f"代入：({fmt_number(end)}－{fmt_number(start)})÷{fmt_number(start)}＝{fmt_percent(result)}。\n"
        f"结果：不计分红、税费和交易成本时，简单收益率为{fmt_percent(result)}。"
    )
    return CalculationResult("simple_return", formula, {"start": str(start), "end": str(end)}, fmt_percent(result), answer, "未计分红、税费和交易成本。")


def cumulative_two_period_calculation(question: str) -> CalculationResult | None:
    if "累计收益率" not in question:
        return None
    gains = re.findall(rf"(?:涨|上涨)\s*({NUMBER})\s*%", question)
    losses = re.findall(rf"(?:跌|下跌|亏损)\s*({NUMBER})\s*%", question)
    if len(gains) != 1 or len(losses) != 1:
        return None
    gain, loss = percent(gains[0]), percent(losses[0])
    result = (d(1) + gain) * (d(1) - loss) - d(1)
    formula = "累计收益率＝(1+第一期收益率)×(1+第二期收益率)－1"
    answer = (
        f"公式：{formula}。\n"
        f"代入：(1+{fmt_percent(gain)})×(1－{fmt_percent(loss)})－1＝{fmt_percent(result)}。\n"
        f"结果：两年累计收益率为{fmt_percent(result)}。涨跌幅使用的基数不同，先涨后跌相同比例不会回到原点。"
    )
    return CalculationResult("two_period_cumulative_return", formula, {"gain": str(gain), "loss": str(loss)}, fmt_percent(result), answer, "未计费用和税费。")


def annualized_return_calculation(question: str) -> CalculationResult | None:
    if "年化收益率" not in question and "复利计算年化" not in question:
        return None
    values = re.search(rf"(?:本金|期初(?:价值)?)?\s*({NUMBER})\s*元[^0-9]{{0,12}}({YEAR_NUMBER})\s*年后[^\d]{{0,8}}(?:变成|变为|达到)\s*({NUMBER})\s*元", question)
    if not values:
        return None
    start, years, end = d(values.group(1)), parse_years(values.group(2)), d(values.group(3))
    if start <= 0 or end <= 0 or years <= 0 or years != years.to_integral_value():
        return None
    result = (end / start) ** (d(1) / years) - d(1)
    formula = "复合年化收益率＝(期末价值÷期初价值)^(1÷年数)－1"
    answer = (
        f"公式：{formula}。\n"
        f"代入：({fmt_number(end)}÷{fmt_number(start)})^(1÷{int(years)})－1＝{fmt_percent(result)}。\n"
        f"结果：复合年化收益率为{fmt_percent(result)}。年化是可比口径，不代表每年都实际获得相同收益。"
    )
    return CalculationResult("annualized_return", formula, {"start": str(start), "end": str(end), "years": int(years)}, fmt_percent(result), answer, "年化口径不代表逐年固定收益。")


def current_yield_calculation(question: str) -> CalculationResult | None:
    if "当期收益率" not in question or "票息" not in question:
        return None
    coupon = re.search(rf"(?:每年)?票息[^\d]{{0,8}}({NUMBER})\s*元", question)
    price = re.search(rf"(?:当前)?价格[^\d]{{0,8}}({NUMBER})\s*元", question)
    if not (coupon and price):
        return None
    c, p = d(coupon.group(1)), d(price.group(1))
    if c < 0 or p <= 0:
        return None
    result = c / p
    formula = "简单当期收益率＝年票息÷当前价格"
    answer = (
        f"公式：{formula}。\n"
        f"代入：{fmt_number(c)}÷{fmt_number(p)}＝{fmt_percent(result)}。\n"
        f"结果：简单当期收益率约为{fmt_percent(result)}。它没有计入到期价差、再投资和信用风险，不等于到期收益率。"
    )
    return CalculationResult("bond_current_yield", formula, {"coupon": str(c), "price": str(p)}, fmt_percent(result), answer, "不等于到期收益率。")


def weighted_portfolio_calculation(question: str) -> CalculationResult | None:
    if "组合收益率" not in question:
        return None
    pairs = re.findall(rf"({NUMBER})\s*%[^，。；]{{0,12}}?(?:收益|上涨|涨|亏损|下跌|跌)\s*({NUMBER})\s*%", question)
    if len(pairs) != 2:
        return None
    # Detect whether each return is described as a loss.
    segments = re.findall(rf"({NUMBER})\s*%[^，。；]{{0,12}}?(收益|上涨|涨|亏损|下跌|跌)\s*({NUMBER})\s*%", question)
    weights = [percent(item[0]) for item in segments]
    returns = [percent(item[2]) * (-1 if item[1] in ("亏损", "下跌", "跌") else 1) for item in segments]
    if len(weights) != 2 or sum(weights, d(0)) != d(1):
        return None
    result = sum((w * r for w, r in zip(weights, returns)), d(0))
    formula = "组合收益率＝各资产期初权重×各自收益率后求和"
    terms = "+".join(f"{fmt_percent(w)}×({fmt_percent(r)})" for w, r in zip(weights, returns))
    answer = (
        f"公式：{formula}。\n"
        f"代入：{terms}＝{fmt_percent(result)}。\n"
        f"结果：组合收益率为{fmt_percent(result)}。这里假设期间没有资金进出或再平衡。"
    )
    return CalculationResult("weighted_portfolio_return", formula, {"weights": [str(x) for x in weights], "returns": [str(x) for x in returns]}, fmt_percent(result), answer, "假设无资金进出和再平衡。")


CALCULATORS = (
    compound_calculation,
    fee_calculation,
    drawdown_calculation,
    real_return_calculation,
    loss_recovery_calculation,
    cumulative_two_period_calculation,
    annualized_return_calculation,
    current_yield_calculation,
    weighted_portfolio_calculation,
    simple_return_calculation,
)


def try_calculate(question: str) -> CalculationResult | None:
    """Return a deterministic result only for an unambiguous supported case."""
    normalized = " ".join(question.strip().split())
    if not normalized:
        return None
    for calculator in CALCULATORS:
        result = calculator(normalized)
        if result is not None:
            return result
    return None
