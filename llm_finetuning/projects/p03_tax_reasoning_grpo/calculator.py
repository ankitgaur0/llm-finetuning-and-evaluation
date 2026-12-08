"""Deterministic ground truth: Pub 15-T Worksheet 1A (percentage method, automated payroll, W-4 2020+)."""

from dataclasses import asdict, dataclass, replace
from decimal import ROUND_HALF_UP, Decimal

from llm_finetuning.projects.p03_tax_reasoning_grpo import tax_tables as T

CENT = Decimal("0.01")
ZERO = Decimal("0")


@dataclass(frozen=True)
class Scenario:
    filing_status: str
    wages_per_period: Decimal
    pay_frequency: str
    step2_checkbox: bool = False
    dependents_credit: Decimal = ZERO  # W-4 Step 3, annual
    other_income: Decimal = ZERO  # W-4 Step 4(a), annual
    deductions: Decimal = ZERO  # W-4 Step 4(b), annual
    extra_withholding: Decimal = ZERO  # W-4 Step 4(c), per pay period

    def __post_init__(self) -> None:
        if self.filing_status not in T.FILING_STATUSES:
            raise ValueError(f"unknown filing_status {self.filing_status!r}")
        if self.pay_frequency not in T.PAY_PERIODS:
            raise ValueError(f"unknown pay_frequency {self.pay_frequency!r}")
        for name in ("wages_per_period", "dependents_credit", "other_income", "deductions", "extra_withholding"):
            value = getattr(self, name)
            if not isinstance(value, Decimal):
                object.__setattr__(self, name, Decimal(str(value)))
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")

    def to_dict(self) -> dict:
        return {k: (str(v) if isinstance(v, Decimal) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: dict) -> "Scenario":
        return cls(**data)


@dataclass(frozen=True)
class Breakdown:
    periods: int
    annual_wages: Decimal  # 1c
    adjusted_annual: Decimal  # 1i
    bracket: T.Row  # row used in 2b-2d
    tentative_annual: Decimal  # 2g
    tentative_period: Decimal  # 2h
    credit_period: Decimal  # 3b
    after_credit: Decimal  # 3c
    withholding: Decimal  # 4b, rounded to cents


def find_bracket(adjusted_annual: Decimal, filing_status: str, step2_checkbox: bool) -> T.Row:
    for row in T.schedule(filing_status, step2_checkbox):
        lower, upper, _, _ = row
        if adjusted_annual >= lower and (upper is None or adjusted_annual < upper):
            return row
    raise ValueError(f"no bracket for {adjusted_annual}")


def compute(s: Scenario) -> Breakdown:
    periods = T.PAY_PERIODS[s.pay_frequency]
    annual_wages = s.wages_per_period * periods
    step1g = ZERO if s.step2_checkbox else T.STEP1G_AMOUNT[s.filing_status]
    adjusted_annual = max(ZERO, annual_wages + s.other_income - (s.deductions + step1g))
    bracket = find_bracket(adjusted_annual, s.filing_status, s.step2_checkbox)
    lower, _, base, rate = bracket
    tentative_annual = base + (adjusted_annual - lower) * rate
    tentative_period = tentative_annual / periods
    credit_period = s.dependents_credit / periods
    after_credit = max(ZERO, tentative_period - credit_period)
    withholding = (after_credit + s.extra_withholding).quantize(CENT, rounding=ROUND_HALF_UP)
    return Breakdown(
        periods, annual_wages, adjusted_annual, bracket, tentative_annual, tentative_period,
        credit_period, after_credit, withholding,
    )


def withholding(s: Scenario) -> Decimal:
    return compute(s).withholding


def counterfactuals(s: Scenario) -> dict[str, Decimal]:
    """Answers a model would produce after one specific mistake; used to label failure modes."""
    periods = T.PAY_PERIODS[s.pay_frequency]
    b = compute(s)
    out = {
        "missing_credit": withholding(replace(s, dependents_credit=ZERO)),
        "missing_extra": withholding(replace(s, extra_withholding=ZERO)),
        "step2_flipped": withholding(replace(s, step2_checkbox=not s.step2_checkbox)),
        "ignored_4a_4b": withholding(replace(s, other_income=ZERO, deductions=ZERO)),
        "annual_not_divided": (b.tentative_annual - s.dependents_credit).max(ZERO).quantize(CENT) + s.extra_withholding,
    }
    if not s.step2_checkbox:  # forgot line 1g but used the right schedule
        adjusted = max(ZERO, b.annual_wages + s.other_income - s.deductions)
        lower, _, base, rate = find_bracket(adjusted, s.filing_status, False)
        tentative = (base + (adjusted - lower) * rate) / periods
        out["missed_std_amount"] = (max(ZERO, tentative - b.credit_period) + s.extra_withholding).quantize(CENT)
    for freq, _n in T.PAY_PERIODS.items():
        if freq != s.pay_frequency:
            out[f"wrong_periods_{freq}"] = withholding(replace(s, pay_frequency=freq))
    return out


def classify_error(s: Scenario, predicted: float | None, truth: Decimal, tolerance: Decimal = CENT) -> str:
    if predicted is None:
        return "no_answer"
    pred = Decimal(str(predicted))
    if abs(pred - truth) <= tolerance:
        return "correct"
    if abs(pred - truth) < Decimal("1"):
        return "rounding"
    for name, value in counterfactuals(s).items():
        if abs(pred - value) <= Decimal("0.05"):
            return "wrong_periods" if name.startswith("wrong_periods") else name
    return "other"
