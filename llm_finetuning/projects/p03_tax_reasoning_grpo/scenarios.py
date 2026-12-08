"""Stratified random W-4 scenarios. Difficulty controls which W-4 steps are non-trivial."""

import math
import random
from decimal import ROUND_HALF_UP, Decimal

from llm_finetuning.projects.p03_tax_reasoning_grpo import tax_tables as T
from llm_finetuning.projects.p03_tax_reasoning_grpo.calculator import CENT, Scenario

DIFFICULTIES = ("easy", "mid", "hard")
FREQUENCIES = ("weekly", "biweekly", "semimonthly", "monthly")
CREDIT_CHOICES = [0, 500, 1000, 2000, 2500, 4000, 4500, 6000]
ANNUAL_GROSS_RANGE = (18_000, 420_000)


def _money(value: float | Decimal) -> Decimal:
    return Decimal(str(value)).quantize(CENT, rounding=ROUND_HALF_UP)


def _wages_near_boundary(rng: random.Random, status: str, step2: bool, periods: int, other: Decimal, deductions: Decimal) -> Decimal:
    """Pick wages so the adjusted annual amount lands within $500 of a bracket edge (hard lookups)."""
    rows = T.schedule(status, step2)
    edge = rng.choice([row[0] for row in rows[1:]])
    offset = Decimal(rng.randint(-500, 500))
    step1g = Decimal(0) if step2 else T.STEP1G_AMOUNT[status]
    annual_wages = max(Decimal(5000), edge + offset - other + deductions + step1g)
    return _money(annual_wages / periods)


def sample_scenario(rng: random.Random, difficulty: str) -> Scenario:
    status = rng.choice(T.FILING_STATUSES)
    frequency = rng.choice(FREQUENCIES)
    periods = T.PAY_PERIODS[frequency]
    step2 = difficulty == "hard" and rng.random() < 0.6 or difficulty == "mid" and rng.random() < 0.2
    credit = Decimal(rng.choice(CREDIT_CHOICES)) if difficulty != "easy" and rng.random() < 0.7 else Decimal(0)
    other = Decimal(rng.randrange(0, 20_001, 500)) if difficulty == "hard" and rng.random() < 0.5 else Decimal(0)
    deductions = Decimal(rng.randrange(0, 15_001, 500)) if difficulty == "hard" and rng.random() < 0.5 else Decimal(0)
    extra = Decimal(rng.randrange(0, 301, 5)) if difficulty != "easy" and rng.random() < 0.5 else Decimal(0)
    if difficulty == "hard" and rng.random() < 0.5:
        wages = _wages_near_boundary(rng, status, step2, periods, other, deductions)
    else:
        low, high = (math.log(x) for x in ANNUAL_GROSS_RANGE)
        wages = _money(math.exp(rng.uniform(low, high)) / periods)  # log-uniform: payroll skews low
    return Scenario(status, wages, frequency, step2, credit, other, deductions, extra)


def sample_scenarios(n: int, seed: int, mix: dict[str, float]) -> list[tuple[Scenario, str]]:
    if abs(sum(mix.values()) - 1.0) > 1e-6 or set(mix) - set(DIFFICULTIES):
        raise ValueError(f"difficulty mix must cover {DIFFICULTIES} and sum to 1, got {mix}")
    rng = random.Random(seed)
    levels = rng.choices(list(mix), weights=list(mix.values()), k=n)
    seen: set[Scenario] = set()
    out: list[tuple[Scenario, str]] = []
    for level in levels:
        scenario = sample_scenario(rng, level)
        while scenario in seen:
            scenario = sample_scenario(rng, level)
        seen.add(scenario)
        out.append((scenario, level))
    return out
