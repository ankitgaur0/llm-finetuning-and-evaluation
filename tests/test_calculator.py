"""Ground-truth checks against IRS Pub 15-T (2025). If these fail, the model learns wrong answers."""

from decimal import Decimal

import pytest

from llm_finetuning.projects.p03_tax_reasoning_grpo import tax_tables as T
from llm_finetuning.projects.p03_tax_reasoning_grpo.calculator import (
    Scenario,
    classify_error,
    compute,
    counterfactuals,
    withholding,
)

D = Decimal


def test_worksheet_1a_hand_example():
    # MFJ, $2,000 biweekly, no checkbox: 52,000 - 12,900 = 39,100 -> 10% row -> (39,100-17,100)*0.10 = 2,200 / 26
    s = Scenario("married_filing_jointly", D("2000"), "biweekly")
    b = compute(s)
    assert b.adjusted_annual == D("39100")
    assert b.tentative_annual == D("2200.0")
    assert b.withholding == D("84.62")


def test_credits_and_extra_withholding_order():
    # Same wages, $2,000 credit: 84.615 - 76.923 = 7.69; plus $50 extra
    s = Scenario("married_filing_jointly", D("2000"), "biweekly", dependents_credit=D("2000"), extra_withholding=D("50"))
    assert withholding(s) == D("57.69")


def test_credit_floors_at_zero_but_extra_still_applies():
    s = Scenario("single", D("500"), "weekly", dependents_credit=D("6000"), extra_withholding=D("25"))
    assert withholding(s) == D("25.00")


def test_step2_checkbox_uses_other_schedule_and_no_1g():
    s = Scenario("single", D("3000"), "semimonthly", step2_checkbox=True)
    b = compute(s)
    assert b.adjusted_annual == D("72000")
    assert b.bracket[0] == D("59175") and b.bracket[3] == D("0.24")


@pytest.mark.parametrize("status", T.FILING_STATUSES)
@pytest.mark.parametrize("checkbox", [False, True])
def test_tax_is_continuous_at_every_bracket_edge(status, checkbox):
    rows = T.schedule(status, checkbox)
    for (lower, upper, base, rate), (_, _, next_base, _) in zip(rows, rows[1:], strict=False):
        at_edge = base + (upper - lower) * rate
        assert abs(at_edge - next_base) <= D("1.00"), f"{status} {checkbox} edge {upper}: {at_edge} vs {next_base}"


@pytest.mark.parametrize(
    "status,adjusted_weekly,expected_weekly",
    [
        # Pub 15-T 2025 p.56, manual WEEKLY tables (fold in the $12,900/$8,600): C + D*(wage - E)
        ("married_filing_jointly", D("1500"), D("45.90") + D("0.12") * (D("1500") - D("1036"))),
        ("married_filing_jointly", D("3000"), D("214.50") + D("0.22") * (D("3000") - D("2441"))),
        ("single", D("800"), D("23.00") + D("0.12") * (D("800") - D("518"))),
        ("single", D("3000"), D("339.46") + D("0.24") * (D("3000") - D("2276"))),
    ],
)
def test_matches_irs_manual_weekly_tables_within_rounding(status, adjusted_weekly, expected_weekly):
    s = Scenario(status, adjusted_weekly, "weekly")
    assert abs(withholding(s) - expected_weekly) <= D("1.00")


def test_monotonic_in_wages_and_checkbox_never_lowers():
    base = Scenario("head_of_household", D("1800"), "biweekly")
    more = Scenario("head_of_household", D("1801"), "biweekly")
    assert withholding(more) >= withholding(base)
    assert withholding(Scenario("head_of_household", D("1800"), "biweekly", step2_checkbox=True)) >= withholding(base)


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        Scenario("widow", D("100"), "weekly")
    with pytest.raises(ValueError):
        Scenario("single", D("-1"), "weekly")
    with pytest.raises(ValueError):
        Scenario("single", D("100"), "fortnightly")


def test_roundtrip_dict():
    s = Scenario("single", D("1234.56"), "monthly", True, D("500"), D("1000"), D("0"), D("10"))
    assert Scenario.from_dict(s.to_dict()) == s


def test_classify_error_identifies_specific_mistakes():
    s = Scenario("married_filing_jointly", D("2000"), "biweekly", dependents_credit=D("2000"), extra_withholding=D("50"))
    truth = withholding(s)
    cf = counterfactuals(s)
    assert classify_error(s, float(truth), truth) == "correct"
    assert classify_error(s, None, truth) == "no_answer"
    assert classify_error(s, float(truth) + 0.4, truth) == "rounding"
    assert classify_error(s, float(cf["missing_credit"]), truth) == "missing_credit"
    assert classify_error(s, float(cf["missing_extra"]), truth) == "missing_extra"
    assert classify_error(s, float(cf["wrong_periods_weekly"]), truth) == "wrong_periods"
    assert classify_error(s, 99999.0, truth) == "other"
