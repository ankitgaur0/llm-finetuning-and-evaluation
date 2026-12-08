"""Natural-language wrappers for a Scenario. Split is by template id, so ids must be stable."""

import random
from dataclasses import dataclass
from decimal import Decimal

from llm_finetuning.projects.p03_tax_reasoning_grpo.calculator import Scenario

NAMES = ["Maria", "James", "Priya", "Daniel", "Aisha", "Tom", "Lucia", "Wei", "Noah", "Fatima", "Carlos", "Emma"]

STATUS_TEXT = {
    "single": "single (or married filing separately)",
    "married_filing_jointly": "married filing jointly",
    "head_of_household": "head of household",
}
FREQ_TEXT = {"weekly": "weekly", "biweekly": "every two weeks", "semimonthly": "twice a month", "monthly": "monthly"}
FREQ_WORD = {"weekly": "weekly", "biweekly": "biweekly", "semimonthly": "semimonthly", "monthly": "monthly"}


def money(value: Decimal) -> str:
    return f"${value:,.2f}"


def phrases(s: Scenario, rng: random.Random) -> dict[str, str]:
    return {
        "name": rng.choice(NAMES),
        "status": STATUS_TEXT[s.filing_status],
        "status_key": s.filing_status.replace("_", " "),
        "wages": money(s.wages_per_period),
        "freq": FREQ_TEXT[s.pay_frequency],
        "freq_word": FREQ_WORD[s.pay_frequency],
        "step2": "checked" if s.step2_checkbox else "not checked",
        "step2_sentence": (
            "The Step 2(c) box for multiple jobs is checked." if s.step2_checkbox
            else "Step 2 (multiple jobs) is left blank."
        ),
        "credit": money(s.dependents_credit),
        "credit_sentence": (
            f"Step 3 claims {money(s.dependents_credit)} in dependent and other credits." if s.dependents_credit
            else "Step 3 (dependents) is empty."
        ),
        "other_income": money(s.other_income),
        "deductions": money(s.deductions),
        "step4ab_sentence": (
            f"Step 4(a) other income is {money(s.other_income)} and Step 4(b) deductions are {money(s.deductions)}."
            if (s.other_income or s.deductions) else "Steps 4(a) and 4(b) are both zero."
        ),
        "extra": money(s.extra_withholding),
        "extra_sentence": (
            f"Step 4(c) asks for an extra {money(s.extra_withholding)} withheld each paycheck." if s.extra_withholding
            else "No extra withholding is requested in Step 4(c)."
        ),
    }


@dataclass(frozen=True)
class Template:
    id: str
    text: str


TEMPLATES: list[Template] = [
    Template("t01", "{name} is {status} and earns {wages} {freq}. {step2_sentence} {credit_sentence} {step4ab_sentence} {extra_sentence} How much federal income tax should the employer withhold from this paycheck?"),
    Template("t02", "Payroll ticket #{name}: filing status {status_key}; gross wages {wages} per {freq_word} pay period; Step 2 checkbox {step2}; Step 3 credits {credit}; Step 4(a) {other_income}; Step 4(b) {deductions}; Step 4(c) {extra}. Compute the federal income tax withholding for one pay period."),
    Template("t03", "An employee submitted a 2020-or-later Form W-4 with these entries: Step 1(c) = {status}; Step 2(c) box {step2}; Step 3 = {credit}; Step 4(a) = {other_income}; Step 4(b) = {deductions}; Step 4(c) = {extra}. They are paid {wages} {freq}. What is the withholding amount for this period?"),
    Template("t04", "I run payroll for a small company. {name} gets {wages} {freq} and files as {status}. {step2_sentence} {credit_sentence} {step4ab_sentence} {extra_sentence} Using the percentage method for automated payroll, how much federal tax comes out of each check?"),
    Template("t05", "W-4 summary for {name}\n- Filing status: {status}\n- Pay: {wages}, paid {freq}\n- Step 2 checkbox: {step2}\n- Step 3 credits: {credit}\n- Step 4(a) other income: {other_income}\n- Step 4(b) deductions: {deductions}\n- Step 4(c) extra withholding: {extra}\nQuestion: federal income tax to withhold this pay period?"),
    Template("t06", "How much should be withheld for federal income tax from a single paycheck of {wages} ({freq_word} schedule) for {name}, who is {status}? {step2_sentence} {credit_sentence} {step4ab_sentence} {extra_sentence}"),
    Template("t07", "{name} just started a new job paying {wages} {freq}. On the W-4 they chose {status}. {step2_sentence} {credit_sentence} {step4ab_sentence} {extra_sentence} Walk through Worksheet 1A and give the federal withholding for one paycheck."),
    Template("t08", "Case: {status_key} employee, {freq_word} wages of {wages}. Step 2 box: {step2}. Dependents/other credits (Step 3): {credit}. Other income (4a): {other_income}. Deductions (4b): {deductions}. Extra (4c): {extra}. Determine the per-period federal income tax withholding."),
    Template("t09", "Our HR system shows {name} as {status} with {freq_word} gross pay of {wages}. {step2_sentence} {credit_sentence} {step4ab_sentence} {extra_sentence} What dollar amount of federal income tax is withheld this period?"),
    Template("t10", "Please compute the federal withholding. Employee: {name}. Status: {status}. Gross per period: {wages} ({freq}). Step 2(c): {step2}. Step 3: {credit}. Step 4(a): {other_income}. Step 4(b): {deductions}. Step 4(c): {extra}."),
    Template("t11", "{name} asked why their take-home changed. They are {status}, paid {wages} {freq}. {step2_sentence} {credit_sentence} {step4ab_sentence} {extra_sentence} Recompute the federal income tax withheld per paycheck."),
    Template("t12", "Given a Form W-4 (2020 or later) for a {status} taxpayer paid {wages} {freq}, with the Step 2 checkbox {step2}, Step 3 credits of {credit}, Step 4(a) of {other_income}, Step 4(b) of {deductions}, and Step 4(c) of {extra}: what is the federal income tax withholding for the pay period?"),
    Template("t13", "Scenario for the payroll exam. Worker {name}: {status_key}; {wages} each {freq_word} paycheck; multiple-jobs box {step2}; credits {credit}; other income {other_income}; deductions {deductions}; additional withholding {extra}. Find the federal income tax withheld from one paycheck."),
    Template("t14", "{name} ({status}) earns {wages} on a {freq_word} basis. {step2_sentence} {credit_sentence} {step4ab_sentence} {extra_sentence} Apply the IRS percentage method and report the amount to withhold."),
    Template("t15", "Employer question: for an employee who is {status}, grossing {wages} {freq}, with W-4 Step 2 checkbox {step2}, Step 3 {credit}, Step 4(a) {other_income}, Step 4(b) {deductions}, Step 4(c) {extra} — how much federal income tax do we withhold this pay period?"),
    Template("t16", "New hire paperwork for {name}: W-4 filing status {status}; pay {wages} {freq}. {step2_sentence} {credit_sentence} {step4ab_sentence} {extra_sentence} Calculate the federal withholding for the upcoming paycheck."),
    Template("t17", "Compute federal income tax withholding.\nFiling status: {status}\nWages this period: {wages}\nPay frequency: {freq_word}\nStep 2 checkbox: {step2}\nStep 3: {credit}\nStep 4(a): {other_income}\nStep 4(b): {deductions}\nStep 4(c): {extra}"),
    Template("t18", "{name} works {freq_word} shifts and is paid {wages} per period. Their W-4 says {status}. {step2_sentence} {credit_sentence} {step4ab_sentence} {extra_sentence} What should the payroll system withhold for federal income tax?"),
    Template("t19", "Audit check: an employee's W-4 lists {status}, Step 2 box {step2}, Step 3 {credit}, Step 4(a) {other_income}, Step 4(b) {deductions}, Step 4(c) {extra}. Gross wages are {wages} paid {freq}. Verify the federal withholding amount for one period."),
    Template("t20", "Help me with {name}'s paycheck. Pay is {wages} {freq}; W-4 status is {status}. {step2_sentence} {credit_sentence} {step4ab_sentence} {extra_sentence} State the federal income tax withholding for this pay period."),
]

TEMPLATES_BY_ID = {t.id: t for t in TEMPLATES}


def render(template: Template, scenario: Scenario, rng: random.Random) -> str:
    return template.text.format(**phrases(scenario, rng))
