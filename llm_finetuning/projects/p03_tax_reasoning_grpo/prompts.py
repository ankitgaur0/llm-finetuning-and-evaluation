"""Prompt contract: the model gets the official method + the two schedules for its filing status."""

from llm_finetuning.projects.p03_tax_reasoning_grpo import tax_tables as T

ANSWER_TAG = "<answer>DOLLARS.CENTS</answer>"

SYSTEM_PROMPT = f"""You are a payroll assistant computing US federal income tax withholding for one pay period
using IRS Publication 15-T ({T.TAX_YEAR}), Worksheet 1A (percentage method, automated payroll, Form W-4 2020 or later).

Method:
1. Annual wages = wages per period x pay periods (weekly 52, biweekly 26, semimonthly 24, monthly 12).
2. Add Step 4(a) other income. Subtract Step 4(b) deductions. If the Step 2 checkbox is NOT checked also
   subtract $12,900 (married filing jointly) or $8,600 (otherwise). Floor at $0. This is the adjusted annual wage.
3. Use the STANDARD schedule if the Step 2 checkbox is not checked, otherwise the Step 2 Checkbox schedule.
   Find the row where column A <= adjusted annual wage < column B. Tentative annual tax = C + (wage - A) x D.
4. Divide by pay periods. Subtract Step 3 credits divided by pay periods. Floor at $0.
5. Add Step 4(c) extra withholding. Round to cents.

Reason step by step, showing each intermediate number. Finish with exactly one line of the form
{ANSWER_TAG} containing only the final number (no $ sign), for example <answer>412.37</answer>."""


def schedule_text(filing_status: str) -> str:
    def rows(table: tuple[T.Row, ...]) -> str:
        lines = []
        for lower, upper, base, rate in table:
            upper_text = f"${upper:,.0f}" if upper is not None else "and over"
            lines.append(f"  A ${lower:,.0f} | B {upper_text} | C ${base:,.2f} | D {rate * 100:.0f}% | E ${lower:,.0f}")
        return "\n".join(lines)

    label = filing_status.replace("_", " ")
    return (
        f"Annual percentage method tables ({T.TAX_YEAR}) for {label}:\n"
        f"STANDARD schedule (Step 2 box not checked):\n{rows(T.STANDARD[filing_status])}\n"
        f"Step 2 Checkbox schedule (Step 2 box checked):\n{rows(T.STEP2_CHECKBOX[filing_status])}"
    )


def build_messages(scenario_text: str, filing_status: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{schedule_text(filing_status)}\n\n{scenario_text}"},
    ]
