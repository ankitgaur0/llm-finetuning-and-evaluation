"""IRS Publication 15-T (2025), Worksheet 1A and Percentage Method Tables for Automated Payroll Systems.

Source: https://www.irs.gov/pub/irs-prior/p15t--2025.pdf, pages 9 (worksheet) and 11 (annual tables).
Data only. A new tax year gets a new module; this one is frozen.
"""

from decimal import Decimal

TAX_YEAR = 2025

PAY_PERIODS: dict[str, int] = {
    "daily": 260,
    "weekly": 52,
    "biweekly": 26,
    "semimonthly": 24,
    "monthly": 12,
    "quarterly": 4,
    "semiannually": 2,
}

FILING_STATUSES = ("single", "married_filing_jointly", "head_of_household")

# Worksheet 1A line 1g: subtracted unless the Step 2 checkbox is checked. "single" also covers MFS.
STEP1G_AMOUNT: dict[str, Decimal] = {
    "married_filing_jointly": Decimal("12900"),
    "single": Decimal("8600"),
    "head_of_household": Decimal("8600"),
}

# Row = (column A at least, column B less than or None, column C tentative amount, column D rate)
Row = tuple[Decimal, Decimal | None, Decimal, Decimal]


def _rows(*rows: tuple[str, str | None, str, str]) -> tuple[Row, ...]:
    return tuple((Decimal(a), None if b is None else Decimal(b), Decimal(c), Decimal(d)) for a, b, c, d in rows)


STANDARD: dict[str, tuple[Row, ...]] = {
    "married_filing_jointly": _rows(
        ("0", "17100", "0", "0"),
        ("17100", "40950", "0", "0.10"),
        ("40950", "114050", "2385.00", "0.12"),
        ("114050", "223800", "11157.00", "0.22"),
        ("223800", "411700", "35302.00", "0.24"),
        ("411700", "518150", "80398.00", "0.32"),
        ("518150", "768700", "114462.00", "0.35"),
        ("768700", None, "202154.50", "0.37"),
    ),
    "single": _rows(
        ("0", "6400", "0", "0"),
        ("6400", "18325", "0", "0.10"),
        ("18325", "54875", "1192.50", "0.12"),
        ("54875", "109750", "5578.50", "0.22"),
        ("109750", "203700", "17651.00", "0.24"),
        ("203700", "256925", "40199.00", "0.32"),
        ("256925", "632750", "57231.00", "0.35"),
        ("632750", None, "188769.75", "0.37"),
    ),
    "head_of_household": _rows(
        ("0", "13900", "0", "0"),
        ("13900", "30900", "0", "0.10"),
        ("30900", "78750", "1700.00", "0.12"),
        ("78750", "117250", "7442.00", "0.22"),
        ("117250", "211200", "15912.00", "0.24"),
        ("211200", "264400", "38460.00", "0.32"),
        ("264400", "640250", "55484.00", "0.35"),
        ("640250", None, "187031.50", "0.37"),
    ),
}

STEP2_CHECKBOX: dict[str, tuple[Row, ...]] = {
    "married_filing_jointly": _rows(
        ("0", "15000", "0", "0"),
        ("15000", "26925", "0", "0.10"),
        ("26925", "63475", "1192.50", "0.12"),
        ("63475", "118350", "5578.50", "0.22"),
        ("118350", "212300", "17651.00", "0.24"),
        ("212300", "265525", "40199.00", "0.32"),
        ("265525", "390800", "57231.00", "0.35"),
        ("390800", None, "101077.25", "0.37"),
    ),
    "single": _rows(
        ("0", "7500", "0", "0"),
        ("7500", "13463", "0", "0.10"),
        ("13463", "31738", "596.25", "0.12"),
        ("31738", "59175", "2789.25", "0.22"),
        ("59175", "106150", "8825.50", "0.24"),
        ("106150", "132763", "20099.50", "0.32"),
        ("132763", "320675", "28615.50", "0.35"),
        ("320675", None, "94384.88", "0.37"),
    ),
    "head_of_household": _rows(
        ("0", "11250", "0", "0"),
        ("11250", "19750", "0", "0.10"),
        ("19750", "43675", "850.00", "0.12"),
        ("43675", "62925", "3721.00", "0.22"),
        ("62925", "109900", "7956.00", "0.24"),
        ("109900", "136500", "19230.00", "0.32"),
        ("136500", "324425", "27742.00", "0.35"),
        ("324425", None, "93515.75", "0.37"),
    ),
}


def schedule(filing_status: str, step2_checkbox: bool) -> tuple[Row, ...]:
    return (STEP2_CHECKBOX if step2_checkbox else STANDARD)[filing_status]
