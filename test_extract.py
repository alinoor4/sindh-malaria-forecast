import pandas as pd
import pytest

from download import bulletins
from extract import DATA, LABELS, problems, sindh_table

NAMES = [d for d in LABELS if LABELS[d] == d]


def word(text, x, y):
    return dict(text=text, x0=x, x1=x + 5 * len(text), top=y - 4, bottom=y + 4)


def page(rows, total):
    """A fake page laid out like a bulletin: names wrap over two lines, and a second disease sits beside malaria."""
    words = [word("District", 60, 10), word("Districts", 60, 40), word("Malaria", 150, 40), word("ILI", 220, 40)]
    for i, (name, cases) in enumerate(rows):
        y = 60 + 20 * i
        parts = name.split()
        words += [word(p, 60, y + 10 * (j - (len(parts) - 1) / 2)) for j, p in enumerate(parts)]
        words += [word(str(cases), 160, y), word("999", 220, y)]
    y = 60 + 20 * len(rows)
    words += [word("Total", 60, y), word("99999", 220, y + 4)] + ([word(total, 155, y + 4)] if total else [])
    return words


def test_names_and_counts_are_paired():
    rows = [("Badin", 12), ("Karachi East", 3), ("Tando Allahyar", 7)]
    assert sindh_table(page(rows, "22")) == (rows, 22)


def test_lab_rows_count_towards_the_total_only():
    rows, total = sindh_table(page([("Badin", 12), ("Sindh Labs", 5)], "17"))
    assert rows == [("Badin", 12), (None, 5)] and total == 17


def test_missing_total_is_not_taken_from_the_next_column():
    assert sindh_table(page([("Badin", 12)], None)) == ([("Badin", 12)], None)


def test_unknown_row_is_an_error_not_a_shift():
    with pytest.raises(ValueError, match="1 row labels but 2 counts"):
        sindh_table(page([("Atlantis", 5), ("Badin", 12)], "17"))


def test_a_table_must_match_both_printed_totals():
    rows = [(d, 1) for d in NAMES]
    assert problems(rows, 30, 30) == []
    assert problems(rows, None, 30) == []
    assert problems(rows, 31, 31) and problems(rows, 30, 29) and problems(rows, None, None)
    assert problems(rows[1:], 29, 29)


def test_every_style_of_file_name_is_dated():
    html = "".join(f"<a href='/wp-content/uploads/{u}'>" for u in (
        "2024/09/Weekly_Report-36-2024.pdf", "2025/04/IDSR%20Week%2013%20Bulletin%20(2025).pdf",
        "2026/05/IDSRS Weekly Report-18-NG (1).pdf", "2022/04/IDSR-Weekly-Report-12-2022.pdf"))
    assert set(bulletins(html)) == {(2024, 36), (2025, 13), (2026, 18)}


def test_saved_data_adds_up_to_the_bulletins():
    checks = pd.read_csv(DATA / "checks.csv").set_index(["year", "week"])
    cases = pd.read_csv(DATA / "malaria.csv").groupby(["year", "week"]).cases
    passed = checks[checks.problem.isna()]
    assert list(cases.size().index) == list(passed.index) and (cases.size() == 30).all()
    not_in_a_district = passed.national_summary - cases.sum()  # lab and private hospital rows
    assert not_in_a_district[not_in_a_district != 0].to_dict() == {
        (2025, 21): 10, (2025, 22): 10, (2025, 23): 9, (2025, 24): 21, (2025, 25): 19, (2025, 26): 33}
