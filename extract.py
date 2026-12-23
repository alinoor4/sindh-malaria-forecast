"""Read Sindh's district malaria counts from each bulletin and check them against the totals it prints.

Writes data/malaria.csv (one row per district and week, only from tables that pass every check)
and data/checks.csv (one row per bulletin, saying what failed if anything did).
"""
import os
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd
import pdfplumber
import pypdfium2

DATA = Path(__file__).parent / "data"

# Row label in the Sindh table -> district name.
LABELS = {name: name for name in (
    "Badin", "Dadu", "Ghotki", "Hyderabad", "Jacobabad", "Jamshoro", "Kamber", "Karachi Central", "Karachi East",
    "Karachi Keamari", "Karachi Korangi", "Karachi Malir", "Karachi South", "Karachi West", "Kashmore", "Khairpur",
    "Larkana", "Matiari", "Mirpurkhas", "Naushero Feroze", "Sanghar", "Shaheed Benazirabad", "Shikarpur", "Sujawal",
    "Sukkur", "Tando Allahyar", "Tando Muhammad Khan", "Tharparkar", "Thatta", "Umerkot",
)}
LABELS |= {"Karachi Kemari": "Karachi Keamari", "Naushahro Feroze": "Naushero Feroze"}
LABELS |= {"Sindh Labs": None, "Sindh Private TCH": None}  # not districts, but part of the printed total in some 2025 issues
LABEL = re.compile("|".join(name.replace(" ", r"\s+") for name in LABELS))
TITLE = re.compile(r"District\s*-?wise.{0,100}?Week\s*(\d+)\s*,?\s*Sindh", re.S | re.I)


def middle(word):
    return (word["top"] + word["bottom"]) / 2


def number(word):
    return int(word["text"].replace(",", ""))


def is_number(word):
    return re.fullmatch(r"\d[\d,]*", word["text"]) is not None


def overlaps(a, b):
    return a["x0"] < b["x1"] and a["x1"] > b["x0"]


def read_labels(text):
    text = text.replace("(cid:415)", "ti").replace("(cid:425)", "tt")  # joined letters that some issues store as symbols
    return [LABELS[" ".join(m.split())] for m in LABEL.findall(text)]


def sindh_table(words):
    """[(district, cases)] and the printed total, which is None when the page does not show a readable one."""
    # "District" is also in the title, so the header is the one on the same line as "Malaria" (sometimes split "Mala/ria").
    headers = [(d, m) for d in words if re.fullmatch("(?i)districts?", d["text"])
               for m in words if m["text"].startswith("Mala") and abs(middle(m) - middle(d)) < 15 and m["x0"] > d["x1"]]
    if not headers:
        raise ValueError("no header row")
    head, malaria = headers[-1]
    numbers = [w for w in words if is_number(w) and w["top"] > head["bottom"]]
    foot = next((w for w in words if re.fullmatch("(?i)total", w["text"]) and w["top"] > head["bottom"]), None)
    end, total, first_column = float("inf"), None, malaria["x0"]
    if foot and numbers:
        line = middle(min(numbers, key=lambda w: abs(middle(w) - middle(foot))))  # can sit slightly off its "Total" label
        totals = [w for w in numbers if abs(middle(w) - line) < 3]
        total = next((w for w in totals if overlaps(w, malaria)), None)
        end, first_column = min(line, middle(foot)) - 6, min(w["x0"] for w in totals)
    column = total or malaria  # the total is the widest number in the column, so it overlaps every count above it
    counts = sorted((w for w in numbers if middle(w) < end and overlaps(w, column)), key=middle)
    labels = [w for w in words if head["bottom"] < middle(w) < end and w["x0"] < first_column - 20 and not is_number(w)]
    names = read_labels(" ".join(w["text"] for w in sorted(labels, key=lambda w: (round(middle(w)), w["x0"]))))
    if len(names) != len(counts):
        raise ValueError(f"{len(names)} row labels but {len(counts)} counts")
    return list(zip(names, map(number, counts))), total and number(total)


def sindh_in_table1(words):
    """Sindh's malaria count in the national summary table, or None if it cannot be read."""
    column = next((s for s in words if s["text"] == "Sindh" for p in words
                   if p["text"].startswith("Punjab") and abs(middle(p) - middle(s)) < 5), None)
    row = next((w for w in words if w["text"] == "Malaria" and column and w["top"] > column["bottom"]), None)
    if not row:
        return None
    wide = {"x0": column["x0"] - 12, "x1": column["x1"] + 12}
    cells = [w for w in words if is_number(w) and overlaps(w, wide) and abs(middle(w) - middle(row)) < 8]
    return number(min(cells, key=lambda w: abs(middle(w) - middle(row)))) if cells else None


def problems(rows, total, table1):
    """Why this table cannot be trusted. Empty when the districts add up to both totals the bulletin prints."""
    districts, added, found = [d for d, _ in rows if d], sum(n for _, n in rows), []
    if sorted(districts) != sorted({d for d in LABELS.values() if d}):
        found.append(f"{len(set(districts))} of 30 districts listed")
    if total is not None and added != total:
        found.append(f"districts add up to {added}, table prints {total}")
    if table1 != (added if total is None else total):
        found.append(f"national summary says {table1}, district table says {added if total is None else total}")
    return found


def find_pages(path):
    """Page indexes of Table 1 and the Sindh table, and the week in the Sindh title. A plain text scan keeps this fast."""
    table1 = sindh = week = None
    pdf = pypdfium2.PdfDocument(path)
    for i in range(min(len(pdf), 16)):
        text = pdf[i].get_textpage().get_text_range()
        if table1 is None and re.search(r"Table\s*1\b", text) and "Punjab" in text:
            table1 = i
        title = TITLE.search(text)
        if title:
            sindh, week = i, int(title[1])
            break
    pdf.close()
    return table1, sindh, week


def read(path):
    year, week = map(int, path.stem.split("_"))
    first, second, titled = find_pages(path)
    rows, total, table1, found = [], None, None, []
    if first is None or second is None:
        found.append("table not found")
    else:
        with pdfplumber.open(path) as pdf:
            summary, words = (pdf.pages[i].extract_words(x_tolerance=1.5, y_tolerance=2) for i in (first, second))
        table1 = sindh_in_table1(summary)
        try:
            rows, total = sindh_table(words)
            found = problems(rows, total, table1)
        except ValueError as e:
            found.append(str(e))
        if titled != week:
            found.append(f"title says week {titled}")
    check = dict(year=year, week=week, added=sum(n for _, n in rows), printed=total, national_summary=table1, problem="; ".join(found))
    monday = date.fromisocalendar(year, week, 1)
    return check, [] if found else [dict(year=year, week=week, week_start=monday, district=d, cases=n) for d, n in rows if d]


if __name__ == "__main__":
    with ProcessPoolExecutor(max(1, os.cpu_count() // 2)) as pool:
        results = list(pool.map(read, sorted((DATA / "raw").glob("*.pdf"))))
    checks = pd.DataFrame([check for check, _ in results]).astype({"printed": "Int64", "national_summary": "Int64"})
    checks.to_csv(DATA / "checks.csv", index=False)
    pd.DataFrame([row for _, rows in results for row in rows]).to_csv(DATA / "malaria.csv", index=False)
    failed = checks[checks.problem != ""]
    print(f"{len(checks) - len(failed)} of {len(checks)} bulletins pass every check")
    print(failed[["year", "week", "problem"]].to_string(index=False))
