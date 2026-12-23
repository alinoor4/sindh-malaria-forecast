"""Download the weekly disease bulletins into data/raw/ and Sindh's rainfall into data/rain.csv."""
import io
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, unquote, urljoin
from urllib.request import Request, urlopen

import pandas as pd

LISTING = "https://www.nih.org.pk/phb/weekly-bulletin"
# Satellite rainfall (CHIRPS) summarised by the World Food Programme, CC BY. PK7 is Sindh.
RAIN = "https://data.humdata.org/dataset/58f09dc4-7743-40be-9b1e-bc01bd0c0973/resource/13f4b191-2a47-4a50-a225-4f4adb22cbd4/download/pak-rainfall-subnat-full.csv"
RAW = Path(__file__).parent / "data" / "raw"


def fetch(url):
    return urlopen(Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=90).read()


def bulletins(html):
    """{(year, week): url} from week 22 of 2023, where the unbroken run of weekly issues starts."""
    found = {}
    for href in re.findall(r"href=['\"]([^'\"]+\.pdf)", html):
        name = unquote(href.rsplit("/", 1)[-1])  # "Weekly_Report-36-2024.pdf", "IDSR Week 13 Bulletin (2025).pdf", ...
        week = re.search(r"(?:Report|Week)[-_ ]*(\d{1,2})(?!\d)", name, re.I)
        year = re.search(r"20\d\d", name) or re.search(r"20\d\d", href)  # a few names have no year; the upload folder does
        if week and year and (int(year[0]), int(week[1])) >= (2023, 22):
            found[int(year[0]), int(week[1])] = urljoin(LISTING, quote(href, safe=":/%"))
    return found


def save(item):
    (year, week), url = item
    path = RAW / f"{year}_{week:02d}.pdf"
    if path.exists():
        return None
    try:
        body = fetch(url)
        if not body.startswith(b"%PDF"):
            return f"{path.name}: not a PDF ({url})"
        part = path.with_suffix(".part")  # a stopped download never looks finished
        part.write_bytes(body)
        part.replace(path)
    except OSError as e:
        return f"{path.name}: {e} ({url})"


def save_rain():
    """Sindh's rain in mm for each 10-day period, dated by the period's last day (when it could first be known)."""
    rain = pd.read_csv(io.BytesIO(fetch(RAIN)), usecols=["date", "PCODE", "rfh"], low_memory=False)
    rain = rain[(rain.PCODE == "PK7") & (rain.date >= "2022-10-01")].sort_values("date")
    start = pd.to_datetime(rain.date)
    end = start.shift(-1, fill_value=start.max() + pd.Timedelta(days=10)) - pd.Timedelta(days=1)
    pd.DataFrame({"period_end": end, "rain_mm": rain.rfh.astype(float)}).to_csv(RAW.parent / "rain.csv", index=False)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    links = bulletins(fetch(LISTING).decode("utf-8", "replace"))
    with ThreadPoolExecutor(6) as pool:
        failed = [f for f in pool.map(save, sorted(links.items())) if f]
    print(f"{len(links)} bulletins listed, {len(list(RAW.glob('*.pdf')))} on disk")
    save_rain()
    if failed:
        sys.exit("\n".join(failed))
