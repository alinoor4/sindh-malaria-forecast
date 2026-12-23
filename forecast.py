"""Forecast malaria in each district 1 to 4 weeks ahead, and compare the forecasts with two simple rules.

A forecast uses only counts and rain up to its latest week of data. "Weeks ahead" counts from that week, not from the
later day when its bulletin came out. The models were chosen on 2025, so 2026 is the fair test. Fixed before 2026 was scored:
the main result is Boosting against Same as last week, averaged over 1 to 4 weeks ahead.
Writes data/forecasts.csv, data/scores.csv and forecast.png.
"""
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # the forecasts already run side by side, so extra threads only slow them down
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "data"
WEEK = pd.Timedelta(weeks=1)
# Reported cases drop in Eid weeks, probably because clinics close. The dates are predictable to within a day, so a forecast may use them.
EID = pd.to_datetime(["2023-06-29", "2024-04-10", "2024-06-17", "2025-03-31", "2025-06-07", "2026-03-21", "2026-05-27"])

HISTORY = ["last", "change_1", "change_2", "change_4", "year_ago", "year_ago_change", "season_sin", "season_cos"]
HOLIDAYS = ["eid_now", "eid_then"]
RAINFALL = ["rain_month_1", "rain_month_2", "rain_month_3"]
METHODS = {
    "Linear model": ("linear", HISTORY + HOLIDAYS),
    "Boosting, no Eid dates": ("boosting", HISTORY),
    "Boosting": ("boosting", HISTORY + HOLIDAYS),
    "Boosting + rain": ("boosting", HISTORY + HOLIDAYS + RAINFALL),
}


def load():
    """Cases by week and district, with an empty row where a bulletin was rejected, and rain by 10-day period."""
    cases = pd.read_csv(DATA / "malaria.csv", parse_dates=["week_start"]).pivot(index="week_start", columns="district", values="cases")
    cases = cases.reindex(pd.date_range(cases.index.min(), cases.index.max(), freq="W-MON"))
    return cases, pd.read_csv(DATA / "rain.csv", parse_dates=["period_end"]).set_index("period_end").rain_mm


def has_eid(weeks):
    return np.array([((EID >= w) & (EID < w + WEEK)).any() for w in weeks], dtype=float)


def make_table(cases, rain, ahead):
    """One row per district and latest week of data. Counts are logged, and history is measured relative to the last known count."""
    weeks = cases.index
    then = weeks + ahead * WEEK
    known = np.log1p(cases).ffill(limit=3)
    shifted = lambda frame, by: frame.reindex(weeks + by * WEEK).set_axis(weeks)
    season = 2 * np.pi * then.isocalendar().week.to_numpy() / 52
    month = np.log1p(rain.rolling(3).sum())
    rain_seen = lambda months_back: month.shift(3 * months_back).reindex(weeks + 6 * pd.Timedelta(days=1), method="ffill").to_numpy()
    by_week = {
        "season_sin": np.sin(season), "season_cos": np.cos(season), "eid_now": has_eid(weeks), "eid_then": has_eid(then),
        "rain_month_1": rain_seen(0), "rain_month_2": rain_seen(1), "rain_month_3": rain_seen(2),
    }
    columns = {
        "last": known,
        "change_1": known - shifted(known, -1), "change_2": known - shifted(known, -2), "change_4": known - shifted(known, -4),
        "year_ago": shifted(known, ahead - 52) - known,
        "year_ago_change": shifted(known, ahead - 52) - shifted(known, -52),
        "actual": shifted(cases, ahead),
        **{name: pd.DataFrame(np.tile(v[:, None], cases.shape[1]), weeks, cases.columns) for name, v in by_week.items()},
    }
    table = pd.DataFrame({name: frame.stack(future_stack=True) for name, frame in columns.items()}).rename_axis(["week", "district"])
    table["target_week"] = table.index.get_level_values("week") + ahead * WEEK
    return table


def make_model(kind):
    if kind == "linear":
        return make_pipeline(StandardScaler(), RidgeCV(np.logspace(-1, 4, 11)))
    return HistGradientBoostingRegressor(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=40, random_state=0)


def forecast(cases, rain, ahead, weeks):
    """Forecasts with each of `weeks` as the latest week of data. Models are refitted every 4 weeks, on nothing later than that."""
    table = make_table(cases, rain, ahead)
    week = table.index.get_level_values("week")
    out = []
    for i in range(0, len(weeks), 4):
        now = table[week.isin(weeks[i:i + 4]) & table["last"].notna()]
        past = table[(table.target_week <= weeks[i]) & table["last"].notna() & table.actual.notna()]
        growth = np.log1p(past.actual) - past["last"]
        block = now[["target_week", "actual"]].assign(ahead=ahead)
        block["Same as last week"] = np.expm1(now["last"])
        block["Same week last year"] = np.expm1(now["last"] + now.year_ago)
        for name, (kind, columns) in METHODS.items():
            # "No information" for a difference is 0, which the linear model needs. Boosting handles gaps itself.
            fit, new = (past[columns].fillna(0), now[columns].fillna(0)) if kind == "linear" else (past[columns], now[columns])
            block[name] = np.expm1(now["last"] + make_model(kind).fit(fit, growth).predict(new)).clip(lower=0)
        out.append(block)
    return pd.concat(out)


def run(cases, rain, years):
    """Every forecast whose target week falls in `years` and was reported."""
    jobs = []
    with ProcessPoolExecutor(max(1, os.cpu_count() // 2)) as pool:
        for year in years:
            targets = cases.index[cases.index.isocalendar().year == year]
            jobs += [pool.submit(forecast, cases, rain, ahead, targets - ahead * WEEK) for ahead in (1, 2, 3, 4)]
        results = pd.concat([job.result() for job in jobs]).dropna(subset=["actual", "Same week last year"])
    return results.assign(year=results.target_week.dt.isocalendar().year)


def compare(results, method, against, block=8, draws=4000):
    """Change in average miss (%) with a 95% interval. Resamples runs of 8 weeks, because nearby weeks share their errors."""
    miss = results[[method, against]].sub(results.actual, axis=0).abs().groupby(results.target_week).sum().to_numpy()
    starts = np.random.default_rng(0).integers(0, len(miss), (draws, -(-len(miss) // block)))
    picks = (starts[:, :, None] + np.arange(block)) % len(miss)
    sums = miss[picks.reshape(draws, -1)].sum(axis=1)
    change = lambda total: 100 * (total[..., 0] / total[..., 1] - 1)
    return change(miss.sum(axis=0)), *np.percentile(change(sums), [2.5, 97.5])


def report(year, results):
    """Print the average miss of every method, and return it by weeks ahead."""
    misses = results[["Same as last week", "Same week last year", *METHODS]].sub(results.actual, axis=0).abs()
    table = misses.groupby(results.ahead).mean().T
    table["average"] = table.mean(axis=1)
    print(f"\n{year}: {len(results):,} forecasts of {results.actual.mean():,.0f} cases on average. Average miss, in cases, by weeks ahead:")
    print(table.round(0).astype(int).to_string())
    for method, against in (("Boosting", "Same as last week"), ("Boosting", "Linear model"), ("Boosting", "Boosting, no Eid dates"), ("Boosting + rain", "Boosting")):
        print("{} vs {}: {:+.1f}% (95% interval {:+.1f} to {:+.1f})".format(method, against, *compare(results, method, against)))
    ordinary = results[has_eid(results.target_week) + has_eid(results.target_week - results.ahead * WEEK) == 0]
    print("Leaving out Eid weeks, Boosting vs Same as last week: {:+.1f}% (95% interval {:+.1f} to {:+.1f})".format(*compare(ordinary, "Boosting", "Same as last week")))
    district = misses.groupby("district").sum()
    print(f"Boosting beats Same as last week in {(district['Boosting'] < district['Same as last week']).sum()} of {len(district)} districts")
    return table


def draw(cases, results, path):
    """Sindh's weekly total, with the forecasts from 4 weeks earlier. Rejected bulletins leave gaps in the line."""
    total = cases.sum(axis=1, min_count=1) / 1000
    early = results[results.ahead == 4].groupby("target_week")["Boosting"].sum() / 1000
    eid = total[has_eid(total.index) == 1]
    fig, ax = plt.subplots(figsize=(10, 4.2), layout="constrained")
    ax.plot(total, color="#333333", label="Reported")
    ax.plot(early, color="#d1495b", label="Forecast from data up to 4 weeks earlier")
    ax.plot(eid, "o", color="#333333", markerfacecolor="white", label="Week with Eid")
    ax.set(title="Suspected malaria cases in Sindh each week", ylabel="Thousand cases", ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    cases, rain = load()
    results = run(cases, rain, (2025, 2026))
    results.to_csv(DATA / "forecasts.csv", float_format="%.1f")
    scores = {year: report(year, rows) for year, rows in results.groupby("year")}
    pd.concat(scores, names=["year", "method"]).round(1).to_csv(DATA / "scores.csv")
    draw(cases, results[results.year == 2026], DATA.parent / "forecast.png")
