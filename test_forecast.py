import pandas as pd
import pytest

from forecast import METHODS, WEEK, compare, forecast, load, make_table


def test_changing_the_future_changes_no_forecast():
    cases, rain = load()
    week = pd.Timestamp("2025-08-04")
    future, wet = cases.copy(), rain.copy()
    future.loc[future.index > week] = 1.0
    wet[wet.index > week + pd.Timedelta(days=6)] = 500.0
    before, after = (forecast(c, r, 4, pd.DatetimeIndex([week])) for c, r in ((cases, rain), (future, wet)))
    assert len(before) == 30 and (after.actual == 1).all()
    methods = ["Same as last week", "Same week last year", *METHODS]
    pd.testing.assert_frame_equal(before[methods], after[methods])


def test_each_row_is_scored_against_the_right_week():
    cases, rain = load()
    week = pd.Timestamp("2025-05-05")
    rows = make_table(cases, rain, 4).loc[week]
    assert rows.actual.equals(cases.loc[week + 4 * WEEK].rename("actual"))
    assert (rows.eid_then == 1).all() and (rows.eid_now == 0).all()  # Eid al-Adha was on 7 June 2025


def test_half_the_miss_is_minus_50_percent():
    weeks = pd.date_range("2025-01-06", periods=10, freq="W-MON")
    rows = pd.DataFrame({"target_week": weeks, "actual": 100.0, "good": 110.0, "bad": 80.0})
    assert compare(rows, "good", "bad") == pytest.approx((-50, -50, -50))
