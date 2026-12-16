"""
Unit tests for the ETL, feature-engineering and anomaly helpers.
They use small made-up data, so they run in seconds without the real dataset.

    python -m pytest -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from anomaly_detection import robust_z  # noqa: E402
from etl_pipeline import (  # noqa: E402
    active_period_mask, dst_change_dates, last_sunday, longest_zero_run, repair_dst,
)
from feature_engineering import add_calendar_features, add_lag_features, build_features  # noqa: E402
from forecasting import metrics  # noqa: E402


# --------------------------------------------------------------------- ETL

def test_last_sunday():
    assert last_sunday(2014, 3) == pd.Timestamp("2014-03-30")
    assert last_sunday(2014, 10) == pd.Timestamp("2014-10-26")
    assert last_sunday(2012, 3) == pd.Timestamp("2012-03-25")


def test_dst_change_dates_two_per_year():
    dates = dst_change_dates([2013, 2014])
    assert len(dates) == 4
    assert {c for _, c in dates} == {"spring_forward", "fall_back"}


def test_active_period_mask():
    values = np.array([[0, 1], [0, 0], [2, 3], [0, 0], [0, 0]], dtype=float)
    mask, first, last = active_period_mask(values)
    assert first.tolist() == [2, 0]
    assert last.tolist() == [2, 2]
    # Consumer 0: only row 2 is active. Consumer 1: rows 0-2 (the zero in row 1 is inside).
    assert mask[:, 0].tolist() == [False, False, True, False, False]
    assert mask[:, 1].tolist() == [True, True, True, False, False]


def test_active_period_never_active():
    values = np.zeros((4, 1))
    mask, first, last = active_period_mask(values)
    assert first[0] == -1 and last[0] == -1
    assert not mask.any()


def test_longest_zero_run():
    assert longest_zero_run(np.array([1, 0, 0, 1, 0, 0, 0, 1])) == 3
    assert longest_zero_run(np.array([1, 2, 3])) == 0
    assert longest_zero_run(np.zeros(5)) == 5


def _dst_frame(day, window_values):
    ts = pd.date_range(f"{day} 00:15", f"{day} 03:00", freq="15min")
    df = pd.DataFrame({"timestamp": ts, "MT_001": 10.0, "MT_002": 0.0})
    window = ts.isin(pd.date_range(f"{day} 01:00", f"{day} 01:45", freq="15min"))
    df.loc[window, "MT_001"] = window_values
    return df, window


def test_repair_dst_spring_forward_interpolates_zeros():
    df, window = _dst_frame("2014-03-30", 0.0)
    fixed, rows, log = repair_dst(df, ["MT_001", "MT_002"])
    assert (fixed.loc[window, "MT_001"] == 10.0).all()     # line between 10 and 10
    assert (fixed["MT_002"] == 0).all()                     # inactive meter untouched
    assert rows[window].all() and not rows[~window].any()
    assert log.loc[log["change"] == "spring_forward", "cells_repaired"].iloc[0] == 4


def test_repair_dst_fall_back_halves_doubled_hour():
    df, window = _dst_frame("2014-10-26", 20.0)
    fixed, _, log = repair_dst(df, ["MT_001", "MT_002"])
    assert np.allclose(fixed.loc[window, "MT_001"], 10.0)
    assert log.loc[log["change"] == "fall_back", "consumers_repaired"].iloc[0] == 1


def test_repair_dst_leaves_normal_hour_alone():
    df, window = _dst_frame("2014-10-26", 11.0)             # only 10% higher -> not doubled
    fixed, _, _ = repair_dst(df, ["MT_001"])
    assert np.allclose(fixed.loc[window, "MT_001"], 11.0)


# ----------------------------------------------------------- features

def _hourly(n_hours=24 * 60):
    t = pd.date_range("2014-01-01", periods=n_hours, freq="h")
    return pd.DataFrame({"hour_start": t, "load_kwh": np.arange(n_hours, dtype=float),
                         "active_consumers": 300})


def test_lag_features_use_only_past():
    df = add_lag_features(_hourly())
    row = df.iloc[1000]
    assert row["lag_24h"] == 1000 - 24
    assert row["lag_168h"] == 1000 - 168
    # rolling mean of hours t-47 .. t-24
    assert row["rolling_mean_24h"] == pytest.approx(np.mean(np.arange(1000 - 47, 1000 - 23)))
    assert row["same_hour_mean_4w"] == pytest.approx(np.mean([1000 - 168 * k for k in range(1, 5)]))


def test_calendar_features():
    df = add_calendar_features(_hourly(48))
    assert df.loc[0, "is_holiday"] == 1                       # 1 January
    assert df.loc[24, "is_holiday"] == 0
    assert df.loc[0, "day_of_week"] == 2                      # 2014-01-01 was a Wednesday
    assert df["hour_sin"].between(-1, 1).all()


def test_build_features_rejects_gaps():
    df = _hourly(100).drop(index=50)
    with pytest.raises(ValueError):
        build_features(df)


# -------------------------------------------------- metrics and anomalies

def test_metrics_perfect_forecast():
    m = metrics([1, 2, 3], [1, 2, 3])
    assert m["MAE"] == 0 and m["RMSE"] == 0 and m["MAPE_%"] == 0 and m["R2"] == 1


def test_robust_z():
    z = robust_z(np.array([10.0, 20.0]), np.array([10.0, 10.0]), np.array([1.0, 0.0]))
    assert z[0] == 0
    assert np.isnan(z[1])                                     # MAD of 0 -> undefined
