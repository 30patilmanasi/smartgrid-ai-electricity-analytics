"""
SmartGrid AI - Feature engineering

Builds model features from the hourly system load table.

Forecast setting: DAY-AHEAD. To forecast hour h we only use information that
is known at least 24 hours earlier. So every lag and rolling feature is
shifted by 24 hours or more. (Using lag_1 would give an unrealistically
good score, because tomorrow's 3 pm load is not known when forecasting today.)

Run from the project root to save the feature table:
    python src/feature_engineering.py
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

TARGET = "load_kwh"

CALENDAR_FEATURES = [
    "hour", "day_of_week", "month", "day_of_year", "week_of_year",
    "is_weekend", "is_holiday", "hour_sin", "hour_cos", "doy_sin", "doy_cos",
]
LAG_FEATURES = [
    "lag_24h", "lag_48h", "lag_168h", "lag_336h",
    "rolling_mean_24h", "rolling_std_24h", "rolling_mean_168h",
    "same_hour_mean_4w",
]
OTHER_FEATURES = ["active_consumers_lag_24h"]

FEATURES = CALENDAR_FEATURES + LAG_FEATURES + OTHER_FEATURES


def portugal_holidays(years):
    """
    Portuguese public holidays (the meters are in Portugal).
    One extra year on each side is included so that "day next to a holiday"
    also works at the edges (e.g. 31 Dec 2014 is next to 1 Jan 2015).
    """
    years = list(range(min(years) - 1, max(years) + 2))
    try:
        import holidays
        return set(pd.to_datetime(list(holidays.Portugal(years=years).keys())))
    except ImportError:
        # Fixed-date national holidays if the 'holidays' package is missing
        fixed = ["01-01", "04-25", "05-01", "06-10", "08-15", "10-05",
                 "11-01", "12-01", "12-08", "12-25"]
        return {pd.Timestamp(f"{y}-{md}") for y in years for md in fixed}


def add_calendar_features(df, time_col="hour_start"):
    df = df.copy()
    t = pd.to_datetime(df[time_col])
    df["hour"] = t.dt.hour
    df["day_of_week"] = t.dt.dayofweek
    df["month"] = t.dt.month
    df["day_of_year"] = t.dt.dayofyear
    df["week_of_year"] = t.dt.isocalendar().week.astype(int).to_numpy()
    df["is_weekend"] = (t.dt.dayofweek >= 5).astype(int)
    hol = portugal_holidays(sorted(t.dt.year.unique()))
    df["is_holiday"] = t.dt.normalize().isin(hol).astype(int)
    # Cyclical encoding: 23:00 and 00:00 are close in time, but not as numbers
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["doy_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df["day_of_year"] / 365.25)
    return df


def add_lag_features(df, target=TARGET):
    """
    The frame must be sorted by time with one row per hour and no gaps.
    Every feature only uses values from 24 or more hours before the row.
    """
    df = df.copy()
    y = df[target]
    df["lag_24h"] = y.shift(24)
    df["lag_48h"] = y.shift(48)
    df["lag_168h"] = y.shift(168)        # same hour last week
    df["lag_336h"] = y.shift(336)        # same hour two weeks ago
    past = y.shift(24)
    df["rolling_mean_24h"] = past.rolling(24).mean()
    df["rolling_std_24h"] = past.rolling(24).std()
    df["rolling_mean_168h"] = past.rolling(168).mean()
    # Average of the same hour on the same weekday over the last 4 weeks
    df["same_hour_mean_4w"] = (
        y.shift(168) + y.shift(336) + y.shift(504) + y.shift(672)
    ) / 4
    if "active_consumers" in df:
        df["active_consumers_lag_24h"] = df["active_consumers"].shift(24)
    return df


def build_features(hourly):
    """hourly: DataFrame with hour_start, load_kwh, active_consumers."""
    hourly = hourly.sort_values("hour_start").reset_index(drop=True)
    hourly["hour_start"] = pd.to_datetime(hourly["hour_start"])
    full_range = pd.date_range(hourly["hour_start"].min(), hourly["hour_start"].max(), freq="h")
    if len(full_range) != len(hourly):
        raise ValueError("Hourly series has gaps; run the ETL pipeline first.")
    df = add_calendar_features(hourly)
    df = add_lag_features(df)
    return df


def load_hourly_from_db(db_path=config.DATABASE_FILE):
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql(
            "SELECT hour_start, load_kwh, active_consumers, is_dst_adjusted "
            "FROM system_load_hourly ORDER BY hour_start",
            conn,
        )


def run():
    print("\n==========================================")
    print("     SMARTGRID AI - FEATURE ENGINEERING")
    print("==========================================")
    config.ensure_dirs()
    df = build_features(load_hourly_from_db())
    out = config.PROCESSED_DIR / "hourly_features.csv"
    df.to_csv(out, index=False)
    print(f"Rows: {len(df):,}   Features: {len(FEATURES)}")
    print("Features:", ", ".join(FEATURES))
    print(f"Saved {out.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    run()
