"""
SmartGrid AI - ETL pipeline

Extract   : read the cleaned dataset made by data_cleaning.py
Transform : 1. repair daylight-saving (clock-change) hours
            2. find each consumer's active period (first to last non-zero reading)
            3. convert kW readings to kWh
            4. build system-level (15-min, hourly, daily) and consumer-level
               (daily, hourly profile, summary) tables
Load      : write everything into the SQLite database database/smartgrid.db

Run from the project root:
    python src/etl_pipeline.py
"""

import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

TS_FORMAT = "%Y-%m-%d %H:%M:%S"


# ---------------------------------------------------------------------------
# Helper functions (kept small so they can be unit-tested)
# ---------------------------------------------------------------------------

def last_sunday(year, month):
    """Return the date of the last Sunday of a month."""
    last_day = pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)
    return last_day - pd.Timedelta(days=(last_day.dayofweek - 6) % 7)


def dst_change_dates(years):
    """
    Portugal changes clocks on the last Sunday of March and October.

    In this dataset the four readings stamped 01:00, 01:15, 01:30 and 01:45 on
    those days are affected:
      - March   (spring_forward): the readings are 0 because that hour did not exist
      - October (fall_back)     : the readings hold two hours of load, so they are doubled
    """
    dates = []
    for year in years:
        dates.append((last_sunday(year, 3), "spring_forward"))
        dates.append((last_sunday(year, 10), "fall_back"))
    return dates


def repair_dst(df, consumer_cols):
    """
    Repair the clock-change hours, one consumer at a time.

    spring_forward: a zero reading whose neighbours are non-zero is replaced
                    by a straight line between the reading before (00:45)
                    and the reading after (02:00).
    fall_back     : if a consumer's readings in that hour are more than 1.5x
                    its neighbours, they are halved.

    Returns the repaired frame, a boolean Series marking the repaired rows,
    and a log DataFrame.
    """
    df = df.copy()
    repaired_rows = pd.Series(False, index=df.index)
    log = []

    ts = df["timestamp"]
    years = sorted(ts.dt.year.unique())

    for day, change in dst_change_dates(years):
        window_ts = [day + pd.Timedelta(hours=1, minutes=15 * k) for k in range(4)]
        before_ts = day + pd.Timedelta(minutes=45)
        after_ts = day + pd.Timedelta(hours=2)

        window_idx = df.index[ts.isin(window_ts)]
        before_idx = df.index[ts == before_ts]
        after_idx = df.index[ts == after_ts]
        if len(window_idx) != 4 or len(before_idx) != 1 or len(after_idx) != 1:
            continue  # date not in the data

        window = df.loc[window_idx, consumer_cols].to_numpy(dtype=float)
        before = df.loc[before_idx, consumer_cols].to_numpy(dtype=float)[0]
        after = df.loc[after_idx, consumer_cols].to_numpy(dtype=float)[0]
        neighbour_mean = (before + after) / 2

        if change == "spring_forward":
            steps = np.arange(1, 5).reshape(-1, 1) / 5.0
            interpolated = before + (after - before) * steps
            fix = (window == 0) & (neighbour_mean > 0)
            new_window = np.where(fix, interpolated, window)
            method = "linear interpolation of zero readings"
        else:
            ratio = np.divide(
                window.mean(axis=0), neighbour_mean,
                out=np.zeros_like(neighbour_mean), where=neighbour_mean > 0,
            )
            doubled = ratio > 1.5
            fix = np.broadcast_to(doubled, window.shape)
            new_window = np.where(fix, window / 2.0, window)
            method = "halved doubled readings"

        df.loc[window_idx, consumer_cols] = new_window.astype(df[consumer_cols[0]].dtype)
        cells = int(fix.sum())
        if cells:
            repaired_rows.loc[window_idx] = True
        log.append({
            "date": day.strftime("%Y-%m-%d"),
            "change": change,
            "cells_repaired": cells,
            "consumers_repaired": int(fix.any(axis=0).sum()),
            "method": method,
        })

    return df, repaired_rows, pd.DataFrame(log)


def active_period_mask(values):
    """
    For a 2-D array (time x consumer) return:
      mask  : True between each consumer's first and last non-zero reading
      first : index of first non-zero reading per consumer (-1 if none)
      last  : index of last non-zero reading per consumer (-1 if none)
    """
    nonzero = values != 0
    has_any = nonzero.any(axis=0)
    n = values.shape[0]
    first = np.where(has_any, nonzero.argmax(axis=0), -1)
    last = np.where(has_any, n - 1 - nonzero[::-1].argmax(axis=0), -1)
    idx = np.arange(n).reshape(-1, 1)
    mask = (idx >= first) & (idx <= last) & has_any
    return mask, first, last


def longest_zero_run(column):
    """Length of the longest run of consecutive zeros in a 1-D array."""
    is_zero = np.concatenate(([0], (column == 0).astype(np.int8), [0]))
    edges = np.flatnonzero(np.diff(is_zero))
    if len(edges) == 0:
        return 0
    return int((edges[1::2] - edges[0::2]).max())


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def extract():
    source = config.CLEANED_DATA_FILE
    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found. Run python src/data_cleaning.py first "
            "(or python main.py to run the whole pipeline)."
        )
    print(f"Reading {source.name} ...")
    header = pd.read_csv(source, nrows=0).columns
    consumer_cols = [c for c in header if c.startswith("MT_")]
    dtypes = {c: "float32" for c in consumer_cols}
    df = pd.read_csv(source, dtype=dtypes, parse_dates=["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    print(f"  {len(df):,} rows x {len(consumer_cols)} consumers")
    return df, consumer_cols


def transform(df, consumer_cols):
    tables = {}
    iqr_flag = df["outlier_flag"].astype(bool) if "outlier_flag" in df else pd.Series(False, index=df.index)

    # 1. Daylight-saving repair -------------------------------------------
    print("Repairing daylight-saving hours ...")
    df, dst_rows, dst_log = repair_dst(df, consumer_cols)
    tables["dst_adjustments"] = dst_log
    print(f"  {int(dst_log['cells_repaired'].sum()):,} readings repaired on {len(dst_log)} clock-change days")

    ts = df["timestamp"]
    values_kw = df[consumer_cols].to_numpy(dtype=np.float32)

    # 2. Active periods -----------------------------------------------------
    print("Finding active period of each consumer ...")
    active, first, last = active_period_mask(values_kw)

    # 3. kW -> kWh -----------------------------------------------------------
    values_kwh = values_kw * config.KW_TO_KWH_15MIN

    interval_start = ts - pd.Timedelta(minutes=config.INTERVAL_MINUTES)
    hour_start = interval_start.dt.floor("h")
    date = interval_start.dt.normalize()

    # 4a. System 15-min -------------------------------------------------------
    print("Building system-level tables ...")
    sys15 = pd.DataFrame({
        "timestamp": ts.dt.strftime(TS_FORMAT),
        "interval_start": interval_start.dt.strftime(TS_FORMAT),
        "load_kw": values_kw.sum(axis=1, dtype=np.float64),
        "load_kwh": values_kwh.sum(axis=1, dtype=np.float64),
        "active_consumers": active.sum(axis=1),
        "is_dst_adjusted": dst_rows.astype(int).to_numpy(),
        "is_iqr_outlier": iqr_flag.astype(int).to_numpy(),
    })
    tables["system_load_15min"] = sys15

    # 4b. System hourly -------------------------------------------------------
    hourly = (
        pd.DataFrame({
            "hour_start": hour_start,
            "load_kwh": sys15["load_kwh"].to_numpy(),
            "active_consumers": sys15["active_consumers"].to_numpy(),
            "is_dst_adjusted": sys15["is_dst_adjusted"].to_numpy(),
        })
        .groupby("hour_start", as_index=False)
        .agg(load_kwh=("load_kwh", "sum"),
             active_consumers=("active_consumers", "max"),
             is_dst_adjusted=("is_dst_adjusted", "max"))
    )
    # 4c. System daily
    daily = (
        hourly.assign(date=hourly["hour_start"].dt.normalize())
        .groupby("date", as_index=False)
        .agg(load_kwh=("load_kwh", "sum"),
             peak_hour_kwh=("load_kwh", "max"),
             active_consumers=("active_consumers", "max"))
    )
    hourly["hour_start"] = hourly["hour_start"].dt.strftime(TS_FORMAT)
    daily["date"] = daily["date"].dt.strftime("%Y-%m-%d")
    tables["system_load_hourly"] = hourly
    tables["system_load_daily"] = daily

    # 4d. Consumer daily -------------------------------------------------------
    print("Building consumer-level tables ...")
    kwh_df = pd.DataFrame(values_kwh, columns=consumer_cols)
    day_kwh = kwh_df.groupby(date.to_numpy()).sum()
    day_zero = pd.DataFrame(values_kw == 0, columns=consumer_cols).groupby(date.to_numpy()).sum()
    day_active = pd.DataFrame(active, columns=consumer_cols).groupby(date.to_numpy()).any()

    consumer_daily = pd.DataFrame({
        "consumer_id": np.repeat(consumer_cols, len(day_kwh)),
        "date": np.tile(day_kwh.index.strftime("%Y-%m-%d"), len(consumer_cols)),
        "kwh": day_kwh.to_numpy().T.ravel(),
        "zero_intervals": day_zero.to_numpy().T.ravel().astype(int),
        "is_active": day_active.to_numpy().T.ravel().astype(int),
    })
    tables["consumer_daily"] = consumer_daily

    # 4e. Consumer hourly profile (active period only) -----------------------
    hour_kwh = kwh_df.groupby(hour_start.to_numpy()).sum()
    hour_active = pd.DataFrame(active, columns=consumer_cols).groupby(hour_start.to_numpy()).all()
    hour_kwh = hour_kwh.where(hour_active)            # ignore hours outside active period
    idx = pd.DatetimeIndex(hour_kwh.index)
    day_type = np.where(idx.dayofweek >= 5, "weekend", "weekday")
    profile = hour_kwh.groupby([day_type, idx.hour]).mean()
    profile.index.names = ["day_type", "hour"]
    profile = (
        profile.stack(future_stack=True).rename("avg_kwh").reset_index()
        .rename(columns={"level_2": "consumer_id"})
        .dropna(subset=["avg_kwh"])
    )
    tables["consumer_hourly_profile"] = profile[["consumer_id", "day_type", "hour", "avg_kwh"]]

    # 4f. Consumer summary ----------------------------------------------------
    last_ts = ts.iloc[-1]
    rows = []
    for j, cid in enumerate(consumer_cols):
        col = values_kw[:, j]
        if first[j] < 0:
            rows.append({"consumer_id": cid, "status": "never_active",
                         "zero_pct_overall": 100.0, "active_days": 0,
                         "total_kwh": 0.0, "peak_kw": 0.0,
                         "longest_zero_run_hours": len(col) / 4})
            continue
        active_vals = col[first[j]:last[j] + 1]
        active_days = int(consumer_daily.loc[consumer_daily["consumer_id"] == cid, "is_active"].sum())
        total_kwh = float(values_kwh[:, j].sum(dtype=np.float64))
        rows.append({
            "consumer_id": cid,
            "first_active_ts": ts.iloc[first[j]].strftime(TS_FORMAT),
            "last_active_ts": ts.iloc[last[j]].strftime(TS_FORMAT),
            "active_days": active_days,
            "total_kwh": total_kwh,
            "avg_daily_kwh": total_kwh / active_days if active_days else 0.0,
            "peak_kw": float(col.max()),
            "zero_pct_overall": float((col == 0).mean() * 100),
            "zero_pct_active": float((active_vals == 0).mean() * 100),
            "longest_zero_run_hours": longest_zero_run(col) / config.INTERVALS_PER_HOUR,
            # "stopped early" = last reading more than 7 days before the end of the data
            "status": "active_to_end" if (last_ts - ts.iloc[last[j]]).days <= 7 else "stopped_early",
        })
    tables["consumers"] = pd.DataFrame(rows)

    # Extra fact for the report: how many IQR outliers were clock-change hours?
    tables["_iqr_outliers_in_dst"] = int((iqr_flag & dst_rows).sum())
    return tables


def load(tables):
    print(f"Writing SQLite database {config.DATABASE_FILE.relative_to(config.PROJECT_ROOT)} ...")
    config.DATABASE_FILE.unlink(missing_ok=True)
    with sqlite3.connect(config.DATABASE_FILE) as conn:
        conn.executescript(config.SCHEMA_FILE.read_text())
        order = ["consumers", "system_load_15min", "system_load_hourly", "system_load_daily",
                 "consumer_daily", "consumer_hourly_profile", "dst_adjustments"]
        for name in order:
            tables[name].to_sql(name, conn, if_exists="append", index=False, chunksize=50_000)
            print(f"  {name:<26} {len(tables[name]):>10,} rows")
        conn.execute("ANALYZE")
    with sqlite3.connect(config.DATABASE_FILE) as conn:
        conn.execute("VACUUM")


def write_report(tables, seconds):
    consumers = tables["consumers"]
    hourly = tables["system_load_hourly"]
    report = pd.DataFrame({
        "Metric": [
            "System 15-min rows loaded",
            "System hourly rows loaded",
            "System daily rows loaded",
            "Consumer daily rows loaded",
            "Consumers",
            "Consumers never active",
            "Consumers that stopped before the end",
            "Consumers starting after 2011-01-01",
            "Clock-change readings repaired",
            "IQR outliers that were clock-change hours",
            "Total energy 2011-2014 (GWh)",
            "Average hourly system load (kWh)",
            "Run time (seconds)",
        ],
        "Value": [
            len(tables["system_load_15min"]),
            len(hourly),
            len(tables["system_load_daily"]),
            len(tables["consumer_daily"]),
            len(consumers),
            int((consumers["status"] == "never_active").sum()),
            int((consumers["status"] == "stopped_early").sum()),
            int((consumers["first_active_ts"].fillna("") > "2011-01-01 00:15:00").sum()),
            int(tables["dst_adjustments"]["cells_repaired"].sum()),
            tables["_iqr_outliers_in_dst"],
            round(hourly["load_kwh"].sum() / 1e6, 2),
            round(hourly["load_kwh"].mean(), 2),
            round(seconds, 1),
        ],
    })
    report["Value"] = pd.Series(
        [int(v) if float(v).is_integer() else v for v in report["Value"]], dtype=object
    )
    out = config.REPORTS_DIR / "etl_report.csv"
    report.to_csv(out, index=False)
    print("\n" + report.to_string(index=False))
    print(f"\nSaved {out.relative_to(config.PROJECT_ROOT)}")


def run():
    print("\n==========================================")
    print("       SMARTGRID AI - ETL PIPELINE")
    print("==========================================")
    config.ensure_dirs()
    start = time.time()
    df, consumer_cols = extract()
    tables = transform(df, consumer_cols)
    load(tables)
    write_report(tables, time.time() - start)
    print("\nETL pipeline completed successfully!")


if __name__ == "__main__":
    run()
