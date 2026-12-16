"""
SmartGrid AI - Anomaly detection

Three levels, all read from the SQLite database:

A. System hourly load (forecast-residual method)
   A walk-forward backtest produces a day-ahead XGBoost forecast for every
   hour from July 2012, each made only with data before that quarter.
   The forecast error (residual) of each hour is compared with the errors of
   the previous 30 days using a robust z-score:
       robust_z = 0.6745 * (residual - median) / MAD
   MAD = median absolute deviation, which the anomalies themselves cannot
   inflate. |z| > 3.5 = warning, |z| > 5 = critical.
   (A simpler "same hour over the last 8 weeks" baseline was tried first but
   flagged ~13% of hours, because it cannot follow seasonal changes.)
   Public holidays are labelled so they can be told apart from real faults.

B. Consumer daily energy (active period only)
   The same idea per consumer per day, comparing each day with the same
   weekday over the previous 8 weeks. A day is flagged when |z| > 3.5 AND it
   differs from the usual value by at least 50%. Types:
       spike     - much higher than usual
       drop      - much lower than usual
       zero_day  - a full day of zero readings while the meter is active
                   (possible outage or meter fault)

C. Unusual consumers (Isolation Forest)
   Each consumer is described by its behaviour (size, variability, weekend
   and night share, zero readings, growth). Isolation Forest scores how
   different each consumer is from the rest; the top 5% are flagged.

Run from the project root:
    python src/anomaly_detection.py
"""

import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from feature_engineering import FEATURES, TARGET, build_features, portugal_holidays  # noqa: E402
from forecasting import XGB_PARAMS  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

Z_THRESHOLD = 3.5        # warning
Z_CRITICAL = 5.0         # critical
MIN_CONSUMER_DEVIATION_PCT = 50   # a consumer day must also differ by at least 50%
BACKTEST_TREES = 300
WEEKS = 8


def robust_z(values, history_median, history_mad):
    """Modified z-score; returns NaN when the MAD is 0 or missing."""
    mad = np.where(history_mad > 0, history_mad, np.nan)
    return 0.6745 * (values - history_median) / mad


# ---------------------------------------------------------------------------
# A. System hourly - forecast-residual method
# ---------------------------------------------------------------------------

def backtest_forecasts(df):
    """
    Walk-forward backtest: for each quarter from July 2012, train XGBoost on
    all earlier data and predict that quarter. Every prediction is therefore
    made without seeing the hour it predicts.
    """
    starts = pd.date_range("2012-07-01", df["hour_start"].max(), freq="QS")
    parts = []
    for start in starts:
        end = start + pd.offsets.QuarterBegin(1, startingMonth=1)
        train = df[df["hour_start"] < start]
        test = df[(df["hour_start"] >= start) & (df["hour_start"] < end)]
        if test.empty:
            continue
        model = XGBRegressor(**{**XGB_PARAMS, "n_estimators": BACKTEST_TREES})
        model.fit(train[FEATURES], train[TARGET])
        parts.append(test.assign(expected_kwh=model.predict(test[FEATURES])))
    return pd.concat(parts, ignore_index=True)


def system_anomalies(conn):
    hourly = pd.read_sql(
        "SELECT hour_start, load_kwh, active_consumers, is_dst_adjusted "
        "FROM system_load_hourly ORDER BY hour_start",
        conn,
    )
    df = build_features(hourly).dropna(subset=FEATURES)
    df = df[df["hour_start"] >= config.TRAIN_START]
    bt = backtest_forecasts(df)

    # Residual z-score against the previous 30 days of residuals
    bt["residual_kwh"] = bt[TARGET] - bt["expected_kwh"]
    window = 30 * 24
    past = bt["residual_kwh"].shift(24)        # day-ahead: yesterday's residuals are known
    centre = past.rolling(window, min_periods=168).median()
    mad = (past - centre).abs().rolling(window, min_periods=168).median()
    bt["robust_z"] = robust_z(bt["residual_kwh"].to_numpy(), centre.to_numpy(), mad.to_numpy())

    hol = portugal_holidays(sorted(bt["hour_start"].dt.year.unique()))
    day = bt["hour_start"].dt.normalize()
    bt["is_holiday"] = day.isin(hol).astype(int)
    near = day.isin({h + pd.Timedelta(days=d) for h in hol for d in (-1, 1)})

    flagged = bt[bt["robust_z"].abs() > Z_THRESHOLD].copy()
    flagged["severity"] = np.where(flagged["robust_z"].abs() > Z_CRITICAL, "critical", "warning")
    flagged["direction"] = np.where(flagged["robust_z"] > 0, "higher than forecast", "lower than forecast")
    flagged["deviation_pct"] = (flagged[TARGET] / flagged["expected_kwh"] - 1) * 100
    flagged["likely_reason"] = np.select(
        [flagged["is_holiday"] == 1, near.loc[flagged.index]],
        ["public holiday", "day next to a holiday"],
        default="unexplained - review",
    )
    flagged["hour_start"] = flagged["hour_start"].dt.strftime("%Y-%m-%d %H:%M:%S")
    cols = ["hour_start", "load_kwh", "expected_kwh", "deviation_pct", "robust_z", "severity",
            "direction", "is_holiday", "is_dst_adjusted", "likely_reason"]

    backtest = bt[["hour_start", "load_kwh", "expected_kwh", "robust_z"]].copy()
    backtest["hour_start"] = backtest["hour_start"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return backtest, flagged[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# B. Consumer daily
# ---------------------------------------------------------------------------

def consumer_daily_anomalies(conn):
    daily = pd.read_sql(
        "SELECT consumer_id, date, kwh, zero_intervals, is_active FROM consumer_daily "
        "ORDER BY consumer_id, date",
        conn,
    )
    # wide: one column per consumer, inactive days hidden
    wide = daily.pivot(index="date", columns="consumer_id", values="kwh")
    active = daily.pivot(index="date", columns="consumer_id", values="is_active").astype(bool)
    zeros = daily.pivot(index="date", columns="consumer_id", values="zero_intervals")
    wide = wide.where(active)

    past = np.stack([wide.shift(7 * k).to_numpy() for k in range(1, WEEKS + 1)])
    with np.errstate(all="ignore"):
        med = np.nanmedian(past, axis=0)
        mad = np.nanmedian(np.abs(past - med), axis=0)
        enough = (~np.isnan(past)).sum(axis=0) >= WEEKS // 2
        med[~enough] = np.nan
        # Floor the MAD at 5% of the median so very steady meters are not over-flagged
        mad = np.maximum(mad, 0.05 * med)
        z = robust_z(wide.to_numpy(), med, mad)

    z_df = pd.DataFrame(z, index=wide.index, columns=wide.columns)
    med_df = pd.DataFrame(med, index=wide.index, columns=wide.columns)

    long = (
        pd.DataFrame({
            "kwh": wide.stack(),
            "expected_kwh": med_df.stack(),
            "robust_z": z_df.stack(),
            "zero_intervals": zeros.where(active).stack(),
        })
        .reset_index()
    )
    long = long.rename(columns={"level_0": "date"}) if "level_0" in long else long

    with np.errstate(all="ignore"):
        dev_pct = (long["kwh"] / long["expected_kwh"] - 1).abs() * 100
    big = dev_pct >= MIN_CONSUMER_DEVIATION_PCT
    is_zero_day = (long["zero_intervals"] == 96) & (long["expected_kwh"] > 0)
    is_spike = (long["robust_z"] > Z_THRESHOLD) & big
    is_drop = (long["robust_z"] < -Z_THRESHOLD) & big & ~is_zero_day
    long["anomaly_type"] = np.select([is_zero_day, is_spike, is_drop],
                                     ["zero_day", "spike", "drop"], default="")
    flagged = long[long["anomaly_type"] != ""].copy()
    flagged["deviation_pct"] = np.where(
        flagged["expected_kwh"] > 0,
        (flagged["kwh"] / flagged["expected_kwh"] - 1) * 100, np.nan)
    cols = ["consumer_id", "date", "kwh", "expected_kwh", "deviation_pct", "robust_z",
            "zero_intervals", "anomaly_type"]
    return flagged[cols].sort_values(["consumer_id", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# C. Unusual consumers - Isolation Forest
# ---------------------------------------------------------------------------

def consumer_profiles(conn):
    consumers = pd.read_sql("SELECT * FROM consumers", conn)
    profile = pd.read_sql("SELECT * FROM consumer_hourly_profile", conn)
    daily = pd.read_sql(
        "SELECT consumer_id, date, kwh FROM consumer_daily WHERE is_active = 1", conn)

    p = profile.pivot_table(index="consumer_id", columns="day_type", values="avg_kwh", aggfunc="mean")
    night = (profile[profile["hour"].isin(range(0, 6))]
             .groupby("consumer_id")["avg_kwh"].mean())
    day = (profile[profile["hour"].isin(range(9, 18))]
           .groupby("consumer_id")["avg_kwh"].mean())

    daily["year"] = daily["date"].str[:4]
    by_year = daily.pivot_table(index="consumer_id", columns="year", values="kwh", aggfunc="mean")
    cv = daily.groupby("consumer_id")["kwh"].agg(lambda s: s.std() / s.mean() if s.mean() > 0 else 0)

    feats = pd.DataFrame(index=consumers["consumer_id"])
    feats["log_avg_daily_kwh"] = np.log1p(consumers.set_index("consumer_id")["avg_daily_kwh"].fillna(0))
    feats["daily_cv"] = cv
    feats["weekend_weekday_ratio"] = p.get("weekend") / p.get("weekday")
    feats["night_day_ratio"] = night / day
    feats["zero_pct_active"] = consumers.set_index("consumer_id")["zero_pct_active"]
    feats["growth_2014_vs_2013"] = by_year.get("2014") / by_year.get("2013")
    feats = feats.replace([np.inf, -np.inf], np.nan)
    feats = feats.fillna(feats.median())
    feats["growth_2014_vs_2013"] = feats["growth_2014_vs_2013"].clip(0, 5)
    feats["night_day_ratio"] = feats["night_day_ratio"].clip(0, 5)
    feats["weekend_weekday_ratio"] = feats["weekend_weekday_ratio"].clip(0, 5)
    return feats


def unusual_consumers(feats):
    X = StandardScaler().fit_transform(feats)
    model = IsolationForest(n_estimators=300, contamination=0.05, random_state=config.RANDOM_STATE)
    labels = model.fit_predict(X)
    out = feats.copy()
    # higher score = more unusual
    out["anomaly_score"] = -model.score_samples(X)
    out["is_unusual"] = (labels == -1).astype(int)

    # Which feature makes it stand out most?
    z = pd.DataFrame(X, index=feats.index, columns=feats.columns)
    out["main_reason"] = z.abs().idxmax(axis=1) + np.where(
        z.to_numpy()[np.arange(len(z)), z.abs().to_numpy().argmax(axis=1)] > 0, " (high)", " (low)")
    return out.sort_values("anomaly_score", ascending=False).reset_index()


# ---------------------------------------------------------------------------
# Figures and run
# ---------------------------------------------------------------------------

def plot(hourly, sys_flags, cons_flags, unusual):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # System load with anomalies
    h = hourly.assign(hour_start=pd.to_datetime(hourly["hour_start"])).set_index("hour_start")
    daily = h["load_kwh"].resample("D").sum() / 1000
    crit = sys_flags[sys_flags["severity"] == "critical"]
    warn = sys_flags[sys_flags["severity"] == "warning"]
    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.plot(daily.index, daily.values, color="#555555", lw=0.9, label="Daily system energy")
    for flags, color, size, label in [(warn, "#f2a03d", 12, "Day with warning hours"),
                                      (crit, "#d62728", 22, "Day with critical hours")]:
        days = pd.to_datetime(flags["hour_start"]).dt.normalize().unique()
        pts = daily[daily.index.isin(days)]
        ax.scatter(pts.index, pts.values, color=color, s=size, zorder=3, label=label)
    ax.set_ylabel("MWh per day")
    ax.set_title("System load anomalies (day-ahead forecast residuals, Jul 2012 - Dec 2014)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "system_anomalies.png", dpi=120)
    plt.close(fig)

    # Consumer anomaly counts by type and year
    counts = (cons_flags.assign(year=cons_flags["date"].str[:4])
              .groupby(["year", "anomaly_type"]).size().unstack(fill_value=0))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    counts.plot(kind="bar", ax=ax, color={"drop": "#e07b39", "spike": "#d62728", "zero_day": "#555555"})
    ax.set_title("Consumer-day anomalies by year and type")
    ax.set_ylabel("Consumer-days")
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "consumer_anomaly_counts.png", dpi=120)
    plt.close(fig)

    # Isolation Forest map
    fig, ax = plt.subplots(figsize=(8, 5.5))
    normal = unusual[unusual["is_unusual"] == 0]
    odd = unusual[unusual["is_unusual"] == 1]
    ax.scatter(normal["log_avg_daily_kwh"], normal["daily_cv"], s=14, color="#9aa5b1", label="Typical")
    ax.scatter(odd["log_avg_daily_kwh"], odd["daily_cv"], s=30, color="#d62728", label="Unusual (top 5%)")
    for _, r in odd.iterrows():
        ax.annotate(r["consumer_id"], (r["log_avg_daily_kwh"], r["daily_cv"]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("log(1 + average daily kWh)")
    ax.set_ylabel("Day-to-day variability (CV)")
    ax.set_title("Unusual consumers found by Isolation Forest")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "unusual_consumers.png", dpi=120)
    plt.close(fig)


def run():
    print("\n==========================================")
    print("      SMARTGRID AI - ANOMALY DETECTION")
    print("==========================================")
    config.ensure_dirs()
    with sqlite3.connect(config.DATABASE_FILE) as conn:
        print("A. System hourly load ...")
        hourly, sys_flags = system_anomalies(conn)
        hourly.to_sql("system_backtest", conn, if_exists="replace", index=False)
        print("B. Consumer daily energy ...")
        cons_flags = consumer_daily_anomalies(conn)
        print("C. Unusual consumers (Isolation Forest) ...")
        unusual = unusual_consumers(consumer_profiles(conn))

        sys_flags.to_sql("system_anomalies", conn, if_exists="replace", index=False)
        cons_flags.to_sql("consumer_daily_anomalies", conn, if_exists="replace", index=False)
        unusual.to_sql("consumer_anomaly_scores", conn, if_exists="replace", index=False)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_cda_consumer ON consumer_daily_anomalies(consumer_id)")

    sys_flags.to_csv(config.REPORTS_DIR / "system_anomalies.csv", index=False)
    cons_flags.to_csv(config.REPORTS_DIR / "consumer_daily_anomalies.csv", index=False)
    unusual.to_csv(config.REPORTS_DIR / "consumer_anomaly_scores.csv", index=False)
    plot(hourly, sys_flags, cons_flags, unusual)

    summary = pd.DataFrame({
        "Metric": [
            "System hours checked (walk-forward backtest)",
            "Backtest forecast MAPE (%)",
            "System anomalous hours",
            "  critical (|z| > 5)",
            "  of which on or next to a public holiday",
            "  of which unexplained",
            "Consumer-days flagged",
            "  spikes",
            "  drops",
            "  zero days (active meter, no consumption)",
            "Consumers with at least one flagged day",
            "Unusual consumers (Isolation Forest, top 5%)",
        ],
        "Value": [
            int(hourly["robust_z"].notna().sum()),
            round(float(((hourly["load_kwh"] - hourly["expected_kwh"]).abs() / hourly["load_kwh"]).mean() * 100), 2),
            len(sys_flags),
            int((sys_flags["severity"] == "critical").sum()),
            int((sys_flags["likely_reason"] != "unexplained - review").sum()),
            int((sys_flags["likely_reason"] == "unexplained - review").sum()),
            len(cons_flags),
            int((cons_flags["anomaly_type"] == "spike").sum()),
            int((cons_flags["anomaly_type"] == "drop").sum()),
            int((cons_flags["anomaly_type"] == "zero_day").sum()),
            int(cons_flags["consumer_id"].nunique()),
            int(unusual["is_unusual"].sum()),
        ],
    })
    summary["Value"] = pd.Series(
        [int(v) if float(v).is_integer() else v for v in summary["Value"]], dtype=object)
    summary.to_csv(config.REPORTS_DIR / "anomaly_summary.csv", index=False)
    print("\n" + summary.to_string(index=False))
    print("\nMost unusual consumers:")
    print(unusual[unusual["is_unusual"] == 1][["consumer_id", "anomaly_score", "main_reason"]]
          .head(10).to_string(index=False))
    print("\nAnomaly detection completed successfully!")


if __name__ == "__main__":
    run()
