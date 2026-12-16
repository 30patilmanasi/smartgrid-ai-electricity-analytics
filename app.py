"""
SmartGrid AI - Streamlit dashboard

Start it from the project root:
    streamlit run app.py

It reads database/smartgrid.db, which is created by:
    python main.py
"""

import sqlite3
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
DB = ROOT / "database" / "smartgrid.db"
REPORTS = ROOT / "reports"

BLUE = "#2a6fdb"
ORANGE = "#f2a03d"
RED = "#d62728"
GREY = "#555555"

st.set_page_config(page_title="SmartGrid AI", page_icon="⚡", layout="wide")


# ---------------------------------------------------------------------------
# Data access
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def query(sql, params=()):
    with sqlite3.connect(f"file:{DB}?mode=ro", uri=True) as conn:
        return pd.read_sql(sql, conn, params=params)


@st.cache_data(show_spinner=False)
def table_exists(name):
    return not query("SELECT name FROM sqlite_master WHERE type='table' AND name=?", (name,)).empty


def read_report(name):
    path = REPORTS / name
    return pd.read_csv(path) if path.exists() else None


def fmt(n, unit=""):
    if n >= 1e12:
        return f"{n/1e12:,.2f} T{unit}"
    if n >= 1e9:
        return f"{n/1e9:,.2f} G{unit}"
    if n >= 1e6:
        return f"{n/1e6:,.2f} M{unit}"
    if n >= 1e3:
        return f"{n/1e3:,.1f} k{unit}"
    return f"{n:,.0f} {unit}"


if not DB.exists():
    st.error("Database not found. Run `python main.py` from the project root first.")
    st.stop()


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_overview():
    st.title("⚡ SmartGrid AI - Electricity Demand Overview")
    st.caption("370 Portuguese electricity consumers, 15-minute readings, January 2011 - December 2014")

    daily = query("SELECT date, load_kwh, peak_hour_kwh, active_consumers FROM system_load_daily")
    daily["date"] = pd.to_datetime(daily["date"])
    consumers = query("SELECT COUNT(*) n FROM consumers")["n"].iloc[0]
    readings = query("SELECT COUNT(*) n FROM system_load_15min")["n"].iloc[0]
    peak = query("SELECT hour_start, load_kwh FROM system_load_hourly ORDER BY load_kwh DESC LIMIT 1")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Consumers", f"{consumers}")
    c2.metric("15-min records", f"{readings:,}")
    c3.metric("Total energy", fmt(daily["load_kwh"].sum() * 1000, "Wh"))
    c4.metric("Peak hour", fmt(peak["load_kwh"].iloc[0] * 1000, "Wh"), peak["hour_start"].iloc[0][:13] + "h",
              delta_color="off")
    if table_exists("forecast_metrics"):
        m = query("SELECT * FROM forecast_metrics WHERE model_key='xgboost'")
        c5.metric("Forecast MAPE (test)", f"{m['MAPE_%'].iloc[0]:.2f} %")

    st.subheader("Daily system energy")
    smooth = st.checkbox("Show 7-day average", value=True)
    fig = go.Figure()
    fig.add_scatter(x=daily["date"], y=daily["load_kwh"] / 1000, name="Daily MWh",
                    line=dict(color="#9aa5b1", width=1))
    if smooth:
        fig.add_scatter(x=daily["date"], y=daily["load_kwh"].rolling(7, center=True).mean() / 1000,
                        name="7-day average", line=dict(color=BLUE, width=2))
    fig.update_layout(height=380, yaxis_title="MWh per day", margin=dict(t=10),
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")

    st.info(
        "The jump at the start of 2012 is mainly **new consumers joining** "
        f"(active meters grew from {daily['active_consumers'].iloc[0]} to {daily['active_consumers'].max()}). "
        "Each summer has the highest demand, most likely from air conditioning."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Average load by hour and weekday")
        hourly = query("SELECT hour_start, load_kwh FROM system_load_hourly WHERE hour_start >= '2012-01-01'")
        t = pd.to_datetime(hourly["hour_start"])
        hourly["Weekday"] = t.dt.day_name().str[:3]
        hourly["Hour"] = t.dt.hour
        pivot = hourly.pivot_table(index="Weekday", columns="Hour", values="load_kwh", aggfunc="mean") / 1000
        pivot = pivot.reindex(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
        fig = px.imshow(pivot, aspect="auto", color_continuous_scale="Blues",
                        labels=dict(color="MWh/h"))
        fig.update_layout(height=340, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("Average daily energy by month")
        daily["Year"] = daily["date"].dt.year.astype(str)
        daily["Month"] = daily["date"].dt.month
        monthly = daily.groupby(["Year", "Month"], as_index=False)["load_kwh"].mean()
        monthly["MWh"] = monthly["load_kwh"] / 1000
        fig = px.line(monthly, x="Month", y="MWh", color="Year", markers=True)
        fig.update_layout(height=340, margin=dict(t=10), yaxis_title="MWh per day")
        st.plotly_chart(fig, width="stretch")


def page_consumers():
    st.title("🏠 Consumer Explorer")
    consumers = query("SELECT * FROM consumers ORDER BY consumer_id")
    scores = query("SELECT consumer_id, anomaly_score, is_unusual, main_reason FROM consumer_anomaly_scores") \
        if table_exists("consumer_anomaly_scores") else pd.DataFrame()

    cid = st.selectbox("Consumer", consumers["consumer_id"], index=int(consumers.index[consumers["consumer_id"] == "MT_178"][0]))
    c = consumers.set_index("consumer_id").loc[cid]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Active from", str(c["first_active_ts"])[:10])
    last_day = (pd.to_datetime(c["last_active_ts"]) - pd.Timedelta(minutes=15)).strftime("%Y-%m-%d") \
        if pd.notna(c["last_active_ts"]) else "-"
    c2.metric("Active until", last_day, c["status"].replace("_", " "), delta_color="off")
    c3.metric("Average per active day", f"{c['avg_daily_kwh']:,.0f} kWh")
    c4.metric("Zero readings (whole period)", f"{c['zero_pct_overall']:.1f} %")
    c5.metric("Zero readings (active period)", f"{c['zero_pct_active']:.1f} %")

    if not scores.empty:
        s = scores.set_index("consumer_id").loc[cid]
        if s["is_unusual"] == 1:
            st.warning(f"Isolation Forest marks this consumer as **unusual** - main reason: {s['main_reason']}.")

    daily = query("SELECT date, kwh, is_active FROM consumer_daily WHERE consumer_id = ? ORDER BY date", (cid,))
    daily["date"] = pd.to_datetime(daily["date"])
    anoms = query("SELECT date, kwh, anomaly_type FROM consumer_daily_anomalies WHERE consumer_id = ?", (cid,)) \
        if table_exists("consumer_daily_anomalies") else pd.DataFrame(columns=["date", "kwh", "anomaly_type"])
    anoms["date"] = pd.to_datetime(anoms["date"])

    st.subheader("Daily energy")
    fig = go.Figure()
    fig.add_scatter(x=daily["date"], y=daily["kwh"], name="Daily kWh", line=dict(color=BLUE, width=1))
    colors = {"spike": RED, "drop": ORANGE, "zero_day": GREY}
    for kind, grp in anoms.groupby("anomaly_type"):
        fig.add_scatter(x=grp["date"], y=grp["kwh"], mode="markers", name=kind.replace("_", " "),
                        marker=dict(color=colors.get(kind, RED), size=7))
    if pd.notna(c["first_active_ts"]):
        fig.add_vrect(x0=daily["date"].min(), x1=pd.to_datetime(c["first_active_ts"]),
                      fillcolor="lightgrey", opacity=0.35, line_width=0,
                      annotation_text="not yet active", annotation_position="top left")
    fig.update_layout(height=380, yaxis_title="kWh per day", margin=dict(t=10),
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Typical day (active period)")
        prof = query("SELECT day_type, hour, avg_kwh FROM consumer_hourly_profile WHERE consumer_id = ?", (cid,))
        fig = px.line(prof, x="hour", y="avg_kwh", color="day_type", markers=True,
                      labels={"avg_kwh": "kWh per hour", "hour": "Hour of day", "day_type": ""},
                      color_discrete_map={"weekday": BLUE, "weekend": ORANGE})
        fig.update_layout(height=320, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader(f"Flagged days ({len(anoms)})")
        if len(anoms):
            show = query("SELECT date, round(kwh,1) kwh, round(expected_kwh,1) expected_kwh, "
                         "round(deviation_pct,1) deviation_pct, anomaly_type FROM consumer_daily_anomalies "
                         "WHERE consumer_id = ? ORDER BY date DESC", (cid,))
            st.dataframe(show, hide_index=True, width="stretch", height=320)
        else:
            st.write("No unusual days found for this consumer.")


def page_forecast():
    st.title("📈 Demand Forecast (day-ahead, hourly)")
    if not table_exists("forecast_metrics"):
        st.warning("Run `python src/forecasting.py` first.")
        return

    metrics = query("SELECT model, MAE, RMSE, \"MAPE_%\", R2, \"MAE_improvement_vs_best_baseline_%\" "
                    "FROM forecast_metrics")
    best = metrics.loc[metrics["MAE"].idxmin()]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best model", best["model"])
    c2.metric("MAPE", f"{best['MAPE_%']:.2f} %")
    c3.metric("R²", f"{best['R2']:.3f}")
    c4.metric("Better than best naive", f"{best['MAE_improvement_vs_best_baseline_%']:.1f} %")
    st.caption("Test period: 1 Oct - 31 Dec 2014, never seen during training. "
               "Every feature is known at least 24 hours ahead.")
    metrics = metrics.round({"MAE": 0, "RMSE": 0, "MAPE_%": 2, "R2": 3})
    st.dataframe(metrics.rename(columns={"MAE_improvement_vs_best_baseline_%": "MAE gain vs best naive (%)"}),
                 hide_index=True, width="stretch")

    preds = query("SELECT * FROM forecast_test_predictions")
    preds["hour_start"] = pd.to_datetime(preds["hour_start"])
    st.subheader("Actual vs forecast")
    lo, hi = preds["hour_start"].min().date(), preds["hour_start"].max().date()
    rng = st.slider("Period", min_value=lo, max_value=hi,
                    value=(pd.Timestamp("2014-12-15").date(), hi))
    models = st.multiselect("Models", ["xgboost", "ridge", "naive_24h", "seasonal_naive_168h"],
                            default=["xgboost", "seasonal_naive_168h"])
    view = preds[(preds["hour_start"].dt.date >= rng[0]) & (preds["hour_start"].dt.date <= rng[1])]
    fig = go.Figure()
    fig.add_scatter(x=view["hour_start"], y=view["actual_kwh"] / 1000, name="Actual",
                    line=dict(color="#222222", width=2))
    palette = {"xgboost": BLUE, "ridge": "#2ca02c", "naive_24h": "#9467bd", "seasonal_naive_168h": ORANGE}
    for m in models:
        fig.add_scatter(x=view["hour_start"], y=view[m] / 1000, name=m,
                        line=dict(color=palette[m], width=1.4, dash="dot" if m != "xgboost" else None))
    fig.update_layout(height=400, yaxis_title="MWh per hour", margin=dict(t=10),
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Next-day forecast")
        nd = query("SELECT * FROM forecast_next_day")
        nd["hour_start"] = pd.to_datetime(nd["hour_start"])
        fig = go.Figure()
        fig.add_scatter(x=nd["hour_start"], y=nd["upper_80_kwh"] / 1000, line=dict(width=0),
                        showlegend=False, hoverinfo="skip")
        fig.add_scatter(x=nd["hour_start"], y=nd["lower_80_kwh"] / 1000, fill="tonexty",
                        fillcolor="rgba(42,111,219,0.2)", line=dict(width=0), name="80% interval")
        fig.add_scatter(x=nd["hour_start"], y=nd["forecast_kwh"] / 1000, name="Forecast",
                        line=dict(color=BLUE, width=2.5))
        fig.update_layout(height=340, yaxis_title="MWh per hour", margin=dict(t=10),
                          title=dict(text=f"{nd['hour_start'].iloc[0]:%A %d %B %Y}", y=0.97))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("What drives the forecast")
        imp = query("SELECT * FROM forecast_feature_importance ORDER BY importance DESC LIMIT 12")
        fig = px.bar(imp.iloc[::-1], x="importance", y="feature", orientation="h",
                     color_discrete_sequence=[BLUE])
        fig.update_layout(height=340, margin=dict(t=10), xaxis_title="Share of total gain", yaxis_title="")
        st.plotly_chart(fig, width="stretch")


def page_anomalies():
    st.title("🚨 Anomaly Detection")
    if not table_exists("system_anomalies"):
        st.warning("Run `python src/anomaly_detection.py` first.")
        return

    summary = read_report("anomaly_summary.csv")
    sys_a = query("SELECT * FROM system_anomalies")
    cons_a = query("SELECT * FROM consumer_daily_anomalies")
    scores = query("SELECT * FROM consumer_anomaly_scores")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Anomalous system hours", f"{len(sys_a):,}")
    c2.metric("Critical hours", f"{(sys_a['severity'] == 'critical').sum():,}")
    c3.metric("Flagged consumer-days", f"{len(cons_a):,}")
    c4.metric("Unusual consumers", f"{int(scores['is_unusual'].sum())}")

    tab1, tab2, tab3 = st.tabs(["System load", "Consumer days", "Unusual consumers"])

    with tab1:
        st.caption("Each hour is compared with a day-ahead XGBoost forecast made without seeing it "
                   "(walk-forward backtest). Hours whose forecast error is far outside the last 30 days' "
                   "errors are flagged: |z| > 3.5 warning, |z| > 5 critical.")
        bt = query("SELECT * FROM system_backtest")
        bt["hour_start"] = pd.to_datetime(bt["hour_start"])
        day = bt.set_index("hour_start")[["load_kwh", "expected_kwh"]].resample("D").sum() / 1000
        sys_a["day"] = pd.to_datetime(sys_a["hour_start"]).dt.normalize()
        fig = go.Figure()
        fig.add_scatter(x=day.index, y=day["load_kwh"], name="Actual (daily)", line=dict(color=GREY, width=1))
        fig.add_scatter(x=day.index, y=day["expected_kwh"], name="Forecast (daily)",
                        line=dict(color=BLUE, width=1, dash="dot"))
        for sev, color, size in [("warning", ORANGE, 6), ("critical", RED, 9)]:
            d = day[day.index.isin(sys_a.loc[sys_a["severity"] == sev, "day"])]
            fig.add_scatter(x=d.index, y=d["load_kwh"], mode="markers", name=f"{sev} day",
                            marker=dict(color=color, size=size))
        fig.update_layout(height=380, yaxis_title="MWh per day", margin=dict(t=10),
                          legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width="stretch")

        f1, f2 = st.columns(2)
        sev = f1.multiselect("Severity", ["critical", "warning"], default=["critical"])
        reason = f2.multiselect("Likely reason", sorted(sys_a["likely_reason"].unique()),
                                default=sorted(sys_a["likely_reason"].unique()))
        view = sys_a[sys_a["severity"].isin(sev) & sys_a["likely_reason"].isin(reason)]
        st.dataframe(view.drop(columns=["day"]).round(1).sort_values("hour_start", ascending=False),
                     hide_index=True, width="stretch", height=300)

    with tab2:
        st.caption("Each active consumer-day is compared with the same weekday over the previous 8 weeks. "
                   "Flagged when |robust z| > 3.5 and the difference is at least 50%, "
                   "or when an active meter records a whole day of zeros.")
        cons_a["year"] = cons_a["date"].str[:4]
        counts = cons_a.groupby(["year", "anomaly_type"]).size().reset_index(name="consumer_days")
        fig = px.bar(counts, x="year", y="consumer_days", color="anomaly_type", barmode="group",
                     color_discrete_map={"spike": RED, "drop": ORANGE, "zero_day": GREY})
        fig.update_layout(height=320, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        top = (cons_a.groupby("consumer_id").size().sort_values(ascending=False)
               .head(15).reset_index(name="flagged_days"))
        st.write("Consumers with the most flagged days")
        st.dataframe(top, hide_index=True, width="stretch")

    with tab3:
        st.caption("Isolation Forest on each consumer's behaviour: size, day-to-day variability, weekend and "
                   "night share, zero readings and growth. The 5% most isolated consumers are flagged.")
        fig = px.scatter(scores, x="log_avg_daily_kwh", y="daily_cv",
                         color=scores["is_unusual"].map({1: "Unusual", 0: "Typical"}),
                         color_discrete_map={"Unusual": RED, "Typical": "#9aa5b1"},
                         hover_name="consumer_id", hover_data=["main_reason", "anomaly_score"],
                         labels={"log_avg_daily_kwh": "log(1 + average daily kWh)",
                                 "daily_cv": "Day-to-day variability (CV)", "color": ""})
        fig.update_layout(height=420, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(scores[scores["is_unusual"] == 1][["consumer_id", "anomaly_score", "main_reason",
                                                        "zero_pct_active", "daily_cv",
                                                        "weekend_weekday_ratio", "night_day_ratio"]].round(3),
                     hide_index=True, width="stretch")

    if summary is not None:
        with st.expander("Summary table"):
            st.dataframe(summary, hide_index=True, width="stretch")


def page_quality():
    st.title("✅ Data Quality and Pipeline")
    st.markdown(
        "**Pipeline:** raw file → validation → cleaning → ETL (daylight-saving repair, active periods, "
        "kW → kWh) → SQLite → features → forecasting and anomaly detection → this dashboard."
    )
    cols = st.columns(3)
    for col, (title, name) in zip(cols, [("Timestamp validation", "data_validation_report.csv"),
                                         ("Cleaning", "data_cleaning_report.csv"),
                                         ("ETL", "etl_report.csv")]):
        df = read_report(name)
        col.subheader(title)
        if df is not None:
            col.dataframe(df, hide_index=True, width="stretch")
        else:
            col.write(f"`reports/{name}` not found")

    st.subheader("Daylight-saving repairs")
    st.caption("On the last Sunday of March the 01:00-01:45 readings are 0 (the hour did not exist); "
               "on the last Sunday of October they contain two hours of load. The ETL repairs both.")
    st.dataframe(query("SELECT * FROM dst_adjustments"), hide_index=True, width="stretch")

    st.subheader("Consumer activity")
    cons = query("SELECT consumer_id, first_active_ts, last_active_ts, status, active_days, "
                 "round(zero_pct_overall,2) zero_pct_overall, round(zero_pct_active,2) zero_pct_active, "
                 "longest_zero_run_hours FROM consumers ORDER BY zero_pct_overall DESC")
    st.dataframe(cons, hide_index=True, width="stretch", height=320)


PAGES = {
    "Overview": page_overview,
    "Consumer explorer": page_consumers,
    "Demand forecast": page_forecast,
    "Anomalies": page_anomalies,
    "Data quality": page_quality,
}

with st.sidebar:
    st.markdown("## ⚡ SmartGrid AI")
    st.caption("Electricity demand forecasting and consumer analytics")
    choice = st.radio("Page", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Data: UCI ElectricityLoadDiagrams20112014")

PAGES[choice]()
