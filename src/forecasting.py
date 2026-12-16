"""
SmartGrid AI - Electricity demand forecasting (day-ahead, hourly)

Target  : total system load per hour (kWh), from the SQLite database.
Split   : time-based, never random
            train      2012-01-01 .. 2014-06-30
            validation 2014-07-01 .. 2014-09-30   (early stopping for XGBoost)
            test       2014-10-01 .. 2014-12-31   (final, untouched score)
Models  : 1. Naive            - same hour yesterday   (lag 24h)
          2. Seasonal naive   - same hour last week   (lag 168h)
          3. Ridge regression - linear model on the same features
          4. XGBoost          - gradient-boosted trees
Metrics : MAE, RMSE, MAPE, R2 on the test period.

Finally XGBoost is refitted on all data and forecasts the next 24 hours
(2015-01-01), with an 80% interval taken from validation errors.

Run from the project root:
    python src/forecasting.py
"""

import json
import sqlite3
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from xgboost import XGBRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from feature_engineering import FEATURES, TARGET, build_features, load_hourly_from_db  # noqa: E402

XGB_PARAMS = dict(
    n_estimators=3000,
    learning_rate=0.03,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="reg:squarederror",
    random_state=config.RANDOM_STATE,
    n_jobs=-1,
)


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_%": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        "R2": r2_score(y_true, y_pred),
    }


def split(df):
    t = df["hour_start"]
    train = df[(t >= config.TRAIN_START) & (t <= config.TRAIN_END)]
    valid = df[(t >= config.VALID_START) & (t <= config.VALID_END)]
    test = df[(t >= config.TEST_START) & (t <= config.TEST_END)]
    return train, valid, test


def train_models(train, valid):
    print("Training Ridge regression ...")
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    ridge.fit(train[FEATURES], train[TARGET])

    print("Training XGBoost (early stopping on validation period) ...")
    xgb = XGBRegressor(**XGB_PARAMS, early_stopping_rounds=100, eval_metric="mae")
    xgb.fit(train[FEATURES], train[TARGET],
            eval_set=[(valid[FEATURES], valid[TARGET])], verbose=False)
    print(f"  best number of trees: {xgb.best_iteration + 1}")
    return ridge, xgb


def evaluate(test, ridge, xgb):
    preds = pd.DataFrame({
        "hour_start": test["hour_start"].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
        "actual_kwh": test[TARGET].to_numpy(),
        "naive_24h": test["lag_24h"].to_numpy(),
        "seasonal_naive_168h": test["lag_168h"].to_numpy(),
        "ridge": ridge.predict(test[FEATURES]),
        "xgboost": xgb.predict(test[FEATURES]),
    })
    names = {
        "naive_24h": "Naive (same hour yesterday)",
        "seasonal_naive_168h": "Seasonal naive (same hour last week)",
        "ridge": "Ridge regression",
        "xgboost": "XGBoost",
    }
    rows = []
    for col, label in names.items():
        m = metrics(preds["actual_kwh"], preds[col])
        rows.append({"model": label, "model_key": col, **{k: round(v, 4) for k, v in m.items()}})
    table = pd.DataFrame(rows)
    best_baseline = table[table["model_key"].isin(["naive_24h", "seasonal_naive_168h"])]["MAE"].min()
    table["MAE_improvement_vs_best_baseline_%"] = (
        (best_baseline - table["MAE"]) / best_baseline * 100
    ).round(2)
    return preds, table


def next_day_forecast(hourly_raw, xgb_valid, valid):
    """Refit on all data and forecast the 24 hours after the data ends."""
    best_n = xgb_valid.best_iteration + 1
    full = build_features(hourly_raw)
    fit_rows = full[full["hour_start"] >= config.TRAIN_START].dropna(subset=FEATURES)
    final = XGBRegressor(**{**XGB_PARAMS, "n_estimators": best_n})
    final.fit(fit_rows[FEATURES], fit_rows[TARGET])

    last_hour = pd.to_datetime(hourly_raw["hour_start"]).max()
    future = pd.DataFrame({
        "hour_start": pd.date_range(last_hour + pd.Timedelta(hours=1), periods=24, freq="h"),
        "load_kwh": np.nan,
        "active_consumers": np.nan,
    })
    extended = pd.concat(
        [hourly_raw.assign(hour_start=pd.to_datetime(hourly_raw["hour_start"])), future],
        ignore_index=True,
    )
    feats = build_features(extended).tail(24)
    point = final.predict(feats[FEATURES])

    # 80% interval from validation residuals (actual - predicted)
    resid = valid[TARGET].to_numpy() - xgb_valid.predict(valid[FEATURES])
    lo, hi = np.quantile(resid, [0.10, 0.90])
    out = pd.DataFrame({
        "hour_start": feats["hour_start"].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
        "forecast_kwh": point,
        "lower_80_kwh": point + lo,
        "upper_80_kwh": point + hi,
    })
    return final, out


def plot_results(preds, importance, next_day):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    t = pd.to_datetime(preds["hour_start"])

    # 1. Whole test period, daily totals
    daily = preds.assign(date=t.dt.normalize()).groupby("date")[
        ["actual_kwh", "xgboost", "seasonal_naive_168h"]].sum() / 1000
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(daily.index, daily["actual_kwh"], label="Actual", color="#222222", lw=2)
    ax.plot(daily.index, daily["xgboost"], label="XGBoost", color="#2a6fdb", lw=1.6)
    ax.plot(daily.index, daily["seasonal_naive_168h"], label="Seasonal naive", color="#e07b39",
            lw=1.2, ls="--")
    ax.set_title("Test period (Oct-Dec 2014): daily system energy, actual vs forecast")
    ax.set_ylabel("MWh per day")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "forecast_test_period.png", dpi=120)
    plt.close(fig)

    # 2. Two-week zoom, hourly
    zoom = preds[(t >= "2014-11-03") & (t < "2014-11-17")]
    tz = pd.to_datetime(zoom["hour_start"])
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(tz, zoom["actual_kwh"] / 1000, label="Actual", color="#222222", lw=1.8)
    ax.plot(tz, zoom["xgboost"] / 1000, label="XGBoost", color="#2a6fdb", lw=1.3)
    ax.set_title("Hourly forecast, 3-16 November 2014")
    ax.set_ylabel("MWh per hour")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "forecast_two_week_zoom.png", dpi=120)
    plt.close(fig)

    # 3. Feature importance
    top = importance.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top["feature"], top["importance"], color="#2a6fdb")
    ax.set_title("XGBoost feature importance (gain)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)

    # 4. Next-day forecast
    tn = pd.to_datetime(next_day["hour_start"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(tn, next_day["lower_80_kwh"] / 1000, next_day["upper_80_kwh"] / 1000,
                    color="#2a6fdb", alpha=0.2, label="80% interval")
    ax.plot(tn, next_day["forecast_kwh"] / 1000, color="#2a6fdb", lw=2, label="Forecast")
    ax.set_title(f"Day-ahead forecast for {tn.iloc[0]:%d %b %Y}")
    ax.set_ylabel("MWh per hour")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "forecast_next_day.png", dpi=120)
    plt.close(fig)


def save_to_db(preds, table, importance, next_day):
    with sqlite3.connect(config.DATABASE_FILE) as conn:
        preds.to_sql("forecast_test_predictions", conn, if_exists="replace", index=False)
        table.to_sql("forecast_metrics", conn, if_exists="replace", index=False)
        importance.to_sql("forecast_feature_importance", conn, if_exists="replace", index=False)
        next_day.to_sql("forecast_next_day", conn, if_exists="replace", index=False)


def run():
    print("\n==========================================")
    print("     SMARTGRID AI - DEMAND FORECASTING")
    print("==========================================")
    config.ensure_dirs()

    hourly_raw = load_hourly_from_db()
    df = build_features(hourly_raw).dropna(subset=FEATURES + [TARGET])
    train, valid, test = split(df)
    print(f"Train {len(train):,} h | Validation {len(valid):,} h | Test {len(test):,} h")

    ridge, xgb = train_models(train, valid)
    preds, table = evaluate(test, ridge, xgb)

    gain = xgb.get_booster().get_score(importance_type="gain")
    importance = (
        pd.DataFrame({"feature": FEATURES,
                      "importance": [gain.get(f, 0.0) for f in FEATURES]})
        .assign(importance=lambda d: d["importance"] / d["importance"].sum())
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    final_model, next_day = next_day_forecast(hourly_raw, xgb, valid)

    # Save outputs
    model_path = config.MODELS_DIR / "xgboost_load_forecaster.json"
    final_model.save_model(model_path)
    (config.MODELS_DIR / "model_info.json").write_text(json.dumps({
        "target": "hourly system load (kWh)",
        "horizon": "day-ahead (all features lagged >= 24 h)",
        "features": FEATURES,
        "trained_on": f"{config.TRAIN_START} to {config.TEST_END}",
        "n_estimators": int(xgb.best_iteration + 1),
        "params": {k: v for k, v in XGB_PARAMS.items() if k != "n_estimators"},
    }, indent=2))

    table.to_csv(config.REPORTS_DIR / "forecast_metrics.csv", index=False)
    preds.to_csv(config.REPORTS_DIR / "forecast_test_predictions.csv", index=False)
    next_day.to_csv(config.REPORTS_DIR / "forecast_next_day.csv", index=False)
    save_to_db(preds, table, importance, next_day)
    plot_results(preds, importance, next_day)

    print("\nTest-period results (Oct-Dec 2014):")
    print(table[["model", "MAE", "RMSE", "MAPE_%", "R2", "MAE_improvement_vs_best_baseline_%"]]
          .to_string(index=False))
    print("\nTop 5 features:", ", ".join(importance["feature"].head(5)))
    print("\nGenerated files:")
    for f in ["reports/forecast_metrics.csv", "reports/forecast_test_predictions.csv",
              "reports/forecast_next_day.csv", "models/xgboost_load_forecaster.json",
              "reports/figures/forecast_test_period.png", "reports/figures/forecast_two_week_zoom.png",
              "reports/figures/feature_importance.png", "reports/figures/forecast_next_day.png"]:
        print(" -", f)
    print("\nForecasting completed successfully!")


if __name__ == "__main__":
    run()
