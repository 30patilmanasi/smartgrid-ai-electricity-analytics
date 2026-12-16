# SmartGrid AI – Electricity Demand Forecasting and Consumer Analytics

An end-to-end electricity analytics project in Python, SQL (SQLite), machine learning and Streamlit.
It takes four years of 15-minute meter readings from 370 consumers. The pipeline validates and cleans them, loads them into a database, forecasts next-day demand and detects unusual consumption. Results are shown in an interactive dashboard.

![Test-period forecast](reports/figures/forecast_test_period.png)

## Key results

| | |
|---|---|
| Data | 140,256 timestamps × 370 consumers (≈ 51.9 M readings), Jan 2011 – Dec 2014 |
| Data quality | 0 missing, 0 duplicate and 0 missing timestamps; 6,579 daylight-saving readings repaired |
| Forecast (day-ahead, hourly) | **XGBoost MAPE 3.26 %, R² 0.976** on Oct–Dec 2014 (never seen in training) |
| vs. baseline | **25.6 % lower MAE** than the best naive forecast |
| Anomalies | 731 anomalous system hours (277 critical), 5,400 flagged consumer-days, 19 unusual consumers |

## Project workflow

```
Raw data (LD2011_2014.txt)
   │
   ├─ 1. Loading & EDA                load_data.py, eda.py
   ├─ 2. Zero-reading analysis        consumer_analysis.py, zero_analysis.py,
   │                                  investigate_consumer.py, zero_period_investigation.py
   ├─ 3. Validation                   data_validation.py, consumption_validation.py
   ├─ 4. Cleaning                     data_cleaning.py
   ├─ 5. ETL → SQLite                 etl_pipeline.py      → database/smartgrid.db
   ├─ 6. Feature engineering          feature_engineering.py
   ├─ 7. Forecasting                  forecasting.py       → models/, forecast tables
   ├─ 8. Anomaly detection            anomaly_detection.py → anomaly tables
   └─ 9. Dashboard                    app.py (Streamlit)
```

## Quick start

```bash
# 1. Install
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 2. Get the data (≈ 250 MB zip, 711 MB unzipped)
#    https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014
#    Unzip LD2011_2014.txt into data/raw/

# 3. Run the pipeline (about 1.5 minutes)
python main.py

# 4. Open the dashboard
streamlit run app.py

# Run the tests
python -m pytest -q
```

`python main.py --from etl` starts from the ETL step. `python main.py --only forecast` runs a single step.

## Project structure

```
smartgrid-ai-electricity-analytics/
├── app.py                      Streamlit dashboard (5 pages)
├── main.py                     Runs the whole pipeline
├── requirements.txt
├── data/
│   ├── raw/                    LD2011_2014.txt (not in git)
│   └── processed/              cleaned_electricity_data.csv (not in git)
├── database/
│   ├── schema.sql              Table definitions
│   ├── example_queries.sql     10 analysis queries (aggregates, joins, window functions)
│   └── smartgrid.db            Created by the ETL step (not in git)
├── models/
│   ├── xgboost_load_forecaster.json
│   └── model_info.json
├── reports/                    CSV reports and figures/
├── src/
│   ├── config.py               Paths and settings
│   ├── load_data.py … data_cleaning.py   Analysis, validation and cleaning
│   ├── etl_pipeline.py
│   ├── feature_engineering.py
│   ├── forecasting.py
│   └── anomaly_detection.py
└── tests/test_pipeline.py      13 unit tests
```

---

## Steps 1–4: Loading, EDA, validation and cleaning

| Check | Result |
|---|---|
| Records / consumers | 140,256 / 370 |
| Missing values, negative readings, duplicate timestamps | 0 / 0 / 0 |
| 15-minute intervals correct | 140,255 of 140,255 |
| Zero readings (preserved) | 10,457,342 |
| Aggregate IQR outliers (flagged, not removed) | 296 |

Main findings:
- Some consumers have very high shares of zero readings, e.g. MT_178 (88.6 %) and MT_133 (86.8 %). These are mostly **one long block at the start**: MT_178 reads zero from Jan 2011 to July 2014. The meter was not connected yet; these readings are not missing data.
- MT_347 instead has **several separate zero periods**, which looks like intermittent operation.
- **All 296 IQR outliers are summer afternoon peaks** (June–September, highest 9 July 2013 at 17:00). They are real high demand, most likely from air conditioning, so they were kept.

## Step 5: ETL pipeline and SQLite database

`src/etl_pipeline.py` reads the cleaned data, transforms it and loads 7 tables into `database/smartgrid.db`.

**Transformations**
1. **Daylight-saving repair.** On the last Sunday of March the 01:00–01:45 readings are 0, because that hour did not exist. On the last Sunday of October they hold two hours of load. Zeros are replaced by a straight line between the neighbouring readings, and doubled readings are halved. This is done per consumer, and 6,579 readings were repaired on 8 days. Without it, every spring would show a fake outage.
2. **Active periods.** Each consumer is active from its first to its last non-zero reading. 212 consumers started after Jan 2011, and 2 stopped early. Zeros before a meter is connected are kept in the data but marked as inactive, so models do not learn "zero demand" from them.
3. **Units.** Readings are average kW over 15 minutes, and kWh = kW × 0.25.
4. **Aggregation.** The system load is aggregated to 15-minute, hourly and daily tables. For consumers, the pipeline builds daily tables, an average weekday/weekend hourly profile and a summary per consumer.

| Table | Rows | Content |
|---|---|---|
| `consumers` | 370 | Active period, totals, zero %, longest zero run, status |
| `system_load_15min` | 140,256 | System kW and kWh, active consumers, DST and IQR flags |
| `system_load_hourly` | 35,064 | Forecasting input |
| `system_load_daily` | 1,461 | Daily energy and peak hour |
| `consumer_daily` | 540,570 | kWh per consumer per day |
| `consumer_hourly_profile` | 17,760 | Typical day per consumer |
| `dst_adjustments` | 8 | Log of daylight-saving repairs |

The forecasting and anomaly steps add more tables, such as `forecast_metrics`, `system_anomalies` and `consumer_anomaly_scores`.

## Step 6: Feature engineering

The forecast is **day-ahead**: every feature must be known at least 24 hours before the hour being predicted, so no lag is shorter than 24 h. (A 1-hour lag would give a much better but unrealistic score.)

- **Calendar:** hour, weekday, month, day of year, week, weekend, Portuguese public holiday, and sine/cosine of hour and day of year
- **Lags:** 24 h, 48 h, 168 h (last week), 336 h
- **Rolling:** 24 h mean and std, 168 h mean (all shifted by 24 h), and the same-hour mean over the last 4 weeks
- **Other:** number of active consumers (lagged 24 h)

## Step 7: Forecasting

The data is split by time, never randomly. Training uses 2012-01 to 2014-06; 2011 is left out because half the consumers were not connected yet. Validation (early stopping) uses 2014-07 to 2014-09, and the test period is 2014-10 to 2014-12.

| Model | MAE (kWh) | RMSE (kWh) | MAPE | R² |
|---|---|---|---|---|
| Naive (same hour yesterday) | 9,228 | 17,084 | 4.70 % | 0.934 |
| Seasonal naive (same hour last week) | 12,632 | 20,821 | 5.92 % | 0.902 |
| Ridge regression | 8,531 | 14,499 | 4.28 % | 0.953 |
| **XGBoost** | **6,867** | **10,325** | **3.26 %** | **0.976** |

- The most important features are `lag_24h`, `lag_168h`, `lag_48h`, `same_hour_mean_4w` and `is_holiday`.
- The model catches most of the Christmas Day drop because it knows the holiday calendar. The naive models miss it completely.
- The final model is refitted on all data and forecasts **1 January 2015** hour by hour, with an 80 % interval taken from validation errors (`reports/forecast_next_day.csv`).

![Feature importance](reports/figures/feature_importance.png)

## Step 8: Anomaly detection

**A. System load (forecast-residual method).** A walk-forward backtest creates a day-ahead XGBoost forecast for every hour from July 2012, retrained each quarter on earlier data only (MAPE 3.48 %). Each hour's forecast error is compared with the previous 30 days of errors using a robust z-score: `0.6745 × (error − median) / MAD`. |z| > 3.5 is a *warning* and |z| > 5 is *critical*. I first tried a simpler "same hour over the last 8 weeks" baseline, but it flagged about 13 % of hours because it cannot follow seasonal change.
→ 731 hours flagged (3.4 %), 277 of them critical. 211 fall on or next to a public holiday. Of the other 520, 74 % fall in April–August and two thirds are *higher* than forecast, which suggests hot days (the next step is to add weather data to check this).

**B. Consumer days.** Each active consumer-day is compared with the same weekday over the previous 8 weeks. A day is flagged when |z| > 3.5 and it differs by at least 50 %. A full day of zeros on an active meter is also flagged, because it may be an outage or meter fault.
→ 5,400 consumer-days: 3,607 spikes, 1,572 drops and 221 zero days.

**C. Unusual consumers (Isolation Forest).** Each consumer is described by its size, day-to-day variability, weekend/weekday ratio, night/day ratio, zeros during the active period and 2014-vs-2013 growth. The 5 % most isolated consumers are flagged.
→ 19 consumers, e.g. MT_347 and MT_348 (intermittent zeros), MT_132 and MT_131 (busier at weekends) and MT_133 (night-heavy).

![System anomalies](reports/figures/system_anomalies.png)

## Step 9: Streamlit dashboard

`streamlit run app.py` opens five pages:

1. **Overview** – KPIs, daily energy, hour × weekday heatmap, monthly seasonality
2. **Consumer explorer** – any consumer's daily energy with its anomalies, inactive period, typical day and flagged days
3. **Demand forecast** – model comparison, interactive actual vs forecast, next-day forecast with interval, feature importance
4. **Anomalies** – system, consumer-day and unusual-consumer views with filters
5. **Data quality** – validation, cleaning and ETL reports, daylight-saving repairs, consumer activity

---

## Interview explanations

**ETL:** "I built an ETL pipeline that reads the cleaned data and fixes daylight-saving artefacts. On clock-change days the data showed zeros in March and doubled values in October, so I repaired them per consumer. It also marks each meter's active period and converts kW to kWh. The results are loaded into a SQLite database with system tables at 15-minute, hourly and daily level, plus consumer-level tables."

**Forecasting:** "I framed it as day-ahead hourly forecasting, so every feature is lagged by at least 24 hours to avoid leakage. I used a time-based train, validation and test split and compared XGBoost against naive, seasonal-naive and Ridge baselines. XGBoost reached 3.26 % MAPE on the held-out last quarter of 2014, 26 % better than the best baseline."

**Anomaly detection:** "For the system load I used forecast residuals from a walk-forward backtest with a robust MAD-based z-score, after a simpler seasonal baseline flagged too many hours. For consumers I flagged unusual days against their own weekday history, and I used Isolation Forest to find consumers whose overall behaviour differs from the rest."

## Possible next steps

- Forecast individual large consumers or customer segments (clustering of daily profiles)
- Add weather data (temperature drives the summer peaks)
- Probabilistic forecasting with quantile regression
- Deploy the dashboard on Streamlit Community Cloud

## Data source

Trindade, A. (2015). *ElectricityLoadDiagrams20112014* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C58C86
