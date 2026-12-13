
import pandas as pd
import os

# ==========================================
# SMARTGRID AI - DATA VALIDATION
# ==========================================

print("\n==========================================")
print("       SMARTGRID AI - DATA VALIDATION")
print("==========================================")

# 1. Load dataset
file_path = "data/raw/LD2011_2014.txt"

df = pd.read_csv(
    file_path,
    sep=";",
    decimal=","
)

# 2. Rename timestamp column
df.rename(
    columns={"Unnamed: 0": "timestamp"},
    inplace=True
)

# 3. Convert timestamp to datetime
df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    format="%Y-%m-%d %H:%M:%S"
)

print("\nDataset loaded successfully!")

# ==========================================
# 4. CHECK TIMESTAMP ORDER
# ==========================================

print("\n========== TIMESTAMP ORDER CHECK ==========")

is_sorted = df["timestamp"].is_monotonic_increasing

print("Timestamps are in chronological order:", is_sorted)

# ==========================================
# 5. CHECK DUPLICATE TIMESTAMPS
# ==========================================

duplicate_count = df["timestamp"].duplicated().sum()

print("\nDuplicate Timestamps:", duplicate_count)

# ==========================================
# 6. CHECK TIME INTERVALS
# ==========================================

print("\n========== TIME INTERVAL ANALYSIS ==========")

time_difference = df["timestamp"].diff()

interval_minutes = (
    time_difference.dt.total_seconds() / 60
).dropna()

print("\nTime Interval Statistics:")
print(interval_minutes.describe())

# Expected interval
expected_interval = 15

# Count correct intervals
correct_intervals = (
    interval_minutes == expected_interval
).sum()

# Count incorrect intervals
incorrect_intervals = (
    interval_minutes != expected_interval
).sum()

print("\nExpected Interval:", expected_interval, "minutes")

print("Correct 15-minute intervals:", correct_intervals)

print("Incorrect intervals:", incorrect_intervals)

# Show unusual intervals
unusual_intervals = interval_minutes[
    interval_minutes != expected_interval
]

print("\nFirst 10 Unusual Intervals:")
print(unusual_intervals.head(10))

# ==========================================
# 7. CHECK MISSING TIMESTAMPS
# ==========================================

print("\n========== MISSING TIMESTAMP CHECK ==========")

expected_range = pd.date_range(
    start=df["timestamp"].min(),
    end=df["timestamp"].max(),
    freq="15min"
)

missing_timestamps = expected_range.difference(
    pd.DatetimeIndex(df["timestamp"])
)

print("Expected Timestamps:", len(expected_range))

print("Actual Timestamps:", len(df))

print("Missing Timestamps:", len(missing_timestamps))

# ==========================================
# 8. CHECK DATE RANGE
# ==========================================

print("\n========== DATASET DATE RANGE ==========")

print("First Timestamp:", df["timestamp"].min())

print("Last Timestamp:", df["timestamp"].max())

# ==========================================
# 9. SAVE VALIDATION REPORT
# ==========================================

os.makedirs("reports", exist_ok=True)

report = pd.DataFrame({
    "Metric": [
        "Total Records",
        "Chronological Order",
        "Duplicate Timestamps",
        "Correct 15-Minute Intervals",
        "Incorrect Intervals",
        "Expected Timestamps",
        "Missing Timestamps"
    ],

    "Result": [
        len(df),
        is_sorted,
        duplicate_count,
        correct_intervals,
        incorrect_intervals,
        len(expected_range),
        len(missing_timestamps)
    ]
})

report.to_csv(
    "reports/data_validation_report.csv",
    index=False
)

print("\nValidation report saved successfully!")

print("\n==========================================")
print("       VALIDATION COMPLETED")
print("==========================================")
