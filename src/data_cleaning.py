
import pandas as pd
import numpy as np
import os

print("\n==========================================")
print("       SMARTGRID AI - DATA CLEANING")
print("==========================================")

# 1. LOAD RAW DATASET

df = pd.read_csv(
    "data/raw/LD2011_2014.txt",
    sep=";",
    decimal=","
)

df.rename(columns={"Unnamed: 0": "timestamp"}, inplace=True)
df["timestamp"] = pd.to_datetime(df["timestamp"])

consumer_cols = [
    col for col in df.columns if col.startswith("MT_")
]

print("\nRaw dataset loaded successfully!")
print("Records:", len(df))
print("Consumers:", len(consumer_cols))


# 2. CHECK DATA QUALITY BEFORE CLEANING

print("\n========== BEFORE CLEANING ==========")

missing_before = int(df[consumer_cols].isnull().sum().sum())
negative_before = int((df[consumer_cols] < 0).sum().sum())
zero_before = int((df[consumer_cols] == 0).sum().sum())
duplicate_before = int(df["timestamp"].duplicated().sum())

print("Missing values:", missing_before)
print("Negative readings:", negative_before)
print("Zero readings:", zero_before)
print("Duplicate timestamps:", duplicate_before)


# 3. HANDLE INVALID VALUES

# Convert consumer readings to numeric values.
# Invalid text values, if any, become NaN.
for col in consumer_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Replace infinite values with NaN.
df[consumer_cols] = df[consumer_cols].replace(
    [np.inf, -np.inf],
    np.nan
)

# Negative consumption readings are treated as invalid.
# Preserve a count before replacing them.
negative_mask = df[consumer_cols] < 0
negative_count = int(negative_mask.sum().sum())

df[consumer_cols] = df[consumer_cols].mask(negative_mask)


# 4. HANDLE DUPLICATE TIMESTAMPS

df = df.sort_values("timestamp")

df = df.drop_duplicates(
    subset=["timestamp"],
    keep="first"
).reset_index(drop=True)


# 5. PRESERVE ZERO READINGS

# Zero readings are not automatically replaced.
# They may represent genuine zero consumption or inactive meters.

zero_after = int((df[consumer_cols] == 0).sum().sum())


# 6. CALCULATE TOTAL CONSUMPTION

df["total_consumption"] = df[consumer_cols].sum(
    axis=1,
    min_count=1
)


# 7. FLAG AGGREGATE STATISTICAL OUTLIERS

Q1 = df["total_consumption"].quantile(0.25)
Q3 = df["total_consumption"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

df["outlier_flag"] = (
    (df["total_consumption"] < lower_limit) |
    (df["total_consumption"] > upper_limit)
)

outlier_count = int(df["outlier_flag"].sum())


# 8. CHECK DATA QUALITY AFTER CLEANING

missing_after = int(df[consumer_cols].isnull().sum().sum())
negative_after = int((df[consumer_cols] < 0).sum().sum())
duplicate_after = int(df["timestamp"].duplicated().sum())

print("\n========== AFTER CLEANING ==========")

print("Missing values:", missing_after)
print("Negative readings:", negative_after)
print("Zero readings preserved:", zero_after)
print("Duplicate timestamps:", duplicate_after)
print("Negative readings handled:", negative_count)
print("Statistical outliers flagged:", outlier_count)


# 9. SAVE CLEANED DATASET AND QUALITY REPORT

os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/cleaned_electricity_data.csv",
    index=False
)

quality_report = pd.DataFrame({
    "Metric": [
        "Total Records After Cleaning",
        "Total Consumers",
        "Missing Values Before Cleaning",
        "Missing Values After Cleaning",
        "Negative Readings Before Cleaning",
        "Negative Readings Handled",
        "Zero Readings Preserved",
        "Duplicate Timestamps Before Cleaning",
        "Duplicate Timestamps After Cleaning",
        "Aggregate Statistical Outliers Flagged"
    ],
    "Value": [
        len(df),
        len(consumer_cols),
        missing_before,
        missing_after,
        negative_before,
        negative_count,
        zero_after,
        duplicate_before,
        duplicate_after,
        outlier_count
    ]
})

quality_report.to_csv(
    "reports/data_cleaning_report.csv",
    index=False
)

print("\nGenerated Files:")
print("1. data/processed/cleaned_electricity_data.csv")
print("2. reports/data_cleaning_report.csv")

print("\nData cleaning completed successfully!")
