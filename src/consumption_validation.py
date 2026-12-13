
import pandas as pd
import numpy as np
import os

# ==========================================
# SMARTGRID AI - CONSUMPTION VALIDATION
# ==========================================

print("\n==========================================")
print("   SMARTGRID AI - CONSUMPTION VALIDATION")
print("==========================================")

# 1. LOAD DATASET

df = pd.read_csv(
    "data/raw/LD2011_2014.txt",
    sep=";",
    decimal=","
)

df.rename(
    columns={"Unnamed: 0": "timestamp"},
    inplace=True
)

df["timestamp"] = pd.to_datetime(df["timestamp"])

consumer_cols = [
    col for col in df.columns
    if col.startswith("MT_")
]

print("\nDataset loaded successfully!")
print("Total Records:", len(df))
print("Total Consumers:", len(consumer_cols))


# ==========================================
# 2. CHECK EXTREME CONSUMPTION VALUES
# ==========================================

print("\n========== EXTREME VALUE ANALYSIS ==========")

# Calculate total consumption for each timestamp
df["total_consumption"] = df[consumer_cols].sum(axis=1)

# Statistical summary
print("\nTotal Consumption Statistics:")
print(df["total_consumption"].describe())

# Calculate IQR
Q1 = df["total_consumption"].quantile(0.25)
Q3 = df["total_consumption"].quantile(0.75)

IQR = Q3 - Q1

lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

print("\nIQR Analysis:")
print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("Lower Limit:", lower_limit)
print("Upper Limit:", upper_limit)

# Identify statistical outliers
outliers = df[
    (df["total_consumption"] < lower_limit) |
    (df["total_consumption"] > upper_limit)
]

print("\nTotal Statistical Outliers:", len(outliers))

print("\nTop 10 Highest Consumption Records:")

print(
    df.nlargest(10, "total_consumption")[
        ["timestamp", "total_consumption"]
    ].to_string(index=False)
)


# ==========================================
# 3. CONSECUTIVE ZERO READING ANALYSIS
# ==========================================

print("\n========== CONSECUTIVE ZERO ANALYSIS ==========")

zero_analysis = []

for consumer in consumer_cols:

    zero_mask = df[consumer].eq(0)

    # Identify consecutive groups of zero readings
    groups = (~zero_mask).cumsum()

    zero_runs = (
        zero_mask[zero_mask]
        .groupby(groups[zero_mask])
        .sum()
    )

    if len(zero_runs) > 0:

        max_consecutive_zeros = int(zero_runs.max())

    else:

        max_consecutive_zeros = 0

    zero_analysis.append({
        "Consumer": consumer,
        "Total_Zero_Readings": int(zero_mask.sum()),
        "Zero_Percentage": round(zero_mask.mean() * 100, 2),
        "Max_Consecutive_Zeros": max_consecutive_zeros,
        "Max_Zero_Duration_Hours": round(
            max_consecutive_zeros * 15 / 60, 2
        )
    })


zero_df = pd.DataFrame(zero_analysis)

zero_df = zero_df.sort_values(
    "Max_Consecutive_Zeros",
    ascending=False
)

print("\nTop 15 Consumers with Longest Consecutive Zero Periods:")

print(
    zero_df.head(15).to_string(index=False)
)


# ==========================================
# 4. SAVE ANALYSIS RESULTS
# ==========================================

os.makedirs("data/processed", exist_ok=True)
os.makedirs("reports", exist_ok=True)

zero_df.to_csv(
    "data/processed/consecutive_zero_analysis.csv",
    index=False
)

outliers[
    ["timestamp", "total_consumption"]
].to_csv(
    "data/processed/consumption_outliers.csv",
    index=False
)


# ==========================================
# 5. FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("       VALIDATION SUMMARY")
print("==========================================")

print("Consumers Analysed:", len(consumer_cols))

print("Statistical Outliers:", len(outliers))

print(
    "Highest Consecutive Zero Duration:",
    zero_df["Max_Zero_Duration_Hours"].max(),
    "hours"
)

print("\nGenerated Files:")

print("1. data/processed/consecutive_zero_analysis.csv")
print("2. data/processed/consumption_outliers.csv")

print("\nConsumption validation completed!")
