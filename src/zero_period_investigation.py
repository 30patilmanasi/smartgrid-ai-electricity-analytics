
import pandas as pd
import os

print("\n==========================================")
print("   ZERO PERIOD INVESTIGATION")
print("==========================================")

# 1. Load dataset
df = pd.read_csv(
    "data/raw/LD2011_2014.txt",
    sep=";",
    decimal=","
)

df.rename(columns={"Unnamed: 0": "timestamp"}, inplace=True)
df["timestamp"] = pd.to_datetime(df["timestamp"])

consumer_cols = [col for col in df.columns if col.startswith("MT_")]

# 2. Select 10 consumers with highest zero percentages
zero_percentages = (df[consumer_cols].eq(0).mean() * 100)
top_consumers = zero_percentages.sort_values(ascending=False).head(10)

print("\nConsumers selected for investigation:")
print(top_consumers.round(2))

# 3. Find start and end of each consecutive zero period
all_zero_periods = []

for consumer in top_consumers.index:

    zero_mask = df[consumer].eq(0)
    groups = (~zero_mask).cumsum()

    zero_rows = df.loc[zero_mask, ["timestamp"]].copy()
    zero_rows["group"] = groups[zero_mask]

    periods = zero_rows.groupby("group").agg(
        Start_Date=("timestamp", "min"),
        End_Date=("timestamp", "max"),
        Consecutive_Zero_Intervals=("timestamp", "count")
    ).reset_index(drop=True)

    periods["Consumer"] = consumer
    periods["Duration_Hours"] = (
        periods["Consecutive_Zero_Intervals"] * 15 / 60
    )

    all_zero_periods.append(periods)

# 4. Combine results
result = pd.concat(all_zero_periods, ignore_index=True)

result = result[
    [
        "Consumer",
        "Start_Date",
        "End_Date",
        "Consecutive_Zero_Intervals",
        "Duration_Hours"
    ]
]

result = result.sort_values(
    "Consecutive_Zero_Intervals",
    ascending=False
)

print("\n========== LONGEST ZERO PERIODS ==========")
print(result.head(20).to_string(index=False))

# 5. Save report
os.makedirs("data/processed", exist_ok=True)

result.to_csv(
    "data/processed/zero_period_details.csv",
    index=False
)

print("\nReport saved:")
print("data/processed/zero_period_details.csv")

print("\nZero period investigation completed!")
