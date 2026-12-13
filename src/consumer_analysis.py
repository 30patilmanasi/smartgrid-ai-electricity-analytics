
import pandas as pd

# Load dataset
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

results = []

for consumer in consumer_cols:

    active_data = df[df[consumer] > 0]

    if not active_data.empty:

        results.append({
            "Consumer": consumer,
            "First_Active": active_data["timestamp"].min(),
            "Last_Active": active_data["timestamp"].max(),
            "Zero_Percentage": round(
                (df[consumer] == 0).mean() * 100, 2
            ),
            "Non_Zero_Readings": len(active_data)
        })

# Create consumer analysis table
result_df = pd.DataFrame(results)

# Sort by first active date
result_df = result_df.sort_values("First_Active")

print("\n===== CONSUMER ACTIVITY ANALYSIS =====")
print(result_df.to_string(index=False))

# Save results
result_df.to_csv(
    "data/processed/consumer_activity_analysis.csv",
    index=False
)

print("\nAnalysis saved successfully!")
