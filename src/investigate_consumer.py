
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

# Investigate MT_178
consumer = "MT_178"

active_data = df[df[consumer] > 0]

print("\n===== MT_178 ACTIVE PERIOD ANALYSIS =====")

print("First non-zero reading:",
      active_data["timestamp"].min())

print("Last non-zero reading:",
      active_data["timestamp"].max())

print("Total active records:", len(active_data))

print("Zero readings:", (df[consumer] == 0).sum())

print("Non-zero readings:", (df[consumer] > 0).sum())
