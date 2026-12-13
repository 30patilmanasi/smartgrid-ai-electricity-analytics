
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load dataset
file_path = "data/raw/LD2011_2014.txt"

df = pd.read_csv(
    file_path,
    sep=";",
    decimal=","
)

# Rename timestamp column
df.rename(columns={"Unnamed: 0": "timestamp"}, inplace=True)

# Convert timestamp to datetime
df["timestamp"] = pd.to_datetime(df["timestamp"])

# Identify consumer columns
consumer_cols = [col for col in df.columns if col.startswith("MT_")]

# Calculate total consumption across consumers
df["total_consumption"] = df[consumer_cols].sum(axis=1)

# Basic statistics
print("\n========== SMARTGRID AI - EDA ==========")

print("\nDataset Information:")
print("Total Records:", len(df))
print("Total Consumers:", len(consumer_cols))

print("\nConsumption Statistics:")
print(df["total_consumption"].describe())

# Check duplicate timestamps
print("\nDuplicate Timestamps:",
      df["timestamp"].duplicated().sum())

# Check duplicate complete rows
print("\nDuplicate Rows:", df.duplicated().sum())

# Check zero consumption readings
print("\nTotal Zero Readings:",
      (df[consumer_cols] == 0).sum().sum())


# Zero readings by consumer
zero_counts = (df[consumer_cols] == 0).sum()

zero_percentage = (
    zero_counts / len(df) * 100
).sort_values(ascending=False)

print("\nTop 10 Consumers with Highest Zero Readings:")

print(zero_percentage.head(10))

# Overall zero percentage
total_readings = len(df) * len(consumer_cols)

total_zeros = (df[consumer_cols] == 0).sum().sum()

zero_percent = (total_zeros / total_readings) * 100

print("\nOverall Zero Percentage:", round(zero_percent, 2), "%")


# Check negative consumption readings
print("\nTotal Negative Readings:",
      (df[consumer_cols] < 0).sum().sum())

# Daily average consumption
daily = df.set_index("timestamp")["total_consumption"].resample("D").mean()

# Create output folder
os.makedirs("reports/figures", exist_ok=True)

# Plot daily consumption
plt.figure(figsize=(14, 5))
plt.plot(daily.index, daily.values)
plt.title("Daily Average Electricity Consumption")
plt.xlabel("Date")
plt.ylabel("Total Consumption (kW)")
plt.grid(True)
plt.tight_layout()

plt.savefig("reports/figures/daily_consumption.png")
plt.show()

print("\nDaily consumption chart saved successfully!")


# ==========================================
# INVESTIGATE CONSUMER MT_178
# ==========================================

consumer = "MT_178"

print("\n========== CONSUMER ANALYSIS ==========")

print("\nConsumer:", consumer)

print("\nConsumption Statistics:")
print(df[consumer].describe())

print("\nNon-zero Readings:")
print((df[consumer] > 0).sum())

print("\nZero Readings:")
print((df[consumer] == 0).sum())

# Plot consumer consumption over time
plt.figure(figsize=(14, 5))

plt.plot(
    df["timestamp"],
    df[consumer],
    linewidth=0.5
)

plt.title(f"Electricity Consumption Pattern - {consumer}")
plt.xlabel("Date")
plt.ylabel("Consumption (kW)")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "reports/figures/consumer_MT_178.png"
)

plt.show()


# ==========================================
# INVESTIGATE CONSUMER ACTIVE PERIOD
# ==========================================

# Select non-zero readings
active_data = df[df[consumer] > 0]

print("\n========== ACTIVE PERIOD ANALYSIS ==========")

if not active_data.empty:

    first_active = active_data["timestamp"].min()
    last_active = active_data["timestamp"].max()

    print("First Non-Zero Reading:", first_active)
    print("Last Non-Zero Reading:", last_active)

    print("Total Active Records:", len(active_data))

    # Calculate zero and non-zero percentages
    zero_percentage = (
        (df[consumer] == 0).sum() / len(df)
    ) * 100

    nonzero_percentage = (
        (df[consumer] > 0).sum() / len(df)
    ) * 100

    print("Zero Percentage:", round(zero_percentage, 2), "%")
    print("Non-Zero Percentage:", round(nonzero_percentage, 2), "%")

else:
    print("No non-zero readings found.")
