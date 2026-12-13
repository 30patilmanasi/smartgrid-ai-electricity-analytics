
import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# 1. LOAD ELECTRICITY DATASET
# ==========================================

file_path = "data/raw/LD2011_2014.txt"

df = pd.read_csv(
    file_path,
    sep=";",
    decimal=","
)

print("\n==========================================")
print("       SMARTGRID AI - ZERO ANALYSIS")
print("==========================================")

print("\nDataset loaded successfully!")

# ==========================================
# 2. IDENTIFY CONSUMER COLUMNS
# ==========================================

consumer_cols = [
    col for col in df.columns
    if col.startswith("MT_")
]

print("\nTotal Consumers:", len(consumer_cols))

# ==========================================
# 3. CALCULATE ZERO READINGS
# ==========================================

zero_counts = (df[consumer_cols] == 0).sum()

zero_percentages = (
    zero_counts / len(df) * 100
).sort_values(ascending=False)

print("\n===== TOP 15 CONSUMERS BY ZERO READINGS =====")

print(zero_percentages.head(15).round(2))

# ==========================================
# 4. CALCULATE OVERALL ZERO PERCENTAGE
# ==========================================

total_readings = len(df) * len(consumer_cols)

total_zeros = (df[consumer_cols] == 0).sum().sum()

overall_zero_percentage = (
    total_zeros / total_readings
) * 100

print("\nTotal Readings:", total_readings)
print("Total Zero Readings:", total_zeros)

print(
    "Overall Zero Percentage:",
    round(overall_zero_percentage, 2),
    "%"
)

# ==========================================
# 5. CREATE OUTPUT DIRECTORY
# ==========================================

os.makedirs("reports/figures", exist_ok=True)

# ==========================================
# 6. TOP 20 CONSUMERS BAR CHART
# ==========================================

top_20 = zero_percentages.head(20)

plt.figure(figsize=(12, 7))

top_20.sort_values().plot(
    kind="barh",
    edgecolor="black"
)

plt.title(
    "Top 20 Consumers with Highest Zero Readings",
    fontsize=15
)

plt.xlabel("Zero Readings (%)")
plt.ylabel("Consumer")

plt.grid(
    axis="x",
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

plt.savefig(
    "reports/figures/top_20_zero_consumers.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nTop 20 consumer chart saved successfully!")

plt.show()
plt.close()

# ==========================================
# 7. ZERO READING DISTRIBUTION HISTOGRAM
# ==========================================

plt.figure(figsize=(10, 5))

plt.hist(
    zero_percentages,
    bins=20,
    edgecolor="black"
)

plt.title(
    "Distribution of Zero Readings Across Consumers",
    fontsize=14
)

plt.xlabel("Zero Readings (%)")
plt.ylabel("Number of Consumers")

plt.grid(
    axis="y",
    linestyle="--",
    alpha=0.5
)

plt.tight_layout()

plt.savefig(
    "reports/figures/zero_reading_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

print("Zero reading distribution chart saved successfully!")

plt.show()
plt.close()

# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("       ZERO ANALYSIS COMPLETED")
print("==========================================")

print("Consumers Analysed:", len(consumer_cols))

print(
    "Overall Zero Readings:",
    round(overall_zero_percentage, 2),
    "%"
)

print("\nGenerated Files:")

print("1. reports/figures/top_20_zero_consumers.png")
print("2. reports/figures/zero_reading_distribution.png")

print("\nAnalysis completed successfully!")
