
import pandas as pd
import os

# Dataset location
file_path = "data/raw/LD2011_2014.txt"

print("=" * 50)
print("       SMARTGRID AI - DATA LOADING")
print("=" * 50)

# Check whether dataset exists
if not os.path.exists(file_path):
    print("Dataset not found! Check the file location.")
else:
    # Load dataset
    df = pd.read_csv(
        file_path,
        sep=";",
        decimal=","
    )

    print("\nDataset loaded successfully!")

    # Dataset dimensions
    print("\nDataset Shape:", df.shape)

    # First five records
    print("\nFirst 5 Rows:")
    print(df.head())

    # Column information
    print("\nDataset Information:")
    df.info()

    # Missing values
    print("\nTotal Missing Values:")
    print(df.isnull().sum().sum())

    # Save a basic dataset summary
    print("\nNumber of Consumers:", df.shape[1] - 1)
    print("Number of Records:", df.shape[0])
