"""
Shared paths and settings for the SmartGrid AI pipeline.

All paths are relative to the project root, so run every script from the
project root folder, for example:  python src/etl_pipeline.py
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data
RAW_DATA_FILE = PROJECT_ROOT / "data" / "raw" / "LD2011_2014.txt"
CLEANED_DATA_FILE = PROJECT_ROOT / "data" / "processed" / "cleaned_electricity_data.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# Database
DATABASE_DIR = PROJECT_ROOT / "database"
DATABASE_FILE = DATABASE_DIR / "smartgrid.db"
SCHEMA_FILE = DATABASE_DIR / "schema.sql"

# Outputs
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

# Dataset facts
# Readings are average kW over each 15-minute interval.
# Energy in kWh for one interval = kW * 0.25 (the dataset notes say "divide by 4").
INTERVALS_PER_HOUR = 4
KW_TO_KWH_15MIN = 0.25

# A timestamp marks the END of its interval: 00:15 covers 00:00-00:15.
INTERVAL_MINUTES = 15

# Forecasting periods (hourly system load)
# 2011 is excluded from training because many consumers were not yet active,
# so the total load in 2011 is not comparable with later years.
TRAIN_START = "2012-01-01"
TRAIN_END = "2014-06-30 23:00"
VALID_START = "2014-07-01"
VALID_END = "2014-09-30 23:00"
TEST_START = "2014-10-01"
TEST_END = "2014-12-31 23:00"

RANDOM_STATE = 42


def ensure_dirs():
    """Create output folders if they do not exist."""
    for folder in (PROCESSED_DIR, DATABASE_DIR, REPORTS_DIR, FIGURES_DIR, MODELS_DIR):
        folder.mkdir(parents=True, exist_ok=True)
