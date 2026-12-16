"""
SmartGrid AI - run the whole pipeline with one command.

    python main.py                 # all steps
    python main.py --from etl      # start at the ETL step (cleaned CSV already exists)
    python main.py --only forecast # run a single step

Steps, in order:
    validate   src/data_validation.py     timestamp checks          -> reports/data_validation_report.csv
    clean      src/data_cleaning.py       cleaning                   -> data/processed/cleaned_electricity_data.csv
    etl        src/etl_pipeline.py        ETL into SQLite            -> database/smartgrid.db
    forecast   src/forecasting.py         day-ahead demand forecast  -> forecast tables, models/, figures
    anomaly    src/anomaly_detection.py   anomaly detection          -> anomaly tables, figures

Then open the dashboard with:  streamlit run app.py

(The exploratory scripts - eda.py, zero_analysis.py, consumer_analysis.py,
investigate_consumer.py, consumption_validation.py, zero_period_investigation.py -
are analysis steps and are not part of the automated pipeline.)
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

STEPS = ["validate", "clean", "etl", "forecast", "anomaly"]


def run_script(name):
    """Older step scripts run top to bottom, so they are started as separate processes."""
    result = subprocess.run([sys.executable, str(ROOT / "src" / name)], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"Step {name} failed.")


def run_step(step):
    if step == "validate":
        run_script("data_validation.py")
    elif step == "clean":
        run_script("data_cleaning.py")
    elif step == "etl":
        import etl_pipeline
        etl_pipeline.run()
    elif step == "forecast":
        import forecasting
        forecasting.run()
    elif step == "anomaly":
        import anomaly_detection
        anomaly_detection.run()


def main():
    parser = argparse.ArgumentParser(description="Run the SmartGrid AI pipeline.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--from", dest="start", choices=STEPS, help="start at this step")
    group.add_argument("--only", choices=STEPS, help="run only this step")
    args = parser.parse_args()

    os.chdir(ROOT)
    if args.only:
        steps = [args.only]
    else:
        steps = STEPS[STEPS.index(args.start):] if args.start else STEPS

    raw = ROOT / "data" / "raw" / "LD2011_2014.txt"
    if any(s in ("validate", "clean") for s in steps) and not raw.exists():
        sys.exit(
            "Raw dataset not found at data/raw/LD2011_2014.txt\n"
            "Download it from https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 "
            "and unzip it into data/raw/."
        )

    start = time.time()
    for step in steps:
        print(f"\n>>> STEP: {step}")
        t = time.time()
        run_step(step)
        print(f">>> {step} finished in {time.time() - t:.1f} s")
    print(f"\nPipeline finished in {time.time() - start:.1f} s.")
    print("Open the dashboard with:  streamlit run app.py")


if __name__ == "__main__":
    main()
