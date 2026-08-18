"""
Central configuration: paths and dataset-specific constants.

Keeping these in one module means notebooks never hard-code a path, so the
project can be cloned anywhere and still run. Every path is derived from the
location of this file, not from the current working directory (a notebook's CWD
is `notebooks/`, a script's is usually the repo root -- deriving from __file__
makes both work identically).
"""

from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"

TRAIN_CSV = RAW_DIR / "train.csv"
FEATURES_CSV = RAW_DIR / "features.csv"
STORES_CSV = RAW_DIR / "stores.csv"

# Output artefacts of the data-prep step
CLEAN_STORE_DEPT_CSV = PROCESSED_DIR / "weekly_sales_clean.csv"   # primary deliverable
CLEAN_STORE_CSV = PROCESSED_DIR / "weekly_sales_store.csv"
CLEAN_COMPANY_CSV = PROCESSED_DIR / "weekly_sales_company.csv"

# Running scoreboard, appended to by every modelling notebook so results from
# different phases stay directly comparable in one table.
RESULTS_CSV = PROJECT_ROOT / "outputs" / "model_results.csv"

for _d in (PROCESSED_DIR, FIGURE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------
# Dataset constants
# --------------------------------------------------------------------------
MARKDOWN_COLS = [f"MarkDown{i}" for i in range(1, 6)]

# Walmart only began tracking promotional markdowns in Nov 2011. Before this
# date the columns are *structurally* absent for every store, not randomly
# missing -- which is why they get a different treatment from CPI/Unemployment.
MARKDOWN_START = pd.Timestamp("2011-11-11")

MACRO_COLS = ["CPI", "Unemployment"]
WEATHER_COLS = ["Temperature", "Fuel_Price"]

# The four holidays Kaggle flags via IsHoliday. Each falls in a distinct month,
# so the month of a flagged week identifies the holiday unambiguously.
HOLIDAY_BY_MONTH = {
    2: "Super Bowl",
    9: "Labor Day",
    11: "Thanksgiving",
    12: "Christmas",
}
HOLIDAY_ORDER = ["Super Bowl", "Labor Day", "Thanksgiving", "Christmas"]

# Sentinel for non-holiday weeks. Deliberately NOT the string "None": pandas lists
# 'None' among its default NA tokens, so a literal "None" written to CSV is read
# back as NaN -- which silently turns a fully-populated column into 391,909 nulls
# on the first round-trip. Any sentinel used in a CSV column must avoid that list.
NO_HOLIDAY = "NoHoliday"

# `Date` is the *week-ending Friday*. Worth remembering: the flagged "Christmas"
# week is the one containing Dec 25, i.e. AFTER the pre-Christmas shopping peak.
# The EDA notebook checks what that does to the seasonal profile.
DATE_COL = "Date"
TARGET_COL = "Weekly_Sales"

# --------------------------------------------------------------------------
# Validation protocol -- fixed here so every notebook splits identically.
# Changing the split in one notebook and not another is the quickest way to
# produce a comparison table whose rows are not actually comparable.
# --------------------------------------------------------------------------
TEST_WEEKS = 12        # hold out the final 12 weeks
SEASON_LENGTH = 52     # weeks per year: the seasonal period established in notebook 01
HOLIDAY_WEIGHT = 5.0   # the Kaggle WMAE weight on holiday weeks
