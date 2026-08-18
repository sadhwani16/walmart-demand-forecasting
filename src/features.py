"""
Feature engineering for the store-department ML models.

THE CORRECTNESS PROBLEM THIS MODULE EXISTS TO SOLVE
---------------------------------------------------
The obvious way to build a lag feature is:

    df.groupby(["Store", "Dept"])["Weekly_Sales"].shift(1)

and it is **wrong wherever a series has an interior gap**. `shift(1)` moves by
*row position within the group*, not by time, so if a series skips a week the
shift pulls the value from two (or ten) weeks earlier and labels it "last week".

Measured on this dataset rather than assumed:

    series with >= 1 interior gap        605 of 3,331  (18.2%)
    total interior missing weeks         27,667
    rows immediately after such a gap    5,447         (1.29% of all rows)

So a positional shift corrupts `sales_lag_1` on ~1.3% of rows, and proportionally
more of the longer lags and rolling windows, since those span more weeks and so
have more chances to straddle a gap. Most series are merely *truncated* (they
start late or end early but are contiguous in between), which is why the effect
is a slice of the data rather than all of it.

Worse, the damage is invisible: no error, no NaN, just a feature that is subtly
wrong for the 18% of series with gaps — exactly the series a model finds hardest.

The fix is to **reindex every series onto the complete weekly grid first**
(`build_panel`). Missing weeks become explicit NaN rows, positional shifts become
equivalent to date shifts, and a lag that genuinely does not exist stays NaN
instead of quietly taking a wrong value.

THE OTHER RULE: EVERY FEATURE LOOKS BACKWARDS ONLY
--------------------------------------------------
Rolling statistics are computed as `.shift(1).rolling(w)`, never `.rolling(w)`.
Without the shift, `roll_mean_4` at week t includes week t's own sales — the
target is inside the feature, and a tree ensemble will find it instantly. This is
the single most common leak in time-series ML, and it produces validation scores
that look superb and collapse in production.

Note that these features are all functions of the past *only*, so they can be
computed once on the full panel and then split by date. That is safe precisely
because no feature at time t uses information after t. It would NOT be safe for
anything fitted across rows (target encodings, scalers, imputation by column
mean) — those must be fitted inside each training fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MARKDOWN_COLS

# Lags requested for the ML phase, plus 52. Notebook 01 measured lag 52 as the
# strongest autocorrelation in the series (+0.479, above lag 1's +0.337) and
# notebook 03's SARIMA put almost all its weight there (ar.S.L52 = 0.836), so
# omitting it would discard the best-evidenced signal in the project.
LAGS = [1, 2, 4, 8, 52]
ROLL_WINDOWS = [4, 8]

CALENDAR_FEATURES = ["WeekOfYear", "Month", "IsHoliday", "Is_Peak_Season"]
STORE_FEATURES = ["Size", "Type_code"]
MACRO_FEATURES = ["CPI", "Unemployment", "Fuel_Price", "Temperature"]
MARKDOWN_FEATURES = MARKDOWN_COLS + ["MarkDown_Total", "MarkDown_Reported"]
ID_FEATURES = ["Store", "Dept"]

# Type is ordered by store size (A largest, C smallest -- verified in notebook 01),
# so an ordinal code carries real information and costs 1 column instead of 3.
TYPE_CODES = {"C": 0, "B": 1, "A": 2}


def build_panel(sd: pd.DataFrame) -> pd.DataFrame:
    """
    Reindex the store-department data onto the complete (Store, Dept) x Date grid.

    Returns a frame with one row per series per week in the overall date range.
    Weeks where a series reported nothing get NaN `Weekly_Sales` and are excluded
    from training later -- but they correctly *occupy* their slot, so lags and
    rolling windows count weeks rather than rows.
    """
    dates = pd.Index(sorted(sd["Date"].unique()), name="Date")
    keys = sd[["Store", "Dept"]].drop_duplicates().sort_values(["Store", "Dept"])

    full = (keys.merge(pd.DataFrame({"Date": dates}), how="cross")
                .sort_values(["Store", "Dept", "Date"], kind="stable"))

    panel = full.merge(sd, on=["Store", "Dept", "Date"], how="left")

    n_real = sd.shape[0]
    n_filler = panel.shape[0] - n_real
    panel.attrs["n_real"] = n_real
    panel.attrs["n_filler"] = n_filler
    return panel.reset_index(drop=True)


def add_lag_features(
    panel: pd.DataFrame,
    lags: list[int] = LAGS,
    roll_windows: list[int] = ROLL_WINDOWS,
    min_periods: int = 2,
) -> pd.DataFrame:
    """
    Add lag and rolling features, computed per series on the complete grid.

    `min_periods=2` lets a rolling window produce a value from partial history
    rather than requiring the window to be full. That trades some strictness for
    coverage; rows whose `sales_lag_1` is missing are dropped from training
    anyway, so the partial windows that survive always have at least the previous
    week plus one more.
    """
    df = panel.sort_values(["Store", "Dept", "Date"], kind="stable").copy()
    grp = df.groupby(["Store", "Dept"], observed=True)["Weekly_Sales"]

    for lag in lags:
        df[f"sales_lag_{lag}"] = grp.shift(lag)

    # shift(1) BEFORE rolling: the window must end at t-1, never include week t.
    shifted = grp.shift(1)
    for w in roll_windows:
        roll = shifted.groupby([df["Store"], df["Dept"]], observed=True).rolling(
            w, min_periods=min_periods
        )
        df[f"roll_mean_{w}"] = roll.mean().reset_index(level=[0, 1], drop=True)
        df[f"roll_std_{w}"] = roll.std().reset_index(level=[0, 1], drop=True)

    # Momentum: how the recent level compares with the longer one. Cheap, and it
    # gives a tree a single split point for "trending up vs down".
    df["roll_ratio_4_8"] = df["roll_mean_4"] / df["roll_mean_8"].replace(0, np.nan)
    df["lag_1_vs_roll_4"] = df["sales_lag_1"] - df["roll_mean_4"]

    return df


def add_static_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill the store/calendar/macro columns for filler rows and encode Type.

    Filler rows (weeks a series did not report) arrive with NaN for every column
    that came from the merge, including store attributes and macro series that
    are genuinely known for that week. Those are recoverable: store attributes are
    constant per store, and macro/calendar values are constant per (Store, Date).
    """
    df = df.copy()

    # Store attributes: constant within a store.
    for col in ("Size", "Type"):
        df[col] = df.groupby("Store", observed=True)[col].transform(
            lambda s: s.ffill().bfill()
        )
    df["Type_code"] = df["Type"].map(TYPE_CODES).astype("float32")

    # Calendar features are pure functions of the date -- recompute, don't impute.
    d = df["Date"].dt
    df["WeekOfYear"] = d.isocalendar().week.to_numpy().astype("int16")
    df["Month"] = d.month.astype("int8")
    df["Is_Peak_Season"] = df["WeekOfYear"].between(47, 52).astype("int8")

    # IsHoliday and the macro/markdown block are constant within a (Store, Date);
    # for filler rows take the value from any other store on the same date.
    df["IsHoliday"] = (
        df.groupby("Date", observed=True)["IsHoliday"]
        .transform(lambda s: s.ffill().bfill())
        .fillna(False)
        .astype("int8")
    )
    for col in MACRO_FEATURES + MARKDOWN_FEATURES:
        df[col] = df.groupby(["Store", "Date"], observed=True)[col].transform(
            lambda s: s.ffill().bfill()
        )
        df[col] = df.groupby("Store", observed=True)[col].transform(
            lambda s: s.ffill().bfill()
        )

    return df


# Sentinel used in place of NaN in the model matrix. Chosen far below any real
# value in this data (sales, CPI, markdowns are all >> -1e8) so a tree can isolate
# "missing" with a single split at x < NA_SENTINEL/2.
NA_SENTINEL = -9.99e8


def fill_sentinel(X: pd.DataFrame) -> pd.DataFrame:
    """
    Replace NaN with an out-of-range sentinel.

    Why not just pass NaN through? Both RandomForest (sklearn >= 1.4) and XGBoost
    handle NaN natively, and either would work. Two reasons for the sentinel:

    1. FAIRNESS. XGBoost's native handling learns a default branch direction per
       split; sklearn's is a different algorithm. Feeding the two models
       *identical* matrices keeps the comparison about the learners rather than
       about their missing-value strategies.
    2. SPEED. sklearn's NaN-aware splitter evaluates extra candidate splits at
       every node, which is a large cost on 380k rows x 30 features.

    For a tree the encoding is expressively equivalent: a single split isolates
    the sentinel group exactly as a native NaN branch would. It would NOT be
    equivalent for a linear model or a distance-based one, where -9.99e8 would
    dominate the fit -- this helper is specific to tree ensembles.
    """
    return X.fillna(NA_SENTINEL)


def feature_columns(include_lag_52: bool = True) -> list[str]:
    """The model's feature list, in a fixed order so importances stay alignable."""
    lag_cols = [f"sales_lag_{l}" for l in LAGS if include_lag_52 or l != 52]
    roll_cols = [f"roll_{stat}_{w}" for w in ROLL_WINDOWS for stat in ("mean", "std")]
    return (
        lag_cols
        + roll_cols
        + ["roll_ratio_4_8", "lag_1_vs_roll_4"]
        + CALENDAR_FEATURES
        + STORE_FEATURES
        + MACRO_FEATURES
        + MARKDOWN_FEATURES
        + ID_FEATURES
    )


def build_features(sd: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Full feature pipeline: panel -> lags/rollings -> static fills.

    Returns every panel row (including filler weeks). Callers drop rows with a
    missing target or missing `sales_lag_1` at training time -- doing it here
    would prevent later rows from using those weeks in their own lag windows.
    """
    panel = build_panel(sd)
    if verbose:
        print(f"panel: {len(panel):,} rows "
              f"({panel.attrs['n_real']:,} real + {panel.attrs['n_filler']:,} filler weeks)")

    df = add_lag_features(panel)
    df = add_static_features(df)

    if verbose:
        cols = feature_columns()
        print(f"features: {len(cols)}")
        miss = df[cols].isna().mean().sort_values(ascending=False)
        top = miss[miss > 0]
        if len(top):
            print("columns with missing values (expected for lags at series starts):")
            print((top * 100).round(1).head(10).to_string())
    return df
