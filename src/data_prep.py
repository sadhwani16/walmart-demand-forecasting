"""
Data preparation for the Walmart store-sales forecasting project.

Run as a script to regenerate every processed artefact:

    python -m src.data_prep

WHAT THIS MODULE DOES
---------------------
1. Loads train.csv / features.csv / stores.csv
2. Merges them into one tidy frame at (Store, Dept, Date) grain
3. Imputes missing feature values -- with a *different* strategy per column
   group, because the columns are missing for genuinely different reasons
4. Adds calendar + holiday-name features
5. Emits three aligned weekly series: store-department, store, and company

THE MISSING-DATA DECISION (read this -- it is the main judgement call here)
--------------------------------------------------------------------------
It is tempting to reach for a single blanket rule ("forward-fill everything").
That would be wrong here, because the two problem column groups are missing for
opposite reasons. What the raw data actually shows:

  MarkDown1-5   ~4,100-4,800 nulls inside the training window.
                The first non-null value in the entire file is 2011-11-11 for
                all five columns simultaneously. So markdowns are MISSING BY
                DESIGN: Walmart simply did not report promotional markdowns
                before Nov 2011.
                -> Forward-fill is impossible and meaningless: these are
                   *leading* nulls, there is nothing earlier to carry forward,
                   and a store-level median would fabricate promotions that
                   provably did not exist in the record.
                -> CHOSEN: fill with 0.0 and add an explicit
                   `MarkDown_Reported` flag.
                   Rationale: 0 is the semantically correct value ("no markdown
                   dollars recorded this week"), and the flag lets a model learn
                   "pre-Nov-2011 zeros mean untracked" separately from
                   "post-Nov-2011 zeros mean no promotion ran". Without the flag
                   a model would read the regime change as a real collapse in
                   promotional activity.
                -> Residual nulls AFTER Nov 2011 are also filled with 0: in that
                   period a null means that particular markdown event was not
                   running that week, which genuinely is zero dollars.

  CPI,          585 nulls in the FULL file -- but ZERO nulls inside the
  Unemployment  training window (2010-02-05 .. 2012-10-26). The nulls sit
                entirely in 2013-05-03 .. 2013-07-26, i.e. the tail of the
                Kaggle *test* period.
                -> CHOSEN: forward-fill within each store, chronologically,
                   then fall back to the store-level median for any leading gap.
                   Rationale: both are slow-moving regional macro series that
                   persist week to week, so last-known-value is the honest
                   estimate; a store-level median would flatten the trend and
                   leak information backwards from the future. The store-level
                   median is the fallback only because a *leading* null has no
                   prior value to carry, and a store's own median is far closer
                   than a global one (CPI levels differ substantially by region).
                -> Honest caveat: on the training window this imputation is a
                   NO-OP, because nothing is missing there. It is implemented
                   anyway so the same pipeline can extend over the test period
                   without silently producing NaNs.

  Temperature,  complete -- no imputation needed.
  Fuel_Price

Nothing is dropped and no row count changes: imputation here only fills, never
deletes, so the 421,570 training rows survive intact.
"""

from __future__ import annotations

import pandas as pd

from src.config import (
    CLEAN_COMPANY_CSV,
    CLEAN_STORE_CSV,
    CLEAN_STORE_DEPT_CSV,
    FEATURES_CSV,
    HOLIDAY_BY_MONTH,
    MACRO_COLS,
    MARKDOWN_COLS,
    MARKDOWN_START,
    NO_HOLIDAY,
    STORES_CSV,
    TRAIN_CSV,
)

# --------------------------------------------------------------------------
# 1. Load
# --------------------------------------------------------------------------


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the three raw CSVs with correct dtypes."""
    train = pd.read_csv(TRAIN_CSV, parse_dates=["Date"])
    features = pd.read_csv(FEATURES_CSV, parse_dates=["Date"])
    stores = pd.read_csv(STORES_CSV)

    # Kaggle writes booleans as TRUE/FALSE strings; pandas reads them as bool
    # already, but pin the dtype so a future pandas change can't silently turn
    # IsHoliday into an object column and break the merge key.
    for df in (train, features):
        df["IsHoliday"] = df["IsHoliday"].astype(bool)

    return train, features, stores


# --------------------------------------------------------------------------
# 2. Merge
# --------------------------------------------------------------------------


def merge_all(train: pd.DataFrame, features: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """
    Join the three tables into one frame at (Store, Dept, Date) grain.

    Join keys:
      train x features  ->  Store, Date, IsHoliday
      result x stores    ->  Store

    Why include IsHoliday in the first join key? Both tables carry the column,
    so joining on Store+Date alone would produce IsHoliday_x / IsHoliday_y and
    force a cleanup step. Including it is only safe if the two columns never
    disagree -- verified below, and asserted so the assumption is enforced
    rather than assumed.
    """
    # Enforce the assumption that makes IsHoliday a safe join key.
    check = train.merge(
        features[["Store", "Date", "IsHoliday"]],
        on=["Store", "Date"],
        how="left",
        suffixes=("", "_feat"),
    )
    mismatches = int((check["IsHoliday"] != check["IsHoliday_feat"]).sum())
    assert mismatches == 0, f"IsHoliday disagrees between train and features in {mismatches} rows"

    n_before = len(train)

    df = train.merge(features, on=["Store", "Date", "IsHoliday"], how="left")
    df = df.merge(stores, on="Store", how="left")

    # A left join must not change the row count. If it does, a key is duplicated
    # somewhere and every downstream aggregate would be silently inflated.
    assert len(df) == n_before, f"merge changed row count: {n_before} -> {len(df)}"
    assert df["Type"].notna().all(), "some stores missing from stores.csv"
    assert df["Temperature"].notna().all(), "some (Store, Date) rows missing from features.csv"

    return df


# --------------------------------------------------------------------------
# 3. Impute -- see the module docstring for the full reasoning
# --------------------------------------------------------------------------


def impute_features(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Fill missing feature values using a per-column-group strategy.

    markdowns  -> 0.0 + a `MarkDown_Reported` regime flag  (missing by design)
    macro      -> store-level forward-fill, then store median (missing at the
                  tail of the test period only)
    """
    df = df.copy()
    before = df[MARKDOWN_COLS + MACRO_COLS].isna().sum()

    # -- markdowns -------------------------------------------------------
    # The flag must be computed from the DATE, not from nullness: after
    # Nov 2011 a null legitimately means "this promo did not run", which is a
    # reported zero, not an unreported week.
    df["MarkDown_Reported"] = (df["Date"] >= MARKDOWN_START).astype("int8")
    df[MARKDOWN_COLS] = df[MARKDOWN_COLS].fillna(0.0)

    # Total promotional dollars -- markdowns 1-5 are separate promo events, so
    # their sum is the store's overall weekly promo intensity. Useful as a single
    # feature and much less sparse than any individual column.
    df["MarkDown_Total"] = df[MARKDOWN_COLS].sum(axis=1)

    # -- macro (CPI, Unemployment) --------------------------------------
    # Sort chronologically first: forward-fill is only meaningful in time order.
    df = df.sort_values(["Store", "Date"], kind="stable")
    df[MACRO_COLS] = df.groupby("Store", observed=True)[MACRO_COLS].ffill()
    # Fallback for a leading gap (none in this dataset, but the pipeline must
    # never emit NaN). transform keeps the per-store alignment.
    for col in MACRO_COLS:
        store_median = df.groupby("Store", observed=True)[col].transform("median")
        df[col] = df[col].fillna(store_median)

    if verbose:
        after = df[MARKDOWN_COLS + MACRO_COLS].isna().sum()
        report = pd.DataFrame({"nulls_before": before, "nulls_after": after})
        report["strategy"] = ["fill 0 + regime flag"] * len(MARKDOWN_COLS) + [
            "store ffill -> store median"
        ] * len(MACRO_COLS)
        print("Imputation summary")
        print(report.to_string())

    assert df[MARKDOWN_COLS + MACRO_COLS].notna().all().all(), "imputation left NaNs behind"
    return df


# --------------------------------------------------------------------------
# 4. Calendar / holiday features
# --------------------------------------------------------------------------


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive time features and name the four flagged holidays.

    `Date` is the week-ending Friday. WeekOfYear uses the ISO calendar, which is
    the right choice for weekly retail data: it keeps a fixed 7-day cadence, so
    "week 47" lines up across years -- unlike day-of-month, which drifts.
    """
    df = df.copy()
    d = df["Date"].dt

    df["Year"] = d.year.astype("int16")
    df["Month"] = d.month.astype("int8")
    df["WeekOfYear"] = d.isocalendar().week.to_numpy().astype("int8")
    df["DayOfYear"] = d.dayofyear.astype("int16")

    # Name the holiday only on flagged weeks; every other week gets the NO_HOLIDAY
    # sentinel. Each of the four holidays falls in a distinct month, so month
    # identifies them unambiguously among flagged weeks.
    # NB: the sentinel must not be the string "None" -- pandas treats 'None' as a
    # default NA token, so it would round-trip through CSV as NaN. See config.
    df["Holiday_Name"] = (
        df["Month"].map(HOLIDAY_BY_MONTH).where(df["IsHoliday"], other=NO_HOLIDAY).astype("object")
    )
    df["Holiday_Name"] = df["Holiday_Name"].fillna(NO_HOLIDAY)

    # Weeks 47-52 are the Thanksgiving -> Christmas trading peak. IsHoliday only
    # flags 2 of those ~6 weeks, so it badly under-describes the season; this
    # gives the model the whole window.
    df["Is_Peak_Season"] = df["WeekOfYear"].between(47, 52).astype("int8")

    return df


# --------------------------------------------------------------------------
# 5. Aggregation to the three series
# --------------------------------------------------------------------------

# How each feature aggregates when rolling stores up. Dollar amounts add;
# rates and indices average.
_SUM_COLS = MARKDOWN_COLS + ["MarkDown_Total"]
_MEAN_COLS = ["Temperature", "Fuel_Price"] + MACRO_COLS


def build_store_dept_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    The store-department weekly series -- the real business granularity.

    train.csv is already unique on (Store, Dept, Date), so this is a validation
    and column-ordering step rather than a groupby. Verified: 0 duplicates.
    """
    dupes = int(df.duplicated(["Store", "Dept", "Date"]).sum())
    assert dupes == 0, f"{dupes} duplicate (Store, Dept, Date) rows"

    cols = [
        "Store", "Dept", "Date", "Weekly_Sales",
        "IsHoliday", "Holiday_Name", "Is_Peak_Season",
        "Type", "Size",
        "Temperature", "Fuel_Price", "CPI", "Unemployment",
        *MARKDOWN_COLS, "MarkDown_Total", "MarkDown_Reported",
        "Year", "Month", "WeekOfYear", "DayOfYear",
    ]
    return df[cols].sort_values(["Store", "Dept", "Date"], kind="stable").reset_index(drop=True)


def build_store_series(df: pd.DataFrame) -> pd.DataFrame:
    """
    Store-week totals: sum sales over departments, keep the store's own features.

    Store-level features (CPI, Temperature, markdowns...) are constant within a
    (Store, Date) group -- they came from features.csv, which is at that grain --
    so `first` is exact here, not an approximation.
    """
    agg = {"Weekly_Sales": "sum", "IsHoliday": "first", "Holiday_Name": "first",
           "Is_Peak_Season": "first", "Type": "first", "Size": "first",
           "Year": "first", "Month": "first", "WeekOfYear": "first", "DayOfYear": "first",
           "MarkDown_Reported": "first"}
    agg.update({c: "first" for c in _SUM_COLS + _MEAN_COLS})

    out = df.groupby(["Store", "Date"], as_index=False, observed=True).agg(agg)
    out["N_Depts"] = (
        df.groupby(["Store", "Date"], observed=True)["Dept"].nunique().to_numpy()
    )
    return out.sort_values(["Store", "Date"], kind="stable").reset_index(drop=True)


def build_company_series(store_weekly: pd.DataFrame) -> pd.DataFrame:
    """
    One clean company-level weekly series -- the series used for the headline
    model comparison.

    Two subtleties that matter for correctness:

    1. Features are aggregated from the STORE-week frame, not the store-DEPT
       frame. Averaging CPI over the store-dept frame would weight each store by
       how many departments it happens to report that week -- a data artefact,
       not an economic quantity.
    2. Macro/weather series are aggregated as a SIZE-WEIGHTED mean across the 45
       stores. A plain mean treats a 34k sq ft store the same as a 220k sq ft
       one; weighting by floor area approximates the company's actual exposure to
       each store's local economy. Markdown dollars are summed, since they are
       absolute amounts rather than rates.
    """
    g = store_weekly.groupby("Date", observed=True)

    out = pd.DataFrame({
        "Weekly_Sales": g["Weekly_Sales"].sum(),
        "N_Stores": g["Store"].nunique(),
        "N_Store_Depts": g["N_Depts"].sum(),
        "IsHoliday": g["IsHoliday"].max(),
        "Holiday_Name": g["Holiday_Name"].first(),
        "Is_Peak_Season": g["Is_Peak_Season"].max(),
        "MarkDown_Reported": g["MarkDown_Reported"].max(),
    })

    # dollar amounts: sum across stores
    for col in _SUM_COLS:
        out[col] = g[col].sum()

    # rates and indices: size-weighted mean
    w = store_weekly["Size"]
    for col in _MEAN_COLS:
        num = (store_weekly[col] * w).groupby(store_weekly["Date"], observed=True).sum()
        den = w.groupby(store_weekly["Date"], observed=True).sum()
        out[col] = num / den

    out = out.reset_index()
    d = out["Date"].dt
    out["Year"] = d.year.astype("int16")
    out["Month"] = d.month.astype("int8")
    out["WeekOfYear"] = d.isocalendar().week.to_numpy().astype("int8")

    # The company series must be a gap-free weekly grid or every lag feature and
    # ACF estimate downstream would be subtly wrong.
    gaps = out["Date"].diff().dropna().dt.days.value_counts()
    assert set(gaps.index) == {7}, f"company series is not a clean weekly grid: {dict(gaps)}"

    return out.sort_values("Date", kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------


def build_all(verbose: bool = True) -> dict[str, pd.DataFrame]:
    """Run the whole pipeline in memory and return the three series."""
    train, features, stores = load_raw()
    if verbose:
        print(f"raw shapes  train={train.shape}  features={features.shape}  stores={stores.shape}\n")

    df = merge_all(train, features, stores)
    df = impute_features(df, verbose=verbose)
    df = add_calendar_features(df)

    store_dept = build_store_dept_series(df)
    store = build_store_series(store_dept)
    company = build_company_series(store)

    if verbose:
        print(
            f"\nstore-dept {store_dept.shape}   store {store.shape}   company {company.shape}"
            f"\ndate range {company.Date.min().date()} .. {company.Date.max().date()}"
            f"  ({len(company)} weeks)"
        )
    return {"store_dept": store_dept, "store": store, "company": company}


def main() -> None:
    series = build_all(verbose=True)

    series["store_dept"].to_csv(CLEAN_STORE_DEPT_CSV, index=False)
    series["store"].to_csv(CLEAN_STORE_CSV, index=False)
    series["company"].to_csv(CLEAN_COMPANY_CSV, index=False)

    print("\nwrote:")
    for path in (CLEAN_STORE_DEPT_CSV, CLEAN_STORE_CSV, CLEAN_COMPANY_CSV):
        print(f"  {path.name:28s} {path.stat().st_size / 1e6:7.2f} MB")

    # Round-trip check. Writing a frame is not the same as being able to read it
    # back: a sentinel string that collides with pandas' default NA tokens turns a
    # complete column into nulls on reload, and nothing upstream would notice.
    # This caught exactly that bug once already -- keep it.
    print("\nround-trip verification:")
    for path, keys in (
        (CLEAN_STORE_DEPT_CSV, ["Store", "Dept", "Date"]),
        (CLEAN_STORE_CSV, ["Store", "Date"]),
        (CLEAN_COMPANY_CSV, ["Date"]),
    ):
        back = pd.read_csv(path, parse_dates=["Date"])
        nulls = int(back.isna().sum().sum())
        assert nulls == 0, (
            f"{path.name}: {nulls} nulls after reload "
            f"(columns: {back.columns[back.isna().any()].tolist()})"
        )
        assert not back.duplicated(keys).any(), f"{path.name}: duplicate keys after reload"
        print(f"  {path.name:28s} {len(back):>7,} rows  0 nulls  unique on {keys}")


if __name__ == "__main__":
    main()
