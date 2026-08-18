"""
Time-series validation splits.

WHY NOT A RANDOM SPLIT (the single most important idea in this module)
---------------------------------------------------------------------
A random split (`train_test_split(shuffle=True)`, or K-fold) assumes the rows are
exchangeable. Time-series rows are not. Shuffling breaks the forecasting task in
three separate ways:

1. IT TRAINS ON THE FUTURE. A randomly chosen test week typically has BOTH
   neighbours in training. Predicting 2012-06-15 while having seen 2012-06-08 and
   2012-06-22 is interpolation, not forecasting -- and interpolating a smooth
   weekly series is almost trivial. The reported error measures the wrong task.

2. IT LEAKS THROUGH LAG AND ROLLING FEATURES. Once `sales_lag_1` or
   `roll_mean_4` exist, a training row literally CONTAINS the target value of a
   test row that sits one week later. No amount of care in the model fixes a
   split that has already mixed the two.

3. IT DESTROYS THE STRUCTURE THE MODEL EXISTS TO CAPTURE. Notebook 01 showed a
   flat level with a sharp annual cycle. A random split scatters December weeks
   across both sides, so the model sees peak weeks in training and is then tested
   on peak weeks it has effectively already been shown.

The practical consequence is always the same direction: **optimistic validation
scores that collapse in production**, because production only ever has the past.
The fix is to split on time, so every training observation precedes every test
observation -- which is exactly the situation the deployed model faces.
"""

from __future__ import annotations

import pandas as pd

from src.config import SEASON_LENGTH, TEST_WEEKS


def train_test_split_by_time(
    df: pd.DataFrame, test_weeks: int = TEST_WEEKS, date_col: str = "Date"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Hold out the final `test_weeks` distinct dates; train on everything earlier.

    Splitting on distinct DATES rather than on row position matters at
    store-department grain, where one date spans ~3,300 rows: slicing the last N
    *rows* would cut through the middle of a week and put part of it on each side
    of the boundary.

    The boundary is asserted, not assumed -- max(train date) < min(test date).
    """
    dates = pd.Index(sorted(df[date_col].unique()))
    if test_weeks >= len(dates):
        raise ValueError(f"test_weeks={test_weeks} but only {len(dates)} dates available")

    cutoff = dates[-test_weeks]
    train = df[df[date_col] < cutoff].copy()
    test = df[df[date_col] >= cutoff].copy()

    assert train[date_col].max() < test[date_col].min(), "train/test overlap in time"
    assert test[date_col].nunique() == test_weeks, "test window has the wrong number of weeks"
    return train, test


def rolling_origin_folds(
    n_obs: int,
    test_size: int = TEST_WEEKS,
    n_folds: int = 5,
    min_train: int = SEASON_LENGTH + 8,
) -> list[tuple[int, int]]:
    """
    Expanding-window rolling-origin folds, as (test_start, test_end) index pairs.

    Each fold trains on everything before `test_start` and tests on the next
    `test_size` observations; the training window grows with each fold. This is
    the time-series analogue of cross-validation: it never trains on the future,
    and it evaluates over several origins instead of betting the whole conclusion
    on one arbitrary 12-week window.

    `min_train` defaults to one full season plus a margin, since a seasonal-naive
    forecast needs at least `season_length` observations to exist at all.

    Folds are returned oldest-first, and the LAST fold always ends at `n_obs`, so
    it coincides with `train_test_split_by_time` -- making the headline split one
    member of the same family rather than a different protocol.
    """
    if min_train + test_size > n_obs:
        raise ValueError(
            f"cannot build folds: min_train({min_train}) + test_size({test_size}) > n_obs({n_obs})"
        )

    starts = []
    start = n_obs - test_size          # walk backwards from the final split
    while len(starts) < n_folds and start >= min_train:
        starts.append(start)
        start -= test_size
    return [(s, s + test_size) for s in sorted(starts)]
