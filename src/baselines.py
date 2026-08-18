"""
Naive forecasting baselines.

These are the numbers every later model must beat. Notebook 01 found that lag 52
carries the strongest autocorrelation in the series (+0.479, above lag 1's
+0.337), which makes seasonal-naive a genuinely strong baseline here rather than
a straw man -- so beating it is a real result, and failing to beat it is the
honest headline.

THE HORIZON DISTINCTION THAT CHANGES THE NUMBERS
------------------------------------------------
"Predict last week's value" is ambiguous, and the ambiguity is worth
being explicit about because the two readings give very different errors:

  MULTI-STEP FROM A FIXED ORIGIN (`horizon="multi"`)
      Stand at the end of training and forecast all H weeks ahead using ONLY
      training data. Last-week-naive therefore becomes a flat line at the final
      training value for the whole horizon.
      This is the honest setting for comparing forecasting models, because every
      model sees exactly the same information.

  ONE-STEP-AHEAD / ROLLING (`horizon="one_step"`)
      Re-forecast each week having observed the previous week's actual. Realistic
      for a weekly replenishment cycle, and it is what most tutorials silently
      compute when they call `.shift(1)` over the whole series.
      It is NOT leakage -- the previous actual genuinely is known by then -- but
      it is a much easier task, so its errors are not comparable with multi-step
      numbers. Mixing the two in one table is a common and invisible mistake.

Seasonal-naive has a convenient property: for any horizon H <= season_length,
every value it needs already lies in the training data, so its multi-step and
one-step forecasts are IDENTICAL. With H = 12 and season = 52 there is no
difference -- which is part of why it makes such a clean baseline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import SEASON_LENGTH


def _as_float_array(x) -> np.ndarray:
    return np.asarray(pd.Series(x).to_numpy(), dtype="float64").ravel()


def seasonal_naive(y_train, horizon: int, season_length: int = SEASON_LENGTH) -> np.ndarray:
    """
    Forecast week t as the actual from `season_length` weeks earlier.

    Implemented by cycling the final season of training data, which handles
    horizons longer than one season correctly (h wraps around) instead of
    running off the end of the array.

    For h = 1 the value taken is y_train[-season_length]; for h = 2 it is
    y_train[-season_length + 1]; and so on.
    """
    y = _as_float_array(y_train)
    if len(y) < season_length:
        raise ValueError(
            f"need at least {season_length} training points for seasonal naive, got {len(y)}"
        )
    last_season = y[-season_length:]
    return np.array([last_season[(h - 1) % season_length] for h in range(1, horizon + 1)])


def naive_last_value(y_train, horizon: int) -> np.ndarray:
    """
    Random-walk baseline: carry the last observed training value forward.

    Flat by construction over the horizon -- that is the correct multi-step form
    of "predict last week", not a bug. It has no way to know anything about the
    weeks it is forecasting.
    """
    y = _as_float_array(y_train)
    if len(y) == 0:
        raise ValueError("empty training series")
    return np.repeat(y[-1], horizon)


def naive_one_step(y_full, test_start: int, horizon: int) -> np.ndarray:
    """
    Rolling one-step-ahead version of last-value naive: each test week is
    predicted by the immediately preceding ACTUAL.

    The first prediction uses the last training value; later ones use observed
    test actuals, which is legitimate for a weekly re-forecasting cycle but makes
    this an easier task than multi-step. Reported alongside the multi-step
    version in notebook 02 precisely to quantify that gap.
    """
    y = _as_float_array(y_full)
    if test_start < 1:
        raise ValueError("test_start must be >= 1 so a previous value exists")
    return y[test_start - 1 : test_start - 1 + horizon]


def seasonal_naive_full_series(
    y_full, season_length: int = SEASON_LENGTH
) -> np.ndarray:
    """
    Seasonal-naive over an entire series (NaN for the first `season_length`
    points). Useful for plotting in-sample fit and for computing residuals; not
    used for scoring the held-out test window.
    """
    y = _as_float_array(y_full)
    out = np.full(len(y), np.nan)
    out[season_length:] = y[:-season_length]
    return out
