"""
Reusable evaluation for every model in this project.

Everything scores through `regression_metrics()`, so results from different
phases (baselines, SARIMA, gradient boosting, ...) land in one comparable table.
That is the whole point: a metric computed slightly differently in two notebooks
produces a leaderboard that quietly lies.

METRIC CHOICES AND THEIR TRAPS
------------------------------
MAE   Mean absolute error. In dollars, robust to outliers, easy to explain to a
      planner. The honest default.

RMSE  Root mean squared error. Same units, but squares the errors, so it
      punishes the big misses much harder than MAE. For this dataset that is a
      *feature*, not a nuisance: notebook 01 showed the money is in a handful of
      narrow December peaks, and RMSE is the metric that notices when a model
      flattens them. If RMSE/MAE is large, the errors are concentrated in a few
      weeks rather than spread evenly.

MAPE  Mean absolute percentage error. Scale-free and intuitive, which is why it
      gets requested -- but it has three real problems that this module handles
      explicitly rather than silently:
        1. It is undefined when the actual is 0. Those points are EXCLUDED and
           the excluded count is reported, so a MAPE computed on a subset can
           never masquerade as one computed on everything.
        2. It explodes when actuals are near zero -- a $50 error on a $10 week
           is 500%. At store-department grain this dominates the average.
        3. It is asymmetric: it penalises over-forecasting more than
           under-forecasting, so optimising MAPE biases a model low. For a
           retailer, biasing low means stockouts in exactly the weeks that
           matter.
      MAPE is reported because it is the common currency, not because it is the
      best metric here.

MASE  MAE divided by the in-sample MAE of a seasonal-naive forecast. Scale-free
      like MAPE but without the zero-division and asymmetry problems.
      MASE < 1 means the model beats seasonal-naive; MASE >= 1 means it does not.
      This is the number that actually answers "is this model worth anything?".

WMAE  The competition metric: MAE with holiday weeks weighted 5x. Included
      because notebook 01 showed holiday weeks are where the business value is.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import HOLIDAY_WEIGHT, RESULTS_CSV, SEASON_LENGTH

# Column order for every results table in the project.
METRIC_COLUMNS = ["model", "n", "MAE", "RMSE", "MAPE_pct", "MASE", "WMAE", "mape_excluded"]


def _as_float_array(x) -> np.ndarray:
    """Coerce Series/list/array to a 1-D float array."""
    return np.asarray(pd.Series(x).to_numpy(), dtype="float64").ravel()


def seasonal_naive_scale(y_train, season_length: int = SEASON_LENGTH) -> float:
    """
    The MASE denominator: in-sample MAE of a seasonal-naive forecast on TRAIN.

    Uses the training data deliberately. Scaling by an in-sample quantity keeps
    MASE comparable across models *and* across different test windows -- if the
    denominator were computed on the test set it would move whenever the split
    moved, and cross-phase comparison would break.
    """
    y = _as_float_array(y_train)
    if len(y) <= season_length:
        return float("nan")
    return float(np.mean(np.abs(y[season_length:] - y[:-season_length])))


def regression_metrics(
    y_true,
    y_pred,
    *,
    model: str = "model",
    mase_scale: float | None = None,
    is_holiday=None,
    holiday_weight: float = HOLIDAY_WEIGHT,
) -> dict:
    """
    Score one set of predictions.

    Parameters
    ----------
    y_true, y_pred : array-like of equal length
    model          : label used in the comparison table
    mase_scale     : output of `seasonal_naive_scale(y_train)`. If omitted, MASE
                     is NaN -- it cannot be computed from the test set alone.
    is_holiday     : optional bool array marking holiday weeks, enables WMAE
    holiday_weight : weight applied to holiday weeks in WMAE (competition: 5)

    Returns
    -------
    dict with keys: model, n, MAE, RMSE, MAPE_pct, MASE, WMAE, mape_excluded
    """
    yt, yp = _as_float_array(y_true), _as_float_array(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"length mismatch: y_true {yt.shape} vs y_pred {yp.shape}")

    # Drop positions where either side is NaN, but never silently: a forecast
    # that could not be produced (e.g. a lag-52 feature at the start of a series)
    # must not be scored as if it were correct.
    valid = ~(np.isnan(yt) | np.isnan(yp))
    n_dropped = int((~valid).sum())
    if n_dropped:
        print(f"  [{model}] warning: dropped {n_dropped} rows with NaN actual or prediction")
    yt, yp = yt[valid], yp[valid]
    if yt.size == 0:
        raise ValueError(f"[{model}] no valid rows left to score")

    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))

    # MAPE: exclude zero actuals and report how many were excluded.
    nonzero = yt != 0
    n_excluded = int((~nonzero).sum())
    mape = (
        float(np.mean(np.abs(err[nonzero] / yt[nonzero])) * 100.0)
        if nonzero.any()
        else float("nan")
    )

    mase = float(mae / mase_scale) if mase_scale and np.isfinite(mase_scale) else float("nan")

    wmae = float("nan")
    if is_holiday is not None:
        hol = np.asarray(pd.Series(is_holiday).to_numpy()).ravel()[valid].astype(bool)
        w = np.where(hol, holiday_weight, 1.0)
        wmae = float(np.sum(w * np.abs(err)) / np.sum(w))

    return {
        "model": model,
        "n": int(yt.size),
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_pct": mape,
        "MASE": mase,
        "WMAE": wmae,
        "mape_excluded": n_excluded,
    }


def metrics_table(results: list[dict], sort_by: str = "RMSE") -> pd.DataFrame:
    """Stack metric dicts into one comparison table, best first."""
    df = pd.DataFrame(results)
    missing = [c for c in METRIC_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"results missing expected columns: {missing}")
    return df[METRIC_COLUMNS].sort_values(sort_by).reset_index(drop=True)


def format_metrics_table(df: pd.DataFrame, currency: str = "$") -> pd.DataFrame:
    """Human-readable view: dollars comma-grouped, ratios to 3 dp. Display only."""
    out = df.copy()
    for col in ("MAE", "RMSE", "WMAE"):
        out[col] = out[col].map(lambda v: "-" if pd.isna(v) else f"{currency}{v:,.0f}")
    out["MAPE_pct"] = out["MAPE_pct"].map(lambda v: "-" if pd.isna(v) else f"{v:.2f}%")
    out["MASE"] = out["MASE"].map(lambda v: "-" if pd.isna(v) else f"{v:.3f}")
    return out


def save_results(results: list[dict] | pd.DataFrame, phase: str, overwrite_phase: bool = True) -> pd.DataFrame:
    """
    Append results to the project-wide scoreboard at outputs/model_results.csv.

    `overwrite_phase=True` replaces any existing rows from the same phase, so
    re-running a notebook updates its results instead of duplicating them --
    otherwise the scoreboard silently accumulates stale rows across re-runs.
    """
    new = pd.DataFrame(results).copy() if not isinstance(results, pd.DataFrame) else results.copy()
    new["phase"] = phase

    if RESULTS_CSV.exists():
        old = pd.read_csv(RESULTS_CSV)
        if overwrite_phase:
            old = old[old["phase"] != phase]
        combined = pd.concat([old, new], ignore_index=True)
    else:
        combined = new

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(RESULTS_CSV, index=False)
    return combined


def load_results() -> pd.DataFrame:
    """Read the project-wide scoreboard (empty frame if nothing saved yet)."""
    if not RESULTS_CSV.exists():
        return pd.DataFrame(columns=METRIC_COLUMNS + ["phase"])
    return pd.read_csv(RESULTS_CSV)
