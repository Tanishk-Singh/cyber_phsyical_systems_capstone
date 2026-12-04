"""Per-sensor recentring: judge each sensor's error against its own recent past.

Every trained detector learned 'normal' from the Normal file. By the time the
Attack file was recorded the plant had drifted: on normal Attack-file rows the
cross-sensor detector's errors are 5-19 times their validation level, and a
few drifting sensors (AIT504 and others) cause most of the CNN's false
alarms. Recentring takes that drift out after the model, without touching
the model or its predictions:

    r_j(t) = max(e_j(t) - b_j(t), 0)
    b_j(t) = median of e_j over rows [t - lag - window, t - lag)

per sensor j, then the r_j are combined the way the model combines its errors
(sum for PCA, mean for the CNN and the forecasters, max for the cross-sensor
detector). Each choice is deliberate:

  - per sensor: a drifting sensor gets its own baseline subtracted, so it
    stops dominating the combined score and stops hiding the sensor an attack
    actually moved;
  - median: robust to the short spikes that sit in any error series;
  - lag: a new attack does not enter its own baseline at once; it only does
    after `lag` rows, and is fully the baseline after lag + window/2 rows
    (the absorption the evaluation audits, e.g. attack 28 lasts 9.5 h);
  - one-sided (max(., 0)): after an attack the baseline still holds the
    attack's high errors for a while; with |e - b| normal rows there would
    look suspicious (rebound false alarms). An error below its recent level
    is never evidence of an attack.

Causal: b_j(t) uses only rows before t - lag, never the row itself or later
ones. Unscored rows (NaN) are skipped inside the window; a row whose window
holds fewer than `min_periods` scored rows gets NaN (not scored).

The baseline of a validation row may reach back into training rows (the
Normal file is one recording, and 75-minute validation blocks are shorter
than lag + window). Errors on training rows are in-sample, so if anything
slightly low: the baseline is then lower, the recentred validation errors
higher and tau a little stricter.
"""
import numpy as np
import pandas as pd


def trailing_median(errors: np.ndarray, window: int, min_periods: int) -> np.ndarray:
    """Median of each column over rows (t - window, t], skipping NaN;
    NaN where fewer than min_periods scored rows are in the window."""
    return pd.DataFrame(errors).rolling(window, min_periods=min_periods).median().to_numpy()


def lagged(series: np.ndarray, rows: int) -> np.ndarray:
    """series moved down by `rows` (row t gets row t - rows), NaN on top."""
    out = np.full_like(series, np.nan, dtype=float)
    if rows < len(series):
        out[rows:] = series[:len(series) - rows]
    return out


def recentre(errors: np.ndarray, window: int, lag: int, min_periods: int | None = None,
             median: np.ndarray | None = None) -> np.ndarray:
    """max(errors - b, 0) per column, b the median over [t - lag - window, t - lag).

    errors: (n_rows, n_sensors), NaN = not scored. Pass `median` (the
    trailing_median of the same errors and window) to reuse it across lags.
    """
    if min_periods is None:
        min_periods = max(1, window // 6)
    if median is None:
        median = trailing_median(errors, window, min_periods)
    baseline = lagged(median, lag + 1)      # rows (t - lag - 1 - window, t - lag - 1]
    return np.maximum(errors - baseline, 0.0)    # NaN (unscored, or too little history) stays NaN


COMBINE = {"sum": lambda e: e.sum(axis=1), "mean": lambda e: e.mean(axis=1), "max": lambda e: e.max(axis=1)}
"""How each model turns per-sensor errors into its score (NaN rows stay NaN)."""
