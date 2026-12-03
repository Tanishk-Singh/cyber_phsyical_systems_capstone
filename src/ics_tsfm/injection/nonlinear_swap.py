"""Nonlinear swap: an injected anomaly that linear detectors cannot see.

The idea
--------
Split a target sensor y into what the other sensors X explain linearly, what
a nonlinear model explains beyond that, and what is left (fit on training
rows only):

    y = L(X) + N(X) + e

L is the least-squares linear prediction; N is a gradient-boosted tree model
fit on the linear residual y - L(X), so it holds only what the linear model
missed; e is the remainder (noise, unmodelled dynamics). Inside an injected
segment the nonlinear part is taken from another time s (the donor):

    y' = L(X_t) + N(X_s) + e_t

N is fit to a least-squares residual, which is uncorrelated with X, so N(X_s)
from an unrelated time keeps y's covariance with every driver and its
variance. Anything that sees only second moments (PCA, any linear model) has
nothing to find. What breaks is the nonlinear dependence of y on X: a pump
that should push the flow over a threshold, a pressure that should rise with
the square of the flow.

Four finishing steps keep the segment from giving itself away in other ways:
  - smoothing: N is used as a moving average (smoothed_nonlinear_part says
    why), so the swapped sensor changes no faster than it normally does;
  - clipping: y' stays within the sensor's normal range;
  - edge blend: the segment fades from the real values to the swapped ones
    and back, so there is no jump at either edge;
  - placement: segments sit in normal stretches of the Attack file, away from
    any real attack (see eligible_rows).

Tried and dropped (2026-12-01): a rank map sending the swapped values onto
the sensor's normal distribution. Quantile matching is steep in places, and
it roughly doubled the swapped tank levels' step sizes; clipping keeps the
values in range without that.

The oracle
----------
The same decomposition is the upper reference: its residual y - L(X) - N(X)
is e on normal rows and N(X_s) - N(X_t) + e inside a segment. If even the
oracle cannot tell, no detector can, and a null result would mean nothing.

Where it is fit: on normal rows of the Attack file itself, away from every
segment. This is the attacker's model of the plant, not a detector, so it may
know the plant as it runs during the test period; fit on the Normal file
instead, its error on normal Attack-file rows was about 6 times its
validation error (the plant drifts between the two recordings), and the swap
would be measured against that drift. The detectors never see this fit: they
stay trained on the Normal file only.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression


@dataclass
class Decomposition:
    """y = L(X) + N(X) + e for one target column, fit on training rows."""
    target: int
    drivers: np.ndarray              # column indices of X (every other column)
    linear: LinearRegression
    nonlinear: HistGradientBoostingRegressor

    def parts(self, x: np.ndarray, rows) -> tuple[np.ndarray, np.ndarray]:
        """(L(X), N(X)) at the given rows of x."""
        drivers = x[rows][:, self.drivers]
        return self.linear.predict(drivers), self.nonlinear.predict(drivers)

    def residual(self, x: np.ndarray, rows) -> np.ndarray:
        """e = y - L(X) - N(X): the oracle's error."""
        lin, nl = self.parts(x, rows)
        return x[rows, self.target] - lin - nl


def fit_decomposition(x: np.ndarray, target: int, rows: np.ndarray, max_rows: int = 100_000,
                      seed: int = 0) -> Decomposition:
    """Fit L on all `rows`, then N on L's residual. N uses a random subset of
    at most `max_rows` rows (the trees gain little from more and fit in
    seconds); L uses all of them, so N's residual is exactly the one L leaves."""
    drivers = np.array([c for c in range(x.shape[1]) if c != target])
    X, y = x[rows][:, drivers], x[rows, target]
    linear = LinearRegression().fit(X, y)
    pick = np.random.default_rng(seed).permutation(len(rows))[:max_rows]
    nonlinear = HistGradientBoostingRegressor(random_state=seed).fit(X[pick], (y - linear.predict(X))[pick])
    return Decomposition(target, drivers, linear, nonlinear)


def explained(y: np.ndarray, prediction: np.ndarray) -> float:
    """R^2: the share of y's variance a prediction explains."""
    return float(1 - np.var(y - prediction) / np.var(y))


def screen_target(x: np.ndarray, target: int, train: np.ndarray, val: np.ndarray, **fit_kw) -> dict:
    """How much a nonlinear model explains beyond a linear one, on validation
    rows. `nonlinear_share` is the size of the swappable part next to the
    noise: std(N) / std(e). Below about 1 the swap barely moves y."""
    dec = fit_decomposition(x, target, train, **fit_kw)
    lin, nl = dec.parts(x, val)
    y = x[val, target]
    r2_lin, r2_both = explained(y, lin), explained(y, lin + nl)
    return {"r2_linear": r2_lin, "r2_nonlinear": r2_both, "gain": r2_both - r2_lin,
            "nonlinear_share": float(np.std(nl) / np.std(y - lin - nl))}


# --------------------------------------------------------------------- placement
def runs_from(flag: np.ndarray) -> np.ndarray:
    """For every row, how many consecutive True rows start there.

    Example: [T, T, F, T, T, T] -> [2, 1, 0, 3, 2, 1].
    """
    flag = np.asarray(flag, bool)
    out = np.zeros(len(flag) + 1, int)
    for i in range(len(flag) - 1, -1, -1):
        out[i] = out[i + 1] + 1 if flag[i] else 0
    return out[:-1]


def eligible_rows(is_attack: np.ndarray, timestamps: np.ndarray, margin: int,
                  step: np.timedelta64 = np.timedelta64(1, "s")) -> np.ndarray:
    """True for rows at least `margin` rows from any attack row, from the
    start and end of the file, and from any gap in the recording. Pass the
    union of every label set, so no real attack (or its recovery) is near."""
    is_attack = np.asarray(is_attack, bool)
    n = len(is_attack)
    bad = is_attack.copy()
    gaps = np.flatnonzero(np.diff(np.asarray(timestamps)) != step) + 1
    bad[np.r_[0, n - 1, gaps, gaps - 1]] = True
    # distance to the nearest bad row, forwards and backwards
    idx = np.arange(n)
    last_bad = np.maximum.accumulate(np.where(bad, idx, -n - margin))
    next_bad = np.minimum.accumulate(np.where(bad, idx, 2 * n + margin)[::-1])[::-1]
    return (idx - last_bad >= margin) & (next_bad - idx >= margin)


def place_segments(eligible: np.ndarray, lengths: list[int], spacing: int,
                   rng: np.random.Generator) -> list[tuple[int, int]]:
    """Non-overlapping (start, end) segments, end exclusive, one per entry of
    `lengths`, each wholly inside eligible rows and at least `spacing` rows
    from every other segment. Longest first, each start uniform over the
    positions where it still fits."""
    free = np.asarray(eligible, bool).copy()
    placed = {}
    for i in sorted(range(len(lengths)), key=lambda i: -lengths[i]):
        length = lengths[i]
        starts = np.flatnonzero(runs_from(free) >= length)
        if not len(starts):
            raise RuntimeError(f"no room left for a {length}-row segment")
        start = int(rng.choice(starts))
        placed[i] = (start, start + length)
        free[max(0, start - spacing):start + length + spacing] = False
    return [placed[i] for i in range(len(lengths))]


def pick_donor(eligible: np.ndarray, segment: tuple[int, int], min_distance: int,
               rng: np.random.Generator) -> int:
    """Start of a donor block as long as the segment, inside eligible rows and
    at least `min_distance` rows from the segment (so its nonlinear part comes
    from an unrelated stretch of plant operation)."""
    start, end = segment
    length = end - start
    starts = np.flatnonzero(runs_from(eligible) >= length)
    starts = starts[np.abs(starts - start) >= min_distance]
    if not len(starts):
        raise RuntimeError("no donor block far enough from the segment")
    return int(rng.choice(starts))


# ---------------------------------------------------------------------- the swap
def smoothed_nonlinear_part(dec: Decomposition, x: np.ndarray, smooth: int) -> np.ndarray:
    """N(X) at every row of x, as a centred moving average over `smooth` rows.

    Why smooth: N is a tree model, so it steps whenever an actuator flips or a
    driver crosses a split. In normal data those steps cancel against the rest
    of y (a tank level does not jump when a pump starts), but a swap moves
    them to times where nothing cancels them, and a slowly ramping level would
    suddenly jump: a forecaster would flag the jump, not the broken
    relationship. On SWaT's tank levels a 601 s average, with edges faded over
    half the segment (at most 300 s), keeps the swapped levels' steps within
    about 15% of normal for 10- and 30-minute segments. A 2-minute segment
    cannot get there: a meaningful change to a slow tank level within 2
    minutes is faster than the level ever moves (about 2x at the 99th
    percentile).
    """
    return uniform_filter1d(dec.parts(x, np.arange(len(x)))[1], smooth, mode="nearest")


def blend_weights(length: int, blend: int) -> np.ndarray:
    """Weight of the swapped value at each row of a segment: rising from 0 to
    1 over the first `blend` rows, 1 in the middle, falling back over the last
    `blend` rows (both ends strictly inside (0, 1), so the first and last rows
    are already a mix)."""
    ramp = np.linspace(0, 1, blend + 2)[1:-1]
    w = np.ones(length)
    w[:blend], w[length - blend:] = ramp, ramp[::-1]
    return w


def swap_segment(y: np.ndarray, nl: np.ndarray, segment: tuple[int, int], donor: int,
                 value_range: tuple[float, float], blend: int) -> np.ndarray:
    """The target's new values in the segment, clipped to `value_range` and
    blended into the real values at both edges.

    L(X_t) + N(X_donor) + e_t is the same as y_t + N(X_donor) - N(X_t), since
    e_t = y_t - L(X_t) - N(X_t); that is what is computed, with nl the
    smoothed nonlinear part (smoothed_nonlinear_part) of the original data.
    """
    start, end = segment
    rows = np.arange(start, end)
    swapped = np.clip(y[rows] + nl[rows - start + donor] - nl[rows], *value_range)
    w = blend_weights(len(rows), blend)
    return (1 - w) * y[rows] + w * swapped
