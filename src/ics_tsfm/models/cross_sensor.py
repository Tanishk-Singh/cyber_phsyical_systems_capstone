"""Cross-sensor detector: predict every sensor from the others.

Every other detector in this project leans on time: PCA rebuilds a row from
the directions normal rows share, the CNN and the forecasters predict the
next row from the rows before it, and a forecaster leans hardest on each
sensor's own recent past (Chronos-2 scores like a last-value forecaster on
SWaT). A smooth, in-range change to one sensor gets past all of them.

This detector asks a different question, one sensor at a time: given the
other sensors, what should this one read? It never sees the value it judges.
For each sensor y, with X every other column,

    y = L(X) + N(X) + e

L is the least-squares linear prediction and N an optional gradient-boosted
tree model of what L misses (the nonlinear part: a level threshold at which
the controller starts a pump, a flow that is zero unless a valve is open). The
score of a row is the largest standardised error over the sensors,
max_j |e_j| / sd_j, with sd_j the spread of sensor j's error on validation
rows: a row is as suspicious as its most surprising sensor.

The same decomposition, fit on the test period and told which sensor was
attacked, is the attacker's model and oracle of the nonlinear-swap
injection (ics_tsfm.injection). Here it is fit like every other detector:
on Normal-file training rows only, with no idea which sensor an attack hits.

By default (lags=(0,), no own lags) every row is scored on its own: the
same-second view, W0. A window of history can be added (see Decomposition):
the other sensors' recent past (lags) and the target's own past (own_lags,
never lag 0). The version the project keeps is W2 with the linear part only
(nonlinear="none"): the other sensors at lags 0, 10, ..., 50 s plus the
target's own value 30, 40, 50 and 60 s ago. The own value from behind a
30-second gap gives the model a tank's mass balance (level now ~ level then
+ inflow - outflow) while a spoof younger than the gap cannot be copied into
the prediction; with the own value of 1-10 s ago (W3) a held spoof would be
copied forward, as a forecaster copies it.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor


def lagged_features(x: np.ndarray, rows, drivers: np.ndarray, lags=(0,), target: int | None = None,
                    own_lags=()) -> np.ndarray:
    """The driver columns at each lag, side by side, then the target's own
    column at each of own_lags: (len(rows), len(lags) x len(drivers) +
    len(own_lags)). Rows closer to the start of x than a lag reuse row 0."""
    rows = np.asarray(rows)
    parts = [x[np.maximum(rows - k, 0)][:, drivers] for k in lags]
    parts += [x[np.maximum(rows - k, 0), target][:, None] for k in own_lags]
    return np.hstack(parts)


@dataclass
class Decomposition:
    """y = L(X) + N(X) + e for one target column, fit on training rows.

    lags: which past rows of the drivers X holds, in rows (seconds). (0,) =
    the same second only, the detector's view; (0, 10, ..., 50) lets both
    parts use the drivers' last 50 seconds, the window windowed PCA sees.
    own_lags: past rows of the target itself (never lag 0, which is the value
    being judged). A recent own value lets the model copy an attacker's value
    forward; one from beyond a gap (30-60 s) gives it the mass balance
    (level now ~ level then + flows since) while a spoof shorter than the gap
    cannot be copied."""
    target: int
    drivers: np.ndarray              # column indices of X (every other column)
    linear: LinearRegression
    nonlinear: HistGradientBoostingRegressor | MLPRegressor | None     # None = linear only
    lags: tuple = (0,)
    own_lags: tuple = ()

    def parts(self, x: np.ndarray, rows, chunk: int = 50_000) -> tuple[np.ndarray, np.ndarray]:
        """(L(X), N(X)) at the given rows of x, a chunk of rows at a time (with
        lags the feature matrix of a whole file would not fit in memory)."""
        rows = np.asarray(rows)
        lin, nl = np.empty(len(rows)), np.empty(len(rows))
        for s in range(0, len(rows), chunk):
            f = lagged_features(x, rows[s:s + chunk], self.drivers, self.lags, self.target, self.own_lags)
            lin[s:s + chunk] = self.linear.predict(f)
            nl[s:s + chunk] = self.nonlinear.predict(f) if self.nonlinear is not None else 0.0
        return lin, nl

    def residual(self, x: np.ndarray, rows) -> np.ndarray:
        """e = y - L(X) - N(X)."""
        lin, nl = self.parts(x, rows)
        return x[rows, self.target] - lin - nl


def fit_decomposition(x: np.ndarray, target: int, rows: np.ndarray, max_rows: int = 100_000,
                      seed: int = 0, nonlinear: str = "gbt", lags=(0,), own_lags=()) -> Decomposition:
    """Fit L on all `rows`, then N on L's residual. N uses a random subset of
    at most `max_rows` rows (it gains little from more); L uses all of them,
    so N's residual is exactly the one L leaves.

    nonlinear: the model class of N. "gbt" (gradient-boosted trees, the
    default and the detector's) or "mlp" (a 64-64 ReLU network with early
    stopping): a smooth function where trees are piecewise constant, used to
    build an injection whose attacker does not share the detector's model
    class. "none" fits the linear part only (N = 0): the ablation that shows
    what the nonlinear part adds.

    lags: see Decomposition. With lags, N is what no linear combination of the
    drivers' recent past explains, so a swap of it also keeps every linear
    relationship a windowed linear model can see."""
    drivers = np.array([c for c in range(x.shape[1]) if c != target])
    lags, own_lags = tuple(lags), tuple(own_lags)
    if 0 in own_lags:
        raise ValueError("own_lags may not contain 0: that is the value being predicted")
    X, y = lagged_features(x, rows, drivers, lags, target, own_lags), x[rows, target]
    linear = LinearRegression().fit(X, y)
    pick = np.random.default_rng(seed).permutation(len(rows))[:max_rows]
    if nonlinear == "none":
        return Decomposition(target, drivers, linear, None, lags, own_lags)
    if nonlinear == "gbt":
        model = HistGradientBoostingRegressor(random_state=seed)
    elif nonlinear == "mlp":
        model = MLPRegressor(hidden_layer_sizes=(64, 64), early_stopping=True, max_iter=200, random_state=seed)
    else:
        raise ValueError(f"nonlinear must be 'gbt', 'mlp' or 'none', got {nonlinear!r}")
    model.fit(X[pick], (y - linear.predict(X))[pick])
    return Decomposition(target, drivers, linear, model, lags, own_lags)


class CrossSensorDetector:
    """Usage:

        det = CrossSensorDetector(targets).fit(split.normal, train_rows, val_rows)
        scores = det.score_series(split.test, rows)

    targets: the column indices to predict (on SWaT, the 17 continuous
    sensors; on/off actuators are drivers only). With the defaults it is
    point-wise like plain PCA (history 0); lags and own_lags (see
    Decomposition) give it a window of history, and `history` is then the
    longest lag, the rows needed before a row can be scored.
    """

    def __init__(self, targets, seed: int = 0, lags=(0,), own_lags=(), nonlinear: str = "gbt"):
        self.targets = list(targets)
        self.seed = seed
        self.lags, self.own_lags = tuple(lags), tuple(own_lags)
        self.nonlinear = nonlinear

    @property
    def history(self) -> int:
        return max(self.lags + self.own_lags)

    def fit(self, x: np.ndarray, train: np.ndarray, val: np.ndarray) -> "CrossSensorDetector":
        """One decomposition per target on the training rows; each target's
        error spread on the validation rows standardises its score."""
        self.models_ = [fit_decomposition(x, t, train, seed=self.seed, lags=self.lags, own_lags=self.own_lags,
                                          nonlinear=self.nonlinear) for t in self.targets]
        self.spread_ = np.array([m.residual(x, val).std() for m in self.models_])
        return self

    def errors(self, x: np.ndarray, rows) -> np.ndarray:
        """(len(rows), n_targets): each target's error in units of its spread."""
        return np.column_stack([np.abs(m.residual(x, rows)) for m in self.models_]) / self.spread_

    def score_series(self, x: np.ndarray, rows) -> np.ndarray:
        """One score per row of x (NaN = not scored): the largest standardised error."""
        out = np.full(len(x), np.nan)
        out[rows] = self.errors(x, rows).max(axis=1)
        return out
