"""Cross-sensor detector: predict every sensor from the others, right now.

Every other detector in this project leans on time: PCA rebuilds a row from
the directions normal rows share, the CNN and the forecasters predict the
next row from the rows before it, and a forecaster leans hardest on each
sensor's own recent past (Chronos-2 scores like a last-value forecaster on
SWaT). A smooth, in-range change to one sensor gets past all of them.

This detector asks a different question, one sensor at a time: given the
other sensors at this very second, what should this one read? For each
sensor y, with X every other column,

    y = L(X) + N(X) + e

L is the least-squares linear prediction and N a gradient-boosted tree model
of what L misses (the nonlinear part: a level threshold at which the
controller starts a pump, a flow that is zero unless a valve is open). The
score of a row is the largest standardised error over the sensors,
max_j |e_j| / sd_j, with sd_j the spread of sensor j's error on validation
rows: a row is as suspicious as its most surprising sensor.

The same decomposition, fit on the test period and told which sensor was
attacked, is the attacker's model and oracle of the nonlinear-swap
injection (ics_tsfm.injection). Here it is fit like every other detector:
on Normal-file training rows only, with no idea which sensor an attack hits.

No windows and no history: every row is scored on its own, so the detector
cannot copy an attacker's values forward, and it has no context to drift
with either.
"""
from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor


@dataclass
class Decomposition:
    """y = L(X) + N(X) + e for one target column, fit on training rows."""
    target: int
    drivers: np.ndarray              # column indices of X (every other column)
    linear: LinearRegression
    nonlinear: HistGradientBoostingRegressor | MLPRegressor

    def parts(self, x: np.ndarray, rows) -> tuple[np.ndarray, np.ndarray]:
        """(L(X), N(X)) at the given rows of x."""
        drivers = x[rows][:, self.drivers]
        return self.linear.predict(drivers), self.nonlinear.predict(drivers)

    def residual(self, x: np.ndarray, rows) -> np.ndarray:
        """e = y - L(X) - N(X)."""
        lin, nl = self.parts(x, rows)
        return x[rows, self.target] - lin - nl


def fit_decomposition(x: np.ndarray, target: int, rows: np.ndarray, max_rows: int = 100_000,
                      seed: int = 0, nonlinear: str = "gbt") -> Decomposition:
    """Fit L on all `rows`, then N on L's residual. N uses a random subset of
    at most `max_rows` rows (it gains little from more); L uses all of them,
    so N's residual is exactly the one L leaves.

    nonlinear: the model class of N. "gbt" (gradient-boosted trees, the
    default and the detector's) or "mlp" (a 64-64 ReLU network with early
    stopping): a smooth function where trees are piecewise constant, used to
    build an injection whose attacker does not share the detector's model
    class."""
    drivers = np.array([c for c in range(x.shape[1]) if c != target])
    X, y = x[rows][:, drivers], x[rows, target]
    linear = LinearRegression().fit(X, y)
    pick = np.random.default_rng(seed).permutation(len(rows))[:max_rows]
    if nonlinear == "gbt":
        model = HistGradientBoostingRegressor(random_state=seed)
    elif nonlinear == "mlp":
        model = MLPRegressor(hidden_layer_sizes=(64, 64), early_stopping=True, max_iter=200, random_state=seed)
    else:
        raise ValueError(f"nonlinear must be 'gbt' or 'mlp', got {nonlinear!r}")
    model.fit(X[pick], (y - linear.predict(X))[pick])
    return Decomposition(target, drivers, linear, model)


class CrossSensorDetector:
    """Usage:

        det = CrossSensorDetector(targets).fit(split.normal, train_rows, val_rows)
        scores = det.score_series(split.test, rows)

    targets: the column indices to predict (on SWaT, the 17 continuous
    sensors; on/off actuators are drivers only). history = 0: point-wise,
    like plain PCA.
    """
    history = 0

    def __init__(self, targets, seed: int = 0):
        self.targets = list(targets)
        self.seed = seed

    def fit(self, x: np.ndarray, train: np.ndarray, val: np.ndarray) -> "CrossSensorDetector":
        """One decomposition per target on the training rows; each target's
        error spread on the validation rows standardises its score."""
        self.models_ = [fit_decomposition(x, t, train, seed=self.seed) for t in self.targets]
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
