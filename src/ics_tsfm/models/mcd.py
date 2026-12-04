"""MCD detector: distance from normal under a robust covariance.

How it detects anomalies
------------------------
Fit the mean and covariance of normal rows with the Minimum Covariance
Determinant (Rousseeuw 1984; sklearn's FastMCD): the covariance of the most
tightly clustered `support_fraction` of training rows, so rare odd training
rows do not stretch it. A row's score is its squared Mahalanobis distance
from that centre: how many 'normal spreads' away it sits once correlations
between sensors are accounted for. It is PCA's statistical cousin: PCA
scores what the main directions cannot rebuild, MCD scores distance in all
directions, each weighted by how much normal rows vary along it.

support_fraction 0.8 is TSB-AD's tuned value (Liu & Paparrizos 2024; on SWaT
MCD scored 0.54 VUS-PR against PCA's 0.45).

Columns that never move on the training rows (on SWaT P102, P204, P206,
P402, P403, UV401, P501 after the startup cutoff) make the covariance
singular. They are left out of the covariance and scored the way PCA scores
them: their squared deviation from the training value is added to the
distance, so an attack that switches one on still counts. The FastMCD fit
uses a random subset of at most `max_rows` training rows (its cost grows with
the rows; the covariance of 36 columns is well determined by 100,000).
"""
import numpy as np
from sklearn.covariance import MinCovDet


class MCDDetector:
    """Usage:

        det = MCDDetector().fit(split.normal, train_rows)
        test_scores = det.score_series(split.test, rows)
    """
    history = 0

    def __init__(self, support_fraction: float | None = 0.8, max_rows: int = 100_000, seed: int = 0):
        self.support_fraction, self.max_rows, self.seed = support_fraction, max_rows, seed

    def fit(self, x: np.ndarray, rows: np.ndarray) -> "MCDDetector":
        train = x[np.asarray(rows)]
        self.constant_ = train.std(axis=0) == 0
        self.constant_value_ = train[0, self.constant_]
        pick = np.random.default_rng(self.seed).permutation(len(train))[:self.max_rows]
        self.mcd_ = MinCovDet(support_fraction=self.support_fraction, random_state=self.seed).fit(
            train[pick][:, ~self.constant_])
        return self

    def score(self, x: np.ndarray, rows) -> np.ndarray:
        """Squared robust Mahalanobis distance, plus the constant columns' squared deviation."""
        sample = x[np.asarray(rows)]
        moving = self.mcd_.mahalanobis(sample[:, ~self.constant_])
        still = ((sample[:, self.constant_] - self.constant_value_) ** 2).sum(axis=1)
        return moving + still

    def score_series(self, x: np.ndarray, rows) -> np.ndarray:
        """One score per row of `x`: the score at each row given, NaN elsewhere."""
        series = np.full(len(x), np.nan)
        series[rows] = self.score(x, rows)
        return series
