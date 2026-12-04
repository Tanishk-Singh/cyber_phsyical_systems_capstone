"""Tests for the cross-sensor detector on the made-up plant of
test_injection.py (y = a + b^2 - 1 + noise; no dataset needed)."""
import numpy as np

from ics_tsfm.injection import smoothed_nonlinear_part, swap_segment
from ics_tsfm.models.cross_sensor import CrossSensorDetector
from tests.test_injection import made_up_plant


def test_scores_are_standardised_on_validation_and_nan_where_not_scored():
    x = made_up_plant()
    det = CrossSensorDetector([2]).fit(x, np.arange(0, 40_000), np.arange(40_000, 50_000))
    scores = det.score_series(x, np.arange(40_000, 50_000))
    assert np.isnan(scores[:40_000]).all() and np.isnan(scores[50_000:]).all()
    # on the validation rows each sensor's error has unit spread (its mean is about 0)
    assert abs(np.sqrt((det.errors(x, np.arange(40_000, 50_000)) ** 2).mean()) - 1) < 0.05


def test_it_sees_the_swap_that_keeps_linear_relations():
    x = made_up_plant()
    det = CrossSensorDetector([2]).fit(x, np.arange(0, 40_000), np.arange(40_000, 45_000))
    nl = smoothed_nonlinear_part(det.models_[0], x, 1)
    swapped = x.copy()
    swapped[50_000:51_000, 2] = swap_segment(x[:, 2], nl, (50_000, 51_000), donor=46_000,
                                             value_range=(-np.inf, np.inf), blend=1)
    rows = np.arange(50_000, 51_000)
    before = det.score_series(x, rows)[rows].mean()
    after = det.score_series(swapped, rows)[rows].mean()
    assert after > 3 * before
