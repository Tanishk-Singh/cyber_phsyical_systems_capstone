"""Tests for the cross-sensor detector on the made-up plant of
test_injection.py (y = a + b^2 - 1 + noise; no dataset needed)."""
import numpy as np

from ics_tsfm.injection import smoothed_nonlinear_part, swap_segment
from ics_tsfm.models.cross_sensor import CrossSensorDetector, fit_decomposition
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


def test_lagged_decomposition_uses_the_drivers_past():
    rng = np.random.default_rng(1)
    a = rng.normal(size=20_000)
    b = rng.normal(size=20_000)
    # y depends on a 10 rows ago (linear) and on b now (nonlinear): only a lagged model explains it
    y = np.r_[np.zeros(10), a[:-10]] + b ** 2 - 1 + 0.05 * rng.normal(size=20_000)
    x = np.c_[a, b, y]
    rows = np.arange(100, 15_000)
    same_second = fit_decomposition(x, 2, rows)
    lagged = fit_decomposition(x, 2, rows, lags=(0, 10))
    held = np.arange(15_000, 20_000)
    assert lagged.lags == (0, 10) and same_second.lags == (0,)
    assert np.std(lagged.residual(x, held)) < 0.5 * np.std(same_second.residual(x, held))


def test_chunked_parts_match_one_pass():
    x = made_up_plant(8000)
    dec = fit_decomposition(x, 2, np.arange(50, 6000), lags=(0, 5))
    rows = np.arange(6000, 8000)
    lin_a, nl_a = dec.parts(x, rows)
    lin_b, nl_b = dec.parts(x, rows, chunk=333)
    assert np.allclose(lin_a, lin_b) and np.allclose(nl_a, nl_b)


def test_own_past_after_a_gap_and_the_history_it_needs():
    x = made_up_plant(6000)
    det = CrossSensorDetector([2], lags=(0, 5), own_lags=(20, 30))
    assert det.history == 30
    det.fit(x, np.arange(30, 4000), np.arange(4000, 5000))
    assert det.models_[0].own_lags == (20, 30)
    assert np.isfinite(det.score_series(x, np.arange(5000, 6000))[5000:]).all()


def test_the_value_being_judged_is_never_an_input():
    import pytest
    with pytest.raises(ValueError, match="own_lags may not contain 0"):
        fit_decomposition(made_up_plant(2000), 2, np.arange(10, 1500), own_lags=(0, 5))


def test_linear_only_misses_what_the_trees_catch():
    x = made_up_plant()                 # y = a + b^2 - 1: the b^2 part is nonlinear
    train, val, held = np.arange(0, 40_000), np.arange(40_000, 45_000), np.arange(45_000, 60_000)
    full = CrossSensorDetector([2]).fit(x, train, val)
    linear = CrossSensorDetector([2], nonlinear="none").fit(x, train, val)
    assert linear.models_[0].nonlinear is None
    assert linear.spread_[0] > 3 * full.spread_[0]          # the linear part alone leaves b^2 in its error
