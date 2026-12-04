"""Tests for per-sensor recentring and the per-sensor errors it needs (small
made-up data, no dataset). The baseline is checked against a brute-force
loop, and the per-sensor errors against each model's own score."""
import numpy as np

from ics_tsfm.detect.recentre import COMBINE, recentre, trailing_median
from ics_tsfm.models.pca import PCADetector
from tests.test_cnn import small, waves


def brute_force(errors, window, lag, min_periods):
    """max(e - median over rows [t - lag - window, t - lag), 0), one row at a time."""
    out = np.full(errors.shape, np.nan)
    for t in range(len(errors)):
        lo, hi = max(0, t - lag - window), t - lag
        if hi <= 0:
            continue
        past = errors[lo:hi]
        for j in range(errors.shape[1]):
            scored = past[~np.isnan(past[:, j]), j]
            if len(scored) >= min_periods and not np.isnan(errors[t, j]):
                out[t, j] = max(errors[t, j] - np.median(scored), 0.0)
    return out


def test_matches_the_brute_force_definition_with_gaps():
    rng = np.random.default_rng(0)
    e = rng.random((300, 3))
    e[50:60] = np.nan                 # unscored rows (a recording gap)
    e[200, 1] = np.nan
    for window, lag, min_p in ((40, 10, 5), (25, 0, 25), (60, 30, 1)):
        assert np.allclose(recentre(e, window, lag, min_p), brute_force(e, window, lag, min_p), equal_nan=True)


def test_future_rows_never_change_a_baseline():
    rng = np.random.default_rng(1)
    e = rng.random((200, 2))
    changed = e.copy()
    changed[120:] += 100              # rows at and after 120 change
    a, b = recentre(e, 30, 10, 5), recentre(changed, 30, 10, 5)
    assert np.array_equal(a[:120], b[:120], equal_nan=True)


def test_a_steady_level_shift_is_removed_and_a_jump_is_kept():
    e = np.r_[np.ones(500), 5 * np.ones(500)][:, None]   # drift: the level steps up and stays
    r = recentre(e, 100, 20, 10)
    assert np.all(r[700:] == 0)                          # long after the step: back to zero
    assert np.all(r[500:520] == 4)                       # right after it: the step shows in full


def test_one_sided_errors_below_their_baseline_count_as_zero():
    e = np.r_[5 * np.ones(200), np.ones(100)][:, None]   # after an attack the errors fall back
    assert np.all(recentre(e, 50, 10, 5)[200:] == 0)


def test_reusing_the_median_gives_the_same_result():
    e = np.random.default_rng(2).random((400, 4))
    med = trailing_median(e, 60, 10)
    for lag in (0, 15, 45):
        assert np.array_equal(recentre(e, 60, lag, 10, median=med), recentre(e, 60, lag, 10), equal_nan=True)


def test_pca_sensor_errors_add_up_to_its_score():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2000, 5))
    x[:, 3] = x[:, 0] + 0.1 * x[:, 3]
    for window in (1, 7):
        det = PCADetector(window=window, n_components=2).fit(x, np.arange(window - 1, 1500))
        anchors = np.arange(1500, 2000)
        per_sensor = det.sensor_errors(x, anchors)
        assert per_sensor.shape == (500, 5)
        assert np.allclose(COMBINE["sum"](per_sensor), det.score(x, anchors))


def test_cnn_sensor_errors_average_to_its_score():
    x = waves()
    det = small().fit(x, np.arange(20, 2000), np.arange(2000, 2400))
    anchors = np.arange(2400, 3000)
    per_sensor = det.sensor_errors(x, anchors)
    assert per_sensor.shape == (600, 2)
    assert np.allclose(COMBINE["mean"](per_sensor), det.score(x, anchors), rtol=1e-5)
