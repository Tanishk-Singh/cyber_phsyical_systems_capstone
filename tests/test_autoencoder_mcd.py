"""Tests for the autoencoder and MCD detectors on small made-up data (CPU,
a few seconds; no dataset needed)."""
import numpy as np
import pytest
import torch
from sklearn.covariance import EmpiricalCovariance

from ics_tsfm.models.autoencoder import AutoencoderDetector, fung_layer_sizes
from ics_tsfm.models.mcd import MCDDetector


def correlated(n=6000, seed=0):
    """Five columns driven by two hidden factors (one through a square), plus noise."""
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(n, 2))
    x = np.column_stack([f[:, 0], f[:, 1], f[:, 0] + f[:, 1], f[:, 0] ** 2 - 1, f[:, 0] - f[:, 1]])
    return (x + 0.05 * rng.normal(size=x.shape)).astype(np.float32)


def linear_sizes(det, n_inputs):
    return [(m.in_features, m.out_features) for m in det._build(n_inputs).modules() if isinstance(m, torch.nn.Linear)]


def test_fung_sizes_match_his_linspace_rule():
    assert fung_layer_sizes(36, 5, 2) == [32, 28, 25, 21, 18]


def test_both_published_architectures():
    fung = linear_sizes(AutoencoderDetector(device="cpu"), 36)
    assert [a for a, _ in fung] == [36, 32, 28, 25, 21, 18, 21, 25, 28, 32]
    assert fung[-1] == (32, 36)
    tsbad = AutoencoderDetector(hidden=(128, 64), batch_norm=True, dropout=0.2, device="cpu")
    assert linear_sizes(tsbad, 36) == [(36, 128), (128, 64), (64, 128), (128, 36)]


@pytest.mark.parametrize("kw", [{}, {"batch_norm": True, "dropout": 0.1, "weight_decay": 1e-5}])
def test_autoencoder_learns_normal_rows_and_flags_a_broken_relationship(kw):
    x = correlated()
    # 5 toy columns: Fung's linspace sizes would be 2-4 units wide and learn too slowly for a quick test
    # (they are checked in test_both_published_architectures); this checks the training loop itself
    det = AutoencoderDetector(hidden=(16, 8), batch_size=64, max_epochs=40, patience=5, device="cpu",
                              verbose=False, **kw)
    det.fit(x, np.arange(0, 4000), np.arange(4000, 5000))
    assert det.history_[det.best_epoch_ - 1]["val_loss"] < 0.2 * det.history_[0]["val_loss"]
    broken = x.copy()
    broken[5000:5500, 3] = -broken[5000:5500, 3]          # the square relation breaks
    rows = np.arange(5000, 5500)
    assert det.score(broken, rows).mean() > 3 * det.score(x, rows).mean()


def test_sensor_errors_average_to_the_score_and_save_load_round_trips(tmp_path):
    x = correlated(3000)
    det = AutoencoderDetector(max_epochs=3, device="cpu", verbose=False).fit(x, np.arange(2000), np.arange(2000, 2500))
    rows = np.arange(2500, 3000)
    assert np.allclose(det.sensor_errors(x, rows).mean(axis=1), det.score(x, rows), rtol=1e-5)
    det.save(tmp_path / "ae.pt")
    again = AutoencoderDetector.load(tmp_path / "ae.pt", x.shape[1], device="cpu")
    assert np.allclose(again.score(x, rows), det.score(x, rows))
    series = det.score_series(x, rows)
    assert np.isnan(series[:2500]).all() and not np.isnan(series[rows]).any()


def test_mcd_matches_mahalanobis_on_clean_data_and_ignores_training_outliers():
    rng = np.random.default_rng(1)
    cov = np.array([[1.0, 0.8, 0.0], [0.8, 1.0, 0.3], [0.0, 0.3, 1.0]])
    x = rng.multivariate_normal(np.zeros(3), cov, size=20_000)
    det = MCDDetector(support_fraction=None).fit(x, np.arange(15_000))
    reference = EmpiricalCovariance().fit(x[:15_000]).mahalanobis(x[15_000:])
    assert np.corrcoef(det.score(x, np.arange(15_000, 20_000)), reference)[0, 1] > 0.99
    dirty = x.copy()
    dirty[:1500] = 20 + rng.normal(size=(1500, 3))       # 10% gross outliers in training
    robust = MCDDetector(support_fraction=0.8).fit(dirty, np.arange(15_000))
    assert np.corrcoef(robust.score(x, np.arange(15_000, 20_000)), reference)[0, 1] > 0.99


def test_mcd_scores_a_column_that_never_moved_in_training():
    rng = np.random.default_rng(2)
    x = np.column_stack([rng.normal(size=5000), rng.normal(size=5000), np.zeros(5000)])
    det = MCDDetector().fit(x, np.arange(4000))
    switched = x.copy()
    switched[4500:, 2] = 3.0                              # an always-off actuator turns on
    rows = np.arange(4500, 5000)
    assert np.allclose(det.score(switched, rows) - det.score(x, rows), 9.0)
