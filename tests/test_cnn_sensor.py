"""Tests for the one-sensor CNN with an optional gap (sensor.py), on small
made-up data (CPU, a few seconds)."""
import numpy as np
import pytest
import torch

from ics_tsfm.models.cnn import ConvNet, SensorCNNDetector


def waves(n=3000, seed=0):
    """Three columns: two slow waves and their sum, plus a little noise."""
    t = np.arange(n)
    rng = np.random.default_rng(seed)
    a, b = np.sin(t / 15), np.cos(t / 23)
    x = np.column_stack([a, b, a + b])
    return (x + 0.02 * rng.normal(size=x.shape)).astype(np.float32)


def small(target=2, min_age=1, seed=0, **kw):
    params = dict(history=20, layers=2, filters=8, batch_size=64, max_epochs=15, patience=3, seed=seed,
                  device="cpu", verbose=False)
    params.update(kw)
    return SensorCNNDetector(target, min_age, **params)


def predict(det, x, anchors):
    with torch.no_grad():
        det.model_.eval()
        return det.model_(det._gather(torch.as_tensor(x), torch.as_tensor(anchors))[0])[:, 0].numpy()


def test_one_sensor_network_has_one_output():
    assert ConvNet(n_columns=36, history=200, n_outputs=1)(torch.zeros(5, 200, 36)).shape == (5, 1)


def test_the_window_hides_exactly_the_targets_last_min_age_minus_1_rows():
    """The worked example in the docstring: history 6, min_age 3, target 1, row 10."""
    x = np.arange(20 * 3, dtype=np.float32).reshape(20, 3) + 1   # no zeros anywhere
    det = SensorCNNDetector(target=1, min_age=3, history=6, layers=2, device="cpu")
    windows, target = det._gather(torch.as_tensor(x), torch.tensor([10]))
    expected = x[4:10].copy()
    expected[-2:, 1] = 0.0   # rows 8 and 9 of column 1
    assert np.array_equal(windows[0].numpy(), expected)
    assert target.numpy().tolist() == [[x[10, 1]]]


def test_with_min_age_1_nothing_is_hidden():
    x = waves(100)
    det = small(min_age=1)
    windows, _ = det._gather(torch.as_tensor(x), torch.tensor([50]))
    assert np.array_equal(windows[0].numpy(), x[30:50])


def test_a_change_inside_the_gap_never_reaches_the_prediction():
    x = waves(600)
    det = small(target=2, min_age=5).fit(x, np.arange(20, 450), np.arange(450, 600))
    i = 500
    hidden = x.copy()
    hidden[i - 4:i, 2] += 3.0          # the target's last 4 rows before i: hidden
    older = x.copy()
    older[i - 5, 2] += 3.0             # 5 rows old: visible
    witness = x.copy()
    witness[i - 1, 0] += 3.0           # another column's last row: visible
    base = predict(det, x, [i])
    assert np.array_equal(predict(det, hidden, [i]), base)
    assert not np.array_equal(predict(det, older, [i]), base)
    assert not np.array_equal(predict(det, witness, [i]), base)


def test_training_learns_the_sensor_from_the_others_and_errors_are_signed():
    x = waves()
    det = small(target=2, min_age=10).fit(x, np.arange(20, 2400), np.arange(2400, 3000))
    rows = np.arange(2400, 3000)
    err = det.signed_errors(x, rows)
    # column 2 = column 0 + column 1: far better than guessing its mean (measured: 0.10 against 0.8)
    assert err.shape == (600,) and np.abs(err).mean() < 0.3 * np.abs(x[rows, 2] - x[:2400, 2].mean()).mean()
    np.testing.assert_allclose(err, x[rows, 2] - predict(det, x, rows), atol=1e-6)


def test_save_and_load_give_the_same_predictions(tmp_path):
    x = waves(600)
    det = small(target=1, min_age=7).fit(x, np.arange(20, 450), np.arange(450, 600))
    det.save(tmp_path / "model.pt")
    again = SensorCNNDetector.load(tmp_path / "model.pt", n_columns=3, device="cpu")
    assert (again.target, again.min_age) == (1, 7)
    rows = np.arange(450, 600)
    np.testing.assert_array_equal(again.signed_errors(x, rows), det.signed_errors(x, rows))


def test_a_gap_longer_than_the_window_is_refused():
    with pytest.raises(ValueError, match="min_age"):
        small(min_age=21)


def test_with_now_the_window_runs_to_row_i_and_hides_the_targets_last_min_age_rows():
    """The now=True worked example in the docstring: history 6, min_age 3, target 1, row 10."""
    x = np.arange(20 * 3, dtype=np.float32).reshape(20, 3) + 1   # no zeros anywhere
    det = SensorCNNDetector(target=1, min_age=3, now=True, history=6, layers=2, device="cpu")
    windows, target = det._gather(torch.as_tensor(x), torch.tensor([10]))
    expected = x[4:11].copy()
    expected[-3:, 1] = 0.0   # rows 8, 9 and 10 of column 1; row 10 of columns 0 and 2 stays
    assert np.array_equal(windows[0].numpy(), expected)
    assert target.numpy().tolist() == [[x[10, 1]]]


def test_with_now_and_min_age_1_only_the_targets_row_i_is_hidden():
    x = waves(100) + 5.0   # no zeros
    det = small(target=2, min_age=1, now=True)
    windows, _ = det._gather(torch.as_tensor(x), torch.tensor([50]))
    expected = x[30:51].copy()
    expected[-1, 2] = 0.0
    assert np.array_equal(windows[0].numpy(), expected)


def test_with_now_the_others_current_row_reaches_the_prediction_and_the_targets_never_does():
    x = waves(600)
    det = small(target=2, min_age=5, now=True).fit(x, np.arange(20, 450), np.arange(450, 600))
    assert det.model_.head.in_features == (20 + 1 - 2 * 2) * 8   # the window is history + 1 rows
    i = 500
    hidden = x.copy()
    hidden[i - 4:i + 1, 2] += 3.0      # the target's rows i-4 to i, row i included: hidden
    older = x.copy()
    older[i - 5, 2] += 3.0             # 5 rows old: visible
    witness = x.copy()
    witness[i, 0] += 3.0               # another column at row i itself: visible
    base = predict(det, x, [i])
    assert np.array_equal(predict(det, hidden, [i]), base)
    assert not np.array_equal(predict(det, older, [i]), base)
    assert not np.array_equal(predict(det, witness, [i]), base)


def test_save_and_load_keep_now(tmp_path):
    x = waves(600)
    det = small(target=1, min_age=7, now=True).fit(x, np.arange(20, 450), np.arange(450, 600))
    det.save(tmp_path / "model.pt")
    again = SensorCNNDetector.load(tmp_path / "model.pt", n_columns=3, device="cpu")
    assert (again.target, again.min_age, again.now) == (1, 7, True)
    rows = np.arange(450, 600)
    np.testing.assert_array_equal(again.signed_errors(x, rows), det.signed_errors(x, rows))


def test_networks_saved_before_now_existed_load_as_they_were(tmp_path):
    """The lab's standard and gapped networks were saved without "now" in their config."""
    x = waves(600)
    det = small(target=1, min_age=7).fit(x, np.arange(20, 450), np.arange(450, 600))
    det.save(tmp_path / "model.pt")
    ckpt = torch.load(tmp_path / "model.pt", weights_only=False)
    del ckpt["config"]["now"]
    torch.save(ckpt, tmp_path / "old.pt")
    again = SensorCNNDetector.load(tmp_path / "old.pt", n_columns=3, device="cpu")
    assert again.now is False
    rows = np.arange(450, 600)
    np.testing.assert_array_equal(again.signed_errors(x, rows), det.signed_errors(x, rows))
