"""Tests for the gapped forecast detector (gapped.py) with fake forecasters:
no model download, CPU, about a second. The Chronos-2 covariate input is
tested against the real model in test_chronos2.py."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from ics_tsfm.models.tsfm import (GappedForecastDetector, LastValueTargetForecaster, TimeLimitReached,
                                  origin_grid, position_spread, standardise)


def seconds(n, gap_after=None, gap=82):
    """One timestamp per second; with gap_after, the recording jumps `gap`
    seconds after that row, like the SWaT Attack file."""
    t = np.datetime64("2015-12-28T10:00:00") + np.arange(n).astype("timedelta64[s]")
    if gap_after is not None:
        t[gap_after + 1:] += np.timedelta64(gap, "s")
    return t


def coded(n=120, n_cols=5):
    """x[r, c] = 1000 r + c: every value tells you its row and column."""
    return (1000.0 * np.arange(n)[:, None] + np.arange(n_cols)).astype(np.float32)


def decode(values):
    v = np.rint(np.asarray(values, np.float64)).astype(np.int64)
    return v // 1000, v % 1000


class Spy(LastValueTargetForecaster):
    """Remembers every task it is given."""

    def __init__(self):
        self.tasks = []

    def predict_target(self, target, horizon, past_covariates=None, future_covariates=None):
        for i in range(len(target)):
            self.tasks.append((target[i].copy(),
                               None if past_covariates is None else past_covariates[i].copy(),
                               None if future_covariates is None else future_covariates[i].copy(), horizon))
        return super().predict_target(target, horizon)


class SumOfInputs:
    """Forecasts every step as the sum of everything it was shown: any change
    to an input changes the forecast, and nothing else does."""

    def __init__(self):
        self.tasks = 0

    def predict_target(self, target, horizon, past_covariates=None, future_covariates=None):
        self.tasks += len(target)
        total = target.astype(np.float64).sum(axis=1)
        if past_covariates is not None:
            total += past_covariates.sum(axis=(1, 2)) + future_covariates.sum(axis=(1, 2))
        return np.repeat(total[:, None], horizon, axis=1).astype(np.float32)

    def config(self):
        return {"forecaster": "sum_of_inputs"}


def flat(det, forecasts):
    """(n_rows, n_targets) forecasts in the order of det.judged_rows."""
    return forecasts.transpose(0, 2, 1).reshape(-1, len(det.targets))


# --- the grid ---------------------------------------------------------------------------


def test_the_grid_matches_the_worked_example_in_the_docstring():
    det = GappedForecastDetector(LastValueTargetForecaster(), [0], context=4, min_age=3, block=2)
    assert det.horizon == 4 and det.history == 6
    origins = det.origins(seconds(14))
    assert origins.tolist() == [4, 6, 8, 10]
    rows, position = det.judged_rows(origins)
    assert rows.tolist() == list(range(6, 14))
    assert position.tolist() == [0, 1] * 4


def test_the_grid_restarts_after_a_gap_and_no_window_crosses_it():
    t = seconds(40, gap_after=19)   # stretches: rows 0-19 and 20-39
    origins = origin_grid(t, context=4, horizon=4, block=2)
    assert origins.tolist() == [4, 6, 8, 10, 12, 14, 16, 24, 26, 28, 30, 32, 34, 36]
    for o in origins:   # rows [o - 4, o + 4) on one side of the gap
        assert (o + 4 <= 20) or (o - 4 >= 20)


def test_a_stretch_too_short_for_one_window_gets_no_origin():
    assert len(origin_grid(seconds(7), context=4, horizon=4, block=2)) == 0


# --- what each forecast is shown --------------------------------------------------------


@pytest.mark.parametrize("covariates", [True, False])
def test_every_task_sees_exactly_the_promised_rows_and_columns(covariates):
    x = coded(60, 5)
    spy = Spy()
    det = GappedForecastDetector(spy, targets=[1, 3], context=6, min_age=4, block=3, covariates=covariates,
                                 batch_origins=2)
    origins = det.origins(seconds(60))
    det.predict(x, origins)
    assert len(spy.tasks) == 2 * len(origins)
    for i, (target, past, future, horizon) in enumerate(spy.tasks):
        o, j = origins[i // 2], [1, 3][i % 2]
        assert horizon == 6
        rows, cols = decode(target)
        assert rows.tolist() == list(range(o - 6, o)) and (cols == j).all()   # own past only, up to o - 1
        if not covariates:
            assert past is None and future is None
            continue
        others = [c for c in range(5) if c != j]
        for part, expected_rows in ((past, range(o - 6, o)), (future, range(o, o + 6))):
            rows, cols = decode(part)
            assert (cols == np.array(others)[:, None]).all()                     # every column but the target
            assert (rows == np.array(list(expected_rows))[None, :]).all()


@pytest.mark.parametrize("min_age, block", [(1, 10), (31, 10), (30, 1)])
def test_each_row_is_judged_once_from_an_own_value_min_age_plus_position_old(min_age, block):
    x = coded(400, 3)
    det = GappedForecastDetector(LastValueTargetForecaster(), targets=[0, 2], context=16, min_age=min_age,
                                 block=block)
    origins = det.origins(seconds(400))
    rows, position, err = det.errors(x, origins, det.predict(x, origins))
    assert np.array_equal(rows, np.arange(rows[0], rows[-1] + 1))   # every row once, none skipped
    assert rows[0] == det.history
    newest_own = x[rows - (min_age + position)][:, [0, 2]]
    assert np.array_equal(err, x[rows][:, [0, 2]] - newest_own)


# --- the gap: a spoof younger than it cannot be copied ------------------------------------


def test_a_change_younger_than_the_gap_never_reaches_the_judged_sensors_forecast():
    x = np.random.default_rng(0).normal(size=(300, 4)).astype(np.float32)
    spoofed = x.copy()
    t0, j = 150, 1
    spoofed[t0, j] += 5.0
    det = GappedForecastDetector(SumOfInputs(), targets=[0, 1, 2], context=16, min_age=31, block=10)
    origins = det.origins(seconds(300))
    rows, _ = det.judged_rows(origins)
    origin_of_row = np.repeat(origins, det.block)
    before, after = flat(det, det.predict(x, origins)), flat(det, det.predict(spoofed, origins))
    own = before[:, j] != after[:, j]
    # the spoofed value is in sensor 1's OWN history only for origins o with t0 < o <= t0 + 16,
    # and those judge rows o + 30 ... o + 39: never a row less than 31 s after the spoof
    assert np.array_equal(own, np.isin(origin_of_row, origins[(origins > t0) & (origins <= t0 + 16)]))
    assert own.any() and rows[own].min() >= t0 + 31
    # the other sensors' forecasts react at the spoofed second itself: it is a witness for them
    assert (before[:, 0] != after[:, 0])[rows == t0].all()


def test_without_the_gap_the_spoof_is_copied_within_one_block():
    x = np.random.default_rng(0).normal(size=(300, 2)).astype(np.float32)
    spoofed = x.copy()
    spoofed[150, 0] += 5.0
    det = GappedForecastDetector(SumOfInputs(), targets=[0], context=16, min_age=1, block=10, covariates=False)
    origins = det.origins(seconds(300))   # 16, 26, ..., so origin 146 judges rows 146-155 from rows up to 145
    rows, _ = det.judged_rows(origins)
    own = flat(det, det.predict(x, origins))[:, 0] != flat(det, det.predict(spoofed, origins))[:, 0]
    # origins 156 and 166 have row 150 in their 16-row own history: rows 156 ... 175
    assert np.array_equal(own, (rows >= 156) & (rows <= 175))


# --- long runs -----------------------------------------------------------------------------


def test_batch_and_chunk_sizes_do_not_change_the_forecasts():
    x = np.random.default_rng(1).normal(size=(400, 4)).astype(np.float32)
    origins = origin_grid(seconds(400), 16, 40, 10)
    ref = GappedForecastDetector(SumOfInputs(), [0, 2], context=16).predict(x, origins)
    other = GappedForecastDetector(SumOfInputs(), [0, 2], context=16, batch_origins=3, chunk_origins=5,
                                   verbose=False).predict(x, origins)
    assert np.array_equal(ref, other)


def test_an_interrupted_run_recomputes_only_the_missing_chunk(tmp_path):
    x = np.random.default_rng(2).normal(size=(600, 3)).astype(np.float32)
    det = GappedForecastDetector(SumOfInputs(), [0, 1], context=16, chunk_origins=10, verbose=False)
    origins = det.origins(seconds(600))
    full = det.predict(x, origins, cache_dir=tmp_path)
    n_chunks = -(-len(origins) // 10)
    assert len(list(tmp_path.glob("chunk_*.npy"))) == n_chunks
    (tmp_path / "chunk_00002.npy").unlink()   # pretend the run died here

    again = GappedForecastDetector(SumOfInputs(), [0, 1], context=16, chunk_origins=10, verbose=False)
    assert np.array_equal(full, again.predict(x, origins, cache_dir=tmp_path))
    assert again.forecaster.tasks == 10 * 2   # one chunk: 10 origins x 2 targets


def test_a_time_limit_stops_between_chunks_and_the_run_continues_later(tmp_path):
    x = np.random.default_rng(3).normal(size=(600, 3)).astype(np.float32)
    origins = origin_grid(seconds(600), 16, 40, 10)
    full = GappedForecastDetector(SumOfInputs(), [0], context=16, chunk_origins=10).predict(x, origins)

    class DeadlineDuringFirstChunk(SumOfInputs):
        def predict_target(self, *args, **kwargs):
            det.deadline = time.time() - 1   # the limit passes while chunk 1 is being computed
            return super().predict_target(*args, **kwargs)

    det = GappedForecastDetector(DeadlineDuringFirstChunk(), [0], context=16, chunk_origins=10, verbose=False)
    with pytest.raises(TimeLimitReached, match="1 of"):
        det.predict(x, origins, cache_dir=tmp_path)
    assert [f.name for f in tmp_path.glob("chunk_*.npy")] == ["chunk_00000.npy"]
    again = GappedForecastDetector(SumOfInputs(), [0], context=16, chunk_origins=10, verbose=False)
    assert np.array_equal(full, again.predict(x, origins, cache_dir=tmp_path))
    assert again.forecaster.tasks == len(origins) - 10


def test_a_cache_folder_refuses_a_different_run(tmp_path):
    x = np.random.default_rng(4).normal(size=(300, 3)).astype(np.float32)
    origins = origin_grid(seconds(300), 16, 40, 10)
    GappedForecastDetector(SumOfInputs(), [0], context=16).predict(x, origins, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="min_age"):
        GappedForecastDetector(SumOfInputs(), [0], context=16, min_age=30).predict(x, origins, cache_dir=tmp_path)
    with pytest.raises(ValueError, match="x_sha1"):
        GappedForecastDetector(SumOfInputs(), [0], context=16).predict(x + 1, origins, cache_dir=tmp_path)


def test_origins_outside_the_file_and_bad_settings_are_refused():
    x = np.zeros((100, 3), np.float32)
    det = GappedForecastDetector(SumOfInputs(), [0], context=16)   # horizon 40
    with pytest.raises(ValueError):
        det.predict(x, np.array([10]))    # fewer than 16 rows before it
    with pytest.raises(ValueError):
        det.predict(x, np.array([70]))    # its 40 forecast rows run past the end
    with pytest.raises(ValueError):
        GappedForecastDetector(SumOfInputs(), [0], min_age=0)
    with pytest.raises(ValueError):
        GappedForecastDetector(SumOfInputs(), [1, 1])


# --- files that differ in a few rows (the swap files) ------------------------------------


@pytest.mark.parametrize("covariates", [True, False])
def test_changed_tasks_are_exactly_the_tasks_whose_inputs_changed(covariates):
    rng = np.random.default_rng(5)
    x = rng.normal(size=(500, 4)).astype(np.float32)
    det = GappedForecastDetector(SumOfInputs(), [0, 2, 3], context=16, covariates=covariates)
    origins = det.origins(seconds(500))
    for _ in range(20):
        new = x.copy()
        for _ in range(rng.integers(1, 4)):
            new[rng.integers(0, 500), rng.integers(0, 4)] += 1.0
        ref_inputs, new_inputs = det.task_inputs(x, origins), det.task_inputs(new, origins)
        brute = np.zeros(len(origins) * 3, bool)
        for a, b in zip(ref_inputs, new_inputs):
            if a is not None:
                brute |= (a != b).reshape(len(a), -1).any(axis=1)
        assert np.array_equal(det.changed_tasks(x, new, origins).ravel(), brute)


def test_recomputing_only_the_changed_tasks_equals_recomputing_everything():
    rng = np.random.default_rng(6)
    x = rng.normal(size=(500, 4)).astype(np.float32)
    new = x.copy()
    new[200:230, 1] += 2.0   # an injected segment on sensor 1
    det = GappedForecastDetector(SumOfInputs(), [0, 1, 2], context=16, verbose=False)
    origins = det.origins(seconds(500))
    ref = det.predict(x, origins)
    det.forecaster.tasks = 0
    merged = det.predict_changed(x, new, origins, ref)
    redone_origins = det.changed_tasks(x, new, origins).any(axis=1).sum()
    assert det.forecaster.tasks == 3 * redone_origins < 3 * len(origins)
    assert np.array_equal(merged, det.predict(new, origins))


# --- scores ------------------------------------------------------------------------------


def test_position_spread_and_standardise_by_hand():
    errors = np.array([[1, 2], [3, 0], [-1, -2], [7, 4], [100, 100], [np.nan, np.nan]], np.float32)
    position = np.array([0, 1, 0, 1, 0, -1])
    use = np.array([True, True, True, True, False, False])   # row 4 is a training row
    spread = position_spread(errors, position, use, block=2)
    # position 0: std of [1, -1] and [2, -2]; position 1: std of [3, 7] and [0, 4]
    np.testing.assert_allclose(spread, [[1, 2], [2, 2]])
    z = standardise(errors, position, spread)
    np.testing.assert_allclose(z[:5], [[1, 1], [1.5, 0], [1, 1], [3.5, 2], [100, 50]])
    assert np.isnan(z[5]).all()


def test_a_sensor_without_variation_at_some_position_is_refused():
    errors = np.array([[1, 5], [-1, 5], [2, 1], [0, 3]], np.float32)
    with pytest.raises(ValueError, match=r"sensors \[1\]"):
        position_spread(errors, np.array([0, 0, 1, 1]), np.ones(4, bool), block=2)


# --- the run script's export -------------------------------------------------------------


def test_export_writes_the_w2_style_and_the_mean_error_views(tmp_path, monkeypatch):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "tsfm"))
    import run_swat_chronos2_gapped as run
    from ics_tsfm.data.split import assign_blocks
    from ics_tsfm.data.swat_preprocess import BLOCK_ROWS, VAL_SHARE

    rng = np.random.default_rng(7)
    arm = tmp_path / "D_I128_float32"
    arm.mkdir()
    n = 3 * BLOCK_ROWS * 5   # enough rows for validation blocks
    is_val = assign_blocks(n, BLOCK_ROWS, VAL_SHARE, run.SPLIT_SEED)
    for f, rows in (("normal", n), ("attack", 1000)):
        e = rng.normal(size=(rows, 2)).astype(np.float32)
        pos = np.tile(np.arange(10), rows // 10).astype(np.int8)
        e[:20], pos[:20] = np.nan, -1   # not judged
        np.save(arm / f"{f}_errors.npy", e)
        np.save(arm / f"{f}_position.npy", pos)
    e, pos = np.load(arm / "normal_errors.npy"), np.load(arm / "normal_position.npy")
    spread = position_spread(e, pos, is_val, 10)
    np.save(arm / "spread.npy", spread)
    (arm / "summary.json").write_text(json.dumps({"arm": "D", "description": "test", "context": 128, "min_age": 31,
                                                  "block": 10, "covariates": True, "columns": ["a", "b"]}))
    monkeypatch.setattr(run, "REPO_ROOT", tmp_path)   # rel() paths inside the temporary folder
    run.export_arm(arm, tmp_path / "errors", "chronos2_gapped_D_I128", "Chronos-2 gapped D")

    out = tmp_path / "errors" / "chronos2_gapped_D_I128"
    assert json.loads((out / "summary.json").read_text())["combine"] == "max"
    assert json.loads((tmp_path / "errors" / "chronos2_gapped_D_I128_mae" / "summary.json").read_text())["combine"] \
        == "mean"
    a_e, a_pos = np.load(arm / "attack_errors.npy"), np.load(arm / "attack_position.npy")
    np.testing.assert_allclose(np.load(out / "attack.npy")[20:], np.abs(a_e[20:]) / spread[a_pos[20:]], rtol=1e-6)
    assert np.isnan(np.load(out / "attack.npy")[:20]).all()
    np.testing.assert_array_equal(np.load(tmp_path / "errors" / "chronos2_gapped_D_I128_mae" / "attack.npy"),
                                  np.abs(a_e))
