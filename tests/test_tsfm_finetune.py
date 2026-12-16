"""Tests for fine-tuning Chronos-2 on the gapped detector's tasks (finetune.py).

The task tests build Chronos-2's own fine-tuning dataset (no model needed);
the last test fine-tunes the real pinned model for 2 steps on the CPU
(skipped if chronos-forecasting or the cached model is missing; about a
minute).
"""
import numpy as np
import pytest
import torch

pytest.importorskip("chronos")

from chronos.chronos2.dataset import Chronos2Dataset, DatasetMode  # noqa: E402

from ics_tsfm.models.tsfm import GappedForecastDetector, LastValueTargetForecaster  # noqa: E402
from ics_tsfm.models.tsfm.finetune import (SpanTasks, block_spans, finetune, window_starts,  # noqa: E402
                                           window_tasks)


def coded(n_rows, n_cols):
    """x[r, c] = r + 1000 c: every value tells its row and column."""
    return (np.arange(n_rows)[:, None] + 1000.0 * np.arange(n_cols)[None, :]).astype(np.float32)


def test_block_spans_follow_the_docstring_example():
    is_val = np.r_[np.zeros(10), np.ones(10), np.zeros(10)].astype(bool)
    assert block_spans(is_val, 10, validation=False) == [(0, 10), (20, 30)]
    assert block_spans(is_val, 10, validation=True) == [(10, 20)]
    assert window_starts(block_spans(is_val, 10, validation=True), 5).tolist() == [10, 15]


def test_a_side_change_inside_a_block_is_refused():
    with pytest.raises(ValueError, match="inside the block"):
        block_spans(np.r_[np.zeros(5), np.ones(5)].astype(bool), 10, validation=False)


def test_window_starts_do_not_overlap_stay_inside_and_thin_evenly():
    spans = [(0, 23), (40, 52)]
    starts = window_starts(spans, 5)
    assert starts.tolist() == [0, 5, 10, 15, 40, 45]     # 23 rows hold 4 windows, 12 rows hold 2
    assert window_starts(spans, 5, max_windows=3).tolist() == [0, 10, 45]
    assert window_starts(spans, 30).tolist() == []


def test_span_tasks_put_the_target_first_and_the_others_in_file_order():
    x = coded(30, 4)
    tasks = SpanTasks(x, targets=[1, 3], spans=[(0, 10), (20, 30)])
    assert len(tasks) == 4
    t = tasks[1]                                         # span 0, target 3
    assert t["context"].shape == (4, 10) and (t["n_targets"], t["n_covariates"], t["n_future_covariates"]) == (1, 3, 3)
    np.testing.assert_array_equal(t["context"].numpy(), x[0:10][:, [3, 0, 1, 2]].T)
    alone = SpanTasks(x, targets=[1, 3], spans=[(0, 10), (20, 30)], covariates=False)[2]   # span 1, target 1
    np.testing.assert_array_equal(alone["context"].numpy(), x[20:30, [1]].T)
    assert alone["n_covariates"] == 0
    with pytest.raises(IndexError):
        tasks[4]


def test_training_windows_never_touch_a_validation_row():
    is_val = np.repeat([False, True, False, False, True, False], 20)
    x = coded(len(is_val), 3)
    context, horizon = 5, 3
    data = Chronos2Dataset(SpanTasks(x, [0, 2], block_spans(is_val, 20, validation=False)), context_length=context,
                           prediction_length=horizon, batch_size=12, output_patch_size=16, min_past=context,
                           mode=DatasetMode.TRAIN)
    np.random.seed(0)
    batches = iter(data)
    seen = set()
    for _ in range(300):
        b = next(batches)
        values = torch.cat([b["context"], torch.nan_to_num(b["future_target"], nan=-1)], dim=1).numpy()
        for row_values in values:
            rows = row_values[row_values >= 0] % 1000
            assert len(rows) in (context, context + horizon)    # covariate rows have no future target
            assert np.array_equal(np.diff(rows), np.ones(len(rows) - 1))   # one contiguous window
            assert not is_val[rows.astype(int)].any()
            seen.add(int(rows[0]))
    # every training block is drawn: windows start in blocks 0, 2, 3 and 5
    assert {s // 20 for s in seen} == {0, 2, 3, 5}


def test_a_validation_task_is_the_detectors_inference_task_at_origin_start_plus_context():
    is_val = np.repeat([False, True, False], 20)
    x = coded(len(is_val), 4)
    context, min_age, block = 5, 2, 2                    # horizon 3
    targets = [0, 2]
    starts = window_starts(block_spans(is_val, 20, validation=True), context + min_age - 1 + block)
    data = Chronos2Dataset(window_tasks(x, targets, starts, context + min_age - 1 + block), context_length=context,
                           prediction_length=min_age - 1 + block, batch_size=10_000, output_patch_size=16,
                           mode=DatasetMode.VALIDATION)
    b = next(iter(data))
    det = GappedForecastDetector(LastValueTargetForecaster(), targets, context, min_age, block, covariates=True)
    target, past, future = det.task_inputs(x, starts + context)
    n_cols = x.shape[1]
    ctx = b["context"].numpy().reshape(len(target), n_cols, context)
    fut_cov = b["future_covariates"].numpy().reshape(len(target), n_cols, det.horizon)
    fut_target = b["future_target"].numpy().reshape(len(target), n_cols, det.horizon)
    np.testing.assert_array_equal(ctx[:, 0], target)
    np.testing.assert_array_equal(ctx[:, 1:], past)
    np.testing.assert_array_equal(fut_cov[:, 1:], future)
    assert np.isnan(fut_cov[:, 0]).all()                  # the target's future is unknown to the model
    origins = np.repeat(starts + context, len(targets))
    cols = np.tile(targets, len(starts))
    np.testing.assert_array_equal(fut_target[:, 0], x[origins[:, None] + np.arange(det.horizon), cols[:, None]])


def test_two_steps_of_real_fine_tuning_save_a_checkpoint_the_forecaster_loads(tmp_path):
    from chronos import Chronos2Pipeline

    from ics_tsfm.models.tsfm.chronos2 import MODEL_ID, REVISION, Chronos2Forecaster, weights_sha256

    try:
        base = Chronos2Pipeline.from_pretrained(MODEL_ID, revision=REVISION, device_map="cpu")
    except OSError as err:
        pytest.skip(f"Chronos-2 not available: {err}")
    rng = np.random.default_rng(0)
    t = np.arange(200)
    x = np.column_stack([np.sin(t / 7), np.cos(t / 11), np.sin(t / 7) + np.cos(t / 11), rng.normal(size=200)])
    x = x.astype(np.float32)
    is_val = np.repeat([False, False, True, False], 50)
    context, horizon = 32, 8
    train = SpanTasks(x, [2], block_spans(is_val, 50, validation=False))
    val = window_tasks(x, [2], window_starts(block_spans(is_val, 50, validation=True), context + horizon),
                       context + horizon)
    tuned, log, timing = finetune(base, train, val, context, horizon, tmp_path / "run", learning_rate=1e-5,
                                  steps=2, batch_series=8, eval_every=1, log=lambda line: None)
    assert timing["train_step_seconds"] > 0 and timing["validation_seconds"] > 0
    evals = [e for e in log if "eval_loss" in e]
    assert [e["step"] for e in evals][:1] == [0] and evals[-1]["step"] == 2   # the model as given, then the end
    assert all(np.isfinite(e["eval_loss"]) for e in evals)
    ckpt = tmp_path / "run" / "finetuned-ckpt"
    assert ckpt.is_dir() and not list((tmp_path / "run").glob("checkpoint-*"))
    assert any(not torch.equal(p, q) for p, q in zip(base.model.state_dict().values(),
                                                     tuned.model.state_dict().values()))
    forecaster = Chronos2Forecaster(device="cpu", model_id=ckpt, revision=None)
    assert forecaster.config()["weights_sha256"] == weights_sha256(ckpt)
    out = forecaster.predict_target(x[None, :context, 2], horizon, x[None, :context, [0, 1, 3]].transpose(0, 2, 1),
                                    x[None, context:context + horizon, [0, 1, 3]].transpose(0, 2, 1))
    assert out.shape == (1, horizon) and np.isfinite(out).all()
