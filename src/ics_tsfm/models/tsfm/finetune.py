"""Fine-tuning Chronos-2 on the normal week with the gapped detector's own tasks.

Why
---
Zero-shot Chronos-2 works out how the columns relate from its context alone,
so once an attack fills the context the attack is what "normal" looks like
(gapped Chronos-2 got used to attack 28). The cross-sensor detector W2 learns
the relationships once, from the normal week, and keeps them. Fine-tuning
Chronos-2 on the normal week, on exactly the tasks GappedForecastDetector
asks it at inference, is the closest a foundation model gets to that.

The tasks
---------
A fine-tuning task is an inference task of GappedForecastDetector: one
target sensor's own context, and (with covariates) the other columns over
the context and over the horizon as Chronos-2's known future covariates,
in the same layout as Chronos2Forecaster.predict_target: the target in row
0, the other columns below it in file order. The horizon is the detector's,
min_age - 1 + block (40 for arms B and D); the loss covers all of it.

Chronos2Pipeline.fit (chronos-forecasting 2.3.2) cuts a random window of
context + horizon rows out of one task series per draw, so the rows a task
series spans are the rows its windows can touch. Here a task series is one
75-minute block of the Normal file for one target: training windows come
from training blocks only and never touch a validation row, and every block
is drawn equally often. Validation windows are non-overlapping stretches of
context + horizon rows inside the validation blocks; the pipeline's
validation mode forecasts each one's last `horizon` rows from the `context`
rows before them, which is GappedForecastDetector's task at origin
start + context.

Worked example, blocks of 10 rows, rows 10-19 validation, context 3,
horizon 2: training task series are rows 0-9 and 20-29 (any window of 5
rows inside one of them); validation windows of 5 rows are rows 10-14 and
15-19, forecasting rows 13-14 from 10-12 and 18-19 from 15-17.
"""
import shutil
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch


def block_spans(is_val: np.ndarray, block_rows: int, validation: bool) -> list[tuple[int, int]]:
    """[(start, end)) of every block of the chosen side, in file order.

    is_val must be constant within each block of block_rows rows (as
    assign_blocks makes it); the last block may be shorter."""
    is_val = np.asarray(is_val, bool)
    spans = []
    for start in range(0, len(is_val), block_rows):
        side = is_val[start:start + block_rows]
        if side.min() != side.max():
            raise ValueError(f"is_val changes inside the block starting at row {start}")
        if bool(side[0]) == validation:
            spans.append((start, min(start + block_rows, len(is_val))))
    return spans


def window_starts(spans, length: int, max_windows: int | None = None) -> np.ndarray:
    """First rows of non-overlapping windows of `length` rows, packed from
    the start of each span; with max_windows, that many spread evenly over
    all of them (always the same ones)."""
    starts = np.concatenate([np.arange(s, e - length + 1, length) for s, e in spans] or [np.empty(0, np.int64)])
    starts = starts.astype(np.int64)
    if max_windows is not None and len(starts) > max_windows:
        starts = starts[np.linspace(0, len(starts) - 1, max_windows).round().astype(np.int64)]
    return starts


def _task(x: np.ndarray, rows: slice, target: int, covariates: bool) -> dict:
    """One task in Chronos-2's pre-processed form over the given rows."""
    if covariates:
        order = [target] + [c for c in range(x.shape[1]) if c != target]   # GappedForecastDetector's order
    else:
        order = [target]
    context = torch.from_numpy(np.ascontiguousarray(x[rows][:, order].T, np.float32))
    k = len(order) - 1
    # training and validation take the future covariates from `context`; this one is never read
    return {"context": context, "future_covariates": torch.empty((len(order), 0)), "n_targets": 1,
            "n_covariates": k, "n_future_covariates": k}


class SpanTasks(Sequence):
    """Training task series, one per (span, target), span-major, built when
    asked for: 86 blocks x 17 sensors x 36 columns would otherwise be about
    a GB of copies. Chronos2Dataset treats a non-list sequence as lazy."""

    def __init__(self, x: np.ndarray, targets, spans, covariates: bool = True):
        self.x, self.targets, self.spans, self.covariates = x, list(targets), list(spans), covariates

    def __len__(self) -> int:
        return len(self.spans) * len(self.targets)

    def __getitem__(self, i: int) -> dict:
        if not 0 <= i < len(self):
            raise IndexError(i)
        (start, end), target = self.spans[i // len(self.targets)], self.targets[i % len(self.targets)]
        return _task(self.x, slice(start, end), target, self.covariates)


def window_tasks(x: np.ndarray, targets, starts, length: int, covariates: bool = True) -> list[dict]:
    """Validation tasks, one per (window, target), window-major."""
    return [_task(x, slice(s, s + length), t, covariates) for s in np.asarray(starts) for t in targets]


def finetune(pipeline, train_tasks, val_tasks, context: int, horizon: int, output_dir, learning_rate: float,
             steps: int, batch_series: int, eval_every: int, seed: int = 0, log=print):
    """Chronos2Pipeline.fit on these tasks; returns (fine-tuned pipeline, log, timing).

    Full fine-tuning; every training context is a full `context` rows
    (min_past = context), as at inference. The validation loss (Chronos-2's
    own quantile loss on val_tasks) is computed at step 0, i.e. for the model
    as given, and every eval_every steps; the best step's weights are kept
    and saved to output_dir/finetuned-ckpt. The Trainer's intermediate
    checkpoints are deleted afterwards. log: one dict per logged step;
    timing: mean seconds per training step and per validation pass."""
    from transformers import TrainerCallback

    history, start = [], time.perf_counter()
    steps_s, evals_s = [], []

    class Recorder(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.mark = time.perf_counter()

        def on_step_begin(self, args, state, control, **kwargs):
            self.step_start = time.perf_counter()

        def on_step_end(self, args, state, control, **kwargs):
            self.mark = time.perf_counter()
            steps_s.append(self.mark - self.step_start)

        def on_evaluate(self, args, state, control, **kwargs):
            evals_s.append(time.perf_counter() - self.mark)
            self.mark = time.perf_counter()

        def on_log(self, args, state, control, logs=None, **kwargs):
            entry = {"step": state.global_step, "minutes": (time.perf_counter() - start) / 60, **(logs or {})}
            history.append(entry)
            parts = [f"{k} {entry[k]:.5f}" for k in ("loss", "eval_loss") if k in entry]
            if parts:
                log(f"    step {entry['step']:5d}  {'  '.join(parts)}  ({entry['minutes']:.1f} min)")

    tuned = pipeline.fit(train_tasks, prediction_length=horizon, validation_inputs=val_tasks,
                         context_length=context, learning_rate=learning_rate, num_steps=steps,
                         batch_size=batch_series, output_dir=output_dir, min_past=context,
                         callbacks=[Recorder()], remove_printer_callback=True, disable_tqdm=True,
                         eval_on_start=True, eval_steps=eval_every, save_steps=eval_every,
                         logging_steps=eval_every, seed=seed)
    for d in Path(output_dir).glob("checkpoint-*"):
        shutil.rmtree(d)
    timing = {"train_step_seconds": float(np.mean(steps_s)) if steps_s else None,
              "validation_seconds": float(np.mean(evals_s)) if evals_s else None}
    return tuned, history, timing
