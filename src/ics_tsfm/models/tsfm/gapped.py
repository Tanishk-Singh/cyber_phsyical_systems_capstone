"""Gapped forecasting: judge each sensor with a forecaster that has not seen its last seconds.

Why
---
A forecaster judges row t from the rows just before it, so once an attacker
holds a sensor at a false value, that value fills the context and the
forecaster copies it: on SWaT, Chronos-2 scores like "repeat the last value"
(Phase B). The cross-sensor detector W2 avoids this with two inputs: the other
sensors (the witnesses) and the sensor's OWN value from 30-60 s ago, behind a
gap. A spoof younger than the gap cannot be copied, while the old value plus
the flows since then still give the tank's mass balance (level now = level
then + inflow - outflow). This module gives a forecaster the same view.

One forecast (a task)
---------------------
For an origin row o and one judged sensor j, the forecaster reads

    sensor j's own history       rows [o - context, o)
    every other column           rows [o - context, o + horizon)   (covariates)

and predicts sensor j over rows [o, o + horizon). Only the last `block`
predictions are kept: the earlier ones are predicted from too recent an own
value. With min_age = 31 and block = 10 (horizon 40):

    judged rows          o + 30 ... o + 39    (position 0 ... 9 in the block)
    newest own value     row o - 1: 31 ... 40 s old
    other columns seen   up to row o + 39: 9 ... 0 s after the judged row

Origins sit every `block` rows, so every row is judged exactly once, and each
origin makes one task per judged sensor. The other columns go to Chronos-2 as
known future covariates. In a forecasting problem those would be values known
ahead (a calendar, a planned setpoint); here they have simply been recorded
already, so the forecast is what forecasting texts call an ex-post forecast:
it tests the model, it does not see the plant's future.

Worked example: context 4, min_age 3, block 2 (horizon 4), one recording of
rows 0-13:
    origin  4: own rows 0-3, covariates rows 0-7,  judges rows  6, 7 (own value 3, 4 s old)
    origin  6: own rows 2-5, covariates rows 2-9,  judges rows  8, 9
    origin  8: own rows 4-7, covariates rows 4-11, judges rows 10, 11
    origin 10: own rows 6-9, covariates rows 6-13, judges rows 12, 13
Rows 0-5 are never judged: they lack context + min_age - 1 rows before them.
A gap in the recording restarts the grid, as at the start of a file.

Settings used on SWaT (experiments/tsfm/run_swat_chronos2_gapped.py)
---------------------------------------------------------------------
    min_age 1,  block 10   ordinary forecasting in blocks of 10: own values 1-10 s old
    min_age 31, block 10   the gap: own values 31-40 s old
    min_age 30, block 1    the exact gap: every row from an own value exactly
                           30 s old, nothing seen after the judged row, ten
                           times the forecasts
    covariates=False       sensor j alone, the other columns hidden

Scores
------
`errors` returns signed errors (actual - forecast) and each row's position in
its block. A row late in the block is forecast from an older own value, so
its normal errors are larger; `position_spread` measures the normal spread per
position and sensor (on validation rows) and `standardise` divides by it, so
every position is judged on its own scale. A row's score is then its largest
standardised error over the sensors, as for the cross-sensor detector.

Long runs work like ForecastDetector's: forecasts are saved in chunks of
origins under a manifest, an interrupted run resumes, and a deadline stops it
cleanly between chunks.
"""
import hashlib
import time
from pathlib import Path
from typing import Protocol

import numpy as np

from ics_tsfm.data.windows import ONE_SECOND
from ics_tsfm.models.tsfm.forecast import TimeLimitReached, open_cache, replace_file


class TargetForecaster(Protocol):
    """What GappedForecastDetector needs from a model (Chronos-2, a fake)."""

    def predict_target(self, target: np.ndarray, horizon: int, past_covariates: np.ndarray | None = None,
                       future_covariates: np.ndarray | None = None) -> np.ndarray:
        """target: (n_tasks, context), the series to forecast, oldest value
        first. past_covariates: (n_tasks, k, context), other series over the
        same rows, and future_covariates: (n_tasks, k, horizon), their values
        over the forecast rows; both None for no covariates.
        Returns point forecasts of the target, (n_tasks, horizon)."""
        ...

    def config(self) -> dict:
        """Settings that change the forecasts (model id, revision, ...)."""
        ...


class LastValueTargetForecaster:
    """Predicts that the judged sensor stays at the newest own value it was
    shown, and ignores the covariates. Behind a gap that is "the value 31-40 s
    ago": the no-skill reference for the gapped runs, and a test double."""

    def predict_target(self, target, horizon, past_covariates=None, future_covariates=None):
        return np.repeat(np.asarray(target, np.float32)[:, -1:], horizon, axis=1)

    def config(self) -> dict:
        return {"forecaster": "last_value"}


def origin_grid(timestamps: np.ndarray, context: int, horizon: int, block: int,
                step: np.timedelta64 = ONE_SECOND) -> np.ndarray:
    """Origins o whose rows [o - context, o + horizon) lie in one stretch of
    the recording, every `block` rows from context rows into each stretch.
    See the worked example in the module docstring."""
    timestamps = np.asarray(timestamps)
    breaks = np.flatnonzero(np.diff(timestamps) != step) + 1
    starts, ends = np.r_[0, breaks], np.r_[breaks, len(timestamps)]     # ends exclusive
    grids = [np.arange(s + context, e - horizon + 1, block) for s, e in zip(starts, ends)]
    return np.concatenate(grids).astype(np.int64)


def position_spread(errors: np.ndarray, position: np.ndarray, use: np.ndarray, block: int) -> np.ndarray:
    """(block, n_sensors): the spread (standard deviation) of the signed errors
    at each position in the block, over the rows marked in `use` (validation
    rows), like the cross-sensor detector's validation spread per sensor.
    Raises if a spread is zero or missing: dividing by it would make that
    sensor's every error infinite."""
    spread = np.full((block, errors.shape[1]), np.nan)
    for p in range(block):
        e = errors[use & (position == p)]
        if len(e):
            spread[p] = np.nanstd(e.astype(np.float64), axis=0)
    if not (np.isfinite(spread).all() and (spread > 0).all()):
        bad = sorted({int(j) for j in np.argwhere(~(np.isfinite(spread) & (spread > 0)))[:, 1]})
        raise ValueError(f"no usable spread for sensors {bad} at some position (no rows, or no variation)")
    return spread


def standardise(errors: np.ndarray, position: np.ndarray, spread: np.ndarray) -> np.ndarray:
    """|error| / spread at the row's position and sensor; NaN where a row was
    not judged (position -1)."""
    out = np.full(errors.shape, np.nan, np.float32)
    judged = position >= 0
    out[judged] = np.abs(errors[judged]) / spread[position[judged]]
    return out


class GappedForecastDetector:
    """Usage:

        det = GappedForecastDetector(forecaster, targets, context=128, min_age=31, block=10)
        origins = det.origins(split.test_timestamps)
        forecasts = det.predict(split.test, origins, cache_dir=out / "cache_attack")
        rows, position, errors = det.errors(split.test, origins, forecasts)

    targets: the column indices judged (on SWaT the 17 continuous sensors).
    With covariates, every OTHER column (the other sensors and the on/off
    columns) is a covariate of each target.
    batch_origins: origins per call of the forecaster (each makes one task per
    target); chunk_origins: origins per saved chunk.
    """

    def __init__(self, forecaster: TargetForecaster, targets, context: int = 128, min_age: int = 31,
                 block: int = 10, covariates: bool = True, batch_origins: int = 128, chunk_origins: int = 2048,
                 deadline: float | None = None, verbose: bool = True):
        if context < 1 or min_age < 1 or block < 1:
            raise ValueError("context, min_age and block must be at least 1")
        self.forecaster = forecaster
        self.targets = np.asarray(targets, np.int64)
        if len(self.targets) == 0 or len(set(self.targets.tolist())) != len(self.targets):
            raise ValueError("targets must be distinct column indices")
        self.context, self.min_age, self.block, self.covariates = context, min_age, block, covariates
        self.batch_origins, self.chunk_origins = batch_origins, chunk_origins
        self.deadline = deadline
        self.verbose = verbose

    @property
    def horizon(self) -> int:
        """Rows forecast per task: the min_age - 1 thrown away, then the block."""
        return self.min_age - 1 + self.block

    @property
    def history(self) -> int:
        """Rows needed before the first judged row of a recording."""
        return self.context + self.min_age - 1

    def config(self) -> dict:
        return {"context": self.context, "min_age": self.min_age, "block": self.block,
                "horizon": self.horizon, "covariates": self.covariates,
                "targets": self.targets.tolist(), **self.forecaster.config()}

    # --------------------------------------------------------------- the grid
    def origins(self, timestamps: np.ndarray) -> np.ndarray:
        return origin_grid(timestamps, self.context, self.horizon, self.block)

    def judged_rows(self, origins: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(rows, position): the rows the origins judge, origin by origin, and
        each row's position in its block (its own value is min_age + position
        rows old)."""
        offsets = self.min_age - 1 + np.arange(self.block)
        rows = (np.asarray(origins, np.int64)[:, None] + offsets).ravel()
        return rows, np.tile(np.arange(self.block), len(origins))

    def _others(self, n_columns: int) -> np.ndarray:
        """(n_targets, n_columns - 1): for each target, every other column in file order."""
        return np.array([[c for c in range(n_columns) if c != t] for t in self.targets])

    # ---------------------------------------------------------- forecasting
    def task_inputs(self, x: np.ndarray, origins: np.ndarray):
        """The forecaster's inputs for every (origin, target) task, origin by
        origin, target by target: (target (n_tasks, context), past covariates
        (n_tasks, k, context), future covariates (n_tasks, k, horizon)); the
        covariates are None without covariates. Task i is origin i // n_targets
        and target i % n_targets."""
        origins = np.asarray(origins, np.int64)
        window = x[origins[:, None] + np.arange(-self.context, self.horizon)]       # (n_o, C + H, n_cols)
        window = np.ascontiguousarray(window.transpose(0, 2, 1), np.float32)       # (n_o, n_cols, C + H)
        target = window[:, self.targets, :self.context].reshape(-1, self.context)  # own past only
        if not self.covariates:
            return target, None, None
        others = self._others(x.shape[1])
        cov = window[:, others].reshape(len(target), others.shape[1], self.context + self.horizon)
        return target, cov[..., :self.context], cov[..., self.context:]

    def _forecast(self, x: np.ndarray, origins: np.ndarray) -> np.ndarray:
        """(n_origins, n_targets, block) kept forecasts, a batch of origins at a time."""
        n_t = len(self.targets)
        out = np.empty((len(origins), n_t, self.block), np.float32)
        for start in range(0, len(origins), self.batch_origins):
            batch = origins[start:start + self.batch_origins]
            target, past, future = self.task_inputs(x, batch)
            pred = np.asarray(self.forecaster.predict_target(target, self.horizon, past, future), np.float32)
            if pred.shape != (len(target), self.horizon):
                raise ValueError(f"forecaster returned {pred.shape}, expected {(len(target), self.horizon)}")
            out[start:start + len(batch)] = pred[:, self.min_age - 1:].reshape(len(batch), n_t, self.block)
        return out

    def _manifest(self, x: np.ndarray, origins: np.ndarray) -> dict:
        return {**self.config(), "chunk_origins": self.chunk_origins, "n_origins": int(len(origins)),
                "origins_sha1": hashlib.sha1(np.ascontiguousarray(origins, np.int64)).hexdigest(),
                "x_shape": list(x.shape),
                "x_sha1": hashlib.sha1(np.ascontiguousarray(x, np.float32)).hexdigest()}

    def predict(self, x: np.ndarray, origins: np.ndarray, cache_dir=None) -> np.ndarray:
        """(n_origins, n_targets, block): each origin's kept forecasts."""
        origins = np.asarray(origins, np.int64)
        if len(origins) and (origins.min() < self.context or origins.max() + self.horizon > len(x)):
            raise ValueError("an origin's rows [o - context, o + horizon) fall outside x")
        if cache_dir is not None:
            cache_dir = open_cache(cache_dir, self._manifest(x, origins))
        chunks = []
        n_chunks = -(-len(origins) // self.chunk_origins)
        start_time, computed = time.perf_counter(), 0
        for c in range(n_chunks):
            part = origins[c * self.chunk_origins:(c + 1) * self.chunk_origins]
            file = cache_dir / f"chunk_{c:05d}.npy" if cache_dir is not None else None
            if file is not None and file.exists():
                chunks.append(np.load(file))
                continue
            if self.deadline is not None and time.time() >= self.deadline:
                raise TimeLimitReached(f"time limit reached with {c} of {n_chunks} chunks saved")
            forecast = self._forecast(x, part)
            if file is not None:   # write then rename: a killed run never leaves half a file
                tmp = file.with_suffix(".tmp.npy")
                np.save(tmp, forecast)
                replace_file(tmp, file)
            chunks.append(forecast)
            computed += 1
            if self.verbose:
                spent = time.perf_counter() - start_time
                left = spent / computed * (n_chunks - c - 1)
                print(f"    chunk {c + 1}/{n_chunks} ({100 * (c + 1) / n_chunks:.0f}%), "
                      f"{spent / 60:.1f} min so far, about {left / 60:.0f} min left", flush=True)
        if not chunks:
            return np.empty((0, len(self.targets), self.block), np.float32)
        return np.concatenate(chunks)

    def errors(self, x: np.ndarray, origins: np.ndarray,
               forecasts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rows, position, errors): the judged rows, their positions and the
        signed errors actual - forecast, (len(rows), n_targets)."""
        rows, position = self.judged_rows(origins)
        pred = np.asarray(forecasts).transpose(0, 2, 1).reshape(-1, len(self.targets))
        return rows, position, x[rows][:, self.targets] - pred

    # ------------------------------------------------- files that differ a little
    def changed_tasks(self, x_ref: np.ndarray, x_new: np.ndarray, origins: np.ndarray) -> np.ndarray:
        """(n_origins, n_targets): True where a task's inputs differ between
        two versions of a file. A task reads its target's rows [o - context, o)
        and, with covariates, every other column's rows [o - context,
        o + horizon); a change to the target's own value at or after o is not
        an input (it is what gets judged)."""
        if x_ref.shape != x_new.shape:
            raise ValueError("the two files must have the same shape")
        origins = np.asarray(origins, np.int64)
        counts = np.zeros((len(x_ref) + 1, x_ref.shape[1]), np.int32)   # changes in rows [0, r) per column
        np.cumsum(x_ref != x_new, axis=0, out=counts[1:])
        own = counts[origins][:, self.targets] - counts[origins - self.context][:, self.targets]
        changed = own > 0
        if self.covariates:
            window = counts[origins + self.horizon] - counts[origins - self.context]   # (n_o, n_cols)
            changed |= window[:, self._others(x_ref.shape[1])].sum(axis=2) > 0
        return changed

    def predict_changed(self, x_ref: np.ndarray, x_new: np.ndarray, origins: np.ndarray,
                        ref_forecasts: np.ndarray, cache_dir=None) -> np.ndarray:
        """Forecasts for x_new that recompute only the tasks whose inputs
        differ from x_ref's, and take every other task's forecast from
        ref_forecasts (the same inputs, so the same forecast, without the GPU
        rounding that a recomputation in another batch would add). Used for
        the swap files, which differ from the Attack file in a few rows."""
        changed = self.changed_tasks(x_ref, x_new, origins)
        redo = changed.any(axis=1)
        out = np.array(ref_forecasts, np.float32, copy=True)
        if redo.any():
            new = self.predict(x_new, np.asarray(origins)[redo], cache_dir)
            out[redo] = np.where(changed[redo][..., None], new, out[redo])
        return out
