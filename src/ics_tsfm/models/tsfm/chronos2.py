"""Chronos-2 as a Forecaster for ForecastDetector (Phase B, Step B3).

Which checkpoint
----------------
The Chronos-2 that Lowe et al. (ICML 2026 FMSD workshop) evaluate. The paper
names no size or checkpoint; "Chronos-2" is Amazon's 120M flagship (the only
other sizes are named chronos-2-small and chronos-2-synth). Its weights were
uploaded 2025-10-30 and never changed (later commits touch only the README),
so the paper used these same weights; autogluon/chronos-2 is a byte-identical
mirror. Loading at a fixed commit, and checking the weight hash in
experiments/check_env.py, keeps every machine on them.

What the model does with a context (read from chronos-forecasting 2.3.2)
------------------------------------------------------------------------
- Each series is first standardised with ITS OWN context's mean and spread
  (instance normalisation); a perfectly flat sensor gets spread 1e-5 instead
  of 0. So the model re-centres on wherever the recent window sits: slow
  drift is absorbed, and so is an attacker's held value once it fills the
  context. Our own StandardScaler only decides how the sensors are weighed
  when their errors are averaged into one score.
- The context is cut into patches of 16 rows; context 128 is 8 patches,
  context 4096 is 256.
- It always predicts whole patches of 16 rows and cuts them to the horizon
  asked for, so horizon 1 costs the same as horizon 16.
- Each row of the input array is its own group: group attention mixes the
  variates of one row and never mixes rows. So ForecastDetector's joint mode
  (one row = all sensors at one origin) lets the model read across sensors,
  and per-sensor mode (one row = one sensor) does not.
- The forecast is a set of quantiles; the point forecast used here is the
  median (quantile 0.5).
"""
import hashlib
from pathlib import Path

import numpy as np

MODEL_ID = "amazon/chronos-2"
REVISION = "29ec3766d36d6f73f0696f85560a422f50e8498c"
WEIGHTS_SHA256 = "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42"


def weights_sha256(folder) -> str:
    """SHA-256 over a saved checkpoint's weight files (*.safetensors, in name order)."""
    files = sorted(Path(folder).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {folder}")
    h = hashlib.sha256()
    for f in files:
        with open(f, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
    return h.hexdigest()


class Chronos2Forecaster:
    """Usage:

        det = ForecastDetector(Chronos2Forecaster(), context=128, horizon=1, joint=True)

    batch_size counts SERIES per forward pass, the way the Chronos-2 pipeline
    does: with 36 sensors in joint mode, 256 means about 8 origins per pass.
    Bigger is not always faster (measured on the laptop: 144 beat 256).

    dtype is the precision the network computes in. The input scaling and the
    returned forecasts stay float32 either way (the pipeline does this). On
    the laptop bfloat16 moved forecasts by 0.0005 on average; on the lab's
    RTX 5080 half precision runs about 3x faster than float32.

    model_id may also be a local folder holding a fine-tuned checkpoint
    (finetune.py; pass revision=None): its weights' hash then goes into
    config(), so a forecast cache never mixes two different checkpoints
    saved under the same folder.
    """

    def __init__(self, device: str | None = None, batch_size: int = 256,
                 dtype: str = "float32", model_id: str = MODEL_ID, revision: str | None = REVISION):
        import torch
        from chronos import Chronos2Pipeline

        self.model_id, self.revision, self.batch_size, self.dtype = str(model_id), revision, batch_size, dtype
        self.weights_sha256 = weights_sha256(model_id) if Path(model_id).is_dir() else None
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipeline = Chronos2Pipeline.from_pretrained(model_id, revision=revision, device_map=device)
        self.pipeline.model.to(getattr(torch, dtype))
        self._median = self.pipeline.quantiles.index(0.5)

    @property
    def max_context(self) -> int:
        """Longest context the model reads (8,192 rows for Chronos-2)."""
        return self.pipeline.model_context_length

    def predict(self, contexts: np.ndarray, horizon: int) -> np.ndarray:
        if contexts.ndim != 3:
            raise ValueError(f"contexts must be (n_series, n_variates, context), got {contexts.shape}")
        if contexts.shape[-1] > self.max_context:
            # the pipeline would silently keep only the last max_context rows
            raise ValueError(f"context {contexts.shape[-1]} is longer than Chronos-2 reads ({self.max_context})")
        forecasts = self.pipeline.predict(np.ascontiguousarray(contexts, np.float32),
                                          prediction_length=horizon, batch_size=self.batch_size,
                                          context_length=contexts.shape[-1])
        # one (n_variates, n_quantiles, horizon) tensor per series -> median
        return np.stack([f[:, self._median].float().cpu().numpy() for f in forecasts])

    def predict_target(self, target: np.ndarray, horizon: int, past_covariates: np.ndarray | None = None,
                       future_covariates: np.ndarray | None = None) -> np.ndarray:
        """(n_tasks, horizon) median forecasts of ONE target series per task,
        for GappedForecastDetector (gapped.py).

        target: (n_tasks, context), oldest value first. past_covariates:
        (n_tasks, k, context), other series over the same rows, and
        future_covariates: (n_tasks, k, horizon), their values over the
        forecast rows (Chronos-2's "known future covariates"); both None for
        a target on its own.

        Each task goes to the pipeline in its pre-processed input form (the
        third input form Chronos2Pipeline.predict accepts): the target in row
        0 and the covariates below it, with the target's future marked
        unknown (NaN). That is what the pipeline builds itself from a dict
        with named covariates, without naming 35 columns per task
        (tests/test_chronos2.py checks that both give the same forecasts).
        Every task is its own group, so tasks never see each other.
        """
        import torch

        target = np.asarray(target, np.float32)
        if target.ndim != 2:
            raise ValueError(f"target must be (n_tasks, context), got {target.shape}")
        n, context = target.shape
        if context > self.max_context:
            raise ValueError(f"context {context} is longer than Chronos-2 reads ({self.max_context})")
        if (past_covariates is None) != (future_covariates is None):
            raise ValueError("give both past and future covariates, or neither")
        unknown = np.full((n, 1, horizon), np.nan, np.float32)
        if past_covariates is None:
            k, past, future = 0, target[:, None, :], unknown
        else:
            past_covariates = np.asarray(past_covariates, np.float32)
            future_covariates = np.asarray(future_covariates, np.float32)
            k = past_covariates.shape[1]
            if past_covariates.shape != (n, k, context) or future_covariates.shape != (n, k, horizon):
                raise ValueError(f"covariates must be {(n, k, context)} and {(n, k, horizon)}, got "
                                 f"{past_covariates.shape} and {future_covariates.shape}")
            past = np.concatenate([target[:, None, :], past_covariates], axis=1)
            future = np.concatenate([unknown, future_covariates], axis=1)
        past, future = torch.from_numpy(np.ascontiguousarray(past)), torch.from_numpy(np.ascontiguousarray(future))
        tasks = [{"context": past[i], "future_covariates": future[i], "n_targets": 1,
                  "n_covariates": k, "n_future_covariates": k} for i in range(n)]
        forecasts = self.pipeline.predict(tasks, prediction_length=horizon, batch_size=self.batch_size,
                                          context_length=context)
        # one (1 target, n_quantiles, horizon) tensor per task -> median
        return np.stack([f[0, self._median].float().cpu().numpy() for f in forecasts])

    def config(self) -> dict:
        out = {"forecaster": "chronos-2", "model_id": self.model_id, "revision": self.revision, "dtype": self.dtype}
        if self.weights_sha256 is not None:   # a local checkpoint; the hub model's config stays as it was
            out["weights_sha256"] = self.weights_sha256
        return out
