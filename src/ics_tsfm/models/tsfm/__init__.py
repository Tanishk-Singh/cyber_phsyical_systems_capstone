"""Time-series foundation models as forecast-error detectors (Phase B).

forecast.py holds the model-independent part (origins, horizon, joint vs
per-sensor, chunked resumable runs); fallback.py adds Forecast Fallback on
top of it; gapped.py judges each sensor from the other columns and its own
values behind a gap; each model gets a small adapter that implements the
Forecaster protocol (and TargetForecaster for gapped.py).
"""
from ics_tsfm.models.tsfm.fallback import (FF_PERCENTILE, FF_TRIGGER, ForecastFallbackDetector,
                                           fallback_thresholds, spread_blocks)
from ics_tsfm.models.tsfm.forecast import (ContextMeanForecaster, ForecastDetector, Forecaster,
                                           LastValueForecaster, TimeLimitReached, origins)
from ics_tsfm.models.tsfm.gapped import (GappedForecastDetector, LastValueTargetForecaster, TargetForecaster,
                                         origin_grid, position_spread, standardise)

__all__ = ["ContextMeanForecaster", "FF_PERCENTILE", "FF_TRIGGER", "ForecastDetector",
           "ForecastFallbackDetector", "Forecaster", "GappedForecastDetector", "LastValueForecaster",
           "LastValueTargetForecaster", "TargetForecaster", "TimeLimitReached", "fallback_thresholds",
           "origin_grid", "origins", "position_spread", "spread_blocks", "standardise"]
