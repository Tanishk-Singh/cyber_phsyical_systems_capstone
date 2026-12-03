"""Synthetic anomalies injected into the SWaT Attack file (Phase C).

nonlinear_swap.py holds the main test: segments where a sensor keeps every
linear relationship with the others but loses its nonlinear one.
"""
from ics_tsfm.injection.nonlinear_swap import (Decomposition, blend_weights, eligible_rows,
                                               fit_decomposition, pick_donor, place_segments,
                                               runs_from, screen_target, smoothed_nonlinear_part,
                                               swap_segment)

__all__ = ["Decomposition", "blend_weights", "eligible_rows", "fit_decomposition", "pick_donor",
           "place_segments", "runs_from", "screen_target", "smoothed_nonlinear_part", "swap_segment"]
