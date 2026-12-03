"""Calibrate the Toolbox: online risk control for dependency-closed tool routing."""

from .graph import ToolGraph, candidate_set, critical_threshold, loss_from_critical, propagate_scores
from .offline_crc import calibrate_offline_crc, calibrate_offline_fractional_crc
from .online_router import CurveTrackedACIRouter, RouterConfig, StepResult
from .baselines import (
    AdaptiveKRouter,
    FixedTopKRouter,
    FullContextRouter,
    UncalibratedClosureRouter,
)

__all__ = [
    "ToolGraph",
    "propagate_scores",
    "candidate_set",
    "critical_threshold",
    "loss_from_critical",
    "calibrate_offline_crc",
    "calibrate_offline_fractional_crc",
    "CurveTrackedACIRouter",
    "RouterConfig",
    "StepResult",
    "FullContextRouter",
    "FixedTopKRouter",
    "AdaptiveKRouter",
    "UncalibratedClosureRouter",
]
