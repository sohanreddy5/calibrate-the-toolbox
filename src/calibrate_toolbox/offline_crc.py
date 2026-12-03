"""Offline Conformal Risk Control (Lemma 2) for dependency-closed toolsets."""

from __future__ import annotations

from typing import Sequence

import numpy as np


def calibrate_offline_crc(critical_thresholds: np.ndarray, alpha: float) -> float:
    """Exact finite-sample CRC threshold for 0-1 chain-miss loss (Lemma 2).

    Returns tau_hat = sup { tau in [0, 1] : (n/(n+1)) R_hat_n(tau) + 1/(n+1) <= alpha }.
    Because ell_i(tau) = 1{tau > tau_i^*} is left-continuous and non-decreasing,
    the supremum is attained exactly at a critical point in {0} union {tau_i^*}.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    tau_stars = np.asarray(critical_thresholds, dtype=np.float64)
    n = len(tau_stars)
    if n == 0 or alpha < 1.0 / (n + 1):
        return 0.0

    # Max allowed empirical misses k in {0, ..., n} such that (k + 1) / (n + 1) <= alpha
    max_misses = int(np.floor(alpha * (n + 1) - 1.0 + 1e-12))
    if max_misses >= n:
        return 1.0

    # At tau = sorted_taus[k], all i with tau_i^* < sorted_taus[k] miss (at most k misses).
    # Note: because losses are 1{tau > tau_i^*}, ties at sorted_taus[k] all have loss 0!
    sorted_taus = np.sort(np.clip(tau_stars, 0.0, 1.0))
    # Largest tau among sorted_taus where count(tau_i^* < tau) <= max_misses:
    # Specifically, sorted_taus[max_misses] has strictly fewer than max_misses+1 elements strictly below it.
    return float(sorted_taus[max_misses])


def calibrate_offline_fractional_crc(
    propagated_scores_list: Sequence[np.ndarray],
    needed_masks: Sequence[np.ndarray],
    alpha: float,
) -> float:
    """Exact finite-sample CRC threshold for fractional miss loss."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    n = len(propagated_scores_list)
    if n != len(needed_masks):
        raise ValueError("Mismatched calibration lengths")
    if n == 0 or alpha < 1.0 / (n + 1):
        return 0.0

    # Candidate jumps are all needed tool scores in [0, 1], plus 0.0 and 1.0
    jumps = [0.0, 1.0]
    req_scores: list[np.ndarray] = []
    for prop, mask in zip(propagated_scores_list, needed_masks):
        if np.any(mask):
            vals = np.clip(prop[mask], 0.0, 1.0)
            req_scores.append(vals)
            jumps.extend(vals.tolist())
        else:
            req_scores.append(np.empty(0, dtype=np.float64))

    candidates = np.unique(np.asarray(jumps, dtype=np.float64))
    best_tau = 0.0
    rhs = alpha * (n + 1) - 1.0 + 1e-12
    for tau in candidates:
        total_loss = 0.0
        for vals in req_scores:
            if vals.size > 0:
                total_loss += float(np.mean(tau > vals))
        if total_loss <= rhs:
            best_tau = float(tau)
        else:
            break
    return best_tau
