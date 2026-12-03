"""Routing baselines for comparison against CurveTrackedACIRouter."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .graph import ToolGraph, propagate_scores


class FullContextRouter:
    """Expose all tools in V."""

    def select(self, base_scores: np.ndarray, graph: ToolGraph) -> np.ndarray:
        return np.ones(graph.num_tools, dtype=bool)


class FixedTopKRouter:
    """Select fixed top-k tools by base router score (optionally with closure)."""

    def __init__(self, k: int, use_closure: bool = False) -> None:
        self.k = k
        self.use_closure = use_closure

    def select(self, base_scores: np.ndarray, graph: ToolGraph) -> np.ndarray:
        n = graph.num_tools
        k = min(self.k, n)
        if k <= 0:
            return np.zeros(n, dtype=bool)
        if k >= n:
            return np.ones(n, dtype=bool)
        idx = np.argpartition(base_scores, -k)[-k:]
        if self.use_closure:
            return graph.ancestors(idx)
        mask = np.zeros(n, dtype=bool)
        mask[idx] = True
        return mask


class AdaptiveKRouter:
    """Port of Adaptive-k (Taguchi et al.) largest-gap score truncation."""

    def __init__(
        self,
        k_min: int = 1,
        k_max: int = 50,
        buffer: int = 2,
        use_closure: bool = False,
    ) -> None:
        self.k_min = k_min
        self.k_max = k_max
        self.buffer = buffer
        self.use_closure = use_closure

    def select(self, base_scores: np.ndarray, graph: ToolGraph) -> np.ndarray:
        n = graph.num_tools
        if n == 0:
            return np.zeros(0, dtype=bool)
        s = propagate_scores(base_scores, graph) if self.use_closure else base_scores
        order = np.argsort(s)[::-1]
        sorted_s = s[order]
        hi = min(self.k_max, n - 1)
        lo = min(self.k_min, hi)
        if hi <= lo:
            k_sel = min(self.k_min + self.buffer, n)
        else:
            gaps = sorted_s[lo - 1 : hi] - sorted_s[lo : hi + 1]
            best_offset = int(np.argmax(gaps))
            k_sel = min(lo + best_offset + self.buffer, n)
        chosen = order[:k_sel]
        if self.use_closure:
            return graph.ancestors(chosen)
        mask = np.zeros(n, dtype=bool)
        mask[chosen] = True
        return mask


class UncalibratedClosureRouter:
    """Dependency retrieval without risk calibration (fixed score cutoff + closure)."""

    def __init__(self, tau: Optional[float] = None, top_k: Optional[int] = None) -> None:
        if (tau is None) == (top_k is None):
            raise ValueError("Provide exactly one of tau or top_k")
        self.tau = tau
        self.top_k = top_k

    def select(self, base_scores: np.ndarray, graph: ToolGraph) -> np.ndarray:
        if self.top_k is not None:
            k = min(self.top_k, graph.num_tools)
            if k <= 0:
                return np.zeros(graph.num_tools, dtype=bool)
            idx = np.argpartition(base_scores, -k)[-k:]
            return graph.ancestors(idx)
        prop = propagate_scores(base_scores, graph)
        assert self.tau is not None
        return prop >= self.tau
