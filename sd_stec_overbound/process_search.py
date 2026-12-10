# -*- coding: utf-8 -*-
"""Feasibility-preserving direct variance-multiplier search for state-dependent overbounding."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Tuple
import numpy as np


def search_multiplier(
    floor: float,
    upper_seed: float,
    score_fn: Callable[[float], Dict[str, Any]],
    accept_fn: Callable[[Dict[str, Any]], bool],
    max_calls: int = 18,
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    """Find the smallest accepted variance multiplier >= empirical floor within a fixed LP budget.

    Does not assume LP feasibility is monotonic across candidate multipliers.
    """
    assert floor > 0 and math.isfinite(floor) and math.isfinite(upper_seed)
    upper = max(floor, upper_seed)
    cache: Dict[float, Dict[str, Any]] = {}

    def evaluate(b: float) -> Dict[str, Any]:
        bf = float(max(floor, min(upper, b)))
        if bf not in cache:
            assert len(cache) < max_calls, "Per-group candidate LP budget exceeded."
            fit = score_fn(bf)
            cache[bf] = {"coef": bf, "passed": bool(accept_fn(fit)), "fit": fit}
        return cache[bf]

    evaluate(floor)
    if cache[floor]["passed"]:
        return floor, cache[floor]["fit"], list(cache.values())

    anchors = sorted(
        set([floor, upper] + [max(floor, min(upper, b)) for b in (0.125, 0.25, 0.5, 0.75, 1.0, 2.0, 4.0, 8.0)])
    )
    for b in anchors:
        evaluate(b)

    accepted = [b for b, rec in cache.items() if rec["passed"]]
    if not accepted:
        raise RuntimeError("No accepted candidate multiplier found within search bracket.")

    for _ in range(2):
        best = min(b for b, rec in cache.items() if rec["passed"])
        below = [b for b in cache if b < best]
        if not below:
            break
        lower = max(below)
        if best - lower <= max(1e-4, 0.01 * best):
            break
        for b in np.geomspace(lower, best, 6)[1:-1]:
            evaluate(float(b))

    best = min(b for b, rec in cache.items() if rec["passed"])
    return best, cache[best]["fit"], list(cache.values())


def selftest() -> Dict[str, Any]:
    """Verify anchor visiting, empirical-floor acceptance, and non-monotonic retention."""
    for old in (545.7062246208993, 15518.075720087496):
        b, _, trace = search_multiplier(0.16, old, lambda x: {"ok": x >= 0.47}, lambda a: a["ok"])
        assert 0.47 <= b <= 0.50 and len(trace) <= 18
    b, _, _ = search_multiplier(0.2, 20.0, lambda x: {"ok": True}, lambda a: a["ok"])
    assert b == 0.2
    b, _, _ = search_multiplier(0.1, 10.0, lambda x: {"ok": (0.24 <= x <= 0.26 or x >= 9.0)}, lambda a: a["ok"])
    assert 0.24 <= b <= 0.26
    return {
        "huge_seed_regression": True,
        "lower_bound_accepted": True,
        "nonmonotone_candidate_retained": True,
        "maximum_candidates": 18,
    }
