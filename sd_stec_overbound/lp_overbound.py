# -*- coding: utf-8 -*-
"""Two-step linear-programming (LP) Gaussian overbounding solver.

Implements the 100-bin piecewise empirical survival CDF, bias grid search with
two-stage refinement, symmetry/unimodality LP constraints, and conservative
tangent Gaussian overbound following Blanch et al. (2019, 2021).

Attribution:
    `tangent_slack` is a vectorized Python equivalent of Stanford's
    `evaluate_sigma.m` (Copyright (c) 2017 The Board of Trustees of the Leland
    Stanford Junior University; used for research verification with original
    notice retained).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.special import ndtr

DEFAULT_K_ALPHA = 5.33


def tangent_slack(q: np.ndarray, x: np.ndarray, sigma: float) -> float:
    """Minimum tangent margin between a half-Gaussian N(0, sigma^2) and piecewise CDF q(x)."""
    x1 = x[:-1]
    x2 = x[1:]
    x0 = (x1 + x2) / 2.0
    x0[0] = x1[0]
    a = ndtr(-x0 / sigma)
    density = np.exp(-0.5 * (x0 / sigma) ** 2) / (math.sqrt(2.0 * math.pi) * sigma)
    y1 = a - density * (x1 - x0)
    y2 = a - density * (x2 - x0)
    diff = np.minimum(y1 - q[:-1], y2 - q[1:])
    diff[0] = y2[0] - q[1]
    return float(diff.min())


def fixed_bias(
    edges: np.ndarray,
    survival: np.ndarray,
    bias: float,
    n: int,
    k_alpha: float = DEFAULT_K_ALPHA,
) -> Optional[Dict[str, float]]:
    """Solve the symmetric-unimodal intermediate LP and tangent Gaussian sigma for a fixed bias."""
    offsets = edges - bias
    radii = np.unique(np.abs(offsets))
    radii = radii[radii > 0]
    x = np.r_[-radii[::-1], 0.0, radii]
    size = len(x)
    center = len(radii)

    empirical = np.interp(x, offsets, survival, left=1.0, right=0.0)

    # Inequality constraints: q >= empirical, non-increasing, unimodal convexity/concavity
    A = [-sparse.eye(size, format="csr")]
    rhs = [-empirical]
    monotonic = sparse.diags(
        [-np.ones(size - 1), np.ones(size - 1)], [0, 1], shape=(size - 1, size), format="csr"
    )
    A.append(monotonic)
    rhs.append(np.zeros(size - 1))

    shape = sparse.lil_matrix((size - 2, size))
    for k in range(1, size - 1):
        dl = x[k] - x[k - 1]
        dr = x[k + 1] - x[k]
        value = np.array([dr, -dl - dr, dl]) / (dl + dr)
        if k < center:
            shape[k - 1, k - 1 : k + 2] = value
        elif k > center:
            shape[k - 1, k - 1 : k + 2] = -value
    A.append(shape.tocsr())
    rhs.append(np.zeros(size - 2))
    A_ub = sparse.vstack(A, format="csr")
    b_ub = np.concatenate(rhs)

    # Equality constraints: symmetry around bias, q(center)=0.5, q(rightmost)=0
    eq = sparse.lil_matrix((center + 2, size))
    erhs = np.ones(center + 2)
    for k in range(center):
        eq[k, k] = 1.0
        eq[k, size - 1 - k] = 1.0
    eq[center, center] = 1.0
    erhs[center] = 0.5
    eq[center + 1, size - 1] = 1.0
    erhs[center + 1] = 0.0
    A_eq = eq.tocsr()

    floor = max(1.0 / n, 1e-6)
    weights = 1.0 / np.maximum(empirical + floor, floor)
    widths = np.r_[0.5 * (x[1] - x[0]), 0.5 * (x[2:] - x[:-2]), 0.5 * (x[-1] - x[-2])]
    objective = weights * widths
    objective /= objective.max()

    res = linprog(
        objective,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=erhs,
        bounds=(0.0, 1.0),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not res.success:
        return None
    q = res.x
    violation = max(
        0.0,
        float(np.max(A_ub @ q - b_ub)),
        float(np.max(np.abs(A_eq @ q - erhs))),
        float(-q.min()),
        float(q.max() - 1.0),
    )
    if not np.all(np.isfinite(q)) or violation > 1e-8:
        return None

    q = np.clip(q, 0.0, 1.0)
    half = x[center:]
    halfq = q[center:]
    if len(half) > 1000 or half[-1] <= 0:
        return None

    lo = np.finfo(float).eps
    hi = float(half[-1] * math.sqrt(2.0))
    for _ in range(100):
        if tangent_slack(halfq, half, hi) > 0:
            break
        hi *= 2.0
    else:
        return None

    while hi - lo > 1e-5 * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        if tangent_slack(halfq, half, mid) > 0:
            hi = mid
        else:
            lo = mid

    # Independent pointwise overbound verification
    check_x = np.unique(np.r_[half, np.linspace(0.0, half[-1], 2001)])
    check_q = np.interp(check_x, half, halfq)
    if np.min(ndtr(-check_x / hi) - check_q) < -1e-10:
        return None

    positive = q > 100.0 * np.finfo(float).eps
    epsilon = max(0.0, float(np.max(empirical[positive] / q[positive] - 1.0)))
    return {
        "bias": float(bias),
        "sigma": float(hi),
        "threshold": float(bias + k_alpha * hi),
        "violation": float(violation),
        "epsilon": float(epsilon),
    }


def _weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    order = np.argsort(x)
    xs = x[order]
    ws = w[order]
    cs = np.cumsum(ws, dtype=np.uint64)
    n = int(cs[-1])
    return float(0.5 * (xs[np.searchsorted(cs, (n + 1) // 2)] + xs[np.searchsorted(cs, n // 2 + 1)]))


def right_fit_weighted(
    x: np.ndarray,
    w: np.ndarray,
    lo: float,
    hi: float,
    nbins: int = 100,
    k_alpha: float = DEFAULT_K_ALPHA,
    expanded: bool = True,
) -> Dict[str, Any]:
    """One-sided right-tail two-step LP Gaussian fit on weighted bin centers with exact extrema.

    Matches the paper's production calibration (`weighted_lp.py` with `EXPANDED=True`) bit-for-bit.
    """
    n = int(w.sum())
    if lo == hi:
        return {
            "bias": float(lo),
            "sigma": 0.0,
            "threshold": float(lo),
            "violation": 0.0,
            "epsilon": 0.0,
            "constant": True,
        }
    edges = np.linspace(
        lo - max(1e-6, float(np.spacing(abs(lo)))),
        hi + max(1e-6, float(np.spacing(abs(hi)))),
        nbins + 1,
    )
    counts, _ = np.histogram(np.clip(x, lo, hi), bins=edges, weights=w)
    assert int(counts.sum()) == n
    survival = np.r_[np.cumsum(counts[::-1], dtype=np.uint64)[::-1] / n, 0.0]

    med = _weighted_median(x, w)
    scale = 1.4826 * _weighted_median(np.abs(x - med), w)
    if not math.isfinite(scale) or scale <= 0:
        mean = float(np.dot(x, w) / n)
        scale = math.sqrt(max(0.0, float(np.dot((x - mean) ** 2, w) / max(1, n - 1))))
    if not math.isfinite(scale) or scale <= 0:
        scale = hi - lo

    span = 2.5 * scale
    biases = np.linspace(med, med + span, 17)
    curve: Dict[float, Optional[Dict[str, float]]] = {}

    def evaluate(bs: np.ndarray) -> None:
        for b in bs:
            bf = float(b)
            if bf not in curve:
                curve[bf] = fixed_bias(edges, survival, bf, n, k_alpha=k_alpha)

    evaluate(biases)
    expansions = 0
    while not any(v is not None for v in curve.values()) and expansions < 8:
        prev = biases[-1]
        span = max(2.0 * span, edges[-1] - med)
        biases = np.linspace(prev, med + span, 17)
        evaluate(biases)
        expansions += 1
    if not any(v is not None for v in curve.values()):
        raise RuntimeError("No feasible LP bias found.")

    for _ in range(2):
        keys = sorted(curve)
        best_b = min((b for b in keys if curve[b] is not None), key=lambda b: curve[b]["threshold"])  # type: ignore
        idx = keys.index(best_b)
        evaluate(np.linspace(keys[max(0, idx - 1)], keys[min(len(keys) - 1, idx + 1)], 9))

    old = min((v for v in curve.values() if v is not None), key=lambda v: v["threshold"])
    if not expanded:
        return dict(**old, bias_expansions=expansions)

    # Expanded bias search (exact equivalent of weighted_lp.py with EXPANDED=True)
    upper = old["threshold"]
    exp_curve: Dict[float, Optional[Dict[str, float]]] = {old["bias"]: old}

    def calc_exp(bs: np.ndarray) -> None:
        for b in bs:
            bf = float(b)
            if bf < med or bf >= upper or bf in exp_curve:
                continue
            exp_curve[bf] = fixed_bias(edges, survival, bf, n, k_alpha=k_alpha)

    if med + 2.5 * scale < upper:
        calc_exp(np.linspace(med + 2.5 * scale, upper, 17))
    calc_exp(old["bias"] + scale * np.array([0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]))
    for _ in range(2):
        ekeys = sorted(exp_curve)
        best_b = min((b for b in ekeys if exp_curve[b] is not None), key=lambda b: exp_curve[b]["threshold"])  # type: ignore
        j = ekeys.index(best_b)
        calc_exp(np.linspace(ekeys[max(0, j - 1)], ekeys[min(len(ekeys) - 1, j + 1)], 9))

    best = min((v for v in exp_curve.values() if v is not None), key=lambda v: v["threshold"])
    assert best["threshold"] <= old["threshold"] + 1e-12
    return dict(**best, bias_expansions=expansions)


def right_fit(x: np.ndarray, nbins: int = 100, k_alpha: float = DEFAULT_K_ALPHA) -> Dict[str, Any]:
    """One-sided right-tail two-step LP Gaussian fit directly on raw sample array x."""
    arr = np.asarray(x, dtype=float)
    assert len(arr) >= 200, "Need at least 200 samples for LP Gaussian overbounding."
    w = np.ones(len(arr), dtype=np.uint64)
    return right_fit_weighted(arr, w, float(arr.min()), float(arr.max()), nbins=nbins, k_alpha=k_alpha)


def two_sided(x: np.ndarray, nbins: int = 100, k_alpha: float = DEFAULT_K_ALPHA) -> Tuple[Dict[str, Any], float]:
    """Two-sided two-step LP Gaussian overbounding returning symmetric threshold K_LP."""
    arr = np.asarray(x, dtype=float)
    right = right_fit(arr, nbins=nbins, k_alpha=k_alpha)
    left = right_fit(-arr, nbins=nbins, k_alpha=k_alpha)
    kr = max(0.0, right["threshold"])
    kl = max(0.0, left["threshold"])
    k_lp = max(kr, kl)
    fit = {
        "mu_right": right["bias"],
        "sigma_right": right["sigma"],
        "mu_left_reflected": left["bias"],
        "sigma_left": left["sigma"],
        "right_threshold_z": kr,
        "left_magnitude_threshold_z": kl,
        "K": k_lp,
        "max_violation": max(right["violation"], left["violation"]),
        "training_exceedances": int(np.count_nonzero(np.abs(arr) > k_alpha)),
    }
    return fit, fit["max_violation"]


class HistogramOverbounder:
    """Memory-efficient streaming 0.001-resolution pre-binned overbounder (exact paper algorithm).

    Uses symmetric round-half-away-from-zero binning at 0.001 resolution with exact
    extrema tracking and no outlier trimming, matching the full-year calibration
    implementation bit-for-bit.
    """

    def __init__(self, resolution: float = 0.001, k_alpha: float = DEFAULT_K_ALPHA):
        self.resolution = float(resolution)
        self.k_alpha = float(k_alpha)
        self.lo_bin = 0
        self.w = np.zeros(0, dtype=np.uint64)
        self.sparse: Optional[Dict[int, int]] = None
        self.n = 0
        self.lo = math.inf
        self.hi = -math.inf
        self.exceedances = 0

    def add(self, z: np.ndarray) -> None:
        arr = np.asarray(z, dtype=float)
        if arr.size == 0:
            return
        if not np.isfinite(arr).all():
            raise ValueError("Non-finite standardized residuals passed to HistogramOverbounder.")
        self.n += int(arr.size)
        self.lo = min(self.lo, float(arr.min()))
        self.hi = max(self.hi, float(arr.max()))
        self.exceedances += int(np.count_nonzero(np.abs(arr) > self.k_alpha))
        bins = np.copysign(np.floor(np.abs(arr / self.resolution) + 0.5), arr).astype(np.int64)
        lo = int(bins.min())
        hi = int(bins.max())
        glo = min(self.lo_bin, lo) if len(self.w) else lo
        ghi = max(self.lo_bin + len(self.w) - 1, hi) if len(self.w) else hi
        if self.sparse is None and (ghi - glo) < 2_000_000:
            if not len(self.w) or glo != self.lo_bin or ghi >= self.lo_bin + len(self.w):
                a = np.zeros(ghi - glo + 1, dtype=np.uint64)
                if len(self.w):
                    a[self.lo_bin - glo : self.lo_bin - glo + len(self.w)] = self.w
                self.w = a
                self.lo_bin = glo
            weights = np.bincount(bins - lo).astype(np.uint64)
            self.w[lo - self.lo_bin : lo - self.lo_bin + len(weights)] += weights
        else:
            if self.sparse is None:
                ids = np.flatnonzero(self.w)
                self.sparse = {int(i + self.lo_bin): int(self.w[i]) for i in ids}
                self.w = np.zeros(0, dtype=np.uint64)
            ux, uc = np.unique(bins, return_counts=True)
            for k, v in zip(ux, uc):
                ki = int(k)
                self.sparse[ki] = self.sparse.get(ki, 0) + int(v)

    def arrays(self) -> Tuple[np.ndarray, np.ndarray]:
        if self.sparse is None:
            ids = np.flatnonzero(self.w)
            return (ids + self.lo_bin) * self.resolution, self.w[ids]
        ids = sorted(self.sparse)
        return np.array(ids, dtype=float) * self.resolution, np.array(
            [self.sparse[i] for i in ids], dtype=np.uint64
        )

    def fit(self, nbins: int = 100) -> Dict[str, Any]:
        assert self.n > 0, "No samples added to HistogramOverbounder."
        centers, weights = self.arrays()
        assert int(weights.sum()) == self.n
        right = right_fit_weighted(centers, weights, self.lo, self.hi, nbins=nbins, k_alpha=self.k_alpha)
        left = right_fit_weighted(-centers, weights, -self.hi, -self.lo, nbins=nbins, k_alpha=self.k_alpha)
        k_lp = max(0.0, right["threshold"], left["threshold"])
        return {
            "K": k_lp,
            "right": right,
            "left": left,
            "max_violation": max(right["violation"], left["violation"]),
            "training_exceedances": self.exceedances,
            "n": self.n,
        }
