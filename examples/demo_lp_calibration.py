# -*- coding: utf-8 -*-
"""Demo 2: Run two-step LP Gaussian overbounding & variance-multiplier search on synthetic heavy-tailed LOO errors."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sd_stec_overbound import (
    DEFAULT_K_ALPHA,
    HistogramOverbounder,
    search_multiplier,
    search_selftest,
)

def main():
    print("1. Running direct-search unit self-test...")
    print("   PASS:", search_selftest())

    print("\n2. Calibrating process-variance multiplier b_g on 50,000 synthetic heavy-tailed LOO records...")
    rng = np.random.default_rng(2025)
    n = 50_000
    P = rng.uniform(0.08, 0.35, size=n)   # kriging process variance (TECU^2)
    D = rng.uniform(0.01, 0.05, size=n)   # propagated measurement noise variance (TECU^2)
    # Heavy-tailed process error (95% Gaussian + 5% Student-t / wider shoulder) + measurement noise
    mix = rng.random(n) < 0.05
    proc_err = np.where(mix, rng.normal(0.0, 1.35 * np.sqrt(P)), rng.normal(0.0, 0.72 * np.sqrt(P)))
    meas_err = rng.normal(0.0, np.sqrt(D))
    err = proc_err + meas_err

    # Exact empirical floor so |e_i| <= 5.33 * sqrt(D_i + b * P_i) for all training records
    req = np.maximum(0.0, (err ** 2 / (DEFAULT_K_ALPHA ** 2) - D) / P)
    floor = max(1e-8, float(req.max())) * (1.0 + 1e-10)

    def score(b: float):
        hist = HistogramOverbounder(k_alpha=DEFAULT_K_ALPHA)
        hist.add(err / np.sqrt(D + b * P))
        return hist.fit()

    def accept(fit):
        return (
            fit["K"] <= DEFAULT_K_ALPHA
            and fit["max_violation"] <= 1e-8
            and fit["training_exceedances"] == 0
        )

    best_b, best_fit, trace = search_multiplier(floor, max(8.0, 64.0 * floor), score, accept, max_calls=18)
    H = DEFAULT_K_ALPHA * np.sqrt(D + best_b * P)
    print(f"   Empirical floor b_min : {floor:.6f}")
    print(f"   Calibrated b_g        : {best_b:.6f} (evaluated {len(trace)} LP candidates)")
    print(f"   K_LP                  : {best_fit['K']:.4f} <= {DEFAULT_K_ALPHA}")
    print(f"   Max LP violation      : {best_fit['max_violation']:.2e}")
    print(f"   Training exceedances  : {best_fit['training_exceedances']} / {n}")
    print(f"   Mean / Median bound H : {H.mean():.3f} / {np.median(H):.3f} TECU")

if __name__ == "__main__":
    main()
