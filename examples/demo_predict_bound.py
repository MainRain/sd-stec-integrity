# -*- coding: utf-8 -*-
"""Demo 1: Load the frozen 36-group lookup table and compute SD-STEC protection bounds."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sd_stec_overbound import StateDependentLookupTable, compute_T0

def main():
    lut = StateDependentLookupTable.from_json()
    print(f"Loaded frozen lookup table with {len(lut.models)} groups (k_alpha={lut.k_alpha}).\n")

    scenarios = [
        ("High-DOF interior nominal",      "N", 18,  4.0, 0.40, 0.12, -120.0),
        ("Low-DOF interior nominal",       "N",  4,  3.5, 0.45, 0.15,  -80.0),
        ("Low-DOF exterior high-T0",       "N",  3, 12.0, 0.55, 0.18,   95.0),
        ("Locally unresolved (state U)",   "U",  8, 10.0, 0.48, 0.16,  -50.0),
        ("Spatially explained (state S)",  "S",  6, 15.0, 0.50, 0.15,  -30.0),
    ]
    print(f"{'Scenario':34s} | {'Group':10s} | {'T0':6s} | {'Mult':7s} | {'sigma_over':10s} | {'H (TECU)':9s}")
    print("-" * 92)
    for label, st, dof, Q, ps, ms, hull in scenarios:
        t0 = float(compute_T0(Q, dof))
        H, sig_over, gkey, coef = lut.predict_one(st, dof, t0, ps, ms, hull)
        print(f"{label:34s} | {gkey:10s} | {t0:6.3f} | {coef:7.4f} | {sig_over:10.4f} | {H:9.4f}")

if __name__ == "__main__":
    main()
