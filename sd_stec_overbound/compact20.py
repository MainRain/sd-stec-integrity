# -*- coding: utf-8 -*-
"""Reader and eligibility filter for SDIonModel compact20 (*.sd_calibration) outputs.

Applies ONLY the published online prediction-eligibility domain defined in the paper
(zero error trimming, zero outlier removal, zero silent dropping of finite-variance rows).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Union
import numpy as np
import pandas as pd

from .lookup_table import StateDependentLookupTable, compute_T0

COMPACT20_COLUMNS = [
    "day", "sod", "target", "reference", "receiver",
    "error", "process_sigma", "measurement_sigma", "dof", "Q",
    "regional_state", "regional_available", "loo_state", "loo_available",
    "rcm2d", "rfit2d", "nearest_km", "hull_km", "condition_class", "condition_reason",
]
STATE_MAP = {0: "N", 1: "S", 2: "U", 3: "X"}


def load_compact20_eligible(path: Union[str, Path]) -> pd.DataFrame:
    """Load an SDIonModel compact20 *.sd_calibration file and retain all eligible N/S/U rows.

    Eligibility criteria (identical to the paper's offline calibration/validation pipeline):
      - All numeric columns finite
      - process_sigma >= 0, measurement_sigma >= 0, process_sigma^2 + measurement_sigma^2 > 0
      - dof integer in [1, 65535], Q >= 0
      - regional_state == 0, regional_available == 1, loo_available == 1
      - Geometric support domain: 0 <= rcm2d < 2, 0 < rfit2d < 2000, 0 <= nearest_km < 1000, hull_km < 500
      - condition_class in {0 (N), 1 (S), 2 (U)} (state 3 = X is excluded as unavailable)
    """
    df = pd.read_csv(
        path,
        sep=r"\s+",
        comment="#",
        header=None,
        names=COMPACT20_COLUMNS,
    )
    num_cols = COMPACT20_COLUMNS[5:]
    x = df[num_cols].to_numpy(dtype=float)
    valid = (
        np.isfinite(x).all(axis=1)
        & (x[:, 1] >= 0.0)
        & (x[:, 2] >= 0.0)
        & (x[:, 3] >= 1.0)
        & (x[:, 3] == np.floor(x[:, 3]))
        & (x[:, 3] < 65536.0)
        & (x[:, 4] >= 0.0)
        & (x[:, 5] == 0.0)
        & (x[:, 6] == 1.0)
        & (x[:, 8] == 1.0)
        & (x[:, 9] >= 0.0)
        & (x[:, 9] < 2.0)
        & (x[:, 10] > 0.0)
        & (x[:, 10] < 2000.0)
        & (x[:, 11] >= 0.0)
        & (x[:, 11] < 1000.0)
        & (x[:, 12] < 500.0)
        & np.isin(x[:, 13], [0.0, 1.0, 2.0])
    )
    out = df.loc[valid].copy().reset_index(drop=True)
    p = out["process_sigma"].to_numpy(dtype=float) ** 2
    d = out["measurement_sigma"].to_numpy(dtype=float) ** 2
    if not np.all((p + d) > 0.0):
        raise ValueError("Encountered eligible row with both P=0 and D=0.")
    out["P"] = p
    out["D"] = d
    out["dof"] = out["dof"].astype(int)
    out["T0"] = compute_T0(out["Q"].to_numpy(dtype=float), out["dof"].to_numpy(dtype=int))
    out["f"] = d / (p + d)
    out["state"] = out["condition_class"].astype(int).map(STATE_MAP)
    return out


def evaluate_compact20_file(
    path: Union[str, Path],
    lut: StateDependentLookupTable,
) -> Dict[str, Dict[str, float]]:
    """Apply the frozen 36-group lookup table to a compact20 file (vectorized) and summarize metrics."""
    df = load_compact20_eligible(path)
    p = df["P"].to_numpy(dtype=float)
    d = df["D"].to_numpy(dtype=float)
    e = df["error"].to_numpy(dtype=float)
    dof = df["dof"].to_numpy(dtype=int)
    t0 = df["T0"].to_numpy(dtype=float)
    f = df["f"].to_numpy(dtype=float)
    hull = df["hull_km"].to_numpy(dtype=float)
    m = df["condition_class"].to_numpy(dtype=int)

    dof_b = (dof >= 13).astype(int)
    t0_n = np.where(t0 < 0.1, 0, np.where(t0 < 0.3, 1, 2))
    t0_su = np.where(t0 < 0.25, 0, np.where(t0 < 0.5, 1, 2))
    f_b = (f >= 0.3).astype(int)
    hull_b = (hull > 0.0).astype(int)

    var = np.empty(len(df), dtype=float)
    # Vectorized lookup across all 36 frozen groups
    for key, info in lut.models.items():
        coef = float(info["coef"])
        if key.startswith("0|"):
            db, tb, fb, hb = map(int, key.split("|")[1].split(","))
            mask = (m == 0) & (dof_b == db) & (t0_n == tb) & (f_b == fb) & (hull_b == hb)
            var[mask] = d[mask] + coef * p[mask]
        else:
            st_char, rest = key.split(":")
            st_code = 1 if st_char == "S" else 2
            db, tb = map(int, rest.split(","))
            mask = (m == st_code) & (dof_b == db) & (t0_su == tb)
            var[mask] = coef * (d[mask] + p[mask])

    H = lut.k_alpha * np.sqrt(var)
    abs_e = np.abs(e)
    exceed = abs_e > H

    summary: Dict[str, Dict[str, float]] = {}
    for label, mask in (
        ("ALL", np.ones(len(df), dtype=bool)),
        ("N", m == 0),
        ("S", m == 1),
        ("U", m == 2),
    ):
        n = int(mask.sum())
        if n == 0:
            summary[label] = {"n": 0, "mean_H": float("nan"), "median_H": float("nan"), "rmse": float("nan"), "exceedances": 0}
        else:
            summary[label] = {
                "n": n,
                "mean_H": float(H[mask].mean()),
                "median_H": float(np.median(H[mask])),
                "rmse": float(np.sqrt(np.mean(e[mask] ** 2))),
                "exceedances": int(exceed[mask].sum()),
            }
    return summary
