# -*- coding: utf-8 -*-
"""36-group state-dependent SD-STEC protection-bound lookup table.

Group definitions (frozen from 2025 223-day European multi-GNSS calibration):
  - State N (24 groups, key '0|<dof_bin>,<t0_bin>,<f_bin>,<hull_bin>'):
      dof_bin  : 0 if DOF <= 12 else 1 (DOF >= 13)
      t0_bin   : 0 if T0 < 0.10, 1 if 0.10 <= T0 < 0.30, 2 if T0 >= 0.30
      f_bin    : 0 if f < 0.30 else 1, where f = D / (D + P)
      hull_bin : 0 if inside convex hull (hull_km <= 0) else 1 (hull_km > 0)
      Bound    : H_i = k_alpha * sqrt(D_i + b_g * P_i)
  - State S (6 groups, key 'S:<dof_bin>,<t0_bin>') and State U (6 groups, key 'U:<dof_bin>,<t0_bin>'):
      dof_bin  : 0 if DOF <= 12 else 1 (DOF >= 13)
      t0_bin   : 0 if T0 < 0.25, 1 if 0.25 <= T0 < 0.50, 2 if T0 >= 0.50
      Bound    : H_i = k_alpha * sqrt(c_{m,g} * (D_i + P_i))
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple, Union
import numpy as np
from scipy.special import gammaincinv

DEFAULT_K_ALPHA = 5.33
DEFAULT_MODELS_PATH = Path(__file__).resolve().parents[1] / "data" / "models_36groups.json"


def chi2_upper_999(dof: Union[int, np.ndarray]) -> np.ndarray:
    """99.9th percentile of chi-square distribution with given degrees of freedom."""
    nu = np.asarray(dof, dtype=float)
    return 2.0 * gammaincinv(0.5 * nu, 0.999)


def compute_T0(Q: Union[float, np.ndarray], dof: Union[int, np.ndarray]) -> np.ndarray:
    """Normalized chi-square statistic T0 = Q / chi2_{dof, 0.999}."""
    return np.asarray(Q, dtype=float) / chi2_upper_999(dof)


class StateDependentLookupTable:
    """Lookup table for server-side regional SD-STEC protection bounds."""

    def __init__(self, models: Dict[str, Dict], k_alpha: float = DEFAULT_K_ALPHA):
        if len(models) != 36:
            raise ValueError(f"Expected 36 calibration groups, got {len(models)}.")
        self.models = models
        self.k_alpha = float(k_alpha)

    @classmethod
    def from_json(cls, path: Union[str, Path] = DEFAULT_MODELS_PATH, k_alpha: float = DEFAULT_K_ALPHA) -> "StateDependentLookupTable":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data, k_alpha=k_alpha)

    @staticmethod
    def group_key(state: str, dof: int, T0: float, P: float, D: float, hull_km: float) -> str:
        st = state.strip().upper()
        if st not in ("N", "S", "U"):
            raise ValueError(f"State must be 'N', 'S', or 'U' (state 'X' is excluded); got {state!r}.")
        if dof < 1:
            raise ValueError(f"DOF must be >= 1; got {dof}.")
        dof_bin = 0 if dof <= 12 else 1
        if st == "N":
            t0_bin = 0 if T0 < 0.1 else (1 if T0 < 0.3 else 2)
            total = P + D
            if total <= 0:
                raise ValueError("P + D must be strictly positive.")
            f_val = D / total
            f_bin = 0 if f_val < 0.3 else 1
            hull_bin = 0 if hull_km <= 0.0 else 1
            return f"0|{dof_bin},{t0_bin},{f_bin},{hull_bin}"
        else:
            t0_bin = 0 if T0 < 0.25 else (1 if T0 < 0.5 else 2)
            return f"{st}:{dof_bin},{t0_bin}"

    def predict_one(
        self,
        state: str,
        dof: int,
        T0: float,
        process_sigma: float,
        measurement_sigma: float,
        hull_km: float,
    ) -> Tuple[float, float, str, float]:
        """Return (H_tecu, sigma_over_tecu, group_key, multiplier) for a single target."""
        P = float(process_sigma) ** 2
        D = float(measurement_sigma) ** 2
        key = self.group_key(state, dof, T0, P, D, hull_km)
        coef = float(self.models[key]["coef"])
        if key.startswith("0|"):
            var = D + coef * P
        else:
            var = coef * (D + P)
        sigma_over = float(np.sqrt(var))
        H = self.k_alpha * sigma_over
        return H, sigma_over, key, coef

    def predict_batch(
        self,
        states: np.ndarray,
        dofs: np.ndarray,
        T0s: np.ndarray,
        process_sigmas: np.ndarray,
        measurement_sigmas: np.ndarray,
        hull_kms: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized bound prediction returning (H_tecu, sigma_over_tecu) arrays."""
        n = len(states)
        H = np.empty(n, dtype=float)
        sig = np.empty(n, dtype=float)
        for i in range(n):
            h_i, s_i, _, _ = self.predict_one(
                str(states[i]),
                int(dofs[i]),
                float(T0s[i]),
                float(process_sigmas[i]),
                float(measurement_sigmas[i]),
                float(hull_kms[i]),
            )
            H[i] = h_i
            sig[i] = s_i
        return H, sig
