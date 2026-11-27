"""
AME2020 Atomic Mass Evaluation parser, Liquid Drop Model (Bethe-Weizsaecker)
baseline fitter, and physics-informed feature builder for nuclear binding
energy residual learning.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

MAGIC_NUMBERS = np.array([2, 8, 20, 28, 50, 82, 126], dtype=np.float64)


def parse_ame2020(
    filepath: str | Path,
    min_z: int = 8,
    min_n: int = 8,
) -> pd.DataFrame:
    """Parse the unrounded AME2020 table, keeping evaluated experimental entries."""
    return _parse_mass_table(filepath, min_z, min_n, (42, 54, 67, 68, 78))


def parse_ame2016(
    filepath: str | Path,
    min_z: int = 8,
    min_n: int = 8,
) -> pd.DataFrame:
    """Parse the unrounded AME2016 table, using its published field widths."""
    return _parse_mass_table(filepath, min_z, min_n, (41, 52, 63, 63, 72))


def _parse_mass_table(
    filepath: str | Path,
    min_z: int,
    min_n: int,
    boundaries: tuple[int, int, int, int, int],
) -> pd.DataFrame:
    mass_end, binding_start, binding_end, uncertainty_start, uncertainty_end = boundaries
    records = []
    # Fixed-width AME2020 format after header (starts after '1N-Z' header line)
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    data_started = False
    for line in lines:
        if "MASS EXCESS" in line or "1N-Z" in line:
            data_started = True
            continue
        if not data_started or len(line.strip()) == 0:
            continue
        # Skip unit header line
        if "(keV)" in line:
            continue

        # Coordinates occupy the same columns in both editions.
        try:
            n_val = int(line[4:9].strip())
            z_val = int(line[9:14].strip())
            a_val = int(line[14:19].strip())
            el = line[20:23].strip()
            me_str = line[28:mass_end].strip()
            be_a_str = line[binding_start:binding_end].strip()
            be_unc_str = line[uncertainty_start:uncertainty_end].strip()
        except (ValueError, IndexError):
            continue

        # Exclude non-experimental (estimated, '#') or uncalculable ('*') entries
        if "#" in me_str or "#" in be_a_str or "#" in be_unc_str:
            continue
        if "*" in be_a_str or "*" in be_unc_str:
            continue

        try:
            be_a_kev = float(be_a_str)
            be_a_unc_kev = float(be_unc_str)
        except ValueError:
            continue

        if z_val < min_z or n_val < min_n:
            continue

        be_exp_mev = (a_val * be_a_kev) / 1000.0
        be_unc_mev = (a_val * be_a_unc_kev) / 1000.0

        records.append(
            {
                "N": n_val,
                "Z": z_val,
                "A": a_val,
                "EL": el,
                "BE_per_A_keV": be_a_kev,
                "BE_exp_MeV": be_exp_mev,
                "BE_unc_MeV": be_unc_mev,
                "I_asym": (n_val - z_val) / float(a_val),
            }
        )

    df = pd.DataFrame(records)
    df = df.sort_values(["Z", "N"]).reset_index(drop=True)
    return df


def _ldm_design_matrix(Z: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Construct design matrix for the 5-parameter Bethe-Weizsaecker LDM."""
    A = Z + N
    delta = np.where(
        (Z % 2 == 0) & (N % 2 == 0),
        1.0,
        np.where((Z % 2 == 1) & (N % 2 == 1), -1.0, 0.0),
    )
    X_ldm = np.column_stack(
        [
            A,
            -(A ** (2.0 / 3.0)),
            -(Z * (Z - 1.0)) / (A ** (1.0 / 3.0)),
            -((A - 2.0 * Z) ** 2) / A,
            delta * (A ** (-0.5)),
        ]
    )
    return X_ldm


class LiquidDropModel:
    """5-parameter Bethe-Weizsaecker Semi-Empirical Mass Formula (SEMF)."""

    def __init__(self) -> None:
        self.coeffs_: np.ndarray | None = None  # [a_v, a_s, a_c, a_a, a_p]

    def fit(self, Z: np.ndarray, N: np.ndarray, BE_exp: np.ndarray) -> "LiquidDropModel":
        X = _ldm_design_matrix(Z.astype(np.float64), N.astype(np.float64))
        self.coeffs_, _, _, _ = np.linalg.lstsq(X, BE_exp.astype(np.float64), rcond=None)
        return self

    def predict(self, Z: np.ndarray, N: np.ndarray) -> np.ndarray:
        if self.coeffs_ is None:
            raise RuntimeError("LiquidDropModel must be fitted before calling predict().")
        X = _ldm_design_matrix(Z.astype(np.float64), N.astype(np.float64))
        return X @ self.coeffs_


def _dist_to_magic(val: np.ndarray) -> np.ndarray:
    """Minimum absolute distance from nucleon number to magic shell closures."""
    diffs = np.abs(val[:, None] - MAGIC_NUMBERS[None, :])
    return np.min(diffs, axis=1)


def build_features(df: pd.DataFrame) -> np.ndarray:
    """Build 7 physics-informed input features for nuclear mass residual learning.

    Features:
        0: Z (proton number)
        1: N (neutron number)
        2: A (mass number)
        3: I = (N - Z) / A (isospin asymmetry)
        4: delta_pair = ((-1)^Z + (-1)^N) / 2  in {-1, 0, +1}
        5: nu_Z = min_m |Z - Z_m| (distance to nearest proton magic number)
        6: nu_N = min_m |N - N_m| (distance to nearest neutron magic number)
    """
    Z = df["Z"].to_numpy(dtype=np.float64)
    N = df["N"].to_numpy(dtype=np.float64)
    A = df["A"].to_numpy(dtype=np.float64)
    I_asym = (N - Z) / A
    delta_pair = 0.5 * (((-1.0) ** Z) + ((-1.0) ** N))
    nu_Z = _dist_to_magic(Z)
    nu_N = _dist_to_magic(N)
    return np.column_stack([Z, N, A, I_asym, delta_pair, nu_Z, nu_N])


def make_extrapolation_split(
    df: pd.DataFrame,
    top_frac: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Hold out the most neutron-rich nuclei (highest isospin asymmetry I = (N-Z)/A)."""
    threshold = np.quantile(df["I_asym"].to_numpy(), 1.0 - top_frac)
    test_mask = (df["I_asym"].to_numpy() >= threshold)
    train_idx = np.where(~test_mask)[0]
    test_idx = np.where(test_mask)[0]
    return train_idx, test_idx
