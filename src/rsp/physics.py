"""Physics models of path loss.

Free-space path loss (Friis), in dB, with d in km and f in MHz:
    FSPL = 20 log10(d_km) + 20 log10(f_MHz) + 32.44
(Rappaport, *Wireless Communications*, 2nd ed., Sec. 4.2, in dB form;
ITU-R Recommendation P.525.)

Log-distance path loss with log-normal shadowing (Rappaport, Sec. 4.9):
    PL(d) = PL(d0) + 10 n log10(d / d0) + X_sigma
n = 2 in free space, ~2.7-3.5 in urban cellular, up to ~5 in shadowed urban
(Rappaport Table 4.2). X_sigma is log-normal shadowing.

For received power the same model reads
    RSRP(d) = A - 10 n log10(d / 1 m),     A = P_tx + G - PL(1 m)
which is *linear* in log10(d), so A and n follow from ordinary least squares.
We fit one (A, n) per cell: each cell has its own transmit power, antenna
and frequency, all of which are absorbed into A.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fspl_db(d_m, f_mhz):
    """Free-space path loss in dB (Friis). d in metres, f in MHz."""
    d_km = np.asarray(d_m, dtype=float) / 1e3
    return 20 * np.log10(d_km) + 20 * np.log10(f_mhz) + 32.44


def log_distance_rsrp(d_m, a_dbm, n):
    """RSRP predicted by the log-distance model, d0 = 1 m."""
    return a_dbm - 10.0 * n * np.log10(d_m)


# Physically plausible range of the path-loss exponent: 2 (free space) to
# about 6 (obstructed in buildings), Rappaport Table 4.2.
N_MIN, N_MAX = 2.0, 6.0


def fit_log_distance(d_m, rsrp_dbm, bounds=(N_MIN, N_MAX)) -> tuple[float, float]:
    """Least-squares fit of RSRP = A - 10 n log10(d). Returns (A, n).

    Design matrix columns: [1, -10 log10 d]; parameters: [A, n].

    If the unconstrained exponent falls outside ``bounds`` it is clipped to
    the nearest bound and A is refitted with n fixed. Because the squared
    error is a convex (bowl-shaped) function of n, this *is* the exact
    bounded least-squares solution. It matters when a cell has data over
    only a narrow distance range: then the slope is poorly determined and
    an unconstrained fit can return a nonsensical n (e.g. n < 0 or n > 10)
    that extrapolates terribly.
    """
    d_m = np.asarray(d_m, dtype=float)
    y = np.asarray(rsrp_dbm, dtype=float)
    X = np.column_stack([np.ones_like(d_m), -10.0 * np.log10(d_m)])
    (a, n), *_ = np.linalg.lstsq(X, y, rcond=None)
    if bounds is not None and not bounds[0] <= n <= bounds[1]:
        n = float(np.clip(n, *bounds))
        a = float(np.mean(y + 10.0 * n * np.log10(d_m)))   # best A given n
    return float(a), float(n)


class PhysicsModel:
    """Per-cell log-distance model with exponent fitted to training data.

    min_points: a cell with fewer training bins than this uses the pooled
    fit over all cells instead (too little data for its own slope).
    """

    def __init__(self, min_points: int = 30):
        self.min_points = min_points

    def fit(self, df: pd.DataFrame) -> "PhysicsModel":
        # Pooled fit, used for unseen or data-poor cells.
        self.global_ = fit_log_distance(df["dist_m"], df["rsrp_dbm"])
        self.params_ = {
            cid: fit_log_distance(g["dist_m"], g["rsrp_dbm"])
            for cid, g in df.groupby("cell_id") if len(g) >= self.min_points
        }
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = np.empty(len(df))
        for k, (cid, d) in enumerate(zip(df["cell_id"], df["dist_m"])):
            a, n = self.params_.get(cid, self.global_)
            out[k] = log_distance_rsrp(d, a, n)
        return out
