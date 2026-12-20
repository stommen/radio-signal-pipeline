"""Synthetic drive-test generator (fallback / CI data).

Writes two CSV files with the *same columns* as the DTU LTE drive-test
dataset (Thrane & Christiansen, IEEE DataPort, doi:10.21227/1xf4-eg98):

    feature_matrix.csv : Longitude, Latitude, Speed, Distance, Distance_x,
                         Distance_y, PCI, PCI_64, PCI_65, PCI_302
    output_matrix.csv  : SINR, RSRP, RSRQ, Power

plus a ``cells.csv`` describing the cells. Because the format is identical,
the ingest step cannot tell synthetic from real data, so the whole pipeline
is exercised in CI without needing the (login-protected) real files.

The "truth" used to generate RSRP is deliberately *richer* than the
single-slope log-distance model the physics baseline will fit:

  RSRP = P_RS + G_max + A_H(phi) - PL_UMa(d3D, f) - S(x, y) - F

  * PL_UMa : 3GPP TR 38.901 V17 Table 7.4.1-1, Urban Macro (UMa), NLOS
             path loss, PL = max(PL_LOS, PL_NLOS).
  * A_H    : 3GPP TR 38.901 Table 7.3-1 horizontal antenna pattern,
             A_H(phi) = -min(12 (phi/phi_3dB)^2, A_max), phi_3dB = 65 deg,
             A_max = 30 dB.
  * S      : spatially correlated log-normal shadowing, sigma = 6 dB and
             decorrelation distance ~50 m (38.901 Table 7.5-6, UMa NLOS).
             Built by smoothing white noise on a grid (a Gaussian rather than
             the exponential correlation of Gudmundson 1991 -- a simplification).
  * F      : residual small-scale fluctuation left after the receiver's
             averaging, modelled as Gaussian in dB with sigma = 2 dB.

So the physics baseline has a known model mismatch (antenna pattern and a
two-regime path loss) and an irreducible shadowing term. That is exactly the
situation where a hybrid model can help: the residual has learnable
structure (direction-dependent gain) plus noise that nobody can learn.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.constants import speed_of_light
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter

# Metres per degree of latitude (spherical Earth, R = 6371 km).
M_PER_DEG_LAT = 111_195.0

# Reference point roughly at the DTU Lyngby campus, used only to place the
# synthetic area somewhere plausible.
LAT0, LON0 = 55.785, 12.520

# Synthetic cells, mirroring the structure of the DTU set: two sectors at
# 811 MHz on one site and one sector at 2630 MHz on another site.
# Positions are offsets (east, north) in metres from (LAT0, LON0).
CELLS = [
    # cell_id, freq_mhz, east_m, north_m, azimuth_deg, h_bs_m
    (64, 811.0, -300.0, 200.0, 60.0, 30.0),
    (65, 811.0, -300.0, 200.0, 180.0, 30.0),
    (302, 2630.0, 400.0, -250.0, 300.0, 25.0),
]

P_RS_DBM = 18.0      # reference-signal power per resource element [dBm]
G_MAX_DBI = 15.0     # typical macro sector antenna gain [dBi]
H_UT_M = 1.5         # receiver (car roof) height [m]


def pathloss_uma_nlos(d2d_m, f_mhz, h_bs=25.0, h_ut=H_UT_M):
    """3GPP TR 38.901 UMa NLOS path loss in dB (Table 7.4.1-1).

    d2d_m : horizontal distance [m];  f_mhz : carrier frequency [MHz].
    """
    fc = f_mhz / 1e3                                   # formula uses GHz
    d3d = np.sqrt(d2d_m**2 + (h_bs - h_ut) ** 2)
    # Breakpoint distance d'_BP = 4 h'_BS h'_UT f_c / c with effective heights
    # (h' = h - 1 m environment height), see note 1 of Table 7.4.1-1.
    d_bp = 4 * (h_bs - 1.0) * (h_ut - 1.0) * fc * 1e9 / speed_of_light
    pl1 = 28.0 + 22 * np.log10(d3d) + 20 * np.log10(fc)
    pl2 = (28.0 + 40 * np.log10(d3d) + 20 * np.log10(fc)
           - 9 * np.log10(d_bp**2 + (h_bs - h_ut) ** 2))
    pl_los = np.where(d2d_m <= d_bp, pl1, pl2)
    pl_nlos = (13.54 + 39.08 * np.log10(d3d) + 20 * np.log10(fc)
               - 0.6 * (h_ut - 1.5))
    return np.maximum(pl_los, pl_nlos)


def antenna_gain_db(bearing_deg, azimuth_deg, phi_3db=65.0, a_max=30.0):
    """3GPP TR 38.901 Table 7.3-1 horizontal pattern (relative gain, dB)."""
    phi = (bearing_deg - azimuth_deg + 180.0) % 360.0 - 180.0  # wrap to ±180
    return -np.minimum(12.0 * (phi / phi_3db) ** 2, a_max)


def shadowing_field(rng, extent_m, res_m=5.0, sigma_db=6.0, corr_m=50.0):
    """Return a function (east, north) -> shadowing in dB.

    White Gaussian noise on a grid is smoothed with a Gaussian kernel whose
    width sets the correlation distance, then rescaled to std = sigma_db.
    """
    n = int(2 * extent_m / res_m) + 1
    axis = np.linspace(-extent_m, extent_m, n)
    field = gaussian_filter(rng.standard_normal((n, n)), sigma=corr_m / res_m)
    field *= sigma_db / field.std()
    interp = RegularGridInterpolator((axis, axis), field)
    return lambda east, north: interp(np.column_stack([east, north]))


def drive_route(rng, n_samples, extent_m, step_m=2.0):
    """A random 'drive' along straight street segments of a Manhattan grid.

    Returns east/north positions [m] and speed [km/h] for n_samples points.
    """
    block = 120.0                                    # street spacing [m]
    pos = np.array([0.0, 0.0])
    east, north = [], []
    while len(east) < n_samples:
        # Pick a random direction along the grid and a random segment length.
        direction = rng.choice([(1, 0), (-1, 0), (0, 1), (0, -1)])
        length = block * rng.integers(1, 4)
        steps = int(length / step_m)
        for _ in range(steps):
            nxt = pos + step_m * np.asarray(direction, dtype=float)
            if np.any(np.abs(nxt) > extent_m * 0.9):
                break                                 # turn at the area edge
            pos = nxt
            east.append(pos[0])
            north.append(pos[1])
    east = np.asarray(east[:n_samples])
    north = np.asarray(north[:n_samples])
    speed = np.clip(rng.normal(30.0, 8.0, n_samples), 0.0, 60.0)
    return east, north, speed


def generate(out_dir: str | Path, n_samples: int = 12_000, seed: int = 0,
             extent_m: float = 1_000.0) -> Path:
    """Generate synthetic drive-test CSVs in DTU format into ``out_dir``."""
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    east, north, speed = drive_route(rng, n_samples, extent_m)

    # Received power from every cell at every point; the UE is then served by
    # the strongest cell, as in a real network (simplified cell selection).
    n_cells = len(CELLS)
    rsrp_all = np.empty((n_samples, n_cells))
    # One shadowing field per *site* (sectors on one mast share the path).
    sites = {}
    for j, (cid, f, ce, cn, az, h) in enumerate(CELLS):
        site_key = (ce, cn)
        if site_key not in sites:
            sites[site_key] = shadowing_field(rng, extent_m * 1.5)
        dx, dy = east - ce, north - cn
        d2d = np.maximum(np.hypot(dx, dy), 10.0)      # 38.901 valid from 10 m
        bearing = np.degrees(np.arctan2(dx, dy)) % 360.0
        rsrp_all[:, j] = (P_RS_DBM + G_MAX_DBI + antenna_gain_db(bearing, az)
                          - pathloss_uma_nlos(d2d, f, h_bs=h)
                          - sites[site_key](east, north))
    rsrp_all += rng.normal(0.0, 2.0, rsrp_all.shape)  # residual fluctuation
    serving = rsrp_all.argmax(axis=1)

    rows_f, rows_o = [], []
    noise_dbm = -125.0          # thermal noise per resource element (approx.)
    for i in range(n_samples):
        j = serving[i]
        cid, f, ce, cn, az, h = CELLS[j]
        dx, dy = east[i] - ce, north[i] - cn
        rsrp = rsrp_all[i, j]
        # Interference = other cells on the same carrier frequency.
        same_f = [k for k, c in enumerate(CELLS) if c[1] == f and k != j]
        interf_mw = sum(10 ** (rsrp_all[i, k] / 10) for k in same_f)
        sinr = rsrp - 10 * np.log10(interf_mw + 10 ** (noise_dbm / 10))
        # RSSI over 50 resource blocks (10 MHz): 600 subcarriers.
        rssi = 10 * np.log10(600 * (10 ** (rsrp / 10) + interf_mw
                                    + 10 ** (noise_dbm / 10)))
        rsrq = 10 * np.log10(50) + rsrp - rssi        # TS 36.214 definition
        lat = LAT0 + north[i] / M_PER_DEG_LAT
        lon = LON0 + east[i] / (M_PER_DEG_LAT * np.cos(np.radians(LAT0)))
        rows_f.append({
            "Longitude": lon, "Latitude": lat, "Speed": speed[i],
            "Distance": np.hypot(dx, dy) / 1e3,       # km, as in DTU data
            # DTU convention: Distance_x / _y are latitude / longitude
            # offsets from the serving site in degrees (see ingest.py).
            "Distance_x": lat - (LAT0 + cn / M_PER_DEG_LAT),
            "Distance_y": lon - (LON0 + ce / (M_PER_DEG_LAT
                                              * np.cos(np.radians(LAT0)))),
            "PCI": cid,
            "PCI_64": int(cid == 64), "PCI_65": int(cid == 65),
            "PCI_302": int(cid == 302),
        })
        rows_o.append({"SINR": sinr, "RSRP": rsrp, "RSRQ": rsrq,
                       "Power": rssi})

    pd.DataFrame(rows_f).to_csv(out_dir / "feature_matrix.csv")
    pd.DataFrame(rows_o).to_csv(out_dir / "output_matrix.csv")
    pd.DataFrame(
        [{"cell_id": c[0], "freq_mhz": c[1],
          "description": f"synthetic, azimuth {c[4]:.0f} deg"} for c in CELLS]
    ).to_csv(out_dir / "cells.csv", index=False)
    return out_dir


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", default="data/raw/synthetic")
    p.add_argument("--n", type=int, default=12_000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    print("wrote", generate(a.out, a.n, a.seed))
