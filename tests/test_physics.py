"""Known values of the physics models."""

import numpy as np
import pytest

from rsp.physics import fit_log_distance, fspl_db, log_distance_rsrp
from rsp.synth import antenna_gain_db, pathloss_uma_nlos


def test_fspl_known_value():
    # Friis: FSPL = 20 log10(1 km) + 20 log10(2630 MHz) + 32.44
    #             = 0 + 68.40 + 32.44 = 100.84 dB
    assert fspl_db(1000.0, 2630.0) == pytest.approx(100.84, abs=0.01)


def test_fspl_inverse_square_law():
    # Doubling the distance in free space costs 20 log10(2) = 6.02 dB.
    assert fspl_db(2000, 811) - fspl_db(1000, 811) == pytest.approx(6.02, abs=0.01)


def test_log_distance_fit_recovers_parameters():
    # Noise-free data generated with A = -30 dBm, n = 3.5 must be recovered.
    d = np.geomspace(20, 2000, 200)
    a, n = fit_log_distance(d, log_distance_rsrp(d, -30.0, 3.5))
    assert a == pytest.approx(-30.0, abs=1e-9)
    assert n == pytest.approx(3.5, abs=1e-9)


def test_log_distance_fit_with_noise():
    # With 6 dB shadowing and 5000 points, n should be within ~0.1.
    rng = np.random.default_rng(0)
    d = np.geomspace(20, 2000, 5000)
    y = log_distance_rsrp(d, -30.0, 3.5) + rng.normal(0, 6, d.size)
    _, n = fit_log_distance(d, y)
    assert n == pytest.approx(3.5, abs=0.1)


def test_uma_nlos_known_value():
    # 3GPP TR 38.901 UMa NLOS at d3D ~ 1 km, fc = 2 GHz, h_UT = 1.5 m:
    # 13.54 + 39.08*log10(1000.2) + 20*log10(2) = 13.54 + 117.24 + 6.02 = 136.8
    # (the LOS branch is lower there, so max() returns the NLOS value)
    pl = pathloss_uma_nlos(np.array([1000.0]), 2000.0, h_bs=25.0)
    assert pl[0] == pytest.approx(136.8, abs=0.1)


def test_antenna_pattern():
    assert antenna_gain_db(90.0, 90.0) == 0.0               # boresight
    assert antenna_gain_db(90.0 + 32.5, 90.0) == pytest.approx(-3.0)  # half 3 dB beamwidth
    assert antenna_gain_db(270.0, 90.0) == -30.0            # back lobe floor


def test_exponent_is_bounded():
    # Data that increases with distance (n < 0 unconstrained) is unphysical;
    # the fit must clip n to the lower bound 2 and refit A.
    d = np.geomspace(100, 200, 50)
    y = -80.0 + 5.0 * np.log10(d)
    a, n = fit_log_distance(d, y)
    assert n == 2.0
    assert a == pytest.approx(np.mean(y + 20.0 * np.log10(d)))
    _, n_free = fit_log_distance(d, y, bounds=None)
    assert n_free < 0
