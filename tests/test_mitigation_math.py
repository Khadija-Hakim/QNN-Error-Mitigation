"""Unit tests for the TREX / ZNE maths (no Qiskit needed).

Run:  python -m pytest tests     or     python tests/test_mitigation_math.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.mitigation_analysis import analyze  # noqa: E402
from src.mitigation_math import (  # noqa: E402
    prob_to_z, trex_correct, twirled_z, z_from_counts, z_to_prob, zne_extrapolate,
)


def measured_p1(p_true1, e01, e10):
    """Readout channel: P(read 1)."""
    return (1 - e10) * p_true1 + e01 * (1 - p_true1)


def test_z_from_counts():
    assert z_from_counts({"0": 750, "1": 250}) == 0.5
    assert z_from_counts({"0": 750, "1": 250}, flipped=True) == -0.5
    assert z_from_counts({"1": 10}) == -1.0


def test_prob_z_roundtrip():
    p = np.array([0.0, 0.2, 0.5, 1.0])
    assert np.allclose(z_to_prob(prob_to_z(p)), p)


def test_trex_removes_asymmetric_readout_exactly():
    e01, e10 = 0.02, 0.07
    for p_true in [0.05, 0.3, 0.5, 0.9]:
        z_true = 1 - 2 * p_true
        z_plain = 1 - 2 * measured_p1(p_true, e01, e10)
        # X before measurement: true state flipped, outcome flipped back
        z_flip = -(1 - 2 * measured_p1(1 - p_true, e01, e10))
        z_cal = twirled_z(1 - 2 * measured_p1(0, e01, e10),
                          -(1 - 2 * measured_p1(1, e01, e10)))
        assert abs(z_plain - z_true) > 1e-3          # readout really biases it
        assert np.isclose(trex_correct(twirled_z(z_plain, z_flip), z_cal), z_true)


def test_symmetric_readout_never_flips_label():
    e = 0.2
    for p_true in np.linspace(0, 1, 101):
        p_meas = measured_p1(p_true, e, e)
        assert np.isclose(p_meas - 0.5, (1 - 2 * e) * (p_true - 0.5))
        if p_true != 0.5:
            assert (p_meas >= 0.5) == (p_true >= 0.5)


def test_zne_extrapolation():
    factors = [1, 3, 5]
    assert np.isclose(zne_extrapolate(factors, [0.8 - 0.1 * f for f in factors]), 0.8)
    quad = [0.9 - 0.05 * f + 0.004 * f ** 2 for f in factors]
    assert np.isclose(zne_extrapolate(factors, quad, "richardson"), 0.9)
    expo = [0.7 * np.exp(-0.1 * f) for f in factors]
    assert np.isclose(zne_extrapolate(factors, expo, "exponential"), 0.7)
    assert zne_extrapolate(factors, [0.99, 0.5, 0.0], "richardson") <= 1.0  # clipped


def test_analyze_noiseless_counts_recover_ideal():
    p_exact = np.array([0.1, 0.8, 0.45])
    y = np.array([0, 1, 0])
    shots, factors = 100000, [1, 3, 5]
    index, counts = [], []
    for flip in (False, True):
        index.append({"kind": "calibration", "sample": -1, "factor": 1, "flip": flip})
        n1 = shots if flip else 0
        counts.append({"0": shots - n1, "1": n1})
    for s, p in enumerate(p_exact):
        for f in factors:
            for flip in (False, True):
                index.append({"kind": "sample", "sample": s, "factor": f, "flip": flip})
                n1 = round(shots * ((1 - p) if flip else p))
                counts.append({"0": shots - n1, "1": n1})
    _, summary, _ = analyze(index, counts, shots, y, p_exact, factors, n_bootstrap=20)
    for method in ["raw", "trex", "zne_linear", "zne_richardson", "trex_zne"]:
        row = summary[summary.method == method].iloc[0]
        assert row.d_prob < 1e-4, method
        assert row.accuracy == 1.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
