"""Pure-NumPy maths for TREX and ZNE (no Qiskit import, unit-testable).

The QNN output is P(class 1) = P(qubit 0 reads 1) = (1 - <Z0>) / 2, so both
mitigation methods are applied to the expectation value <Z0>.

TREX (Twirled Readout Error eXtinction, van den Berg et al. 2022)
    Each circuit is measured twice: as-is, and with an X gate just before the
    measurement whose outcome is flipped back classically. Averaging the two
    turns any readout error (even asymmetric) into a single multiplicative
    factor f:  <Z>_twirled = f * <Z>_true.  f is measured on a calibration
    circuit that prepares |0> (true <Z> = 1) with the same twirl, and the
    estimate is divided by it.

ZNE (Zero-Noise Extrapolation, Temme et al. 2017)
    The circuit unitary U is "folded" into U (U^dagger U)^k, which has the same
    ideal output but roughly (2k + 1) times the gate noise. <Z> is measured at
    noise factors lambda = 1, 3, 5 and extrapolated back to lambda = 0.
"""
import numpy as np


def z_from_counts(counts, flipped=False):
    """<Z> of the single measured bit. If `flipped`, an X was applied before
    measuring, so the classical outcome is flipped back here."""
    n0 = counts.get("0", 0)
    n1 = counts.get("1", 0)
    total = n0 + n1
    if total == 0:
        raise ValueError("Empty counts.")
    z = (n0 - n1) / total
    return -z if flipped else z


def z_to_prob(z):
    """P(qubit 0 = 1) from <Z0>."""
    return (1.0 - np.asarray(z, dtype=float)) / 2.0


def prob_to_z(p):
    return 1.0 - 2.0 * np.asarray(p, dtype=float)


def clip_z(z):
    return np.clip(z, -1.0, 1.0)


def twirled_z(z_plain, z_flipped):
    """Average of the plain and the X-twirled (outcome-flipped) estimates."""
    return 0.5 * (np.asarray(z_plain) + np.asarray(z_flipped))


def trex_correct(z_twirled, z_calibration, min_calibration=0.2):
    """Divide by the twirled <Z> of the |0> calibration circuit. z_calibration
    may be an array (one value per circuit, broadcast against z_twirled) when
    circuits are read out on different physical qubits."""
    z_calibration = np.asarray(z_calibration, dtype=float)
    if np.min(np.abs(z_calibration)) < min_calibration:
        raise ValueError(
            f"Calibration <Z> = {np.min(np.abs(z_calibration)):.3f} is too small for TREX; "
            "readout is too noisy or the calibration circuit failed."
        )
    return clip_z(np.asarray(z_twirled, dtype=float) / z_calibration)


def zne_extrapolate(factors, values, method="linear"):
    """Extrapolate <Z>(lambda) to lambda = 0.

    method: 'linear'     least-squares straight line (robust default)
            'richardson' polynomial through all points (degree n - 1)
            'exponential' fit <Z> = a * exp(-b * lambda) (sign-preserving)
    """
    x = np.asarray(factors, dtype=float)
    v = np.asarray(values, dtype=float)
    if len(x) != len(v) or len(x) < 2:
        raise ValueError("Need at least two (factor, value) pairs.")
    if method == "linear":
        coefficients = np.polyfit(x, v, 1)
        return float(clip_z(np.polyval(coefficients, 0.0)))
    if method == "richardson":
        coefficients = np.polyfit(x, v, len(x) - 1)
        return float(clip_z(np.polyval(coefficients, 0.0)))
    if method == "exponential":
        sign = np.sign(v[0]) if v[0] != 0 else 1.0
        magnitude = np.abs(v)
        if np.any(magnitude <= 1e-9) or np.any(np.sign(v) != sign):
            return zne_extrapolate(x, v, "linear")
        slope, intercept = np.polyfit(x, np.log(magnitude), 1)
        return float(clip_z(sign * np.exp(intercept)))
    raise ValueError(f"Unknown extrapolation method '{method}'.")


def shot_std_error(z, shots):
    """Standard error of a <Z> estimate from `shots` measurements."""
    z = np.asarray(z, dtype=float)
    return np.sqrt(np.clip(1 - z ** 2, 0, None) / shots)
