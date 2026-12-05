"""Turn raw counts from a TREX/ZNE experiment into mitigated estimates and
summary metrics (pure NumPy / pandas, no Qiskit import).

Methods compared (all from the same set of circuits):
    raw        lambda = 1, plain measurement           (shots: S)
    trex       lambda = 1, plain + twirled, / calib    (shots: 2S)
    zne_linear lambda = 1,3,5 plain, linear fit to 0   (shots: 3S)
    zne_richardson  same data, quadratic through the 3 points
    trex_zne   lambda = 1,3,5, TREX at each, linear    (shots: 6S)
(+ 2S calibration shots shared by all samples, counted in total_shots)

Uncertainty: parametric bootstrap. Every circuit's count of '1' is redrawn
from Binomial(S, observed fraction) and everything is recomputed; the 2.5 /
97.5 percentiles of D_prob give a 95% interval. A mitigation method "helps"
only if its interval sits clearly below the raw one (falsification criterion
of the synopsis: improvement beyond finite-shot variation).
"""
import numpy as np
import pandas as pd

from src.metrics import classification_metrics, probability_deviation
from src.mitigation_math import (
    trex_correct, twirled_z, z_from_counts, z_to_prob, zne_extrapolate,
)

METHODS = ["raw", "trex", "zne_linear", "zne_richardson", "trex_zne"]


def _arrange(index, z_values, factors):
    """z[sample, factor, flip], the twirled calibration <Z> that applies to
    each (sample, factor), and the calibration per physical qubit.

    Index entries may carry 'phys_qubit' (see backends.align_calibration):
    each circuit is then corrected with the calibration of the qubit it was
    read out on. Older runs have no 'phys_qubit': one shared calibration."""
    n_samples = 1 + max(item["sample"] for item in index)
    z = np.full((n_samples, len(factors), 2), np.nan)
    keys = np.empty((n_samples, len(factors), 2), dtype=object)
    cal_raw = {}
    for item, value in zip(index, z_values):
        flip = int(bool(item["flip"]))
        key = item.get("phys_qubit")
        if item["kind"] == "calibration":
            cal_raw.setdefault(key, [np.nan, np.nan])[flip] = value
        else:
            i = factors.index(item["factor"])
            z[item["sample"], i, flip] = value
            keys[item["sample"], i, flip] = key
    if np.isnan(z).any() or not cal_raw or np.isnan(list(cal_raw.values())).any():
        raise ValueError("Missing circuits in the counts / index.")
    cal_by_qubit = {k: float(twirled_z(*v)) for k, v in cal_raw.items()}
    missing = set(keys.flat) - set(cal_by_qubit)
    if missing:
        raise ValueError(f"No calibration circuit for measured qubit(s) {sorted(missing)}.")
    cal = np.vectorize(cal_by_qubit.__getitem__, otypes=[float])(keys)
    # Plain and X-twirled circuits are normally read out on the same qubit;
    # if routing differed, use the mean of the two qubits' calibrations.
    return z, cal.mean(axis=2), cal_by_qubit


def estimates(z, cal, factors, use_trex=True):
    """Mitigated <Z0> per sample for every method. cal: twirled calibration
    <Z> per (sample, factor) or a scalar. If the calibration is unusable (or
    use_trex is False) the TREX methods are NaN instead of raising."""
    one = factors.index(1)
    nan = np.full(z.shape[0], np.nan)
    try:
        if not use_trex:
            raise ValueError("TREX disabled for this run.")
        trex_each = trex_correct(twirled_z(z[:, :, 0], z[:, :, 1]), cal)
        trex, trex_zne = trex_each[:, one], np.array(
            [zne_extrapolate(factors, r, "linear") for r in trex_each])
    except ValueError:
        trex, trex_zne = nan, nan
    return {
        "raw": z[:, one, 0],
        "trex": trex,
        "zne_linear": np.array([zne_extrapolate(factors, r, "linear") for r in z[:, :, 0]]),
        "zne_richardson": np.array([zne_extrapolate(factors, r, "richardson") for r in z[:, :, 0]]),
        "trex_zne": trex_zne,
        "_calibration": float(np.mean(cal)),
    }


def shots_per_sample(method, shots, n_factors):
    return {
        "raw": shots, "trex": 2 * shots, "zne_linear": n_factors * shots,
        "zne_richardson": n_factors * shots, "trex_zne": 2 * n_factors * shots,
    }[method]


def analyze(index, counts, shots, y_true, p_exact, factors,
            n_bootstrap=300, seed=7, use_trex=True):
    factors = [int(f) for f in factors]
    if 1 not in factors:
        raise ValueError("Noise factor 1 must be included.")
    y_true = np.asarray(y_true)
    p_exact = np.asarray(p_exact, dtype=float)

    z_values = [z_from_counts(c, flipped=bool(item["flip"]))
                for item, c in zip(index, counts)]
    z, cal, cal_by_qubit = _arrange(index, z_values, factors)
    est = estimates(z, cal, factors, use_trex=use_trex)
    methods = [m for m in METHODS if not np.isnan(est[m]).all()]

    # Bootstrap on the raw bit counts.
    rng = np.random.default_rng(seed)
    ones = np.array([c.get("1", 0) for c in counts], dtype=float)
    totals = np.array([c.get("0", 0) + c.get("1", 0) for c in counts], dtype=float)
    frac = ones / totals
    flips = np.array([bool(item["flip"]) for item in index])
    boot = {m: [] for m in METHODS}
    for _ in range(n_bootstrap):
        n1 = rng.binomial(totals.astype(int), frac)
        zb = (totals - 2 * n1) / totals
        zb = np.where(flips, -zb, zb)
        try:
            zz, cc, _ = _arrange(index, zb, factors)
            e = estimates(zz, cc, factors, use_trex=use_trex)
        except ValueError:
            continue
        for m in methods:
            boot[m].append(np.mean(np.abs(z_to_prob(e[m]) - p_exact)))

    per_sample = pd.DataFrame({
        "sample": np.arange(len(y_true)), "y_true": y_true, "p_ideal_exact": p_exact,
    })
    rows = [{
        "method": "ideal_exact", "shots_per_sample": 0,
        **classification_metrics(y_true, p_exact),
        **probability_deviation(p_exact, p_exact),
    }]
    raw_d = None
    for m in METHODS:
        if m not in methods:  # TREX with an unusable calibration
            rows.append({"method": m, "shots_per_sample": shots_per_sample(m, shots, len(factors)),
                         "note": "TREX not applied (calibration unusable or disabled)"})
            continue
        p = z_to_prob(est[m])
        per_sample[f"p_{m}"] = p
        dev = probability_deviation(p, p_exact)
        raw_d = dev["d_prob"] if m == "raw" else raw_d
        ci = np.percentile(boot[m], [2.5, 97.5]) if boot[m] else [np.nan, np.nan]
        rows.append({
            "method": m,
            "shots_per_sample": shots_per_sample(m, shots, len(factors)),
            **classification_metrics(y_true, p),
            **dev,
            "d_prob_ci_low": ci[0], "d_prob_ci_high": ci[1],
            "mean_abs_z_error": float(np.mean(np.abs(est[m] - (1 - 2 * p_exact)))),
            "bias_reduction_vs_raw": (1 - dev["d_prob"] / raw_d) if raw_d else np.nan,
        })
    summary = pd.DataFrame(rows)
    summary.attrs["calibration_z"] = est["_calibration"]
    summary.attrs["calibration_by_qubit"] = cal_by_qubit

    z_table = pd.DataFrame([
        {"sample": s, "factor": f, "z_plain": z[s, i, 0], "z_xflip": z[s, i, 1]}
        for s in range(z.shape[0]) for i, f in enumerate(factors)
    ])
    return per_sample, summary, z_table
