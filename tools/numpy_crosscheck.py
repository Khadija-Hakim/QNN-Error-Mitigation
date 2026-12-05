"""Independent NumPy re-implementation of the whole pipeline (no Qiskit).

Purpose: (1) check that the Qiskit code does what we think, and (2) give
preview numbers when Qiskit is not available. It mirrors src/qnn.py exactly
for the ideal statevector, and APPROXIMATES the Aer noise model:
    * each merged single-qubit run of gates -> 2 sx gates, each followed by
      1-qubit depolarising noise p1 (diagonal runs, i.e. pure rz, -> no noise)
    * each cx -> 2-qubit depolarising noise p2
    * the TREX X gate -> one x gate with depolarising p1
    * readout: P(read 1 | 0) = p01, P(read 0 | 1) = p10
ZNE folding, TREX twirling, shot sampling and the analysis are the same as in
run_mitigation.py (the analysis code is literally shared).

Usage (from the repo root):  python tools/numpy_crosscheck.py
Writes results/numpy_preview/*.csv. These are PREVIEW numbers: regenerate
the final ones with the Qiskit scripts.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data import RANDOM_STATE, TASKS, iter_folds, load_task  # noqa: E402
from src.metrics import classification_metrics, probability_deviation  # noqa: E402
from src.mitigation_analysis import analyze  # noqa: E402

NOISE_LEVELS = {  # copy of src/noisy_simulation.py (avoids importing Qiskit)
    "low": {"p1": 0.001, "p2": 0.005, "p_readout": 0.01},
    "medium": {"p1": 0.01, "p2": 0.02, "p_readout": 0.03},
    "high": {"p1": 0.03, "p2": 0.08, "p_readout": 0.08},
    "very_high": {"p1": 0.05, "p2": 0.15, "p_readout": 0.15},
    "medium_asym": {"p1": 0.01, "p2": 0.02, "p_readout_01": 0.01, "p_readout_10": 0.05},
}
OUT = "results/numpy_preview"

I2 = np.eye(2)
X_GATE = np.array([[0, 1], [1, 0]], complex)
PAULIS = [X_GATE, np.array([[0, -1j], [1j, 0]]), np.diag([1, -1]).astype(complex)]


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], complex)


def rz(t):
    return np.array([[np.exp(-1j * t / 2), 0], [0, np.exp(1j * t / 2)]])


def on(q, U):  # basis index = 2*q1 + q0 (Qiskit little-endian)
    return np.kron(I2, U) if q == 0 else np.kron(U, I2)


CX = np.zeros((4, 4))
for b in range(4):
    q0, q1 = b & 1, (b >> 1) & 1
    CX[q0 | ((q1 ^ q0) << 1), b] = 1
P1_Q0 = np.diag([0, 1, 0, 1]).astype(float)


def circuit_ops(x, params):
    """Gate list with single-qubit runs between CNOTs merged (as the
    transpiler does at optimization level 1)."""
    a = np.pi * (np.tanh(x) + 1) / 2
    u0, u1 = ry(a[0]), ry(a[1])
    ops = []
    for layer in range(params.shape[0]):
        t = params[layer]
        u0 = rz(t[1]) @ ry(t[0]) @ u0
        u1 = rz(t[3]) @ ry(t[2]) @ u1
        ops += [("u", 0, u0), ("u", 1, u1), ("cx",)]
        u0, u1 = I2, I2
    return ops


def inverse_ops(ops):
    return [(o[0], o[1], o[2].conj().T) if o[0] == "u" else o for o in reversed(ops)]


def folded_ops(ops, factor):
    out = list(ops)
    for _ in range((factor - 1) // 2):
        out += inverse_ops(ops) + list(ops)
    return out


def p_ideal(x, params):
    psi = np.zeros(4, complex)
    psi[0] = 1
    for op in circuit_ops(x, params):
        psi = (CX if op[0] == "cx" else on(op[1], op[2])) @ psi
    return float(np.real(psi.conj() @ P1_Q0 @ psi))


def depolarize_1q(rho, q, p):
    out = (1 - p) * rho
    for P in PAULIS:
        U = on(q, P)
        out = out + p / 3 * U @ rho @ U.conj().T
    return out


def p_noisy(ops, noise, flip=False):
    """Probability that the classical bit reads 1 (before any flip-back)."""
    p1, p2 = noise["p1"], noise["p2"]
    e01 = noise.get("p_readout", noise.get("p_readout_01", 0.0))
    e10 = noise.get("p_readout", noise.get("p_readout_10", 0.0))
    rho = np.zeros((4, 4), complex)
    rho[0, 0] = 1
    for op in ops:
        if op[0] == "cx":
            rho = CX @ rho @ CX.T
            rho = (1 - p2) * rho + p2 * np.eye(4) / 4
        else:
            U = on(op[1], op[2])
            rho = U @ rho @ U.conj().T
            if abs(op[2][0, 1]) > 1e-12:  # not a pure rz -> 2 sx gates
                rho = depolarize_1q(depolarize_1q(rho, op[1], p1), op[1], p1)
    if flip:
        U = on(0, X_GATE)
        rho = depolarize_1q(U @ rho @ U.conj().T, 0, p1)
    p_true1 = float(np.real(np.trace(P1_Q0 @ rho)))
    return (1 - e10) * p_true1 + e01 * (1 - p_true1)


def loss(flat, X, y, depth):
    params = flat.reshape(depth, 4)
    p = np.clip([p_ideal(x, params) for x in X], 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def train(X, y, depth, seed):
    rng = np.random.default_rng(seed)
    init = rng.normal(0, 0.1, (depth, 4))
    res = minimize(loss, init.flatten(), args=(X, y, depth), method="COBYLA",
                   options={"maxiter": 100, "rhobeg": 0.2})
    return res.x.reshape(depth, 4)


def sample_counts(p_one, shots, rng):
    n1 = int(rng.binomial(shots, min(max(p_one, 0.0), 1.0)))
    return {"0": shots - n1, "1": n1}


def main(shots=1000, depth=2, factors=(1, 3, 5)):
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(2026)
    noise_rows, base_rows, mitig_rows = [], [], []
    for task in TASKS:
        X, y, _ = load_task(task)
        for fold, _, _, Xtr, Xte, ytr, yte in iter_folds(X, y):
            params = train(Xtr, ytr, depth, RANDOM_STATE + fold)
            exact = np.array([p_ideal(x, params) for x in Xte])
            untrained = np.array([p_ideal(x, np.zeros_like(params)) for x in Xte])
            for name, p in [("QNN ideal (exact)", exact), ("QNN untrained (theta=0)", untrained)]:
                base_rows.append({"task": task, "fold": fold, "model": name,
                                  **classification_metrics(yte, p),
                                  "min_margin": float(np.min(np.abs(p - 0.5)))})
            if task == "setosa_versicolor" and fold == 1:
                saved = "results/fold_data/fold_1.npz"  # Week-2 Qiskit output, if present
                if os.path.exists(saved):
                    diff = np.max(np.abs(np.load(saved)["params"] - params))
                    print(f"Check vs Week-2 Qiskit parameters (fold 1): max |diff| = {diff:.2e}")
            for level, noise in NOISE_LEVELS.items():
                ops = [circuit_ops(x, params) for x in Xte]
                p = np.array([sample_counts(p_noisy(o, noise), shots, rng)["1"] / shots for o in ops])
                noise_rows.append({"task": task, "fold": fold, "condition": level,
                                   **classification_metrics(yte, p),
                                   **probability_deviation(p, exact)})
            if fold == 1:
                for level in ("medium_asym", "medium", "high"):
                    index, counts = [], []
                    for flip in (False, True):  # calibration: prepare |0>
                        index.append({"kind": "calibration", "sample": -1, "factor": 1, "flip": flip})
                        counts.append(sample_counts(p_noisy([], NOISE_LEVELS[level], flip), shots, rng))
                    for s, x in enumerate(Xte):
                        ops = circuit_ops(x, params)
                        for f in factors:
                            for flip in (False, True):
                                index.append({"kind": "sample", "sample": s, "factor": f, "flip": flip})
                                counts.append(sample_counts(
                                    p_noisy(folded_ops(ops, f), NOISE_LEVELS[level], flip), shots, rng))
                    _, summary, _ = analyze(index, counts, shots, yte, exact, list(factors))
                    summary.insert(0, "noise", level)
                    summary.insert(0, "task", task)
                    mitig_rows.append(summary)
        print(f"{task}: done")

    base = pd.DataFrame(base_rows)
    noise = pd.DataFrame(noise_rows)
    mitig = pd.concat(mitig_rows)
    base.to_csv(f"{OUT}/baseline_folds.csv", index=False)
    noise.to_csv(f"{OUT}/noise_folds.csv", index=False)
    mitig.to_csv(f"{OUT}/mitigation_fold1.csv", index=False)

    b = base.groupby(["task", "model"], sort=False)[["accuracy", "log_loss", "min_margin"]].mean()
    n = noise.groupby(["task", "condition"], sort=False).agg(
        accuracy=("accuracy", "mean"), d_prob=("d_prob", "mean"),
        d_prob_std=("d_prob", "std"), flipped=("n_flipped", "sum"))
    b.to_csv(f"{OUT}/baseline_summary.csv")
    n.to_csv(f"{OUT}/noise_summary.csv")
    pd.set_option("display.width", 200)
    print("\n", b.round(3), "\n\n", n.round(4))
    cols = ["task", "noise", "method", "accuracy", "d_prob", "d_prob_ci_low",
            "d_prob_ci_high", "n_flipped", "shots_per_sample", "bias_reduction_vs_raw"]
    print("\n", mitig[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
