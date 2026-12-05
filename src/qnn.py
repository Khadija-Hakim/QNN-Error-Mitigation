"""The QNN: circuit construction, exact inference and training.

The architecture is defined by src/architectures.py. With the defaults
(feature_map='angle', entanglement='linear', 2 features) the circuit is gate
for gate the original Week-2 model:
    RY(a_0) q0, RY(a_1) q1, then per layer: RY RZ on q0, RY RZ on q1, CX(0,1)
and P(class 1) = P(qubit 0 measured as 1).

The number of qubits equals the number of input features (len(features)).
params have shape (depth, 2 * n_qubits).
"""
import time

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from src.architectures import build_ops, encode_angles, resolve
from src.statevector_np import prob_qubit0_one

QNN_DEPTH = 2
MAX_ITERATIONS = 100
DEFAULT_ARCH = {"feature_map": "angle", "entanglement": "linear"}


def build_qnn_circuit(features, params, depth=QNN_DEPTH, measure=False,
                      feature_map="angle", entanglement="linear"):
    """Qiskit circuit for one input. If measure, qubit 0 -> classical bit 0."""
    features = np.asarray(features, dtype=float)
    n_qubits = len(features)
    theta = np.asarray(params, dtype=float).ravel()
    angles = encode_angles(features)
    qc = QuantumCircuit(n_qubits, 1) if measure else QuantumCircuit(n_qubits)
    for name, qubits, ref in build_ops(n_qubits, depth, feature_map, entanglement):
        if name == "cx":
            qc.cx(*qubits)
        elif name == "h":
            qc.h(qubits[0])
        else:
            getattr(qc, name)(float(resolve(ref, angles, theta)), qubits[0])
    if measure:
        # Class label 1 corresponds to qubit 0 being measured as 1.
        qc.measure(0, 0)
    return qc


def qnn_probability(features, params, depth=QNN_DEPTH, **arch):
    qc = build_qnn_circuit(features, params, depth=depth, measure=False, **arch)
    probabilities = Statevector.from_instruction(qc).probabilities()
    # Qiskit's little-endian ordering: odd indices have qubit 0 = 1.
    if len(probabilities) == 4:
        return float(probabilities[1] + probabilities[3])
    return float(np.sum(probabilities[1::2]))


def qnn_predict_proba(X, params, depth=QNN_DEPTH, engine="qiskit", **arch):
    """P(class 1) per row of X. engine='numpy' uses the batched simulator
    (same numbers to ~1e-12, much faster)."""
    if engine == "numpy":
        X = np.atleast_2d(np.asarray(X, dtype=float))
        arch = {**DEFAULT_ARCH, **arch}
        ops = build_ops(X.shape[1], depth, arch["feature_map"], arch["entanglement"])
        return prob_qubit0_one(ops, X, params, X.shape[1])
    return np.asarray([qnn_probability(x, params, depth, **arch) for x in X])


def _bce(probabilities, y):
    probabilities = np.clip(probabilities, 1e-7, 1 - 1e-7)
    return float(-np.mean(
        y * np.log(probabilities) + (1 - y) * np.log(1 - probabilities)
    ))


def qnn_loss(flat_params, X_train, y_train, depth, **arch):
    n_qubits = np.asarray(X_train).shape[1]
    params = flat_params.reshape(depth, 2 * n_qubits)
    return _bce(qnn_predict_proba(X_train, params, depth, **arch), y_train)


def train_qnn_with_info(X_train, y_train, depth=QNN_DEPTH, seed=42,
                        max_iterations=MAX_ITERATIONS, engine="qiskit",
                        feature_map="angle", entanglement="linear", n_restarts=1):
    """Train with COBYLA and also return a small training log.

    engine='qiskit' (default) is the original Statevector path, so main.py
    reproduces earlier results exactly. engine='numpy' is the fast batched
    simulator used by the architecture sweep.

    n_restarts > 1: COBYLA from several random initialisations (restart 0 is
    the original one), keeping the lowest TRAINING loss - no test data is
    used, so this is model selection without leakage. It reduces the chance
    that an architecture comparison is really a comparison of optimiser luck.
    """
    X_train = np.asarray(X_train, dtype=float)
    n_qubits = X_train.shape[1]
    arch = {"feature_map": feature_map, "entanglement": entanglement}
    def initial(restart):
        rng = np.random.default_rng(seed if restart == 0 else seed + 1000 * restart)
        return rng.normal(loc=0, scale=0.1, size=(depth, 2 * n_qubits))

    if engine == "numpy":
        ops = build_ops(n_qubits, depth, feature_map, entanglement)

        def loss(flat):
            return _bce(prob_qubit0_one(ops, X_train, flat, n_qubits), y_train)
    elif engine == "qiskit":
        def loss(flat):
            return qnn_loss(flat, X_train, y_train, depth, **arch)
    else:
        raise ValueError(f"Unknown engine '{engine}'.")

    start = time.perf_counter()
    runs = []
    for restart in range(n_restarts):
        init = initial(restart)
        res = minimize(
            loss,
            init.flatten(),
            method="COBYLA",
            options={"maxiter": max_iterations, "rhobeg": 0.2},
        )
        runs.append((float(res.fun), restart, init, res))
    seconds = time.perf_counter() - start
    best_loss, best_restart, initial_params, result = min(runs, key=lambda r: (r[0], r[1]))
    initial_loss = loss(initial_params.flatten())

    params = result.x.reshape(depth, 2 * n_qubits)
    info = {
        "initial_loss": float(initial_loss),
        "final_loss": float(result.fun),
        "n_function_evals": int(result.nfev),
        "hit_max_iterations": bool(result.nfev >= max_iterations),
        "optimizer_message": str(result.message),
        "train_seconds": float(seconds),
        "max_abs_param": float(np.max(np.abs(params))),
        "max_param_change": float(np.max(np.abs(params - initial_params))),
    }
    if n_restarts > 1:
        info["n_restarts"] = n_restarts
        info["best_restart"] = int(best_restart)
        info["restart_losses"] = " ".join(f"{r[0]:.5f}" for r in runs)
        info["restarts_hit_max"] = int(sum(r[3].nfev >= max_iterations for r in runs))
    return params, info


def train_qnn(X_train, y_train, depth=QNN_DEPTH, seed=42,
              max_iterations=MAX_ITERATIONS, **kwargs):
    params, _ = train_qnn_with_info(
        X_train, y_train, depth=depth, seed=seed,
        max_iterations=max_iterations, **kwargs,
    )
    return params


def load_fold_model(path):
    """Parameters and architecture saved in a fold_k.npz file. Files written
    before the architecture sweep have no architecture fields: they are the
    original angle / linear model."""
    data = np.load(path)
    arch = dict(DEFAULT_ARCH)
    for key in ("feature_map", "entanglement"):
        if key in data.files:
            arch[key] = str(data[key])
    return {
        "data": data,
        "X_test": data["X_test"], "y_test": data["y_test"],
        "test_index": data["test_index"] if "test_index" in data.files
        else np.arange(len(data["y_test"])),
        "params": data["params"], "depth": int(data["depth"]),
        "arch": arch,
    }
