"""Qiskit circuit construction for TREX and ZNE experiments.

For every test sample and every noise factor lambda we build two measured
circuits: plain and X-twirled (see src/mitigation_math.py). Two extra
calibration circuits (prepare |0>, plain and twirled) are shared by all
samples. Barriers keep the transpiler from cancelling U^dagger U folds.
"""
from qiskit import QuantumCircuit

from src.qnn import build_qnn_circuit


def fold_global(unitary, factor):
    """U -> U (U^dagger U)^k with factor = 2k + 1 (odd integer >= 1)."""
    if int(factor) != factor or factor < 1 or factor % 2 == 0:
        raise ValueError("ZNE noise factors must be odd integers (1, 3, 5, ...).")
    folded = unitary.copy()
    inverse = unitary.inverse()
    for _ in range((int(factor) - 1) // 2):
        folded.barrier()
        folded.compose(inverse, inplace=True)
        folded.barrier()
        folded.compose(unitary, inplace=True)
    return folded


def add_measurement(unitary, flip=False):
    """Measure qubit 0 into classical bit 0, optionally X-twirled."""
    qc = QuantumCircuit(unitary.num_qubits, 1)
    qc.compose(unitary, qubits=range(unitary.num_qubits), inplace=True)
    qc.barrier()
    if flip:
        qc.x(0)
    qc.measure(0, 0)
    return qc


def build_experiment_circuits(X, params, depth, factors=(1, 3, 5), **arch):
    """Return (circuits, index). index[i] describes circuits[i].
    `arch` (feature_map, entanglement) is passed to build_qnn_circuit; the
    number of qubits is the number of features in X."""
    n_qubits = len(X[0])
    circuits, index = [], []
    for flip in (False, True):
        circuits.append(add_measurement(QuantumCircuit(n_qubits), flip=flip))
        index.append({"kind": "calibration", "sample": -1, "factor": 1, "flip": flip})
    for sample, x in enumerate(X):
        unitary = build_qnn_circuit(x, params, depth=depth, measure=False, **arch)
        for factor in factors:
            folded = fold_global(unitary, factor)
            for flip in (False, True):
                circuits.append(add_measurement(folded, flip=flip))
                index.append({"kind": "sample", "sample": sample,
                              "factor": int(factor), "flip": flip})
    return circuits, index
