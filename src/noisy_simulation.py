"""Aer noise models and finite-shot inference for the frozen QNN.

The noise models here are illustrative experimental settings, NOT measured
IBM calibration data (use a fake backend for that, see src/backends.py).

Circuits are transpiled to NOISE_BASIS before simulation. Noise is attached
to sx/x (one-qubit) and cx (two-qubit) gates, so the transpilation step is what
guarantees that every ry/rz of the QNN is actually exposed to noise
(ry -> rz + sx; rz is virtual and noiseless, as on IBM hardware).
"""
import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from src.qnn import build_qnn_circuit

NOISE_BASIS = ["rz", "sx", "x", "cx"]
OPTIMIZATION_LEVEL = 1

# p1: depolarising after sx/x; p2: depolarising after cx;
# p_readout: symmetric readout flip; p_readout_01 = P(read 1 | true 0),
# p_readout_10 = P(read 0 | true 1) (asymmetric, 1->0 dominates as on hardware).
NOISE_LEVELS = {
    "low": {"p1": 0.001, "p2": 0.005, "p_readout": 0.01},
    "medium": {"p1": 0.01, "p2": 0.02, "p_readout": 0.03},
    "high": {"p1": 0.03, "p2": 0.08, "p_readout": 0.08},
    "very_high": {"p1": 0.05, "p2": 0.15, "p_readout": 0.15},
    "medium_asym": {"p1": 0.01, "p2": 0.02, "p_readout_01": 0.01, "p_readout_10": 0.05},
}


def make_noise_model(p1=0.001, p2=0.005, p_readout=None,
                     p_readout_01=None, p_readout_10=None):
    """Depolarising gate noise plus (a)symmetric readout error.

    Give either p_readout (symmetric) or p_readout_01 / p_readout_10.
    """
    if p_readout is not None and (p_readout_01 is not None or p_readout_10 is not None):
        raise ValueError("Give p_readout OR p_readout_01/p_readout_10, not both.")
    if p_readout is not None:
        p_readout_01 = p_readout_10 = p_readout
    p_readout_01 = 0.0 if p_readout_01 is None else p_readout_01
    p_readout_10 = 0.0 if p_readout_10 is None else p_readout_10

    for name, value in {"p1": p1, "p2": p2, "p_readout_01": p_readout_01,
                        "p_readout_10": p_readout_10}.items():
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")

    noise_model = NoiseModel(basis_gates=NOISE_BASIS)
    if p1 > 0:
        noise_model.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["sx", "x"])
    if p2 > 0:
        noise_model.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    if p_readout_01 > 0 or p_readout_10 > 0:
        # Rows: true bit; columns: reported bit.
        noise_model.add_all_qubit_readout_error(ReadoutError([
            [1 - p_readout_01, p_readout_01],
            [p_readout_10, 1 - p_readout_10],
        ]))
    return noise_model


def make_simulator(noise_settings=None, seed=1234):
    if noise_settings is None:
        return AerSimulator(seed_simulator=seed)
    return AerSimulator(
        noise_model=make_noise_model(**noise_settings), seed_simulator=seed
    )


def compile_for_noise_basis(circuits, seed=1234):
    """Transpile to NOISE_BASIS so that noise is applied to every gate."""
    return transpile(
        circuits, basis_gates=NOISE_BASIS,
        optimization_level=OPTIMIZATION_LEVEL, seed_transpiler=seed,
    )


def gate_counts(compiled_circuit):
    ops = dict(compiled_circuit.count_ops())
    ops["depth"] = compiled_circuit.depth()
    return ops


def predict_shot_probabilities(X, params, depth, simulator, shots=1000,
                               seed=1234, return_info=False, **arch):
    """Estimated P(class 1) per input from `shots` measurements of qubit 0.
    `arch` (feature_map, entanglement) is passed to build_qnn_circuit."""
    circuits = [
        build_qnn_circuit(x, params, depth=depth, measure=True, **arch) for x in X
    ]
    compiled = compile_for_noise_basis(circuits, seed=seed)

    result = simulator.run(compiled, shots=shots, seed_simulator=seed).result()
    probabilities = np.asarray(
        [result.get_counts(i).get("1", 0) / shots for i in range(len(compiled))],
        dtype=float,
    )
    if return_info:
        return probabilities, gate_counts(compiled[0])
    return probabilities
