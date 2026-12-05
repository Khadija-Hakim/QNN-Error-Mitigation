"""Batched NumPy statevector simulation of a gate list from src/architectures.py.

Used for training and exact inference in the architecture sweep: the whole
batch of inputs is simulated at once, roughly 100x faster than building one
Qiskit circuit per sample per loss evaluation. Gate definitions and qubit
ordering follow Qiskit exactly (little-endian: basis index = sum_q b_q 2^q);
tests/test_architectures.py checks agreement with qiskit Statevector.
"""
from functools import lru_cache

import numpy as np

from src.architectures import encode_angles, resolve

_SQRT_HALF = 1 / np.sqrt(2)


@lru_cache(maxsize=None)
def _cx_permutation(n_qubits, control, target):
    idx = np.arange(2 ** n_qubits)
    return np.where((idx >> control) & 1, idx ^ (1 << target), idx)


def _apply_1q(state, name, value, qubit, n_qubits):
    """Apply ry / rz / p / h in place on a (N, 2**n) state. `value` is a scalar
    or a (N,) array (one angle per input). Matrices as in Qiskit:
        RY = [[c, -s], [s, c]], c = cos(v/2), s = sin(v/2)
        RZ = diag(exp(-iv/2), exp(iv/2)),  P = diag(1, exp(iv)),
        H  = [[1, 1], [1, -1]] / sqrt(2)
    """
    N = state.shape[0]
    view = state.reshape(N, 2 ** (n_qubits - 1 - qubit), 2, 2 ** qubit)
    a0, a1 = view[:, :, 0, :], view[:, :, 1, :]
    if name != "h":
        v = np.asarray(value, dtype=float)
        if v.ndim:  # one value per input -> broadcast over (A, B)
            v = v[:, None, None]
    if name == "ry":
        c, s = np.cos(v / 2), np.sin(v / 2)
        b0 = c * a0 - s * a1
        a1[...] = s * a0 + c * a1
        a0[...] = b0
    elif name == "rz":
        e = np.exp(-0.5j * v)
        a0 *= e
        a1 *= np.conj(e)
    elif name == "p":
        a1 *= np.exp(1j * v)
    elif name == "h":
        b0 = (a0 + a1) * _SQRT_HALF
        a1[...] = (a0 - a1) * _SQRT_HALF
        a0[...] = b0
    else:
        raise ValueError(name)
    return state


def simulate(ops, X, theta, n_qubits):
    """Final statevectors, shape (N, 2**n_qubits)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.shape[1] != n_qubits:
        raise ValueError(f"X has {X.shape[1]} features, architecture has {n_qubits} qubits.")
    theta = np.asarray(theta, dtype=float).ravel()
    angles = encode_angles(X)
    N = X.shape[0]
    state = np.zeros((N, 2 ** n_qubits), dtype=complex)
    state[:, 0] = 1.0
    for name, qubits, ref in ops:
        if name == "cx":
            state = state[:, _cx_permutation(n_qubits, *qubits)]
        else:
            value = None if ref is None else resolve(ref, angles, theta)
            _apply_1q(state, name, value, qubits[0], n_qubits)
    return state


def prob_qubit0_one(ops, X, theta, n_qubits):
    """P(qubit 0 = 1) for every row of X."""
    state = simulate(ops, X, theta, n_qubits)
    return np.sum(np.abs(state[:, 1::2]) ** 2, axis=1)
