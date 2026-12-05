"""Tests for the generalised QNN architectures (needs Qiskit + Aer).

Run:  python -m pytest tests
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Statevector  # noqa: E402

from src.architectures import (  # noqa: E402
    ENTANGLEMENTS, architecture_grid, arch_name, build_ops, entangler_pairs,
    logical_cx_count, parse_arch_name,
)
from src.data import balanced_subset  # noqa: E402
from src.qnn import build_qnn_circuit, qnn_predict_proba  # noqa: E402

RNG = np.random.default_rng(0)


def legacy_circuit(features, params, depth=2, measure=False):
    """Verbatim copy of the Week-2 build_qnn_circuit (before generalisation)."""
    qc = QuantumCircuit(2, 1) if measure else QuantumCircuit(2)
    angles = np.pi * (np.tanh(features) + 1) / 2
    qc.ry(float(angles[0]), 0)
    qc.ry(float(angles[1]), 1)
    for layer in range(depth):
        qc.ry(float(params[layer, 0]), 0)
        qc.rz(float(params[layer, 1]), 0)
        qc.ry(float(params[layer, 2]), 1)
        qc.rz(float(params[layer, 3]), 1)
        qc.cx(0, 1)
    if measure:
        qc.measure(0, 0)
    return qc


@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("measure", [False, True])
def test_default_architecture_is_the_original_circuit(depth, measure):
    for _ in range(5):
        x = RNG.normal(size=2)
        params = RNG.normal(size=(depth, 4))
        assert build_qnn_circuit(x, params, depth, measure) == legacy_circuit(x, params, depth, measure)


@pytest.mark.parametrize("arch", architecture_grid(qubit_counts=(2, 3, 4, 5), depth=2)
                         + architecture_grid(qubit_counts=(3,), depth=1)
                         + architecture_grid(qubit_counts=(4,), depth=3))
def test_numpy_simulator_matches_qiskit(arch):
    n, depth = arch["n_qubits"], arch["depth"]
    kw = {"feature_map": arch["feature_map"], "entanglement": arch["entanglement"]}
    X = RNG.normal(scale=1.5, size=(6, n))
    params = RNG.normal(size=(depth, 2 * n))
    p_np = qnn_predict_proba(X, params, depth, engine="numpy", **kw)
    p_qk = qnn_predict_proba(X, params, depth, engine="qiskit", **kw)
    assert np.max(np.abs(p_np - p_qk)) < 1e-12
    # Full statevector too, not only the measured marginal.
    from src.statevector_np import simulate
    psi = simulate(build_ops(n, depth, **kw), X[:1], params, n)[0]
    ref = Statevector.from_instruction(build_qnn_circuit(X[0], params, depth, **kw)).data
    assert np.max(np.abs(psi - ref)) < 1e-12


@pytest.mark.parametrize("n", [2, 3, 4, 5])
@pytest.mark.parametrize("entanglement", ENTANGLEMENTS)
def test_entanglement_matches_qiskit_conventions(n, entanglement):
    from qiskit.circuit.library import real_amplitudes
    ref = real_amplitudes(n, entanglement=entanglement, reps=1).decompose()
    ref_pairs = [tuple(ref.find_bit(q).index for q in inst.qubits)
                 for inst in ref.data if inst.operation.name == "cx"]
    assert entangler_pairs(n, entanglement) == ref_pairs


def test_cx_counts_and_names():
    for arch in architecture_grid():
        n, d = arch["n_qubits"], arch["depth"]
        kw = {"feature_map": arch["feature_map"], "entanglement": arch["entanglement"]}
        qc = build_qnn_circuit(np.zeros(n), np.zeros((d, 2 * n)), d, **kw)
        assert qc.count_ops().get("cx", 0) == logical_cx_count(n, d, **kw)
        assert parse_arch_name(arch_name(n, kw["feature_map"], kw["entanglement"], d)) == arch
    # n=4, depth 2: ansatz 3/4/6 CX per layer; zz map adds 2 per pair.
    assert [logical_cx_count(4, 2, "angle", e) for e in ENTANGLEMENTS] == [6, 8, 12]
    assert [logical_cx_count(4, 2, "zz", e) for e in ENTANGLEMENTS] == [12, 16, 24]
    assert len(architecture_grid()) == 21  # n=2 keeps only 'linear'


def test_balanced_subset():
    y = np.array([0] * 10 + [1] * 10)
    idx = balanced_subset(y, 10)
    assert len(idx) == 10 and np.bincount(y[idx]).tolist() == [5, 5]
    assert np.array_equal(balanced_subset(y, 20), np.arange(20))
    assert np.array_equal(balanced_subset(y, None), np.arange(20))
    assert np.bincount(y[balanced_subset(y, 3)]).tolist() in ([2, 1], [1, 2])
    y2 = np.array([0] * 15 + [1] * 5)
    assert np.bincount(y2[balanced_subset(y2, 8)]).tolist() == [6, 2]
    assert np.bincount(y2[balanced_subset(y2, 2)]).tolist() == [1, 1]


def test_asymmetric_readout_semantics():
    """p_readout_01 = P(read 1 | true 0), p_readout_10 = P(read 0 | true 1)."""
    from src.noisy_simulation import compile_for_noise_basis, make_simulator
    sim = make_simulator({"p1": 0.0, "p2": 0.0, "p_readout_01": 0.02, "p_readout_10": 0.10}, seed=1)
    zero, one = QuantumCircuit(1, 1), QuantumCircuit(1, 1)
    one.x(0)
    zero.measure(0, 0)
    one.measure(0, 0)
    shots = 200_000
    res = sim.run(compile_for_noise_basis([zero, one]), shots=shots).result()
    assert abs(res.get_counts(0).get("1", 0) / shots - 0.02) < 0.003
    assert abs(res.get_counts(1).get("0", 0) / shots - 0.10) < 0.004


def test_get_backend_reaches_every_branch():
    # Guards against code inserted mid-function making later branches unreachable.
    import pytest
    from src.backends import get_backend
    with pytest.raises(ValueError, match="Unknown backend spec"):
        get_backend("nonsense:xyz")


def _readout_counts(p1, eps, shots, flip):
    """Counts for P(1)=p1 measured with symmetric readout error eps."""
    q = (1 - p1) if flip else p1
    n1 = round(shots * (q * (1 - eps) + (1 - q) * eps))
    return {"0": shots - n1, "1": n1}


def test_trex_uses_calibration_of_the_measured_qubit():
    # Samples read out on two different physical qubits with different
    # readout errors: per-qubit TREX must recover the ideal values exactly.
    from src.mitigation_analysis import analyze
    eps = {70: 0.02, 73: 0.15}
    p_exact = np.array([0.1, 0.8, 0.3, 0.65])
    qubit_of = [70, 73, 70, 73]
    y = (p_exact > 0.5).astype(int)
    shots, factors = 10 ** 7, [1, 3, 5]
    index, counts = [], []
    for q, e in eps.items():
        for flip in (False, True):
            index.append({"kind": "calibration", "sample": -1, "factor": 1, "flip": flip, "phys_qubit": q})
            counts.append(_readout_counts(0.0, e, shots, flip))
    for s, p in enumerate(p_exact):
        for f in factors:
            for flip in (False, True):
                index.append({"kind": "sample", "sample": s, "factor": f, "flip": flip,
                              "phys_qubit": qubit_of[s]})
                counts.append(_readout_counts(p, eps[qubit_of[s]], shots, flip))
    _, summary, _ = analyze(index, counts, shots, y, p_exact, factors, n_bootstrap=5)
    s = summary.set_index("method")
    assert s.d_prob["trex"] < 1e-3
    assert s.d_prob["raw"] > 0.03
    assert summary.attrs["calibration_by_qubit"].keys() == {70, 73}

    # Missing calibration for a measured qubit is an error, not a silent mix-up.
    bad = [i for i in index if not (i["kind"] == "calibration" and i["phys_qubit"] == 73)]
    bad_counts = [c for i, c in zip(index, counts)
                  if not (i["kind"] == "calibration" and i["phys_qubit"] == 73)]
    import pytest
    with pytest.raises(ValueError, match="No calibration"):
        analyze(bad, bad_counts, shots, y, p_exact, factors, n_bootstrap=5)

    # TREX disabled: raw / ZNE still reported, TREX rows empty.
    _, off, _ = analyze(index, counts, shots, y, p_exact, factors, n_bootstrap=5, use_trex=False)
    off = off.set_index("method")
    assert np.isnan(off.d_prob["trex"]) and np.isnan(off.d_prob["trex_zne"])
    assert off.d_prob["raw"] == s.d_prob["raw"]


def test_align_calibration_matches_routed_readout_qubits():
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    from src.backends import align_calibration, measured_qubit, transpile_fixed_layout
    from src.mitigation import build_experiment_circuits
    rng = np.random.default_rng(3)
    X = rng.normal(size=(3, 4))
    params = rng.normal(size=(2, 8))
    circuits, index = build_experiment_circuits(X, params, 2, (1, 3), feature_map="zz",
                                                entanglement="full")
    info = {"kind": "fake", "name": "fake_torino", "backend": FakeTorino()}
    isa, layout, _ = transpile_fixed_layout(info, circuits, 4, seed=11)
    isa2, index2 = align_calibration(isa, index)
    cal_qubits = {i["phys_qubit"] for i in index2 if i["kind"] == "calibration"}
    data_qubits = {i["phys_qubit"] for i in index2 if i["kind"] == "sample"}
    assert cal_qubits == data_qubits
    assert len(isa2) == len(isa) - 2 + 2 * len(cal_qubits)
    for c, i in zip(isa2, index2):
        assert measured_qubit(c) == i["phys_qubit"]
        assert set(c.count_ops()) <= set(FakeTorino().target.operation_names) | {"barrier"}


def test_layout_avoids_excluded_qubits():
    from qiskit_ibm_runtime.fake_provider import FakeTorino
    from src.backends import pick_qubit_chain
    b = FakeTorino()
    for n in (2, 4):
        best, _ = pick_qubit_chain(b, n)
        avoid, info = pick_qubit_chain(b, n, exclude=[best[0]])
        assert best[0] not in avoid and len(avoid) == n
        assert pick_qubit_chain(b, n)[0] == best  # default unchanged


# ---------- raw-feature experiment (4 Iris features, no PCA, 7-8 qubits) ----------
from src.architectures import feature_columns, tile_features  # noqa: E402
from src.data import iter_folds, load_task  # noqa: E402


def test_feature_tiling():
    assert feature_columns(8, 4) == [0, 1, 2, 3, 0, 1, 2, 3]
    assert feature_columns(7, 4) == [0, 1, 2, 3, 0, 1, 2]
    X = RNG.normal(size=(5, 4))
    assert np.array_equal(tile_features(X, 4), X)
    T = tile_features(X, 8)
    assert np.array_equal(T[:, :4], X) and np.array_equal(T[:, 4:], X)
    with pytest.raises(ValueError):
        tile_features(X, 3)


def test_raw_folds_are_standardised_features_on_the_same_folds():
    X, y, _ = load_task("versicolor_virginica")
    raw = list(iter_folds(X, y, features="raw"))
    pca = list(iter_folds(X, y, n_components=4))
    assert len(raw) == len(pca) == 5
    for r, p in zip(raw, pca):
        assert np.array_equal(r[1], p[1]) and np.array_equal(r[2], p[2])  # same split
        X_tr, X_te = r[3], r[4]
        assert X_tr.shape[1] == X_te.shape[1] == 4
        np.testing.assert_allclose(X_tr.mean(0), 0, atol=1e-12)  # fitted on train only
        np.testing.assert_allclose(X_tr.std(0), 1, atol=1e-12)
        # no rotation: each column is an affine function of one measurement
        for j in range(4):
            assert abs(np.corrcoef(X_tr[:, j], X[r[1], j])[0, 1] - 1) < 1e-12
    with pytest.raises(ValueError):
        next(iter_folds(X, y, features="bogus"))


@pytest.mark.parametrize("arch", architecture_grid(qubit_counts=(7, 8), depth=2))
def test_numpy_simulator_matches_qiskit_7_8_qubits(arch):
    n = arch["n_qubits"]
    kw = {"feature_map": arch["feature_map"], "entanglement": arch["entanglement"]}
    X = tile_features(RNG.normal(scale=1.5, size=(3, 4)), n)
    params = RNG.normal(size=(2, 2 * n))
    p_np = qnn_predict_proba(X, params, 2, engine="numpy", **kw)
    p_qk = qnn_predict_proba(X, params, 2, engine="qiskit", **kw)
    np.testing.assert_allclose(p_np, p_qk, atol=1e-10)


def test_raw_feature_reach_on_8_qubits():
    """Linear depth-2: only qubits 0 and 1 reach the readout, i.e. features
    x0, x1. Circular and full: every feature."""
    from run_architectures import REACH_TOL, structural_reach
    for ent, expected in [("linear", [True, True, False, False]),
                          ("circular", [True] * 4), ("full", [True] * 4)]:
        arch = {"n_qubits": 8, "feature_map": "angle", "entanglement": ent, "depth": 2}
        reach = structural_reach(arch, n_features=4, n_trials=16)
        assert list(reach > REACH_TOL) == expected, (ent, reach)
