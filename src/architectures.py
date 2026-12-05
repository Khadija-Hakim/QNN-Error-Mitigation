"""QNN architectures as a plain gate list (no Qiskit import).

One gate list per architecture is the single source of truth: src/qnn.py turns
it into a Qiskit circuit (noisy simulation, hardware) and
src/statevector_np.py simulates it in batched NumPy (fast training). A test
checks that both give the same probabilities for every architecture.

Architecture = (n_qubits, feature_map, entanglement, depth)
    n_qubits      one qubit per input feature (PCA components)
    feature_map   'angle'  RY(a_i) on qubit i                (original, no CX)
                  'z'      H, P(a_i)                          (no CX)
                  'zz'     H, P(a_i), then for every entangled pair (i, j):
                           CX(i,j) P(phi_ij) on j CX(i,j)     (2 CX per pair)
    entanglement  pairs used by the ansatz CX layer (and by the 'zz' map):
                  'linear'   (0,1), (1,2), ..., (n-2,n-1)
                  'circular' (n-1,0) then linear     (n > 2; = linear for n=2)
                  'full'     all (i,j), i < j, ordered by j: (0,1),(0,2),(1,2),(0,3)...
                             (= linear for n=2)
                  Same conventions as Qiskit's n_local / real_amplitudes.
    depth         ansatz layers; each = RY, RZ on every qubit, then the CX pairs

Feature scaling: a_i = pi (tanh(x_i) + 1) / 2, in (0, pi), as in the original
model. For the Z/ZZ maps Qiskit uses phases 2 x_i and 2 (pi - x_i)(pi - x_j);
here the phases are a_i and phi_ij = (pi - a_i)(pi - a_j) / pi, so every phase
stays in (0, pi) and the two ends of a feature's range cannot wrap around onto
each other.

The class-1 probability is P(qubit 0 measured as 1), as in the original model.

More qubits than features (raw-feature experiment, 7-8 qubits from the 4 Iris
measurements): qubit q encodes feature q mod n_features (feature_columns), so
on 8 qubits every feature is encoded twice: x0 x1 x2 x3 x0 x1 x2 x3. The
circuit itself is unchanged: the inputs are tiled first (tile_features) and
qubit q then reads column q, so "one input column per qubit" still holds
everywhere. Encoding a feature on two qubits makes the model a Fourier
series with frequencies up to 2 in that feature instead of 1 (Schuld, Sweke,
Meyer, PRA 103, 032430, 2021), i.e. a more expressive model, not a copy.
"""
import numpy as np

FEATURE_MAPS = ("angle", "z", "zz")
ENTANGLEMENTS = ("linear", "circular", "full")


def entangler_pairs(n_qubits, entanglement):
    """(control, target) pairs in application order."""
    if entanglement not in ENTANGLEMENTS:
        raise ValueError(f"Unknown entanglement '{entanglement}'. Options: {ENTANGLEMENTS}")
    if n_qubits < 2:
        return []
    linear = [(i, i + 1) for i in range(n_qubits - 1)]
    if entanglement == "linear" or n_qubits == 2:
        return linear
    if entanglement == "circular":
        return [(n_qubits - 1, 0)] + linear
    return [(i, j) for j in range(1, n_qubits) for i in range(j)]


def feature_columns(n_qubits, n_features):
    """Input feature read by each qubit: q -> q mod n_features."""
    return [q % n_features for q in range(n_qubits)]


def tile_features(X, n_qubits):
    """(N, n_features) -> (N, n_qubits), column q = feature q mod n_features.
    n_qubits == n_features returns X unchanged."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if n_qubits < X.shape[1]:
        raise ValueError(f"{X.shape[1]} features need at least {X.shape[1]} qubits.")
    return X[:, feature_columns(n_qubits, X.shape[1])]


def n_params(n_qubits, depth):
    return 2 * n_qubits * depth


def build_ops(n_qubits, depth, feature_map="angle", entanglement="linear"):
    """Gate list. Each op is (name, qubits, ref):
        name  'ry' | 'rz' | 'p' | 'h' | 'cx'
        ref   None, ('feat', i) -> a_i, ('pair', i, j) -> phi_ij,
              ('param', k) -> theta_flat[k], theta reshaped as (depth, 2 n)
    """
    if feature_map not in FEATURE_MAPS:
        raise ValueError(f"Unknown feature map '{feature_map}'. Options: {FEATURE_MAPS}")
    pairs = entangler_pairs(n_qubits, entanglement)
    ops = []
    if feature_map == "angle":
        for q in range(n_qubits):
            ops.append(("ry", (q,), ("feat", q)))
    else:
        for q in range(n_qubits):
            ops.append(("h", (q,), None))
        for q in range(n_qubits):
            ops.append(("p", (q,), ("feat", q)))
        if feature_map == "zz":
            for i, j in pairs:
                ops.append(("cx", (i, j), None))
                ops.append(("p", (j,), ("pair", i, j)))
                ops.append(("cx", (i, j), None))
    width = 2 * n_qubits
    for layer in range(depth):
        for q in range(n_qubits):
            ops.append(("ry", (q,), ("param", layer * width + 2 * q)))
            ops.append(("rz", (q,), ("param", layer * width + 2 * q + 1)))
        for i, j in pairs:
            ops.append(("cx", (i, j), None))
    return ops


def encode_angles(X):
    """a = pi (tanh(x) + 1) / 2, elementwise."""
    return np.pi * (np.tanh(np.asarray(X, dtype=float)) + 1) / 2


def resolve(ref, angles, theta):
    """Numeric value of an op's ref. `angles` is (n,) or (N, n)."""
    kind = ref[0]
    if kind == "param":
        return theta[ref[1]]
    if kind == "feat":
        return angles[..., ref[1]]
    if kind == "pair":
        i, j = ref[1], ref[2]
        return (np.pi - angles[..., i]) * (np.pi - angles[..., j]) / np.pi
    raise ValueError(f"Unknown ref {ref}")


def logical_cx_count(n_qubits, depth, feature_map="angle", entanglement="linear"):
    return sum(op[0] == "cx" for op in build_ops(n_qubits, depth, feature_map, entanglement))


def arch_name(n_qubits, feature_map, entanglement, depth):
    return f"q{n_qubits}_{feature_map}_{entanglement}_d{depth}"


def parse_arch_name(name):
    q, feature_map, entanglement, d = name.split("_")
    return {"n_qubits": int(q[1:]), "feature_map": feature_map,
            "entanglement": entanglement, "depth": int(d[1:])}


def architecture_grid(qubit_counts=(2, 3, 4), feature_maps=FEATURE_MAPS,
                      entanglements=ENTANGLEMENTS, depth=2):
    """All distinct architectures (for n=2 every entanglement equals 'linear',
    so only 'linear' is kept there)."""
    grid = []
    for n in qubit_counts:
        for fm in feature_maps:
            seen = set()
            for ent in entanglements:
                key = tuple(entangler_pairs(n, ent))
                if key in seen:
                    continue
                seen.add(key)
                grid.append({"n_qubits": n, "feature_map": fm,
                             "entanglement": ent, "depth": depth})
    return grid
