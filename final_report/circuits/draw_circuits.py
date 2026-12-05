"""Exact circuit diagrams of the three architectures run on IBM hardware,
drawn from the project's single source of truth (src/architectures.build_ops)
with symbolic angles: phi_i = encoded feature, phi_ij = zz pair phase,
theta_k = trained parameter.

Run from the repository root:
    python final_report/circuits/draw_circuits.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
from qiskit import QuantumCircuit  # noqa: E402
from qiskit.circuit import Parameter  # noqa: E402

sys.path.insert(0, os.getcwd())
from src.architectures import build_ops, logical_cx_count  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
MODELS = [  # (file, n, feature map, entanglement, input encoded by each qubit; for captions)
    ("circuit_q2_angle_linear", 2, "angle", "linear", ["PC1", "PC2"]),
    ("circuit_q4_zz_full", 4, "zz", "full", ["PC1", "PC2", "PC3", "PC4"]),
    ("circuit_q8_raw_z_circular", 8, "z", "circular",
     ["sepal len.", "sepal wid.", "petal len.", "petal wid."] * 2),
]
STYLE = {"displaycolor": {"ry": ("#cfe3fa", "#191919"), "rz": ("#c9f1e7", "#191919"),
                          "p": ("#cfe3fa", "#191919"), "h": ("#cfe3fa", "#191919")},
         "fontsize": 11, "subfontsize": 9}


def symbolic_circuit(n, fm, ent, depth=2):
    cache = {}

    def par(name):
        if name not in cache:
            cache[name] = Parameter(name)
        return cache[name]

    qc = QuantumCircuit(n, 1)
    ops = build_ops(n, depth, fm, ent)
    first_param = next(k for k, op in enumerate(ops) if op[2] and op[2][0] == "param")
    for k, (name, qubits, ref) in enumerate(ops):
        if k == first_param:
            qc.barrier(label="trainable layers")
        if name == "cx":
            qc.cx(*qubits)
        elif name == "h":
            qc.h(qubits[0])
        else:
            kind = ref[0]
            if kind == "feat":
                angle = par(f"$\\phi_{{{ref[1]}}}$")
            elif kind == "pair":
                angle = par(f"$\\varphi_{{{ref[1]}{ref[2]}}}$")
            else:
                angle = par(f"$\\theta_{{{ref[1]}}}$")
            getattr(qc, name)(angle, qubits[0])
    qc.barrier()  # drawing only: keeps the measurement after every gate
    qc.measure(0, 0)
    return qc


for fname, n, fm, ent, inputs in MODELS:
    qc = symbolic_circuit(n, fm, ent)
    fig = qc.draw("mpl", style=STYLE, fold=-1 if n == 2 else 40, idle_wires=False,
                  wire_order=None, initial_state=False, cregbundle=True)
    fig.savefig(f"{OUT}/{fname}.png", dpi=220, bbox_inches="tight")
    ops = dict(qc.count_ops())
    print(f"{fname}: {n} qubits, logical CX = {logical_cx_count(n, 2, fm, ent)} "
          f"(drawn: {ops.get('cx', 0)}), params = {sum(1 for p in qc.parameters if 'theta' in p.name)}, "
          f"ops = {ops}")
