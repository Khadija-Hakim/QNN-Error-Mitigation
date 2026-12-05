"""One interface for the three places the circuits can run.

Backend specs (the --backend argument):
    aer-ideal               noiseless Aer simulator
    aer-noisy:<level>       Aer + a noise model from src.noisy_simulation.NOISE_LEVELS
                            (e.g. aer-noisy:medium_asym)
    fake:<FakeName>         IBM "fake" backend = real device calibration data,
                            simulated locally (e.g. fake:FakeTorino, fake:FakeBrisbane).
                            Free, no account needed. Needs qiskit-ibm-runtime.
    ibm:least_busy          real IBM QPU (least busy one your account can use)
    ibm:<backend_name>      a specific real IBM QPU (e.g. ibm:ibm_kingston)
"""
import time

from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from src.noisy_simulation import NOISE_BASIS, NOISE_LEVELS, make_simulator


def get_backend(spec, seed=1234):
    if spec == "aer-ideal":
        return {"kind": "aer", "name": spec, "backend": make_simulator(None, seed)}
    if spec.startswith("aer-noisy:"):
        level = spec.split(":", 1)[1]
        if level not in NOISE_LEVELS:
            raise ValueError(f"Unknown noise level '{level}'. Options: {list(NOISE_LEVELS)}")
        return {"kind": "aer", "name": spec, "noise": NOISE_LEVELS[level],
                "backend": make_simulator(NOISE_LEVELS[level], seed)}
    if spec.startswith("fake:"):
        from qiskit_ibm_runtime import fake_provider
        cls_name = spec.split(":", 1)[1]
        if not hasattr(fake_provider, cls_name):
            raise ValueError(f"qiskit_ibm_runtime.fake_provider has no '{cls_name}'. "
                             "Try FakeTorino, FakeBrisbane or FakeSherbrooke.")
        backend = getattr(fake_provider, cls_name)()
        return {"kind": "fake", "name": backend.name, "backend": backend}

    if spec.startswith("ibm:"):
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService()  # uses the account saved with save_account()
        which = spec.split(":", 1)[1]
        if which == "least_busy":
            backend = service.least_busy(operational=True, simulator=False, min_num_qubits=2)
        else:
            backend = service.backend(which)
        return {"kind": "ibm", "name": backend.name, "backend": backend, "service": service}
    raise ValueError(f"Unknown backend spec '{spec}'.")


def cached_noisy_simulator(info):
    """For fake backends: one AerSimulator with the device noise model, built
    once (backend.run() rebuilds it on every call, ~15 s each). Same noise
    model as backend.run()."""
    if info["kind"] != "fake":
        return info["backend"]
    if "simulator" not in info:
        from qiskit_aer import AerSimulator
        info["simulator"] = AerSimulator.from_backend(info["backend"])
    return info["simulator"]


def pick_qubit_pair(backend, exclude=()):
    """Connected physical pair with the lowest (2-qubit error + readout errors).
    The qubit with the lower readout error becomes logical qubit 0 (measured)."""
    target = getattr(backend, "target", None)
    if target is None or target.num_qubits is None or target.num_qubits <= 2 \
            or "measure" not in target.operation_names:
        return [0, 1], {}

    readout = {}
    for qargs, props in target["measure"].items():
        if qargs and props is not None and props.error is not None:
            readout[qargs[0]] = props.error

    best = None
    for name in target.operation_names:
        if name in ("swap", "measure", "reset", "delay", "barrier"):
            continue
        try:
            op = target.operation_from_name(name)
        except Exception:
            continue
        if getattr(op, "num_qubits", None) != 2:
            continue
        for qargs, props in target[name].items():
            if not qargs or len(qargs) != 2 or props is None or props.error is None:
                continue
            a, b = qargs
            if a in exclude or b in exclude:
                continue
            score = props.error + readout.get(a, 0.05) + readout.get(b, 0.05)
            if best is None or score < best[0]:
                best = (score, a, b, name, props.error)
    if best is None:
        return [0, 1], {}
    _, a, b, gate, error = best
    if readout.get(a, 1) > readout.get(b, 1):
        a, b = b, a
    return [a, b], {"two_qubit_gate": gate, "two_qubit_error": error,
                    "readout_error_q0": readout.get(a), "readout_error_q1": readout.get(b)}


def _error_maps(target):
    readout, edge = {}, {}
    if "measure" in target.operation_names:
        for qargs, props in target["measure"].items():
            if qargs and props is not None and props.error is not None:
                readout[qargs[0]] = props.error
    for name in target.operation_names:
        if name in ("swap", "measure", "reset", "delay", "barrier"):
            continue
        try:
            op = target.operation_from_name(name)
        except Exception:
            continue
        if getattr(op, "num_qubits", None) != 2:
            continue
        for qargs, props in target[name].items():
            if qargs and len(qargs) == 2 and props is not None and props.error is not None:
                key = tuple(sorted(qargs))
                edge[key] = min(edge.get(key, 1.0), props.error)
    return readout, edge


def pick_qubit_chain(backend, n_qubits, exclude=()):
    """Best simple path of n physical qubits: lowest (sum of 2-qubit errors on
    its edges + sum of readout errors). The end with the lower readout error
    becomes logical qubit 0 (the measured one).

    The SAME chain is used for every architecture with n qubits, so different
    entanglement topologies are compared on identical hardware; topologies
    that are not a chain (circular, full) pay for routing SWAPs on it.
    2 qubits: pick_qubit_pair (unchanged behaviour).

    exclude: physical qubits never to use (e.g. one seen misbehaving on the
    device although its reported calibration looks fine)."""
    exclude = set(exclude)
    if n_qubits == 2:
        return pick_qubit_pair(backend, exclude)
    target = getattr(backend, "target", None)
    if target is None or target.num_qubits is None or target.num_qubits <= n_qubits:
        return list(range(n_qubits)), {}
    readout, edge = _error_maps(target)
    neighbours = {}
    edge = {e: v for e, v in edge.items() if not exclude.intersection(e)}
    for a, b in edge:
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)

    best = None

    def extend(path, score):
        nonlocal best
        if best is not None and score >= best[0]:
            return
        if len(path) == n_qubits:
            best = (score, list(path))
            return
        for nxt in neighbours.get(path[-1], []):
            if nxt not in path:
                path.append(nxt)
                extend(path, score + edge[tuple(sorted((path[-2], nxt)))] + readout.get(nxt, 0.05))
                path.pop()

    for start in neighbours:
        extend([start], readout.get(start, 0.05))
    if best is None:
        return list(range(n_qubits)), {}
    score, path = best
    if readout.get(path[0], 1) > readout.get(path[-1], 1):
        path = path[::-1]
    return path, {"chain_score": score,
                  "readout_errors": [readout.get(q) for q in path],
                  "edge_errors": [edge[tuple(sorted(e))] for e in zip(path, path[1:])]}


def make_pass_manager(info, layout, seed=1234, optimization_level=1):
    if info["kind"] == "aer":
        return generate_preset_pass_manager(
            optimization_level=optimization_level, basis_gates=NOISE_BASIS,
            seed_transpiler=seed,
        )
    return generate_preset_pass_manager(
        optimization_level=optimization_level, backend=info["backend"],
        initial_layout=layout, seed_transpiler=seed,
    )


def physical_qubits(isa_circuit, n_qubits=2):
    """Physical qubits holding logical qubits 0..n-1 at the END of the circuit
    (after any routing SWAPs)."""
    try:
        return list(isa_circuit.layout.final_index_layout()[:n_qubits])
    except Exception:
        return None


def initial_physical_qubits(isa_circuit, n_qubits):
    try:
        return list(isa_circuit.layout.initial_index_layout()[:n_qubits])
    except Exception:
        return None


def measured_qubit(circuit):
    """Index of the (physical, for ISA circuits) qubit that is measured."""
    for instruction in circuit.data:
        if instruction.operation.name == "measure":
            return circuit.find_bit(instruction.qubits[0]).index
    return None


def align_calibration(isa_circuits, index):
    """Make the TREX calibration measure the qubit the data is read out on.

    The calibration circuit (prepare |0>, measure) has no gates, so it is never
    routed and is read out on the qubit chosen for logical q0. Circuits that
    need routing SWAPs (circular / full entanglement on a heavy-hex chip) can
    end with logical q0 on a DIFFERENT physical qubit. TREX then divides by
    the readout fidelity of the wrong qubit. (Found on ibm_marrakesh: the
    q4_zz_full samples were all read out on qubit 70, the calibration on 73.)

    Returns (circuits, index): one calibration pair (plain + X) per physical
    qubit that any sample circuit measures, then the sample circuits; every
    index entry gets 'phys_qubit' so the analysis can match them.
    """
    from qiskit import QuantumCircuit
    samples = [(c, dict(item)) for c, item in zip(isa_circuits, index)
               if item["kind"] != "calibration"]
    width = isa_circuits[0].num_qubits
    qubits = sorted({measured_qubit(c) for c, _ in samples})
    circuits, new_index = [], []
    for q in qubits:
        for flip in (False, True):
            qc = QuantumCircuit(width, 1)
            if flip:
                qc.x(q)
            qc.measure(q, 0)
            circuits.append(qc)
            new_index.append({"kind": "calibration", "sample": -1, "factor": 1,
                              "flip": flip, "phys_qubit": q})
    for c, item in samples:
        item["phys_qubit"] = measured_qubit(c)
        circuits.append(c)
        new_index.append(item)
    return circuits, new_index


TWO_QUBIT_GATES = ("cx", "cz", "ecr", "swap", "rzz")


def two_qubit_count(circuit):
    ops = circuit.count_ops()
    return int(sum(v for k, v in ops.items() if k in TWO_QUBIT_GATES))


def transpile_fixed_layout(info, circuits, n_qubits, seed=1234, optimization_level=1,
                           exclude_qubits=()):
    """Transpile all circuits onto the SAME physical qubits.

    The layout is chosen by pick_qubit_chain (2 qubits: the best connected
    pair, as before; more: the best chain of n qubits). Leaving the choice to
    the transpiler is NOT safe: at optimisation level 1 a circuit that fits
    the coupling map keeps the trivial layout [0, 1, ...] whatever the error
    rates (on FakeTorino that put the measured qubit on a qubit with 17%
    readout error). Circuits whose connectivity is not a chain get routing
    SWAPs on the chosen qubits. Returns (isa_circuits, layout, layout_info).
    """
    if info["kind"] == "aer":
        pm = make_pass_manager(info, None, seed=seed, optimization_level=optimization_level)
        return pm.run(circuits), None, {}
    layout, layout_info = pick_qubit_chain(info["backend"], n_qubits, exclude=exclude_qubits)
    if exclude_qubits:
        layout_info = {**layout_info, "excluded_qubits": sorted(exclude_qubits)}
    pm = make_pass_manager(info, layout, seed=seed, optimization_level=optimization_level)
    return pm.run(circuits), layout, layout_info


def submit(info, circuits, shots, seed=1234):
    """Run circuits. Returns (counts_list or None, meta).

    For real IBM hardware the job is submitted and its id returned
    immediately (counts None); fetch results later with fetch_ibm_counts()."""
    if info["kind"] in ("aer", "fake"):
        start = time.perf_counter()
        result = info["backend"].run(circuits, shots=shots, seed_simulator=seed).result()
        counts = [dict(result.get_counts(i)) for i in range(len(circuits))]
        return counts, {"wall_seconds": time.perf_counter() - start}

    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=info["backend"])
    job = sampler.run(circuits, shots=shots)
    return None, {"job_id": job.job_id(), "submitted_unix": time.time()}


def fetch_ibm_counts(job_id, creg_name="c"):
    """Wait for an IBM Sampler job and return (counts_list, meta)."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    service = QiskitRuntimeService()
    job = service.job(job_id)
    print(f"Waiting for job {job_id} (status: {job.status()}) ...")
    result = job.result()
    counts = [dict(getattr(pub.data, creg_name).get_counts()) for pub in result]
    meta = {"job_id": job_id}
    for attr in ("usage",):
        try:
            meta["quantum_seconds"] = float(getattr(job, attr)())
        except Exception:
            pass
    try:
        metrics = job.metrics()
        meta["usage_metrics"] = metrics.get("usage")
        meta["timestamps"] = metrics.get("timestamps")
    except Exception:
        pass
    return counts, meta
