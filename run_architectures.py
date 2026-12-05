"""Step 6: architecture sweep (TA feedback, 29 Nov).

    1. more features    -> more qubits (2, 3, 4 PCA components; Iris has 4)
    2. different feature maps: angle (original), z, zz        (src/architectures.py)
    3. entanglement topology: linear, circular, full -> accuracy vs number of CX
       gates, and "more CX gates -> more noise"

For every architecture and fold the QNN is trained on the ideal simulator
(batched NumPy statevector, checked against Qiskit in the tests), frozen, and
evaluated under: exact statevector, ideal finite-shot, Aer noise (all-to-all
connectivity, so 2-qubit count = logical CX count), and a fake IBM backend
(real calibration noise AND real connectivity: SWAPs for routing are counted).

Usage:
    python run_architectures.py --task versicolor_virginica
    python run_architectures.py --task setosa_versicolor
    python run_architectures.py --qubits 4 --feature-maps zz --fake none   # subset, no fake backend

Raw-feature experiment (professor's feedback, 5 Dec): 7-8 qubits on the 4
original Iris features, no PCA. Each feature is standardised on the training
fold and qubit q encodes feature q mod 4 (8 qubits: every feature twice).
    python run_architectures.py --features raw --task versicolor_virginica
    (default qubits 4 and 8: the 4-qubit models isolate "raw vs PCA" at equal
    size, the 8-qubit models add qubits on the same inputs; --qubits 7 works too)
Outputs then go to results/<task>/architectures_raw/ with the same file names.

Outputs in results/<task>/architectures/:
    fold_metrics.csv        metrics per architecture, fold and condition
    summary.csv             mean / std across folds (+ gate counts)
    training_log.csv        loss, evaluations, convergence per architecture and fold
    probabilities.csv       per-sample P(class 1) for every condition
    feature_reach.csv       which input features (not qubits) can influence the measured qubit
    fold_data/<arch>/fold_k.npz   frozen models (usable by run_mitigation.py --arch)
"""
import argparse
import os
import time
import zlib

import numpy as np
import pandas as pd

from src.architectures import (
    ENTANGLEMENTS, FEATURE_MAPS, arch_name, architecture_grid, build_ops,
    feature_columns, logical_cx_count, n_params, tile_features,
)
from src.backends import (
    cached_noisy_simulator, get_backend, transpile_fixed_layout, two_qubit_count,
)
from src.data import (
    N_RAW_FEATURES, RANDOM_STATE, add_features_argument, add_task_argument, iter_folds,
    load_task, results_dir, sweep_dir,
)
from src.metrics import (
    METRIC_COLUMNS, classification_metrics, margin_stats, probability_deviation, summarize,
)
from src.noisy_simulation import (
    NOISE_LEVELS, compile_for_noise_basis, make_simulator,
)
from src.qnn import build_qnn_circuit, train_qnn_with_info
from src.statevector_np import prob_qubit0_one

REACH_TOL = 1e-9


def feature_sensitivity(ops, X, theta, n_qubits, h=1e-4):
    """Mean |dP/dx_j| over the rows of X (central differences), per input
    FEATURE j. X has one column per feature; with more qubits than features
    it is tiled (src.architectures.tile_features), so moving x_j moves every
    qubit that encodes it."""
    out = []
    for j in range(X.shape[1]):
        step = np.zeros(X.shape[1])
        step[j] = h
        diff = (prob_qubit0_one(ops, tile_features(X + step, n_qubits), theta, n_qubits)
                - prob_qubit0_one(ops, tile_features(X - step, n_qubits), theta, n_qubits)) / (2 * h)
        out.append(float(np.mean(np.abs(diff))))
    return out


def structural_reach(arch, n_features=None, n_trials=64, seed=0):
    """Can feature j influence P(q0=1) at all, for ANY parameters? Checked with
    random parameters and inputs. A feature outside the backward light cone
    of the measured qubit gives exactly zero sensitivity. n_features defaults
    to one feature per qubit; with fewer features, a feature reaches the
    readout if any qubit encoding it does."""
    n, d = arch["n_qubits"], arch["depth"]
    n_features = n_features or n
    ops = build_ops(n, d, arch["feature_map"], arch["entanglement"])
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_trials, n_features))
    sens = np.zeros(n_features)
    for _ in range(8):
        theta = rng.uniform(-np.pi, np.pi, size=n_params(n, d))
        sens = np.maximum(sens, feature_sensitivity(ops, X, theta, n))
    return sens


def run_counts(backend, circuits, shots, seed):
    result = backend.run(circuits, shots=shots, seed_simulator=seed).result()
    return np.asarray([result.get_counts(i).get("1", 0) / shots for i in range(len(circuits))])


def main():
    parser = add_task_argument(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    add_features_argument(parser)
    parser.add_argument("--qubits", type=int, nargs="+", default=None,
                        help="Default: 2 3 4 (pca), 4 8 (raw).")
    parser.add_argument("--feature-maps", nargs="+", default=list(FEATURE_MAPS), choices=FEATURE_MAPS)
    parser.add_argument("--entanglements", nargs="+", default=list(ENTANGLEMENTS), choices=ENTANGLEMENTS)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-iterations", type=int, default=None,
                        help="COBYLA budget. Default 1500 (pca), 3000 (raw: up to 32 "
                             "parameters on 8 qubits). main.py uses 100, which never converged.")
    parser.add_argument("--restarts", type=int, default=3,
                        help="Random COBYLA restarts per fold; best TRAINING loss is kept.")
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--noise", default="medium", choices=list(NOISE_LEVELS))
    parser.add_argument("--fake", default="FakeTorino",
                        help="Fake IBM backend class, or 'none' to skip.")
    parser.add_argument("--whiten", action="store_true",
                        help="Unit-variance PCA components (default: as main.py, not whitened).")
    args = parser.parse_args()
    raw = args.features == "raw"
    if args.qubits is None:
        args.qubits = [4, 8] if raw else [2, 3, 4]
    if args.max_iterations is None:
        args.max_iterations = 3000 if raw else 1500
    if not raw and max(args.qubits) > 4:
        raise SystemExit("Iris has 4 features, so at most 4 PCA qubits (one component per qubit). "
                         "For more qubits use --features raw.")
    if raw and min(args.qubits) < N_RAW_FEATURES:
        raise SystemExit(f"--features raw needs at least {N_RAW_FEATURES} qubits (one per feature).")
    if raw and args.whiten:
        raise SystemExit("--whiten applies to PCA only.")

    sweep = sweep_dir(args.features)
    out = results_dir(args.task, sweep)
    grid = architecture_grid(args.qubits, args.feature_maps, args.entanglements, args.depth)
    X_all, y_all, names = load_task(args.task)
    print(f"Task {args.task} ({names[0]} = 0, {names[1]} = 1): {len(grid)} architectures x 5 folds, "
          f"features: {'4 raw (standardised, no PCA)' if raw else 'PCA'}, "
          f"COBYLA budget {args.max_iterations} x {args.restarts} restarts")

    fake = None
    if args.fake.lower() != "none":
        fake = get_backend(f"fake:{args.fake}")
        print(f"Fake backend: {fake['name']}")

    if raw:  # same 4 standardised features for every qubit count
        raw_folds = list(iter_folds(X_all, y_all, features="raw"))
        folds = {n: raw_folds for n in sorted(set(a["n_qubits"] for a in grid))}
    else:
        folds = {n: list(iter_folds(X_all, y_all, n_components=n, whiten=args.whiten))
                 for n in sorted(set(a["n_qubits"] for a in grid))}

    metric_rows, train_rows, prob_rows, reach_rows = [], [], [], []
    for arch in grid:
        n, d, fm, ent = arch["n_qubits"], arch["depth"], arch["feature_map"], arch["entanglement"]
        name = arch_name(n, fm, ent, d)
        kw = {"feature_map": fm, "entanglement": ent}
        ops = build_ops(n, d, fm, ent)
        lcx = logical_cx_count(n, d, fm, ent)
        n_feat = N_RAW_FEATURES if raw else n
        reach = structural_reach(arch, n_feat)
        reach_rows.append({"arch": name, **arch, "logical_cx": lcx, "n_features": n_feat,
                           "qubit_features": " ".join(f"x{c}" for c in feature_columns(n, n_feat)),
                           "n_features_reaching_readout": int(np.sum(reach > REACH_TOL)),
                           **{f"reach_x{j}": float(reach[j]) for j in range(n_feat)}})
        base_seed = zlib.crc32(name.encode()) % 100_000
        t_arch = time.perf_counter()
        fold_dir = results_dir(args.task, sweep, "fold_data", name)
        fake_layouts = set()

        for fold, train_idx, test_idx, F_tr, F_te, y_tr, y_te in folds[n]:
            # F_*: one column per feature; X_*: one column per qubit (tiled).
            X_tr, X_te = tile_features(F_tr, n), tile_features(F_te, n)
            params, info = train_qnn_with_info(
                X_tr, y_tr, depth=d, seed=RANDOM_STATE + fold,
                max_iterations=args.max_iterations, engine="numpy",
                n_restarts=args.restarts, **kw)
            p_train = prob_qubit0_one(ops, X_tr, params, n)
            exact = prob_qubit0_one(ops, X_te, params, n)
            untrained = prob_qubit0_one(ops, X_te, np.zeros_like(params), n)
            sens = feature_sensitivity(ops, F_te, params, n)
            train_rows.append({
                "arch": name, **arch, "fold": fold, "n_params": params.size,
                "train_accuracy": float(np.mean((p_train >= 0.5) == y_tr)), **info,
                **{f"sens_x{j}": sens[j] for j in range(n_feat)},
            })
            np.savez_compressed(
                f"{fold_dir}/fold_{fold}.npz", X_test=X_te, X_test_features=F_te,
                features=np.asarray(args.features), y_test=y_te, test_index=test_idx,
                params=params, depth=np.asarray(d), n_qubits=np.asarray(n),
                feature_map=np.asarray(fm), entanglement=np.asarray(ent))

            circuits = [build_qnn_circuit(x, params, d, measure=True, **kw) for x in X_te]
            aer_isa = compile_for_noise_basis(circuits, seed=base_seed + fold)
            aer_2q = two_qubit_count(aer_isa[0])
            conditions = {
                "ideal_exact": (exact, None, 0.0),
                "untrained_exact": (untrained, None, 0.0),
            }
            t0 = time.perf_counter()
            conditions["ideal_shots"] = (
                run_counts(make_simulator(None, base_seed + fold), aer_isa, args.shots,
                           base_seed + fold), aer_2q, time.perf_counter() - t0)
            t0 = time.perf_counter()
            conditions[f"aer_{args.noise}"] = (
                run_counts(make_simulator(NOISE_LEVELS[args.noise], base_seed + 10 + fold),
                           aer_isa, args.shots, base_seed + 10 + fold),
                aer_2q, time.perf_counter() - t0)
            if fake is not None:
                t0 = time.perf_counter()
                # Same physical qubits and transpiler seed for every fold of
                # this architecture, so the routed circuit is the same.
                fake_isa, layout, _ = transpile_fixed_layout(fake, circuits, n, seed=base_seed)
                fake_2q = max(two_qubit_count(c) for c in fake_isa)
                fake_layouts.add(tuple(layout))
                conditions[fake["name"]] = (
                    run_counts(cached_noisy_simulator(fake), fake_isa, args.shots,
                               base_seed + 20 + fold),
                    fake_2q, time.perf_counter() - t0)

            for cond, (p, two_q, seconds) in conditions.items():
                metric_rows.append({
                    "arch": name, **arch, "fold": fold, "condition": cond,
                    "logical_cx": lcx, "executed_2q": two_q, "seconds": seconds,
                    **classification_metrics(y_te, p),
                    **probability_deviation(p, exact), **margin_stats(p),
                })
                for i in range(len(y_te)):
                    prob_rows.append({"arch": name, "fold": fold, "condition": cond,
                                      "sample_index": int(test_idx[i]), "y_true": int(y_te[i]),
                                      "p": float(p[i]), "p_ideal_exact": float(exact[i])})

        m = pd.DataFrame([r for r in metric_rows if r["arch"] == name])
        acc = m.groupby("condition", sort=False).accuracy.mean()
        dp = m.groupby("condition", sort=False).d_prob.mean()
        noisy = [c for c in acc.index if c not in ("ideal_exact", "untrained_exact", "ideal_shots")]
        conv = np.mean([not r["hit_max_iterations"] for r in train_rows if r["arch"] == name])
        reach_rows[-1]["fake_layout"] = str(sorted(fake_layouts)) if fake_layouts else ""
        print(f"{name:24s} CX={lcx:3d} reach={int(np.sum(reach > REACH_TOL))}/{n_feat} "
              f"acc ideal={acc['ideal_exact']:.3f} untrained={acc['untrained_exact']:.3f} "
              + " ".join(f"{c}: acc={acc[c]:.3f} D={dp[c]:.3f}" for c in noisy)
              + f"  converged={conv:.0%}  ({time.perf_counter() - t_arch:.0f}s)")

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(f"{out}/fold_metrics.csv", index=False)
    keys = ["arch", "n_qubits", "feature_map", "entanglement", "depth", "condition"]
    summary = summarize(metrics, keys, METRIC_COLUMNS + ["logical_cx", "executed_2q", "seconds"])
    summary.to_csv(f"{out}/summary.csv", index=False)
    pd.DataFrame(train_rows).to_csv(f"{out}/training_log.csv", index=False)
    pd.DataFrame(prob_rows).to_csv(f"{out}/probabilities.csv", index=False)
    pd.DataFrame(reach_rows).to_csv(f"{out}/feature_reach.csv", index=False)
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
