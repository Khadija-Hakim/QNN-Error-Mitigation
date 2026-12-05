"""Step 4: TREX and ZNE on the frozen, simulator-trained QNN.

Runs on a noisy simulator, on a fake IBM backend (real calibration data,
simulated locally), or on real IBM hardware - with exactly the same circuits
and the same analysis, so results are directly comparable.

Run main.py (same --task) first.

Examples:
    # 1. Free, offline: illustrative noise with hardware-like readout
    python run_mitigation.py --backend aer-noisy:medium_asym
    # 2. Free, offline: noise model of a real IBM device
    python run_mitigation.py --backend fake:FakeTorino
    # 3. Real hardware. Always do a dry run first (prints circuits/shots, submits nothing)
    python run_mitigation.py --backend ibm:least_busy --dry-run
    python run_mitigation.py --backend ibm:least_busy
    # If the script was stopped while the job was queued, collect it later:
    python run_mitigation.py --resume results/<task>/mitigation/<run folder>
    # A model from the architecture sweep (run_architectures.py) instead of main.py:
    python run_mitigation.py --task versicolor_virginica --arch q4_zz_circular_d2 --backend fake:FakeTorino
    # A model from the raw-feature (no PCA, 8-qubit) sweep:
    python run_mitigation.py --task versicolor_virginica --features raw --arch q8_angle_circular_d2 --backend fake:FakeTorino

With --max-samples below the fold size, a class-balanced subset is used
(the saved test sets are ordered by class).

Outputs (results/<task>/mitigation/<backend>_fold<k>_<time>/):
    config.json, index.json, counts.json, circuit_stats.csv,
    per_sample.csv, summary.csv, z_values.csv
"""
import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd

from src.backends import (
    TWO_QUBIT_GATES, fetch_ibm_counts, get_backend, physical_qubits, submit,
    transpile_fixed_layout, align_calibration,
)
from src.data import FEATURE_SETS, add_task_argument, balanced_subset, results_dir, sweep_dir
from src.mitigation import build_experiment_circuits
from src.mitigation_analysis import analyze
from src.qnn import DEFAULT_ARCH, load_fold_model, qnn_predict_proba


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def fold_file_for(task, fold, arch=None, features="pca"):
    if arch:
        return f"results/{task}/{sweep_dir(features)}/fold_data/{arch}/fold_{fold}.npz"
    return f"results/{task}/fold_data/fold_{fold}.npz"


def finish(run_dir):
    """Analyse a run folder that has config, index and counts."""
    config = load_json(f"{run_dir}/config.json")
    index = load_json(f"{run_dir}/index.json")
    counts = load_json(f"{run_dir}/counts.json")
    model = load_fold_model(config["fold_file"])
    n = config["n_samples"]
    # Runs made before the balanced-subset fix used the first n samples.
    rows = np.asarray(config.get("sample_indices", list(range(n))), dtype=int)
    arch = config.get("arch", DEFAULT_ARCH)
    params, depth = model["params"], model["depth"]
    y = model["y_test"][rows]
    p_exact = qnn_predict_proba(model["X_test"][rows], params, depth, **arch)

    # trex_disabled: set by hand for a run whose calibration is known to be
    # invalid (e.g. measured on the wrong physical qubit); raw / ZNE still valid.
    per_sample, summary, z_table = analyze(
        index, counts, config["shots"], y, p_exact, config["factors"],
        use_trex=not config.get("trex_disabled"),
    )
    per_sample.insert(1, "test_index", model["test_index"][rows])
    per_sample.to_csv(f"{run_dir}/per_sample.csv", index=False)
    summary.to_csv(f"{run_dir}/summary.csv", index=False)
    z_table.to_csv(f"{run_dir}/z_values.csv", index=False)

    cal = summary.attrs["calibration_z"]
    print(f"\nBackend: {config['backend_name']}   samples: {n}   shots/circuit: {config['shots']}")
    by_q = summary.attrs["calibration_by_qubit"]
    shown = ", ".join(f"q{k}: {v:.4f}" if k is not None else f"{v:.4f}" for k, v in by_q.items())
    print(f"TREX calibration <Z> on |0>: {shown}  (1.0 = perfect readout)")
    if config.get("trex_disabled"):
        print(f"TREX disabled for this run: {config['trex_disabled']}")
    cols = ["method", "accuracy", "d_prob", "d_prob_ci_low", "d_prob_ci_high",
            "n_flipped", "shots_per_sample", "bias_reduction_vs_raw"]
    print(summary[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved to {run_dir}/")


def main():
    parser = add_task_argument(argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter))
    parser.add_argument("--backend", default="aer-noisy:medium_asym")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--arch", default=None,
                        help="Architecture name from run_architectures.py "
                             "(e.g. q4_zz_circular_d2). Default: the main.py model.")
    parser.add_argument("--features", default="pca", choices=FEATURE_SETS,
                        help="With --arch: which sweep the model comes from "
                             "(raw = run_architectures.py --features raw).")
    parser.add_argument("--max-samples", type=int, default=20,
                        help="Test samples to use (20 = the whole fold); "
                             "fewer -> class-balanced subset.")
    parser.add_argument("--shots", type=int, default=1000, help="Shots per circuit.")
    parser.add_argument("--factors", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--exclude-qubits", type=int, nargs="+", default=[],
                        help="Physical qubits the layout must avoid (e.g. one that misbehaved).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build and transpile only; print the cost; submit nothing.")
    parser.add_argument("--resume", default=None,
                        help="Run folder of an IBM job that was submitted earlier.")
    args = parser.parse_args()

    if args.resume:
        config = load_json(f"{args.resume}/config.json")
        if not os.path.exists(f"{args.resume}/counts.json"):
            counts, meta = fetch_ibm_counts(config["job_id"])
            save_json(f"{args.resume}/counts.json", counts)
            config.update(meta)
            config["finished"] = datetime.now().isoformat(timespec="seconds")
            save_json(f"{args.resume}/config.json", config)
        finish(args.resume)
        return

    fold_file = fold_file_for(args.task, args.fold, args.arch, args.features)
    if not os.path.exists(fold_file):
        script = (f"run_architectures.py --task {args.task} --features {args.features}" if args.arch
                  else f"main.py --task {args.task}")
        raise FileNotFoundError(f"{fold_file} not found. Run `python {script}` first.")
    model = load_fold_model(fold_file)
    rows = balanced_subset(model["y_test"], args.max_samples)
    X = model["X_test"][rows]
    params, depth, arch = model["params"], model["depth"], model["arch"]
    n_qubits = X.shape[1]

    circuits, index = build_experiment_circuits(X, params, depth, args.factors, **arch)
    info = get_backend(args.backend, seed=args.seed)
    t0 = time.perf_counter()
    isa, layout, pair_info = transpile_fixed_layout(info, circuits, n_qubits, seed=args.seed,
                                                    exclude_qubits=args.exclude_qubits)
    # Calibrate the qubit(s) the data is actually read out on (routing can move q0).
    isa, index = align_calibration(isa, index)
    transpile_seconds = time.perf_counter() - t0

    # Circuit statistics per noise factor (first sample) - evidence that
    # folding really multiplies the gate count.
    stats = []
    used_qubits = set()
    for circuit, item in zip(isa, index):
        q = physical_qubits(circuit, n_qubits)
        if q is not None:
            used_qubits.add(tuple(q))
        if item["kind"] == "sample" and item["sample"] == 0 and not item["flip"]:
            ops = dict(circuit.count_ops())
            two_q = sum(v for k, v in ops.items() if k in TWO_QUBIT_GATES)
            stats.append({"factor": item["factor"], "depth": circuit.depth(),
                          "size": circuit.size(), "two_qubit_gates": two_q, **ops})
    stats = pd.DataFrame(stats).fillna(0)
    total_shots = len(isa) * args.shots

    print(f"Backend: {info['name']}  ({info['kind']})   model: {args.arch or 'main.py'} {arch}")
    print(f"Test samples: {len(rows)} (class counts {np.bincount(model['y_test'][rows]).tolist()})")
    if layout is not None:
        print(f"Physical qubits (logical q0..q{n_qubits - 1}): {layout}  {pair_info}")
    if len(used_qubits) > 1:
        print(f"Note: final qubit positions differ between circuits (routing SWAPs): {used_qubits}")
    print(stats.to_string(index=False))
    print(f"Circuits: {len(isa)}   shots/circuit: {args.shots}   total shots: {total_shots:,}")

    if args.dry_run:
        print("Dry run: nothing submitted.")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slug = info["name"].replace(":", "_").replace("/", "_")
    tag = f"_{args.arch}" if args.arch else ""
    if args.arch and args.features == "raw":
        tag += "_raw"
    run_dir = results_dir(args.task, "mitigation", f"{slug}{tag}_fold{args.fold}_{stamp}")
    config = {
        "task": args.task, "fold": args.fold, "fold_file": fold_file,
        "arch_name": args.arch, "features": args.features, "arch": arch, "n_qubits": n_qubits, "depth": depth,
        "n_samples": len(X), "sample_indices": rows.tolist(),
        "shots": args.shots, "factors": args.factors,
        "backend_spec": args.backend, "backend_name": info["name"],
        "backend_kind": info["kind"], "noise_settings": info.get("noise"),
        "layout": layout, "qubit_pair_info": pair_info,
        "physical_qubits_used": [list(q) for q in used_qubits],
        "n_circuits": len(isa), "total_shots": total_shots,
        "transpile_seconds": transpile_seconds, "seed": args.seed,
        "started": datetime.now().isoformat(timespec="seconds"),
    }
    save_json(f"{run_dir}/index.json", index)
    stats.to_csv(f"{run_dir}/circuit_stats.csv", index=False)

    counts, meta = submit(info, isa, args.shots, seed=args.seed)
    config.update(meta)
    save_json(f"{run_dir}/config.json", config)

    if counts is None:  # real hardware: job id saved, now wait for it
        print(f"Submitted job {meta['job_id']}. Saved to {run_dir}/config.json")
        print(f"If you stop this script, collect later with:\n  python run_mitigation.py --resume {run_dir}")
        counts, meta = fetch_ibm_counts(meta["job_id"])
        config.update(meta)
    config["finished"] = datetime.now().isoformat(timespec="seconds")
    save_json(f"{run_dir}/config.json", config)
    save_json(f"{run_dir}/counts.json", counts)
    finish(run_dir)


if __name__ == "__main__":
    main()
