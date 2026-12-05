"""Optional cross-check on real IBM hardware: IBM's own built-in TREX and ZNE
(Qiskit Runtime EstimatorV2 resilience options) on the same frozen QNN.

run_mitigation.py implements TREX/ZNE in our own code so the same method runs
on simulators and hardware. This script asks IBM's service to do it instead,
so the two implementations can be compared. It only works on real hardware
(local/fake backends ignore resilience options) and uses QPU time, so run it
after run_mitigation.py and only if budget remains.

Usage:
    python run_runtime_estimator.py --backend ibm:least_busy --max-samples 10 --dry-run
    python run_runtime_estimator.py --backend ibm:least_busy --max-samples 10
    python run_runtime_estimator.py --arch q4_zz_circular_d2 --task versicolor_virginica --dry-run

--max-samples picks a class-balanced subset (the saved test sets are ordered
by class; before this fix the first 10 samples were all class 0, which made
precision/recall/F1 = 0 and AUC undefined in the 29 Nov runs).
"""
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd
from qiskit.quantum_info import SparsePauliOp

from src.backends import get_backend, transpile_fixed_layout
from src.data import add_task_argument, balanced_subset, results_dir
from src.metrics import classification_metrics, probability_deviation
from src.mitigation_math import z_to_prob
from src.qnn import build_qnn_circuit, load_fold_model, qnn_predict_proba

CONFIGS = {
    "none": {"resilience_level": 0},
    "trex": {"resilience_level": 0, "measure_mitigation": True},
    "zne": {"resilience_level": 0, "zne_mitigation": True},
    "trex_zne": {"resilience_level": 0, "measure_mitigation": True, "zne_mitigation": True},
}


def main():
    parser = add_task_argument(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--backend", default="ibm:least_busy")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--arch", default=None,
                        help="Architecture from run_architectures.py (default: main.py model).")
    parser.add_argument("--max-samples", type=int, default=10)
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--configs", nargs="+", default=["none", "trex", "zne"],
                        choices=list(CONFIGS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.backend.startswith("ibm:"):
        raise SystemExit("Built-in resilience options only apply on real IBM hardware (ibm:...).")

    from qiskit_ibm_runtime import EstimatorV2

    fold_file = (f"results/{args.task}/architectures/fold_data/{args.arch}/fold_{args.fold}.npz"
                 if args.arch else f"results/{args.task}/fold_data/fold_{args.fold}.npz")
    model = load_fold_model(fold_file)
    sel = balanced_subset(model["y_test"], args.max_samples)
    X, y = model["X_test"][sel], model["y_test"][sel]
    params, depth, arch = model["params"], model["depth"], model["arch"]
    n_qubits = X.shape[1]
    p_exact = qnn_predict_proba(X, params, depth, **arch)

    info = get_backend(args.backend)
    isa, layout, _ = transpile_fixed_layout(
        info, [build_qnn_circuit(x, params, depth, measure=False, **arch) for x in X], n_qubits)
    # Z on qubit 0 (Qiskit is little-endian: rightmost character = qubit 0).
    observable = SparsePauliOp("I" * (n_qubits - 1) + "Z")
    pubs = [(c, observable.apply_layout(c.layout)) for c in isa]
    print(f"Backend {info['name']}, qubits {layout}, {len(pubs)} circuits x {len(args.configs)} jobs, "
          f"class counts {np.bincount(y).tolist()}")
    if args.dry_run:
        print("Dry run: nothing submitted.")
        return

    run_dir = results_dir(args.task, "runtime_estimator",
                          f"{info['name']}_fold{args.fold}_{datetime.now():%Y%m%d_%H%M%S}")
    jobs = {}
    for name in args.configs:
        est = EstimatorV2(mode=info["backend"])
        est.options.default_shots = args.shots
        cfg = CONFIGS[name]
        est.options.resilience_level = cfg["resilience_level"]
        if cfg.get("measure_mitigation"):
            est.options.resilience.measure_mitigation = True
        if cfg.get("zne_mitigation"):
            est.options.resilience.zne_mitigation = True
            est.options.resilience.zne.noise_factors = [1, 3, 5]
            est.options.resilience.zne.extrapolator = "linear"
        jobs[name] = est.run(pubs)
        print(f"Submitted '{name}': job {jobs[name].job_id()}")
    with open(f"{run_dir}/jobs.json", "w") as f:
        json.dump({k: j.job_id() for k, j in jobs.items()}, f, indent=2)

    rows, per_sample = [], {"test_index": model["test_index"][sel],
                            "y_true": y, "p_ideal_exact": p_exact}
    for name, job in jobs.items():
        evs = np.array([float(np.asarray(r.data.evs)) for r in job.result()])
        p = z_to_prob(np.clip(evs, -1, 1))
        per_sample[f"p_{name}"] = p
        rows.append({"method": f"runtime_{name}", "job_id": job.job_id(),
                     **classification_metrics(y, p), **probability_deviation(p, p_exact)})
    pd.DataFrame(per_sample).to_csv(f"{run_dir}/per_sample.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{run_dir}/summary.csv", index=False)
    print(summary[["method", "accuracy", "d_prob", "n_flipped"]].to_string(index=False))
    print(f"Saved to {run_dir}/")


if __name__ == "__main__":
    main()
