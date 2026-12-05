"""Step 7: TREX and ZNE for every architecture from run_architectures.py.

Same method and analysis as run_mitigation.py (fold 1, 20 test samples,
noise factors 1/3/5, plain + X-twirled circuits, 2 calibration circuits), run
for every architecture so that mitigation can be compared against the number
of two-qubit gates. Offline backends only (Aer noise or a fake IBM backend);
for real hardware use run_mitigation.py --arch <name> on the few
architectures worth the QPU time (always with --dry-run first).

Usage:
    python run_architecture_mitigation.py --task versicolor_virginica
    python run_architecture_mitigation.py --backends fake:FakeTorino --archs q4_zz_full_d2 q2_angle_linear_d2
    python run_architecture_mitigation.py --features raw --task versicolor_virginica   # raw-feature sweep

Outputs in results/<task>/architectures/ (architectures_raw/ with --features raw):
    mitigation_summary.csv     one row per architecture x backend x method
    mitigation_per_sample.csv  mitigated P(class 1) per sample
    mitigation_circuits.csv    executed depth / 2-qubit gates per noise factor
"""
import argparse
import glob
import os
import time
import zlib

import numpy as np
import pandas as pd

from src.architectures import logical_cx_count, parse_arch_name
from src.backends import (
    align_calibration, cached_noisy_simulator, get_backend, transpile_fixed_layout,
    two_qubit_count,
)
from src.data import add_features_argument, add_task_argument, balanced_subset, results_dir, sweep_dir
from src.mitigation import build_experiment_circuits
from src.mitigation_analysis import analyze
from src.qnn import load_fold_model, qnn_predict_proba


def main():
    parser = add_task_argument(argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    add_features_argument(parser)
    parser.add_argument("--backends", nargs="+",
                        default=["aer-noisy:medium_asym", "fake:FakeTorino"])
    parser.add_argument("--archs", nargs="+", default=None,
                        help="Architecture names (default: every one saved for the task).")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=20)
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--factors", type=int, nargs="+", default=[1, 3, 5])
    args = parser.parse_args()
    if any(b.startswith("ibm:") for b in args.backends):
        raise SystemExit("Real hardware: use run_mitigation.py --arch <name> --backend ibm:... "
                         "(one architecture at a time, --dry-run first).")

    base = f"results/{args.task}/{sweep_dir(args.features)}"
    archs = args.archs or sorted(os.path.basename(p) for p in glob.glob(f"{base}/fold_data/*"))
    if not archs:
        raise SystemExit(f"No saved architectures in {base}. Run run_architectures.py first.")
    out = results_dir(args.task, sweep_dir(args.features))

    summaries, per_samples, circuit_rows = [], [], []
    for spec in args.backends:
        info = get_backend(spec)
        simulator = cached_noisy_simulator(info)
        for name in archs:
            arch = parse_arch_name(name)
            model = load_fold_model(f"{base}/fold_data/{name}/fold_{args.fold}.npz")
            rows = balanced_subset(model["y_test"], args.max_samples)
            X, y = model["X_test"][rows], model["y_test"][rows]
            params, depth, kw = model["params"], model["depth"], model["arch"]
            n = X.shape[1]
            seed = zlib.crc32(name.encode()) % 100_000
            p_exact = qnn_predict_proba(X, params, depth, engine="numpy", **kw)

            t0 = time.perf_counter()
            circuits, index = build_experiment_circuits(X, params, depth, args.factors, **kw)
            isa, layout, _ = transpile_fixed_layout(info, circuits, n, seed=seed)
            isa, index = align_calibration(isa, index)
            result = simulator.run(isa, shots=args.shots, seed_simulator=seed + 7).result()
            counts = [dict(result.get_counts(i)) for i in range(len(isa))]
            seconds = time.perf_counter() - t0

            # Executed 2-qubit gates per noise factor (max over samples).
            two_q = {f: max(two_qubit_count(c) for c, it in zip(isa, index)
                            if it["kind"] == "sample" and it["factor"] == f)
                     for f in args.factors}
            depth_ex = {f: max(c.depth() for c, it in zip(isa, index)
                               if it["kind"] == "sample" and it["factor"] == f)
                        for f in args.factors}
            for f in args.factors:
                circuit_rows.append({"backend": info["name"], "arch": name, **arch,
                                     "factor": f, "executed_2q": two_q[f],
                                     "executed_depth": depth_ex[f],
                                     "ratio_to_factor1": two_q[f] / two_q[1] if two_q[1] else np.nan})

            per_sample, summary, _ = analyze(index, counts, args.shots, y, p_exact, args.factors)
            meta = {"backend": info["name"], "arch": name, **arch,
                    "logical_cx": logical_cx_count(n, depth, kw["feature_map"], kw["entanglement"]),
                    "executed_2q": two_q[1], "layout": str(layout),
                    "calibration_z": summary.attrs["calibration_z"],
                    "calibration_by_qubit": str(summary.attrs["calibration_by_qubit"]),
                    "readout_qubits": len(summary.attrs["calibration_by_qubit"]),
                    "seconds": seconds}
            for k, v in reversed(list(meta.items())):
                summary.insert(0, k, v)
            per_sample.insert(0, "arch", name)
            per_sample.insert(0, "backend", info["name"])
            per_sample.insert(2, "test_index", model["test_index"][rows])
            summaries.append(summary)
            per_samples.append(per_sample)
            s = summary.set_index("method")
            print(f"{info['name']:22s} {name:24s} 2q={two_q[1]:3d} (x{two_q[3] / max(two_q[1], 1):.1f}, "
                  f"x{two_q[5] / max(two_q[1], 1):.1f})  D_prob raw={s.d_prob['raw']:.4f} "
                  f"trex={s.d_prob['trex']:.4f} zne={s.d_prob['zne_linear']:.4f} "
                  f"trex_zne={s.d_prob['trex_zne']:.4f}  ({seconds:.0f}s)")

    pd.concat(summaries).to_csv(f"{out}/mitigation_summary.csv", index=False)
    pd.concat(per_samples).to_csv(f"{out}/mitigation_per_sample.csv", index=False)
    pd.DataFrame(circuit_rows).to_csv(f"{out}/mitigation_circuits.csv", index=False)
    print(f"\nSaved to {out}/mitigation_*.csv")


if __name__ == "__main__":
    main()
