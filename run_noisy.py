"""Step 2: evaluate the SAME trained QNN (frozen parameters) under ideal and
noisy simulation, and measure how much the output probabilities move.

Run main.py with the same --task first.

Usage:
    python run_noisy.py
    python run_noisy.py --task versicolor_virginica --shots 1000

Outputs in results/<task>/:
    noisy_results.csv       metrics per fold and condition
    noise_comparison.csv    mean / std across folds (accuracy AND D_prob)
    noisy_probabilities.csv per-sample P(class 1) for every condition
    transpiled_ops.csv      gates actually executed (checks noise is applied)
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd

from src.data import add_task_argument, results_dir
from src.metrics import (
    METRIC_COLUMNS, classification_metrics, margin_stats,
    probability_deviation, summarize,
)
from src.noisy_simulation import (
    NOISE_LEVELS, make_simulator, predict_shot_probabilities,
)
from src.qnn import qnn_predict_proba

RANDOM_SEED = 2026
CONDITIONS = ["low", "medium", "high", "very_high", "medium_asym"]


def load_folds(task):
    files = sorted(
        glob.glob(f"results/{task}/fold_data/fold_*.npz"),
        key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]),
    )
    if not files:
        raise FileNotFoundError(
            f"No saved fold data for task '{task}'. Run `python main.py --task {task}` first."
        )
    return files


def main():
    parser = add_task_argument(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--shots", type=int, default=1000)
    args = parser.parse_args()
    out = results_dir(args.task)

    rows, prob_rows, op_rows = [], [], []

    for fold_file in load_folds(args.task):
        data = np.load(fold_file)
        fold = int(os.path.basename(fold_file).split("_")[1].split(".")[0])
        X_test, y_test, params = data["X_test"], data["y_test"], data["params"]
        depth = int(data["depth"])
        test_index = data["test_index"] if "test_index" in data.files else np.arange(len(y_test))
        print(f"\n========== Fold {fold} ==========")

        exact = qnn_predict_proba(X_test, params, depth)
        conditions = {"Ideal exact statevector": (None, exact, 0.0, None)}

        t0 = time.perf_counter()
        ideal_shots, ops = predict_shot_probabilities(
            X_test, params, depth, make_simulator(None, RANDOM_SEED + fold),
            shots=args.shots, seed=RANDOM_SEED + fold, return_info=True,
        )
        conditions["Ideal finite-shot"] = (None, ideal_shots, time.perf_counter() - t0, ops)

        for k, level in enumerate(CONDITIONS):
            settings = NOISE_LEVELS[level]
            seed = RANDOM_SEED + 100 * (k + 1) + fold
            t0 = time.perf_counter()
            probs, ops = predict_shot_probabilities(
                X_test, params, depth, make_simulator(settings, seed),
                shots=args.shots, seed=seed, return_info=True,
            )
            conditions[f"Noise: {level}"] = (settings, probs, time.perf_counter() - t0, ops)

        for name, (settings, probs, seconds, ops) in conditions.items():
            row = {
                "fold": fold, "condition": name,
                "shots_per_sample": np.nan if ops is None else args.shots,
                "total_shots": 0 if ops is None else args.shots * len(y_test),
                "seconds": seconds,
                **(settings or {}),
                **classification_metrics(y_test, probs),
                **probability_deviation(probs, exact),
                **margin_stats(probs),
            }
            rows.append(row)
            if ops is not None and fold == 1:
                op_rows.append({"condition": name, **ops})
            for i in range(len(y_test)):
                prob_rows.append({
                    "fold": fold, "sample_index": int(test_index[i]),
                    "y_true": int(y_test[i]), "condition": name,
                    "p": probs[i], "p_ideal_exact": exact[i],
                })
            print(f"{name:26s} acc={row['accuracy']:.3f}  D_prob={row['d_prob']:.4f}  "
                  f"flipped={row['n_flipped']}")

    results = pd.DataFrame(rows)
    results.to_csv(f"{out}/noisy_results.csv", index=False)
    summary = summarize(results, ["condition"], METRIC_COLUMNS)
    summary.to_csv(f"{out}/noise_comparison.csv", index=False)
    pd.DataFrame(prob_rows).to_csv(f"{out}/noisy_probabilities.csv", index=False)
    pd.DataFrame(op_rows).fillna(0).to_csv(f"{out}/transpiled_ops.csv", index=False)

    print("\n========== Mean across folds ==========")
    print(summary[["condition", "accuracy_mean", "d_prob_mean", "d_prob_std",
                   "max_dev_mean", "n_flipped_mean"]].to_string(index=False))
    print("\nGates executed per circuit (fold 1):")
    print(pd.DataFrame(op_rows).fillna(0).to_string(index=False))
    print("Check: 'sx' must appear above, otherwise one-qubit noise is not applied.")


if __name__ == "__main__":
    main()
