"""Step 3: circuit-depth ablation. Retrains the QNN at depths 1-3 and compares
ideal (exact and finite-shot) with medium-noise inference.

Usage:
    python run_ablation.py
    python run_ablation.py --task versicolor_virginica

Outputs in results/<task>/: depth_ablation.csv, depth_ablation_summary.csv
"""
import argparse

import pandas as pd

from src.data import RANDOM_STATE, add_task_argument, iter_folds, load_task, results_dir
from src.metrics import (
    METRIC_COLUMNS, classification_metrics, margin_stats,
    probability_deviation, summarize,
)
from src.noisy_simulation import (
    NOISE_LEVELS, make_simulator, predict_shot_probabilities,
)
from src.qnn import qnn_predict_proba, train_qnn_with_info

DEPTHS = [1, 2, 3]


def main():
    parser = add_task_argument(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--shots", type=int, default=1000)
    parser.add_argument("--noise", default="medium", choices=list(NOISE_LEVELS))
    args = parser.parse_args()
    out = results_dir(args.task)

    X, y, _ = load_task(args.task)
    rows = []
    for fold, _, _, X_train, X_test, y_train, y_test in iter_folds(X, y):
        for depth in DEPTHS:
            print(f"Fold {fold}, depth {depth} ...")
            params, info = train_qnn_with_info(
                X_train, y_train, depth=depth, seed=RANDOM_STATE + fold + depth
            )
            exact = qnn_predict_proba(X_test, params, depth)
            ideal, ops_ideal = predict_shot_probabilities(
                X_test, params, depth, make_simulator(None, 3000 + fold + depth),
                shots=args.shots, seed=3000 + fold + depth, return_info=True,
            )
            noisy, ops_noisy = predict_shot_probabilities(
                X_test, params, depth,
                make_simulator(NOISE_LEVELS[args.noise], 4000 + fold + depth),
                shots=args.shots, seed=4000 + fold + depth, return_info=True,
            )
            for name, probs, ops in [
                ("Ideal exact", exact, None),
                ("Ideal finite-shot", ideal, ops_ideal),
                (f"Noise: {args.noise}", noisy, ops_noisy),
            ]:
                rows.append({
                    "fold": fold, "depth": depth, "condition": name,
                    "final_train_loss": info["final_loss"],
                    "transpiled_depth": None if ops is None else ops["depth"],
                    "cx_count": None if ops is None else ops.get("cx", 0),
                    **classification_metrics(y_test, probs),
                    **probability_deviation(probs, exact),
                    **margin_stats(probs),
                })

    results = pd.DataFrame(rows)
    results.to_csv(f"{out}/depth_ablation.csv", index=False)
    summary = summarize(
        results, ["depth", "condition"],
        METRIC_COLUMNS + ["final_train_loss", "transpiled_depth", "cx_count"],
    )
    summary.to_csv(f"{out}/depth_ablation_summary.csv", index=False)
    print(summary[["depth", "condition", "accuracy_mean", "d_prob_mean",
                   "transpiled_depth_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
