"""Step 1: classical baselines + ideal (statevector) QNN training, 5-fold CV.

Usage:
    python main.py                               # Setosa vs Versicolor
    python main.py --task versicolor_virginica   # harder pair

Outputs in results/<task>/:
    fold_metrics.csv        metrics per fold and model
    model_summary.csv       mean / std across folds
    ideal_probabilities.csv per-sample P(class 1) for every model
    training_log.csv        QNN loss before/after, evaluations, time
    fold_assignments.csv    which sample is in which fold
    fold_data/fold_k.npz    test data + trained parameters (used by later scripts)
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.data import RANDOM_STATE, add_task_argument, iter_folds, load_task, results_dir
from src.metrics import METRIC_COLUMNS, classification_metrics, margin_stats, summarize
from src.qnn import QNN_DEPTH, qnn_predict_proba, train_qnn_with_info


def main():
    parser = add_task_argument(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--depth", type=int, default=QNN_DEPTH)
    args = parser.parse_args()

    out = results_dir(args.task)
    fold_dir = results_dir(args.task, "fold_data")

    X, y, names = load_task(args.task)
    print(f"Task: {args.task}  (label 0 = {names[0]}, label 1 = {names[1]})")
    print("Dataset shape:", X.shape, " class counts:", np.bincount(y))

    metric_rows, prob_rows, train_rows, assignment_rows = [], [], [], []

    for fold, train_idx, test_idx, X_train, X_test, y_train, y_test in iter_folds(X, y):
        print(f"\n========== Fold {fold} ==========")
        for index in train_idx:
            assignment_rows.append({"sample_index": int(index), "fold": fold, "set": "train"})
        for index in test_idx:
            assignment_rows.append({"sample_index": int(index), "fold": fold, "set": "test"})

        # Classical baseline 1: Logistic Regression.
        logistic = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        logistic.fit(X_train, y_train)
        p_logistic = logistic.predict_proba(X_test)[:, 1]

        # Classical baseline 2: RBF-SVM (labels from predict(), scores from
        # the decision function mapped through Platt scaling).
        svm = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
        svm.fit(X_train, y_train)
        p_svm = svm.predict_proba(X_test)[:, 1]

        # QNN, trained once per fold on the ideal statevector simulator.
        t0 = time.perf_counter()
        params, info = train_qnn_with_info(
            X_train, y_train, depth=args.depth, seed=RANDOM_STATE + fold
        )
        p_qnn = qnn_predict_proba(X_test, params, depth=args.depth)
        info["inference_seconds"] = time.perf_counter() - t0 - info["train_seconds"]
        train_rows.append({"fold": fold, "depth": args.depth, **info})

        # Untrained control: same circuit with every trainable angle = 0.
        # If this already scores like the trained QNN, the encoding (not the
        # training) is doing the classification.
        p_untrained = qnn_predict_proba(
            X_test, np.zeros_like(params), depth=args.depth
        )

        np.savez_compressed(
            f"{fold_dir}/fold_{fold}.npz",
            X_test=X_test, y_test=y_test, test_index=test_idx,
            params=params, depth=np.asarray(args.depth),
        )

        models = {
            "Logistic Regression": (p_logistic, logistic.predict(X_test)),
            "RBF-SVM": (p_svm, svm.predict(X_test)),
            "QNN untrained (theta=0)": (p_untrained, None),
            "QNN ideal (exact)": (p_qnn, None),
        }
        for model, (probs, preds) in models.items():
            row = {"fold": fold, "model": model,
                   **classification_metrics(y_test, probs, preds),
                   **margin_stats(probs)}
            metric_rows.append(row)
            print(f"{model:26s} acc={row['accuracy']:.3f} "
                  f"log_loss={row['log_loss']:.3f} min_margin={row['min_margin']:.3f}")

        for i, sample in enumerate(test_idx):
            prob_rows.append({
                "fold": fold, "sample_index": int(sample), "y_true": int(y_test[i]),
                "p_logistic": p_logistic[i], "p_svm": p_svm[i],
                "p_qnn_untrained": p_untrained[i], "p_qnn_ideal": p_qnn[i],
            })
        print(f"QNN training: loss {info['initial_loss']:.3f} -> {info['final_loss']:.3f}, "
              f"{info['n_function_evals']} evaluations, max |theta| {info['max_abs_param']:.3f}")

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(f"{out}/fold_metrics.csv", index=False)
    summary = summarize(metrics, ["model"], METRIC_COLUMNS)
    summary.to_csv(f"{out}/model_summary.csv", index=False)
    pd.DataFrame(prob_rows).to_csv(f"{out}/ideal_probabilities.csv", index=False)
    pd.DataFrame(train_rows).to_csv(f"{out}/training_log.csv", index=False)
    pd.DataFrame(assignment_rows).to_csv(f"{out}/fold_assignments.csv", index=False)

    print("\n========== Mean across folds ==========")
    cols = ["model", "accuracy_mean", "accuracy_std", "log_loss_mean", "min_margin_mean"]
    print(summary[cols].to_string(index=False))
    print(f"\nSaved results to {out}/")


if __name__ == "__main__":
    main()
