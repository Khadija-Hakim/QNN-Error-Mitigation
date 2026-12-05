"""Statistics for the architecture sweep (run after run_architectures.py and,
optionally, run_architecture_mitigation.py).

    * paired accuracy comparison of every architecture against the original
      model (q2_angle_linear_d2) on the same 100 test samples: exact McNemar
      test, with Holm correction for the number of architectures compared
    * signal attenuation per condition (1 - slope of <Z>_noisy on <Z>_ideal,
      src/metrics.signal_attenuation), mean / std over folds
    * Spearman rank correlations: accuracy vs CX count, noise vs 2-qubit count
    * mitigation: bias reduction of each method per architecture

Selecting the best of many architectures on the same CV folds is optimistic;
an unbiased estimate of the selected model's accuracy needs nested CV or a
fresh test set. Treat the ranking as exploratory.

Raw-feature sweep (--features raw, results/<task>/architectures_raw/): every
model is compared against the same original model (from the PCA sweep), and
each architecture that also exists in the PCA sweep (the 4-qubit ones) against
its PCA twin: same circuit, same folds, only the input differs (4 PCA
components vs the 4 standardised measurements). Columns *_vs_pca.

Usage:  python analyze_architectures.py [--task versicolor_virginica] [--features raw]
Output: results/<task>/<sweep>/analysis.csv, correlations.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from src.data import FEATURE_SETS, TASKS, sweep_dir
from src.metrics import signal_attenuation

REFERENCE = "q2_angle_linear_d2"


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def _ideal_correct(probs):
    ideal = probs[probs.condition == "ideal_exact"].copy()
    ideal["correct"] = ((ideal.p >= 0.5) == ideal.y_true).astype(int)
    return ideal.pivot_table(index="sample_index", columns="arch", values="correct").astype(bool)


def _paired(a, b):
    """Samples a gets right and b wrong, the reverse, and the exact McNemar p."""
    gained, lost = int((a & ~b).sum()), int((~a & b).sum())
    return gained, lost, (binomtest(gained, gained + lost).pvalue if gained + lost else 1.0)


def analyze(task, features="pca"):
    base = f"results/{task}/{sweep_dir(features)}"
    if not os.path.exists(f"{base}/summary.csv"):
        return None
    summary = pd.read_csv(f"{base}/summary.csv")
    probs = pd.read_csv(f"{base}/probabilities.csv")
    reach = pd.read_csv(f"{base}/feature_reach.csv").set_index("arch")
    train = pd.read_csv(f"{base}/training_log.csv")

    correct = _ideal_correct(probs)
    archs = list(correct.columns)
    pca_correct, pca_summary = None, None
    if features != "pca":
        pca_base = f"results/{task}/{sweep_dir('pca')}"
        if not os.path.exists(f"{pca_base}/probabilities.csv"):
            raise SystemExit(f"{pca_base} is missing: the raw sweep is compared against the "
                             "PCA sweep, so run run_architectures.py (PCA) first.")
        pca_correct = _ideal_correct(pd.read_csv(f"{pca_base}/probabilities.csv"))
        pca_summary = pd.read_csv(f"{pca_base}/summary.csv")
        reference = pca_correct[REFERENCE]
    else:
        reference = correct[REFERENCE]

    conditions = [c for c in summary.condition.unique()
                  if c not in ("ideal_exact", "untrained_exact")]
    att = []
    for (arch, cond, fold), g in probs[probs.condition.isin(conditions)].groupby(
            ["arch", "condition", "fold"]):
        att.append({"arch": arch, "condition": cond, "fold": fold,
                    "attenuation": signal_attenuation(g.p, g.p_ideal_exact)})
    att = pd.DataFrame(att).groupby(["arch", "condition"]).attenuation.agg(["mean", "std"])

    rows = []
    for arch in archs:
        s = summary[summary.arch == arch].set_index("condition")
        gained, lost, p_ref = _paired(correct[arch], reference)
        t = train[train.arch == arch]
        row = {
            "arch": arch, "n_qubits": int(s.n_qubits.iloc[0]),
            "feature_map": s.feature_map.iloc[0], "entanglement": s.entanglement.iloc[0],
            "logical_cx": int(s.loc["ideal_exact", "logical_cx_mean"]),
            "n_params": int(t.n_params.iloc[0]),
            "features_reaching_readout": int(reach.loc[arch, "n_features_reaching_readout"]),
            "n_features": int(reach.loc[arch, "n_features"]) if "n_features" in reach
            else int(s.n_qubits.iloc[0]),
            "train_loss_mean": t.final_loss.mean(),
            "folds_converged": int((~t.hit_max_iterations).sum()),
            "acc_ideal_mean": s.loc["ideal_exact", "accuracy_mean"],
            "acc_ideal_std": s.loc["ideal_exact", "accuracy_std"],
            "acc_untrained_mean": s.loc["untrained_exact", "accuracy_mean"],
            "log_loss_ideal": s.loc["ideal_exact", "log_loss_mean"],
            "auc_ideal": s.loc["ideal_exact", "roc_auc_mean"],
            "gained_vs_ref": gained, "lost_vs_ref": lost,
            "mcnemar_p": p_ref,
        }
        if pca_correct is not None and arch in pca_correct.columns:
            g, l, p = _paired(correct[arch], pca_correct[arch])
            twin = pca_summary[(pca_summary.arch == arch)
                               & (pca_summary.condition == "ideal_exact")].iloc[0]
            row.update({"acc_ideal_pca": twin.accuracy_mean,
                        "log_loss_ideal_pca": twin.log_loss_mean,
                        "gained_vs_pca": g, "lost_vs_pca": l, "mcnemar_p_vs_pca": p})
        for cond in conditions:
            if cond == "ideal_shots":
                continue
            row[f"{cond}_2q"] = s.loc[cond, "executed_2q_mean"]
            row[f"{cond}_acc"] = s.loc[cond, "accuracy_mean"]
            row[f"{cond}_d_prob"] = s.loc[cond, "d_prob_mean"]
            row[f"{cond}_attenuation"] = att.loc[(arch, cond), "mean"]
            row[f"{cond}_attenuation_std"] = att.loc[(arch, cond), "std"]
        rows.append(row)
    df = pd.DataFrame(rows).sort_values(["logical_cx", "arch"]).reset_index(drop=True)
    others = df.arch != REFERENCE if features == "pca" else np.ones(len(df), bool)
    df["mcnemar_p_holm"] = np.nan
    df.loc[others, "mcnemar_p_holm"] = holm(df.loc[others, "mcnemar_p"])
    if "mcnemar_p_vs_pca" in df:
        has = df.mcnemar_p_vs_pca.notna()
        df["mcnemar_p_vs_pca_holm"] = np.nan
        df.loc[has, "mcnemar_p_vs_pca_holm"] = holm(df.loc[has, "mcnemar_p_vs_pca"])

    mit_path = f"{base}/mitigation_summary.csv"
    if os.path.exists(mit_path):
        mit = pd.read_csv(mit_path)
        for (backend, method), g in mit[mit.method != "ideal_exact"].groupby(["backend", "method"]):
            col = f"mit_{backend}_{method}_d_prob"
            df[col] = df.arch.map(g.set_index("arch").d_prob)

    corr = []
    # Distinct functions only for accuracy (linear angle/z models with 3-4
    # qubits are exactly the 2-qubit model, see feature reach).
    for label, x, y, sub in [
        ("ideal accuracy vs logical CX", "logical_cx", "acc_ideal_mean", df),
    ] + [
        (f"{c} {m} vs executed 2q", f"{c}_2q", f"{c}_{m}", df)
        for c in conditions if c != "ideal_shots" for m in ("d_prob", "attenuation")
    ]:
        r = spearmanr(sub[x], sub[y])
        corr.append({"relation": label, "spearman_rho": r.correlation, "p_value": r.pvalue,
                     "n_architectures": len(sub)})
    corr = pd.DataFrame(corr)
    df.to_csv(f"{base}/analysis.csv", index=False)
    corr.to_csv(f"{base}/correlations.csv", index=False)
    return df, corr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(TASKS), default=None)
    parser.add_argument("--features", choices=FEATURE_SETS, default="pca")
    args = parser.parse_args()
    pd.set_option("display.width", 250)
    for task in [args.task] if args.task else TASKS:
        out = analyze(task, args.features)
        if out is None:
            continue
        df, corr = out
        cols = ["arch", "logical_cx", "features_reaching_readout", "acc_ideal_mean",
                "log_loss_ideal", "gained_vs_ref", "lost_vs_ref", "mcnemar_p", "mcnemar_p_holm"]
        cols += [c for c in ("acc_ideal_pca", "gained_vs_pca", "lost_vs_pca",
                             "mcnemar_p_vs_pca_holm") if c in df]
        cols += [c for c in df.columns if c.endswith("_attenuation")]
        print(f"\n===== {task} ({args.features} features; reference: original {REFERENCE})")
        print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        print(corr.to_string(index=False, float_format=lambda v: f"{v:.3g}"))


if __name__ == "__main__":
    main()
