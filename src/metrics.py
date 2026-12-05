"""Classification and probability-level metrics.

Accuracy alone cannot show the effect of noise in this project: symmetric
readout error and depolarising noise shrink P(class 1) towards 0.5 without
moving it across the threshold. The probability-level metrics below
(D_prob etc.) are therefore the primary noise / mitigation metrics.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
)

EPS = 1e-7


def classification_metrics(y_true, probabilities=None, predictions=None,
                           threshold=0.5):
    """Accuracy/precision/recall/F1 (+ log-loss, Brier, AUC if probabilities).

    Pass probabilities, predictions, or both. If predictions are not given
    they are probabilities >= threshold.
    """
    y_true = np.asarray(y_true)
    if predictions is None:
        if probabilities is None:
            raise ValueError("Need probabilities or predictions.")
        predictions = (np.asarray(probabilities) >= threshold).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(y_true, predictions, zero_division=0),
        "recall": recall_score(y_true, predictions, zero_division=0),
        "f1_score": f1_score(y_true, predictions, zero_division=0),
    }
    if probabilities is not None:
        p = np.clip(np.asarray(probabilities, dtype=float), EPS, 1 - EPS)
        out["log_loss"] = float(-np.mean(
            y_true * np.log(p) + (1 - y_true) * np.log(1 - p)
        ))
        out["brier"] = float(np.mean((p - y_true) ** 2))
        out["roc_auc"] = (
            float(roc_auc_score(y_true, p))
            if len(np.unique(y_true)) == 2 else np.nan
        )
    return out


def probability_deviation(probabilities, reference, threshold=0.5):
    """Distance of a condition's P(class 1) from the ideal reference.

    d_prob    : mean |p - p_ref|  (Eq. 7 of the progress report)
    max_dev   : max |p - p_ref|
    rmse_prob : sqrt(mean (p - p_ref)^2)
    n_flipped : predictions that differ from the reference's predictions
    """
    p = np.asarray(probabilities, dtype=float)
    r = np.asarray(reference, dtype=float)
    diff = p - r
    return {
        "d_prob": float(np.mean(np.abs(diff))),
        "max_dev": float(np.max(np.abs(diff))),
        "rmse_prob": float(np.sqrt(np.mean(diff ** 2))),
        "n_flipped": int(np.sum((p >= threshold) != (r >= threshold))),
    }


def margin_stats(probabilities, threshold=0.5):
    """How far predictions sit from the decision threshold."""
    m = np.abs(np.asarray(probabilities, dtype=float) - threshold)
    return {"min_margin": float(m.min()), "mean_margin": float(m.mean())}


def summarize(df, group_cols, value_cols):
    """Mean and std across folds, flattened to <metric>_mean / <metric>_std."""
    value_cols = [c for c in value_cols if c in df.columns]
    grouped = df.groupby(group_cols, sort=False)[value_cols].agg(["mean", "std"])
    grouped.columns = [f"{m}_{s}" for m, s in grouped.columns]
    return grouped.reset_index()


METRIC_COLUMNS = [
    "accuracy", "precision", "recall", "f1_score",
    "log_loss", "brier", "roc_auc",
    "d_prob", "max_dev", "rmse_prob", "n_flipped",
    "min_margin", "mean_margin",
]


def to_frame(rows):
    return pd.DataFrame(rows)


def signal_attenuation(probabilities, reference):
    """1 - slope of <Z>_condition on <Z>_reference (least squares through 0),
    with <Z> = 1 - 2p.

    Depolarising noise and symmetric readout error multiply <Z> by a factor
    f < 1, so this estimates 1 - f: 0 = no attenuation, 1 = all signal lost.
    Unlike D_prob it does not depend on how confident the model is (a model
    whose outputs sit near 0.5 has a small D_prob even under strong noise),
    so it is the cleaner measure of how much noise a circuit accumulates.
    """
    z = 1 - 2 * np.asarray(probabilities, dtype=float)
    z_ref = 1 - 2 * np.asarray(reference, dtype=float)
    denom = float(np.sum(z_ref ** 2))
    return float(1 - np.sum(z * z_ref) / denom) if denom > 0 else np.nan
