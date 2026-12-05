"""Dataset loading and fold-wise preprocessing shared by every experiment script.

All scripts use exactly the same folds (stratified 5-fold CV, shuffle, seed 42)
and fit StandardScaler + PCA on the training part of each fold only.

Raw-feature experiment (professor's feedback, 5 Dec): features="raw" skips PCA
and keeps the 4 original Iris measurements, each standardised with the
training-fold mean / std. Standardising is still needed: the circuits encode
a_i = pi (tanh(x_i) + 1) / 2, and on the unscaled measurements (cm, 0.1-7.9)
tanh saturates, so sepal length, sepal width and petal length would map to
~pi for every flower.
"""
import os

import numpy as np
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
N_SPLITS = 5

# task name -> (Iris class used as label 0, Iris class used as label 1)
TASKS = {
    # Original task from the synopsis. Linearly separable (ceiling effect).
    "setosa_versicolor": (0, 1),
    # Harder pair: overlapping classes, accuracy is not saturated.
    "versicolor_virginica": (1, 2),
}
DEFAULT_TASK = "setosa_versicolor"

# Input features: "pca" = StandardScaler + PCA (one component per qubit, the
# original pipeline); "raw" = StandardScaler only, all 4 measurements.
FEATURE_SETS = ("pca", "raw")
N_RAW_FEATURES = 4


def sweep_dir(features):
    """Folder name of an architecture sweep under results/<task>/."""
    if features not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set '{features}'. Options: {FEATURE_SETS}")
    return "architectures" if features == "pca" else "architectures_raw"


def load_task(task=DEFAULT_TASK):
    """Return X (n, 4), binary y (n,), and the two class names."""
    if task not in TASKS:
        raise ValueError(f"Unknown task '{task}'. Choose from {list(TASKS)}.")
    iris = load_iris()
    negative, positive = TASKS[task]
    mask = np.isin(iris.target, [negative, positive])
    X = iris.data[mask]
    y = (iris.target[mask] == positive).astype(int)
    names = (str(iris.target_names[negative]), str(iris.target_names[positive]))
    return X, y, names


def iter_folds(X, y, n_splits=N_SPLITS, random_state=RANDOM_STATE,
               n_components=2, whiten=False, features="pca"):
    """Yield (fold, train_idx, test_idx, X_train, X_test, y_train, y_test).

    Preprocessing (StandardScaler then PCA to `n_components` components, one
    per qubit) is fitted on the training part of each fold only, so no test
    information leaks in. The folds themselves do not depend on n_components
    or on `features`. With whiten=True every component is rescaled to unit
    variance. features="raw": StandardScaler only, all original features
    (n_components and whiten are ignored).
    """
    if features not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set '{features}'. Options: {FEATURE_SETS}")
    cv = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        scaler = StandardScaler().fit(X[train_idx])
        if features == "raw":
            yield (fold, train_idx, test_idx, scaler.transform(X[train_idx]),
                   scaler.transform(X[test_idx]), y[train_idx], y[test_idx])
            continue
        pca = PCA(n_components=n_components, whiten=whiten).fit(scaler.transform(X[train_idx]))
        X_train = pca.transform(scaler.transform(X[train_idx]))
        X_test = pca.transform(scaler.transform(X[test_idx]))
        yield (fold, train_idx, test_idx, X_train, X_test,
               y[train_idx], y[test_idx])


def balanced_subset(y, n):
    """Indices (sorted) of a class-balanced subset of n test samples.

    The saved test sets are ordered by class, so taking the first n samples
    would give a single class. Classes get slots in proportion to their size
    (at least one each when n allows); within a class the first samples are
    used, so the choice is deterministic. n=None or n >= len(y) returns all.
    """
    y = np.asarray(y)
    if n is None or n >= len(y):
        return np.arange(len(y))
    if n < 1:
        raise ValueError("n must be >= 1")
    classes, sizes = np.unique(y, return_counts=True)
    exact = n * sizes / sizes.sum()
    take = np.floor(exact).astype(int)
    if n >= len(classes):
        take = np.maximum(take, 1)
    while take.sum() > n:  # can only happen through the at-least-one rule
        take[np.argmax(take)] -= 1
    for k in np.argsort(-(exact - np.floor(exact))):  # largest remainder
        if take.sum() >= n:
            break
        if take[k] < sizes[k]:
            take[k] += 1
    picked = [np.flatnonzero(y == c)[:k] for c, k in zip(classes, take)]
    return np.sort(np.concatenate(picked))


def results_dir(task, *parts):
    """results/<task>/<parts...>, created if needed."""
    path = os.path.join("results", task, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def add_features_argument(parser):
    parser.add_argument(
        "--features", default="pca", choices=FEATURE_SETS,
        help="pca: the original architecture sweep (results/<task>/architectures); "
             "raw: 4 standardised Iris features, no PCA (results/<task>/architectures_raw).",
    )
    return parser


def add_task_argument(parser):
    parser.add_argument(
        "--task", default=DEFAULT_TASK, choices=list(TASKS),
        help="Binary Iris task (default: %(default)s).",
    )
    return parser
