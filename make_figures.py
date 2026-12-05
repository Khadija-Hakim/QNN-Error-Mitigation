"""Step 5 (+ 6/7): figures for the report / slides from whatever results exist.

Usage:  python make_figures.py
Writes PNGs to results/figures/.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import TASKS  # noqa: E402

OUT = "results/figures"
COLORS = {"setosa_versicolor": "#4C72B0", "versicolor_virginica": "#DD8452"}


def ideal_probability_plot():
    fig, axes = plt.subplots(1, len(TASKS), figsize=(10, 3.2), sharey=True)
    drawn = False
    for ax, task in zip(axes, TASKS):
        path = f"results/{task}/ideal_probabilities.csv"
        if not os.path.exists(path):
            ax.set_visible(False)
            continue
        df = pd.read_csv(path)
        for label, marker in [(0, "o"), (1, "s")]:
            sub = df[df.y_true == label]
            ax.scatter(sub.p_qnn_ideal, [label] * len(sub), alpha=0.5, marker=marker,
                       label=f"true class {label}")
        ax.axvline(0.5, color="k", ls="--", lw=1)
        ax.set_title(task.replace("_", " vs "))
        ax.set_xlabel("ideal QNN  P(class 1)")
        ax.set_yticks([0, 1])
        ax.set_xlim(-0.02, 1.02)
        drawn = True
    axes[0].set_ylabel("true class")
    if drawn:
        fig.tight_layout()
        fig.savefig(f"{OUT}/ideal_probabilities.png", dpi=200)
    plt.close(fig)


def noise_plot():
    frames = []
    for task in TASKS:
        path = f"results/{task}/noise_comparison.csv"
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["task"] = task
            frames.append(df[~df.condition.str.startswith("Ideal exact")])
    if not frames:
        return
    df = pd.concat(frames)
    conditions = list(dict.fromkeys(df.condition))
    fig, ax = plt.subplots(figsize=(9, 3.6))
    width = 0.8 / len(frames)
    for k, (task, sub) in enumerate(df.groupby("task", sort=False)):
        sub = sub.set_index("condition").reindex(conditions)
        xs = [i + (k - (len(frames) - 1) / 2) * width for i in range(len(conditions))]
        ax.bar(xs, sub.d_prob_mean, width, yerr=sub.d_prob_std, capsize=3,
               color=COLORS.get(task), label=task.replace("_", " vs "))
    ax.set_xticks(range(len(conditions)))
    ax.set_xticklabels([c.replace("Noise: ", "") for c in conditions], rotation=0)
    ax.set_ylabel("D_prob = mean |p - p_ideal|")
    ax.set_title("How far noise moves the QNN output (same frozen parameters)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{OUT}/noise_dprob.png", dpi=200)
    plt.close(fig)


def mitigation_plots():
    for summary_path in sorted(glob.glob("results/*/mitigation/*/summary.csv")):
        run_dir = os.path.dirname(summary_path)
        df = pd.read_csv(summary_path)
        df = df[df.method != "ideal_exact"]
        fig, ax = plt.subplots(figsize=(7, 3.4))
        err = [
            (df.d_prob - df.d_prob_ci_low).clip(lower=0.0),
            (df.d_prob_ci_high - df.d_prob).clip(lower=0.0),
        ]
        ax.bar(df.method, df.d_prob, yerr=err, capsize=4, color="#55A868")
        for x, (d, s) in enumerate(zip(df.d_prob, df.shots_per_sample)):
            ax.text(x, d, f"{int(s)} shots", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("D_prob vs ideal (95% CI)")
        ax.set_title(os.path.basename(run_dir))
        fig.tight_layout()
        fig.savefig(f"{run_dir}/mitigation.png", dpi=200)
        fig.savefig(f"{OUT}/mitigation_{os.path.basename(run_dir)}.png", dpi=200)
        plt.close(fig)


# ---------- architecture sweep (run_architectures.py) ----------
# Feature map -> colour (validated categorical slots 1-3, all-pairs safe);
# entanglement -> marker shape, so identity never relies on colour alone.
FM_COLORS = {"angle": "#257de0", "z": "#f47230", "zz": "#00b894"}
ENT_MARKERS = {"linear": "o", "circular": "s", "full": "^"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
METHOD_STYLE = {  # raw = neutral reference, mitigations = categorical slots
    "raw": ("#8c8c8c", "o", "raw"), "trex": ("#257de0", "s", "TREX"),
    "zne_linear": ("#f47230", "^", "ZNE (linear)"), "trex_zne": ("#00b894", "D", "TREX + ZNE"),
}


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _arch_legend(fig, extra=()):
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", ms=8, mfc=c, mec=INK, mew=0.6, label=f"{fm} map")
               for fm, c in FM_COLORS.items()]
    handles += [Line2D([], [], ls="", marker=m, ms=8, mfc="white", mec=INK, label=ent)
                for ent, m in ENT_MARKERS.items()]
    handles += list(extra)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, 0.0))


FM_DODGE = {"angle": -0.3, "z": 0.0, "zz": 0.3}  # small x offset so maps don't overprint


def _scatter_arch(ax, df, x, y, yerr=None, label_q=True, dodge=0.0, ymax=None):
    for _, r in df.iterrows():
        xv = r[x] + dodge * FM_DODGE[r.feature_map]
        err = None
        if yerr is not None:
            lo, hi = r[yerr], r[yerr]
            if ymax is not None:
                hi = min(hi, ymax - r[y])  # e.g. accuracy cannot exceed 1
            err = [[lo], [hi]]
        ax.errorbar(xv, r[y], yerr=err, fmt=ENT_MARKERS[r.entanglement],
                    ms=8, mfc=FM_COLORS[r.feature_map], mec=INK, mew=0.6,
                    ecolor=FM_COLORS[r.feature_map], elinewidth=1, capsize=0, alpha=0.95)
        if label_q:
            ax.annotate(f"{int(r.n_qubits)}q", (xv, r[y]), xytext=(5, 3),
                        textcoords="offset points", fontsize=6.5, color=INK_2)


def _arch_summary(task):
    path = f"results/{task}/architectures/summary.csv"
    return pd.read_csv(path) if os.path.exists(path) else None


def architecture_accuracy_plot():
    """Accuracy vs logical CX count (TA: 'accuracy vs no. of CX gates').
    Small multiples: rows = task, columns = number of qubits."""
    tasks = [t for t in TASKS if _arch_summary(t) is not None]
    if not tasks:
        return
    from matplotlib.lines import Line2D
    qubits = sorted(_arch_summary(tasks[0]).n_qubits.unique())
    fig, axes = plt.subplots(len(tasks), len(qubits), figsize=(3.6 * len(qubits), 3.3 * len(tasks)),
                             squeeze=False, sharey="row")
    for i, task in enumerate(tasks):
        df = _arch_summary(task)
        ideal = df[df.condition == "ideal_exact"]
        lr = None
        base = f"results/{task}/model_summary.csv"
        if os.path.exists(base):
            lr = pd.read_csv(base).set_index("model").loc["Logistic Regression", "accuracy_mean"]
        lo = max(0.0, (ideal.accuracy_mean - ideal.accuracy_std).min() - 0.02)
        for j, n in enumerate(qubits):
            ax = axes[i, j]
            if lr is not None:
                ax.axhline(lr, color=INK_2, ls="--", lw=1)
            _scatter_arch(ax, ideal[ideal.n_qubits == n], "logical_cx_mean", "accuracy_mean",
                          "accuracy_std", label_q=False, dodge=0.6, ymax=1.0)
            ax.set_ylim(lo, 1.02)
            ax.set_xlim(0, ideal.logical_cx_mean.max() + 2)
            ax.set_title(f"{task.replace('_', ' vs ')} - {n} qubits", fontsize=9, color=INK)
            ax.set_xlabel("CX gates (logical)", fontsize=8)
            if j == 0:
                ax.set_ylabel("test accuracy, ideal\n(mean ± std, 5 folds)", fontsize=8)
            _style(ax)
    _arch_legend(fig, [Line2D([], [], color=INK_2, ls="--", lw=1, label="logistic regression")])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{OUT}/arch_accuracy_vs_cx.png", dpi=200)
    plt.close(fig)


def architecture_noise_plot():
    """Noise vs executed two-qubit gates (TA: 'more CX -> more noise').
    Two metrics: D_prob (the project's metric) and signal attenuation, which
    does not depend on how confident the model is (analyze_architectures.py)."""
    tasks = [t for t in TASKS if os.path.exists(f"results/{t}/architectures/analysis.csv")]
    if not tasks:
        return
    first = pd.read_csv(f"results/{tasks[0]}/architectures/analysis.csv")
    conds = [c[:-len("_attenuation")] for c in first.columns
             if c.endswith("_attenuation") and not c.endswith("_std")]
    panels = [(c, m) for c in conds for m in ("d_prob", "attenuation")]
    ylab = {"d_prob": "D_prob = mean |p - p_ideal|",
            "attenuation": "signal attenuation 1 - f"}
    fig, axes = plt.subplots(len(tasks), len(panels), figsize=(4.3 * len(panels), 3.8 * len(tasks)),
                             squeeze=False)
    for i, task in enumerate(tasks):
        df = pd.read_csv(f"results/{task}/architectures/analysis.csv")
        corr = pd.read_csv(f"results/{task}/architectures/correlations.csv").set_index("relation")
        for j, (cond, metric) in enumerate(panels):
            ax = axes[i, j]
            yerr = f"{cond}_attenuation_std" if metric == "attenuation" else None
            _scatter_arch(ax, df, f"{cond}_2q", f"{cond}_{metric}", yerr, label_q=False)
            top = (df[f"{cond}_{metric}"] + (df[yerr] if yerr else 0)).max()
            rho = corr.loc[f"{cond} {metric} vs executed 2q", "spearman_rho"]
            ax.text(0.03, 0.95, f"Spearman rho = {rho:.2f}", transform=ax.transAxes,
                    va="top", fontsize=7.5, color=INK_2)
            ax.set_xlabel("two-qubit gates executed" + ("" if cond.startswith("aer") else " (incl. routing)"),
                          fontsize=8)
            ax.set_ylabel(ylab[metric], fontsize=8)
            ax.set_ylim(0, top * 1.22)
            ax.set_title(f"{task.replace('_', ' vs ')} - {cond}", fontsize=9, color=INK)
            _style(ax)
    _arch_legend(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{OUT}/arch_noise_vs_2q.png", dpi=200)
    plt.close(fig)


def architecture_mitigation_plot():
    """Per backend: D_prob of raw / TREX / ZNE / TREX+ZNE against 2-qubit count."""
    from matplotlib.lines import Line2D
    frames = []
    for task in TASKS:
        path = f"results/{task}/architectures/mitigation_summary.csv"
        if os.path.exists(path):
            d = pd.read_csv(path)
            d["task"] = task
            frames.append(d)
    if not frames:
        return
    df = pd.concat(frames)
    panels = list(df.groupby(["task", "backend"], sort=False))
    ncol = len(df.backend.unique())
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.9 * nrow), squeeze=False)
    for ax, ((task, backend), sub) in zip(axes.flat, panels):
        for method, (color, marker, label) in METHOD_STYLE.items():
            m = sub[sub.method == method].sort_values("executed_2q")
            err = [(m.d_prob - m.d_prob_ci_low).clip(lower=0), (m.d_prob_ci_high - m.d_prob).clip(lower=0)]
            ax.errorbar(m.executed_2q, m.d_prob, yerr=err, fmt=marker, ms=6, mfc=color, mec=INK,
                        mew=0.5, ecolor=color, elinewidth=1, alpha=0.9, label=label)
        ax.set_xlabel("two-qubit gates executed (noise factor 1)")
        ax.set_ylabel("D_prob vs ideal (95% CI), fold 1")
        ax.set_ylim(bottom=0)
        ax.set_title(f"{task.replace('_', ' vs ')} - {backend}", fontsize=9.5, color=INK)
        _style(ax)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles = [Line2D([], [], ls="", marker=mk, ms=7, mfc=c, mec=INK, label=lb)
               for c, mk, lb in METHOD_STYLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{OUT}/arch_mitigation_vs_2q.png", dpi=200)
    plt.close(fig)


def architecture_mitigation_reduction_plot():
    """Relative bias reduction (1 - D_prob / D_prob_raw) of each method vs
    two-qubit gate count, with a least-squares trend line per method."""
    from matplotlib.lines import Line2D
    frames = []
    for task in TASKS:
        path = f"results/{task}/architectures/mitigation_summary.csv"
        if os.path.exists(path):
            d = pd.read_csv(path)
            d["task"] = task
            frames.append(d)
    if not frames:
        return
    df = pd.concat(frames)
    panels = list(df.groupby(["task", "backend"], sort=False))
    ncol = len(df.backend.unique())
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.7 * nrow), squeeze=False)
    for ax, ((task, backend), sub) in zip(axes.flat, panels):
        ax.axhline(0, color=INK_2, lw=1)
        for method, (color, marker, label) in METHOD_STYLE.items():
            if method == "raw":
                continue
            m = sub[sub.method == method]
            ax.plot(m.executed_2q, m.bias_reduction_vs_raw, ls="", marker=marker, ms=6,
                    mfc=color, mec=INK, mew=0.5, alpha=0.9)
            k, b = np.polyfit(m.executed_2q, m.bias_reduction_vs_raw, 1)
            xs = np.array([m.executed_2q.min(), m.executed_2q.max()])
            ax.plot(xs, k * xs + b, color=color, lw=2)
        ax.set_xlabel("two-qubit gates executed (noise factor 1)", fontsize=8)
        ax.set_ylabel("bias reduction vs raw\n1 - D_prob / D_prob(raw)", fontsize=8)
        shown = sub[sub.method.isin([k for k in METHOD_STYLE if k != "raw"])]
        ax.set_ylim(min(-0.3, shown.bias_reduction_vs_raw.min() - 0.05), 1.0)
        ax.set_title(f"{task.replace('_', ' vs ')} - {backend}", fontsize=9, color=INK)
        _style(ax)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=c, marker=mk, ms=7, mfc=c, mec=INK, lw=2, label=lb)
               for meth, (c, mk, lb) in METHOD_STYLE.items() if meth != "raw"]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{OUT}/arch_mitigation_reduction_vs_2q.png", dpi=200)
    plt.close(fig)


# ---------- raw-feature experiment (run_architectures.py --features raw) ----------
def raw_features_accuracy_plot():
    """Accuracy vs logical CX, columns: the 4-qubit PCA models (reference),
    the same circuits on the 4 raw features, and 8 qubits on the raw features
    (every feature encoded twice)."""
    from matplotlib.lines import Line2D
    tasks = [t for t in TASKS if os.path.exists(f"results/{t}/architectures_raw/summary.csv")]
    if not tasks:
        return
    fig, axes = plt.subplots(len(tasks), 3, figsize=(11, 3.3 * len(tasks)), squeeze=False,
                             sharey="row")
    for i, task in enumerate(tasks):
        raw = pd.read_csv(f"results/{task}/architectures_raw/summary.csv")
        pca = _arch_summary(task)
        panels = [("PCA, 4 qubits", pca[pca.n_qubits == 4] if pca is not None else None)]
        panels += [(f"raw features, {n} qubits", raw[raw.n_qubits == n])
                   for n in sorted(raw.n_qubits.unique())]
        panels = [(t, d[d.condition == "ideal_exact"]) for t, d in panels if d is not None][:3]
        allp = pd.concat([d for _, d in panels])
        lr = None
        if os.path.exists(f"results/{task}/model_summary.csv"):
            lr = pd.read_csv(f"results/{task}/model_summary.csv").set_index(
                "model").loc["Logistic Regression", "accuracy_mean"]
        lo = max(0.0, (allp.accuracy_mean - allp.accuracy_std).min() - 0.02)
        for j, (title, d) in enumerate(panels):
            ax = axes[i, j]
            if lr is not None:
                ax.axhline(lr, color=INK_2, ls="--", lw=1)
            _scatter_arch(ax, d, "logical_cx_mean", "accuracy_mean", "accuracy_std",
                          label_q=False, dodge=1.5, ymax=1.0)
            ax.set_ylim(lo, 1.02)
            ax.set_xlim(0, d.logical_cx_mean.max() * 1.1 + 3)  # 8 qubits: up to 112 CX
            ax.set_title(f"{task.replace('_', ' vs ')} - {title}", fontsize=8.5, color=INK)
            ax.set_xlabel("CX gates (logical)", fontsize=8)
            if j == 0:
                ax.set_ylabel("test accuracy, ideal\n(mean ± std, 5 folds)", fontsize=8)
            _style(ax)
        for ax in axes[i, len(panels):]:
            ax.set_visible(False)
    _arch_legend(fig, [Line2D([], [], color=INK_2, ls="--", lw=1, label="logistic regression")])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(f"{OUT}/arch_raw_accuracy_vs_cx.png", dpi=200)
    plt.close(fig)


def raw_features_noise_plot():
    """Signal attenuation vs executed two-qubit gates: the PCA sweep (2-4
    qubits, grey) and the raw-feature sweep (4 and 8 qubits, coloured), so
    the 8-qubit models extend the 'more CX -> more noise' curve."""
    tasks = [t for t in TASKS if os.path.exists(f"results/{t}/architectures_raw/analysis.csv")]
    if not tasks:
        return
    first = pd.read_csv(f"results/{tasks[0]}/architectures_raw/analysis.csv")
    conds = [c[:-len("_attenuation")] for c in first.columns
             if c.endswith("_attenuation") and not c.endswith("_std")]
    fig, axes = plt.subplots(len(tasks), len(conds), figsize=(5.2 * len(conds), 3.9 * len(tasks)),
                             squeeze=False)
    for i, task in enumerate(tasks):
        raw = pd.read_csv(f"results/{task}/architectures_raw/analysis.csv")
        pca_path = f"results/{task}/architectures/analysis.csv"
        pca = pd.read_csv(pca_path) if os.path.exists(pca_path) else None
        for j, cond in enumerate(conds):
            ax = axes[i, j]
            x, y, e = f"{cond}_2q", f"{cond}_attenuation", f"{cond}_attenuation_std"
            if pca is not None and x in pca:
                ax.plot(pca[x], pca[y], ls="", marker="o", ms=5, mfc=GRID, mec=INK_2,
                        mew=0.5, label="PCA sweep, 2-4 qubits")
            _scatter_arch(ax, raw, x, y, e, label_q=True)
            ax.set_xscale("symlog", linthresh=10)
            ax.set_xlabel("two-qubit gates executed" + ("" if cond.startswith("aer") else
                                                         " (incl. routing)") + ", symlog", fontsize=8)
            ax.set_ylabel("signal attenuation 1 - f", fontsize=8)
            ax.set_ylim(0, min(1.1, (raw[y] + raw[e]).max() * 1.15))
            ax.set_title(f"{task.replace('_', ' vs ')} - {cond} (raw features)", fontsize=9, color=INK)
            if i == 0 and j == 0 and pca is not None:
                ax.legend(fontsize=7, frameon=False, loc="lower right")
            _style(ax)
    _arch_legend(fig)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{OUT}/arch_raw_noise_vs_2q.png", dpi=200)
    plt.close(fig)


def raw_features_mitigation_plot():
    """TREX / ZNE bias reduction vs two-qubit gates for the raw-feature sweep."""
    from matplotlib.lines import Line2D
    frames = []
    for task in TASKS:
        path = f"results/{task}/architectures_raw/mitigation_summary.csv"
        if os.path.exists(path):
            d = pd.read_csv(path)
            d["task"] = task
            frames.append(d)
    if not frames:
        return
    df = pd.concat(frames)
    panels = list(df.groupby(["task", "backend"], sort=False))
    ncol = len(df.backend.unique())
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.9 * nrow), squeeze=False)
    for ax, ((task, backend), sub) in zip(axes.flat, panels):
        for method, (color, marker, label) in METHOD_STYLE.items():
            m = sub[sub.method == method].sort_values("executed_2q")
            err = [(m.d_prob - m.d_prob_ci_low).clip(lower=0), (m.d_prob_ci_high - m.d_prob).clip(lower=0)]
            ax.errorbar(m.executed_2q, m.d_prob, yerr=err, fmt=marker, ms=6, mfc=color, mec=INK,
                        mew=0.5, ecolor=color, elinewidth=1, alpha=0.9, label=label)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel("two-qubit gates executed (noise factor 1), symlog", fontsize=8)
        ax.set_ylabel("D_prob vs ideal (95% CI), fold 1", fontsize=8)
        ax.set_ylim(bottom=0)
        ax.set_title(f"{task.replace('_', ' vs ')} - {backend} (raw, 4 + 8 qubits)", fontsize=9, color=INK)
        _style(ax)
    for ax in list(axes.flat)[len(panels):]:
        ax.set_visible(False)
    handles = [Line2D([], [], ls="", marker=mk, ms=7, mfc=c, mec=INK, label=lb)
               for c, mk, lb in METHOD_STYLE.values()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(f"{OUT}/arch_raw_mitigation_vs_2q.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    ideal_probability_plot()
    noise_plot()
    mitigation_plots()
    architecture_accuracy_plot()
    architecture_noise_plot()
    architecture_mitigation_plot()
    architecture_mitigation_reduction_plot()
    raw_features_accuracy_plot()
    raw_features_noise_plot()
    raw_features_mitigation_plot()
    print(f"Figures written to {OUT}/")
