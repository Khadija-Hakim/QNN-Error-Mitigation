"""Report-only figure: every real-hardware mitigation run in one place.

(a) signal kept at noise factor 1 (slope of measured <Z0> on ideal <Z0>)
    against executed two-qubit gates, one point per run;
(b) bias reduction of TREX, ZNE (linear) and TREX + ZNE per healthy run.

Run from the repository root:
    python final_report/make_report_figures.py
Writes final_report/figures/hardware_summary.png and prints the numbers.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
METHODS = {"trex": ("#257de0", "s", "TREX"), "zne_linear": ("#f47230", "^", "ZNE (linear)"),
           "trex_zne": ("#00b894", "D", "TREX + ZNE")}

VV, SV = "results/versicolor_virginica/mitigation", "results/setosa_versicolor/mitigation"
RUNS = [  # (label, folder, healthy)
    ("q2, Setosa-Vers.\nibm_fez", f"{SV}/ibm_fez_fold1_20261129_081619", True),
    ("q2, Vers.-Virg.\nibm_fez", f"{VV}/ibm_fez_fold1_20261129_081650", True),
    ("q2, Vers.-Virg.\nibm_marrakesh", f"{VV}/ibm_marrakesh_q2_angle_linear_d2_fold1_20261204_062323", True),
    ("q8 raw z circular\nibm_fez", f"{VV}/ibm_fez_q8_z_circular_d2_raw_fold1_20261205_133652", True),
    ("q4 zz full\nibm_marrakesh", f"{VV}/ibm_marrakesh_q4_zz_full_d2_fold1_20261204_070559", True),
    ("q4 zz full, faulty\nqubit 73 (run 1)", f"{VV}/ibm_marrakesh_q4_zz_full_d2_fold1_20261204_062511", False),
]


def style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=7.5)


def run_numbers(folder):
    z = pd.read_csv(f"{folder}/z_values.csv")
    ps = pd.read_csv(f"{folder}/per_sample.csv").sort_values("sample")
    z_ideal = 1 - 2 * ps.p_ideal_exact.to_numpy()
    kept = {}
    for f in sorted(z.factor.unique()):
        zz = z[z.factor == f].sort_values("sample")
        zm = ((zz.z_plain + zz.z_xflip) / 2).to_numpy()
        kept[int(f)] = float(np.sum(zm * z_ideal) / np.sum(z_ideal ** 2))
    stats = pd.read_csv(f"{folder}/circuit_stats.csv").set_index("factor")
    summary = pd.read_csv(f"{folder}/summary.csv").set_index("method")
    cfg = json.load(open(f"{folder}/config.json"))
    return {"kept": kept, "two_q": int(stats.loc[1, "two_qubit_gates"]),
            "reduction": summary.bias_reduction_vs_raw, "d_raw": summary.loc["raw", "d_prob"],
            "qpu_s": cfg.get("quantum_seconds"), "job": cfg.get("job_id")}


def main():
    os.makedirs(OUT, exist_ok=True)
    data = [(label, healthy, run_numbers(folder)) for label, folder, healthy in RUNS]
    for label, healthy, d in data:
        print(f"{label.replace(chr(10), ' '):45s} 2q={d['two_q']:3d} kept={d['kept']} "
              f"raw D={d['d_raw']:.4f} red={d['reduction'].round(3).to_dict()} "
              f"QPU={d['qpu_s']} job={d['job']}")

    short = {0: "q2 (2 CX)\nSet.-Vers.\nfez", 1: "q2 (2 CX)\nVers.-Virg.\nfez",
             2: "q2 (2 CX)\nVers.-Virg.\nmarrakesh", 3: "q8 raw (52)\nVers.-Virg.\nfez",
             4: "q4 zz (66)\nVers.-Virg.\nmarrakesh"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1, 1.3]})
    # (a) signal kept vs two-qubit gates (the three q2 runs sit on top of each other)
    for i, (label, healthy, d) in enumerate(data):
        a.plot(d["two_q"], d["kept"][1], ls="", marker="o", ms=8,
               mfc=INK_2 if healthy else "white", mec=INK, mew=0.8, alpha=0.85)
    q2 = [d["kept"][1] for _, _, d in data if d["two_q"] == 2]
    a.annotate(f"q2 original, 3 runs\n(kept {min(q2):.2f}-{max(q2):.2f})", (2, min(q2)),
               xytext=(8, -26), textcoords="offset points", fontsize=6.5, color=INK_2)
    for label, healthy, d in data:
        if d["two_q"] == 2:
            continue
        text = {52: "q8 raw z circular\n(ibm_fez)", 66: "q4 zz full\n(ibm_marrakesh)"}[d["two_q"]]
        if not healthy:
            text = "q4 zz full on a\nfaulty qubit (run 1)"
        offset = {52: (-38, 9), 66: (-62, -30)}[d["two_q"]] if healthy else (-70, 4)
        a.annotate(text, (d["two_q"], d["kept"][1]), xytext=offset,
                   textcoords="offset points", fontsize=6.5, color=INK_2)
    a.set_xscale("log")
    a.set_xlim(1.4, 120)
    a.set_ylim(0, 1.05)
    a.set_xlabel("two-qubit gates executed (log scale)", fontsize=8, color=INK)
    a.set_ylabel("signal kept at noise factor 1\n(1 = no attenuation)", fontsize=8, color=INK)
    a.set_title("(a) signal vs. two-qubit gates", fontsize=8.5, color=INK)
    style(a)

    # (b) bias reduction per healthy run, ordered by gate count
    order = sorted([i for i, x in enumerate(data) if x[1]], key=lambda i: (data[i][2]["two_q"], i))
    xs = np.arange(len(order))
    b.axhline(0, color=INK_2, lw=1)
    for k, (method, (color, marker, name)) in enumerate(METHODS.items()):
        ys = [data[i][2]["reduction"][method] for i in order]
        b.plot(xs + (k - 1) * 0.2, ys, ls="", marker=marker, ms=7, mfc=color, mec=INK,
               mew=0.6, label=name)
    b.set_xticks(xs)
    b.set_xticklabels([short[i] for i in order], fontsize=6.2)
    b.set_xlim(-0.5, len(order) - 0.5)
    b.set_ylim(-0.15, 0.9)
    b.set_ylabel("bias reduction vs. raw\n1 - D_prob / D_prob(raw)", fontsize=8, color=INK)
    b.set_title("(b) mitigation benefit on hardware", fontsize=8.5, color=INK)
    b.legend(fontsize=7, frameon=False, loc="upper center", ncol=3, handletextpad=0.2,
             columnspacing=0.8)
    style(b)
    fig.tight_layout()
    fig.savefig(f"{OUT}/hardware_summary.png", dpi=300)
    print(f"Wrote {OUT}/hardware_summary.png")


if __name__ == "__main__":
    main()
