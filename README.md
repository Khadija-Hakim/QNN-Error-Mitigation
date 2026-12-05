# From Simulator to Hardware: Error Mitigation for QNN Inference

Khadija Hakim and Shamsa Batool. MS Artificial Intelligence, LUMS.

**Research question.** How much performance does a simulator-trained quantum neural network (QNN) lose when run on noisy hardware? How much of that loss can TREX (readout mitigation) and Zero-Noise Extrapolation (ZNE) recover?

The QNN is trained once on an ideal statevector simulator, and its parameters are then **frozen**. The same circuits are evaluated in four conditions: the ideal simulator, a noisy simulator, IBM hardware, and IBM hardware with TREX and/or ZNE.

## Key point about metrics

On the original Setosa vs Versicolor task, every model and every noise level gives 100% accuracy. That does **not** mean noise has no effect:

* The classes are linearly separable. Even the untrained circuit (all trainable angles 0) scores 100%.
* Symmetric readout error *e* gives `p_meas - 0.5 = (1 - 2e)(p - 0.5)`. Depolarising noise has the same kind of effect: both pull P(class 1) towards 0.5, but never across it. So a prediction cannot flip unless shot noise or an *asymmetric* error pushes it.

For that reason, the main noise and mitigation metric is probability-level:
**D_prob = mean |p_condition - p_ideal|**, reported with a 95% bootstrap interval. Accuracy, F1, log-loss and AUC are reported alongside it. A second, harder task, **Versicolor vs Virginica**, is included where accuracy is not saturated.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
python -m pytest tests             # 100 tests (TREX/ZNE maths, architectures vs Qiskit incl. 7-8 qubits, raw folds, readout-qubit calibration), ~25 s
```

## Run order

Run the commands for each task: the default `setosa_versicolor`, and `--task versicolor_virginica`.

| Step | Command | Time | What it does |
|---|---|---|---|
| 1 | `python main.py` | ~1 min | Logistic Regression, RBF-SVM, an untrained QNN control and the trained QNN, over 5 folds. Saves `fold_data/`. |
| 2 | `python run_noisy.py` | ~1 min | Frozen QNN under exact, finite-shot, low, medium, high, very_high and medium_asym noise. Reports accuracy **and** D_prob, plus the gates actually executed. |
| 3 | `python run_ablation.py` | ~3 min | Retrains at depths 1, 2 and 3, then evaluates ideal vs medium noise. |
| 4a | `python run_mitigation.py --backend aer-noisy:medium_asym` | <1 min | TREX and ZNE on fold 1 (20 test samples), offline. |
| 4b | `python run_mitigation.py --backend fake:FakeTorino` | ~1 min | The same, with a real IBM device's calibration noise, offline. |
| 4c | `python run_mitigation.py --backend ibm:least_busy --dry-run` | seconds | Prints the circuits and total shots for real hardware. Submits nothing. |
| 4d | `python run_mitigation.py --backend ibm:least_busy` | queue-dependent | Real hardware. Saves the job id first; if interrupted, collect later with `--resume <run folder>`. |
| 5 | `python make_figures.py` | seconds | PNGs in `results/figures/` and in each mitigation run folder. |
| opt. | `python run_runtime_estimator.py --backend ibm:least_busy --max-samples 10` | queue-dependent | Cross-checks against IBM's built-in TREX/ZNE (EstimatorV2 resilience options). Real hardware only. |
| 6 | `python run_architectures.py` | ~45-60 min per task | Architecture sweep (TA feedback): 2/3/4 qubits x angle/z/zz feature map x linear/circular/full entanglement. Trains each, then evaluates ideal, Aer noise and FakeTorino. |
| 7 | `python run_architecture_mitigation.py` | ~15 min per task | TREX + ZNE for every architecture (fold 1) on Aer `medium_asym` and FakeTorino. |
| 7b | `python analyze_architectures.py`, then `python make_figures.py` | seconds | Paired McNemar tests (Holm-corrected), signal attenuation, Spearman correlations; `arch_*.png` figures. |
| 8 | `python run_mitigation.py --arch <name> --backend ibm:least_busy --dry-run` | seconds | Hardware run for one chosen architecture (drop `--dry-run` to submit). |
| 9 | `python run_architectures.py --features raw` | ~45 min per task | Raw-feature experiment (professor's feedback): 4 standardised Iris features, no PCA, on 4 and 8 qubits x 3 maps x 3 entanglements. Outputs in `results/<task>/architectures_raw/`. |
| 9b | `python run_architecture_mitigation.py --features raw`, `python analyze_architectures.py --features raw`, `python make_figures.py` | ~15 min per task | TREX + ZNE, statistics (incl. raw vs PCA twin) and `arch_raw_*.png`. Hardware: `run_mitigation.py --features raw --arch <name> ...`. |

`--max-samples` (steps 4 and opt.) now picks a **class-balanced** subset. The saved test sets are ordered by class, so before this fix `--max-samples 10` used class 0 only. That is why the 29 Nov `runtime_estimator` summaries show precision/recall/F1 = 0 and an undefined AUC. They were repeated with the balanced subset on 5 Dec (see "Cross-check with IBM's built-in TREX/ZNE"); use the `*_20261205_*` folders.

Real hardware needs a free IBM Quantum account. Save your API key once:

```python
from qiskit_ibm_runtime import QiskitRuntimeService
QiskitRuntimeService.save_account(token="<44-character API key>", set_as_default=True)
```

Never commit the key.

**Hardware budget.** Step 4d uses 2 calibration circuits plus 20 samples x 3 noise factors x 2 (plain and twirled), which is 122 circuits x 1000 shots. That is small for a 2-qubit circuit. Use `--max-samples 10 --shots 500` to reduce it further. Always run `--dry-run` first.

## How TREX and ZNE are implemented

Both are applied to <Z0>, since P(class 1) = (1 - <Z0>) / 2. The code is in `src/mitigation*.py`.

* **TREX.** Every circuit is also run with an X gate before measurement, and that outcome is flipped back. Averaging the two turns any readout error into one factor *f*. *f* is measured on a |0> calibration circuit, and the estimate is divided by it. This removes readout bias exactly, including asymmetric bias (see the tests).
* **ZNE.** Global unitary folding U -> U (U^dagger U)^k gives noise factors 1, 3 and 5. Barriers stop the transpiler from cancelling the folds. Results are extrapolated to 0 noise linearly; Richardson extrapolation is also reported. `circuit_stats.csv` shows the two-qubit gate count growing 1x, 3x, 5x.
* **Methods compared** on the same data, with the shots each costs per sample:

  | Method | Shots |
  |---|---|
  | raw | S |
  | trex | 2S |
  | zne_linear / zne_richardson | 3S |
  | trex_zne | 6S |

* **Implementation.** The same code runs on Aer, fake backends and real hardware, so the results are comparable across them. `run_runtime_estimator.py` compares against IBM's own implementation.

### Cross-check with IBM's built-in TREX/ZNE (ibm_kingston, 5 Dec)

`run_runtime_estimator.py --backend ibm:ibm_kingston --max-samples 10`: the original 2-qubit model, fold 1, a class-balanced subset of 10 test samples (5 per class), qubits 149-148, 1000 shots, EstimatorV2 with resilience level 0 plus `measure_mitigation` (TREX) or `zne_mitigation` (noise factors 1/3/5, linear). 6 jobs, 40 s QPU in total. Our own implementation is shown on the **same 10 samples**, taken from the 29 Nov ibm_fez run.

| task | method | IBM built-in, ibm_kingston: D_prob | ours, ibm_fez: D_prob | accuracy (IBM) | F1 / AUC (IBM) |
|---|---|---|---|---|---|
| Setosa vs Versicolor | raw | 0.0148 | 0.0082 | 1.0 | 1.0 / 1.0 |
| | TREX | **0.0022 (-85%)** | 0.0052 (-37%) | 1.0 | 1.0 / 1.0 |
| | ZNE | 0.0118 (-20%) | 0.0067 (-18%) | 1.0 | 1.0 / 1.0 |
| Versicolor vs Virginica | raw | 0.0176 | 0.0168 | 0.9 | 0.91 / 1.0 |
| | TREX | **0.0085 (-52%)** | 0.0092 (-45%) | 1.0 | 1.0 / 1.0 |
| | ZNE | 0.0181 (+3%) | 0.0182 (+8%) | 1.0 | 1.0 / 1.0 |

* **The two implementations agree.** On Versicolor vs Virginica the D_prob values are nearly identical, although they come from different devices a week apart. On both tasks the pattern is the same: for this 2-CX circuit, TREX removes most of the bias and ZNE little or none, as the architecture sweep predicts for small circuits.
* On Setosa vs Versicolor, IBM's TREX removed more (-85% vs -37%). ibm_kingston also had a larger raw error (0.015 vs 0.008), so there was more readout bias to remove. Different devices and dates: not a like-for-like comparison.
* **The accuracy gain on Versicolor vs Virginica (0.9 -> 1.0) is not real.** Sample 20 has ideal p = 0.517 with true class 0, so the noiseless model is wrong on it too (ideal accuracy 0.9). TREX and ZNE moved it to 0.483-0.491, just below the threshold. Raw hardware accuracy equals ideal accuracy.
* Job ids are in `jobs.json` in `results/<task>/runtime_estimator/ibm_kingston_fold1_20261205_*/`. The 29 Nov folders are kept but their subset was all class 0, so their classification metrics are undefined.

## Architecture sweep (TA feedback, 29 Nov)

The TA asked for (1) more features, hence more qubits, depth and model complexity; (2) different feature maps; (3) more entangling gates using full, circular and linear entanglement, with a plot of accuracy against the number of CX gates, since more CX gates means more noise.

* **Architectures** (`src/architectures.py`): one qubit per PCA component (2, 3 or 4; Iris has 4 features).
  * Feature maps: `angle` (the original RY encoding), `z` (H + P) and `zz` (H + P, plus CX-P-CX on every entangled pair).
  * Ansatz: depth 2, RY+RZ on every qubit, then CX on the entangled pairs.
  * The `linear`, `circular` and `full` pairs follow Qiskit's `n_local` conventions exactly (tested against `real_amplitudes`). On 2 qubits all three are the same circuit, so 21 distinct architectures remain.
  * The default (`q2_angle_linear_d2`) is gate for gate the original circuit (tested). Re-running `main.py`, `run_noisy.py` and `run_mitigation.py` reproduces every earlier CSV bit for bit.
* **Training:** a batched NumPy statevector (`src/statevector_np.py`, which agrees with Qiskit to 1e-12 for every architecture). COBYLA with up to 1500 evaluations and 3 random restarts per fold; the lowest *training* loss is kept, so no test data is used.
  * `main.py`'s 100-evaluation budget stopped every original run before convergence (`hit_max_iterations` in `training_log.csv`).
* **Feature reach** (`feature_reach.csv`): only qubit 0 is measured, and Z on qubit 0 commutes with every CX in which qubit 0 is the control. With **linear** entanglement at depth *d*, only features x0 ... x(d-1) can affect the output.
  * At depth 2, the 3- and 4-qubit linear models therefore **ignore x2 and x3 entirely**. This is verified numerically, against Qiskit directly as well.
  * `circular` (CX(n-1 -> 0)) and `full` reach every feature.
* **Hardware-like noise:** FakeTorino with a fixed, noise-aware chain of physical qubits per qubit count (`pick_qubit_chain`). Every topology runs on the same qubits, and non-chain topologies pay for their routing SWAPs.
  * Leaving the layout to the transpiler is not safe. At optimisation level 1 a circuit that fits the coupling map keeps the trivial layout, which on FakeTorino put the measured qubit on a qubit with 17% readout error.
* **ZNE on routed circuits:** the folds are applied to the logical circuit. After routing, the executed two-qubit count scales by somewhat less than the nominal 3x and 5x (see `mitigation_circuits.csv`), so linear extrapolation in the nominal factor slightly under-corrects.

### Results (5-fold CV; mitigation on fold 1; `python analyze_architectures.py` prints them all)

| Versicolor vs Virginica | CX | features reaching readout | ideal acc. | log-loss | gained / lost vs original | McNemar p (Holm) | attenuation, Aer medium / FakeTorino |
|---|---|---|---|---|---|---|---|
| q2 angle linear (original) | 2 | 2/2 | 0.84 | 0.29 | - | - | 0.13 / 0.03 |
| q4 angle linear | 6 | **2/4** | 0.84 | 0.29 | 0 / 0 | 1.0 | 0.13 / 0.02 |
| q4 angle full | 12 | 4/4 | 0.84 | 0.32 | 3 / 3 | 1.0 | 0.20 / 0.09 |
| q3 zz full | 12 | 3/3 | 0.90 | 0.38 | 8 / 2 | 0.11 (1.0) | 0.26 / 0.12 |
| q4 zz circular | 16 | 4/4 | 0.90 | 0.43 | 13 / 7 | 0.26 (1.0) | 0.33 / 0.21 |
| **q4 zz full** | 24 | 4/4 | **0.93** | 0.38 | 10 / 1 | **0.012** (0.23) | 0.35 / 0.14 |
| logistic regression | | | 0.89 | 0.24 | | | |

1. **More features alone do nothing with linear entanglement.** The 3- and 4-qubit linear angle and z models give *identical* predictions to the 2-qubit model (0 samples gained or lost), as the light-cone argument predicts.
2. **Accuracy is not simply a function of CX count** (Spearman rho = 0.29, p = 0.20 on Versicolor–Virginica; -0.36 on Setosa–Versicolor).
   * What helps is the **zz feature map with every feature reaching the readout**: 0.84 -> 0.90-0.93, the only models above logistic regression.
   * Only q4 zz full is individually significant (p = 0.012, 10 samples gained vs 1 lost), and **not after Holm correction for 20 comparisons**. Picking the best of 21 on the same folds is optimistic too. Report it as suggestive; confirming it needs nested CV or new data.
   * The zz models are also *less well calibrated* (log-loss 0.38-0.43 vs 0.29).
   * On the separable Setosa–Versicolor task the zz map **hurts**: 0.90-0.96 for most variants (zz linear significantly worse, Holm p = 0.04). Angle and z stay at 1.00.
3. **More CX gates means more noise: confirmed.** Attenuation of <Z> against executed two-qubit gates: rho = 0.78 / 0.89 (Aer / FakeTorino, Versicolor–Virginica) and 0.81 / 0.85 (Setosa–Versicolor), all p < 1e-4.
   * D_prob shows the same trend, but more weakly on Setosa–Versicolor (rho = 0.35 under Aer), because D_prob also depends on model confidence.
   * On real connectivity, routing matters: circular costs nearly as many two-qubit gates as full (32 vs 36 on 4 qubits), and q4 zz circular is the noisiest model of all.
4. **Which mitigation pays off depends on the gate count.**
   * TREX's share of the bias removed falls as two-qubit gates grow (rho = -0.80 to -0.92): readout error is fixed while gate error grows.
   * On FakeTorino, ZNE's share *rises* with two-qubit gates (rho = +0.82 / +0.59). On 2-6 gate circuits it often does nothing or makes things worse, because extrapolation amplifies shot noise more than it removes gate noise. That matches the ibm_fez result for the original 2-CX model.
   * TREX + ZNE is the most robust: median bias reduction of 49-70%, with its 95% CI clearly below raw for 12/21 (Versicolor–Virginica) and 18/21 (Setosa–Versicolor) architectures on FakeTorino, and 21/21 under Aer.

5. **Hardware check on ibm_marrakesh (4 Dec, Versicolor–Virginica, fold 1, 20 samples, 1000 shots, ~36 s QPU per run).**

| run | physical qubits | executed 2q (factor 1 / 3 / 5) | ideal acc. | raw acc. | raw D_prob | signal kept (factor 1 / 3 / 5) | TREX | ZNE linear | TREX + ZNE |
|---|---|---|---|---|---|---|---|---|---|
| q2 angle linear | 56-43 | 2 / 6 / 10 | 0.95 | 0.95 | 0.017 | 0.97 / 0.95 / 0.92 | 0.012 (-30%) | 0.013 (-23%) | **0.009 (-50%)** |
| q4 zz full, run 1 | 73-72-71-70 | 66 / 189 / 318 | 0.90 | 0.70 | 0.187 | 0.10 / 0.04 / -0.01 | invalid | 0.180 (-3%) | invalid |
| **q4 zz full, run 2** (qubit 73 excluded) | 87-97-107-108 | 66 / 189 / 318 | 0.90 | **0.90** | **0.081** | 0.63 / 0.34 / 0.15 | 0.075 (-8%) | 0.057 (-29%) | 0.053 (-35%) |

   * "Signal kept" = least-squares slope through the origin of measured <Z> on ideal <Z> (1 = no attenuation), averaged over plain and X-flipped circuits, as in `src/metrics.signal_attenuation`. (An earlier version of this table fitted the slope with an intercept for the two q4 rows, giving 0.15 / 0.09 / 0.07 and 0.65 / 0.40 / 0.22; the intercept absorbs the readout bias of faulty qubit 73, so the through-origin values are the consistent ones.)
   * **The small model** behaves as on FakeTorino (D_prob 0.017 vs 0.016 predicted). Readout is a large share of its error, so TREX pays off, and here ZNE helps too.
   * **Run 1 of q4 zz full was a bad-qubit artefact.** Qubit 73 read "1" about 72% of the time whatever was prepared, despite a listed readout error of 0.35%, and the data qubit 70 had T2 = 18 µs. Signal was lost at factor 1 and barely changed with folding, so ZNE could not help. Its TREX was also invalid: routing SWAPs moved the readout to qubit 70 while the gate-free calibration circuit was read on 73. That exposed a pipeline bug, now fixed (`backends.align_calibration` calibrates every physical readout qubit and the analysis applies the matching one). `run_mitigation.py --exclude-qubits` lets a run avoid a qubit seen misbehaving.
   * **Run 2 (same circuits, healthy qubits): the TA's point, measured on hardware.** 66 two-qubit gates cost 37% of the signal at factor 1 (q2: 3%). D_prob is ~5x the q2 model's and ~2.8x FakeTorino's prediction (0.029, after the calibration fix; 0.032 before it). The predictions are mostly confident enough that accuracy survives (0.90; 2 predictions changed, one each way).
   * **Mitigation shifts with gate count, as the simulator sweep predicted.** Readout is now a small part of the error (calibration <Z> 0.975), so TREX removes only 8%. Gate noise dominates and scales with folding, so ZNE removes 29% (Richardson 43%, wider CI) and TREX + ZNE 35%. Even mitigated, the error (0.053) is 3x the unmitigated q2 model's.
   * Caveats: one fold, 20 samples, one device and one time of day. Run 1 vs run 2 shows that the choice of qubits can matter as much as the architecture.
   * The FakeTorino sweep was re-run with the calibration fix. 4 routed architectures per task changed by at most 0.004 in D_prob, and the conclusions above are unchanged.

Outputs in `results/<task>/architectures/`: `summary.csv`, `analysis.csv`, `correlations.csv`, `fold_metrics.csv`, `training_log.csv`, `probabilities.csv`, `feature_reach.csv`, `mitigation_summary.csv`, `mitigation_per_sample.csv`, `mitigation_circuits.csv`, and `fold_data/<arch>/fold_k.npz`, which `run_mitigation.py --arch` can use. Figures: `results/figures/arch_*.png`.

## Raw-feature experiment: 7-8 qubits, all 4 Iris features, no PCA (professor's feedback, 5 Dec)

**Feasibility.**
* *Truly* raw (unscaled) features do not work with this encoding. The circuits use a = pi (tanh(x) + 1) / 2, and on the measurements in cm (0.1-7.9) tanh saturates: sepal length, sepal width and petal length map to angles between 2.77 and 3.14 (≈ pi) for **every** flower, so they carry almost no information. "Raw" here therefore means the 4 original measurements, each standardised with the training fold's mean and std (no PCA, no rotation, no information mixed between features). This is the existing pipeline with only the PCA step removed (`iter_folds(..., features="raw")`).
* **8 qubits from 4 features:** qubit q encodes feature q mod 4, so x0 x1 x2 x3 x0 x1 x2 x3 (`feature_columns`, `tile_features`). Encoding a feature on two qubits is not a copy: the model becomes a Fourier series with frequencies up to 2 in that feature instead of 1, so it is more expressive (Schuld, Sweke, Meyer, PRA 103, 032430, 2021). `--qubits 7` also works (x3 encoded once).
* **Cost:** 32 parameters on 8 qubits. Training takes 1-8 min per architecture (batched NumPy, ~6 ms per loss evaluation; COBYLA budget raised to 3000, 3 restarts). 8-qubit circuits route to 14 (linear), 79-116 (circular) and 218-358 (full) two-qubit gates on FakeTorino.
* **Design:** 4-qubit raw models run exactly the same circuits as the 4-qubit PCA models, so **raw vs PCA** is a clean paired test (same folds, same circuit, only the input changes). 8-qubit models then add qubits on the same inputs. 18 architectures per task.

**Results, Versicolor vs Virginica** (5-fold CV, 100 test samples; McNemar vs the original q2 PCA model, Holm over 18; `analysis.csv` in `architectures_raw/`):

| model | CX | features reaching readout | ideal acc. | log-loss | gained / lost vs original | Holm p | vs PCA twin (acc., gained / lost) | FakeTorino 2q | attenuation (FakeTorino) |
|---|---|---|---|---|---|---|---|---|---|
| original (q2 angle linear, PCA) | 2 | 2/2 | 0.84 | 0.29 | - | - | - | 2 | 0.03 |
| raw q4 angle linear | 6 | 2/4 (sepal only) | 0.71 | 0.59 | 3 / 16 | 0.07 | 0.84, 3 / 16 (Holm p = 0.03) | 6 | 0.01 |
| raw q4 angle circular | 8 | 4/4 | 0.92 | 0.40 | 10 / 2 | 0.39 | 0.82, **12 / 2** (Holm p = 0.08) | 32 | 0.14 |
| raw q4 zz full | 24 | 4/4 | 0.80 | 0.52 | 7 / 11 | 1.0 | 0.93, 1 / 14 (Holm p = 0.008) | 60 | 0.17 |
| raw q8 angle circular | 16 | 4/4 | 0.93 | 0.38 | 11 / 2 | 0.27 | - | 79 | 0.27 |
| **raw q8 z circular** | 16 | 4/4 | **0.94** | 0.38 | **10 / 0** | **0.033** | - | 79 | 0.26 |
| raw q8 zz full | 112 | 4/4 | 0.84 | 0.48 | 10 / 10 | 1.0 | - | 358 | **0.80** |
| logistic regression | | | 0.89 | 0.24 | | | | | |

1. **Raw features only help if they reach the readout.** With linear entanglement at depth 2 only qubits 0 and 1 reach the measured qubit (light cone, see above). With raw inputs those are **sepal length and sepal width, the two weakest features**, so raw linear models drop to 0.70-0.71 (PCA puts the useful information into PC1 and PC2, which do reach it). Significantly worse than their PCA twins.
2. **Raw + circular entanglement gives the best models of the project.** q8 z circular reaches 0.94 (10 samples gained, 0 lost vs the original), the **first architecture that is significant after Holm correction** (p = 0.033). Raw circular models (0.90-0.94) beat logistic regression (0.89) and the best PCA model (q4 zz full, 0.93) with 16 instead of 24 CX, and are better calibrated (log-loss 0.34-0.40 vs 0.38-0.43). Caveat as before: this is the best of 39 configurations on the same folds, so the ranking is exploratory; confirming it needs nested CV or new data.
3. **Full entanglement underperforms with raw features** (0.73-0.80), although every feature reaches the readout and most folds converged. q4 zz full falls from 0.93 (PCA) to 0.80 (raw). We have no tested explanation. One hypothesis: the PCA inputs are uncorrelated, while the raw ones are strongly correlated (petal length vs width r = 0.82, sepal vs petal length r = 0.83 on these two classes), and the heavily entangling circuits may suit uncorrelated inputs better.
4. **8 qubits vs 4 qubits (same inputs): no significant gain.** Best case z circular, 0.94 vs 0.90 (4 gained, 0 lost, p = 0.13). zz circular gets significantly *worse* (0.79 vs 0.91, p = 0.012), and its 8-qubit training never converged within 3000 evaluations: 32 parameters are harder to optimise. Doubling the qubits mostly adds gates.
5. **More CX means more noise, now over two orders of magnitude.** Attenuation vs executed two-qubit gates on FakeTorino: rho = 0.97 (Versicolor-Virginica) and 0.95 (Setosa-Versicolor), p < 1e-9. q8 zz full executes 358 two-qubit gates and loses **80% of the signal**. Its ideal accuracy survives the noise only because the predictions keep their sign.
6. **Mitigation stops working at this size.** TREX + ZNE removes 44-62% of the bias on the 4-qubit circular models (32-52 two-qubit gates), 27-32% on the 8-qubit circular ones (79-116), and 4-5% on q8 zz full (358): folding it to 1074 and 1790 gates leaves almost no signal to extrapolate from. TREX alone removes 20-45% at 6-28 gates but at most 21% at 32 gates or more, as in the PCA sweep.

**Setosa vs Versicolor:** raw features cost a little where the light cone or full entanglement limits the model (0.90-0.94 vs 1.00 with PCA). Raw q8 angle circular and q8 zz full reach 1.00, and the noise trend is the same.

**Hardware: q8 z circular on ibm_fez (5 Dec, fold 1, 20 samples, 1000 shots, 35 s QPU, job `dc9sq9o6hquc73a6k0m0`).** Chain 124-123-136-143-144-145-146-147; routing also used qubits 125-127 in some circuits, but the readout stayed on 124 in all of them (TREX calibration <Z> = 0.995).

| | executed 2q (factor 1 / 3 / 5) | signal kept (factor 1 / 3 / 5) | ideal acc. | raw acc. | raw D_prob | TREX | ZNE linear | TREX + ZNE |
|---|---|---|---|---|---|---|---|---|
| ibm_fez | 52 / 135 / 227 | 0.78 / 0.60 / 0.43 | 0.95 | 0.95 | 0.062 | 0.058 (-6%) | 0.048 (-23%) | **0.042 (-33%)** |
| FakeTorino prediction | 79 / 207 / 335 | | 0.95 | 0.95 | 0.061 | 0.058 (-5%) | 0.045 (-26%) | 0.043 (-29%) |

* **The first 8-qubit hardware run matches the simulator prediction closely:** raw D_prob 0.062 vs 0.061 predicted, and every mitigated value within 0.004. ibm_fez needed fewer two-qubit gates (52, native CZ) than FakeTorino (79).
* **Accuracy survives** (0.95 raw, the same as ideal). TREX and TREX + ZNE reach 1.00 because they move one sample that sits near p = 0.5 across the threshold. Treat that as chance at 20 samples, not a real gain.
* **Mitigation pattern as predicted for a gate-dominated circuit:** readout is a small part of the error (calibration 0.995), so TREX removes only 6%; the error grows with folding (signal 0.78 -> 0.43), so ZNE removes 23% and TREX + ZNE 33%. Compare the 2-CX q2 model on ibm_marrakesh: TREX -30%, TREX + ZNE -50%, raw D_prob 0.017.
* With 52 two-qubit gates it lost 22% of the signal, less than q4 zz full on ibm_marrakesh (66 gates, 37%), consistent with the gate-count trend across devices.

Outputs: `results/<task>/architectures_raw/` (same files as the PCA sweep; `analysis.csv` adds `acc_ideal_pca`, `gained_vs_pca`, `lost_vs_pca`, `mcnemar_p_vs_pca(_holm)`). Figures: `arch_raw_accuracy_vs_cx.png`, `arch_raw_noise_vs_2q.png`, `arch_raw_mitigation_vs_2q.png`.

## Outputs (`results/<task>/`)

| File | Content |
|---|---|
| `fold_metrics.csv`, `model_summary.csv` | baselines and QNN, per fold and as mean/std |
| `ideal_probabilities.csv`, `training_log.csv` | per-sample probabilities; loss before/after training, evaluations, time |
| `noisy_results.csv`, `noise_comparison.csv`, `noisy_probabilities.csv` | noise study, including D_prob |
| `transpiled_ops.csv` | gates executed. `sx` must appear, otherwise 1-qubit noise is not applied |
| `depth_ablation*.csv` | depth study |
| `mitigation/<run>/` | config (backend, qubits, job id, times), counts, per-sample and summary tables, figure |

## Final report

`final_report/final_report.pdf` (IEEE format, 9 pages) is built from `final_report/final_report.tex`:

```bash
cd final_report && TEXINPUTS=./ieeetran: pdflatex final_report.tex && TEXINPUTS=./ieeetran: pdflatex final_report.tex
```

`IEEEtran.cls` (v1.8b, from CTAN) is included in `final_report/ieeetran/`. The figures are in `final_report/figures/`: copies of `results/figures/` plus `hardware_summary.png`, made by `python final_report/make_report_figures.py`. The circuit diagrams are in `final_report/circuits/`: `architectures_overview.tex` (the family, Fig. 1) and exact circuits of the three hardware models, made by `python final_report/circuits/draw_circuits.py`. Run both scripts from the repository root.

### Presentation slides

The final presentation (19 slides with speaker notes, built from the report and its figures) is at
https://claude.ai/artifact/14oLrNcnem4b19xLnw7JUr. It can be downloaded there as PowerPoint or PDF.

## NumPy cross-check and preview numbers

`python tools/numpy_crosscheck.py` (2-qubit original model only) re-implements the circuit, the approximate noise model, TREX and ZNE in plain NumPy. It needs no Qiskit.

Its ideal statevector reproduces the Week-2 Qiskit training: identical parameters to 1e-11 on fold 5, and losses within 1e-4 on the other folds, where COBYLA ends at different points of a very flat loss surface.

Its outputs in `results/numpy_preview/` are **preview numbers only**. The final numbers come from the Qiskit scripts above.

## Status

- [x] Binary Iris pipeline, leakage-free 5-fold CV, LR and RBF-SVM baselines
- [x] QNN trained on the ideal simulator; untrained control; training log
- [x] Noisy simulation with an explicit gate basis, noise sweep, asymmetric readout, D_prob
- [x] Circuit-depth ablation
- [x] Harder task (Versicolor vs Virginica)
- [x] TREX and ZNE implemented and unit-tested; runs on Aer and fake backends
- [x] Real IBM hardware run (`run_mitigation.py --backend ibm:...`): ibm_fez, 29 Nov
- [x] Cross-check with IBM's built-in resilience options: ibm_kingston, 29 Nov; repeated with a class-balanced subset on 5 Dec (the 29 Nov subset was all class 0)
- [x] Architecture sweep: qubits x feature map x entanglement, with accuracy, noise and mitigation against two-qubit gate count
- [x] Hardware run for 2 architectures on ibm_marrakesh, 4 Dec (q4 zz full repeated avoiding a faulty qubit; first run kept as evidence of the calibration bug)
- [x] Raw-feature experiment (4 features, no PCA, 4 and 8 qubits) with noise and mitigation on Aer / FakeTorino, 5 Dec
- [x] Hardware run of the best 8-qubit raw model (q8 z circular) on ibm_fez, 5 Dec
- [ ] Final comparison and report

## References

1. K. Temme, S. Bravyi, J. M. Gambetta, "Error mitigation for short-depth quantum circuits," *Phys. Rev. Lett.* 119, 180509 (2017).
2. A. Kandala et al., "Error mitigation extends the computational reach of a noisy quantum processor," *Nature* 567, 491-495 (2019).
3. E. van den Berg, Z. K. Minev, K. Temme, "Model-free readout-error mitigation for quantum expectation values," *Phys. Rev. A* 105, 032620 (2022).
