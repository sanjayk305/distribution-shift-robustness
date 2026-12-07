# When the Data Moves: Classifier Robustness Under Distribution Shift

[![CI](https://github.com/sanjayk305/distribution-shift-robustness/actions/workflows/ci.yml/badge.svg)](https://github.com/sanjayk305/distribution-shift-robustness/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

A model that scores 97% in testing can quietly fail in production when its input data drifts. This project measures **how five classifiers degrade when five input features shift**, explains each failure through the model's inductive bias, and shows that a cheap, **label-free drift check catches the shift well before accuracy collapses**.

Fully reproducible from public data ([UCI Wine](https://archive.ics.uci.edu/dataset/109/wine), loaded via scikit-learn). There's nothing to download, and one command regenerates every number and figure.

<p align="center"><img src="figures/severity_sweep.png" width="80%" alt="Accuracy of five models as shift severity grows, with drift-alert rate below"></p>

---

## Key findings

| | Logistic regression | MLP | Random forest | SVM (RBF) | Gaussian NB |
|---|---|---|---|---|---|
| Clean test accuracy (one split) | 0.972 | 0.944 | **1.000** | 0.972 | 0.972 |
| Shifted test accuracy (one split) | **0.972** | 0.861 | 0.944 | 0.861 | 0.861 |
| Shifted accuracy, **mean of 50 splits** | **0.909** | 0.879 | 0.808 | 0.813 | 0.723 |
| At 3× the shift (50 splits) | 0.643 | 0.584 | **0.655** | 0.389 | 0.389 |

1. **One small test set can mislead.** On the single 36-row split the random forest looked most robust. Averaged over 50 splits it's mid-table, and **logistic regression is the most robust model**. Every bootstrap interval on the single split overlaps, so that ranking was noise.
2. **The inductive bias predicts how a model fails.** SVM and naive Bayes collapse to the majority-class rate (0.39) once the data leaves the training region. Kernel similarities and Gaussian likelihoods go to zero everywhere, so both models default to one class. Random forests **plateau** (~0.66) because trees can't extrapolate. Linear and MLP models degrade gradually.
3. **Proline is the feature most models lean on.** Shifting it alone costs the forest 8 points. Naive Bayes is the exception and is hurt most by flavanoids.
4. **Watch the inputs, not just the accuracy.** A per-feature Kolmogorov-Smirnov check flags **exactly the five shifted features** on the real shift, raises an alert on **100% of batches at half the shift** (when accuracy has only dropped 2–6 points), and false-alarms on about **1% of clean batches**. A simple range check also catches **negative concentrations** in the shifted data, which are physically impossible.

<p align="center"><img src="figures/feature_sensitivity.png" width="75%" alt="Heatmap of accuracy lost per model when each feature is shifted alone"></p>

---

## The drift check

```python
from shiftlab import load_split, apply_shift, SHIFT_A, drift_report, range_violations

split = load_split()
new_batch = apply_shift(split.X_test, split.X_train, SHIFT_A)   # pretend this arrived in production

drift_report(split.X_train, new_batch)      # per-feature KS test + PSI, Bonferroni-corrected flag
range_violations(split.X_train, new_batch)  # impossible values / outside the training range
```

```text
                   mean_shift_sd  ks_stat      ks_p    psi  drift
ash                        1.531    0.658  1.60e-12  2.934   True
proline                   -1.378    0.653  2.81e-12  1.216   True
proanthocyanins            1.420    0.614  1.00e-10  2.778   True
alcalinity_of_ash          1.309    0.601  2.69e-10  2.601   True
flavanoids                -1.271    0.410  7.66e-05  1.085   True
alcohol                    0.180    0.212  1.29e-01  0.061  False
...
```

PSI is reported as an effect size, but the alert is driven by the KS test: with 36-row batches, 10-bin PSI raised alarms on most *clean* features, so it wasn't trustworthy as a decision rule at this batch size.

---

## How the shift is built

The shifted test set moves five discriminative features by **±1.5 training standard deviations** and leaves every label unchanged:

| Feature | ash | alcalinity of ash | flavanoids | proanthocyanins | proline |
|---|---|---|---|---|---|
| Shift | +1.5 SD | +1.5 SD | −1.5 SD | +1.5 SD | −1.5 SD |

`apply_shift(..., severity=s)` scales the whole shift, which drives the sweep from 0× to 3×.

<p align="center"><img src="figures/feature_shift.png" width="95%" alt="Histograms of the five shifted features, training vs shifted test"></p>

---

## Run it

```bash
git clone https://github.com/sanjayk305/distribution-shift-robustness.git
cd distribution-shift-robustness
pip install -e ".[dev]"

pytest                                # 10 tests, including a guard on the reported numbers
python scripts/run_experiments.py     # all tables → results/, all figures → figures/  (~1 min)
jupyter notebook notebooks/distribution_shift_analysis.ipynb
```

## Repository layout

```
shiftlab/
  data.py            stratified split + reproducible shift generator
  models.py          five classifiers as pipelines (scaler fit on training data only)
  drift.py           label-free drift detection: KS test, PSI, range checks
  experiments.py     clean-vs-shifted with bootstrap CIs, severity sweep, feature sensitivity, detection power
scripts/run_experiments.py   regenerates results/ and figures/
notebooks/                   the full written analysis
results/                     every number in this README, as CSV
tests/                       unit tests for data, shifts, drift detection and leakage
```

## Methods in brief

- **Models:** logistic regression, Gaussian naive Bayes, RBF SVM, random forest (100 trees), MLP (32-16). All share one standardised input representation, with the scaler fit on training data only. A test checks this.
- **Uncertainty:** bootstrap 95% intervals on the single split, and all sensitivity results averaged over 50 stratified train/test splits.
- **Drift detection:** two-sample KS per feature at α = 0.05 / 13 (Bonferroni). Power and false-alarm rate are measured over 100 splits.
- **Stress test:** a perturbation aimed at the linear model's boundary (proline × 0.3, flavanoids + 1.0) takes logistic regression from 0.97 to 0.89. The other models drop about as much, so it mainly tests reliance on proline.

---

Built by **Sanjay Krishnan** ([LinkedIn](https://www.linkedin.com/in/sanjay-krishnan-0613b944a/) · [GitHub](https://github.com/sanjayk305)), extending coursework from the MSc Data Science & AI at Queen's University Belfast. MIT licensed.
