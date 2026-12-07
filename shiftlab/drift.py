"""Label-free drift detection: compare a new batch of features against training data.

In production the labels for new data arrive late, if at all. These checks need
only the features, so they can raise an alert before accuracy is measurable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI between a reference sample and a new sample, using reference quantile bins.

    Rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 major shift.
    Bin edges are open-ended so values outside the training range are counted
    rather than dropped, which is exactly where shifted data tends to land.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    eps = 1e-4  # avoids log(0) for empty bins
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(
    reference: pd.DataFrame,
    batch: pd.DataFrame,
    alpha: float = 0.05,
    psi_bins: int = 5,
) -> pd.DataFrame:
    """Per-feature drift table: standardised mean shift, KS test and PSI.

    A feature is flagged when the two-sample KS test rejects at `alpha` after a
    Bonferroni correction for the number of features tested. PSI is reported
    alongside as an effect size; with small batches it is noisy, so it does not
    drive the flag (see the notebook's false-alarm check).
    """
    alpha_corrected = alpha / len(reference.columns)
    sd = reference.std(ddof=0).replace(0, np.nan)
    rows = []
    for col in reference.columns:
        ks = ks_2samp(reference[col], batch[col])
        rows.append({
            "feature": col,
            "mean_shift_sd": (batch[col].mean() - reference[col].mean()) / sd[col],
            "ks_stat": ks.statistic,
            "ks_p": ks.pvalue,
            "psi": population_stability_index(reference[col], batch[col], bins=psi_bins),
        })
    out = pd.DataFrame(rows).set_index("feature")
    out["drift"] = out["ks_p"] < alpha_corrected
    return out.sort_values("ks_stat", ascending=False)


def range_violations(reference: pd.DataFrame, batch: pd.DataFrame) -> pd.DataFrame:
    """Simple schema check: values a feature cannot physically take.

    Every Wine measurement is a concentration, ratio or intensity, so none can be
    negative. Rows outside [min, max] of the training data are counted too: they
    are not errors, but the model has never seen that region.
    """
    lo, hi = reference.min(), reference.max()
    out = pd.DataFrame({
        "negative": (batch < 0).sum(),
        "below_train_min": (batch < lo).sum(),
        "above_train_max": (batch > hi).sum(),
    })
    return out[(out > 0).any(axis=1)]
