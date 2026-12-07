"""Experiments behind the README and notebook. Each returns a tidy DataFrame."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, recall_score

from shiftlab.data import FEATURES, SHIFT_A, apply_shift, load_split
from shiftlab.drift import drift_report
from shiftlab.models import build_models


def clean_vs_shifted(seed: int = 42, n_boot: int = 2000) -> pd.DataFrame:
    """Accuracy on the clean and shifted test sets, with bootstrap 95% intervals.

    The test set has only 36 rows, so one sample is worth 2.8 points of accuracy.
    The intervals make that uncertainty explicit.
    """
    split = load_split(seed=seed)
    X_shift = apply_shift(split.X_test, split.X_train, SHIFT_A)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(split.y_test), size=(n_boot, len(split.y_test)))
    y = split.y_test.to_numpy()
    rows = []
    for name, model in build_models(seed).items():
        model.fit(split.X_train, split.y_train)
        for label, X in (("clean", split.X_test), ("shifted", X_shift)):
            correct = model.predict(X) == y
            boot = correct[idx].mean(axis=1)
            rows.append({
                "model": name, "test_set": label, "accuracy": correct.mean(),
                "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975),
                **{f"recall_class_{c}": recall_score(y, model.predict(X), labels=[c], average="macro")
                   for c in (0, 1, 2)},
            })
    return pd.DataFrame(rows)


def severity_sweep(
    severities: np.ndarray | None = None, n_splits: int = 50
) -> pd.DataFrame:
    """Mean accuracy as the shift grows from 0 to 3x, averaged over random splits.

    Averaging over many train/test splits gives a far steadier picture than one
    36-row test set.
    """
    severities = np.linspace(0, 3, 13) if severities is None else severities
    rows = []
    for seed in range(n_splits):
        split = load_split(seed=seed)
        models = build_models(seed)
        for model in models.values():
            model.fit(split.X_train, split.y_train)
        for sev in severities:
            X = apply_shift(split.X_test, split.X_train, SHIFT_A, severity=sev)
            for name, model in models.items():
                rows.append({"seed": seed, "severity": sev, "model": name,
                             "accuracy": accuracy_score(split.y_test, model.predict(X))})
    return pd.DataFrame(rows)


def feature_sensitivity(n_splits: int = 50, magnitude: float = 1.5) -> pd.DataFrame:
    """Accuracy drop when ONE feature is shifted by `magnitude` training SDs.

    Each of the five shifted features is moved on its own, in the same direction
    as in SHIFT_A, to show which feature each model depends on most.
    """
    rows = []
    for seed in range(n_splits):
        split = load_split(seed=seed)
        models = build_models(seed)
        for model in models.values():
            model.fit(split.X_train, split.y_train)
        base = {n: accuracy_score(split.y_test, m.predict(split.X_test)) for n, m in models.items()}
        for feature, k in SHIFT_A.items():
            X = apply_shift(split.X_test, split.X_train, {feature: np.sign(k) * magnitude})
            for name, model in models.items():
                rows.append({"seed": seed, "feature": feature, "model": name,
                             "drop": base[name] - accuracy_score(split.y_test, model.predict(X))})
    return pd.DataFrame(rows)


def detection_power(
    severities: np.ndarray | None = None, n_splits: int = 100
) -> pd.DataFrame:
    """How often the label-free drift check flags the shifted features (power),
    and how often it flags an unshifted feature (false alarms)."""
    severities = np.linspace(0, 1.5, 7) if severities is None else severities
    shifted, unshifted = list(SHIFT_A), [f for f in FEATURES if f not in SHIFT_A]
    rows = []
    for seed in range(n_splits):
        split = load_split(seed=seed)
        for sev in severities:
            X = apply_shift(split.X_test, split.X_train, SHIFT_A, severity=sev)
            rep = drift_report(split.X_train, X)
            rows.append({"seed": seed, "severity": sev,
                         "power": rep.loc[shifted, "drift"].mean(),
                         "false_alarm": rep.loc[unshifted, "drift"].mean(),
                         "any_alert": bool(rep["drift"].any())})
    return pd.DataFrame(rows)


def stress_test(seed: int = 42) -> dict[str, float]:
    """Targeted perturbation aimed at logistic regression's linear boundary:
    compress proline to 30% and add 1.0 to flavanoids on the clean test set."""
    split = load_split(seed=seed)
    X = split.X_test.copy()
    X["proline"] *= 0.3
    X["flavanoids"] += 1.0
    out = {}
    for name, model in build_models(seed).items():
        m = clone(model).fit(split.X_train, split.y_train)
        out[name] = accuracy_score(split.y_test, m.predict(X))
    return out
