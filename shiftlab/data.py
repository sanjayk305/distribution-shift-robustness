"""Data loading and reproducible covariate shifts for the UCI Wine dataset."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

SEED = 42
FEATURES: list[str] = list(load_wine().feature_names)

# The shifted evaluation set: five discriminative features moved by 1.5 training
# standard deviations. Sign = direction of the shift.
SHIFT_A: dict[str, float] = {
    "ash": +1.5,
    "alcalinity_of_ash": +1.5,
    "flavanoids": -1.5,
    "proanthocyanins": +1.5,
    "proline": -1.5,
}


@dataclass(frozen=True)
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_split(test_size: float = 0.2, seed: int = SEED) -> Split:
    """Stratified train/test split of UCI Wine (178 samples, 13 features, 3 cultivars)."""
    X, y = load_wine(return_X_y=True, as_frame=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    return Split(X_tr, X_te, y_tr, y_te)


def apply_shift(
    X: pd.DataFrame,
    reference: pd.DataFrame,
    shift: dict[str, float],
    severity: float = 1.0,
) -> pd.DataFrame:
    """Add `severity * k * std_ref` to each feature in `shift`, where k is its entry.

    Standard deviations come from `reference` (the training data), so the shift is
    expressed in units the model actually saw. severity=1.0 reproduces `shift`
    exactly; severity=0.0 returns an unchanged copy.
    """
    unknown = set(shift) - set(X.columns)
    if unknown:
        raise KeyError(f"features not in data: {sorted(unknown)}")
    out = X.copy()
    sd = reference.std(ddof=0)
    for feature, k in shift.items():
        out[feature] = out[feature] + severity * k * sd[feature]
    return out
