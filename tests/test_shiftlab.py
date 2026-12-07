"""Tests for the data split, the shift generator, drift detection and the models."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from shiftlab import (
    FEATURES,
    SHIFT_A,
    apply_shift,
    build_models,
    drift_report,
    load_split,
    population_stability_index,
    range_violations,
)


@pytest.fixture(scope="module")
def split():
    return load_split()


def test_split_is_stratified_and_reproducible(split):
    assert split.X_train.shape == (142, 13)
    assert split.X_test.shape == (36, 13)
    assert split.y_test.value_counts().to_dict() == {1: 14, 0: 12, 2: 10}
    again = load_split()
    pd.testing.assert_frame_equal(split.X_test, again.X_test)


def test_shift_moves_only_the_named_features_by_the_right_amount(split):
    shifted = apply_shift(split.X_test, split.X_train, SHIFT_A)
    sd = split.X_train.std(ddof=0)
    delta = (shifted - split.X_test).mean()
    for f in FEATURES:
        expected = SHIFT_A.get(f, 0.0) * sd[f]
        assert delta[f] == pytest.approx(expected)


def test_severity_zero_is_identity_and_input_is_not_mutated(split):
    before = split.X_test.copy()
    out = apply_shift(split.X_test, split.X_train, SHIFT_A, severity=0.0)
    pd.testing.assert_frame_equal(out, before)
    pd.testing.assert_frame_equal(split.X_test, before)


def test_unknown_feature_is_rejected(split):
    with pytest.raises(KeyError):
        apply_shift(split.X_test, split.X_train, {"not_a_feature": 1.0})


def test_psi_is_near_zero_for_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 5000), rng.normal(0, 1, 5000)
    assert population_stability_index(a, b) < 0.02
    assert population_stability_index(a, b + 2) > 1.0


def test_drift_report_flags_exactly_the_shifted_features(split):
    shifted = apply_shift(split.X_test, split.X_train, SHIFT_A)
    flagged = set(drift_report(split.X_train, shifted).query("drift").index)
    assert flagged == set(SHIFT_A)


def test_drift_report_stays_quiet_on_clean_data(split):
    assert not drift_report(split.X_train, split.X_test)["drift"].any()


def test_range_check_catches_physically_impossible_values(split):
    shifted = apply_shift(split.X_test, split.X_train, SHIFT_A)
    viol = range_violations(split.X_train, shifted)
    assert viol.loc["flavanoids", "negative"] > 0
    assert range_violations(split.X_train, split.X_test)["negative"].sum() == 0


def test_scaler_is_fit_on_training_data_only(split):
    model = build_models()["Logistic regression"].fit(split.X_train, split.y_train)
    scaler = model.named_steps["standardscaler"]
    np.testing.assert_allclose(scaler.mean_, split.X_train.mean().to_numpy())


def test_reproduces_the_reported_accuracies(split):
    """Guards the numbers quoted in the README against silent drift."""
    shifted = apply_shift(split.X_test, split.X_train, SHIFT_A)
    expected = {"Logistic regression": (0.972, 0.972), "Gaussian naive Bayes": (0.972, 0.861),
                "SVM (RBF)": (0.972, 0.861), "Random forest": (1.000, 0.944)}
    for name, (clean, shift) in expected.items():
        m = build_models()[name].fit(split.X_train, split.y_train)
        assert (m.predict(split.X_test) == split.y_test).mean() == pytest.approx(clean, abs=1e-3)
        assert (m.predict(shifted) == split.y_test).mean() == pytest.approx(shift, abs=1e-3)
