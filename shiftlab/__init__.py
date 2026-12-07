"""shiftlab: measure how classifiers degrade under covariate shift, and detect the shift before labels arrive."""
from shiftlab.data import FEATURES, SHIFT_A, apply_shift, load_split
from shiftlab.drift import drift_report, population_stability_index, range_violations
from shiftlab.models import build_models

__all__ = ["FEATURES", "SHIFT_A", "apply_shift", "load_split", "drift_report",
           "population_stability_index", "range_violations", "build_models"]
