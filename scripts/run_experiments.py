"""Run every experiment, save the result tables to results/ and the figures to figures/.

    python scripts/run_experiments.py            # ~1 minute on a laptop
"""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from shiftlab.data import SHIFT_A, apply_shift, load_split  # noqa: E402
from shiftlab.experiments import (  # noqa: E402
    clean_vs_shifted,
    detection_power,
    feature_sensitivity,
    severity_sweep,
    stress_test,
)

warnings.filterwarnings("ignore", category=UserWarning)
ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"

# Validated categorical palette (fixed order) + text inks. Lines also carry a
# marker shape and a direct label, so identity never depends on colour alone.
MODELS = ["Logistic regression", "MLP", "Random forest", "SVM (RBF)", "Gaussian naive Bayes"]
COLORS = dict(zip(MODELS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"], strict=True))
MARKERS = dict(zip(MODELS, ["o", "s", "^", "D", "v"], strict=True))
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def label_line_ends(ax, x_end: float, ends: dict[str, float], min_gap: float) -> None:
    """Direct labels at the right edge, nudged apart so they never collide."""
    placed: list[float] = []
    for name, y in sorted(ends.items(), key=lambda kv: kv[1]):
        y_lab = max([y] + [p + min_gap for p in placed])
        placed.append(y_lab)
        ax.annotate(name, xy=(x_end, y), xytext=(x_end + 0.08, y_lab), color=TEXT,
                    fontsize=9.5, va="center",
                    arrowprops=dict(arrowstyle="-", color=GRID, lw=0.8) if abs(y_lab - y) > 1e-9 else None)


def fig_severity(sweep: pd.DataFrame, power: pd.DataFrame) -> None:
    mean = sweep.groupby(["model", "severity"]).accuracy.mean().unstack(0)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(8.6, 6.4), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.1], "hspace": 0.12})
    for name in MODELS:
        ax.plot(mean.index, mean[name], color=COLORS[name], lw=2, marker=MARKERS[name],
                markersize=5, markeredgecolor="white", markeredgewidth=1)
    label_line_ends(ax, mean.index.max(), mean.iloc[-1].to_dict(), min_gap=0.035)
    ax.axvline(1.0, color=MUTED, lw=1, ls=":")
    ax.text(1.03, 1.005, "the shifted test set (1.5 SD)", color=MUTED, fontsize=9, va="bottom")
    ax.axhline(71 / 178, color=GRID, lw=1)
    ax.text(0.02, 71 / 178 + 0.01, "always predict the largest class", color=MUTED, fontsize=8.5)
    ax.set_ylabel("Test accuracy (mean of 50 splits)", color=TEXT)
    ax.set_ylim(0.3, 1.04)
    ax.set_title("Accuracy as the covariate shift grows", color=TEXT, loc="left", fontsize=13, pad=12)
    style_axes(ax)

    p = power.groupby("severity").any_alert.mean()
    ax2.plot(p.index, p.values, color="#6a4ce2", lw=2, marker="o", markersize=5,
             markeredgecolor="white")
    ax2.set_ylim(-0.05, 1.1)
    ax2.set_yticks([0, 0.5, 1])
    ax2.set_yticklabels(["0%", "50%", "100%"])
    ax2.set_ylabel("Drift alert\nraised", color=TEXT)
    ax2.set_xlabel("Shift severity (1.0 = the shifted test set)", color=TEXT)
    ax2.axvline(1.0, color=MUTED, lw=1, ls=":")
    style_axes(ax2)
    ax2.set_xlim(-0.05, 3.55)
    ax2.set_xticks(np.arange(0, 3.01, 0.5))
    fig.savefig(FIGURES / "severity_sweep.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_sensitivity(sens: pd.DataFrame) -> None:
    table = sens.groupby(["model", "feature"]).drop.mean().unstack().loc[MODELS] * 100
    features = ["proline", "flavanoids", "ash", "alcalinity_of_ash", "proanthocyanins"]
    table = table[features]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    # Sequential: one hue, light to dark, for "accuracy points lost".
    im = ax.imshow(table.clip(lower=0).values, cmap="Blues", vmin=0, vmax=10, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.values[i, j]
            ax.text(j, i, f"{v:.1f}",
                    ha="center", va="center", fontsize=10,
                    color="white" if v > 6 else TEXT)
    ax.set_xticks(range(len(features)), [f.replace("_", " ") for f in features], color=TEXT)
    ax.set_yticks(range(len(MODELS)), MODELS, color=TEXT)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Accuracy points lost when one feature shifts by 1.5 SD (mean of 50 splits)",
                 color=TEXT, loc="left", fontsize=12, pad=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=MUTED, labelsize=9)
    fig.savefig(FIGURES / "feature_sensitivity.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_feature_shift() -> None:
    split = load_split()
    shifted = apply_shift(split.X_test, split.X_train, SHIFT_A)
    feats = list(SHIFT_A)
    fig, axes = plt.subplots(1, len(feats), figsize=(13, 2.9))
    for ax, f in zip(axes, feats, strict=True):
        bins = np.histogram_bin_edges(pd.concat([split.X_train[f], shifted[f]]), bins=14)
        ax.hist(split.X_train[f], bins=bins, color="#a9cbf2", density=True,
                label="training (142)", edgecolor="white", linewidth=1)
        ax.hist(shifted[f], bins=bins, color="#f47230", density=True, histtype="step",
                label="shifted test (36)", linewidth=2)
        ax.set_title(f.replace("_", " "), color=TEXT, fontsize=11)
        ax.set_yticks([])
        style_axes(ax)
        ax.yaxis.grid(False)
        ax.spines["left"].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    fig.suptitle("The five features that move: training data vs the shifted test set",
                 color=TEXT, x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_shift.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)

    print("1/5 clean vs shifted ...")
    cvs = clean_vs_shifted()
    cvs.round(4).to_csv(RESULTS / "clean_vs_shifted.csv", index=False)

    print("2/5 severity sweep (50 splits) ...")
    sweep = severity_sweep()
    sweep.groupby(["model", "severity"]).accuracy.agg(["mean", "std"]).round(4).to_csv(
        RESULTS / "severity_sweep.csv")

    print("3/5 single-feature sensitivity ...")
    sens = feature_sensitivity()
    (sens.groupby(["model", "feature"]).drop.mean().unstack() * 100).round(2).to_csv(
        RESULTS / "feature_sensitivity.csv")

    print("4/5 drift detection power ...")
    power = detection_power(severities=np.linspace(0, 3, 13))
    power.groupby("severity")[["power", "false_alarm", "any_alert"]].mean().round(4).to_csv(
        RESULTS / "drift_detection.csv")

    print("5/5 targeted stress test ...")
    pd.Series(stress_test(), name="accuracy").round(4).to_csv(RESULTS / "stress_test.csv")

    fig_severity(sweep, power)
    fig_sensitivity(sens)
    fig_feature_shift()
    print(f"done: tables in {RESULTS.relative_to(ROOT)}/, figures in {FIGURES.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
