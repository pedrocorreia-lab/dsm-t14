"""Figures for the M8 progress report, built from the MVE runs (results/runs, configs/archive/mve_all.yaml).

    .\\.venv\\Scripts\\python.exe -m paper.m8_report.make_figures

Writes paper/m8_report/fig_accuracy.pdf and paper/m8_report/fig_structure.pdf.
Run experiments.run_experiments with experiments/configs/archive/mve_all.yaml and
experiments.analyze --out results/archive/mve_all first.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / "results" / "runs"
METRICS = REPO / "results" / "archive" / "mve_all" / "tables" / "metrics_per_run.csv"
OUT = Path(__file__).resolve().parent

STREAM, SEEDS, W = "sea_abrupt", [1, 2, 3, 4, 5], 500
RESPONSES = ["R0", "R1", "R2", "R3", "R4"]

# Reference palette (dataviz skill, light mode): slot 1 blue, slot 2 orange; text in greys.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e3dd"

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
})


def _run(variant: str, trigger: str, seed: int) -> tuple[pd.DataFrame, dict]:
    d = RUNS / f"{STREAM}__s{seed}__{variant}__{trigger}"
    if not (d / "per_sample.csv").is_file():
        raise FileNotFoundError(f"missing run {d}; run configs/archive/mve_all.yaml first")
    return (pd.read_csv(d / "per_sample.csv"),
            json.loads((d / "summary.json").read_text(encoding="utf-8")))


def _windowed(x: np.ndarray) -> np.ndarray:
    """Mean over the last W samples (NaN until the first full window)."""
    c = np.cumsum(np.insert(x.astype(float), 0, 0.0))
    out = np.full(len(x), np.nan)
    out[W - 1:] = (c[W:] - c[:-W]) / W
    return out


def fig_accuracy() -> Path:
    """Windowed accuracy of R0 vs the windowed share of the majority class (y = 1)."""
    acc, share, alarms, drift = [], [], [], None
    for s in SEEDS:
        ps, summ = _run("R0", "adwin", s)
        acc.append(_windowed(ps["correct"].to_numpy()))
        share.append(_windowed((ps["y"] == 1).to_numpy()))
        alarms += summ["alarm_ts"]
        drift = summ["drift_points"][0]
    t = np.arange(len(acc[0]))
    acc, share = np.nanmean(acc, axis=0), np.nanmean(share, axis=0)

    fig, ax = plt.subplots(figsize=(6.7, 2.1))
    # The two curves coincide almost exactly, which is the finding: accuracy is drawn wide
    # and light underneath, the majority-class share thin and dashed on top, so both show.
    ax.plot(t, acc, color=BLUE, lw=3.2, alpha=0.55, label="Prequential accuracy, R0 (= baseline)")
    ax.plot(t, share, color=ORANGE, lw=1.0, ls=(0, (3, 1.5)),
            label="Share of the majority class (y = 1)")
    ax.axvline(drift, color=INK, lw=0.8)
    ax.text(drift + 80, 0.805, "concept drift (t = 5000)", color=INK, fontsize=7, ha="left",
            va="center")
    ax.scatter(alarms, [0.612] * len(alarms), marker="v", s=22, color=INK, zorder=5,
               linewidths=0)
    ax.text(max(alarms) + 120, 0.612, "ADWIN alarms", color=INK, fontsize=7, va="center")
    ax.set_xlim(0, len(t))
    ax.set_ylim(0.60, 0.82)
    ax.set_xlabel("Sample t")
    ax.set_ylabel(f"Mean over last {W} samples")
    ax.legend(loc="lower left", ncol=1, fontsize=7)
    fig.tight_layout(pad=0.3)
    path = OUT / "fig_accuracy.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_structure() -> Path:
    """Fate of the rules created in the 500 samples after the alarm, per response."""
    if not METRICS.is_file():
        raise FileNotFoundError(f"missing {METRICS}; run experiments.analyze --out results/archive/mve_all")
    m = pd.read_csv(METRICS)
    m = m[(m["stream"] == STREAM) & (m["variant"].isin(RESPONSES))]
    g = m.groupby("variant").mean(numeric_only=True).reindex(RESPONSES)
    same = 100 * g["frac_removed_same_step"]
    churn_after, churn_before = g["mean_churn_after_alarm"], g["mean_churn_before_alarm"].mean()

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.7, 1.9))
    x = np.arange(len(RESPONSES))
    for ax, vals, fmt, title, top in (
        (a1, same, "{:.0f}%", "(a) New rules deleted in their creation step (%)", 115),
        (a2, churn_after, "{:.0f}", "(b) Rule churn in the 500 samples after the alarm", 1300),
    ):
        ax.bar(x, vals, width=0.6, color=BLUE, linewidth=0)
        for xi, v in zip(x, vals):
            ax.text(xi, v + top * 0.02, fmt.format(v), ha="center", va="bottom", fontsize=7,
                    color=INK)
        ax.set_xticks(x, RESPONSES)
        ax.set_ylim(0, top)
        ax.set_title(title, fontsize=7.5, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    a2.axhline(churn_before, color=INK, lw=0.8, ls=(0, (3, 2)))
    # Label above all bar values (the axis goes to 1300), so it cannot collide with them.
    a2.text(-0.4, 1170, f"dashed line: churn in the 500 samples before the alarm ({churn_before:.0f})",
            ha="left", va="center", fontsize=7, color=INK)
    fig.tight_layout(pad=0.3, w_pad=1.5)
    path = OUT / "fig_structure.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


if __name__ == "__main__":
    for p in (fig_accuracy(), fig_structure()):
        print("wrote", p.relative_to(REPO))
