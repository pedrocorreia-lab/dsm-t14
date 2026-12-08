"""Figures for the paper (WS-C). Vector PDF, sized for one IEEE column (3.5 in wide, 8 pt text).

Every function takes already-loaded data, draws ONE figure, saves it and returns the path.
Nothing is shown on screen (the "Agg" backend draws straight to a file), so the functions also
work in tests and on a machine without a display.

Each variant always has the same colour AND the same line style, in every figure. The line
styles are there so the curves can still be told apart in a black-and-white print.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scikit_posthocs as sp  # noqa: E402

from src.analysis import metrics as m  # noqa: E402

COLUMN_WIDTH_IN = 3.5

# Fixed colour + line style + marker per variant (colour follows the variant, never its rank).
# The baseline is drawn in neutral grey: it is the reference, not one of the responses.
VARIANT_STYLE = {
    "baseline": {"color": "#52514e", "linestyle": ":", "marker": "x"},
    "R0": {"color": "#2a78d6", "linestyle": "-", "marker": "o"},
    "R1": {"color": "#eb6834", "linestyle": "--", "marker": "s"},
    "R2": {"color": "#1baf7a", "linestyle": "-.", "marker": "^"},
    "R3": {"color": "#eda100", "linestyle": (0, (5, 1)), "marker": "D"},
    "R4": {"color": "#e87ba4", "linestyle": (0, (3, 1, 1, 1, 1, 1)), "marker": "v"},
}
VARIANT_ORDER = list(VARIANT_STYLE)

_RC = {
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.5,
    "pdf.fonttype": 42,      # embed real (TrueType) fonts, as IEEE requires
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}


def _style(variant: str) -> dict:
    if variant not in VARIANT_STYLE:
        raise ValueError(f"no plotting style for variant '{variant}'")
    return VARIANT_STYLE[variant]


def _ordered(variants) -> list[str]:
    """Variants present in the data, in the fixed order baseline, R0, ..., R4."""
    present = set(variants)
    unknown = present - set(VARIANT_ORDER)
    if unknown:
        raise ValueError(f"no plotting style for variant(s) {sorted(unknown)}")
    return [v for v in VARIANT_ORDER if v in present]


def _save(fig, out: Path, force: bool) -> Path:
    """Save as PDF. Refuses to overwrite an existing file unless force=True."""
    out = Path(out)
    if out.suffix.lower() != ".pdf":
        raise ValueError(f"figures are saved as vector PDF, got '{out.name}'")
    if out.exists() and not force:
        plt.close(fig)
        raise FileExistsError(f"{out} already exists (use force=True / --force to replace it)")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def _runs_of(runs: list[m.Run], stream: str) -> list[m.Run]:
    selected = [r for r in runs if r.stream == stream]
    if not selected:
        raise ValueError(f"no runs for stream '{stream}'")
    if len({r.n for r in selected}) != 1:
        raise ValueError(f"stream '{stream}': runs have different lengths")
    # Each curve is one variant averaged over seeds, so a (variant, seed) pair may appear only
    # once: e.g. R1/adwin and R1/oracle together would be averaged into one wrong curve. Mixing
    # triggers ACROSS variants is allowed on purpose (oracle figure: R1-R4/oracle + R0/adwin).
    pairs = [(r.variant, r.seed) for r in selected]
    if len(pairs) != len(set(pairs)):
        raise ValueError(f"stream '{stream}': some variant appears twice for the same seed "
                         f"(runs of several triggers?); pass one run per variant and seed")
    return selected


def _by_variant(runs: list[m.Run]) -> dict[str, list[m.Run]]:
    groups: dict[str, list[m.Run]] = {}
    for r in runs:
        groups.setdefault(r.variant, []).append(r)
    return {v: groups[v] for v in _ordered(groups)}


def _legend_above(ax, ncol: int = 3) -> None:
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=ncol, frameon=False,
              handlelength=2.6, columnspacing=1.0, borderaxespad=0.0)


# ----------------------------------------------------------------------------------------------
# Accuracy around the drift
# ----------------------------------------------------------------------------------------------
def plot_accuracy_around_drift(runs: list[m.Run], stream: str, out: Path, W: int = m.W_DEFAULT,
                               drift_index: int = 0, before: int = 1000, after: int = 2500,
                               force: bool = False, metric: str = "accuracy") -> Path:
    """Sliding-window accuracy (or Cohen's kappa, ``metric="kappa"``) of every variant: mean
    over seeds (line) +/- one standard deviation between seeds (band). The x axis is "samples
    since the drift"; the drift is the vertical line at 0. Alarm positions of all seeds are the
    small ticks at the bottom. The band is clipped to the range the metric can take ([0, 1] for
    accuracy, [-1, 1] for kappa): mean + std can exceed 1, but kappa itself cannot.

    When the runs come from several triggers (the oracle figure: R1-R4/oracle next to the
    R0 control from its ADWIN runs) no alarm ticks are drawn: the oracle fires exactly at the
    drift line, and the control's ADWIN alarms do not change the R0 model, so the ticks would
    only suggest responses that never happened.

    On a stream without known drift points the whole stream is drawn against t.
    """
    if metric not in ("accuracy", "kappa"):
        raise ValueError(f"metric must be 'accuracy' or 'kappa', not {metric!r}")
    lowest = 0.0 if metric == "accuracy" else -1.0
    selected = _runs_of(runs, stream)
    show_alarms = len({r.trigger for r in selected if r.variant != "baseline"}) <= 1
    n = selected[0].n
    drifts = selected[0].drift_points
    if drifts:
        d = sorted(drifts)[drift_index]
        lo, hi = max(0, d - before), min(n, d + after)
        xlabel = "Samples since drift"
    else:
        d, lo, hi = 0, 0, n
        xlabel = "Sample $t$"
    x = np.arange(lo, hi) - d

    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.3))
        groups = _by_variant(selected)
        for row, (variant, vruns) in enumerate(groups.items()):
            style = _style(variant)
            if metric == "accuracy":
                acc = np.vstack([m.windowed_accuracy(r.correct, W)[lo:hi] for r in vruns])
                # NaN only where the window does not fit yet (t < W-1), the same for every seed.
                mean, std = acc.mean(axis=0), acc.std(axis=0)
            else:
                acc = np.vstack([m.windowed_kappa(r.y, r.y_hat, W)[lo:hi] for r in vruns])
                # Kappa can also be NaN where a window holds one class only (p_e = 1), in some
                # seeds and not in others: average over the seeds where it is defined.
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    mean, std = np.nanmean(acc, axis=0), np.nanstd(acc, axis=0)
            ax.fill_between(x, np.clip(mean - std, lowest, 1.0), np.clip(mean + std, lowest, 1.0),
                            color=style["color"], alpha=0.18, linewidth=0)
            ax.plot(x, mean, color=style["color"], linestyle=style["linestyle"], label=variant)
            # Alarm ticks: one thin row per variant just above the x axis (axes coordinates).
            alarms = [a - d for r in vruns for a in r.alarm_ts if lo <= a < hi]
            if alarms and show_alarms:
                y0 = 0.01 + 0.025 * row
                ax.vlines(alarms, y0, y0 + 0.02, transform=ax.get_xaxis_transform(),
                          color=style["color"], linewidth=0.8)
        if drifts:
            ax.axvline(0, color="#0b0b0b", linewidth=0.8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"{'Accuracy' if metric == 'accuracy' else 'Kappa'} (window {W})")
        ax.set_xlim(x[0], x[-1])
        if show_alarms:
            # Keep the bottom 18% of the plot free of curves: that strip holds the alarm ticks.
            ymin, ymax = ax.get_ylim()
            ax.set_ylim(ymax - (ymax - ymin) / 0.82, ymax)
        _legend_above(ax)
        return _save(fig, out, force)


# ----------------------------------------------------------------------------------------------
# Number of rules over time
# ----------------------------------------------------------------------------------------------
def plot_n_rules(runs: list[m.Run], stream: str, out: Path, force: bool = False) -> Path:
    """Number of rules after each sample, mean over seeds, one line per variant. Vertical
    lines mark the known drift points."""
    selected = _runs_of(runs, stream)
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.0))
        for variant, vruns in _by_variant(selected).items():
            style = _style(variant)
            mean = np.mean(np.vstack([r.n_rules for r in vruns]), axis=0)
            ax.plot(np.arange(len(mean)), mean, drawstyle="steps-post", color=style["color"],
                    linestyle=style["linestyle"], label=variant)
        for d in selected[0].drift_points:
            ax.axvline(d, color="#0b0b0b", linewidth=0.8)
        ax.set_xlabel("Sample $t$")
        ax.set_ylabel("Number of rules")
        ax.set_ylim(bottom=0)
        ax.yaxis.get_major_locator().set_params(integer=True)
        _legend_above(ax)
        return _save(fig, out, force)


# ----------------------------------------------------------------------------------------------
# Churn per variant
# ----------------------------------------------------------------------------------------------
def plot_churn(summary: pd.DataFrame, stream: str, out: Path, force: bool = False) -> Path:
    """Structural churn (rules created + removed) in the Hc samples after an alarm: one bar per
    variant, mean over seeds, error bar = standard deviation between seeds. The black tick is
    the churn in the Hc samples BEFORE the alarm (the control): a bar at the height of its tick
    means the alarm changed nothing (H1). The baseline is absent: its events are not logged.
    """
    rows = summary[(summary["stream"] == stream) & summary["mean_churn_after_alarm"].notna()]
    if rows.empty:
        raise ValueError(f"stream '{stream}': no run with alarm churn to plot")
    stats = rows.groupby("variant")[["mean_churn_after_alarm", "mean_churn_before_alarm"]]
    mean, std = stats.mean(), stats.std(ddof=0)
    variants = _ordered(mean.index)
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.0))
        xs = np.arange(len(variants))
        ax.bar(xs, mean.loc[variants, "mean_churn_after_alarm"], width=0.55,
               yerr=std.loc[variants, "mean_churn_after_alarm"],
               color=[_style(v)["color"] for v in variants],
               error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#0b0b0b"})
        ax.scatter(xs, mean.loc[variants, "mean_churn_before_alarm"], marker="_", s=260,
                   color="#0b0b0b", linewidths=1.4, zorder=3, label="before the alarm")
        ax.set_xticks(xs, variants)
        ax.set_ylabel("Churn per alarm (rules)")
        ax.grid(axis="x", visible=False)
        _legend_above(ax, ncol=1)
        return _save(fig, out, force)


# ----------------------------------------------------------------------------------------------
# Recovery time
# ----------------------------------------------------------------------------------------------
def plot_recovery_boxplot(drifts: pd.DataFrame, stream: str, out: Path,
                          force: bool = False) -> Path:
    """Recovery time per variant (one point per seed and drift) as box plots with the points
    on top. Hollow triangles are CENSORED runs: the model had not recovered when the
    observation ended, so the true value is above the triangle.

    ``drifts`` is the concatenation of metrics.drift_table over the runs.
    """
    rows = drifts[(drifts["stream"] == stream) & drifts["recovery_time"].notna()]
    if rows.empty:
        raise ValueError(f"stream '{stream}': no recovery time to plot")
    variants = _ordered(rows["variant"].unique())
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.1))
        data = [rows.loc[rows["variant"] == v, "recovery_time"].to_numpy(dtype=float)
                for v in variants]
        ax.boxplot(data, positions=np.arange(len(variants)), widths=0.5, showfliers=False,
                   medianprops={"color": "#0b0b0b", "linewidth": 1.0},
                   boxprops={"linewidth": 0.8}, whiskerprops={"linewidth": 0.8},
                   capprops={"linewidth": 0.8})
        any_censored = False
        for i, v in enumerate(variants):
            vr = rows[rows["variant"] == v]
            cens = vr["censored"].to_numpy(dtype=bool)
            # Spread the points sideways (fixed offsets, no randomness) so they do not overlap.
            offs = np.linspace(-0.15, 0.15, len(vr)) if len(vr) > 1 else np.zeros(1)
            y = vr["recovery_time"].to_numpy(dtype=float)
            ax.scatter(i + offs[~cens], y[~cens], s=10, color=_style(v)["color"], zorder=3)
            if cens.any():
                any_censored = True
                ax.scatter(i + offs[cens], y[cens], s=16, marker="^", facecolors="none",
                           edgecolors=_style(v)["color"], linewidths=0.9, zorder=3)
        if any_censored:
            ax.scatter([], [], s=16, marker="^", facecolors="none", edgecolors="#0b0b0b",
                       linewidths=0.9, label="censored (lower bound)")
            ax.legend(frameon=False, loc="best")
        ax.set_xticks(np.arange(len(variants)), variants)
        ax.set_ylabel("Recovery time (samples)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
        return _save(fig, out, force)


# ----------------------------------------------------------------------------------------------
# Critical-difference diagram
# ----------------------------------------------------------------------------------------------
def plot_cd_diagram(ranks: pd.Series, nemenyi: pd.DataFrame, out: Path,
                    force: bool = False) -> Path:
    """Critical-difference diagram (Demsar, 2006): variants placed on an axis by their average
    rank over the streams (1 = best); a thick bar joins variants whose difference is NOT
    significant in the Nemenyi test. Inputs come from stats.compare_across_streams."""
    with plt.rc_context(_RC):
        fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 1.6))
        colors = {v: _style(v)["color"] for v in ranks.index}
        drawn = sp.critical_difference_diagram(ranks, nemenyi, ax=ax, color_palette=colors)
        for text in drawn["labels"]:
            text.set_color("#0b0b0b")      # names in ink; the coloured marker carries identity
        ax.grid(False)
        return _save(fig, out, force)
