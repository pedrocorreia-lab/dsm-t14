"""LaTeX tables for the paper (WS-C). Plain ``booktabs`` tables written as text, so the paper only
needs ``\\usepackage{booktabs}`` and ``\\input{results/tables/<name>.tex}``.

The tables are built by hand (no pandas ``to_latex``) to keep full control of the output and to
avoid an extra dependency.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

VARIANT_ORDER = ["baseline", "R0", "R1", "R2", "R3", "R4"]
MISSING = "--"      # shown where a metric does not apply (e.g. recovery time without drift)


def latex_escape(text) -> str:
    """Escape the characters that LaTeX treats specially in ordinary text (e.g. sea_abrupt)."""
    # One pass, character by character, so an escape is never escaped a second time.
    special = {c: "\\" + c for c in "&%$#_{}"}
    special["\\"] = "\\textbackslash{}"
    return "".join(special.get(c, c) for c in str(text))


def format_mean_std(mean: float, std: float, decimals: int = 3) -> str:
    """'0.850 $\\pm$ 0.012'. Missing mean -> '--'. Missing std (a single run) -> mean only."""
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return MISSING
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return f"{mean:.{decimals}f}"
    return f"{mean:.{decimals}f} $\\pm$ {std:.{decimals}f}"


def format_p(p: float) -> str:
    """p-values with 3 decimals; very small ones as '<0.001'."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return MISSING
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def latex_table(header: list[str], rows: list[list[str]], caption: str, label: str,
                column_format: str | None = None) -> str:
    """A complete table environment. Cells must already be LaTeX-safe strings.
    Default alignment: first column left, the others right."""
    if any(len(r) != len(header) for r in rows):
        raise ValueError("every row must have as many cells as the header")
    column_format = column_format or "l" + "r" * (len(header) - 1)
    lines = ["\\begin{table}[t]", "\\centering", f"\\caption{{{caption}}}",
             f"\\label{{{label}}}", f"\\begin{{tabular}}{{{column_format}}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"]
    lines += [" & ".join(r) + " \\\\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def aggregate(summary: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean, standard deviation (between seeds, ddof=1) and number of non-missing runs of
    ``metric`` for every (stream, variant). Columns: stream, variant, mean, std, n."""
    for col in ("stream", "variant", metric):
        if col not in summary.columns:
            raise KeyError(f"summary table has no column '{col}'")
    grouped = summary.groupby(["stream", "variant"])[metric]
    return grouped.agg(mean="mean", std="std", n="count").reset_index()


def metric_table(summary: pd.DataFrame, metric: str, caption: str, label: str,
                 decimals: int = 3, higher_is_better: bool | None = None,
                 variants: list[str] | None = None) -> str:
    """Streams in rows, variants in columns, each cell 'mean +/- std' over the seeds.

    If ``higher_is_better`` is given, the best mean of each row is set in bold (all tied best
    values are bold). Cells without data show '--'.
    """
    agg = aggregate(summary, metric)
    present = set(agg["variant"])
    variants = variants or [v for v in VARIANT_ORDER if v in present] + sorted(
        present - set(VARIANT_ORDER))
    rows = []
    for stream in sorted(agg["stream"].unique()):
        cells = agg[agg["stream"] == stream].set_index("variant")
        means = {v: cells.at[v, "mean"] for v in variants
                 if v in cells.index and not math.isnan(cells.at[v, "mean"])}
        best = None
        if higher_is_better is not None and means:
            best = max(means.values()) if higher_is_better else min(means.values())
        row = [latex_escape(stream)]
        for v in variants:
            if v not in means:
                row.append(MISSING)
                continue
            text = format_mean_std(means[v], cells.at[v, "std"], decimals)
            # Compare at the printed precision, so values that look equal are both bold.
            if best is not None and round(means[v], decimals) == round(best, decimals):
                text = f"\\textbf{{{text}}}"
            row.append(text)
        rows.append(row)
    return latex_table(["Stream"] + [latex_escape(v) for v in variants], rows, caption, label)


def survival_table(summary: pd.DataFrame, caption: str, label: str,
                   thresholds=(100, 500)) -> str:
    """H1 table: what happens to the rules created shortly after an alarm.

    One row per (stream, variant) that has event data (the baseline has none, so it is left
    out). Columns, each 'mean +/- std' over the seeds: rules created after an alarm per run,
    fraction deleted in the very step they were created, and fractions that lived at least
    S steps (metrics.survival_summary). H1 predicts, for R0, a high "removed same step" and a
    low survival.
    """
    metrics = ([("n_rules_after_alarm", 1), ("frac_removed_same_step", 2)]
               + [(f"frac_survive_{S}", 2) for S in thresholds])
    aggs = {name: aggregate(summary, name).set_index(["stream", "variant"]) for name, _ in metrics}
    keys = aggs["n_rules_after_alarm"].index
    present = {v for _, v in keys}
    order = [v for v in VARIANT_ORDER if v in present] + sorted(present - set(VARIANT_ORDER))
    rows = []
    for stream in sorted({s for s, _ in keys}):
        for v in order:
            if (stream, v) not in keys or aggs["n_rules_after_alarm"].at[(stream, v), "n"] == 0:
                continue  # no event data (baseline) or no run of this variant on this stream
            row = [latex_escape(stream), latex_escape(v)]
            for name, decimals in metrics:
                a = aggs[name]
                row.append(format_mean_std(a.at[(stream, v), "mean"], a.at[(stream, v), "std"],
                                           decimals))
            rows.append(row)
    header = (["Stream", "Variant", "Rules created", "Removed same step"]
              + [f"Survive $\\geq${S}" for S in thresholds])
    return latex_table(header, rows, caption, label, column_format="ll" + "r" * (len(header) - 2))


def columns_table(summary: pd.DataFrame, keys: list[tuple[str, str]],
                  metrics: list[tuple[str, str, int]], caption: str, label: str) -> str:
    """One row per group, one column per metric, each cell 'mean +/- std' over the seeds.

    keys    : [(column, header)], e.g. [("stream", "Stream"), ("variant", "Variant")]; rows are
              sorted by these columns, with variants in the fixed order baseline, R0, ..., R4.
    metrics : [(column, header, decimals)]. A cell without data shows '--'.
    Used for the "learned before / recovered after" tables and the max_rules table.
    """
    cols = [k for k, _ in keys]
    for col in cols + [c for c, _, _ in metrics]:
        if col not in summary.columns:
            raise KeyError(f"summary table has no column '{col}'")
    g = summary.groupby(cols, sort=False)
    stats = {c: g[c].agg(mean="mean", std="std") for c, _, _ in metrics}
    def sort_key(group: tuple) -> tuple:
        # Variants in the fixed order (unknown ones last, alphabetically); other columns as is.
        return tuple((VARIANT_ORDER.index(v) if v in VARIANT_ORDER else len(VARIANT_ORDER), v)
                     if c == "variant" else (0, v) for c, v in zip(cols, group))

    groups = [k if isinstance(k, tuple) else (k,) for k in g.groups.keys()]
    order = sorted(groups, key=sort_key)
    rows = []
    for key in order:
        idx = key if len(cols) > 1 else key[0]
        row = [latex_escape(v) for v in key]
        for c, _, decimals in metrics:
            mean, std = stats[c].loc[idx, "mean"], stats[c].loc[idx, "std"]
            row.append(format_mean_std(mean, std, decimals))
        rows.append(row)
    header = [h for _, h in keys] + [h for _, h, _ in metrics]
    return latex_table(header, rows, caption, label,
                       column_format="l" * len(keys) + "r" * len(metrics))


def pairwise_table(pairwise: pd.DataFrame, caption: str, label: str, decimals: int = 1) -> str:
    """Wilcoxon-vs-control results (stats.compare_within_streams): one row per stream and
    variant with the median difference, raw p, Holm-adjusted p and Cliff's delta."""
    needed = ["stream", "variant", "control", "n_pairs", "median_diff", "p", "p_holm",
              "cliffs_delta"]
    missing = [c for c in needed if c not in pairwise.columns]
    if missing:
        raise KeyError(f"pairwise table has no column(s) {missing}")
    rows = []
    for _, r in pairwise.iterrows():
        delta = MISSING if math.isnan(r["cliffs_delta"]) else f"{r['cliffs_delta']:.2f}"
        diff = MISSING if math.isnan(r["median_diff"]) else f"{r['median_diff']:.{decimals}f}"
        rows.append([latex_escape(r["stream"]),
                     f"{latex_escape(r['variant'])} vs {latex_escape(r['control'])}",
                     str(int(r["n_pairs"])), diff, format_p(r["p"]), format_p(r["p_holm"]),
                     delta])
    header = ["Stream", "Comparison", "$n$", "Median diff.", "$p$", "$p_{\\mathrm{Holm}}$",
              "Cliff's $\\delta$"]
    return latex_table(header, rows, caption, label, column_format="llrrrrr")


def write_table(text: str, out: Path, force: bool = False) -> Path:
    """Write a .tex file. Refuses to overwrite an existing file unless force=True."""
    out = Path(out)
    if out.exists() and not force:
        raise FileExistsError(f"{out} already exists (use force=True / --force to replace it)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out
