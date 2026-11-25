"""Statistical comparison of the variants (WS-C).

Two questions, two designs
--------------------------
1. WITHIN one stream: do the variants differ across seeds?
   Blocks = seeds, treatments = variants. Friedman test over all variants, then Wilcoxon
   signed-rank tests of each response against the control (R0), with Holm's correction because
   several comparisons are made. The tests are PAIRED: seed s of R1 is compared with seed s of
   R0, which saw exactly the same stream.
2. ACROSS streams: is one variant better in general?
   Blocks = streams (each summarised by its mean over seeds), treatments = variants. Friedman
   test, Nemenyi post-hoc test and the critical-difference diagram, following
   Demsar (2006), "Statistical Comparisons of Classifiers over Multiple Data Sets", JMLR 7.

All tests are rank based (no normality assumption). Effect size: Cliff's delta (Cliff, 1993),
also rank based.

Things to keep in mind when reading the p-values
------------------------------------------------
* With n paired seeds the smallest two-sided Wilcoxon p-value is 2 / 2^n: 0.0625 for 5 seeds,
  0.002 for 10 seeds. With 5 seeds NOTHING can reach p < 0.05, whatever the data; report the
  effect size, and use the 10 seeds of full.yaml for significance claims.
* Censored recovery times (the model never recovered) enter as their lower bound. This is
  conservative for the variant that failed to recover: its true value is even worse. The
  fraction of censored runs must be reported next to the test.
* A block (seed or stream) with a missing value for any variant is dropped, so every variant is
  compared on the same blocks; the number of blocks actually used is returned.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import scikit_posthocs as sp
from scipy import stats as st

CONTROL = "R0"


# ----------------------------------------------------------------------------------------------
# Building the block x treatment matrices
# ----------------------------------------------------------------------------------------------
def _check_columns(summary: pd.DataFrame, columns: list[str]) -> None:
    missing = [c for c in columns if c not in summary.columns]
    if missing:
        raise KeyError(f"summary table has no column(s) {missing}")


def seed_matrix(summary: pd.DataFrame, metric: str, stream: str,
                variants: list[str] | None = None) -> pd.DataFrame:
    """Rows = seeds, columns = variants, values = ``metric`` on one stream.

    ``summary`` is the one-row-per-run table of metrics.summarize_runs, restricted by the caller
    to ONE trigger (otherwise a (seed, variant) pair would appear twice, which is an error
    here). Seeds with a missing value in any variant are dropped.
    """
    _check_columns(summary, ["stream", "seed", "variant", metric])
    rows = summary[summary["stream"] == stream]
    if rows.empty:
        raise ValueError(f"no runs for stream '{stream}'")
    if rows.duplicated(["seed", "variant"]).any():
        raise ValueError(f"stream '{stream}': more than one run per (seed, variant); "
                         f"filter the summary to a single trigger first")
    matrix = rows.pivot(index="seed", columns="variant", values=metric)
    if variants is not None:
        absent = [v for v in variants if v not in matrix.columns]
        if absent:
            raise ValueError(f"stream '{stream}': no runs for variant(s) {absent}")
        matrix = matrix[list(variants)]
    return matrix.dropna(axis=0, how="any")


def stream_matrix(summary: pd.DataFrame, metric: str,
                  variants: list[str] | None = None) -> pd.DataFrame:
    """Rows = streams, columns = variants, values = mean of ``metric`` over the seeds.
    Streams with a missing value in any variant are dropped."""
    _check_columns(summary, ["stream", "seed", "variant", metric])
    matrix = summary.groupby(["stream", "variant"])[metric].mean().unstack("variant")
    if variants is not None:
        absent = [v for v in variants if v not in matrix.columns]
        if absent:
            raise ValueError(f"no runs for variant(s) {absent}")
        matrix = matrix[list(variants)]
    return matrix.dropna(axis=0, how="any")


# ----------------------------------------------------------------------------------------------
# Tests and effect sizes
# ----------------------------------------------------------------------------------------------
def average_ranks(matrix: pd.DataFrame, higher_is_better: bool) -> pd.Series:
    """Mean rank of each variant over the blocks; rank 1 = best, ties share the average rank."""
    return matrix.rank(axis=1, ascending=not higher_is_better).mean(axis=0)


def friedman_test(matrix: pd.DataFrame) -> dict:
    """Friedman test: are the variants ranked consistently differently across the blocks?

    Returns statistic, p, n_blocks, k. Needs at least 3 variants and 2 blocks (ValueError
    otherwise). If all variants are tied in every block there is nothing to test: p = NaN.
    """
    n, k = matrix.shape
    if k < 3:
        raise ValueError(f"Friedman test needs at least 3 variants, got {k}")
    if n < 2:
        raise ValueError(f"Friedman test needs at least 2 complete blocks, got {n}")
    values = matrix.to_numpy(dtype=float)
    if np.all(values == values[:, [0]]):
        return {"statistic": math.nan, "p": math.nan, "n_blocks": n, "k": k}
    stat, p = st.friedmanchisquare(*values.T)
    return {"statistic": float(stat), "p": float(p), "n_blocks": n, "k": k}


def holm(pvalues) -> np.ndarray:
    """Holm's step-down correction (Holm, 1979). Returns adjusted p-values in the input order.

    Sort the m p-values; multiply the smallest by m, the next by m-1, ... ; then make the
    sequence non-decreasing and cap it at 1. NaN p-values are left as NaN and not counted in m.
    """
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full(p.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    m = len(valid)
    order = valid[np.argsort(p[valid], kind="stable")]
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running_max
    return adjusted


def cliffs_delta(x, y) -> float:
    """Cliff's delta: P(x > y) - P(x < y) over all pairs (one value from x, one from y).

    Between -1 and +1. +1: every x is larger than every y; 0: no tendency; -1: every x is
    smaller. Usual reading of |delta|: < 0.147 negligible, < 0.33 small, < 0.474 medium, else
    large (Romano et al., 2006).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return math.nan
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


PAIRWISE_COLUMNS = ["variant", "control", "n_pairs", "median_variant", "median_control",
                    "median_diff", "statistic", "p", "p_holm", "cliffs_delta"]


def wilcoxon_vs_control(matrix: pd.DataFrame, control: str = CONTROL,
                        variants: list[str] | None = None) -> pd.DataFrame:
    """Paired two-sided Wilcoxon signed-rank test of each variant against the control.

    One row per compared variant; ``p_holm`` corrects for the number of comparisons in this
    table. ``median_diff`` is the median of (variant - control) over the blocks. If a variant
    equals the control in every block the test is not defined: p = 1, statistic = NaN.
    """
    if control not in matrix.columns:
        raise ValueError(f"control variant '{control}' not in the data")
    others = [v for v in (variants or matrix.columns) if v != control]
    rows = []
    for v in others:
        x = matrix[v].to_numpy(dtype=float)
        c = matrix[control].to_numpy(dtype=float)
        diff = x - c
        if len(diff) == 0:
            stat, p = math.nan, math.nan
        elif np.all(diff == 0):
            stat, p = math.nan, 1.0
        else:
            res = st.wilcoxon(x, c, alternative="two-sided")
            stat, p = float(res.statistic), float(res.pvalue)
        rows.append([v, control, len(diff), np.median(x) if len(x) else math.nan,
                     np.median(c) if len(c) else math.nan,
                     np.median(diff) if len(diff) else math.nan, stat, p, math.nan,
                     cliffs_delta(x, c)])
    table = pd.DataFrame(rows, columns=PAIRWISE_COLUMNS)
    table["p_holm"] = holm(table["p"].to_numpy())
    return table


def critical_difference(k: int, n_blocks: int, alpha: float = 0.05) -> float:
    """Nemenyi critical difference (Demsar, 2006, eq. 6): two variants differ significantly when
    their average ranks differ by more than  CD = q_alpha * sqrt(k (k+1) / (6 N)).

    q_alpha is the studentized-range quantile for k groups and infinite degrees of freedom,
    divided by sqrt(2) (e.g. 2.728 for k=5, alpha=0.05, as in Demsar's Table 5).
    """
    q_alpha = st.studentized_range.ppf(1 - alpha, k, np.inf) / math.sqrt(2)
    return float(q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_blocks)))


def nemenyi(matrix: pd.DataFrame) -> pd.DataFrame:
    """Nemenyi post-hoc p-values for every pair of variants (variants x variants table)."""
    p = sp.posthoc_nemenyi_friedman(matrix.to_numpy(dtype=float))
    p.index = p.columns = list(matrix.columns)
    return p


# ----------------------------------------------------------------------------------------------
# Whole analyses
# ----------------------------------------------------------------------------------------------
def compare_within_streams(summary: pd.DataFrame, metric: str, higher_is_better: bool,
                           control: str = CONTROL, variants: list[str] | None = None,
                           streams: list[str] | None = None
                           ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per stream: Friedman over the variants, then Wilcoxon + Holm against the control.

    Returns (friedman_table, pairwise_table). friedman_table has one row per stream with the
    test and the average rank of each variant (``rank_<variant>``, 1 = best). A stream where
    the metric is undefined for every seed (e.g. recovery time on a stream without drift) is
    skipped and listed with n_blocks = 0, so it is visible that it was not tested.
    """
    _check_columns(summary, ["stream", metric])
    streams = streams if streams is not None else sorted(summary["stream"].unique())
    friedman_rows, pairwise = [], []
    for stream in streams:
        matrix = seed_matrix(summary, metric, stream, variants)
        row = {"stream": stream, "metric": metric, "n_blocks": len(matrix),
               "k": matrix.shape[1], "statistic": math.nan, "p": math.nan}
        if len(matrix) >= 2 and matrix.shape[1] >= 3:
            row.update(friedman_test(matrix))
        if len(matrix) >= 1:
            ranks = average_ranks(matrix, higher_is_better)
            row.update({f"rank_{v}": float(r) for v, r in ranks.items()})
            pw = wilcoxon_vs_control(matrix, control,
                                     [v for v in matrix.columns if v != control])
            pw.insert(0, "metric", metric)
            pw.insert(0, "stream", stream)
            pairwise.append(pw)
        friedman_rows.append(row)
    pairwise_table = (pd.concat(pairwise, ignore_index=True) if pairwise
                      else pd.DataFrame(columns=["stream", "metric"] + PAIRWISE_COLUMNS))
    return pd.DataFrame(friedman_rows), pairwise_table


def compare_across_streams(summary: pd.DataFrame, metric: str, higher_is_better: bool,
                           variants: list[str] | None = None, alpha: float = 0.05) -> dict:
    """Friedman over the per-stream means, average ranks, Nemenyi p-values and the critical
    difference. Returns a dict with keys: matrix, ranks, friedman, nemenyi, cd.

    Needs at least 2 streams with a value for every variant and 3 variants (ValueError
    otherwise). With few streams this test has very little power; say so in the paper.
    """
    matrix = stream_matrix(summary, metric, variants)
    result = {"matrix": matrix, "friedman": friedman_test(matrix),
              "ranks": average_ranks(matrix, higher_is_better),
              "nemenyi": nemenyi(matrix),
              "cd": critical_difference(matrix.shape[1], len(matrix), alpha)}
    return result
