"""Figures: each function must produce a real PDF and fail loudly on bad input (what a figure
looks like is checked by eye). Tables: the LaTeX text is checked exactly on small inputs."""

import math

import numpy as np
import pandas as pd
import pytest

from src.analysis import metrics as m
from src.analysis import plots as p
from src.analysis import stats as s
from src.analysis import tables as tb
from tests.fixtures import make_fake_runs as fk

RESPONSES = ["R0", "R1", "R2", "R3", "R4"]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_results")
    fk.make_fake_results(d)
    runs = m.load_runs(d / "runs")
    return {"runs": runs, "summary": m.summarize_runs(runs),
            "drifts": pd.concat([m.drift_table(r) for r in runs], ignore_index=True)}


def is_pdf(path):
    return path.is_file() and path.read_bytes()[:5] == b"%PDF-" and path.stat().st_size > 2000


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------
def test_accuracy_figure_with_and_without_drift(data, tmp_path):
    assert is_pdf(p.plot_accuracy_around_drift(data["runs"], "sea_abrupt", tmp_path / "a.pdf"))
    # No drift point: the whole stream is drawn instead of a window around the drift.
    assert is_pdf(p.plot_accuracy_around_drift(data["runs"], "sea_none", tmp_path / "b.pdf"))
    # Drift before the first full window: the curve starts with NaN, must still draw.
    assert is_pdf(p.plot_accuracy_around_drift(data["runs"], "edge_early", tmp_path / "c.pdf"))


def test_n_rules_churn_and_recovery_figures(data, tmp_path):
    assert is_pdf(p.plot_n_rules(data["runs"], "sea_abrupt", tmp_path / "rules.pdf"))
    assert is_pdf(p.plot_churn(data["summary"], "sea_abrupt", tmp_path / "churn.pdf"))
    assert is_pdf(p.plot_recovery_boxplot(data["drifts"], "sea_abrupt", tmp_path / "rec.pdf"))
    # A run that never recovers is drawn as a censored point.
    assert is_pdf(p.plot_recovery_boxplot(data["drifts"], "edge_never", tmp_path / "cens.pdf"))


def test_cd_diagram(data, tmp_path):
    grid = data["summary"][data["summary"]["variant"].isin(RESPONSES)]
    res = s.compare_across_streams(grid, "accuracy", True, RESPONSES)
    assert is_pdf(p.plot_cd_diagram(res["ranks"], res["nemenyi"], tmp_path / "cd.pdf"))


def test_figures_fail_loudly(data, tmp_path):
    with pytest.raises(ValueError, match="no runs"):
        p.plot_n_rules(data["runs"], "no_such_stream", tmp_path / "x.pdf")
    with pytest.raises(ValueError, match="PDF"):
        p.plot_n_rules(data["runs"], "sea_abrupt", tmp_path / "x.png")
    with pytest.raises(ValueError, match="no recovery time"):       # stream without drift
        p.plot_recovery_boxplot(data["drifts"], "sea_none", tmp_path / "x.pdf")
    with pytest.raises(ValueError, match="churn"):                  # edge run has no alarms
        p.plot_churn(data["summary"], "edge_recurring", tmp_path / "x.pdf")


def test_figures_are_not_overwritten_without_force(data, tmp_path):
    out = p.plot_n_rules(data["runs"], "sea_abrupt", tmp_path / "rules.pdf")
    with pytest.raises(FileExistsError):
        p.plot_n_rules(data["runs"], "sea_abrupt", out)
    assert is_pdf(p.plot_n_rules(data["runs"], "sea_abrupt", out, force=True))


# ----------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------
def test_formatting_helpers():
    assert tb.latex_escape("sea_abrupt") == "sea\\_abrupt"
    assert tb.latex_escape("50% & more") == "50\\% \\& more"
    assert tb.format_mean_std(0.85, 0.0123, 3) == "0.850 $\\pm$ 0.012"
    assert tb.format_mean_std(math.nan, 0.1) == "--"
    assert tb.format_mean_std(12.0, math.nan, 1) == "12.0"       # a single run: no std
    assert tb.format_p(0.0625) == "0.062" or tb.format_p(0.0625) == "0.063"
    assert tb.format_p(0.00001) == "$<$0.001" and tb.format_p(math.nan) == "--"


def test_latex_table_exact_text():
    text = tb.latex_table(["Stream", "R0"], [["sea", "1.0"]], "Cap", "tab:x")
    assert text == "\n".join([
        "\\begin{table}[t]", "\\centering", "\\caption{Cap}", "\\label{tab:x}",
        "\\begin{tabular}{lr}", "\\toprule", "Stream & R0 \\\\", "\\midrule",
        "sea & 1.0 \\\\", "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    with pytest.raises(ValueError):
        tb.latex_table(["a", "b"], [["only one cell"]], "c", "l")


def test_metric_table_small_example():
    summary = pd.DataFrame({
        "stream": ["s_a"] * 4 + ["s_b"] * 2,
        "variant": ["R0", "R0", "R1", "R1", "R0", "R1"],
        "acc": [0.8, 0.9, 0.7, 0.7, 0.5, math.nan],
    })
    text = tb.metric_table(summary, "acc", "Accuracy", "tab:acc", decimals=2,
                           higher_is_better=True)
    assert "Stream & R0 & R1 \\\\" in text
    # s_a: R0 mean 0.85 (std 0.07, best -> bold), R1 0.70 +/- 0.00
    assert "s\\_a & \\textbf{0.85 $\\pm$ 0.07} & 0.70 $\\pm$ 0.00 \\\\" in text
    # s_b: one run for R0 (no std), nothing for R1
    assert "s\\_b & \\textbf{0.50} & -- \\\\" in text
    with pytest.raises(KeyError):
        tb.metric_table(summary, "no_such_metric", "c", "l")


def test_metric_table_on_fake_runs_marks_fastest_recovery(data):
    text = tb.metric_table(data["summary"], "mean_recovery_time", "Recovery", "tab:rec",
                           decimals=0, higher_is_better=False)
    line = next(l for l in text.splitlines() if l.startswith("sea\\_abrupt"))
    cells = [c.strip() for c in line.rstrip("\\ ").split("&")]
    # columns: stream, baseline, R0, R1, ... ; seeds add 0, 20, ..., 80 -> mean = seed-1 + 40
    assert cells[1] == cells[2] == "1283 $\\pm$ 32"          # baseline equals R0
    assert cells[3] == "\\textbf{883 $\\pm$ 32}"             # R1 is the fastest
    none_line = next(l for l in text.splitlines() if l.startswith("sea\\_none"))
    assert none_line.count("--") == 6                        # no drift: nothing to report


def test_pairwise_table(data):
    grid = data["summary"][data["summary"]["stream"].isin(["sea_abrupt"])]
    grid = grid[grid["variant"].isin(RESPONSES)]
    _, pairwise = s.compare_within_streams(grid, "mean_recovery_time", higher_is_better=False)
    text = tb.pairwise_table(pairwise, "Wilcoxon", "tab:w", decimals=0)
    assert "sea\\_abrupt & R1 vs R0 & 5 & -400 & 0.062 & 0.250 & -1.00 \\\\" in text
    assert text.count("vs R0") == 4
    with pytest.raises(KeyError):
        tb.pairwise_table(pairwise.drop(columns="p_holm"), "c", "l")


def test_write_table_does_not_overwrite(tmp_path):
    out = tb.write_table("x", tmp_path / "t" / "a.tex")
    assert out.read_text() == "x"
    with pytest.raises(FileExistsError):
        tb.write_table("y", out)
    assert tb.write_table("y", out, force=True).read_text() == "y"


# ----------------------------------------------------------------------------------------------
# Added for the final protocol (1 Dec): kappa figure, mixed triggers, columns_table
# ----------------------------------------------------------------------------------------------
def test_kappa_figure_and_bad_metric(data, tmp_path):
    assert is_pdf(p.plot_accuracy_around_drift(data["runs"], "sea_abrupt", tmp_path / "k.pdf",
                                               metric="kappa"))
    with pytest.raises(ValueError, match="metric"):
        p.plot_accuracy_around_drift(data["runs"], "sea_abrupt", tmp_path / "x.pdf",
                                     metric="f1")


def test_same_variant_and_seed_twice_is_refused_mixed_triggers_across_variants_allowed(tmp_path):
    fk.make_protocol_results(tmp_path / "res", seeds=(1,))
    runs = m.load_runs(tmp_path / "res" / "runs")
    shift = [r for r in runs if r.stream == fk.PROTO_STREAM]
    # R1/adwin and R1/oracle for the same seed: would be averaged into one curve.
    with pytest.raises(ValueError, match="twice for the same seed"):
        p.plot_accuracy_around_drift(shift, fk.PROTO_STREAM, tmp_path / "bad.pdf")
    # Oracle figure: R1/R2 oracle + R0 adwin is fine.
    oracle = [r for r in shift if r.trigger == "oracle" or r.variant == "R0"]
    assert is_pdf(p.plot_accuracy_around_drift(oracle, fk.PROTO_STREAM, tmp_path / "ok.pdf",
                                               metric="kappa"))


def _capture_figure(monkeypatch):
    """Replace plots._save so the test can look at the figure instead of a PDF."""
    import matplotlib.pyplot as plt
    captured = {}

    def fake_save(fig, out, force):
        captured["ax"] = fig.axes[0]
        plt.close(fig)
        return out
    monkeypatch.setattr(p, "_save", fake_save)
    return captured


def _n_alarm_tick_sets(ax):
    from matplotlib.collections import LineCollection
    return sum(isinstance(c, LineCollection) for c in ax.collections)


def test_oracle_figure_has_no_alarm_ticks_single_trigger_figure_has_them(tmp_path, monkeypatch):
    # Final-paper adjustment (8 Dec): in the oracle figure the control's ADWIN alarms do not
    # change R0, and the oracle fires on the drift line itself, so no ticks are drawn there.
    fk.make_protocol_results(tmp_path / "res", seeds=(1, 2))
    runs = m.load_runs(tmp_path / "res" / "runs")
    shift = [r for r in runs if r.stream == fk.PROTO_STREAM]
    captured = _capture_figure(monkeypatch)
    oracle = [r for r in shift if r.trigger == "oracle" or r.variant == "R0"]
    p.plot_accuracy_around_drift(oracle, fk.PROTO_STREAM, tmp_path / "o.pdf", metric="kappa")
    assert _n_alarm_tick_sets(captured["ax"]) == 0
    adwin = [r for r in shift if r.trigger == "adwin"]
    p.plot_accuracy_around_drift(adwin, fk.PROTO_STREAM, tmp_path / "a.pdf", metric="kappa")
    assert _n_alarm_tick_sets(captured["ax"]) == 3          # R0, R1, R2 each fired


def test_band_is_clipped_to_the_range_of_kappa(data, tmp_path, monkeypatch):
    # Seeds with kappa 1, 1 and 0.5 everywhere: mean 0.83 + std 0.24 = 1.07 > 1 before clipping.
    from matplotlib.collections import PolyCollection
    values = iter([1.0, 1.0, 0.5] * 10)
    monkeypatch.setattr(m, "windowed_kappa",
                        lambda y, y_hat, W: np.full(len(y), next(values)))
    captured = _capture_figure(monkeypatch)
    three = [r for r in data["runs"] if r.stream == "sea_abrupt" and r.variant == "R1"
             and r.seed <= 3]
    p.plot_accuracy_around_drift(three, "sea_abrupt", tmp_path / "k.pdf", metric="kappa")
    bands = [c for c in captured["ax"].collections if isinstance(c, PolyCollection)]
    top = max(v[:, 1].max() for b in bands for v in (path.vertices for path in b.get_paths()))
    assert top == pytest.approx(1.0)


def test_columns_table_exact_text():
    df = pd.DataFrame({"stream": ["s_a"] * 4, "variant": ["R1", "R1", "R0", "R0"],
                       "max_rules": [5, 5, 5, 5], "x": [0.5, 0.7, 0.1, 0.1],
                       "y": [10.0, 20.0, float("nan"), float("nan")]})
    text = tb.columns_table(df, [("stream", "Stream"), ("variant", "Variant")],
                            [("x", "X", 2), ("y", "Y", 0)], "Cap.", "tab:c")
    lines = text.splitlines()
    i = lines.index(r"\midrule")
    # R0 before R1 (fixed order); R0 has no y -> '--'.
    assert lines[i + 1] == r"s\_a & R0 & 0.10 $\pm$ 0.00 & -- \\"
    assert lines[i + 2] == r"s\_a & R1 & 0.60 $\pm$ 0.14 & 15 $\pm$ 7 \\"
    assert r"\begin{tabular}{llrr}" in text
    with pytest.raises(KeyError, match="nope"):
        tb.columns_table(df, [("stream", "Stream")], [("nope", "N", 1)], "c", "l")
